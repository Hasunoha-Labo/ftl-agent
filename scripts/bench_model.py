"""Time synthetic FTL decisions and PPO updates locally. Shapes are records, value slots, candidates.

Each timed update starts from identical seeded weights and populated Adam moments. GPU timings
synchronize on both boundaries. RSS is the process lifetime high-water mark (including setup).
There is no game, batching queue, or simulated environment wait inside a timing.
"""

import argparse
import copy
import itertools
import json
import math
import multiprocessing
import os
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "env")]

from learn import layout, model, ppo  # noqa: E402 - after the project paths are set

SHAPES = ((32, 16, 32), (96, 32, 128), (160, 32, 270), (192, 48, 420))
MODELS = "64:2:4,128:4:4,256:6:4"


def schema(slots):
    kinds = tuple(f"kind{i}" for i in range(32))
    return layout.Schema(
        kinds, (tuple(map(str, range(slots))),) * 32, tuple(f"act{i}" for i in range(32)), slots, 8, 4096, 8
    )


def frames(shape, count, mixed=False):
    records, slots, candidates = shape
    spec = schema(slots)
    rng = np.random.default_rng(239)
    result = []
    for row in range(count):
        r = max(1, records // 3) if mixed and row % 2 else records
        c = 1 if mixed and row % 2 else candidates
        states = rng.integers(0, layout.STATES, (r, slots), dtype=np.int8)
        result.append(
            layout.Frame(
                spec.digest(),
                row % spec.situations,
                rng.integers(0, len(spec.kinds), r),
                rng.integers(0, spec.names, r),
                np.array([layout.NO_RECORD, *rng.integers(0, np.arange(1, r))], dtype=np.int64),
                rng.standard_normal((r, slots), dtype=np.float32) * (states == layout.KNOWN),
                states,
                rng.integers(0, len(spec.acts), c),
                rng.integers(0, r, c),
                rng.integers(0, r, c),
                rng.standard_normal(spec.hidden, dtype=np.float32),
            )
        )
    return result


def network(shape, dims):
    torch.manual_seed(127)
    net = model.Net(schema(shape[1]), *dims, static_features=32)
    net.static_table.normal_()
    net.static_table[0].zero_()
    return net


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def summary(samples, decisions):
    if not samples or not all(math.isfinite(ms) and ms > 0 for ms in samples):
        raise ValueError(f"empty, non-positive or non-finite latency: {samples}")
    median = float(np.median(samples))
    return {
        "samples_ms": samples,
        "median_ms": median,
        "min_ms": min(samples),
        "max_ms": max(samples),
        "p95_ms": float(np.percentile(samples, 95)),
        "decisions_per_second": 1000 * decisions / median,
    }


def cpu_name():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def metadata():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {
        "commit": commit,
        "git_dirty": dirty,
        "os": platform.platform(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "torch": str(torch.__version__),
        "build": torch.__config__.show(),
        "cuda_build": torch.version.cuda,
        "cuda": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name()
        if torch.cuda.is_available()
        else ("Apple MPS" if torch.backends.mps.is_available() else None),
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "mps": torch.backends.mps.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_fallback": os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "precision": "float32",
    }


@torch.no_grad()
def sample(net, seen, hidden):
    scores, expected, graded = net(seen, hidden)
    logs, _ = model.spread(scores, seen.offered)
    pick = torch.multinomial(logs.exp(), 1)
    return pick.flatten(), logs.gather(1, pick).flatten(), expected, graded


@torch.no_grad()
def collected(net, source, device, size):
    # Encode a small fixed pool and tile the tensors. Collection setup is outside update timing.
    seen = model.see(source, net.schema).to(device)
    hidden = model.hide(source, net.schema).to(device)
    picks, logs, expected, values = sample(net, seen, hidden)
    rows = torch.arange(size, device=device) % len(picks)
    rewards = (rows % 3 - 1).float().reshape(1, -1)
    return ppo.Collected(
        seen=seen.take(rows),
        hidden=hidden.take(rows),
        picks=picks[rows],
        logs=logs[rows],
        expected=expected[rows],
        last_expected=expected[rows],
        values=values[rows],
        rewards=rewards,
        ends=torch.ones_like(rewards, dtype=torch.bool),
        last=values[rows],
        finished=(),
    )


@dataclass(frozen=True)
class Case:
    shape: tuple
    dims: tuple
    batch: int
    mode: str
    mixed: bool = False
    size: int = 0
    path: str = ""
    chunk: int | None = None


def prepare(case, device):
    threads = torch.get_num_threads()
    strict = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net = network(case.shape, case.dims)
    source = frames(case.shape, min(8, case.size) if case.size else case.batch, case.mixed)
    if case.size:
        # All backends start from the same CPU rollout, minibatch draws, weights and Adam moments.
        initial = ppo.optimizers(net, 0.0001)
        draws = torch.Generator().manual_seed(77)
        warm = collected(net, source, "cpu", len(source))
        settings = ppo.Settings(epochs=1, batches=1, furthest=None)
        ppo.update(net, initial, warm, settings, draws)
        batch = collected(net, source, "cpu", case.size)
        batch = replace(
            batch, **{f.name: getattr(batch, f.name).to(device) for f in fields(batch) if f.name != "finished"}
        )
        net.to(device)
        optim = ppo.optimizers(net, 0.0001)
        optim.picker.load_state_dict(initial.picker.state_dict())
        optim.grader.load_state_dict(initial.grader.state_dict())
        torch.use_deterministic_algorithms(strict)
        torch.set_num_threads(threads)
        bound = {"bounded": 0.02, "rollback": -100.0, "unbounded": None}[case.path]
        settings = replace(settings, epochs=4, batches=case.size // case.batch, furthest=bound, move_chunk=case.chunk)

        def update():
            report = ppo.update(net, optim, batch, settings, draws)
            if case.path == "rollback" and report["share"] != 0.0:
                raise RuntimeError(f"forced rollback missed: {report}")
            return report

        return update
    net.to(device)
    torch.use_deterministic_algorithms(strict)
    torch.set_num_threads(threads)
    seen = model.see(source, net.schema).to(device)
    hidden = model.hide(source, net.schema).to(device)
    full = case.mode.startswith("collection")
    end_to_end = case.mode.endswith("end_to_end")

    @torch.no_grad()
    def infer():
        public = model.see(source, net.schema).to(device) if end_to_end else seen
        if full:
            private = model.hide(source, net.schema).to(device) if end_to_end else hidden
            if end_to_end:
                return sample(net, public, private)[0].cpu()
            return net(public, private)
        scores = net.scores(public)
        return scores.argmax(-1).cpu() if end_to_end else scores

    return infer


@torch.no_grad()
def agreement(shape, dims, device):
    net = network(shape, dims)
    seen = model.see(frames(shape, 8, True), net.schema)
    ref = net.scores(seen)
    actual = copy.deepcopy(net).to(device).scores(seen.to(device)).cpu()
    valid = seen.offered
    if not torch.isfinite(actual[valid]).all() or not torch.isfinite(ref[valid]).all():
        raise ValueError("non-finite candidate in greedy comparison")
    diff = (actual.argmax(1) != ref.argmax(1)).nonzero().flatten()
    top = ref[valid.sum(1) > 1].topk(2).values
    return {
        "max_logit_diff": float((actual[valid] - ref[valid]).abs().max()),
        "pick_mismatches": len(diff),
        "min_top2_margin": float((top[:, 0] - top[:, 1]).min()),
        "first_diff": int(diff[0]) if len(diff) else None,
    }


def timed(case, device):
    work = prepare(case, device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()
    result = work()
    sync(device)
    ms = 1000 * (time.perf_counter() - start)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return ms, rss, torch.cuda.max_memory_allocated() if device == "cuda" else None, result if case.size else None


def cases(models, quick):
    shapes = [(6, 4, 4)] if quick else SHAPES
    for dims in models:
        for shape, batch in itertools.product(shapes, [2] if quick else [1, 8, 32, 64]):
            for mixed in [False, True] if shape == shapes[min(1, len(shapes) - 1)] else [False]:
                for mode in ("greedy", "collection"):
                    for region in ("end_to_end", "forward"):
                        yield Case(shape, dims, batch, mode + "_" + region, mixed)
        shape = shapes[min(2, len(shapes) - 1)]
        for size in [8] if quick else [128, 512, 1024]:
            for batch in [4] if quick else [32, 128, 256]:
                if batch <= size:
                    for path in ("bounded", "rollback", "unbounded"):
                        for chunk in [None] if path == "unbounded" else [None, min(32, batch // 2)]:
                            yield Case(shape, dims, batch, "update", True, size, path, chunk)


def probe(device):
    if device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        return "disabled: CPU fallback enabled"
    try:
        source = frames((6, 4, 4), 4, True)
        net = network((6, 4, 4), (8, 1, 2)).to(device)
        sample(net, model.see(source, net.schema).to(device), model.hide(source, net.schema).to(device))
        timed(Case((6, 4, 4), (8, 1, 2), 4, "update", True, 8, "rollback", 3), device)
    except Exception as error:  # noqa: BLE001 - record each failed case and continue the matrix
        return f"{type(error).__name__}: {error}"
    # Torch accepted strict determinism on this small case; two-run bit equality requires a separate check.
    return "passed"


def trial(case, device, threads, strict):
    torch.use_deterministic_algorithms(strict)
    torch.set_num_threads(threads)
    return timed(case, device)


def timing_row(key):
    return {
        "device": key[0],
        "threads": key[1],
        "peak_rss_bytes": None,
        "peak_cuda_bytes": None,
        "last_update": None,
    }


def close_worker(worker, row):
    try:
        worker.shutdown()
    except Exception as error:  # noqa: BLE001 - preserve this worker's samples and the other configurations
        reasons = [row["error"]] if "error" in row else []
        row["error"] = "; ".join([*reasons, f"worker shutdown: {error}"])


def measure(case, configs, reps, probes):
    rows = {key: timing_row(key) | {"samples": []} for key in configs}
    # One process per configuration and shape makes RSS peaks attributable. Only one measures at a time.
    with ExitStack() as stack:
        workers = {}
        for key in configs:
            try:
                workers[key] = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                stack.callback(close_worker, workers[key], rows[key])
            except Exception as error:  # noqa: BLE001 - record each failed case and continue the matrix
                rows[key]["error"] = f"{type(error).__name__}: {error}"
        for rep in range(reps + 1):
            order = list(configs)
            random.Random(192 + rep).shuffle(order)
            for key in order:
                row = rows[key]
                if "error" in row:
                    continue
                device, threads = key
                try:
                    ms, rss, gpu, update = (
                        workers[key].submit(trial, case, device, threads, probes[device] == "passed").result()
                    )
                    json.dumps(update, allow_nan=False)
                    if not math.isfinite(ms) or ms <= 0:
                        raise ValueError(f"invalid latency: {ms}")
                except Exception as error:  # noqa: BLE001 - record each failed case and continue the matrix
                    row["error"] = f"{type(error).__name__}: {error}"
                    continue
                if rep:
                    row["samples"].append(ms)
                    row["peak_rss_bytes"] = max(row["peak_rss_bytes"] or 0, rss)
                    row["peak_cuda_bytes"] = gpu if gpu is None else max(row["peak_cuda_bytes"] or 0, gpu)
                    row["last_update"] = update
    for row in rows.values():
        samples = row.pop("samples")
        if "error" in row:
            row["partial_samples_ms"] = samples
            continue
        try:
            stats = summary(samples, case.size or case.batch)
            stats["ms_per_decision"] = stats["median_ms"] / (case.size or case.batch)
            # NOW.md@003ad22 8w; unverified research/L1-alphadefect-training-volume.md; tiled T=1, all ends: no T-GAE.
            stats["fraction_of_mac_interval"] = stats["ms_per_decision"] * 188 / 1000
            stats["fraction_of_five_machine_interval"] = stats["ms_per_decision"] * 858 / 1000
            json.dumps(stats, allow_nan=False)
            row.update(stats)
        except Exception as error:  # noqa: BLE001 - keep the completed samples on summary failure
            row.update(error=f"{type(error).__name__}: {error}", partial_samples_ms=samples)
    return {"case": asdict(case), "results": list(rows.values())}


def main_checkout():
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return ROOT
    return Path(common.strip()).parent


def path_key(path):
    real = os.path.normcase(os.path.realpath(path))
    # Darwin's normcase preserves case even on case-insensitive APFS.
    return Path(real.casefold() if sys.platform == "darwin" else real)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--devices", default=None)
    cli.add_argument("--threads", default="1,4,8")
    cli.add_argument("--models", default=MODELS)
    cli.add_argument("--reps", type=int, default=5)
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--overwrite", action="store_true")
    args = cli.parse_args()
    out = args.out.resolve()
    key = path_key(out)
    if any(
        key.is_relative_to(path_key(root / sub))
        for root in (ROOT, main_checkout())
        for sub in ("env/runs", "env/golden", "game")
    ):
        cli.error(f"protected output path: {out}")
    if not out.parent.is_dir() or (out.exists() and (not args.overwrite or not out.is_file())):
        cli.error(f"invalid output path or overwrite required: {out}")
    available = {"cpu": True, "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    devices = args.devices.split(",") if args.devices is not None else [d for d in available if available[d]]
    threads = list(map(int, args.threads.split(",")))
    dims = [tuple(map(int, m.split(":"))) for m in args.models.split(",")]
    if args.reps < 1 or min(threads) < 1 or set(devices) - {"cpu", "mps", "cuda"}:
        cli.error("invalid devices, threads or repetitions")
    if len(set(devices)) != len(devices) or len(set(threads)) != len(threads):
        cli.error("duplicate devices or threads")
    for device in devices:
        if not available[device]:
            cli.error(f"requested device unavailable: {device}")
    if args.quick:
        dims, threads, args.reps = [(8, 1, 2)], [1], 1
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    report = {
        "machine": metadata(),
        "config": {"devices": devices, "threads": threads, "models": dims, "reps": args.reps, "quick": args.quick},
        "probes": {d: probe(d) for d in devices},
        "agreement": [],
        "timings": [],
        "environment_ms": {"mac_aggregate": 1000 / 188, "mac_worker": 8000 / 188, "five_aggregate": 1000 / 858},
    }
    configs = [(d, t) for d in devices if available[d] for t in (threads if d == "cpu" else [1])]
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1" and "mps" in devices:
        cli.error("restart with MPS CPU fallback disabled to measure MPS")
    report["strict_timing"] = {d: report["probes"][d] == "passed" for d in devices}
    report["parameters_at_32_slots"] = {
        str(m): sum(p.numel() for p in network(SHAPES[1], m).parameters()) for m in dims
    }
    matrix = sorted(cases(dims, args.quick), key=lambda c: (bool(c.size), c.dims[0] != 128, c.size))
    report["planned_cases"] = len(matrix)
    report["arguments"] = sys.argv[1:]
    if not configs:
        cli.error(f"no requested device is available: {report['probes']}")
    for case in matrix:
        if case.batch in (1, 2) and not case.mixed and case.mode == "greedy_forward":
            for device in dict(configs):
                torch.use_deterministic_algorithms(report["strict_timing"][device])
                entry = {"shape": case.shape, "dims": case.dims, "device": device}
                try:
                    comparison = agreement(case.shape, case.dims, device)
                    json.dumps(comparison, allow_nan=False)
                    entry.update(comparison)
                except Exception as error:  # noqa: BLE001 - record each failed case and continue the matrix
                    entry["error"] = f"{type(error).__name__}: {error}"
                report["agreement"].append(entry)
        try:
            timing = measure(case, configs, args.reps, report["probes"])
        except Exception as error:  # noqa: BLE001 - retain unexpected matrix-level failures
            failure = {"error": f"{type(error).__name__}: {error}", "partial_samples_ms": None}
            timing = {"case": asdict(case), "results": [timing_row(key) | failure for key in configs]}
        report["timings"].append(timing)
        report["failed_timings"] = sum("error" in row for t in report["timings"] for row in t["results"])
        report["failed_agreements"] = sum("error" in entry for entry in report["agreement"])
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False, mode="w", encoding="utf-8") as stream:
            tmp = Path(stream.name)
            try:
                json.dump(report, stream, allow_nan=False, indent=2)
                stream.close()
                if args.overwrite or len(report["timings"]) > 1:
                    tmp.replace(out)
                else:
                    os.link(tmp, out)
            finally:
                tmp.unlink(missing_ok=True)
    print(f"{len(report['timings'])} cases; strict probes {report['probes']}; {args.out}")


if __name__ == "__main__":
    main()
