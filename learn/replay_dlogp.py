"""Replay visible decisions in bounded batches in a single process.

On the PC wrap the command in systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0.
Use the training run's timing lock and CUBLAS_WORKSPACE_CONFIG=:4096:8 on CUDA. Only the final policy
selects the reference action, even when an earlier checkpoint assigns another action higher odds.
"""

import argparse
import gc
import json
import math
import resource
import subprocess
import sys
import time
from array import array
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "env"))
from ftlenv import candidates, kinds, visible

from learn import check2_runner as runner
from learn import encode, model, ppo, priors
from learn.fight import HIDDEN_WIDTH

ADVANCES = ("advance_event", "advance_short")
MODES = {"greedy": "ppo-ge0", "sampled": "ppo-ge0-sampled"}
PATH_EFFICIENCY_THRESHOLD = 0.60


def kl_divergence(lp_trained, lp_init, offered):
    trained, init = lp_trained.double(), lp_init.double()
    return torch.where(offered, trained.exp() * (trained - init), 0.0).sum(dim=-1)


def spearman_rho(xs, ys):
    """Pearson correlation of average ranks, including ties."""

    def ranks(values):
        order = np.argsort(values)
        sorted_values = np.asarray(values)[order]
        _, indices, counts = np.unique(sorted_values, return_inverse=True, return_counts=True)
        result = np.empty(len(values), dtype=np.float64)
        result[order] = (np.cumsum(counts) - (counts + 1) / 2)[indices]
        return result - result.mean()

    if len(xs) != len(ys):
        raise ValueError("rank series have different lengths")
    if len(xs) < 2:
        return None
    x, y = ranks(xs), ranks(ys)
    denom = math.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / denom if denom else None


def summarize_values(arr):
    values = np.asarray(arr, dtype=np.float64)
    if not values.size:
        return dict.fromkeys(("mean", "p10", "median", "p90")) | {"n": 0}
    lo, median, hi = np.percentile(values, (10, 50, 90))
    return {"n": len(values), "mean": float(values.mean()), "p10": float(lo), "median": float(median), "p90": float(hi)}


def summarize_logps(li, lt):
    init, trained = np.asarray(li, dtype=np.float64), np.asarray(lt, dtype=np.float64)
    if init.shape != trained.shape:
        raise ValueError("log probability series have different lengths")
    return {
        "n": len(init),
        "dlogp": summarize_values(trained - init),
        "logp_init": summarize_values(init),
        "logp_trained": summarize_values(trained),
        "prob_init": summarize_values(np.exp(init)),
        "prob_trained": summarize_values(np.exp(trained)),
    }


@dataclass
class FrameInfo:
    pick: int
    forced: bool
    event: bool
    offers: tuple


class Logps:
    """Parallel compact arrays of selected log probabilities."""

    def __init__(self):
        self.init = array("d")
        self.trained = array("d")

    def add(self, li, lt, action):
        self.init.append(li[action])
        self.trained.append(lt[action])

    def summary(self, mask=None):
        if mask is None:
            return summarize_logps(self.init, self.trained)
        return summarize_logps(np.asarray(self.init)[mask], np.asarray(self.trained)[mask])


class ModeAccumulator:
    COMBAT = 1
    MULTI = 2
    AGREES_INIT = 4
    AGREES_FINAL = 8

    def __init__(self, *, trajectory=False):
        self.trajectory = trajectory
        self.nonforced = Logps()
        self.flags = bytearray()
        self.picks = {key: (Counter(), Counter()) for key in (0, self.COMBAT, self.MULTI)}
        self.forced = {k: Logps() for k in ADVANCES}
        self.forced_init_agree = self.forced_final_agree = 0
        self.missing_adv = 0
        self.match = self.mismatch = self.bs1_mismatch = 0

    def add(self, info, li, lt, ti, tt, tf):
        if info.forced:
            advances = {off["type"]: i for i, off in enumerate(info.offers) if off["type"] in ADVANCES}
            if not all(k in advances for k in ADVANCES):
                self.missing_adv += 1
                return
            for k in ADVANCES:
                self.forced[k].add(li, lt, advances[k])
            self.forced_init_agree += int(ti == tt)
            self.forced_final_agree += int(tf == tt)
            return
        self.nonforced.add(li, lt, tf)
        flags = (self.COMBAT if not info.event else 0) | (self.MULTI if len(info.offers) > 1 else 0)
        self.flags.append(flags | (self.AGREES_INIT if ti == tt else 0) | (self.AGREES_FINAL if tf == tt else 0))
        if not self.trajectory:
            init_pick, trained_pick = (
                json.dumps(info.offers[i], sort_keys=True, separators=(",", ":")) for i in (ti, tt)
            )
            for key, (init_counts, trained_counts) in self.picks.items():
                if not key or flags & key:
                    init_counts[init_pick] += 1
                    trained_counts[trained_pick] += 1

    def agreement(self, n, init, final):
        fraction = init / n if n else None
        if self.trajectory:
            return {"top1_agree_with_init_frac": fraction, "top1_agree_with_final_frac": final / n if n else None}
        return {"top1_agree_count": init, "top1_agree_frac": fraction}

    def subset(self, key):
        flags = np.frombuffer(self.flags, dtype=np.uint8)
        mask = (flags & key) != 0 if key else None
        out = self.nonforced.summary(mask)
        if mask is not None:
            flags = flags[mask]
        out.update(
            self.agreement(
                len(flags),
                int(np.count_nonzero(flags & self.AGREES_INIT)),
                int(np.count_nonzero(flags & self.AGREES_FINAL)),
            )
        )
        if not self.trajectory:
            init_picks, trained_picks = self.picks[key]
            out.update(top5_init_picks=init_picks.most_common(5), top5_trained_picks=trained_picks.most_common(5))
        return out

    def summary(self, *, greedy=False):
        forced = {k: v.summary() for k, v in self.forced.items()}
        n = forced["advance_event"]["n"]
        forced.update(
            n=n, missing_adv=self.missing_adv, **self.agreement(n, self.forced_init_agree, self.forced_final_agree)
        )
        result = {"forced": forced}
        if self.trajectory:
            result["nonforced_all_final_top1"] = self.subset(0)
            result["nonforced_combat_final_top1"] = self.subset(self.COMBAT)
        else:
            result["nonforced_all"] = self.subset(0)
            result["nonforced_combat_no_event"] = self.subset(self.COMBAT)
            result["nonforced_multi_offer"] = self.subset(self.MULTI)
        if greedy:
            result.update(
                batch_argmax_match_recorded=self.match,
                batch_argmax_mismatch_recorded=self.mismatch,
                bs1_argmax_mismatch_recorded=self.bs1_mismatch,
            )
        return result


class TrajectoryAccumulator:
    def __init__(self):
        self.actions = ModeAccumulator(trajectory=True)
        self.kl = array("d")
        self.flags = bytearray()

    def add(self, info, li, lt, ti, tt, tf, kl):
        self.kl.append(kl)
        self.flags.append(2 if info.forced else int(not info.event))
        self.actions.add(info, li, lt, ti, tt, tf)

    def summary(self):
        flags = np.frombuffer(self.flags, dtype=np.uint8)
        values = np.asarray(self.kl)
        return self.actions.summary() | {
            "kl_all": summarize_values(values),
            "kl_nonforced_combat": summarize_values(values[flags == 1]),
            "kl_forced": summarize_values(values[flags == 2]),
        }


def path_efficiency(medians):
    """Return |d_K - d_0| / sum_i |d_{i+1} - d_i| anchored at d_0 = 0 (init), or None if undefined."""
    if not medians or any(m is None or not math.isfinite(m) for m in medians):
        return None
    series = [0.0, *(float(m) for m in medians)]
    length = math.fsum(abs(b - a) for a, b in pairwise(series))
    return abs(series[-1] - series[0]) / length if length > 0.0 else None


CRITERION_FRAME_ARM = "init-sampled"
CRITERION_SIGN_START = 300


def criterion_frame_set(arm, max_episodes, sign_start):
    """Whether a trajectory run scores the fixed frame set the criterion names: every init-sampled episode
    (frames that do not depend on training) with the sign window from u300."""
    return arm == CRITERION_FRAME_ARM and max_episodes == 0 and sign_start == CRITERION_SIGN_START


def direction_summary(checkpoints, sign_start):
    updates = [c["update"] for c in checkpoints]
    if any(type(u) is not int or u <= 0 for u in updates) or any(b <= a for a, b in pairwise(updates)):
        raise ValueError("checkpoints must have strictly increasing positive integer updates")
    means = [c["kl_nonforced_combat"]["mean"] for c in checkpoints]
    combat_medians = [c["nonforced_combat_final_top1"]["dlogp"]["median"] for c in checkpoints]
    forced_adv_medians = [c["forced"]["advance_event"]["dlogp"]["median"] for c in checkpoints]
    combat_efficiency = path_efficiency(combat_medians)
    forced_adv_efficiency = path_efficiency(forced_adv_medians)
    window = [c for c in checkpoints if c["update"] >= sign_start]
    medians = [c["nonforced_combat_final_top1"]["dlogp"]["median"] for c in window]
    sign = "mixed_or_zero"
    if medians and all(m is not None and m > 0 for m in medians):
        sign = "positive"
    elif medians and all(m is not None and m < 0 for m in medians):
        sign = "negative"
    one_sign = sign != "mixed_or_zero"
    efficiency_met = combat_efficiency is not None and combat_efficiency >= PATH_EFFICIENCY_THRESHOLD
    return {
        "updates": updates,
        "kl_combat_means": means,
        "kl_final_gt_first": bool(means and means[-1] is not None and means[0] is not None and means[-1] > means[0]),
        "kl_adjacent_increases": sum(a is not None and b is not None and b > a for a, b in pairwise(means)),
        "kl_adjacent_total": max(0, len(means) - 1),
        "kl_spearman_rho": spearman_rho(updates, means) if None not in means else None,
        "dlogp_combat_medians": combat_medians,
        "dlogp_combat_path_efficiency": combat_efficiency,
        "dlogp_combat_path_efficiency_intervals": len(combat_medians),
        "dlogp_combat_path_efficiency_met": efficiency_met,
        "forced_advance_event_medians": forced_adv_medians,
        "forced_advance_event_path_efficiency": forced_adv_efficiency,
        "sign_window_updates": [c["update"] for c in window],
        "dlogp_combat_medians_window": medians,
        "dlogp_combat_single_nonzero_sign": one_sign,
        "dlogp_combat_sign": sign,
        "direction_consistency_met": efficiency_met and one_sign,
    }


def peak_rss_mib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def guard_rss(limit):
    if sys.platform.startswith("linux"):
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        rss = pages * resource.getpagesize() / 1024**2
    else:
        rss = peak_rss_mib()
    if rss > limit:
        raise MemoryError(f"RSS {rss:.1f} MiB exceeds {limit} MiB")


def gpu_used_mib():
    """Query whole-GPU memory passively so pre-lock checks never initialize a CUDA context."""
    wsl = Path("/usr/lib/wsl/lib/nvidia-smi")
    smi = str(wsl) if wsl.exists() else "nvidia-smi"
    out = subprocess.check_output(
        [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    return float(out.splitlines()[0].strip())


def guard_vram(args):
    if args.device == "cpu":
        return None
    used = gpu_used_mib()
    if not math.isfinite(used) or used < 0 or used >= args.vram_guard_mib:
        raise RuntimeError(f"VRAM {used} MiB exceeds guard {args.vram_guard_mib} MiB")
    return used


def episode_frames(path, start_n, schema, bundle, summary):
    hist, chosen = encode.initial_history(), None

    def decision(rec):
        nonlocal hist, chosen
        ask = rec["asking"]
        obs = visible.mask(rec["raw"], heard=rec.get("heard"), asking=ask)
        # The game calls the visible digest "seen"; exported records can use "digest".
        digests = [rec[k] for k in ("seen", "digest") if k in rec]
        if digests and set(digests) != {visible.digest(obs)}:
            raise ValueError(f"{path} decision {rec['n']}: visible digest differs")
        enc = encode.encode_decision(
            obs, candidates.candidates(obs), bundle, history=hist, schema=schema, chosen_action=chosen
        )
        if isinstance(enc, encode.NonDecision) or len(rec["actions"]) != 1:
            raise ValueError(f"{path} decision {rec['n']}: expected a single recorded action")
        pick = enc.offers.index(rec["actions"][0])
        hist, chosen = enc.history, encode.chosen_triple(enc.index, enc.offers[pick])
        return enc.frame, FrameInfo(pick, ask["requests"] == 0, obs["event"] is not None, enc.offers)

    next_n = start_n
    closing = None
    for rec in kinds.rows(path, take=(kinds.MIXED,)):
        closing = rec.get("summary")
        if "n" in rec and rec["n"] >= start_n:
            if rec["n"] != next_n:
                raise ValueError(f"{path}: expected decision {next_n}, found {rec['n']}")
            next_n += 1
            yield decision(rec)
    if closing != summary or ("decisions" in summary and summary["decisions"] != next_n):
        raise ValueError(f"{path}: decisions or closing summary differ from folder summary")


def score_policy(net, seen):
    scores = net.scores(seen).double()
    if not torch.isfinite(scores[seen.offered]).all():
        raise ValueError("nonfinite offered score")
    offered = scores.masked_fill(~seen.offered, -torch.inf)
    logs = offered if getattr(net, "two_stage", False) else offered.log_softmax(dim=-1)
    return logs, offered.argmax(dim=-1).cpu().tolist()


@dataclass
class Policies:
    init: model.Net
    init_sha: str
    nets: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@torch.inference_mode()
def score_chunk(chunk, policies, accumulators, *, trajectory, greedy, device):
    seen = model.see([frame for frame, _ in chunk], policies.init.schema).to(device)
    init, ti = score_policy(policies.init, seen)
    final_update = max(policies.nets)
    final_net = policies.nets[final_update]
    final, tf = score_policy(final_net, seen)
    li = init.cpu().numpy()
    for update, net in policies.nets.items():
        trained, tt = (final, tf) if update == final_update else score_policy(net, seen)
        lt = trained.cpu().numpy()
        acc = accumulators[update]
        kl = kl_divergence(trained, init, seen.offered).cpu().tolist() if trajectory else None
        for i, (frame, info) in enumerate(chunk):
            if trajectory:
                acc.add(info, li[i], lt[i], ti[i], tt[i], tf[i], kl[i])
            else:
                acc.add(info, li[i], lt[i], ti[i], tt[i], tf[i])
                if greedy:
                    if tt[i] == info.pick:
                        acc.match += 1
                    else:
                        acc.mismatch += 1
                        acc.bs1_mismatch += ppo.best(net, frame) != info.pick


def unique(events, kind, **fields):
    matches = [e for e in events if e["event"] == kind and all(e.get(k) == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one {kind} event for {fields}, got {len(matches)}")
    return matches[0]


def load_policies(args, pair, schema, bundle, events, config):
    if ("readout" in config) != ("two_stage" in config):
        raise ValueError("launch config has partial readout/two_stage metadata")
    readout = config.get("readout", "mean")
    two_stage = config.get("two_stage", False)
    if readout not in model.VALID_READOUTS or type(two_stage) is not bool:
        raise ValueError("invalid readout or two_stage in launch config")

    def new_net():
        return model.Net(schema, width=128, layers=4, heads=4, priors=bundle, readout=readout, two_stage=two_stage)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(pair)
        init = new_net()
    sha = runner.state_hash(init)
    training = unique(events, "training", pair=pair, arm="ppo-ge0")
    if ("readout" in training) != ("two_stage" in training):
        raise ValueError(f"pair {pair}: training event has partial readout/two_stage metadata")
    if (readout != "mean" or two_stage) and ("readout" not in training or "two_stage" not in training):
        raise ValueError(f"pair {pair}: training event missing readout or two_stage metadata")
    if "readout" in training and (type(training["readout"]) is not str or training["readout"] != readout):
        raise ValueError(f"pair {pair}: training event readout differs from launch config")
    if "two_stage" in training and (type(training["two_stage"]) is not bool or training["two_stage"] != two_stage):
        raise ValueError(f"pair {pair}: training event two_stage differs from launch config")
    if not args.skip_state_hash_check and sha != training["init_sha256"]:
        raise ValueError(f"pair {pair}: init state hash differs")
    policies = Policies(init.to(args.device).eval(), sha)
    total = config["updates"]
    if type(total) is not int or total < 1:
        raise ValueError("invalid updates in launch config")
    checkpoints = []
    if args.analysis == "trajectory":
        snapshots = [e for e in events if e["event"] == "checkpoint_snapshot" and e["pair"] == pair]
        every = config.get("checkpoint_every")
        if every is not None and (type(every) is not int or every < 1):
            raise ValueError("invalid checkpoint_every in launch config")
        expected = list(range(every, total, every)) if every is not None else []
        updates = [e["update"] for e in snapshots]
        if any(type(u) is not int for u in updates) or sorted(updates) != expected:
            raise ValueError(f"pair {pair}: snapshot updates differ from launch config")
        for ev in sorted(snapshots, key=lambda e: e["update"]):
            if ev["arm"] != "ppo-ge0":
                raise ValueError("unexpected snapshot arm")
            u = ev["update"]
            checkpoints.append((u, runner.snapshot_path(args.state_dir, "ppo-ge0", pair, u), ev))
    checkpoints.append(
        (
            total,
            args.state_dir / "weights" / f"ppo-ge0-p{pair}.pt",
            unique(events, "checkpoint", pair=pair, arm="ppo-ge0"),
        )
    )
    for u, path, ev in checkpoints:
        guard_rss(args.max_rss_mib)
        state, digest, sha = runner.load_checkpoint(
            path,
            ev,
            pair,
            bundle.bundle_id,
            schema.digest(),
            update=u if u != total else None,
            check_hash=not args.skip_state_hash_check,
            readout=readout,
            two_stage=two_stage,
        )
        net = new_net()
        net.load_state_dict(state)
        del state
        if not args.skip_state_hash_check and runner.state_hash(net) != sha:
            raise ValueError(f"{path}: loaded network state hash differs")
        policies.nets[u] = net.to(args.device).eval()
        policies.metadata[u] = {"update": u, "path": str(path), "file_sha256": digest, "state_sha256": sha}
    return policies


def folder_summaries(folder, starts, event):
    path = kinds.summary_file(folder)
    digest = runner.file_hash(path)
    if digest != event["summary_sha256"]:
        raise ValueError(f"{folder}: summary_sha256 differs")
    summaries = {}
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            summary = json.loads(line)
            seed = summary["seed"]
            if seed in summaries or str(seed) not in starts:
                raise ValueError(f"{folder}: duplicate or unexpected seed {seed}")
            summaries[seed] = summary
    if len(summaries) != len(starts):
        raise ValueError(f"{folder}: missing seed summaries")
    return digest, summaries


def scan(args, pair, arm, policies, selected, events, bundle):
    trajectory = args.analysis == "trajectory"
    greedy = not trajectory and arm == MODES["greedy"]
    accs = {u: TrajectoryAccumulator() if trajectory else ModeAccumulator() for u in policies.nets}
    hashes = {}
    episodes = count = 0
    starts = selected["starts"]
    final = policies.metadata[max(policies.metadata)]
    expected_net = {"init-sampled": policies.init_sha, "uniform-v2": None}.get(arm, final["state_sha256"])
    for branch in (0, 1):
        if args.max_episodes and episodes == args.max_episodes:
            break
        name = runner.eval_name(args.experiment, arm, pair, branch)
        folder = args.runs_dir / name
        ev = unique(events, "eval_folder", name_of_run=name, arm=arm, branch=branch, pair=pair)
        hashes[name], summaries = folder_summaries(folder, starts, ev)
        if not args.skip_state_hash_check and ev["net_sha256"] != expected_net:
            raise ValueError(f"{name}: net_sha256 differs")
        for seed in sorted(map(int, starts)):
            path = folder / f"{seed}.jsonl.gz"
            frames = episode_frames(path, int(starts[str(seed)]), policies.init.schema, bundle, summaries[seed])
            episode_count = 0
            while chunk := list(islice(frames, args.batch_size)):
                guard_rss(args.max_rss_mib)
                score_chunk(chunk, policies, accs, trajectory=trajectory, greedy=greedy, device=args.device)
                episode_count += len(chunk)
                del chunk
                guard_rss(args.max_rss_mib)
            if not episode_count:
                raise ValueError(f"{path}: no post-fixture decisions")
            count += episode_count
            episodes += 1
            if args.max_episodes and episodes == args.max_episodes:
                break
    result = {"episodes": episodes, "frames": count, "eval_summary_sha256": hashes}
    if trajectory:
        checkpoints = [policies.metadata[u] | acc.summary() for u, acc in accs.items()]
        summary = direction_summary(checkpoints, args.sign_start)
        if not criterion_frame_set(arm, args.max_episodes, args.sign_start):
            # Only the full init-sampled frame set with the u300 sign window is what the criterion names.
            summary["direction_consistency_met"] = None
        result.update(checkpoints=checkpoints, direction_summary=summary)
    else:
        result.update(checkpoint=final, **accs[final["update"]].summary(greedy=greedy))
    return result


def analyze(args):
    events_path = args.state_dir / "events.jsonl"
    with events_path.open(encoding="utf-8") as lines:
        events = [
            ev
            for line in lines
            if (ev := json.loads(line))["event"]
            in ("launch", "selected", "training", "checkpoint", "checkpoint_snapshot", "eval_folder")
        ]
    launch = unique(events, "launch", exp=args.experiment)
    selected = unique(events, "selected")
    bundle = priors.load_bundle(args.bundle)
    bundle.verify()
    schema = encode.schema(bundle, hidden=HIDDEN_WIDTH)
    if (selected["bundle_id"], selected["schema_digest"]) != (bundle.bundle_id, schema.digest()):
        raise ValueError("selected bundle_id or schema_digest differs")
    report = args.state_dir / "report.json"
    result = {
        "analysis": args.analysis,
        "experiment": args.experiment,
        "batch_size": args.batch_size,
        "single_process_streaming": True,
        "device": args.device,
        "skip_state_hash_check": args.skip_state_hash_check,
        "frame_arm": args.frame_arm,
        "max_episodes": args.max_episodes,
        "sign_start": args.sign_start,
        "max_rss_mib": args.max_rss_mib,
        "vram_guard_mib": args.vram_guard_mib,
        "script_sha256": runner.file_hash(__file__),
        "events_sha256": runner.file_hash(events_path),
        "report_sha256": runner.file_hash(report) if report.exists() else None,
        "priors_manifest_sha256": runner.file_hash(args.bundle / "manifest.json"),
        "priors_matrix_sha256": runner.file_hash(args.bundle / "matrix.f32"),
        "pairs": {},
    }
    for pair in args.pairs:
        entry = {}
        modes = {"trajectory": args.frame_arm} if args.analysis == "trajectory" else {k: MODES[k] for k in args.modes}
        for mode, arm in modes.items():
            policies = load_policies(args, pair, schema, bundle, events, launch["config"])
            entry["init_sha256"] = policies.init_sha
            entry[mode] = scan(args, pair, arm, policies, selected, events, bundle)
            del policies
            gc.collect()
            runner.release_cuda_cache(args.device)
            guard_rss(args.max_rss_mib)
        result["pairs"][str(pair)] = entry
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", choices=("eval-replay", "trajectory"), default="eval-replay")
    p.add_argument("--repo", type=Path, default=runner.ROOT)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--experiment", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--lock", type=Path)
    p.add_argument("--pairs", default="0,1,2")
    p.add_argument("--modes", default="greedy,sampled")
    p.add_argument(
        "--frame-arm", choices=("init-sampled", "uniform-v2", "ppo-ge0-sampled", "ppo-ge0"), default="init-sampled"
    )
    p.add_argument("--sign-start", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-rss-mib", type=float, default=2500.0)
    p.add_argument("--vram-guard-mib", type=float, default=3500)
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument(
        "--skip-state-hash-check", action="store_true", help="Allow platform-dependent state hashes in dry tests"
    )
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.max_episodes < 0:
        p.error("batch-size must be positive and max-episodes nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.max_rss_mib, args.vram_guard_mib)):
        p.error("memory limits must be positive and finite")
    args.pairs = [int(n) for n in args.pairs.split(",")]
    args.modes = [mode.strip() for mode in args.modes.split(",")]
    if min(args.pairs) < 0 or len(set(args.pairs)) != len(args.pairs) or not set(args.modes) <= MODES.keys():
        p.error("invalid pairs or modes")
    args.state_dir = args.state_dir.resolve()
    args.runs_dir = args.runs_dir or args.repo / "env" / "runs"
    args.bundle = args.bundle or args.repo / "data" / "priors"
    lock = args.lock or (
        Path("~/ftl-remote/timing.lock") if args.device == "cuda" else args.state_dir.with_suffix(".lock")
    )
    started = time.monotonic()
    pre = guard_vram(args)
    with runner.TimingLock(lock, info={"purpose": "replay_dlogp", "device": args.device}):
        locked = guard_vram(args)
        guard_rss(args.max_rss_mib)
        ppo.pin()
        assert ppo.pinned(args.device)
        result = analyze(args)
        result.update(
            vram_preflight_mib=pre,
            vram_locked_mib=locked,
            vram_end_mib=gpu_used_mib() if args.device == "cuda" else None,
            peak_rss_mib=peak_rss_mib(),
            wall_s=time.monotonic() - started,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        runner._write_json_atomic(args.out, result)


if __name__ == "__main__":
    main()
