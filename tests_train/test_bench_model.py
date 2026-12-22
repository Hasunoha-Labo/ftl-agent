"""Check synthetic inputs, timed work, units, failure records and CLI output protection."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ppo import Table, four
from test_probes import number

from learn import layout, ppo
from scripts import bench_model as bench


def test_synthetic_frames():
    spec = bench.schema(32)
    for frame in bench.frames((160, 32, 270), 2, True):
        assert frame.made == spec.digest()
        assert frame.values.shape == (len(frame.kinds), spec.slots)
        assert set(np.unique(frame.states)) == {layout.KNOWN, layout.UNKNOWN, layout.NOT_APPLICABLE}
        assert np.all((frame.owners >= -1) & (frame.owners < np.arange(len(frame.kinds))))
        for refs in (frame.first, frame.second):
            assert np.all((refs >= 0) & (refs < len(frame.kinds)))
    assert len(frame.acts) == 1
    net = bench.network((160, 32, 270), (128, 4, 4))
    assert sum(p.numel() for p in net.parameters()) == 1592195


@pytest.mark.parametrize("samples", [[], [0.0], [float("nan")], [float("inf")], [float("-inf")]])
def test_nonfinite_or_missing_times_fail(samples):
    with pytest.raises(ValueError, match="latency"):
        bench.summary(samples, 8)


def test_short_final_chunk_counts_each_decision_once():
    # Only the final decision moved. Group means are 0 and 4; the four-row mean is 1.
    net = Table()
    batch = four(torch.tensor([0.0, 0.0, 0.0, 4.0]) - torch.log(torch.tensor(2.0)), [1.0] * 4)
    assert number(ppo.moved(net, batch), "full movement") == 1.0
    assert number(ppo.moved(net, batch, 3), "chunked movement") == 1.0, "four rows must have equal weight"


def test_quick_command(tmp_path):
    path = tmp_path / "smoke.json"
    subprocess.run(
        [sys.executable, "scripts/bench_model.py", "--quick", "--devices", "cpu", "--out", str(path)],
        cwd=bench.ROOT,
        check=True,
    )
    data = json.loads(path.read_text())
    assert data["probes"]["cpu"] == "passed"
    assert data["agreement"][0]["pick_mismatches"] == 0
    paths = set()
    for result in data["timings"]:
        (row,) = result["results"]
        assert number(row["median_ms"], "time") > 0
        paths.add(result["case"]["path"])
        if result["case"]["path"] == "rollback":
            assert row["last_update"]["share"] == 0
    assert paths == {"", "bounded", "rollback", "unbounded"}


CASE = bench.Case((6, 4, 4), (8, 1, 2), 2, "greedy_forward")


def test_timed_region_and_units(monkeypatch):
    events = []
    clock = iter([1.0, 1.125])

    def prepare(_case, _device):
        events.append("prepare")
        return lambda: events.append("work")

    def now():
        events.append("clock")
        return next(clock)

    monkeypatch.setattr(bench, "prepare", prepare)
    monkeypatch.setattr(bench, "sync", lambda d: events.append(("sync", d)))
    monkeypatch.setattr(bench.time, "perf_counter", now)
    ms, _, gpu, _ = bench.timed(CASE, "mps")
    assert events == ["prepare", ("sync", "mps"), "clock", "work", ("sync", "mps"), "clock"]
    assert ms == 125.0 and gpu is None
    assert bench.summary([2.0], 8)["decisions_per_second"] == 4000.0


@pytest.fixture
def _local_workers(monkeypatch):
    monkeypatch.setattr(bench, "ProcessPoolExecutor", lambda *_a, **_kw: ThreadPoolExecutor(1))


def test_measure_discards_warmup_and_configures_trial(_local_workers, monkeypatch):
    calls = []

    def timed(case, device):
        calls.append((case, device, torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()))
        return len(calls), 10, None, None

    monkeypatch.setattr(bench, "timed", timed)
    (row,) = bench.measure(CASE, [("cpu", 2)], 2, {"cpu": "refused"})["results"]
    assert calls == [(CASE, "cpu", 2, False)] * 3
    assert row["samples_ms"] == [2, 3]


@pytest.mark.parametrize(
    "failure", [NotImplementedError, FloatingPointError, ValueError, RuntimeError, BrokenProcessPool]
)
def test_measure_keeps_partial_samples(_local_workers, monkeypatch, failure):
    times = iter([99, 2])

    def trial(*_):
        try:
            return next(times), 15, None, None
        except StopIteration:
            raise failure("injected") from None

    monkeypatch.setattr(bench, "trial", trial)
    rows = bench.measure(CASE, [("cpu", 1)], 2, {"cpu": "passed"})["results"]
    assert [row.get("error") for row in rows] == [f"{failure.__name__}: injected"]
    row = rows[0]
    assert row["partial_samples_ms"] == [2]
    assert row["peak_rss_bytes"] == 15 and row["peak_cuda_bytes"] is None


def test_main_keeps_failed_cases_and_agreements(_local_workers, monkeypatch, tmp_path):
    def fail(*_):
        raise RuntimeError("forced rollback missed")

    path = tmp_path / "report.json"
    neighbor = path.with_suffix(".tmp")
    neighbor.write_text("keep")
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(path), "--quick", "--devices", "cpu"])
    monkeypatch.setattr(bench, "cases", lambda *_: [CASE, CASE])
    measure = bench.measure

    def measured(*args):
        if len(timings) == 1:
            raise ValueError("pool shutdown")
        timings.append(True)
        return measure(*args)

    timings = []
    monkeypatch.setattr(bench, "measure", measured)
    monkeypatch.setattr(bench, "trial", fail)
    monkeypatch.setattr(bench, "agreement", fail)
    bench.main()
    report = json.loads(path.read_text())
    assert report["failed_agreements"] == report["failed_timings"] == 2
    for index, (entry, timing) in enumerate(zip(report["agreement"], report["timings"], strict=True)):
        (row,) = timing["results"]
        assert "forced rollback missed" in entry["error"]
        assert ("pool shutdown" if index else "forced rollback missed") in row["error"]
        assert row["partial_samples_ms"] == (None if index else [])
        assert row["peak_rss_bytes"] is row["peak_cuda_bytes"] is None
    assert report["environment_ms"] == {
        "mac_aggregate": 1000 / 188,
        "mac_worker": 8000 / 188,
        "five_aggregate": 1000 / 858,
    }
    assert neighbor.read_text() == "keep"
    assert report["config"] == {"devices": ["cpu"], "threads": [1], "models": [[8, 1, 2]], "reps": 1, "quick": True}


def test_probe_reports_failure_and_rollback_is_checked(monkeypatch):
    monkeypatch.setattr(bench, "timed", lambda *_: (_ for _ in ()).throw(NotImplementedError("missing op")))
    assert "missing op" in bench.probe("cpu")
    work = bench.prepare(replace(CASE, size=8, path="rollback"), "cpu")
    monkeypatch.setattr(ppo, "update", lambda *_: {"share": 1.0})
    with pytest.raises(RuntimeError, match="forced rollback missed"):
        work()


def test_agreement_detects_changed_device_picks(monkeypatch):
    to = bench.model.Net.to

    def shifted(net, device):
        other = to(net, device)
        original = other.scores
        other.scores = lambda seen: (-original(seen)).masked_fill(~seen.offered, -float("inf"))
        return other

    monkeypatch.setattr(bench.model.Net, "to", shifted)
    result = bench.agreement(CASE.shape, CASE.dims, "cpu")
    assert result["max_logit_diff"] > 0
    assert result["pick_mismatches"] > 0 and result["first_diff"] == 0


@pytest.mark.parametrize(
    "argument",
    [
        "existing",
        "missing/file",
        "game/file",
        "env/golden/file",
        "env/runs/file",
        "env/runs/missing/file",
        "main/env/runs/file",
        "main/env/golden/file",
        "main/game/file",
        "ENV/RUNS/file",
        "--devices=cpu,cpu",
        "--threads=1,1",
        "--devices=cuda",
    ],
)
def test_cli_refuses_before_measuring(monkeypatch, tmp_path, argument, capsys):
    lane = tmp_path / "lane"
    main = tmp_path / "main"
    for root in (lane, main):
        for folder in ("game", "env/runs", "env/golden"):
            (root / folder).mkdir(parents=True)
    if not (lane / "ENV").exists():
        (lane / "ENV").symlink_to(lane / "env", target_is_directory=True)
        (lane / "env/RUNS").symlink_to(lane / "env/runs", target_is_directory=True)
    monkeypatch.setattr(bench, "ROOT", lane)
    monkeypatch.setattr(bench, "main_checkout", lambda: main)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    (lane / "existing").touch()
    root = tmp_path if argument.startswith("main/") else lane
    path = root / (argument if not argument.startswith("--") else "out")
    options = [argument] if argument.startswith("--") else ["--overwrite"] if argument.endswith("/file") else []
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(path), *options])
    monkeypatch.setattr(bench, "probe", lambda *_: pytest.fail("validation must precede probes"))
    with pytest.raises(SystemExit) as error:
        bench.main()
    assert error.value.code != 0
    if argument.endswith("/file") and argument != "missing/file":
        assert "protected output path" in capsys.readouterr().err


def test_pool_shutdown_failure_keeps_measured_samples(monkeypatch):
    class Worker(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            super().shutdown(*args, **kwargs)
            raise RuntimeError("shutdown failed")

    monkeypatch.setattr(bench, "ProcessPoolExecutor", lambda *_a, **_kw: Worker(1))
    monkeypatch.setattr(bench, "trial", lambda *_: (2, 15, None, None))
    (row,) = bench.measure(CASE, [("cpu", 1)], 2, {"cpu": "passed"})["results"]
    assert "shutdown failed" in row["error"]
    assert row["partial_samples_ms"] == [2, 2] and row["peak_rss_bytes"] == 15


@pytest.mark.parametrize("failure", [FloatingPointError, ValueError])
def test_probe_returns_error_text(monkeypatch, failure):
    def fail(*_):
        raise failure("small probe failed")

    monkeypatch.setattr(bench, "timed", fail)
    try:
        reason = bench.probe("cpu")
    except failure as error:
        raise AssertionError("probe must record the error so the matrix can continue") from error
    assert reason == f"{failure.__name__}: small probe failed"


def test_startup_failure_keeps_other_configuration(monkeypatch):
    def start(*_args, **_kwargs):
        if next(failures):
            raise OSError("worker unavailable")
        return ThreadPoolExecutor(1)

    failures = iter([True, False])
    monkeypatch.setattr(bench, "ProcessPoolExecutor", start)
    monkeypatch.setattr(bench, "trial", lambda *_: (2, 15, None, None))
    failed, other = bench.measure(CASE, [("cpu", 1), ("cpu", 2)], 2, {"cpu": "passed"})["results"]
    assert failed["error"] == "OSError: worker unavailable"
    assert failed["peak_rss_bytes"] is None and failed["partial_samples_ms"] == []
    assert other["threads"] == 2 and other["samples_ms"] == [2, 2]


@pytest.mark.parametrize("bad", ["latency", "update"])
def test_invalid_trial_stops_only_failed_configuration(monkeypatch, _local_workers, bad):
    calls = []

    def trial(_case, _device, threads, _strict):
        calls.append(threads)
        if threads == 1:
            return (0 if bad == "latency" else 1), 15, None, {"loss": float("nan") if bad == "update" else 1}
        return 2, 15, None, None

    monkeypatch.setattr(bench, "trial", trial)
    failed, other = bench.measure(replace(CASE, size=8), [("cpu", 1), ("cpu", 2)], 2, {"cpu": "passed"})["results"]
    assert calls.count(1) == 1 and calls.count(2) == 3
    assert failed["error"].startswith("ValueError:")
    assert failed["last_update"] is None and failed["partial_samples_ms"] == []
    assert other["samples_ms"] == [2, 2]
    json.dumps(failed, allow_nan=False)


@pytest.mark.parametrize(("platform", "factor"), [("darwin", 1), ("linux", 1024)])
def test_peak_rss_is_bytes(monkeypatch, platform, factor):
    monkeypatch.setattr(bench, "prepare", lambda *_: lambda: None)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(bench.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=17))
    _, rss, _, _ = bench.timed(CASE, "cpu")
    assert rss == 17 * factor


@pytest.mark.parametrize(("size", "decisions"), [(0, 2), (8, 8)])
def test_summary_units_per_decision(monkeypatch, _local_workers, size, decisions):
    times = iter([99, 1, 2, 3, 4, 100])
    monkeypatch.setattr(bench, "trial", lambda *_: (next(times), 15, None, None))
    (row,) = bench.measure(replace(CASE, size=size), [("cpu", 1)], 5, {"cpu": "passed"})["results"]
    assert row["median_ms"] == 3 and row["max_ms"] == 100
    assert row["p95_ms"] == pytest.approx(80.8)
    assert row["decisions_per_second"] == pytest.approx(1000 * decisions / 3)
    assert row["ms_per_decision"] == 3 / decisions
    assert row["fraction_of_mac_interval"] == pytest.approx(3 / decisions * 188 / 1000)
    assert row["fraction_of_five_machine_interval"] == pytest.approx(3 / decisions * 858 / 1000)


def test_sync_waits_for_selected_device(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("cuda"))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps"))
    for device in ("mps", "cpu", "cuda"):
        bench.sync(device)
    assert calls == ["mps", "cuda"]


def test_thread_count_during_work(monkeypatch):
    def record(*_):
        counts.append(torch.get_num_threads())
        return {}

    counts = []
    monkeypatch.setattr(ppo, "update", record)
    bench.trial(replace(CASE, size=8, path="bounded"), "cpu", 4, True)
    assert counts == [1, 4]  # warm-up in prepare, then timed update
    counts.clear()
    monkeypatch.setattr(bench.model.Net, "scores", record)
    bench.trial(CASE, "cpu", 4, True)
    assert counts == [4]


@pytest.mark.parametrize("status", [b"", b" M learn/model.py\n"])
def test_metadata_reads_dirty_status(monkeypatch, status):
    output = subprocess.check_output

    def read(command, **kwargs):
        if command == ["git", "status", "--porcelain"]:
            return status
        if command == ["git", "rev-parse", "HEAD"]:
            return "0123456"
        return output(command, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", read)
    assert bench.metadata()["git_dirty"] is bool(status)


def test_shutdown_keeps_earlier_error():
    def fail():
        raise OSError("shutdown failed")

    row = {"error": "trial failed"}
    bench.close_worker(SimpleNamespace(shutdown=fail), row)
    assert row["error"] == "trial failed; worker shutdown: shutdown failed"


def test_main_records_nonfinite_comparison(monkeypatch, tmp_path):
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["bench", "--out", str(path), "--devices=cpu", "--quick"])
    monkeypatch.setattr(bench, "probe", lambda *_: "passed")
    monkeypatch.setattr(bench, "cases", lambda *_: [CASE])
    monkeypatch.setattr(bench, "agreement", lambda *_: {"max_logit_diff": float("inf")})
    monkeypatch.setattr(bench, "measure", lambda *_: {"results": []})
    bench.main()
    report = json.loads(path.read_text())
    assert report["failed_agreements"] == 1
    assert report["agreement"][0]["error"].startswith("ValueError:")
    assert "max_logit_diff" not in report["agreement"][0]
