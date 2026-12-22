"""Interrupt the real experiment at journal writes, then retry or forge the surviving artifacts."""

import gzip
import hashlib
import json
import os
from dataclasses import replace

import pytest
import test_check2_production as prod
import test_check2_runner as helpers
from test_check2_runner import experiment as experiment

from learn import check2
from learn import check2_runner as run
from learn.model import Net

HEADER = {"record": {"format": run.kinds.FIRST}}


class PowerCut(BaseException):
    pass


def interrupt(exp, predicate, *, before=False, after=None, action=None):
    write = exp.event

    def event(kind, **fields):
        hit = predicate(kind, fields)
        if not (hit and before):
            write(kind, **fields)
        if hit:
            if after:
                after()
            raise PowerCut

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(exp, "event", event)
        # A killed process cannot run its Python finally block.
        patch.setattr(exp, "_finalize_terminal", lambda *_: None)
        with pytest.raises(PowerCut):
            (action or exp.run)()


def digest(exp):
    return run.file_hash(exp.state / "events.jsonl")


def recover(exp):
    return exp.recover_crash(expect_events_sha256=digest(exp))


def files(path):
    return {p.relative_to(path): run.file_hash(p) if p.is_file() else None for p in path.rglob("*")}


@pytest.fixture
def fresh(experiment, tmp_path, monkeypatch):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    return lambda: helpers._make_two_pair_experiment(experiment, tmp_path, "crash")


def test_repeated_crash_pause_resume_and_disk_forgeries(fresh):
    exp = fresh()
    name = f"{exp.exp}-train-p0-ppo-ge0"
    folder = exp.runs / name
    interrupt(exp, lambda k, f: k == "update" and f["update"] == 1)
    # Include a seed that was only appended to the summary, and one unfinished trajectory.
    (folder / "110.jsonl.gz").write_bytes(trajectory(HEADER)[:-8])
    with (folder / "summary.jsonl").open("ab") as out:
        out.write(b'{"seed":111}\n{"se')
    prefix = (exp.state / "events.jsonl").read_bytes()
    contents = files(folder)
    retry = fresh()
    interrupt(retry, lambda k, _: k == "checkpoint", before=True, action=lambda: recover(retry))
    events = prod.read_events(exp.state)
    first = next(r for r in events if r["event"] == "crash_recovered")
    archive = exp.runs / first["aborted_run_folder"]
    assert files(archive) == contents
    assert first["next_learning_seed"] == 112 and first["aborted_events"] == 3
    assert (exp.state / "events.jsonl").read_bytes().startswith(prefix)
    saved = exp.state / "weights/ppo-ge0-p0.pt"
    weight_sha = run.file_hash(saved)
    (folder / "120.jsonl.gz").touch()
    # A clean pause after the recovered pair must be resumable with the same hash chain.
    retry = fresh()
    train = retry.train_arm

    def pause(pair):
        train(pair)
        (exp.state / "pause.request").touch()

    retry.train_arm = pause
    paused = recover(retry)
    assert paused["status"] == "paused", paused
    final = fresh()
    result = final.resume(expect_events_sha256=paused["events_sha256"])
    assert (result["status"], result["faults"]) == ("complete", 0), result
    rows = prod.read_events(exp.state)
    one, two = [ev for ev in rows if ev["event"] == "crash_recovered"]
    assert [one["crash_id"], two["crash_id"]] == [1, 2]
    assert two["next_learning_seed"] == 121
    assert two["aborted_weight_files"] == [saved.name]
    assert run.file_hash(exp.state / "aborted/crash-2" / saved.name) == weight_sha
    assert json.loads((folder / "manifest.json").read_bytes())["starts"][0]["seeds"] == "121-150"

    def fault(fragment):
        judged = run.judge_from_disk(
            final.config, final.runs, final.exp, {71: selected["starts"]["71"]}, final.digests, state_dir=final.state
        )
        assert judged["faults"] and any(fragment in msg for msg in judged["errors"]["unexpected"]), judged

    selected = next(ev for ev in rows if ev["event"] == "selected")
    for target in (folder / "101.jsonl.gz", archive / "140.jsonl.gz"):
        target.touch()
        fault("outside remaining slice" if target.parent == folder else "next_learning_seed")
        target.unlink()
    summary = folder / "summary.jsonl"
    old = summary.read_bytes()
    with summary.open("ab") as out:
        out.write(b'{"seed":101}\n')
    fault("outside remaining slice")
    summary.write_bytes(old)
    stray = exp.runs / f"{exp.exp}-aborted-c99-train-p0-ppo-ge0"
    archive.rename(stray)
    fault("missing or invalid attempt")
    stray.rename(archive)
    stray.mkdir()
    fault("unexpected experiment folder")
    stray.rmdir()
    path = exp.state / "events.jsonl"
    original = path.read_bytes()
    for key, value in (
        ("crash_id", 8),
        ("crashed_events_sha256", "f" * 64),
        ("crashed_events_lines", 1),
        ("next_learning_seed", 101),
        ("aborted_events", 0),
        ("git", "other"),
        ("completed_pairs", 1),
        ("aborted_weight_files", ["lost.pt"]),
    ):
        forged = [r | {key: value} if r == one else r for r in rows]
        path.write_text("".join(json.dumps(r) + "\n" for r in forged))
        fault(key)
    path.write_bytes(original)
    # Forge the superseded update AND recompute its prefix anchor: a hash check alone cannot catch it.
    _, parsed = run._read_events_with_prefixes(path)
    for _, row, _ in parsed:
        if row["event"] == "update":
            row["rolled_back"] = True
            break

    h = hashlib.sha256()
    with path.open("wb") as out:
        for _, row, _ in parsed:
            if row["event"] == "crash_recovered":
                row["crashed_events_sha256"] = h.hexdigest()
            data = (json.dumps(row) + "\n").encode()
            h.update(data)
            out.write(data)
    fault("stop rule violated")


@pytest.mark.parametrize("boundary", ["selected", "checkpoint", "mid-eval", "judge"])
def test_durable_windows(fresh, boundary):
    exp = fresh()
    last_arm, last_pair, last_branch = list(run.schedule(exp.config))[-1]
    last_eval = run.eval_name(exp.exp, last_arm, last_pair, last_branch)

    def cut(kind, fields):
        if boundary == "mid-eval":
            return kind == "claimed" and "-eval-" in fields["name_of_run"]
        if boundary == "judge":
            return kind == "eval_folder" and fields["name_of_run"] == last_eval
        return kind == boundary

    interrupt(exp, cut)
    report = json.loads((exp.state / "report.json").read_bytes())
    if boundary == "checkpoint":
        assert report["completed_pairs"] == 0
    if boundary == "mid-eval":
        folder = exp.runs / prod.read_events(exp.state)[-1]["name_of_run"]
        mark = json.loads((folder / "manifest.json").read_bytes())["conditions"]["parent"]["marks"]["71"]
        partial = trajectory(HEADER | {"fixture": {"branch": mark}})[:-8]
        (folder / "71.jsonl.gz").write_bytes(partial)
    if boundary == "judge":
        assert report["completed_evals"] == len(list(run.schedule(exp.config))) - 1
    final = recover(fresh())
    assert final["status"] == "complete" and final["faults"] == 0, final
    marker = next(r for r in prod.read_events(exp.state) if r["event"] == "crash_recovered")
    if boundary == "mid-eval":
        assert marker["aborted_run_folder"] == folder.name.replace("-eval-", "-aborted-c1-eval-")
        assert (exp.runs / marker["aborted_run_folder"] / "71.jsonl.gz").read_bytes() == partial
    else:
        assert marker["aborted_events"] == 0 and marker["aborted_run_folder"] is None
    if boundary == "judge":
        assert [r["event"] for r in prod.read_events(exp.state)[-2:]] == ["crash_recovered", "finished"]
        assert marker["next_unit"] == {"phase": "judge"}


@pytest.mark.parametrize("whole_fight", [False, True])
def test_retry_seed_budget_at_collector_boundary(tmp_path, monkeypatch, whole_fight):
    def experiment():
        exp = helpers._make_looking_diagnostic(tmp_path, monkeypatch, pairs=1)
        exp.config = replace(
            exp.config,
            workers=8,
            decisions=512,
            slice_size=10_000,
            updates=1500,
            whole_fight_gae=whole_fight,
            wave_fights=4 if whole_fight else None,
        )
        return exp

    exp = experiment()
    interrupt(exp, lambda k, _: k == "claimed")
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    allocated = exp.config.learning_seeds(0)
    needed = 6000 if whole_fight else 8
    next_seed = allocated.stop - needed
    # The interrupted worker touched the last seed that would leave one too few.
    consumed = folder / f"{next_seed}.jsonl.gz.tmp"
    consumed.touch()
    with pytest.raises(run.ResumeRefused, match="insufficient remaining learning seeds"):
        recover(experiment())
    consumed.rename(folder / f"{next_seed - 1}.jsonl.gz.tmp")
    retry = experiment()
    interrupt(retry, lambda k, _: k == "claimed", action=lambda: recover(retry))
    assert (
        json.loads((folder / "manifest.json").read_bytes())["starts"][0]["seeds"] == f"{next_seed}-{allocated.stop - 1}"
    )


def test_diagnostic_snapshot_crash(tmp_path, monkeypatch):
    def fresh():
        return helpers._make_looking_diagnostic(tmp_path, monkeypatch, pairs=2, updates=2, checkpoint_every=1)

    exp = fresh()
    interrupt(exp, lambda k, f: k == "checkpoint_snapshot" and f["pair"] == 1)
    snap = run.snapshot_path(exp.state, "ppo-ge0", 1, 1)
    temporary = snap.with_suffix(".pt.tmp")
    temporary.write_bytes(b"partial weights")
    saved = run.file_hash(snap)
    final = recover(fresh())
    assert final["status"] == "complete" and final["faults"] == 0, final
    dst = exp.state / "aborted/crash-1"
    assert run.file_hash(dst / snap.name) == saved
    assert (dst / temporary.name).read_bytes() == b"partial weights"


def test_crash_refusals_leave_all_records_untouched(fresh, tmp_path):
    exp = fresh()
    interrupt(exp, lambda k, f: k == "update" and f["pair"] == 1)
    eventfile = exp.state / "events.jsonl"
    reportfile = exp.state / "report.json"
    rows = prod.read_events(exp.state)
    report = json.loads(reportfile.read_bytes())
    original = eventfile.read_bytes()
    folder = exp.runs / f"{exp.exp}-train-p1-ppo-ge0"

    def refuses(pattern, anchor=None):
        before = files(tmp_path)
        with pytest.raises(run.ResumeRefused, match=pattern):
            fresh().recover_crash(expect_events_sha256=anchor or digest(exp))
        assert files(tmp_path) == before

    with pytest.raises(run.ResumeRefused, match="status='running'"):
        fresh().resume(expect_events_sha256=digest(exp))
    refuses("external anchor", "0" * 64)
    for key, value in (
        ("status", "paused"),
        ("status", "complete"),
        ("status", "halted"),
        ("faults", 1),
        ("faults", False),
        ("stop_reason", "operator_pause"),
        ("git", "other"),
        ("device", "cuda"),
        ("completed_pairs", 2),
        ("active_s", float("inf")),
    ):
        reportfile.write_text(json.dumps(report | {key: value}))
        refuses("report")
    reportfile.write_text(json.dumps(report))
    for kind, change, pattern in (
        ("launch", {"config": {}}, "configuration"),
        ("launch", {"git": "other"}, "git"),
        ("launch", {"device": "cuda"}, "device|identity"),
        ("launch", {"launch_utc": "2099-01-01T00:00:00Z"}, "UTC"),
        ("selected", {"bundle_id": "other"}, "bundle_id"),
        ("selected", {"schema_digest": "other"}, "schema_digest"),
        ("selected", {"parent_manifest_sha256": "f" * 64}, "parent manifest digest"),
        ("selected", {"starts": {}}, "starts or wholes"),
        ("selected", {"wholes": {}}, "starts or wholes"),
        ("training", {"init_sha256": "f" * 64}, "step-0"),
        ("training", {"settings": {}}, "settings"),
        ("training", {"device": "cuda"}, "identity"),
        ("update", {"pair": 0}, "aborted unit"),
        ("update", {"update": 2}, "non-contiguous"),
        ("update", {"estimate_b_mse": float("nan")}, "nonfinite"),
        ("update", {"elapsed_s": -1}, "elapsed_s"),
        ("update", {"rolled_back": True}, "stop rule violated"),
    ):
        idx = max(i for i, r in enumerate(rows) if r["event"] == kind)
        forged = [r | change if i == idx else r for i, r in enumerate(rows)]
        eventfile.write_text("".join(json.dumps(r) + "\n" for r in forged))
        refuses(pattern)
    eventfile.write_bytes(original.splitlines(keepends=True)[0])
    refuses("selected")
    eventfile.write_bytes(original + b"\n")
    refuses("blank line")
    eventfile.write_bytes(original + b"{broken\n")
    refuses("invalid crash state")
    eventfile.write_bytes(original)
    for path, pattern in (
        (exp.state / "pause.request", "pause.request"),
        (exp.state / "weights/ppo-ge0-p9.pt", "unexpected checkpoint"),
        (folder / "other.txt", "unexpected attempt"),
        (folder / "10.jsonl.gz", "outside remaining"),
        (folder / "200.jsonl.gz", "insufficient remaining"),
    ):
        path.touch()
        refuses(pattern)
        path.unlink()
    for path, pattern in (
        (folder / "manifest.json", "manifest digest"),
        (exp.state / "weights/ppo-ge0-p0.pt", "checkpoint file digest"),
    ):
        saved = path.read_bytes()
        path.write_bytes(saved + b"!")
        refuses(pattern)
        path.write_bytes(saved)
    folder.rename(folder.with_suffix(".elsewhere"))
    refuses("missing claimed")


def test_production_pair_six_update_37_then_pause_resume(tmp_path, monkeypatch):
    from ftlenv.bots import BOTS

    monkeypatch.setitem(BOTS, prod.Parent.name, prod.Parent)
    monkeypatch.setattr(run, "Net", prod.small_net)
    monkeypatch.setattr(run, "WholeFightCollector", prod.FakeWaveCollector)
    monkeypatch.setattr(check2, "update_paired", prod.nudge_update)
    monkeypatch.setattr(run, "LIMITS", prod.test_bridge.PARENT_LIMITS)
    paths = prod.SimpleNamespace(state=tmp_path / "state", runs=tmp_path / "runs")
    exp = prod.make_experiment(paths)
    interrupt(exp, lambda k, f: k == "update" and f["pair"] == 6 and f["update"] == 37)
    path = exp.state / "events.jsonl"
    raw = path.read_bytes()
    rows = prod.read_events(exp.state)
    for field, forged in (("truncated", 1), ("cumulative_decisions", 1)):
        rows[-1][field], old = forged, rows[-1][field]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(run.ResumeRefused, match="whole-fight update counters"):
            recover(prod.make_experiment(paths))
        rows[-1][field] = old
    path.write_bytes(raw)
    # Record a partial last trajectory in this synthetic collector, just as a killed worker would.
    seed = exp.config.learning_seeds(6).start + 301
    name = f"{exp.exp}-train-p6-ppo-ge0"
    (exp.runs / name / f"{seed}.jsonl.gz").touch()
    real_train = run.Experiment.train_arm

    def pause(self, pair):
        real_train(self, pair)
        (self.state / "pause.request").touch()

    monkeypatch.setattr(run.Experiment, "train_arm", pause)
    retry = prod.make_experiment(paths)
    paused = recover(retry)
    assert paused["status"] == "paused" and paused["completed_pairs"] == 7, paused
    recovered = next(r for r in prod.read_events(exp.state) if r["event"] == "crash_recovered")
    assert recovered["next_learning_seed"] == seed + 1 and recovered["aborted_events"] == 39
    assert recovered["active_s"] >= max(r["elapsed_s"] for r in rows)
    monkeypatch.setattr(run.Experiment, "train_arm", real_train)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (run.ROOT, run.ROOT / "env", run.ROOT / "tests_train"))))
    resumed = prod.make_experiment(paths)
    final = resumed.resume(expect_events_sha256=paused["events_sha256"])
    assert final["status"] == "complete" and final["faults"] == 0, final
    assert sum(ev["event"] == "eval_folder" for ev in prod.read_events(exp.state)) == 62
    (exp.runs / name / f"{seed + 1}.jsonl.gz").write_bytes(trajectory(HEADER))
    starts = next(ev["starts"] for ev in rows if ev["event"] == "selected")
    judged = run.judge_from_disk(
        resumed.config,
        resumed.runs,
        resumed.exp,
        {int(k): v for k, v in starts.items()},
        resumed.digests,
        state_dir=resumed.state,
    )
    assert judged["faults"] and not judged["check2_passed"]
    assert any("unexpected open trajectory" in e for e in judged["errors"]["unexpected"]), judged["errors"]


def test_cli_reclaim_requires_dead_matching_lock_and_valid_state(experiment, tmp_path, monkeypatch, capsys):
    exp = experiment
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "verify_container_mount", lambda *_args, **_kw: None)
    monkeypatch.setattr(run.subprocess, "check_output", lambda cmd, **_: "abc" if "rev-parse" in cmd else b"")
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    exp.runs = tmp_path / "env/runs"
    exp.runs.mkdir(parents=True)
    exp.parent = exp.runs / f"{exp.exp}-parents"
    interrupt(exp, lambda k, _: k == "selected")
    ctor = run.Experiment

    def from_cli(_cfg, name, state, runs, _bundle, **kw):
        return ctor(exp.config, name, state, runs, exp.bundle, **kw, episode_factory=exp.episode)

    monkeypatch.setattr(run, "Experiment", from_cli)
    lock = tmp_path / "timing.lock"
    args = [
        "--mode",
        "dry-run",
        "--experiment",
        exp.exp,
        "--state-dir",
        str(exp.state),
        "--bundle",
        "unused",
        "--lock",
        str(lock),
        "--device",
        "cpu",
    ]
    anchor = ["--expect-events-sha256", digest(exp)]
    live = {"pid": os.getpid(), "experiment": exp.exp, "mode": "dry-run", "git": "abc"}
    dead = live | {"pid": 2_000_000_000}
    assert run._pid_alive(dead["pid"]) is False

    def refuses(options, message):
        before, inode = files(tmp_path), lock.stat().st_ino
        with pytest.raises(SystemExit) as refused:
            run.main([*args, *options])
        assert refused.value.code == 2 and message in capsys.readouterr().err
        assert files(tmp_path) == before and lock.stat().st_ino == inode

    lock.write_text(json.dumps(dead))
    for opts, msg in (
        (anchor, "only with"),
        (["--recover-crash"], "requires"),
        (["--recover-crash", "--expect-events-sha256", "abc"], "requires"),
        (["--recover-crash", "--resume", *anchor], "not allowed"),
        (["--resume", *anchor], "stale timing lock"),
        (["--recover-crash", "--expect-events-sha256", "0" * 64], "external anchor"),
    ):
        refuses(opts, msg)
    for mode, dirty, confirm in (
        ("production", b"", []),
        ("production", b"dirty", ["--confirm-production"]),
        ("looking-diagnostic", b"dirty", []),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(run.subprocess, "check_output", lambda *_a, _dirty=dirty, **_kw: _dirty)
            refuses(["--mode", mode, *confirm, "--recover-crash", *anchor], "clean committed checkout")
    for payload in (
        live,
        [],
        dead | {"pid": True},
        dead | {"pid": 0},
        dead | {"experiment": "other"},
        dead | {"mode": "production"},
        dead | {"git": "other"},
    ):
        lock.write_text(json.dumps(payload))
        refuses(["--recover-crash", *anchor], "timing lock")
    lock.write_text(json.dumps(dead | {"extra": float("nan")}))
    refuses(["--recover-crash", *anchor], "nonfinite")
    lock.write_text("broken")
    refuses(["--recover-crash", *anchor], "Expecting value")
    lock.write_text(json.dumps(dead))

    # The lock was replaced by a competing owner while the disk verifier ran.
    validate = ctor._validate_crash

    def replaced(self, digest):
        verified = validate(self, digest)
        lock.rename(tmp_path / "old-lock")
        lock.write_text(json.dumps(live))
        return verified

    with monkeypatch.context() as mp:
        mp.setattr(ctor, "_validate_crash", replaced)
        with pytest.raises(SystemExit) as refused:
            run.main([*args, "--recover-crash", *anchor])
        assert refused.value.code == 2 and "lock changed" in capsys.readouterr().err
        assert json.loads(lock.read_bytes()) == live
    # A second owner can finish in the interval between unlink and exclusive creation.
    eventfile = exp.state / "events.jsonl"
    original = eventfile.read_bytes()
    acquire = run.TimingLock.__enter__

    def intervening_owner(self):
        assert not lock.exists()
        eventfile.write_bytes(original + b'{"event":"finished"}\n')
        return acquire(self)

    lock.write_text(json.dumps(dead))
    with monkeypatch.context() as mp:
        mp.setattr(run.TimingLock, "__enter__", intervening_owner)
        with pytest.raises(SystemExit) as refused:
            run.main([*args, "--recover-crash", *anchor])
        assert refused.value.code == 2 and "external anchor" in capsys.readouterr().err
    assert not lock.exists() and b"crash_recovered" not in eventfile.read_bytes()
    eventfile.write_bytes(original)
    lock.write_text(json.dumps(dead))
    assert run.main([*args, "--recover-crash", *anchor]) == 0
    assert not lock.exists() and json.loads((exp.state / "report.json").read_bytes())["faults"] == 0


@pytest.mark.parametrize("manifest", [False, True])
def test_crash_before_claim_event(fresh, manifest):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed", before=True)
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    path = folder / "manifest.json"
    data = path.read_bytes()
    path.write_text(json.dumps(json.loads(data) | {"name": "another"}))
    with pytest.raises(run.ResumeRefused, match="belongs to another run"):
        recover(fresh())
    path.write_bytes(data)
    if not manifest:
        path.rename(folder / "tmp01234567")
        (folder / "112.jsonl.gz").touch()
        with pytest.raises(run.ResumeRefused, match="without a manifest"):
            recover(fresh())
        (folder / "112.jsonl.gz").unlink()
    contents = files(folder)
    result = recover(fresh())
    assert result["status"] == "complete" and result["faults"] == 0, result
    event = next(ev for ev in prod.read_events(exp.state) if ev["event"] == "crash_recovered")
    assert event["aborted_events"] == 0 and event["next_learning_seed"] == 101
    assert files(exp.runs / event["aborted_run_folder"]) == contents


def test_zero_completion_at_50_and_active_cap(fresh):
    exp = fresh()
    exp.config = replace(exp.config, updates=50, slice_size=100)
    interrupt(exp, lambda k, _: k == "update")
    path = exp.state / "events.jsonl"
    rows = prod.read_events(exp.state)
    last = rows.pop()
    retry = fresh()
    retry.config = exp.config
    forged = [
        *rows,
        *(
            last | {"update": n, "completed": 0, "wins": 0, "rolled_back": False, "first_step_shortened": False}
            for n in range(1, 51)
        ),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in forged))
    with pytest.raises(run.ResumeRefused, match="zero_completion"):
        recover(retry)
    # Time spent in a valid aborted attempt still counts against the cap on entry.
    rows.append(last | {"elapsed_s": run.WALL_CAP})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = recover(retry)
    assert result["status"] == "incomplete" and result["stop_reason"] == "wall_clock_cap"
    assert result["active_s"] >= run.WALL_CAP
    assert "crash_recovered" not in [row["event"] for row in prod.read_events(retry.state)]


def test_recovery_after_earlier_pause_preserves_utc_and_active_time(fresh):
    exp = fresh()
    train = exp.train_arm

    def pause(pair):
        train(pair)
        (exp.state / "pause.request").touch()

    exp.train_arm = pause
    paused = exp.run()
    assert paused["status"] == "paused"
    with pytest.raises(run.ResumeRefused, match="running report"):
        recover(fresh())
    report = exp.state / "report.json"
    saved = report.read_bytes()
    report.write_text(json.dumps(paused | {"status": "running", "stop_reason": None}))
    with pytest.raises(run.ResumeRefused, match="running, selected"):
        recover(fresh())
    report.write_bytes(saved)

    resumed = fresh()
    launch = resumed.wall_clock()
    resumed.wall_clock = lambda: launch + 3600
    interrupt(
        resumed,
        lambda kind, _: kind == "update",
        action=lambda: resumed.resume(expect_events_sha256=paused["events_sha256"]),
    )
    retry = fresh()
    with pytest.raises(run.ResumeRefused, match="UTC"):
        recover(retry)
    retry.wall_clock = lambda: launch + 7200
    path = retry.state / "events.jsonl"
    data = path.read_bytes()
    rows = prod.read_events(retry.state)
    for row in rows:
        if row["event"] == "resumed":
            row["paused_events_sha256"] = "0" * 64
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(run.ResumeRefused, match="does not match paused prefix"):
        recover(retry)
    path.write_bytes(data)

    result = recover(retry)
    assert result["faults"] == 0 and result["pauses"] == 1 and result["paused_s"] == 3600
    marker = next(r for r in prod.read_events(exp.state) if r["event"] == "crash_recovered")
    assert marker["paused_s"] == 3600 and marker["total_s"] == marker["active_s"] + 3600


def write_event_history(exp, rows):
    """Re-anchor each recovery after forging its prefix, so a stale digest cannot reject the test."""
    h = hashlib.sha256()
    with (exp.state / "events.jsonl").open("wb") as out:
        for row in rows:
            fields = {"crashed_events_sha256": h.hexdigest()} if row["event"] == "crash_recovered" else {}
            line = (json.dumps(row | fields) + "\n").encode()
            h.update(line)
            out.write(line)


def judge(exp):
    return run.judge_from_disk(exp.config, exp.runs, exp.exp, {71: 2}, exp.digests, state_dir=exp.state)


def assert_disk_fault(exp, reason):
    result = judge(exp)
    assert result["faults"] > 0 and not result["check2_passed"], result
    assert any(reason in message for message in result["errors"]["unexpected"]), result["errors"]


def test_inflight_seed_temp_advances_retry(fresh):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed")
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    (folder / "131.jsonl.gz").write_bytes(b"\x1f")
    for name in ("132.jsonl.gz.tmp", "tmpa_123456", "manifest.json.tmp", "summary.jsonl.tmp"):
        (folder / name).touch()
    result = recover(fresh())
    assert result["faults"] == 0
    event = next(r for r in prod.read_events(exp.state) if r["event"] == "crash_recovered")
    assert event["next_learning_seed"] == 133
    assert json.loads((folder / "manifest.json").read_bytes())["starts"][0]["seeds"] == "133-150"
    records = {int(path.name.split(".")[0]): run.kinds.ends(path)[1] for path in folder.glob("*.jsonl.gz")}
    closed = {seed for seed, row in records.items() if row is not None}
    assert len(records) - len(closed) == exp.config.workers
    assert closed == {row["seed"] for row in map(json.loads, (folder / "summary.jsonl").read_bytes().splitlines())}
    (folder / "150.jsonl.gz").write_bytes(trajectory(HEADER))
    assert_disk_fault(exp, "unexpected open trajectory")


@pytest.mark.parametrize(
    "filename", ["evil.tmp", "foo.jsonl.gz.tmp", "100.jsonl.gz.tmp", "0101.jsonl.gz", "0101.jsonl.gz.tmp"]
)
def test_unexpected_aborted_temp(fresh, filename):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed")
    (exp.runs / f"{exp.exp}-train-p0-ppo-ge0" / filename).touch()
    with pytest.raises(run.ResumeRefused, match=filename):
        recover(fresh())


@pytest.mark.parametrize(
    ("payload", "truncate", "reason"),
    [
        (b'{"summary":{"seed":125,"outcome":"env_failure"}}\n', False, "environment fault"),
        (b'{"summary":{"seed":125,"failure":"ReadingFailed"}}\n{"x":', True, "environment fault"),
        (b'{"seed":125,"outcome":"env_failure"}\n', True, "environment fault"),
        (b'{"summary":{"seed":124}}\n', False, "seed"),
        (b'{"a":NaN}\n', True, "nonfinite"),
        (b"invalid json\n", True, "JSON"),
        (b"[]\n", False, "row"),
    ],
)
def test_unappended_trajectory(fresh, payload, truncate, reason):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed")
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    data = gzip.compress((json.dumps(HEADER) + "\n").encode() + payload)
    (folder / "125.jsonl.gz").write_bytes(data[:-8] if truncate else data)
    with pytest.raises(run.ResumeRefused, match=reason):
        recover(fresh())


def trajectory(*rows):
    return gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode())


def test_partial_attempt_checks_complete_rows(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed")
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    path = folder / "125.jsonl.gz"
    closing = {
        "seed": 125,
        "outcome": "destroyed",
        "bot": "ppo-ge0",
        "manifest_sha256": run.launcher.manifest_digest(folder),
    }
    for rows, reason in (
        (({"n": 0, "raw": {}},), "header"),
        (({"record": {}},), "header"),
        ((HEADER, HEADER), "header"),
        ((HEADER, {"summary": closing}, {"n": 0}), "after closing summary"),
        ((HEADER, {"summary": closing | {"bot": "forged"}}), "summary bot"),
        ((HEADER, {"summary": closing | {"manifest_sha256": None}}), "manifest differs"),
        ((HEADER, {"summary": closing | {"fixture": {"test": True}}}), "kind"),
    ):
        path.write_bytes(trajectory(*rows))
        with subtests.test(rows=rows), pytest.raises(run.ResumeRefused, match=reason):
            fresh()._validate_crash(digest(exp))
    path.write_bytes(trajectory(HEADER, {"summary": closing}))
    fresh()._validate_crash(digest(exp))


def test_completed_retry_records(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "update")
    final = fresh()
    assert recover(final)["faults"] == 0
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    for filename in (
        "evil.tmp",
        "101.jsonl.gz.tmp",
        "tmpa_123456",
        "summary.jsonl.tmp",
        "manifest.json.tmp",
    ):
        path = folder / filename
        path.touch()
        with subtests.test(filename=filename):
            assert_disk_fault(final, filename)
        path.unlink()
    record = next(folder.glob("*.jsonl.gz"))
    padded = folder / f"0{record.name}"
    padded.write_bytes(record.read_bytes())
    with subtests.test(filename=padded.name):
        assert_disk_fault(final, f"{padded.name}: unexpected attempt file")
    padded.unlink()
    summary = folder / "summary.jsonl"
    records = summary.read_bytes()
    for fragment in (b'{"seed":', b'{"seed":145}'):
        summary.write_bytes(records + fragment)
        with subtests.test(fragment=fragment):
            assert_disk_fault(final, "unterminated")
    summary.write_bytes(records)
    path = folder / "145.jsonl.gz"
    closing = {
        "seed": 145,
        "outcome": "destroyed",
        "bot": "ppo-ge0",
        "manifest_sha256": run.launcher.manifest_digest(folder),
    }
    end = {"summary": closing}
    fixture = {"fixture": {"test": True}}
    for data, reason in (
        (trajectory(), "header"),
        (trajectory(end), "header"),
        (trajectory({"n": 0, "raw": {}}, end), "header"),
        (trajectory({"record": {}}, end), "header"),
        (trajectory({"record": {"format": run.kinds.FIRST - 1}}, {"summary": closing | fixture}), "header"),
        (trajectory(HEADER, HEADER), "repeated trajectory header"),
        (trajectory(HEADER, end, end), "closing summary"),
        (trajectory(HEADER, {"summary": closing | {"outcome": None}}), "outcome"),
        (trajectory(HEADER, {"summary": closing | {"outcome": "collection_stopped"}}), "outcome"),
        (trajectory(HEADER, {"summary": closing | {"bot": "forged"}}), "summary bot or manifest"),
        (trajectory(HEADER, {"summary": closing | {"manifest_sha256": "f" * 64}}), "summary bot or manifest"),
        (trajectory(HEADER, {"summary": closing | fixture}), "kind"),
        (trajectory(HEADER | fixture, {"summary": closing | fixture}), "kind"),
        (trajectory(HEADER, {"summary": closing | {"seed": 144}}), "seed"),
        (trajectory(HEADER, {"summary": closing | {"outcome": "env_failure"}}), "environment fault"),
        (gzip.compress(b'{"extra":Infinity}\n'), "nonfinite"),
        (trajectory(HEADER, end)[:-8], "gzip"),
    ):
        path.write_bytes(data)
        with subtests.test(reason=reason):
            assert_disk_fault(final, reason)


def test_retry_summary_matches_completed_trajectories(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed")
    final = fresh()
    assert recover(final)["faults"] == 0
    folder = exp.runs / f"{exp.exp}-train-p0-ppo-ge0"
    summary = folder / "summary.jsonl"
    rows = [json.loads(line) for line in summary.read_bytes().splitlines()]
    first, *rest = rows
    summary.unlink()
    with subtests.test(case="missing file"):
        assert_disk_fault(final, "summary.jsonl")
    for case, changed in (
        ("missing row", rest),
        ("duplicate", [*rows, first]),
        ("extra seed", [*rows, first | {"seed": 150}]),
        ("changed row", [first | {"extra": True}, *rest]),
        ("changed type", [first | {"win": int(first["win"])}, *rest]),
    ):
        summary.write_text("".join(json.dumps(r) + "\n" for r in changed))
        with subtests.test(case=case):
            assert_disk_fault(final, "summary.jsonl")
    summary.write_text("".join(json.dumps(r | {"worker": 2}) + "\n" for r in reversed(rows)))
    assert judge(final)["faults"] == 0


def test_eval_retry_requires_closed_trajectory(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, row: k == "claimed" and "-eval-" in row["name_of_run"])
    name = prod.read_events(exp.state)[-1]["name_of_run"]
    final = fresh()
    assert recover(final)["faults"] == 0
    path = final.runs / name / "71.jsonl.gz"
    header, closing = run.kinds.ends(path)
    unmarked = {k: v for k, v in closing.items() if k != "fixture"}
    for rows, reason in (
        ((header,), "unexpected open trajectory"),
        (({"fixture": header["fixture"]}, {"summary": unmarked}), "header"),
        ((header | {"record": {"format": run.kinds.FIRST - 1}}, {"summary": unmarked}), "header"),
        ((header, {"summary": unmarked}), "kind"),
    ):
        path.write_bytes(trajectory(*rows))
        with subtests.test(reason=reason):
            assert_disk_fault(final, reason)


def test_unlogged_weight_archives(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "update")
    root = exp.state / "aborted"
    root.mkdir()
    stray = root / "crash-9"
    stray.mkdir()
    (stray / "ppo-ge0-p0.pt").touch()
    with subtests.test(stage="recovery"), pytest.raises(run.ResumeRefused, match="weight archive"):
        fresh()._validate_crash(digest(exp))
    (stray / "ppo-ge0-p0.pt").unlink()
    stray.rmdir()
    weight = exp.state / "weights/ppo-ge0-p0.pt.tmp"
    weight.touch()
    final = fresh()
    assert recover(final)["faults"] == 0
    for entry in ("stray.txt", "crash-9", "symlink"):
        path = root / entry
        if entry == "crash-9":
            path.mkdir()
        elif entry == "symlink":
            path.symlink_to(root / "crash-1")
        else:
            path.touch()
        with subtests.test(entry=entry):
            assert_disk_fault(final, "weight archive")
        if entry == "crash-9":
            path.rmdir()
        else:
            path.unlink()


@pytest.mark.parametrize("phase", ["train", "eval"])
def test_preclaim_manifest_checks(tmp_path, monkeypatch, phase, subtests):
    def fresh():
        return helpers._make_looking_diagnostic(tmp_path, monkeypatch, pairs=1, updates=1)

    exp = fresh()
    interrupt(exp, lambda k, row: k == "claimed" and f"-{phase}-" in row["name_of_run"], before=True)
    folder = next(exp.runs.glob(f"*-{phase}-*"))
    path = folder / "manifest.json"
    original = json.loads(path.read_bytes())
    conditions = original["conditions"]
    for patch in (
        {"stated": None},
        {"starts": []},
        {"starts": [original["starts"][0] | {"seeds": "1-2"}]},
        {"starts": [original["starts"][0] | {"git": "forged"}]},
        *(
            {"conditions": conditions | {key: value}}
            for key, value in (
                ("salt", 10_000),
                ("salt", False),
                ("difficulty", 2.0),
                ("advanced", 1),
                ("backend", "other"),
                ("mode", "slow"),
                ("surrender_wins", 1),
                ("max_game_hours", True),
                ("limits", conditions["limits"] | {"beacon_minutes": True}),
                ("limits", conditions["limits"] | {"max_decisions": float(conditions["limits"]["max_decisions"])}),
            )
        ),
        {"conditions": conditions | {"cheat": True}},
        {"conditions": conditions | {"bot": "forged"}},
        {"conditions": conditions | {"expose_hidden": phase != "train"}},
        {"extra": float("-inf")},
    ):
        path.write_text(json.dumps(original | patch))
        with subtests.test(patch=patch), pytest.raises(run.ResumeRefused, match=r"manifest|nonfinite"):
            fresh()._validate_crash(digest(exp))


def _forged_conditions(conditions):
    for key, value in (("boost", {"enemy_damage": 0}), ("boundaries", True), ("sounds", True)):
        yield key, conditions | {key: value}
    if "bot_options" in conditions:
        yield "missing bot options", {k: v for k, v in conditions.items() if k != "bot_options"}
        opts = conditions["bot_options"]
        key = "draw" if "draw" in opts else "generator_seed"
        for forged in (opts[key] + 1, float(opts[key])):
            yield f"forged {key}={forged!r}", conditions | {"bot_options": opts | {key: forged}}
    else:
        yield "extra bot options", conditions | {"bot_options": {"draw": 0}}
    if "parent" in conditions:
        parent = conditions["parent"]
        marks = parent["marks"]
        seed, mark = next(iter(marks.items()))
        yield "missing parent", {k: v for k, v in conditions.items() if k != "parent"}
        for field, value in (
            ("kind", "replay"),
            ("replay_code", "forged"),
            ("marks", {}),
            ("marks", {seed: mark | {"whole": "f" * 64}}),
            ("marks", {seed: mark | {"index": float(mark["index"])}}),
        ):
            yield f"changed parent {field}", conditions | {"parent": parent | {field: value}}
    else:
        for key, value in (("prelude_bot", None), ("max_prelude_decisions", 0)):
            yield f"missing {key}", {k: v for k, v in conditions.items() if k != key}
            yield f"forged {key}", conditions | {key: value}


@pytest.mark.parametrize("arm", ["train", "init", "init-sampled", "uniform-v2"])
def test_attempt_manifest_before_claim_and_after_completion(tmp_path, monkeypatch, arm, subtests):
    def fresh():
        return helpers._make_looking_diagnostic(tmp_path, monkeypatch, pairs=1, updates=1)

    exp = fresh()
    name = f"{exp.exp}-train-p0-ppo-ge0" if arm == "train" else run.eval_name(exp.exp, arm, 0, 0)
    interrupt(exp, lambda k, row: k == "claimed" and row["name_of_run"] == name, before=True)
    path = exp.runs / name / "manifest.json"
    retry = fresh()
    event = "checkpoint" if arm == "train" else "eval_folder"
    for completed in (False, True):
        if completed:
            interrupt(retry, lambda k, _: k == event, action=lambda: recover(retry))
        log = exp.state / "events.jsonl"
        original_log = log.read_bytes()
        original = path.read_bytes()
        manifest = json.loads(original)
        start = manifest["starts"][0]
        for case, forged in (
            ("unknown manifest field", manifest | {"extra": True}),
            ("extra start field", manifest | {"starts": [start | {"extra": True}]}),
            ("missing start field", manifest | {"starts": [{k: v for k, v in start.items() if k != "command"}]}),
            ("workers type", manifest | {"starts": [start | {"workers": float(start["workers"])}]}),
            *(
                (label, manifest | {"conditions": changed})
                for label, changed in _forged_conditions(manifest["conditions"])
            ),
        ):
            path.write_text(json.dumps(forged))
            if completed:
                # Make the claimed digest match the forgery so only the launch definition can reject it.
                events = [json.loads(line) for line in original_log.splitlines()]
                claim = next(row for row in events if row["event"] == "claimed" and row["name_of_run"] == name)
                claim["manifest_sha256"] = run.launcher.manifest_digest(path.parent)
                write_event_history(exp, events)
            with (
                subtests.test(completed=completed, case=case),
                pytest.raises(run.ResumeRefused, match=r"manifest (fields|start)"),
            ):
                fresh()._validate_crash(digest(exp))
        path.write_bytes(original)
        log.write_bytes(original_log)
        fresh()._validate_crash(digest(exp))


def test_aborted_tail_time_and_identity(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "update")
    rows = prod.read_events(exp.state)
    request = {
        "event": "pause_requested",
        "source": "sentinel",
        "signal": None,
        "utc": rows[0]["launch_utc"],
        "elapsed_s": 2.0,
        "active_s": 2.0,
        "paused_s": 0.0,
        "total_s": 2.0,
    }
    for change, reason in (
        ({"source": "unknown"}, "pause_requested"),
        ({"signal": 5}, "pause_requested"),
        ({"source": "signal", "signal": True}, "pause_requested"),
        ({"utc": "not-a-utc"}, "UTC"),
        ({"utc": "1990-01-01T00:00:00Z"}, "UTC"),
        ({"active_s": float("nan"), "paused_s": float("inf"), "total_s": -999}, "nonfinite"),
        ({"paused_s": 1.0, "total_s": 3.0}, "pause_requested"),
        ({"total_s": -999}, "pause_requested"),
        ({"active_s": 0.5, "total_s": 0.5}, "pause_requested"),
    ):
        write_event_history(exp, [*rows[:-1], rows[-1] | {"elapsed_s": 1.0}, request | change])
        with subtests.test(change=change), pytest.raises(run.ResumeRefused, match=reason):
            fresh()._validate_crash(digest(exp))
    for key in ("collect_seed", "update_seed"):
        write_event_history(exp, [r | {key: float(r[key])} if key in r else r for r in rows])
        with subtests.test(field=key), pytest.raises(run.ResumeRefused, match="training identity"):
            fresh()._validate_crash(digest(exp))
    write_event_history(exp, rows)
    report = exp.state / "report.json"
    report.write_text(json.dumps(json.loads(report.read_bytes()) | {"extra": float("inf")}))
    with pytest.raises(run.ResumeRefused, match="nonfinite"):
        recover(fresh())


def test_recovered_clock_forgeries(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "update")
    final = fresh()
    assert recover(final)["faults"] == 0
    rows = prod.read_events(final.state)
    idx = next(i for i, r in enumerate(rows) if r["event"] == "crash_recovered")
    for active, subsequent, reason in (
        (5000, 1, "elapsed_s"),
        (200_000, 200_100, "crash_recovered: active time reached"),
    ):
        forged = [
            *rows[: idx - 1],
            rows[idx - 1] | {"elapsed_s": active},
            rows[idx] | {"active_s": active, "total_s": active, "elapsed_s": active},
            *(r | {"elapsed_s": subsequent} for r in rows[idx + 1 :]),
        ]
        forged[-1].update(active_s=subsequent, total_s=subsequent)
        write_event_history(final, forged)
        with subtests.test(active=active):
            assert_disk_fault(final, reason)
    for change in (
        {"active_s": 1, "total_s": 1},
        {"total_s": 5},
        {"pauses": 1},
        {"paused_s": -1},
        {"elapsed_s": run.WALL_CAP, "active_s": run.WALL_CAP, "total_s": run.WALL_CAP},
    ):
        write_event_history(final, [*rows[:-1], rows[-1] | change])
        with subtests.test(change=change):
            assert_disk_fault(final, "finished")
    write_event_history(final, [*rows[:-2], rows[-2] | {"elapsed_s": 5}, rows[-1] | {"elapsed_s": 6}])
    assert_disk_fault(final, "finished")


def test_archived_preclaim_forgery_at_judgment(fresh, subtests):
    exp = fresh()
    interrupt(exp, lambda k, _: k == "claimed", before=True)
    final = fresh()
    assert recover(final)["faults"] == 0
    archive = next(final.runs.glob("*-aborted-c1-*"))
    manifest = archive / "manifest.json"
    original = manifest.read_bytes()
    data = json.loads(original)
    manifest.write_text(json.dumps(data | {"conditions": data["conditions"] | {"salt": 10_000}}))
    with subtests.test(file=manifest.name):
        assert_disk_fault(final, "manifest")
    manifest.write_bytes(original)
    for name, content, reason in (
        ("evil.tmp", b"", "evil.tmp"),
        ("100.jsonl.gz.tmp", b"", "outside remaining slice"),
        ("101.jsonl.gz", trajectory(HEADER, {"summary": {"seed": 101, "outcome": "env_failure"}}), "environment fault"),
        ("summary.jsonl", b'{"seed":101,"metric":-Infinity}\n', "nonfinite"),
    ):
        path = archive / name
        path.write_bytes(content)
        with subtests.test(file=name):
            assert_disk_fault(final, reason)
        path.unlink()


def test_normal_event_clock(fresh, subtests):
    exp = fresh()
    assert exp.run()["faults"] == 0
    rows = prod.read_events(exp.state)
    penultimate = rows[-2]
    for row, reason in (
        (penultimate | {"elapsed_s": 10}, "elapsed_s"),
        (
            {
                "event": "pause_requested",
                "source": "signal",
                "signal": None,
                "elapsed_s": 0,
                "active_s": 0,
                "paused_s": 0,
                "total_s": 0,
                "utc": rows[0]["launch_utc"],
            },
            "pause_requested",
        ),
    ):
        tail = [row, rows[-1]] if row["event"] == penultimate["event"] else [row, *rows[-2:]]
        write_event_history(exp, [*rows[:-2], *tail])
        with subtests.test(event=row["event"]):
            assert_disk_fault(exp, reason)
