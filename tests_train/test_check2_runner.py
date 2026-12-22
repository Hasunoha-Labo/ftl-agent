"""Exercise the complete schedule using synthetic ships, records, and clocks."""

import gzip
import hashlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_bridge
import torch
from ftlenv import kinds, runner
from test_check2 import Fight
from test_encode import bundle

from learn import bridge, check2, launcher, ppo
from learn import check2_runner as run
from learn.check2_collect import PersistentCollector
from learn.model import Net


def test_design():
    cfg = run.Check2Config.production()
    assert (cfg.pairs, cfg.parents, cfg.max_parent_skips, cfg.workers, cfg.decisions, cfg.updates) == (
        10,
        20,
        5,
        8,
        512,
        100,
    )
    assert cfg.parent_seeds == range(103001, 103026)
    assert cfg.stated["kind"] == "confirmation" and cfg.stated["block"] == [103001, 104000]
    assert "ge3" not in cfg.stated["decides"]
    assert run.ARMS == ("init", "ppo-ge0", "uniform-v2", run.REFERENCE)
    assert run.arms_for(cfg) == run.PRODUCTION_ARMS == ("init-sampled", "ppo-ge0-sampled", "uniform-v2", run.REFERENCE)
    sched = list(run.schedule(cfg))
    assert len(sched) == 62
    assert all("ge3" not in arm for arm, _, _ in sched)
    assert {arm for arm, _, _ in sched} == set(run.PRODUCTION_ARMS)
    assert [s for p in range(10) for s in cfg.learning_seeds(p)] == list(range(10490001, 10590001))
    for kwargs in (
        {"learning_first": 999},
        {"parent_first": 999},
        {"parent_first": 0},
        {"learning_first": 10000001},
        {"max_parent_skips": -1},
        {"parent_first": 10, "parent_scan_limit": 10, "learning_first": 15},
    ):
        with pytest.raises(ValueError):
            run.Check2Config.dry_run(**kwargs)
    for field_change in ({"updates": 199}, {"max_parent_skips": 6}):
        with pytest.raises(ValueError):
            replace(cfg, **field_change)


def test_lock(tmp_path):
    lock = tmp_path / "lock"
    with pytest.raises(RuntimeError), run.TimingLock(lock, info={"experiment": "exp1", "git": "abc"}):
        payload = json.loads(lock.read_text())
        assert payload["pid"] == os.getpid() and payload["experiment"] == "exp1" and payload["git"] == "abc"
        assert "started_utc" in payload
        with pytest.raises(FileExistsError), run.TimingLock(lock):
            pytest.fail("acquired twice")
        raise RuntimeError
    assert not lock.exists()
    with run.TimingLock(lock):
        lock.unlink()
        lock.touch()
    assert lock.exists()


def test_census_command_and_mount(tmp_path, monkeypatch):
    prod = run.Check2Config.production()
    cmd_mac = run.census_command(
        prod, tmp_path / "c2-parents", container="ftl-learn", context="colima-ftl", git="deadbeef", machine="mac"
    )
    assert cmd_mac[:8] == [
        "docker",
        "--context",
        "colima-ftl",
        "exec",
        "-e",
        "FTL_GIT_COMMIT=deadbeef",
        "-e",
        "FTL_MACHINE=mac",
    ]
    assert cmd_mac[8:11] == ["ftl-learn", "python3", "/env/scripts/census.py"]
    assert "--question" in cmd_mac and "--decides" in cmd_mac and "--direction" in cmd_mac and "--stop" in cmd_mac
    assert "--salt" in cmd_mac and "--max-game-hours" in cmd_mac and "103001-103025" in cmd_mac
    dry = run.Check2Config.dry_run()
    cmd_linux = run.census_command(dry, tmp_path / "dry-parents", container="ftl-pc", context=None, git="abc")
    assert cmd_linux[:5] == ["docker", "exec", "-e", "FTL_GIT_COMMIT=abc", "ftl-pc"]
    assert "--question" not in cmd_linux
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: f"true\n{env_dir.resolve()}\n")
    run.verify_container_mount("ftl-pc", context=None, env_dir=env_dir)
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: f"false\n{env_dir.resolve()}\n")
    with pytest.raises(ValueError, match="not running"):
        run.verify_container_mount("ftl-pc", env_dir=env_dir)
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: "true\n/other/env\n")
    with pytest.raises(ValueError, match="mounts /env"):
        run.verify_container_mount("ftl-pc", env_dir=env_dir)


def test_recorded_win_all_outcomes():
    wins = ("destroyed", "dead_crew", "surrendered")
    losses = (
        "gotaway",
        "jumped_away",
        "hostility_ended",
        "enemy_gone",
        "removed",
        "ship_lost",
        "defeat",
        "run_ended",
        run.FROZE,
        "stalled",
        "decision_limit",
        "out_of_limit:beacon",
        "out_of_limit:run",
    )
    for outcome in wins:
        assert run.recorded_win({"outcome": outcome, "win": True, "reward": 1.0}) is True
    for outcome in losses:
        assert run.recorded_win({"outcome": outcome, "win": False, "reward": 0.0}) is False
    for bad in (
        {"outcome": "env_failure", "win": False, "reward": 0.0},
        {"outcome": "no_fight:prelude_limit", "win": False, "reward": 0.0},
        {"outcome": "destroyed", "win": False, "reward": 0.0},
        {"outcome": "destroyed", "win": True, "reward": True},
        {"outcome": "destroyed", "win": True, "reward": 0.0},
        {"outcome": "stalled", "win": 0, "reward": 0.0},
    ):
        with pytest.raises(ValueError):
            run.recorded_win(bad)


def test_thresholds():
    run.check_step_sizes(4, 1, 2)
    run.check_step_sizes(200, 50, 100)
    for updates, rolled, short in ((4, 2, 2), (4, 1, 3), (200, 51, 0), (200, 0, 101)):
        with pytest.raises(run.StopTriggered, match="step_size_pathology"):
            run.check_step_sizes(updates, rolled, short)
    run.check_progress(0, 49, 0)
    run.check_progress(0, 50, 1)
    run.check_progress(1, 50, 0)
    with pytest.raises(run.StopTriggered, match="zero_completion"):
        run.check_progress(0, 50, 0)


def write_record(folder, seed, row, fixture=None):
    with runner.open_record(folder / f"{seed}.jsonl.gz", fixture) as log:
        log.write(json.dumps({"raw": {"seed": seed}, "n": 0}) + "\n")
        log.write(json.dumps({"summary": row}) + "\n")
    launcher.append_summary(folder, folder / f"{seed}.jsonl.gz")


@pytest.mark.parametrize(("scan", "skips", "passes"), [(25, 5, True), (25, 6, False), (26, 6, False)])
def test_yield(monkeypatch, tmp_path, scan, skips, passes):
    cfg = run.Check2Config.dry_run(parents=20, parent_scan_limit=scan)

    def census(config, folder):
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "starts": [{}],
                    "conditions": {
                        "bot": run.REFERENCE,
                        "difficulty": 2,
                        "advanced": True,
                        "limits": run.LIMITS,
                        "salt": 0,
                        "mode": "fast",
                        "backend": "vanilla",
                        "cheat": False,
                        "max_game_hours": 3.0,
                    },
                }
            )
        )
        for seed in config.parent_seeds:
            write_record(folder, seed, {"seed": seed, "outcome": "defeat"})
        # Real census.py appends "worker" to summary.jsonl after closing each trajectory.
        summary_path = kinds.summary_file(folder)
        summary_path.write_text(
            "\n".join(json.dumps(json.loads(ln) | {"worker": 0}) for ln in summary_path.read_text().splitlines()) + "\n"
        )

    def select(_folder, nums, *, fight_number, require_no_standing_pick):
        assert fight_number == 1 and require_no_standing_pick
        if nums[0] <= skips:
            raise launcher.IneligibleFight("record: standing pick at decision 1")
        return {nums[0]: 1}

    monkeypatch.setattr(launcher, "find_fight_starts", select)
    skipped = []

    def perform():
        return run.record_and_select_parents(
            cfg, tmp_path / "parents", lambda _, **e: skipped.append(e), run_census=census
        )

    if passes:
        assert list(perform()[0]) == list(range(6, 26))
    else:
        with pytest.raises(run.StopTriggered, match="parent_yield"):
            perform()
    assert [e["seed"] for e in skipped] == list(range(1, skips + 1))


class SlotFight(Fight):
    def __init__(self, schema, seed, visits):
        super().__init__(schema, seed, (3 if seed % 2 else 1), visits)
        self.spec = SimpleNamespace(seed=seed)

    def close(self):
        pass


class AsyncFight(SlotFight):
    def send_reset(self):
        self.reply = self.reset()

    def recv_reset(self):
        return self.reply

    def send_step(self, pick):
        self.reply = self.step(pick)

    def recv_step(self):
        return self.reply


def test_streaming_targets(schema):
    net = Net(schema, width=16, layers=1, heads=2)
    batches = []
    for cls in (SlotFight, AsyncFight):
        visits, started, done = [], [], []

        def make(seed, cls=cls, started=started, visits=visits):
            started.append(seed)
            return cls(schema, seed, visits)

        with PersistentCollector(make, range(1, 20), 2, torch.Generator(), on_episode_done=done.append) as stream:
            first = stream.collect(net, 4, 1.0, 1.0)
            second = stream.collect(net, 4, 1.0, 1.0)
        assert started == list(range(1, len(started) + 1))
        assert visits == [1, 2, 1, 3, 1, 3, 4, 3]
        for predict, target in ((ppo.expected, first.target_a), (ppo.graded, first.target_b)):
            v1 = predict(net, cls(schema, 1, []).frame)
            v3 = predict(net, cls(schema, 3, []).frame)
            assert target.tolist() == pytest.approx([5 + v1, 3, 3 + v1, 4 + v3], abs=1e-5)
        # Second update ends three fights. Seed 1 started two steps earlier; seed 3 one step earlier.
        assert second.target_a.tolist() == pytest.approx([4, 11, 5, 6], abs=1e-5)
        assert second.target_b.tolist() == pytest.approx([4, 11, 5, 6], abs=1e-5)
        for estimate, mse in ((ppo.expected, second.estimate_a_mse), (ppo.graded, second.estimate_b_mse)):
            squared = []
            for seed, returns in ((1, [9, 7, 4]), (3, [15, 11, 6]), (4, [5])):
                predicted = estimate(net, cls(schema, seed, []).frame)
                squared.extend((r - predicted) ** 2 for r in returns)
            assert mse == pytest.approx(sum(squared) / 7, rel=1e-5)
        batches.append((first, second))
    for x, y in zip(*batches, strict=True):
        assert torch.equal(x.picks, y.picks)
        assert torch.equal(x.target_b, y.target_b)


def test_unstarted(schema):
    net = Net(schema, width=16, layers=1, heads=2)

    def make(seed):
        fight = SlotFight(schema, seed, [])
        if seed in (1, 2):
            fight.reset = lambda: (None, {"reason": "no_fight:prelude_limit"})
        return fight

    for limit in (1, 2):
        done = []
        with PersistentCollector(
            make, range(1, 10), 1, torch.Generator(), on_episode_done=done.append, max_unstarted=limit
        ) as stream:
            if limit == 1:
                with pytest.raises(ValueError, match="unstarted"):
                    stream.collect(net, 1)
            else:
                assert stream.collect(net, 1).unstarted == 2
        assert [s.seed for s in done] == [1, 2]


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    cfg = run.Check2Config.dry_run(
        parent_first=71, parent_scan_limit=1, parents=1, workers=1, learning_first=101, decisions=4, updates=1
    )
    monkeypatch.setattr(run, "LIMITS", test_bridge.PARENT_LIMITS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (run.ROOT, run.ROOT / "env", run.ROOT / "tests_train"))))

    def census(_config, folder):
        folder.parent.mkdir(exist_ok=True)

        class Parent(test_bridge.ParentBot):
            name = run.REFERENCE

        test_bridge.saved_parent(folder.parent, monkeypatch, 71, name=folder.name, bot_cls=Parent)
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["starts"][0]["machine"] = {"name": "test", "cpu": "test"}
        path.write_text(json.dumps(manifest))
        launcher.append_summary(folder, folder / "71.jsonl.gz")

    def episode(spec):
        return bridge.BridgeEpisode(
            spec,
            bundle(),
            python_cmd=bridge.local_command(),
            backend="test_bridge:saved_backend" if spec.branch else "test_bridge:Synthetic",
        )

    return run.Experiment(
        cfg,
        "check",
        tmp_path / "state",
        tmp_path / "runs",
        bundle(),
        git="abc",
        run_census=census,
        episode_factory=episode,
    )


def test_experiment(experiment, monkeypatch):
    from scripts import runs

    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    observed = []
    actual = check2.update_paired

    def update(net, opt, batch, settings, draws, *, grader_draws):
        observed.append((run.state_hash(net), batch.picks.clone(), draws.get_state(), grader_draws))
        return actual(net, opt, batch, settings, draws, grader_draws=grader_draws)

    monkeypatch.setattr(check2, "update_paired", update)
    eval_net_hashes = []
    actual_best = ppo.best

    def spy_best(net, frame):
        eval_net_hashes.append(run.state_hash(net))
        return actual_best(net, frame)

    monkeypatch.setattr(ppo, "best", spy_best)
    report = experiment.run()
    assert report["status"] == "complete", report
    assert report["faults"] == 0 and not report["check2_passed"]
    assert "q2" not in report and "adopt_grader_epochs_3" not in report
    assert len(observed) == 1
    (a,) = observed
    assert a[3] is None
    assert sorted(p.name for p in (experiment.state / "weights").iterdir()) == ["ppo-ge0-p0.pt"]
    ckpt_hashes = {}
    for ckpt_path in (experiment.state / "weights").iterdir():
        ckpt = torch.load(ckpt_path, weights_only=True)
        assert all(t.device.type == "cpu" for t in ckpt["state_dict"].values())
        ckpt_hashes[ckpt_path.stem] = ckpt["sha256"]
    init_hash = a[0]
    assert len({init_hash, ckpt_hashes["ppo-ge0-p0"]}) == 2
    events = [json.loads(line) for line in (experiment.state / "events.jsonl").read_text().splitlines()]
    assert all("ge3" not in json.dumps(ev) for ev in events)
    assert events[0]["event"] == "launch" and events[0]["cap_basis"] == "active"
    assert report["cap_basis"] == "active" and report["paused_s"] == 0.0 and report["pauses"] == 0
    assert report["total_s"] == pytest.approx(report["active_s"])
    eval_events = [e for e in events if e["event"] == "eval_folder"]
    assert len(eval_events) == 8
    expected_by_arm = {
        "init": init_hash,
        "ppo-ge0": ckpt_hashes["ppo-ge0-p0"],
        "uniform-v2": None,
        run.REFERENCE: None,
    }
    for ev in eval_events:
        assert ev["net_sha256"] == expected_by_arm[ev["arm"]]
        assert "wins" not in ev and "outcomes" not in ev
        assert ev["summary_sha256"] == run.file_hash(kinds.summary_file(experiment.runs / ev["name_of_run"]))
    assert set(eval_net_hashes) == {init_hash, ckpt_hashes["ppo-ge0-p0"]}
    assert report["device"] == "cpu"
    records = runs.collect([experiment.runs])
    assert len(records) == 10
    for r in records:
        assert not r["disagree"] and "REFUSED" not in "\n".join(runs.describe(r))
    assert not (experiment.runs / "check-train-p0-ppo-ge3").exists()
    assert json.loads((experiment.state / "report.json").read_text()) == json.loads(json.dumps(report))


@pytest.mark.parametrize(
    "fault", [FloatingPointError("nan"), ValueError("manifest"), bridge.BridgeFault("test", "bad")]
)
def test_stop_no_early_pass(experiment, monkeypatch, fault):
    calls = []

    def fail(*args):
        calls.append(args)
        raise fault

    monkeypatch.setattr(experiment, "train_arm", fail)
    monkeypatch.setattr(check2, "evaluate_paired_wins", lambda *_a, **_kw: pytest.fail("judged during training"))
    result = experiment.run()
    assert calls == [(0,)]
    assert result["status"] == "halted" and not result["check2_passed"] and result["faults"] == 1


def test_wall_clock(experiment, monkeypatch):
    ticks = iter([0, 0, run.WALL_CAP])
    experiment.clock = lambda: next(ticks, run.WALL_CAP)
    monkeypatch.setattr(check2, "evaluate_paired_wins", lambda *_a, **_kw: pytest.fail("judged incomplete run"))
    result = experiment.run()
    assert result["status"] == "incomplete" and result["stop_reason"] == "wall_clock_cap"
    assert not result["check2_passed"] and not experiment.parent.exists()


@pytest.mark.parametrize(
    "defect",
    [
        "ok",
        "manifest",
        "criterion",
        "mark",
        "once",
        "summary",
        "summary_decisions",
        "env_failure",
        "missing",
        "corrupt",
        "difficulty",
        "limits",
        "expose_hidden",
        "bot_options",
        "whole",
        "extra_file",
        "wrong_branch_index",
        "wrong_marks_keys",
        "wrong_at",
        "wrong_summary_bot",
        "wrong_summary_manifest",
        "missing_version_reward_v2",
        "missing_version_timestep_gae",
        "missing_version_trajectory",
    ],
)
def test_disk_records(tmp_path, defect):
    whole = "a" * 64
    mark = {
        "seed": 71,
        "kind": kinds.MIXED,
        "index": 1 if defect == "wrong_branch_index" else 0,
        "at": 99 if defect == "wrong_at" else 2,
        "mix": "abc",
        "whole": whole,
    }
    record_mark = dict(mark)
    if defect == "mark":
        record_mark["at"] = 3
    if defect == "once":
        record_mark.pop("mix")
        record_mark["kind"] = kinds.ONCE
    marks = {"71": mark}
    if defect == "wrong_marks_keys":
        marks["72"] = dict(mark, seed=72)
    conditions = {
        "backend": "vanilla",
        "mode": "fast",
        "cheat": False,
        "difficulty": 0 if defect == "difficulty" else 2,
        "advanced": True,
        "salt": 0,
        "surrender_wins": True,
        "max_game_hours": 3.0,
        "limits": (run.LIMITS | {"max_decisions": 100}) if defect == "limits" else run.LIMITS,
        "bot": "init",
        "parent": {"kind": "branch", "marks": marks},
    }
    if defect == "expose_hidden":
        conditions["expose_hidden"] = True
    if defect == "bot_options":
        conditions["bot_options"] = {"draw": 0}
    path = tmp_path / "manifest.json"
    previous_and_current = {
        "missing_version_reward_v2": run.LOOKING_DIAGNOSTIC_REWARD_V2_CRITERION,
        "missing_version_trajectory": run.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION,
        "missing_version_timestep_gae": run.LOOKING_DIAGNOSTIC_TIMESTEP_GAE_CRITERION,
    }
    stated = (
        previous_and_current[defect] | {"kind": "looking", "block": None} if defect in previous_and_current else None
    )
    path.write_text(json.dumps({"conditions": conditions, "stated": stated}))
    digest = launcher.manifest_digest(tmp_path)
    fixture = {"branch": record_mark}
    summary = {
        "seed": 71,
        "bot": "ppo-ge0" if defect == "wrong_summary_bot" else "init",
        "manifest_sha256": ("f" * 64) if defect == "wrong_summary_manifest" else digest,
        "decisions": 5,
        "win": True,
        "reward_version": 2,
        "reward": 0.75,
        "outcome": "destroyed",
        "fixture": fixture,
    }
    if defect == "env_failure":
        summary.update(outcome="env_failure")
    if defect in previous_and_current:
        del summary["reward_version"]
        summary["reward"] = 1  # Otherwise valid even as a legacy binary-reward record.
    write_record(tmp_path, 71, summary, fixture)
    if defect == "extra_file":
        (tmp_path / "999.jsonl.gz").write_bytes(b"extra")
    if defect == "manifest":
        path.write_text(path.read_text() + " ")
    if defect == "summary":
        kinds.summary_file(tmp_path).write_text(json.dumps(summary | {"win": False}))
    if defect == "summary_decisions":
        kinds.summary_file(tmp_path).write_text(json.dumps(summary | {"decisions": 999}))
    trajectory = tmp_path / "71.jsonl.gz"
    if defect == "missing":
        trajectory.unlink()
    if defect == "corrupt":
        trajectory.write_bytes(b"corrupt")
    wanted_stated = run.CRITERION if defect == "criterion" else stated
    wanted_wholes = {71: "b" * 64} if defect == "whole" else {71: whole}
    values, errors = run.read_arm_from_disk(
        tmp_path, {71: 2}, digest, wanted_stated, "init", 0, pair=0, wholes=wanted_wholes
    )
    assert len(errors) == int(defect != "ok")
    assert values.tolist() == [int(defect == "ok")]
    if defect in previous_and_current:
        assert "missing reward version for diagnostic" in errors[0]


def test_dry_run_never_passes_even_with_full_design(monkeypatch, tmp_path):
    import numpy as np

    cfg = run.Check2Config.dry_run(pairs=10, parents=20, parent_scan_limit=25, learning_first=101, slice_size=10)
    starts = dict.fromkeys(cfg.parent_seeds[:20], 2)

    def disk(_folder, seeds, _digest, stated, arm, branch, **_kw):
        assert stated is None
        if arm == "ppo-ge0":
            return np.full(len(seeds), int(branch == 0), dtype=np.int8), []
        return np.zeros(len(seeds), dtype=np.int8), []

    monkeypatch.setattr(run, "read_arm_from_disk", disk)
    result = run.judge_from_disk(cfg, tmp_path, "exp", starts, {})
    assert result["q1"]["passes"]
    assert not result["check2_passed"]
    assert "q2" not in result and "adopt_grader_epochs_3" not in result


@pytest.mark.parametrize("fault_arm", ["uniform-v2", run.REFERENCE])
def test_reference_arm_fault_blocks_pass(monkeypatch, tmp_path, fault_arm):
    import numpy as np

    cfg = run.Check2Config.production()
    starts = dict.fromkeys(cfg.parent_seeds[:20], 2)

    def disk(_folder, seeds, _digest, _stated, arm, branch, pair=0, **_kw):
        if arm == fault_arm and pair == 0 and branch == 0:
            return np.zeros(len(seeds), dtype=np.int8), ["synthetic ref fault"]
        return np.full(len(seeds), int(arm == "ppo-ge0"), dtype=np.int8), []

    monkeypatch.setattr(run, "read_arm_from_disk", disk)
    result = run.judge_from_disk(cfg, tmp_path, "exp", starts, {})
    assert result["faults"] == 1 and not result["check2_passed"]


def test_incomplete_eval(experiment, monkeypatch):
    monkeypatch.setattr(experiment, "train_arm", lambda *_: None)
    launches = []

    def evaluate(_starts, _wholes, arm, pair, branch):
        launches.append((arm, pair, branch))
        if branch == 1:
            raise ValueError("missing mark")

    monkeypatch.setattr(experiment, "evaluate_folder", evaluate)
    monkeypatch.setattr(check2, "evaluate_paired_wins", lambda *_a, **_kw: pytest.fail("judged incomplete evaluation"))
    result = experiment.run()
    assert launches == [("init", 0, 0), ("init", 0, 1)]
    assert result["faults"] == 1 and not result["check2_passed"]


def test_training_stops_on_update_fifty(experiment, monkeypatch):
    experiment.config = replace(experiment.config, updates=51)

    def collect(_self, _net, _decisions, _gamma, _lam):
        return SimpleNamespace(
            completed=0, wins=0, truncated=1, unstarted=0, sim_frames=1, estimate_a_mse=None, estimate_b_mse=None
        )

    monkeypatch.setattr(PersistentCollector, "collect", collect)
    monkeypatch.setattr(
        check2, "update_paired", lambda *_a, **_kw: {"steps": 1, "shortened": False, "rolled_back": False}
    )
    result = experiment.run()
    updates = [
        r
        for r in map(json.loads, (experiment.state / "events.jsonl").read_text().splitlines())
        if r["event"] == "update"
    ]
    assert [r["update"] for r in updates] == list(range(1, 51))
    assert {r["arm"] for r in updates} == {"ppo-ge0"}
    assert result["stop_reason"] == "zero_completion" and not result["check2_passed"]


@pytest.mark.parametrize("dirty,confirm", [(b"", False), (b" M learn/model.py", True)])
def test_cli_refuses_before_launch(tmp_path, monkeypatch, dirty, confirm):
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: dirty)
    with pytest.raises(SystemExit, match="2"):
        run.main(
            [
                "--mode",
                "production",
                "--experiment",
                "refuse",
                "--bundle",
                str(tmp_path / "absent"),
                "--state-dir",
                str(tmp_path / "state"),
                *(["--confirm-production"] if confirm else []),
            ]
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("defect,reason", [("short", "step_size_pathology"), ("nan", "FloatingPointError")])
def test_bad_update_halts_before_next_arm(experiment, monkeypatch, defect, reason):
    experiment.config = replace(experiment.config, pairs=2, slice_size=50)

    def update(*_args, **_kwargs):
        return {
            "steps": 1,
            "shortened": True,
            "rolled_back": False,
            "entropy": float("nan") if defect == "nan" else 0.1,
        }

    monkeypatch.setattr(check2, "update_paired", update)
    result = experiment.run()
    assert result["stop_reason"] == reason and not result["check2_passed"]
    assert result["faults"] == int(defect == "nan")
    assert not (experiment.runs / "check-train-p1-ppo-ge0").exists()
    assert not (experiment.runs / "check-eval-init-p0-b0").exists()


def test_deadline_before_next_update(experiment, monkeypatch):
    now = [0.0]
    experiment.clock = lambda: now[0]
    original = experiment.event

    def event(name, **fields):
        original(name, **fields)
        if name == "update":
            now[0] = run.WALL_CAP

    experiment.event = event
    experiment.config = replace(experiment.config, updates=2)
    monkeypatch.setattr(
        check2, "update_paired", lambda *_a, **_kw: {"steps": 1, "shortened": False, "rolled_back": False}
    )
    result = experiment.run()
    assert result["stop_reason"] == "wall_clock_cap" and not result["check2_passed"]
    assert (
        len(
            [
                r
                for r in map(json.loads, (experiment.state / "events.jsonl").read_text().splitlines())
                if r["event"] == "update"
            ]
        )
        == 1
    )


def test_deadline_before_each_eval_launch(experiment, monkeypatch):
    now = [0.0]
    experiment.clock = lambda: now[0]
    actual = launcher.make_branch_specs

    def specs(*args, **kwargs):
        plan = actual(*args, **kwargs)
        now[0] = run.WALL_CAP
        return plan

    monkeypatch.setattr(experiment, "train_arm", lambda *_: None)
    monkeypatch.setattr(experiment, "restored", lambda *_: None)
    monkeypatch.setattr(launcher, "make_branch_specs", specs)
    monkeypatch.setattr(experiment, "episode", lambda *_: pytest.fail("launched after deadline"))
    result = experiment.run()
    assert result["stop_reason"] == "wall_clock_cap" and not result["check2_passed"]
    assert not list((experiment.runs / "check-eval-init-p0-b0").glob("*.gz"))


def test_mid_run_bridge_fault_recorded_in_summary(experiment):
    from scripts import runs

    # Seed 21 raises GameCrashed in test_bridge:Synthetic; summary.jsonl must record env_failure.
    experiment.config = replace(experiment.config, learning_first=21, slice_size=10, parent_first=71)
    result = experiment.run()
    assert result["status"] == "halted" and result["stop_reason"] == "BridgeFault" and result["faults"] == 1
    assert not result["check2_passed"]
    assert not (experiment.runs / "check-eval-init-p0-b0").exists()
    train_folder = experiment.runs / "check-train-p0-ppo-ge0"
    rows = kinds.summaries(train_folder)
    assert len(rows) == 1 and rows[0][0]["seed"] == 21 and rows[0][0]["outcome"] == "env_failure"
    entry = next(r for r in runs.collect([experiment.runs]) if r["name"].endswith("check-train-p0-ppo-ge0"))
    described = "\n".join(runs.describe(entry))
    assert "env_failure 1" in described and "REFUSED" not in described and not entry["disagree"]


def test_eval_step_loop_deadline(experiment, monkeypatch):
    now = [0.0]
    experiment.clock = lambda: now[0]
    monkeypatch.setattr(experiment, "train_arm", lambda *_: None)
    monkeypatch.setattr(
        experiment,
        "restored",
        lambda *_a: Net(experiment.schema, width=16, layers=1, heads=2, priors=experiment.bundle).eval(),
    )
    orig_episode = experiment.episode

    def wrapped(spec):
        ep = orig_episode(spec)
        orig_recv = ep.recv_reset

        def after_reset():
            out = orig_recv()
            now[0] = run.WALL_CAP
            return out

        ep.recv_reset = after_reset
        return ep

    experiment.episode = wrapped
    monkeypatch.setattr(check2, "evaluate_paired_wins", lambda *_a, **_kw: pytest.fail("judged after deadline"))
    result = experiment.run()
    assert (
        result["stop_reason"] == "wall_clock_cap" and result["status"] == "incomplete" and not result["check2_passed"]
    )


def test_early_step_size_pathology_halts_mid_run(experiment, monkeypatch):
    experiment.config = replace(experiment.config, updates=4)
    calls = [0]

    def update(*_args, **_kwargs):
        calls[0] += 1
        return {"steps": 1, "shortened": True, "rolled_back": True, "entropy": 0.1}

    monkeypatch.setattr(check2, "update_paired", update)
    result = experiment.run()
    assert result["stop_reason"] == "step_size_pathology" and not result["check2_passed"]
    # 2 rollbacks out of 4 updates (> 25%) halts immediately on update 2 without running updates 3-4.
    assert calls[0] == 2


def test_unpinned_device_refused_before_parents(experiment, monkeypatch):
    monkeypatch.setattr(ppo, "pinned", lambda *_a, **_kw: False)
    monkeypatch.setattr(experiment, "run_census", lambda *_a, **_kw: pytest.fail("spent parents while unpinned"))
    result = experiment.run()
    assert result["status"] == "halted" and result["faults"] == 1 and not experiment.parent.exists()


def test_parent_manifest_code_and_git_checks(tmp_path):
    cfg = run.Check2Config.production()

    def bad_census(mode):
        def _run(config, folder):
            folder.mkdir()
            starts = (
                [{"code": "aaa", "git": "good"}, {"code": "bbb", "git": "good"}]
                if mode == "code"
                else [{"code": "aaa", "git": "other"}]
            )
            (folder / "manifest.json").write_text(
                json.dumps(
                    {
                        "starts": starts,
                        "stated": config.stated,
                        "conditions": {
                            "bot": run.REFERENCE,
                            "difficulty": 2,
                            "advanced": True,
                            "limits": run.LIMITS,
                            "salt": 0,
                            "mode": "fast",
                            "backend": "vanilla",
                            "cheat": False,
                            "max_game_hours": 3.0,
                        },
                    }
                )
            )

        return _run

    with pytest.raises(ValueError, match="inconsistent code"):
        run.record_and_select_parents(cfg, tmp_path / "p-code", lambda *_, **__: None, run_census=bad_census("code"))
    with pytest.raises(ValueError, match="git differs"):
        run.record_and_select_parents(
            cfg, tmp_path / "p-git", lambda *_, **__: None, run_census=bad_census("git"), expected_git="good"
        )
    # Tampering with any field other than census's "worker" in parent summary.jsonl must fail.
    dry_cfg = run.Check2Config.dry_run(parents=1, parent_scan_limit=1)

    def tampered_census(_config, folder):
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "starts": [{"code": "aaa", "git": "good"}],
                    "conditions": {
                        "bot": run.REFERENCE,
                        "difficulty": 2,
                        "advanced": True,
                        "limits": run.LIMITS,
                        "salt": 0,
                        "mode": "fast",
                        "backend": "vanilla",
                        "cheat": False,
                        "max_game_hours": 3.0,
                    },
                }
            )
        )
        write_record(folder, 1, {"seed": 1, "outcome": "defeat"})
        kinds.summary_file(folder).write_text(json.dumps({"seed": 1, "outcome": "victory", "worker": 0}) + "\n")

    with pytest.raises(ValueError, match="parent record integrity failure"):
        run.record_and_select_parents(
            dry_cfg, tmp_path / "p-tampered", lambda *_, **__: None, run_census=tampered_census
        )


def test_eval_bridge_fault_recorded_in_summary(experiment, monkeypatch):
    from scripts import runs

    monkeypatch.setattr(experiment, "train_arm", lambda *_: None)
    monkeypatch.setattr(
        experiment,
        "restored",
        lambda *_a: Net(experiment.schema, width=16, layers=1, heads=2, priors=experiment.bundle).eval(),
    )
    orig_episode = experiment.episode

    def crash_on_step(spec):
        # Write a real branch record, then fail via invalid pick inside the worker so fight.fault writes env_failure.
        ep = orig_episode(spec)
        orig_send = ep.send_step

        def bad_step(_pick):
            ep._write({"cmd": "step", "pick": 9999})
            ep._awaiting = "step"

        ep.send_step = bad_step
        _ = orig_send
        return ep

    experiment.episode = crash_on_step
    result = experiment.run()
    assert result["status"] == "halted" and result["stop_reason"] == "BridgeFault" and result["faults"] == 1
    assert not result["check2_passed"]
    eval_folder = experiment.runs / "check-eval-init-p0-b0"
    rows = kinds.summaries(eval_folder)
    assert len(rows) == 1 and rows[0][0]["seed"] == 71 and rows[0][0]["outcome"] == "env_failure"
    entry = next(r for r in runs.collect([experiment.runs]) if r["name"].endswith("check-eval-init-p0-b0"))
    described = "\n".join(runs.describe(entry))
    assert "env_failure 1" in described and "REFUSED" not in described and not entry["disagree"]


def test_disk_records_uniform_draw(tmp_path):
    whole = "a" * 64
    mark = {"seed": 71, "kind": kinds.MIXED, "index": 0, "at": 2, "mix": "abc", "whole": whole}
    conditions = {
        "backend": "vanilla",
        "mode": "fast",
        "cheat": False,
        "difficulty": 2,
        "advanced": True,
        "salt": 0,
        "surrender_wins": True,
        "max_game_hours": 3.0,
        "limits": run.LIMITS,
        "bot": "uniform-v2",
        "bot_options": {"draw": 3},
        "parent": {"kind": "branch", "marks": {"71": mark}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"conditions": conditions}))
    digest = launcher.manifest_digest(tmp_path)
    fixture = {"branch": mark}
    summary = {
        "seed": 71,
        "bot": "uniform-v2",
        "manifest_sha256": digest,
        "win": False,
        "reward": 0.0,
        "outcome": "ship_lost",
        "fixture": fixture,
    }
    write_record(tmp_path, 71, summary, fixture)
    vals_ok, errs_ok = run.read_arm_from_disk(
        tmp_path, {71: 2}, digest, None, "uniform-v2", 0, pair=3, wholes={71: whole}
    )
    assert not errs_ok and vals_ok.tolist() == [0]
    _, errs_bad = run.read_arm_from_disk(tmp_path, {71: 2}, digest, None, "uniform-v2", 0, pair=4, wholes={71: whole})
    assert len(errs_bad) == 1 and "draw" in errs_bad[0]


def test_pass_rule_arguments_pinned(monkeypatch, tmp_path):
    import numpy as np

    cfg = run.Check2Config.production()
    starts = dict.fromkeys(cfg.parent_seeds[:20], 2)
    by_arm = {"init-sampled": 0, "ppo-ge0-sampled": 1, "uniform-v2": 0, run.REFERENCE: 0}
    reward_flags = []

    def disk(_folder, seeds, _digest, _stated, arm, branch, pair=0, **kw):
        reward_flags.append(kw.get("require_reward_version"))
        if arm == "ppo-ge0-sampled" and pair == 0 and branch == 1:
            return np.zeros(len(seeds), dtype=np.int8), []
        return np.full(len(seeds), by_arm[arm], dtype=np.int8), []

    calls = []
    actual = check2.evaluate_paired_wins

    def spy(wins_a, wins_b, **kwargs):
        calls.append((wins_a.copy(), wins_b.copy(), kwargs))
        return actual(wins_a, wins_b, **kwargs)

    monkeypatch.setattr(run, "read_arm_from_disk", disk)
    monkeypatch.setattr(check2, "evaluate_paired_wins", spy)
    result = run.judge_from_disk(cfg, tmp_path, "exp", starts, {})
    assert len(calls) == 1 and result["check2_passed"] is True
    assert "q2" not in result and "adopt_grader_epochs_3" not in result
    (q1_a, q1_b, q1_kw) = calls[0]
    assert q1_kw == {
        "delta": 0.05,
        "confidence": 0.975,
        "replicates": 10_000,
        "seed": 0,
        "min_pairs": 10,
        "min_parents": 20,
        "faults_a": 0,
        "faults_b": 0,
    }
    assert q1_a.sum() == 0 and q1_b.sum() == 380
    assert len(reward_flags) == 62 and set(reward_flags) == {True}


def test_g4_and_state_forgeries(experiment, monkeypatch):
    import shutil

    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    report = experiment.run()
    assert report["status"] == "complete" and report["faults"] == 0
    starts = {71: 2}
    replay = launcher._load_replay()
    wholes = {71: replay.Parent(experiment.parent / "71.jsonl.gz").whole()}

    # Baseline disk check with state_dir passes.
    clean = run.judge_from_disk(
        experiment.config,
        experiment.runs,
        experiment.exp,
        starts,
        experiment.digests,
        wholes=wholes,
        state_dir=experiment.state,
    )
    assert clean["faults"] == 0

    # N1 / missing-eval / checkpoint-tamper forgeries on state_dir.
    events_path = experiment.state / "events.jsonl"
    original_events = events_path.read_text()
    rows = [json.loads(ln) for ln in original_events.splitlines()]
    ge0_sha = next(r["sha256"] for r in rows if r["event"] == "checkpoint" and r["arm"] == "ppo-ge0")

    # N1: init eval_folder records ge0's net hash.
    n1_rows = [
        (r | {"net_sha256": ge0_sha}) if r.get("event") == "eval_folder" and r.get("arm") == "init" else r for r in rows
    ]
    events_path.write_text("\n".join(map(json.dumps, n1_rows)) + "\n")
    judged_n1 = run.judge_from_disk(
        experiment.config,
        experiment.runs,
        experiment.exp,
        starts,
        experiment.digests,
        wholes=wholes,
        state_dir=experiment.state,
    )
    assert judged_n1["faults"] == 2 and judged_n1["errors"]["init"] and not judged_n1["check2_passed"]

    # Missing eval_folder event refused.
    events_path.write_text(
        "\n".join(json.dumps(r) for r in rows if r.get("name_of_run") != "check-eval-init-p0-b0") + "\n"
    )
    judged_missing = run.judge_from_disk(
        experiment.config,
        experiment.runs,
        experiment.exp,
        starts,
        experiment.digests,
        wholes=wholes,
        state_dir=experiment.state,
    )
    assert judged_missing["faults"] == 1 and judged_missing["errors"]["init"]
    events_path.write_text(original_events)

    # Checkpoint tampered on disk refused.
    ckpt_path = experiment.state / "weights" / "ppo-ge0-p0.pt"
    original_ckpt = ckpt_path.read_bytes()
    ckpt_path.write_bytes(original_ckpt + b"\x00")
    judged_ckpt = run.judge_from_disk(
        experiment.config,
        experiment.runs,
        experiment.exp,
        starts,
        experiment.digests,
        wholes=wholes,
        state_dir=experiment.state,
    )
    assert judged_ckpt["faults"] >= 1 and judged_ckpt["errors"]["ppo-ge0"]
    ckpt_path.write_bytes(original_ckpt)

    # G4: replace init-p0-b0's trajectory and summary with ppo-ge0-p0-b0's while keeping init-p0-b0's manifest.
    init_dir = experiment.runs / "check-eval-init-p0-b0"
    ge0_dir = experiment.runs / "check-eval-ppo-ge0-p0-b0"
    shutil.copy2(ge0_dir / "71.jsonl.gz", init_dir / "71.jsonl.gz")
    shutil.copy2(kinds.summary_file(ge0_dir), kinds.summary_file(init_dir))
    for state_arg in (None, experiment.state):
        judged_g4 = run.judge_from_disk(
            experiment.config,
            experiment.runs,
            experiment.exp,
            starts,
            experiment.digests,
            wholes=wholes,
            state_dir=state_arg,
        )
        assert judged_g4["faults"] >= 1 and judged_g4["errors"]["init"] and not judged_g4["check2_passed"]


def test_unexpected_ge3_artifacts_refused(experiment, monkeypatch):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    report = experiment.run()
    assert report["status"] == "complete" and report["faults"] == 0
    starts = {71: 2}
    replay = launcher._load_replay()
    wholes = {71: replay.Parent(experiment.parent / "71.jsonl.gz").whole()}

    def judge(state_dir=experiment.state, digests=experiment.digests):
        return run.judge_from_disk(
            experiment.config, experiment.runs, experiment.exp, starts, digests, wholes=wholes, state_dir=state_dir
        )

    # Unrelated experiment folder in shared runs/ is ignored.
    unrelated = experiment.runs / "other-exp-train-p0-ppo-ge3"
    unrelated.mkdir()
    assert judge()["faults"] == 0
    unrelated.rmdir()

    # Unexpected ge3 and out-of-design folders for this experiment are refused even without state_dir.
    for folder_name in (
        "check-train-p0-ppo-ge3",
        "check-eval-ppo-ge3-p0-b0",
        "check-train-p10-ppo-ge0",
        "check-eval-ppo-ge0-p10-b0",
        "check-eval-init-p0-b2",
        "check-eval-ref-one-request-event-b2",
        "check-eval-ref-other-b0",
    ):
        extra = experiment.runs / folder_name
        extra.mkdir()
        for state_arg in (None, experiment.state):
            judged = judge(state_dir=state_arg)
            assert judged["faults"] == 1 and judged["errors"]["unexpected"] and not judged["check2_passed"]
        extra.rmdir()

    # Unexpected ge3 digest entry is refused.
    judged_digest = judge(digests=experiment.digests | {"check-eval-ppo-ge3-p0-b0": "a" * 64})
    assert judged_digest["faults"] >= 1 and judged_digest["errors"]["unexpected"]

    # Direct read_arm_from_disk call for ppo-ge3 is refused as unexpected.
    _, arm_errs = run.read_arm_from_disk(
        experiment.runs / "check-eval-ppo-ge0-p0-b0",
        starts,
        experiment.digests["check-eval-ppo-ge0-p0-b0"],
        None,
        "ppo-ge3",
        0,
        pair=0,
        wholes=wholes,
    )
    assert len(arm_errs) == 1 and "unexpected arm" in arm_errs[0]

    # Unexpected ge3 checkpoint file in state/weights is refused.
    extra_ckpt = experiment.state / "weights" / "ppo-ge3-p0.pt"
    extra_ckpt.write_bytes(b"unexpected")
    judged_weight = judge()
    assert judged_weight["faults"] >= 1 and judged_weight["errors"]["unexpected"]
    extra_ckpt.unlink()

    # Unexpected ge3 events in events.jsonl are each refused individually.
    events_path = experiment.state / "events.jsonl"
    original_events = events_path.read_text()
    rows = [json.loads(ln) for ln in original_events.splitlines()]
    extra_events = [
        {"event": "claimed", "elapsed_s": 1.0, "name_of_run": "check-train-p0-ppo-ge3", "manifest_sha256": "a" * 64},
        {
            "event": "training",
            "elapsed_s": 1.0,
            "pair": 0,
            "arm": "ppo-ge3",
            "init_sha256": "a" * 64,
            "settings": {"grader_epochs": 3},
        },
        {"event": "update", "elapsed_s": 1.0, "pair": 0, "arm": "ppo-ge3", "update": 1},
        {"event": "checkpoint", "elapsed_s": 1.0, "pair": 0, "arm": "ppo-ge3", "sha256": "a" * 64},
        {
            "event": "eval_folder",
            "elapsed_s": 1.0,
            "name_of_run": "check-eval-ppo-ge3-p0-b0",
            "arm": "ppo-ge3",
            "pair": 0,
            "branch": 0,
        },
    ]
    for extra_ev in extra_events:
        events_path.write_text(original_events + json.dumps(extra_ev) + "\n")
        judged_ev = judge()
        assert judged_ev["faults"] >= 1 and judged_ev["errors"]["unexpected"] and not judged_ev["check2_passed"]

    # Disguised grader_epochs=3 inside a ppo-ge0 training event is also refused.
    tampered = [
        (r | {"settings": r["settings"] | {"grader_epochs": 3}}) if r.get("event") == "training" else r for r in rows
    ]
    events_path.write_text("\n".join(map(json.dumps, tampered)) + "\n")
    judged_ge = judge()
    assert judged_ge["faults"] >= 1 and judged_ge["errors"]["ppo-ge0"] and not judged_ge["check2_passed"]
    events_path.write_text(original_events)
    assert judge()["faults"] == 0


def test_run_folder_ownership_ignores_siblings_and_files(experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    report = experiment.run()
    assert report["status"] == "complete" and report["faults"] == 0
    starts = {71: 2}
    replay = launcher._load_replay()
    wholes = {71: replay.Parent(experiment.parent / "71.jsonl.gz").whole()}

    def judge():
        return run.judge_from_disk(
            experiment.config,
            experiment.runs,
            experiment.exp,
            starts,
            experiment.digests,
            wholes=wholes,
            state_dir=experiment.state,
        )

    # Clean sibling with a hyphenated longer name must not fault judgment.
    siblings = [
        experiment.runs / name
        for name in (
            "check-extra-parents",
            "check-extra-train-p0-ppo-ge0",
            "check-extra-eval-init-p0-b0",
            "check-extra-eval-ref-one-request-event-b0",
        )
    ]
    for path in siblings:
        path.mkdir()
    assert judge()["faults"] == 0

    # Active TimingLock and plain files under runs/ must not fault judgment.
    plain_files = [experiment.runs / "check-notes.txt", experiment.runs / "check-train-p0-ppo-ge3"]
    for path in plain_files:
        path.write_text("plain")
    with run.TimingLock(experiment.runs / "check-timing.lock", info={"experiment": "check"}):
        assert judge()["faults"] == 0
    for path in plain_files:
        path.unlink()
    for path in siblings:
        path.rmdir()

    # Shorter-prefix experiment ("c2") coexists cleanly with "c2-prod1-*" sibling folders and a lock file in runs/.
    shared_runs = tmp_path / "shared-runs"
    shared_runs.mkdir()
    for sibling in (
        "c2-prod1-parents",
        "c2-prod1-train-p0-ppo-ge0",
        "c2-prod1-eval-init-p0-b0",
        "c2-prod1-eval-ref-one-request-event-b0",
        "c2-extra-parents",
    ):
        (shared_runs / sibling).mkdir()
    (shared_runs / "c2-notes.txt").write_text("note")
    short_exp = run.Experiment(
        experiment.config,
        "c2",
        tmp_path / "c2-state",
        shared_runs,
        experiment.bundle,
        git="abc",
        run_census=experiment.run_census,
        episode_factory=experiment.episode,
    )
    with run.TimingLock(shared_runs / "c2-timing.lock", info={"experiment": "c2"}):
        short_report = short_exp.run()
    assert short_report["status"] == "complete" and short_report["faults"] == 0
    short_wholes = {71: replay.Parent(short_exp.parent / "71.jsonl.gz").whole()}
    for bad_name in ("c2-train-p0-ppo-ge3", "c2-eval-ppo-ge3-p0-b0", "c2-train-p10-ppo-ge0", "c2-eval-init-p0-b2"):
        bad = shared_runs / bad_name
        bad.mkdir()
        judged_bad = run.judge_from_disk(
            short_exp.config,
            shared_runs,
            short_exp.exp,
            starts,
            short_exp.digests,
            wholes=short_wholes,
            state_dir=short_exp.state,
        )
        assert judged_bad["faults"] == 1 and judged_bad["errors"]["unexpected"]
        bad.rmdir()


def test_state_verification_mutant_guards(experiment, monkeypatch):
    # Kills A08 (non-null ref net hash), A09 (unknown event kind), A10 (checkpoint pair identity),
    # A12 (non-ge3 unexpected weight file), and B2 (recomputed tensor hash omitted on disk read).
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    report = experiment.run()
    assert report["status"] == "complete" and report["faults"] == 0
    starts = {71: 2}
    replay = launcher._load_replay()
    wholes = {71: replay.Parent(experiment.parent / "71.jsonl.gz").whole()}
    events_path = experiment.state / "events.jsonl"
    original_events = events_path.read_text()
    rows = [json.loads(ln) for ln in original_events.splitlines()]
    ckpt_path = experiment.state / "weights" / "ppo-ge0-p0.pt"
    original_ckpt_bytes = ckpt_path.read_bytes()

    def judge():
        return run.judge_from_disk(
            experiment.config,
            experiment.runs,
            experiment.exp,
            starts,
            experiment.digests,
            wholes=wholes,
            state_dir=experiment.state,
        )

    # A08: non-null net_sha256 on reference arms must be refused.
    for ref_arm in ("uniform-v2", run.REFERENCE):
        ref_rows = [
            (r | {"net_sha256": "a" * 64}) if r.get("event") == "eval_folder" and r.get("arm") == ref_arm else r
            for r in rows
        ]
        events_path.write_text("\n".join(map(json.dumps, ref_rows)) + "\n")
        judged_a08 = judge()
        assert judged_a08["faults"] == 2 and judged_a08["errors"][ref_arm] and not judged_a08["check2_passed"]

    # A09: unknown event kind in events.jsonl must be refused.
    events_path.write_text(original_events + json.dumps({"event": "unknown_kind", "elapsed_s": 1.0}) + "\n")
    judged_a09 = judge()
    assert judged_a09["faults"] == 1 and judged_a09["errors"]["unexpected"] and not judged_a09["check2_passed"]
    events_path.write_text(original_events)

    # A12: unexpected non-ge3 weight file in state/weights must be refused.
    extra_weight = experiment.state / "weights" / "extra-model.pt"
    extra_weight.write_bytes(b"stray")
    judged_a12 = judge()
    assert judged_a12["faults"] == 1 and judged_a12["errors"]["unexpected"] and not judged_a12["check2_passed"]
    extra_weight.unlink()

    def write_refreshed_ckpt(mutator):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mutator(ckpt)
        torch.save(ckpt, ckpt_path)
        new_file_hash = run.file_hash(ckpt_path)
        refreshed = [
            (r | {"file_sha256": new_file_hash}) if r.get("event") == "checkpoint" and r.get("pair") == 0 else r
            for r in rows
        ]
        events_path.write_text("\n".join(map(json.dumps, refreshed)) + "\n")

    # A10: checkpoint init_seed changed while file_sha256, embedded sha256, and tensors still match.
    write_refreshed_ckpt(lambda c: c.__setitem__("init_seed", 99))
    judged_a10 = judge()
    assert judged_a10["faults"] >= 1 and judged_a10["errors"]["ppo-ge0"] and not judged_a10["check2_passed"]
    ckpt_path.write_bytes(original_ckpt_bytes)
    events_path.write_text(original_events)

    # B2: tensor modified while file_sha256, init_seed, and embedded sha256 still match.
    def mutate_tensor(c):
        first = next(iter(c["state_dict"].values()))
        first.add_(1.0)

    write_refreshed_ckpt(mutate_tensor)
    judged_b2 = judge()
    assert judged_b2["faults"] >= 1 and judged_b2["errors"]["ppo-ge0"] and not judged_b2["check2_passed"]
    ckpt_path.write_bytes(original_ckpt_bytes)
    events_path.write_text(original_events)
    assert judge()["faults"] == 0


def test_eval_pairs_each_episode_with_own_frame(experiment, monkeypatch):
    # Kills M24: evaluate_folder with 2 concurrent episodes must send each episode the pick from its own frame.
    experiment.config = replace(experiment.config, workers=2)
    experiment.started = experiment.clock()
    experiment.code = "synthetic"
    experiment.machine = {"name": "test", "cpu": "test"}
    experiment.state.mkdir(parents=True, exist_ok=True)
    (experiment.state / "events.jsonl").touch()
    experiment.schema = run.encode.schema(experiment.bundle, hidden=run.HIDDEN_WIDTH)
    net = Net(experiment.schema, width=16, layers=1, heads=2, priors=experiment.bundle).eval()
    monkeypatch.setattr(experiment, "restored", lambda *_a: net)

    specs = [SimpleNamespace(seed=71, record_path="p71"), SimpleNamespace(seed=72, record_path="p72")]

    def fake_claim(name, _s, **_kw):
        folder = experiment.runs / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder, "a" * 64

    def fake_append(folder, path, **_kw):
        row = {"seed": 71 if path == "p71" else 72, "win": True, "outcome": "destroyed"}
        with kinds.summary_file(folder).open("a", encoding="utf-8") as out:
            out.write(json.dumps(row) + "\n")
        return row

    monkeypatch.setattr(experiment, "claim", fake_claim)
    monkeypatch.setattr(launcher, "make_branch_specs", lambda *_a, **_kw: specs)
    monkeypatch.setattr(launcher, "append_summary", fake_append)
    frame_by_seed = {71: object(), 72: object()}
    sent_picks = {}

    class StubEpisode:
        def __init__(self, spec):
            self.spec = spec

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def send_reset(self):
            pass

        def recv_reset(self):
            return frame_by_seed[self.spec.seed], {}

        def send_step(self, pick):
            sent_picks[self.spec.seed] = pick

        def recv_step(self):
            return None, 1.0, {"win": True, "reason": "destroyed"}

    experiment.episode = StubEpisode
    monkeypatch.setattr(ppo, "best", lambda _net, frame: 101 if frame is frame_by_seed[71] else 202)
    experiment.evaluate_folder({71: 2, 72: 2}, {71: "a" * 64, 72: "b" * 64}, "init", 0, 0)
    assert sent_picks == {71: 101, 72: 202}


def test_two_pair_isolation_and_uniform_draws(experiment, monkeypatch):
    # Kills pair slice bleed, M33 (uniform draw fixed to 0), and N4 (send_play_bot(None)).
    experiment.config = replace(experiment.config, pairs=2, learning_first=101, slice_size=50, decisions=4, updates=1)
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    play_bot_calls = []
    orig_episode = experiment.episode

    def wrapped_episode(spec):
        ep = orig_episode(spec)
        orig_play = ep.send_play_bot

        def spy_play(draw=None):
            play_bot_calls.append((spec.bot, draw))
            return orig_play(draw)

        ep.send_play_bot = spy_play
        return ep

    experiment.episode = wrapped_episode
    report = experiment.run()
    assert report["status"] == "complete" and report["faults"] == 0

    for pair, want_range in ((0, "101-150"), (1, "151-200")):
        folder = experiment.runs / f"check-train-p{pair}-ppo-ge0"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["starts"][0]["seeds"] == want_range
        seeds_opened = sorted(int(p.name.removesuffix(".jsonl.gz")) for p in folder.glob("*.jsonl.gz"))
        assert seeds_opened and all(s in experiment.config.learning_seeds(pair) for s in seeds_opened)
        assert not (experiment.runs / f"check-train-p{pair}-ppo-ge3").exists()

    for pair in (0, 1):
        for branch in (0, 1):
            manifest = json.loads(
                (experiment.runs / f"check-eval-uniform-v2-p{pair}-b{branch}/manifest.json").read_text()
            )
            assert manifest["conditions"]["bot_options"] == {"draw": pair}
            assert not (experiment.runs / f"check-eval-ppo-ge3-p{pair}-b{branch}").exists()

    assert [d for bot, d in play_bot_calls if bot == "uniform-v2"] == [0, 0, 1, 1]
    assert [d for bot, d in play_bot_calls if bot == run.REFERENCE] == [None, None]


def test_deadline_after_judging(experiment, monkeypatch):
    # Kills M34: crossing the wall-clock cap during disk judging still ends incomplete and never passes.
    now = [0.0]
    experiment.clock = lambda: now[0]
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    actual_judge = run.judge_from_disk

    def slow_judge(*args, **kwargs):
        out = actual_judge(*args, **kwargs)
        now[0] = run.WALL_CAP
        return out

    monkeypatch.setattr(run, "judge_from_disk", slow_judge)
    result = experiment.run()
    assert (
        result["status"] == "incomplete" and result["stop_reason"] == "wall_clock_cap" and not result["check2_passed"]
    )


@pytest.mark.parametrize("swap_kind", ["n1_init_as_ge0", "n2_pair0_pair1_swapped"])
def test_run_halts_on_swapped_eval_nets(experiment, monkeypatch, swap_kind):
    # Literal end-to-end N1 and cross-pair N2 through Experiment.run(): proves run() checks net_sha256 on disk.
    if swap_kind == "n2_pair0_pair1_swapped":
        experiment.config = replace(experiment.config, pairs=2, learning_first=101, slice_size=50)
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    actual_restored = experiment.restored

    def swapped(pair, arm):
        if swap_kind == "n1_init_as_ge0" and arm == "init":
            return actual_restored(pair, "ppo-ge0")
        if swap_kind == "n2_pair0_pair1_swapped" and arm == "ppo-ge0":
            return actual_restored(1 - pair, "ppo-ge0")
        return actual_restored(pair, arm)

    monkeypatch.setattr(experiment, "restored", swapped)
    result = experiment.run()
    assert result["status"] == "halted" and result["stop_reason"] == "disk_integrity"
    assert result["faults"] > 0 and not result["check2_passed"]
    if swap_kind == "n1_init_as_ge0":
        assert result["errors"]["init"]
    else:
        assert result["errors"]["ppo-ge0"]


def _make_two_pair_experiment(experiment, tmp_path, tag, *, clock=None, wall_clock=None):
    cfg = replace(experiment.config, pairs=2, learning_first=101, slice_size=50, decisions=4, updates=2)
    return run.Experiment(
        cfg,
        f"eq-{tag}",
        tmp_path / f"{tag}-state",
        tmp_path / f"{tag}-runs",
        experiment.bundle,
        git="abc123",
        clock=clock or (lambda: 0.0),
        wall_clock=wall_clock or (lambda: 1_700_000_000.0),
        run_census=experiment.run_census,
        episode_factory=experiment.episode,
    )


def test_pause_resume_cpu_equivalence_and_hidden_wins(experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    # 1. Uninterrupted baseline on CPU (2 pairs x 2 updates + full evaluation).
    base = _make_two_pair_experiment(experiment, tmp_path, "base")
    base_report = base.run()
    assert base_report["status"] == "complete" and base_report["faults"] == 0

    # 2. Paused/resumed run: pause at pair 0 (mid-pair sentinel during update 1), pair 1 (SIGTERM), and eval folder 0.
    mono = [10.0]
    wall = [1_700_000_000.0]

    def tick_clock():
        mono[0] += 1.0
        return mono[0]

    pr = _make_two_pair_experiment(experiment, tmp_path, "pr", clock=tick_clock, wall_clock=lambda: wall[0])
    orig_update = check2.update_paired
    seen_updates = []

    def spy_update(net, opt, batch, settings, draws, *, grader_draws=None):
        seen_updates.append(len(seen_updates) + 1)
        if len(seen_updates) == 1:
            # Request pause mid-pair (update 1 of 2): must still finish update 2 and checkpoint before pausing.
            (pr.state / "pause.request").write_text("pause\n")
        elif len(seen_updates) == 3:
            # Request pause during pair 1 via real SIGTERM signal handler.
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_update(net, opt, batch, settings, draws, grader_draws=grader_draws)

    monkeypatch.setattr(check2, "update_paired", spy_update)

    # Segment 1 -> pauses cleanly at pair 0 boundary.
    p1 = pr.run()
    assert p1["status"] == "paused" and p1["stop_reason"] == "operator_pause" and p1["faults"] == 0
    assert (p1["completed_pairs"], p1["completed_evals"]) == (1, 0)
    assert p1["pause_id"] == 1 and p1["cap_basis"] == "active"
    assert p1["next_unit"] == {"phase": "train", "pair": 1}
    assert not (pr.state / "pause.request").exists()
    assert all(k not in p1 for k in ("wins", "outcomes", "q1", "check2_passed"))
    assert len(seen_updates) == 2  # mid-pair sentinel did not stop after update 1
    assert not (pr.runs / "eq-pr-train-p1-ppo-ge0").exists()
    evs1 = [json.loads(ln) for ln in (pr.state / "events.jsonl").read_text().splitlines()]
    assert evs1[-1]["event"] == "paused" and all(e["event"] != "finished" for e in evs1)

    # Sleep 200,000s (> 48h WALL_CAP) in wall time: cap_basis="active" must NOT trip wall_clock_cap.
    wall[0] += 200_000.0
    mono[0] = 500.0
    pr2 = _make_two_pair_experiment(experiment, tmp_path, "pr", clock=tick_clock, wall_clock=lambda: wall[0])
    p2 = pr2.resume(expect_events_sha256=p1["events_sha256"])
    assert p2["status"] == "paused" and p2["pause_id"] == 2
    assert (p2["completed_pairs"], p2["completed_evals"]) == (2, 0)
    assert p2["next_unit"] == {"phase": "eval", "index": 0, "arm": "init", "pair": 0, "branch": 0}
    assert p2["paused_s"] == pytest.approx(200_000.0)
    assert p2["total_s"] > run.WALL_CAP
    assert all(k not in p2 for k in ("wins", "outcomes", "q1", "check2_passed"))

    # Segment 3 -> pause after eval folder 0 via sentinel inside evaluate_folder.
    wall[0] += 3_600.0
    mono[0] = 900.0
    pr3 = _make_two_pair_experiment(experiment, tmp_path, "pr", clock=tick_clock, wall_clock=lambda: wall[0])
    orig_eval = run.Experiment.evaluate_folder

    def pause_during_first_eval(self, *args, **kwargs):
        if self is pr3 and not (self.state / "pause.request").exists():
            (self.state / "pause.request").write_text("eval pause\n")
        return orig_eval(self, *args, **kwargs)

    monkeypatch.setattr(run.Experiment, "evaluate_folder", pause_during_first_eval)
    p3 = pr3.resume(expect_events_sha256=p2["events_sha256"])
    monkeypatch.setattr(run.Experiment, "evaluate_folder", orig_eval)
    assert p3["status"] == "paused" and p3["pause_id"] == 3
    assert (p3["completed_pairs"], p3["completed_evals"]) == (2, 1)
    assert p3["next_unit"] == {"phase": "eval", "index": 1, "arm": "init", "pair": 0, "branch": 1}
    assert all(k not in p3 for k in ("wins", "outcomes", "q1", "check2_passed"))
    evs3 = [json.loads(ln) for ln in (pr3.state / "events.jsonl").read_text().splitlines()]
    assert all("wins" not in e and "outcomes" not in e for e in evs3 if e["event"] == "eval_folder")

    # Segment 4 -> completes to judgment.
    wall[0] += 1_800.0
    mono[0] = 1_500.0
    pr4 = _make_two_pair_experiment(experiment, tmp_path, "pr", clock=tick_clock, wall_clock=lambda: wall[0])
    final_report = pr4.resume(expect_events_sha256=p3["events_sha256"])
    assert final_report["status"] == "complete" and final_report["faults"] == 0
    assert final_report["cap_basis"] == "active" and final_report["pauses"] == 3
    assert final_report["paused_s"] == pytest.approx(205_400.0)
    assert final_report["total_s"] == pytest.approx(final_report["active_s"] + final_report["paused_s"])
    assert final_report["active_s"] > 0

    # Exact checkpoint sha256 and judge_from_disk equivalence vs uninterrupted baseline.
    for pair in (0, 1):
        base_ckpt = torch.load(base.state / "weights" / f"ppo-ge0-p{pair}.pt", map_location="cpu", weights_only=True)
        pr_ckpt = torch.load(pr4.state / "weights" / f"ppo-ge0-p{pair}.pt", map_location="cpu", weights_only=True)
        assert pr_ckpt["sha256"] == base_ckpt["sha256"]
    for key in ("faults", "errors", "check2_passed", "wins", "q1"):
        assert final_report.get(key) == base_report.get(key)
    all_evs = [json.loads(ln) for ln in (pr4.state / "events.jsonl").read_text().splitlines()]
    assert all("wins" not in e and "outcomes" not in e for e in all_evs if e["event"] == "eval_folder")

    # judge_from_disk must still re-read every trajectory from disk (summary_sha256 never replaces read_arm_from_disk).
    replay = launcher._load_replay()
    starts = {71: 2}
    wholes = {71: replay.Parent(pr4.parent / "71.jsonl.gz").whole()}
    target_traj = pr4.runs / "eq-pr-eval-init-p0-b0" / "71.jsonl.gz"
    target_traj.write_bytes(b"corrupted-gzip")
    tampered = run.judge_from_disk(
        pr4.config, pr4.runs, pr4.exp, starts, pr4.digests, wholes=wholes, state_dir=pr4.state
    )
    assert tampered["faults"] >= 1 and tampered["errors"]["init"] and not tampered["check2_passed"]


def test_active_wall_cap_across_resume(experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    mono = [0.0]
    wall = [1_700_000_000.0]
    pr = _make_two_pair_experiment(experiment, tmp_path, "cap", clock=lambda: mono[0], wall_clock=lambda: wall[0])
    orig_train = run.Experiment.train_arm

    def advance_pair(self, pair):
        if pair == 0:
            mono[0] = run.WALL_CAP - 10.0
            (self.state / "pause.request").write_text("pause\n")
        else:
            mono[0] += 15.0
        return orig_train(self, pair)

    monkeypatch.setattr(run.Experiment, "train_arm", advance_pair)
    p1 = pr.run()
    assert p1["status"] == "paused" and p1["active_s"] == pytest.approx(run.WALL_CAP - 10.0)

    wall[0] += 50_000.0
    mono[0] = 1_000.0
    pr2 = _make_two_pair_experiment(experiment, tmp_path, "cap", clock=lambda: mono[0], wall_clock=lambda: wall[0])
    res = pr2.resume(expect_events_sha256=p1["events_sha256"])
    assert res["status"] == "incomplete" and res["stop_reason"] == "wall_clock_cap"
    assert res["cap_basis"] == "active" and not res["check2_passed"]
    assert res["active_s"] >= run.WALL_CAP and res["paused_s"] == pytest.approx(50_000.0)
    assert res["total_s"] == pytest.approx(res["active_s"] + res["paused_s"]) and res["pauses"] == 1


@pytest.mark.parametrize("fault_kind", ["bridge", "nan", "pathology"])
def test_fault_wins_over_pending_pause_and_refuses_resume(experiment, monkeypatch, tmp_path, fault_kind):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    pr = _make_two_pair_experiment(experiment, tmp_path, f"flt-{fault_kind}")
    orig_update = check2.update_paired
    calls = [0]

    def fault_on_second(net, opt, batch, settings, draws, *, grader_draws=None):
        calls[0] += 1
        if calls[0] == 1:
            (pr.state / "pause.request").write_text("pause\n")
            if fault_kind == "pathology":
                return {"steps": 1, "shortened": True, "rolled_back": False}
            return orig_update(net, opt, batch, settings, draws, grader_draws=grader_draws)
        if fault_kind == "bridge":
            raise bridge.BridgeFault("worker", "crashed")
        if fault_kind == "nan":
            return {"steps": 1, "shortened": False, "rolled_back": False, "entropy": float("nan")}
        return {"steps": 1, "shortened": True, "rolled_back": False}

    monkeypatch.setattr(check2, "update_paired", fault_on_second)
    res = pr.run()
    assert res["status"] == "halted" and not res["check2_passed"]
    evs = [json.loads(ln) for ln in (pr.state / "events.jsonl").read_text().splitlines()]
    kinds_seen = [e["event"] for e in evs]
    assert "pause_requested" in kinds_seen and "paused" not in kinds_seen and kinds_seen[-1] == "finished"

    # Remove sentinel so only faulted state is under test; resume must refuse and leave files untouched.
    before_events_raw = (pr.state / "events.jsonl").read_bytes()
    fault_sha = hashlib.sha256(before_events_raw).hexdigest()
    with pytest.raises(run.ResumeRefused):
        pr.resume(expect_events_sha256=fault_sha)
    if (pr.state / "pause.request").exists():
        (pr.state / "pause.request").unlink()
    before_report = (pr.state / "report.json").read_bytes()
    before_events = (pr.state / "events.jsonl").read_bytes()
    with pytest.raises(run.ResumeRefused):
        _make_two_pair_experiment(experiment, tmp_path, f"flt-{fault_kind}").resume(expect_events_sha256=fault_sha)
    assert (pr.state / "report.json").read_bytes() == before_report
    assert (pr.state / "events.jsonl").read_bytes() == before_events

    # Even forging report.json to look "paused" after a fault must still be refused.
    forged = {
        "status": "paused",
        "stop_reason": "operator_pause",
        "faults": 0,
        "pause_id": 1,
        "paused_utc": run._format_utc(1_700_000_000.0),
        "cap_basis": "active",
        "active_s": 1.0,
        "paused_s": 0.0,
        "total_s": 1.0,
        "completed_pairs": 1,
        "completed_evals": 0,
        "next_unit": {"phase": "train", "pair": 1},
        "events_sha256": hashlib.sha256(before_events).hexdigest(),
        "events_lines": len(before_events.splitlines()),
        "exp": pr.exp,
        "mode": pr.config.mode,
        "git": pr.git,
        "config": run.asdict(pr.config),
        "bundle_id": pr.bundle.bundle_id,
        "schema_digest": pr.schema.digest(),
        "device": "cpu",
    }
    (pr.state / "report.json").write_text(json.dumps(forged))
    with pytest.raises(run.ResumeRefused):
        _make_two_pair_experiment(experiment, tmp_path, f"flt-{fault_kind}").resume(expect_events_sha256=fault_sha)


def test_resume_forgeries_refused(experiment, monkeypatch, tmp_path):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    wall = [1_700_000_000.0]

    def make_paused(tag):
        exp = _make_two_pair_experiment(experiment, tmp_path, tag, wall_clock=lambda: wall[0])
        orig_update = check2.update_paired
        count = [0]

        def pause_pair0(net, opt, batch, settings, draws, *, grader_draws=None):
            count[0] += 1
            if count[0] == 1:
                (exp.state / "pause.request").write_text("pause\n")
            return orig_update(net, opt, batch, settings, draws, grader_draws=grader_draws)

        monkeypatch.setattr(check2, "update_paired", pause_pair0)
        p = exp.run()
        monkeypatch.setattr(check2, "update_paired", orig_update)
        assert p["status"] == "paused" and (p["completed_pairs"], p["completed_evals"]) == (1, 0)
        return exp, p

    exp, paused_p1 = make_paused("forg")
    p1_sha = paused_p1["events_sha256"]
    clean_state = tmp_path / "clean-state"
    clean_runs = tmp_path / "clean-runs"
    shutil.copytree(exp.state, clean_state)
    shutil.copytree(exp.runs, clean_runs)

    def reset_clean():
        shutil.rmtree(exp.state)
        shutil.rmtree(exp.runs)
        shutil.copytree(clean_state, exp.state)
        shutil.copytree(clean_runs, exp.runs)

    def fresh_resumer(**overrides):
        cfg = overrides.pop("config", exp.config)
        return run.Experiment(
            cfg,
            overrides.pop("exp", exp.exp),
            exp.state,
            exp.runs,
            overrides.pop("bundle", experiment.bundle),
            git=overrides.pop("git", "abc123"),
            device=overrides.pop("device", "cpu"),
            wall_clock=overrides.pop("wall_clock", lambda: wall[0] + 10.0),
            run_census=experiment.run_census,
            episode_factory=experiment.episode,
        )

    def current_events_sha():
        return hashlib.sha256((exp.state / "events.jsonl").read_bytes()).hexdigest()

    # 0. Missing external anchor refused before touching state.
    with pytest.raises(run.ResumeRefused, match="expect_events_sha256"):
        fresh_resumer().resume()

    # 1. Hand-edited events.jsonl (without updating report.json), AND report-only digest mismatch (kills M06).
    ev_path = exp.state / "events.jsonl"
    ev_path.write_text(ev_path.read_text().replace('"pair": 0', '"pair": 0 '))
    with pytest.raises(run.ResumeRefused, match=r"events\.jsonl digest"):
        fresh_resumer().resume(expect_events_sha256=current_events_sha())
    reset_clean()

    # 2. Hand-edited events.jsonl dropping update 2 + refreshed report hash -> non-contiguous updates refused.
    rows = [json.loads(ln) for ln in ev_path.read_text().splitlines()]
    dropped = [r for r in rows if not (r.get("event") == "update" and r.get("update") == 2)]
    raw_dropped = ("\n".join(map(json.dumps, dropped)) + "\n").encode()
    ev_path.write_bytes(raw_dropped)
    rep = json.loads((exp.state / "report.json").read_text())
    dropped_sha = hashlib.sha256(raw_dropped).hexdigest()
    rep.update(events_sha256=dropped_sha, events_lines=len(dropped))
    (exp.state / "report.json").write_text(json.dumps(rep))
    with pytest.raises(run.ResumeRefused, match="non-contiguous"):
        fresh_resumer().resume(expect_events_sha256=dropped_sha)
    reset_clean()

    # 3. Swapped / corrupted checkpoint file + tensor tamper with refreshed hashes.
    ckpt_path = exp.state / "weights" / "ppo-ge0-p0.pt"
    ckpt_path.write_bytes(ckpt_path.read_bytes() + b"\x00")
    with pytest.raises(run.ResumeRefused, match="checkpoint file digest"):
        fresh_resumer().resume(expect_events_sha256=p1_sha)
    reset_clean()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    next(iter(ckpt["state_dict"].values())).add_(1.0)
    torch.save(ckpt, ckpt_path)
    new_fhash = run.file_hash(ckpt_path)
    rows = [json.loads(ln) for ln in ev_path.read_text().splitlines()]
    refreshed = [(r | {"file_sha256": new_fhash}) if r.get("event") == "checkpoint" else r for r in rows]
    raw_ref = ("\n".join(map(json.dumps, refreshed)) + "\n").encode()
    ev_path.write_bytes(raw_ref)
    rep = json.loads((exp.state / "report.json").read_text())
    ref_sha = hashlib.sha256(raw_ref).hexdigest()
    rep.update(events_sha256=ref_sha, events_lines=len(refreshed))
    (exp.state / "report.json").write_text(json.dumps(rep))
    with pytest.raises(run.ResumeRefused, match="checkpoint state hash"):
        fresh_resumer().resume(expect_events_sha256=ref_sha)
    reset_clean()

    # 4. Different git commit, config, device, and bundle.
    with pytest.raises(run.ResumeRefused, match="git mismatch"):
        fresh_resumer(git="deadbeef").resume(expect_events_sha256=p1_sha)
    with pytest.raises(run.ResumeRefused, match="config mismatch"):
        fresh_resumer(config=replace(exp.config, updates=3)).resume(expect_events_sha256=p1_sha)
    with pytest.raises(run.ResumeRefused, match="device mismatch"):
        fresh_resumer(device="cuda").resume(expect_events_sha256=p1_sha)
    other_manifest = experiment.bundle.manifest_bytes.replace(
        experiment.bundle.bundle_id.encode(), ("0" * len(experiment.bundle.bundle_id)).encode()
    )
    other_bundle = replace(experiment.bundle, manifest_bytes=other_manifest)
    with pytest.raises(run.ResumeRefused, match="bundle_id"):
        fresh_resumer(bundle=other_bundle).resume(expect_events_sha256=p1_sha)

    # 5. Pause/kill mid-pair: partial folder left on disk, AND real child SIGKILL at _commit_pause (no finally!).
    (exp.runs / f"{exp.exp}-train-p1-ppo-ge0").mkdir()
    with pytest.raises(run.ResumeRefused, match="unexpected experiment folder"):
        fresh_resumer().resume(expect_events_sha256=p1_sha)
    reset_clean()

    kill_work = tmp_path / "real-sigkill"
    kill_work.mkdir()
    repo_root = Path(__file__).resolve().parents[1]
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(map(str, (repo_root, repo_root / "env", repo_root / "tests_train")))
    child_code = """
import json, os, signal, sys
from pathlib import Path
from _pytest.monkeypatch import MonkeyPatch
import test_bridge
from test_encode import bundle
from learn import bridge, check2, check2_runner as run, launcher, ppo
from learn.model import Net

ppo.pin()
mp = MonkeyPatch()
run.LIMITS = test_bridge.PARENT_LIMITS
run.Net = lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
work = Path(sys.argv[1])

def census(_cfg, folder):
    folder.parent.mkdir(exist_ok=True)
    class Parent(test_bridge.ParentBot):
        name = run.REFERENCE
    test_bridge.saved_parent(folder.parent, mp, 71, name=folder.name, bot_cls=Parent)
    p = folder / "manifest.json"
    m = json.loads(p.read_text())
    m["starts"][0]["machine"] = {"name": "test", "cpu": "test"}
    p.write_text(json.dumps(m))
    launcher.append_summary(folder, folder / "71.jsonl.gz")

def episode(spec):
    backend = "test_bridge:saved_backend" if spec.branch else "test_bridge:Synthetic"
    return bridge.BridgeEpisode(
        spec, bundle(), python_cmd=bridge.local_command(), backend=backend
    )

cfg = run.Check2Config.dry_run(
    parent_first=71, parent_scan_limit=1, parents=1, workers=1,
    learning_first=101, slice_size=50, decisions=4, updates=2, pairs=2,
)
exp = run.Experiment(
    cfg, "eq-kill-full", work / "state", work / "runs", bundle(),
    git="abc123", wall_clock=lambda: 1_700_000_000.0,
    run_census=census, episode_factory=episode,
)
orig_update = check2.update_paired
seen = [0]
def mark_pair0(net, opt, batch, settings, draws, *, grader_draws=None):
    seen[0] += 1
    if seen[0] == 1:
        (exp.state / "pause.request").write_text("pause\\n")
    return orig_update(net, opt, batch, settings, draws, grader_draws=grader_draws)
check2.update_paired = mark_pair0
def die_hard(self, *a, **k):
    os.kill(os.getpid(), signal.SIGKILL)
run.Experiment._commit_pause = die_hard
res = exp.run()
sys.exit(f"unexpected return without SIGKILL: {res}")
"""
    killed_proc = subprocess.run([sys.executable, "-c", child_code, str(kill_work)], env=child_env, check=False)
    assert killed_proc.returncode == -signal.SIGKILL
    # Pair 0 folder AND checkpoint file exist completely on disk, yet report stays "running" with no finished event!
    assert (kill_work / "runs" / "eq-kill-full-train-p0-ppo-ge0").is_dir()
    assert (kill_work / "state" / "weights" / "ppo-ge0-p0.pt").is_file()
    assert json.loads((kill_work / "state" / "report.json").read_text())["status"] == "running"
    kill_evs = [json.loads(ln)["event"] for ln in (kill_work / "state" / "events.jsonl").read_text().splitlines()]
    assert "finished" not in kill_evs and "paused" not in kill_evs
    (kill_work / "state" / "pause.request").unlink()
    kill_cfg = replace(experiment.config, pairs=2, learning_first=101, slice_size=50, decisions=4, updates=2)
    kill_resumer = run.Experiment(
        kill_cfg,
        "eq-kill-full",
        kill_work / "state",
        kill_work / "runs",
        experiment.bundle,
        git="abc123",
        wall_clock=lambda: wall[0] + 10.0,
        run_census=experiment.run_census,
        episode_factory=experiment.episode,
    )
    kill_sha = hashlib.sha256((kill_work / "state" / "events.jsonl").read_bytes()).hexdigest()
    with pytest.raises(run.ResumeRefused, match="status='running'"):
        kill_resumer.resume(expect_events_sha256=kill_sha)

    # 6. Negative wall-clock jump, leftover pause.request, and tampered earlier segment after second pause.
    with pytest.raises(run.ResumeRefused, match="wall clock moved backward"):
        fresh_resumer(wall_clock=lambda: wall[0] - 5.0).resume(expect_events_sha256=p1_sha)
    (exp.state / "pause.request").write_text("leftover\n")
    with pytest.raises(run.ResumeRefused, match=r"pause\.request"):
        fresh_resumer().resume(expect_events_sha256=p1_sha)
    (exp.state / "pause.request").unlink()

    # Advance to Pause 2, then swap checkpoints or tamper segment 1 without recomputing chain -> refused.
    orig_train = run.Experiment.train_arm

    def pause_after_pair1(self, pair):
        out = orig_train(self, pair)
        if pair == 1:
            (self.state / "pause.request").write_text("pause2\n")
        return out

    monkeypatch.setattr(run.Experiment, "train_arm", pause_after_pair1)
    p2 = fresh_resumer().resume(expect_events_sha256=p1_sha)
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert p2["status"] == "paused" and p2["pause_id"] == 2
    p2_sha = p2["events_sha256"]

    # Swapping ppo-ge0-p0.pt with ppo-ge0-p1.pt at Pause 2 must be refused.
    p0_bytes = (exp.state / "weights" / "ppo-ge0-p0.pt").read_bytes()
    p1_bytes = (exp.state / "weights" / "ppo-ge0-p1.pt").read_bytes()
    (exp.state / "weights" / "ppo-ge0-p0.pt").write_bytes(p1_bytes)
    with pytest.raises(run.ResumeRefused, match="checkpoint file digest"):
        fresh_resumer(wall_clock=lambda: wall[0] + 20.0).resume(expect_events_sha256=p2_sha)
    (exp.state / "weights" / "ppo-ge0-p0.pt").write_bytes(p0_bytes)

    # Tampering segment 1 without recomputing resumed.paused_events_sha256 -> caught even if report hash refreshed.
    raw_text = ev_path.read_text().replace('"pair": 0', '"pair": 0 ', 1)
    ev_path.write_text(raw_text)
    tampered_sha = hashlib.sha256(raw_text.encode()).hexdigest()
    rep2 = json.loads((exp.state / "report.json").read_text())
    rep2.update(events_sha256=tampered_sha, events_lines=len(raw_text.splitlines()))
    (exp.state / "report.json").write_text(json.dumps(rep2))
    with pytest.raises(run.ResumeRefused, match="resumed event does not match paused prefix"):
        fresh_resumer(wall_clock=lambda: wall[0] + 20.0).resume(expect_events_sha256=tampered_sha)


def test_cli_pause_resume_and_lock_torn_state(experiment, monkeypatch, tmp_path, capsys, caplog):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    monkeypatch.setattr(run, "ROOT", tmp_path)
    (tmp_path / "env/runs").mkdir(parents=True)
    monkeypatch.setattr(
        run.subprocess,
        "check_output",
        lambda cmd, **_kw: "deadbeef\n" if "rev-parse" in cmd else b"",
    )
    monkeypatch.setattr(run, "verify_container_mount", lambda *_a, **_kw: None)

    orig_init = run.Experiment.__init__

    def patched_init(self, _cfg, exp_name, state_dir, runs_dir, _bundle, **kw):
        kw["run_census"] = experiment.run_census
        kw["episode_factory"] = experiment.episode
        cfg = replace(experiment.config, pairs=2, learning_first=101, slice_size=50, decisions=4, updates=1)
        orig_init(self, cfg, exp_name, state_dir, runs_dir, experiment.bundle, **kw)

    monkeypatch.setattr(run.Experiment, "__init__", patched_init)
    state_dir = tmp_path / "cli-state"
    lock_path = tmp_path / "timing.lock"
    base_argv = [
        "--mode",
        "dry-run",
        "--experiment",
        "cli-pr",
        "--state-dir",
        str(state_dir),
        "--bundle",
        str(tmp_path / "unused-bundle"),
        "--device",
        "cpu",
        "--lock",
        str(lock_path),
    ]

    # Passing --expect-events-sha256 without --resume is refused before touching lock or disk.
    with pytest.raises(SystemExit, match="2"):
        run.main([*base_argv, "--expect-events-sha256", "a" * 64])
    assert not lock_path.exists() and not state_dir.exists()

    # Clean pause via CLI returns PAUSE_EXIT_CODE (75), releases lock, and prints events_sha256 on stdout + log.
    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("pause\n")
        return out

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    with caplog.at_level(logging.INFO, logger=run.__name__):
        assert run.main(base_argv) == run.PAUSE_EXIT_CODE
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert not lock_path.exists()
    paused_report = json.loads((state_dir / "report.json").read_text())
    assert paused_report["status"] == "paused"
    out = capsys.readouterr().out
    match = re.search(r"PAUSED pause_id=1 events_sha256=([0-9a-f]{64})", out)
    assert match is not None, out
    printed_sha = match.group(1)
    assert printed_sha == paused_report["events_sha256"]
    assert any(printed_sha in rec.message for rec in caplog.records)

    # 0. --resume without --expect-events-sha256 or with wrong anchor refuses (exit 2) before mutating state.
    with pytest.raises(SystemExit, match="2"):
        run.main([*base_argv, "--resume"])
    with pytest.raises(SystemExit, match="2"):
        run.main([*base_argv, "--resume", "--expect-events-sha256", "not-hex"])
    with pytest.raises(SystemExit, match="2"):
        run.main([*base_argv, "--resume", "--expect-events-sha256", "0" * 64])
    assert not lock_path.exists()
    assert json.loads((state_dir / "report.json").read_text())["status"] == "paused"

    resume_argv = [*base_argv, "--resume", "--expect-events-sha256", printed_sha]

    # 1. Live process holds timing.lock -> --resume refuses (exit 2) and leaves lock untouched.
    live_payload = json.dumps({"pid": os.getpid(), "experiment": "other"}) + "\n"
    lock_path.write_text(live_payload)
    with pytest.raises(SystemExit, match="2"):
        run.main(resume_argv)
    assert lock_path.read_text() == live_payload
    lock_path.unlink()

    # 2. Dead PID owns timing.lock AND report.json says "running" (torn state) -> refuse, never repair!
    dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = dead_proc.pid
    dead_proc.wait()
    saved_paused_report = (state_dir / "report.json").read_text()
    running_report = json.dumps({"status": "running", "faults": 0})
    (state_dir / "report.json").write_text(running_report)
    stale_payload = json.dumps({"pid": dead_pid, "experiment": "cli-pr"}) + "\n"
    lock_path.write_text(stale_payload)
    with pytest.raises(SystemExit, match="2"):
        run.main(resume_argv)
    assert lock_path.read_text() == stale_payload
    assert (state_dir / "report.json").read_text() == running_report

    # Even with report restored to "paused", stale dead-PID lock is still refused and untouched.
    (state_dir / "report.json").write_text(saved_paused_report)
    with pytest.raises(SystemExit, match="2"):
        run.main(resume_argv)
    assert lock_path.read_text() == stale_payload
    lock_path.unlink()

    # 3. Production --resume without --confirm-production refuses before touching lock or state.
    with pytest.raises(SystemExit, match="2"):
        run.main(["--mode", "production", "--resume", "--expect-events-sha256", printed_sha, *base_argv[2:]])
    assert not lock_path.exists()

    # 4. Clean --resume with the printed external anchor finishes with exit code 0 and releases lock.
    assert run.main(resume_argv) == 0
    assert not lock_path.exists()
    assert json.loads((state_dir / "report.json").read_text())["status"] == "complete"


def test_wall_cap_at_pause_commit_finalizes_incomplete(experiment, monkeypatch, tmp_path):
    # Kills K3-1 and M58: crossing WALL_CAP right at _commit_pause must still run _finalize_terminal.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    mono = [0.0]
    orig_commit = run.Experiment._commit_pause
    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("pause\n")
        return out

    def commit_at_cap(self, *args):
        mono[0] = run.WALL_CAP + 1.0
        return orig_commit(self, *args)

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    monkeypatch.setattr(run.Experiment, "_commit_pause", commit_at_cap)
    exp = _make_two_pair_experiment(experiment, tmp_path, "cap-commit", clock=lambda: mono[0])
    res = exp.run()
    assert res["status"] == "incomplete" and res["stop_reason"] == "wall_clock_cap" and not res["check2_passed"]
    rep = json.loads((exp.state / "report.json").read_text())
    evs = [json.loads(ln)["event"] for ln in (exp.state / "events.jsonl").read_text().splitlines()]
    assert rep["status"] == "incomplete" and rep["stop_reason"] == "wall_clock_cap"
    assert evs[-1] == "finished" and "paused" not in evs
    sha = hashlib.sha256((exp.state / "events.jsonl").read_bytes()).hexdigest()
    with pytest.raises(run.ResumeRefused):
        _make_two_pair_experiment(experiment, tmp_path, "cap-commit").resume(expect_events_sha256=sha)


def test_write_error_at_pause_commit_finalizes_halted(experiment, monkeypatch, tmp_path):
    # Kills K3-1 for I/O faults during _commit_pause: must persist halted report + finished event and refuse resume.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("pause\n")
        return out

    orig_write = run._write_json_atomic

    def fail_paused_write(path, payload):
        if payload.get("status") == "paused":
            raise OSError("disk full")
        return orig_write(path, payload)

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    monkeypatch.setattr(run, "_write_json_atomic", fail_paused_write)
    exp = _make_two_pair_experiment(experiment, tmp_path, "io-commit")
    res = exp.run()
    assert res["status"] == "halted" and res["stop_reason"] == "OSError" and res["faults"] == 1
    rep = json.loads((exp.state / "report.json").read_text())
    evs = [json.loads(ln)["event"] for ln in (exp.state / "events.jsonl").read_text().splitlines()]
    assert rep["status"] == "halted" and rep["stop_reason"] == "OSError" and rep["faults"] == 1
    assert evs[-1] == "finished"
    sha = hashlib.sha256((exp.state / "events.jsonl").read_bytes()).hexdigest()
    with pytest.raises(run.ResumeRefused):
        _make_two_pair_experiment(experiment, tmp_path, "io-commit").resume(expect_events_sha256=sha)


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_process_group_signal_pauses_cleanly(tmp_path, monkeypatch, sig):
    # Kills K3-2: SIGINT (Ctrl-C) and SIGTERM sent to the whole process group (killpg) must pause cleanly,
    # never killing session-isolated bridge workers, and must still tear down workers on exit.
    seen_census_kwargs = {}

    def spy_subproc_run(_cmd, **kw):
        seen_census_kwargs.update(kw)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run.subprocess, "run", spy_subproc_run)
    run.census(run.Check2Config.dry_run(), tmp_path / "c-parents", container="ftldev", git="abc")
    assert seen_census_kwargs.get("start_new_session") is True

    work = tmp_path / f"pg-{sig.name}"
    work.mkdir()
    repo_root = Path(__file__).resolve().parents[1]
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(map(str, (repo_root, repo_root / "env", repo_root / "tests_train")))
    driver_code = """
import json, sys, time
from pathlib import Path
from _pytest.monkeypatch import MonkeyPatch
import test_bridge
from test_encode import bundle
from learn import bridge, check2_runner as run, launcher, ppo
from learn.model import Net

ppo.pin()
mp = MonkeyPatch()
run.LIMITS = test_bridge.PARENT_LIMITS
run.Net = lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
work = Path(sys.argv[1])
worker_pids = work / "worker_pids.txt"
ready_file = work / "worker_ready.txt"
go_file = work / "go.txt"

def census(_cfg, folder):
    folder.parent.mkdir(exist_ok=True)
    class Parent(test_bridge.ParentBot):
        name = run.REFERENCE
    test_bridge.saved_parent(folder.parent, mp, 71, name=folder.name, bot_cls=Parent)
    p = folder / "manifest.json"
    m = json.loads(p.read_text())
    m["starts"][0]["machine"] = {"name": "test", "cpu": "test"}
    p.write_text(json.dumps(m))
    launcher.append_summary(folder, folder / "71.jsonl.gz")

orig_send_reset = bridge.BridgeEpisode.send_reset
def tracking_send_reset(self):
    orig_send_reset(self)
    if self._proc is not None:
        with worker_pids.open("a") as f:
            f.write(f"{self._proc.pid}\\n")
bridge.BridgeEpisode.send_reset = tracking_send_reset

gated = [False]
orig_recv_reset = bridge.BridgeEpisode.recv_reset
def gated_recv_reset(self):
    obs = orig_recv_reset(self)
    if not gated[0] and self._proc is not None:
        gated[0] = True
        tmp = work / "worker_ready.tmp"
        tmp.write_text(f"{self._proc.pid}\\n")
        tmp.replace(ready_file)
        wait_until = time.monotonic() + 30.0
        while not go_file.exists() and time.monotonic() < wait_until:
            time.sleep(0.02)
    return obs
bridge.BridgeEpisode.recv_reset = gated_recv_reset

def episode(spec):
    return bridge.BridgeEpisode(
        spec,
        bundle(),
        python_cmd=bridge.local_command(),
        backend="test_bridge:saved_backend" if spec.branch else "test_bridge:Synthetic",
    )

cfg = run.Check2Config.dry_run(
    parent_first=71, parent_scan_limit=1, parents=1, workers=1,
    learning_first=101, slice_size=50, decisions=4, updates=2, pairs=2,
)
exp = run.Experiment(
    cfg, "pg", work / "state", work / "runs", bundle(),
    git="abc", run_census=census, episode_factory=episode,
)
res = exp.run()
keys = ("status", "stop_reason", "faults", "completed_pairs", "completed_evals", "events_sha256")
(work / "result.json").write_text(json.dumps({k: res.get(k) for k in keys}))
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", driver_code, str(work)],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    ready_path = work / "worker_ready.txt"
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if ready_path.exists():
            break
        assert proc.poll() is None, f"driver exited early: {proc.stderr.read()}"
        time.sleep(0.02)
    else:
        proc.kill()
        pytest.fail("timed out waiting for live bridge worker")

    # Guarantee a live worker is blocked on stdin when the group signal fires (deterministically kills B01).
    live_worker_pid = int(ready_path.read_text().strip())
    assert run._pid_alive(live_worker_pid) is True
    # Signal the ENTIRE process group (like Ctrl-C or kill -TERM -PGID).
    os.killpg(proc.pid, sig)
    time.sleep(0.1)
    (work / "go.txt").write_text("go\n")
    stdout, stderr = proc.communicate(timeout=60)
    assert proc.returncode == 0, stderr
    res = json.loads((work / "result.json").read_text())
    rep = json.loads((work / "state" / "report.json").read_text())
    assert res["status"] == "paused" and res["stop_reason"] == "operator_pause" and res["faults"] == 0
    assert (res["completed_pairs"], res["completed_evals"]) == (1, 0)
    assert rep["status"] == "paused" and f"events_sha256={rep['events_sha256']}" in stdout
    # Every bridge worker launched during pair 0 must have been cleanly torn down on pause exit.
    pids = [int(ln) for ln in (work / "worker_pids.txt").read_text().splitlines() if ln.strip()]
    assert pids
    for pid in pids:
        assert run._pid_alive(pid) is False, f"worker pid={pid} leaked after clean pause"


def test_external_anchor_refuses_f3_and_f13_forgeries(experiment, monkeypatch, tmp_path, capsys):
    # Kills K3-3: fully rehashed F3 (pair-0 ckpt swapped for pair 1's) and F13 (segment 1 + chain rehashed)
    # must both be refused when the operator passes the external events_sha256 printed at pause time.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    wall = [1_700_000_000.0]

    def pause_after(pairs_to_pause):
        orig_train = run.Experiment.train_arm

        def train(self, pair):
            out = orig_train(self, pair)
            if pair in pairs_to_pause:
                (self.state / "pause.request").write_text("p\n")
            return out

        monkeypatch.setattr(run.Experiment, "train_arm", train)
        return orig_train

    def extract_printed_sha():
        out = capsys.readouterr().out
        matches = re.findall(r"events_sha256=([0-9a-f]{64})", out)
        assert matches, out
        return matches[-1]

    # F3: pause after pair 1, swap ppo-ge0-p0.pt with pair 1's checkpoint (init_seed=0), fully rehash events + report.
    orig_train = pause_after({1})
    e3 = _make_two_pair_experiment(experiment, tmp_path, "f3", wall_clock=lambda: wall[0])
    p_f3 = e3.run()
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert p_f3["status"] == "paused" and p_f3["completed_pairs"] == 2
    printed_f3_sha = extract_printed_sha()
    assert printed_f3_sha == p_f3["events_sha256"]

    w = e3.state / "weights"
    ck1 = torch.load(w / "ppo-ge0-p1.pt", map_location="cpu", weights_only=True)
    ck1["init_seed"] = 0
    torch.save(ck1, w / "ppo-ge0-p0.pt")
    fh = run.file_hash(w / "ppo-ge0-p0.pt")
    rows = [json.loads(x) for x in (e3.state / "events.jsonl").read_text().splitlines()]
    for r in rows:
        if r["event"] == "checkpoint" and r["pair"] == 0:
            r["file_sha256"], r["sha256"] = fh, ck1["sha256"]
    raw_f3 = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
    (e3.state / "events.jsonl").write_bytes(raw_f3)
    rep_f3 = json.loads((e3.state / "report.json").read_text())
    rep_f3.update(events_sha256=hashlib.sha256(raw_f3).hexdigest(), events_lines=len(rows))
    (e3.state / "report.json").write_text(json.dumps(rep_f3))
    wall[0] += 10.0
    with pytest.raises(run.ResumeRefused, match="external anchor"):
        _make_two_pair_experiment(experiment, tmp_path, "f3", wall_clock=lambda: wall[0]).resume(
            expect_events_sha256=printed_f3_sha
        )

    # F13: pause at pair 0 and pair 1, tamper segment 1, recompute resumed.paused_events_sha256 + report hash.
    orig_train = pause_after({0, 1})
    e13 = _make_two_pair_experiment(experiment, tmp_path, "f13", wall_clock=lambda: wall[0])
    p13_1 = e13.run()
    sha13_1 = extract_printed_sha()
    assert p13_1["status"] == "paused" and sha13_1 == p13_1["events_sha256"]
    wall[0] += 10.0
    p13_2 = _make_two_pair_experiment(experiment, tmp_path, "f13", wall_clock=lambda: wall[0]).resume(
        expect_events_sha256=sha13_1
    )
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert p13_2["status"] == "paused" and p13_2["pause_id"] == 2
    printed_f13_sha = extract_printed_sha()
    assert printed_f13_sha == p13_2["events_sha256"]

    rows13 = [json.loads(x) for x in (e13.state / "events.jsonl").read_text().splitlines()]
    paused1_idx = next(i for i, r in enumerate(rows13) if r["event"] == "paused")
    rows13[1]["forged"] = True
    seg1 = ("\n".join(json.dumps(r) for r in rows13[: paused1_idx + 1]) + "\n").encode()
    for r in rows13:
        if r["event"] == "resumed":
            r["paused_events_sha256"] = hashlib.sha256(seg1).hexdigest()
    raw_f13 = ("\n".join(json.dumps(r) for r in rows13) + "\n").encode()
    (e13.state / "events.jsonl").write_bytes(raw_f13)
    rep_f13 = json.loads((e13.state / "report.json").read_text())
    rep_f13.update(events_sha256=hashlib.sha256(raw_f13).hexdigest(), events_lines=len(rows13))
    (e13.state / "report.json").write_text(json.dumps(rep_f13))
    wall[0] += 10.0
    with pytest.raises(run.ResumeRefused, match="external anchor"):
        _make_two_pair_experiment(experiment, tmp_path, "f13", wall_clock=lambda: wall[0]).resume(
            expect_events_sha256=printed_f13_sha
        )


def test_pause_resume_mutant_guards(experiment, monkeypatch, tmp_path):
    # Explicitly kills reviewer mutants M41, M42, M34, M13, M14, M43 (M58 is killed by
    # test_wall_cap_at_pause_commit_finalizes_incomplete).
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    replay = launcher._load_replay()
    starts = {71: 2}

    # Completed run for M41 (eval_folder leaks wins/outcomes), M42 (summary_sha256 vs disk), M43 (train manifest).
    done = _make_two_pair_experiment(experiment, tmp_path, "done")
    assert done.run()["status"] == "complete"
    wholes = {71: replay.Parent(done.parent / "71.jsonl.gz").whole()}
    ev_path = done.state / "events.jsonl"
    orig_events_bytes = ev_path.read_bytes()
    orig_rows = [json.loads(ln) for ln in orig_events_bytes.decode().splitlines()]

    def judge_done():
        return run.judge_from_disk(
            done.config, done.runs, done.exp, starts, done.digests, wholes=wholes, state_dir=done.state
        )

    assert judge_done()["faults"] == 0

    # M41: valid eval_folder with valid summary_sha256, but carrying "wins" or "outcomes" -> must refuse!
    for leaked_key, leaked_val in (("wins", 0), ("outcomes", {})):
        mut = [
            (r | {leaked_key: leaked_val}) if r.get("event") == "eval_folder" and r.get("arm") == "init" else r
            for r in orig_rows
        ]
        ev_path.write_text("\n".join(map(json.dumps, mut)) + "\n")
        judged_m41 = judge_done()
        assert judged_m41["faults"] >= 1 and any("leaks outcomes" in m for m in judged_m41["errors"]["init"])
    ev_path.write_bytes(orig_events_bytes)

    # M42: summary_sha256 altered to another valid 64-hex while disk files stay 100% valid -> must refuse!
    mut_m42 = [
        (r | {"summary_sha256": "b" * 64})
        if r.get("event") == "eval_folder" and r.get("name_of_run") == run.eval_name(done.exp, "init", 0, 0)
        else r
        for r in orig_rows
    ]
    ev_path.write_text("\n".join(map(json.dumps, mut_m42)) + "\n")
    judged_m42 = judge_done()
    assert judged_m42["faults"] == 1 and any("eval summary digest" in m for m in judged_m42["errors"]["init"])
    ev_path.write_bytes(orig_events_bytes)

    # M43: train manifest.json tampered on disk while eval folders & checkpoints stay untouched -> must refuse!
    train_manifest = done.runs / f"{done.exp}-train-p0-ppo-ge0" / "manifest.json"
    orig_train_manifest = train_manifest.read_bytes()
    train_manifest.write_bytes(orig_train_manifest + b" ")
    judged_m43 = judge_done()
    assert judged_m43["faults"] == 1 and any("train manifest digest" in m for m in judged_m43["errors"]["ppo-ge0"])
    train_manifest.write_bytes(orig_train_manifest)
    assert judge_done()["faults"] == 0

    # --- Paused run after pair 0 for M34 (stop-rule replay), M13 (selected starts/wholes), M14 (parent_skipped) ---
    wall = [1_700_000_000.0]
    p_exp = _make_two_pair_experiment(experiment, tmp_path, "pmut", wall_clock=lambda: wall[0])
    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("p\n")
        return out

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    assert p_exp.run()["status"] == "paused"
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)

    p_ev_path = p_exp.state / "events.jsonl"
    p_rep_path = p_exp.state / "report.json"
    clean_ev = p_ev_path.read_bytes()
    clean_rep = p_rep_path.read_bytes()

    def write_rehashed(rows_list):
        raw = ("\n".join(map(json.dumps, rows_list)) + "\n").encode()
        sha = hashlib.sha256(raw).hexdigest()
        p_ev_path.write_bytes(raw)
        rep = json.loads(clean_rep.decode())
        rep.update(events_sha256=sha, events_lines=len(rows_list))
        p_rep_path.write_text(json.dumps(rep))
        return sha

    def try_resume(sha):
        return _make_two_pair_experiment(experiment, tmp_path, "pmut", wall_clock=lambda: wall[0] + 10.0).resume(
            expect_events_sha256=sha
        )

    base_p_rows = [json.loads(ln) for ln in clean_ev.decode().splitlines()]

    # M34: replay stop rules over update events (2 rollbacks out of 2 updates violates 4 * rollbacks <= updates).
    m34_rows = [(r | {"rolled_back": True}) if r.get("event") == "update" else r for r in base_p_rows]
    sha_m34 = write_rehashed(m34_rows)
    with pytest.raises(run.ResumeRefused, match="stop rule violated"):
        try_resume(sha_m34)
    p_ev_path.write_bytes(clean_ev)
    p_rep_path.write_bytes(clean_rep)

    # M13: selected starts / wholes disagree with verified parent records on disk.
    for field, bad_val in (("starts", {"71": 999}), ("wholes", {"71": "0" * 64})):
        m13_rows = [(r | {field: bad_val}) if r.get("event") == "selected" else r for r in base_p_rows]
        sha_m13 = write_rehashed(m13_rows)
        with pytest.raises(run.ResumeRefused, match="selected starts or wholes disagree"):
            try_resume(sha_m13)
        p_ev_path.write_bytes(clean_ev)
        p_rep_path.write_bytes(clean_rep)

    # M14: parent_skipped events disagree with parent records on disk.
    m14_rows = [
        base_p_rows[0],
        {"event": "parent_skipped", "elapsed_s": 0.0, "seed": 70, "reason": "forged"},
        *base_p_rows[1:],
    ]
    sha_m14 = write_rehashed(m14_rows)
    with pytest.raises(run.ResumeRefused, match="parent_skipped events disagree"):
        try_resume(sha_m14)
    p_ev_path.write_bytes(clean_ev)
    p_rep_path.write_bytes(clean_rep)


def test_broken_or_closed_stdout_at_pause_commit_stays_paused(experiment, monkeypatch, tmp_path, caplog):
    # Kills K3-4: nothing after the durable paused report (broken pipe, closed stdout, unremovable sentinel)
    # may turn a committed pause into a halted/finished fault.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )

    class _BrokenPipeStream:
        def write(self, _text):
            raise BrokenPipeError(32, "Broken pipe")

        def flush(self):
            raise BrokenPipeError(32, "Broken pipe")

    closed_stream = io.StringIO()
    closed_stream.close()

    for idx, (tag, stream_override, make_sentinel_dir) in enumerate(
        (
            ("broken-pipe", _BrokenPipeStream(), False),
            ("closed-stdout", closed_stream, False),
            ("sentinel-dir", None, True),
        )
    ):
        wall = [1_700_000_000.0 + idx * 100.0]
        orig_train = run.Experiment.train_arm
        orig_commit = run.Experiment._commit_pause

        def pause_pair0(self, pair, _orig=orig_train, _dir=make_sentinel_dir):
            out = _orig(self, pair)
            if pair == 0:
                if _dir:
                    (self.state / "pause.request").mkdir()
                else:
                    (self.state / "pause.request").write_text("pause\n")
            return out

        def commit_with_stream(self, *args, _orig=orig_commit, _stream=stream_override):
            if _stream is None:
                return _orig(self, *args)
            prev_stdout = sys.stdout
            sys.stdout = _stream
            try:
                return _orig(self, *args)
            finally:
                sys.stdout = prev_stdout

        monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
        monkeypatch.setattr(run.Experiment, "_commit_pause", commit_with_stream)
        caplog.clear()
        exp = _make_two_pair_experiment(experiment, tmp_path, tag, wall_clock=lambda _w=wall: _w[0])
        with caplog.at_level(logging.INFO, logger=run.__name__):
            paused = exp.run()
        monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
        monkeypatch.setattr(run.Experiment, "_commit_pause", orig_commit)

        assert paused["status"] == "paused" and paused["stop_reason"] == "operator_pause" and paused["faults"] == 0
        rep = json.loads((exp.state / "report.json").read_text())
        evs = [json.loads(ln)["event"] for ln in (exp.state / "events.jsonl").read_text().splitlines()]
        sha = rep["events_sha256"]
        assert rep["status"] == "paused" and rep["faults"] == 0 and sha == paused["events_sha256"]
        assert evs[-1] == "paused" and "finished" not in evs
        assert any(f"PAUSED pause_id=1 events_sha256={sha}" in rec.message for rec in caplog.records)

        if make_sentinel_dir:
            (exp.state / "pause.request").rmdir()
        wall[0] += 10.0
        resumed = _make_two_pair_experiment(experiment, tmp_path, tag, wall_clock=lambda _w=wall: _w[0]).resume(
            expect_events_sha256=sha
        )
        assert resumed["status"] == "complete" and resumed["faults"] == 0


def test_pipeline_ctrlc_broken_pipe_pauses_and_resumes(tmp_path):
    # End-to-end K3-4 repro (probe4b): Ctrl-C (killpg SIGINT) on `runner 2>&1 | tee log` kills tee,
    # breaking stdout's pipe before PAUSED is printed. The runner must still pause cleanly and remain resumable.
    work = tmp_path / "pipe-tee"
    work.mkdir()
    repo_root = Path(__file__).resolve().parents[1]
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = os.pathsep.join(map(str, (repo_root, repo_root / "env", repo_root / "tests_train")))
    driver_path = work / "driver.py"
    driver_path.write_text(
        """
import json, os, sys, time
from pathlib import Path
from _pytest.monkeypatch import MonkeyPatch
import test_bridge
from test_encode import bundle
from learn import bridge, check2_runner as run, launcher, ppo
from learn.model import Net

ppo.pin()
mp = MonkeyPatch()
run.LIMITS = test_bridge.PARENT_LIMITS
run.Net = lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
work, mode = Path(sys.argv[1]), sys.argv[2]
(work / f"{mode}.pid").write_text(f"{os.getpid()}\\n")
worker_pids = work / "worker_pids.txt"
ready_file = work / "worker_ready.txt"
go_file = work / "go.txt"

def census(_cfg, folder):
    folder.parent.mkdir(exist_ok=True)
    class Parent(test_bridge.ParentBot):
        name = run.REFERENCE
    test_bridge.saved_parent(folder.parent, mp, 71, name=folder.name, bot_cls=Parent)
    p = folder / "manifest.json"
    m = json.loads(p.read_text())
    m["starts"][0]["machine"] = {"name": "test", "cpu": "test"}
    p.write_text(json.dumps(m))
    launcher.append_summary(folder, folder / "71.jsonl.gz")

orig_send_reset = bridge.BridgeEpisode.send_reset
def tracking_send_reset(self):
    orig_send_reset(self)
    if self._proc is not None:
        with worker_pids.open("a") as f:
            f.write(f"{self._proc.pid}\\n")
bridge.BridgeEpisode.send_reset = tracking_send_reset

if mode == "run":
    gated = [False]
    orig_recv_reset = bridge.BridgeEpisode.recv_reset
    def gated_recv_reset(self):
        obs = orig_recv_reset(self)
        if not gated[0] and self._proc is not None:
            gated[0] = True
            tmp = work / "worker_ready.tmp"
            tmp.write_text(f"{self._proc.pid}\\n")
            tmp.replace(ready_file)
            wait_until = time.monotonic() + 30.0
            while not go_file.exists() and time.monotonic() < wait_until:
                time.sleep(0.02)
        return obs
    bridge.BridgeEpisode.recv_reset = gated_recv_reset

def episode(spec):
    return bridge.BridgeEpisode(
        spec,
        bundle(),
        python_cmd=bridge.local_command(),
        backend="test_bridge:saved_backend" if spec.branch else "test_bridge:Synthetic",
    )

cfg = run.Check2Config.dry_run(
    parent_first=71, parent_scan_limit=1, parents=1, workers=1,
    learning_first=101, slice_size=50, decisions=4, updates=2, pairs=2,
)
wall = 1_700_000_000.0 if mode == "run" else 1_700_000_010.0
exp = run.Experiment(
    cfg, "pipetee", work / "state", work / "runs", bundle(),
    git="abc", wall_clock=lambda: wall, run_census=census, episode_factory=episode,
)
res = exp.run() if mode == "run" else exp.resume(expect_events_sha256=sys.argv[3])
keys = ("status", "stop_reason", "faults", "completed_pairs", "completed_evals", "events_sha256")
tmp = work / f"result-{mode}.tmp"
tmp.write_text(json.dumps({k: res.get(k) for k in keys}))
tmp.replace(work / f"result-{mode}.json")
"""
    )
    cmd = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(driver_path))} {shlex.quote(str(work))} run 2>&1 "
        f"| tee {shlex.quote(str(work / 'tee.log'))}"
    )
    proc = subprocess.Popen(["/bin/sh", "-c", cmd], env=child_env, start_new_session=True)
    ready_path = work / "worker_ready.txt"
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if ready_path.exists():
            break
        assert proc.poll() is None, "pipeline exited before worker became ready"
        time.sleep(0.02)
    else:
        proc.kill()
        pytest.fail("timed out waiting for pipeline worker")

    live_worker_pid = int(ready_path.read_text().strip())
    runner_pid = int((work / "run.pid").read_text().strip())
    assert run._pid_alive(live_worker_pid) is True
    # Ctrl-C sends SIGINT to the whole foreground group (sh + runner + tee).
    os.killpg(proc.pid, signal.SIGINT)
    time.sleep(0.1)
    (work / "go.txt").write_text("go\n")
    proc.wait(timeout=60)
    # Wait for runner to finish even if the shell returned as soon as tee died.
    finish_deadline = time.monotonic() + 60.0
    while time.monotonic() < finish_deadline:
        if (work / "result-run.json").exists() and not run._pid_alive(runner_pid):
            break
        time.sleep(0.05)
    assert (work / "result-run.json").exists(), "runner did not finish committing pause"

    res = json.loads((work / "result-run.json").read_text())
    rep = json.loads((work / "state" / "report.json").read_text())
    evs = [json.loads(ln)["event"] for ln in (work / "state" / "events.jsonl").read_text().splitlines()]
    assert res["status"] == "paused" and res["stop_reason"] == "operator_pause" and res["faults"] == 0
    assert rep["status"] == "paused" and rep["stop_reason"] == "operator_pause" and rep["faults"] == 0
    assert (rep["completed_pairs"], rep["completed_evals"]) == (1, 0)
    assert evs[-1] == "paused" and "finished" not in evs
    pids = [int(ln) for ln in (work / "worker_pids.txt").read_text().splitlines() if ln.strip()]
    assert pids and all(run._pid_alive(pid) is False for pid in pids)

    # Resuming with the committed events_sha256 must complete cleanly.
    resumed_proc = subprocess.run(
        [sys.executable, str(driver_path), str(work), "resume", rep["events_sha256"]],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert resumed_proc.returncode == 0, resumed_proc.stderr
    fin = json.loads((work / "result-resume.json").read_text())
    assert fin["status"] == "complete" and fin["faults"] == 0


def test_parent_manifest_forgery_refused_on_resume_and_judge(experiment, monkeypatch, tmp_path):
    # Kills K3-5 (reviewer G1b and G1): forging parent manifest machine or code while paused must be refused
    # under the pause-time external anchor, AND refused post-hoc by judge_from_disk / verify_state_from_disk.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    wall = [1_700_000_000.0]
    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("pause\n")
        return out

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    exp = _make_two_pair_experiment(experiment, tmp_path, "g1", wall_clock=lambda: wall[0])
    paused = exp.run()
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert paused["status"] == "paused"
    sha = paused["events_sha256"]

    parent_manifest_path = exp.parent / "manifest.json"
    orig_parent_bytes = parent_manifest_path.read_bytes()
    orig_parent_sha = launcher.manifest_digest(exp.parent)
    ev_path = exp.state / "events.jsonl"
    rep_path = exp.state / "report.json"
    orig_ev_bytes = ev_path.read_bytes()
    orig_rep_bytes = rep_path.read_bytes()

    selected = next(ev for ev in map(json.loads, orig_ev_bytes.decode().splitlines()) if ev["event"] == "selected")
    assert selected["parent_manifest_sha256"] == orig_parent_sha

    wall[0] += 5.0

    def try_resume():
        return _make_two_pair_experiment(experiment, tmp_path, "g1", wall_clock=lambda: wall[0]).resume(
            expect_events_sha256=sha
        )

    # G1b: forge only starts[*].machine while paused -> refused at resume before touching any later folder.
    m_machine = json.loads(orig_parent_bytes.decode())
    for start in m_machine["starts"]:
        start["machine"] = {"name": "forged", "cpu": "forged"}
    parent_manifest_path.write_text(json.dumps(m_machine))
    with pytest.raises(run.ResumeRefused, match="parent manifest digest differs"):
        try_resume()
    assert not any("-train-p1" in name or "-eval-" in name for name in os.listdir(exp.runs))
    assert json.loads(rep_path.read_text())["status"] == "paused"

    # G1: forge starts[*].code (and machine) while paused -> refused at resume (never reaches train-p1 or eval).
    m_code = json.loads(orig_parent_bytes.decode())
    for start in m_code["starts"]:
        start["code"] = "forged-code"
        start["machine"] = {"name": "forged", "cpu": "forged"}
    parent_manifest_path.write_text(json.dumps(m_code))
    with pytest.raises(run.ResumeRefused, match="parent manifest digest differs"):
        try_resume()
    assert not any("-train-p1" in name or "-eval-" in name for name in os.listdir(exp.runs))

    # Re-anchoring selected.parent_manifest_sha256 + report.json to the forged manifest is caught by external anchor.
    forged_parent_sha = launcher.manifest_digest(exp.parent)
    rows = [json.loads(ln) for ln in orig_ev_bytes.decode().splitlines()]
    reanchored = [
        (r | {"parent_manifest_sha256": forged_parent_sha}) if r.get("event") == "selected" else r for r in rows
    ]
    raw_re = ("\n".join(map(json.dumps, reanchored)) + "\n").encode()
    ev_path.write_bytes(raw_re)
    rep_re = json.loads(orig_rep_bytes.decode())
    rep_re.update(events_sha256=hashlib.sha256(raw_re).hexdigest(), events_lines=len(reanchored))
    rep_path.write_text(json.dumps(rep_re))
    with pytest.raises(run.ResumeRefused, match="external anchor"):
        try_resume()

    # Restore clean state and finish the run.
    parent_manifest_path.write_bytes(orig_parent_bytes)
    ev_path.write_bytes(orig_ev_bytes)
    rep_path.write_bytes(orig_rep_bytes)
    fin = try_resume()
    assert fin["status"] == "complete" and fin["faults"] == 0

    # Post-hoc judge_from_disk / verify_state_from_disk must also refuse forged parent machine, code, or stripped field.
    replay = launcher._load_replay()
    starts = {71: 2}
    wholes = {71: replay.Parent(exp.parent / "71.jsonl.gz").whole()}
    fin_ev_bytes = ev_path.read_bytes()
    fin_digests = {
        ev["name_of_run"]: ev["manifest_sha256"]
        for ev in map(json.loads, fin_ev_bytes.decode().splitlines())
        if ev.get("event") == "claimed"
    }

    def judge_now():
        return run.judge_from_disk(
            exp.config, exp.runs, exp.exp, starts, fin_digests, wholes=wholes, state_dir=exp.state
        )

    assert judge_now()["faults"] == 0

    parent_manifest_path.write_text(json.dumps(m_machine))
    j_machine = judge_now()
    assert j_machine["faults"] == 1 and not j_machine["check2_passed"]
    assert any("parent manifest digest differs" in msg for msg in j_machine["errors"]["unexpected"])

    parent_manifest_path.write_text(json.dumps(m_code))
    j_code = judge_now()
    assert j_code["faults"] == 1 and not j_code["check2_passed"]
    assert any("parent manifest digest differs" in msg for msg in j_code["errors"]["unexpected"])

    parent_manifest_path.write_bytes(orig_parent_bytes)
    stripped = [
        {k: v for k, v in r.items() if k != "parent_manifest_sha256"} if r.get("event") == "selected" else r
        for r in map(json.loads, fin_ev_bytes.decode().splitlines())
    ]
    paused_idx = next(i for i, r in enumerate(stripped) if r.get("event") == "paused")
    seg1_sha = hashlib.sha256(("\n".join(map(json.dumps, stripped[: paused_idx + 1])) + "\n").encode()).hexdigest()
    for r in stripped:
        if r.get("event") == "resumed":
            r["paused_events_sha256"] = seg1_sha
    ev_path.write_text("\n".join(map(json.dumps, stripped)) + "\n")
    j_stripped = judge_now()
    assert j_stripped["faults"] == 1 and not j_stripped["check2_passed"]
    assert any("parent_manifest_sha256" in msg for msg in j_stripped["errors"]["unexpected"])
    ev_path.write_bytes(fin_ev_bytes)
    assert judge_now()["faults"] == 0


def test_cuda_memory_fraction_validation_and_launch_event(experiment, monkeypatch, tmp_path):
    assert "cuda_memory_fraction" not in run.Check2Config.__dataclass_fields__
    assert run.validate_cuda_memory_fraction("cpu", None) is None
    assert run.validate_cuda_memory_fraction("cuda", 0.35) == 0.35
    assert run.validate_cuda_memory_fraction("cuda:0", 1.0) == 1.0
    for dev, bad in (
        ("cpu", 0.5),
        ("cuda", 0.0),
        ("cuda", -0.25),
        ("cuda", 1.01),
        ("cuda", float("nan")),
        ("cuda", float("inf")),
        ("cuda", True),
    ):
        with pytest.raises(ValueError, match="cuda_memory_fraction"):
            run.validate_cuda_memory_fraction(dev, bad)

    # CLI refuses invalid fraction or non-CUDA cap before touching disk or lock.
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **kw: "" if kw.get("text") else b"")
    for flag_val in ("0", "1.5", "0.35"):
        with pytest.raises(SystemExit, match="2"):
            run.main(
                [
                    "--mode",
                    "dry-run",
                    "--experiment",
                    "bad-cap",
                    "--device",
                    "cpu",
                    "--cuda-memory-fraction",
                    flag_val,
                    "--bundle",
                    str(tmp_path / "absent"),
                    "--state-dir",
                    str(tmp_path / "state"),
                ]
            )
    assert not list(tmp_path.iterdir())
    # CLI also refuses out-of-range fraction on CUDA before touching disk or lock.
    monkeypatch.setattr(run, "resolve_device", lambda _req: torch.device("cuda"))
    for flag_val in ("0", "-0.1", "1.01", "nan"):
        with pytest.raises(SystemExit, match="2"):
            run.main(
                [
                    "--mode",
                    "dry-run",
                    "--experiment",
                    "bad-cuda-cap",
                    "--device",
                    "cuda",
                    "--cuda-memory-fraction",
                    flag_val,
                    "--bundle",
                    str(tmp_path / "absent"),
                    "--state-dir",
                    str(tmp_path / "state"),
                ]
            )
    assert not list(tmp_path.iterdir())

    # Experiment applies cap before parent census / model creation and logs it in launch event.
    order = []
    monkeypatch.setattr(ppo, "pinned", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda frac, dev=None: order.append(("cap", frac, dev))
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append(("empty_cache",)))

    def stop_at_parents(*_a, **_kw):
        order.append(("parents",))
        raise RuntimeError("stop after cap")

    cuda_exp = run.Experiment(
        experiment.config,
        "cap-check",
        tmp_path / "cap-state",
        tmp_path / "cap-runs",
        experiment.bundle,
        git="abc",
        device="cuda",
        cuda_memory_fraction=0.35,
        run_census=stop_at_parents,
        episode_factory=experiment.episode,
    )
    result = cuda_exp.run()
    assert result["status"] == "halted" and result["stop_reason"] == "RuntimeError"
    assert order[:2] == [("cap", 0.35, None), ("parents",)]
    launch = json.loads((cuda_exp.state / "events.jsonl").read_text().splitlines()[0])
    assert launch["event"] == "launch" and launch["cuda_memory_fraction"] == 0.35
    assert "cuda_memory_fraction" not in launch["config"]

    order.clear()
    cuda0_exp = run.Experiment(
        experiment.config,
        "cap-check-0",
        tmp_path / "cap0-state",
        tmp_path / "cap0-runs",
        experiment.bundle,
        git="abc",
        device="cuda:0",
        cuda_memory_fraction=0.25,
        run_census=stop_at_parents,
        episode_factory=experiment.episode,
    )
    result0 = cuda0_exp.run()
    assert result0["status"] == "halted" and result0["stop_reason"] == "RuntimeError"
    assert order[:2] == [("cap", 0.25, 0), ("parents",)]


def test_batch_released_and_cuda_cache_emptied_between_updates(experiment, monkeypatch):
    import weakref

    class TrackedBatch:
        completed = 1
        wins = 0
        truncated = 0
        unstarted = 0
        sim_frames = 1
        estimate_a_mse = None
        estimate_b_mse = None

    experiment.config = replace(experiment.config, updates=2)
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    monkeypatch.setattr(
        experiment, "net", lambda _pair: Net(experiment.schema, width=16, layers=1, heads=2, priors=experiment.bundle)
    )
    monkeypatch.setattr(ppo, "pinned", lambda *_a, **_kw: True)
    experiment.device = torch.device("cuda")

    prev_ref = [None]
    collect_saw_released = []
    empty_cache_saw_released = []
    seen_settings = []

    def fake_collect(_self, _net, _decisions, _gamma, _lam):
        if prev_ref[0] is not None:
            collect_saw_released.append(prev_ref[0]() is None)
        batch = TrackedBatch()
        prev_ref[0] = weakref.ref(batch)
        return batch

    def fake_update(_net, _opt, _batch, settings, _draws, *, grader_draws=None):
        assert grader_draws is None
        seen_settings.append(settings)
        return {"steps": 1, "shortened": False, "rolled_back": False}

    def spy_empty_cache():
        empty_cache_saw_released.append(prev_ref[0]() is None if prev_ref[0] is not None else True)

    monkeypatch.setattr(PersistentCollector, "collect", fake_collect)
    monkeypatch.setattr(check2, "update_paired", fake_update)
    monkeypatch.setattr(torch.cuda, "empty_cache", spy_empty_cache)
    monkeypatch.setattr(experiment, "evaluate_folder", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        run, "judge_from_disk", lambda *_a, **_kw: {"faults": 0, "errors": {}, "check2_passed": False, "wins": {}}
    )
    report = experiment.run()
    assert report["status"] == "complete", report
    assert collect_saw_released == [True]
    # empty_cache runs after each of the 2 updates, after train_arm, and in run() finally — all after batch release.
    assert len(empty_cache_saw_released) >= 3 and all(empty_cache_saw_released)
    assert len(seen_settings) == 2 and all(
        s.move_chunk is None and s.rate == 3e-5 and s.epochs == 4 and s.batches == 4 and s.grader_epochs == 0
        for s in seen_settings
    )


@pytest.mark.parametrize("where", ["collect", "update"])
def test_oom_halts_as_fault_without_retry(experiment, monkeypatch, where):
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    calls = [0]

    def raise_oom(*_a, **_kw):
        calls[0] += 1
        raise torch.OutOfMemoryError("CUDA out of memory (cap exceeded)")

    if where == "collect":
        monkeypatch.setattr(PersistentCollector, "collect", raise_oom)
    else:
        monkeypatch.setattr(check2, "update_paired", raise_oom)
    monkeypatch.setattr(check2, "evaluate_paired_wins", lambda *_a, **_kw: pytest.fail("judged after OOM"))
    result = experiment.run()
    assert calls[0] == 1
    assert result["status"] == "halted" and result["stop_reason"] == "OutOfMemoryError"
    assert result["faults"] == 1 and not result["check2_passed"]
    assert "cap exceeded" in result["detail"]


def test_resume_applies_cuda_memory_fraction_and_logs_resumed_event(experiment, monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(ppo, "pinned", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda frac, dev=None: order.append(("cap", frac, dev))
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append(("empty_cache",)))
    orig_torch_load = torch.load
    monkeypatch.setattr(
        run.torch,
        "load",
        lambda path, **kw: orig_torch_load(path, map_location="cpu", weights_only=kw.get("weights_only", True)),
    )

    def cpu_net(self, pair):
        order.append(("net", pair))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(pair)
            return Net(self.schema, width=16, layers=1, heads=2, priors=self.bundle)

    monkeypatch.setattr(run.Experiment, "net", cpu_net)
    wall = [1_700_000_000.0]

    def mk(fraction):
        cfg = replace(experiment.config, pairs=2, learning_first=101, slice_size=50, decisions=4, updates=1)
        return run.Experiment(
            cfg,
            "vram-resume",
            tmp_path / "state",
            tmp_path / "runs",
            experiment.bundle,
            git="abc123",
            device="cuda:0",
            cuda_memory_fraction=fraction,
            wall_clock=lambda: wall[0],
            run_census=experiment.run_census,
            episode_factory=experiment.episode,
        )

    orig_train = run.Experiment.train_arm

    def pause_pair0(self, pair):
        out = orig_train(self, pair)
        if pair == 0:
            (self.state / "pause.request").write_text("pause\n")
        return out

    monkeypatch.setattr(run.Experiment, "train_arm", pause_pair0)
    paused = mk(0.5).run()
    monkeypatch.setattr(run.Experiment, "train_arm", orig_train)
    assert paused["status"] == "paused" and paused["faults"] == 0
    assert order.index(("cap", 0.5, 0)) < order.index(("net", 0))
    assert ("empty_cache",) in order

    # Refused resume must not apply CUDA fraction cap before validation succeeds.
    order.clear()
    wall[0] += 10.0
    with pytest.raises(run.ResumeRefused, match="external anchor"):
        mk(0.35).resume(expect_events_sha256="0" * 64)
    assert not any(ev[0] == "cap" for ev in order)

    # Valid resume applies the new process's cap before reconstructing step-0 weights and logs it in resumed.
    order.clear()
    fin = mk(0.35).resume(expect_events_sha256=paused["events_sha256"])
    assert fin["status"] == "complete" and fin["faults"] == 0
    assert order.index(("cap", 0.35, 0)) < order.index(("net", 0))
    assert ("empty_cache",) in order
    events = [json.loads(ln) for ln in (tmp_path / "state" / "events.jsonl").read_text().splitlines()]
    launch_ev = next(ev for ev in events if ev["event"] == "launch")
    resumed_ev = next(ev for ev in events if ev["event"] == "resumed")
    assert launch_ev["cuda_memory_fraction"] == 0.5
    assert resumed_ev["cuda_memory_fraction"] == 0.35


def _sticky_cuda_fault(*_a, **_kw):
    raise RuntimeError("CUDA error: an illegal memory access was encountered")


@pytest.mark.parametrize("cache_raises", [False, True])
def test_sticky_cuda_fault_is_persisted_before_cache_release(experiment, monkeypatch, cache_raises):
    # A sticky CUDA fault makes every later CUDA call fail, empty_cache included: the halt must reach disk first.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    monkeypatch.setattr(ppo, "pinned", lambda *_a, **_kw: True)
    experiment.device = torch.device("cuda")
    monkeypatch.setattr(
        experiment, "net", lambda _pair: Net(experiment.schema, width=16, layers=1, heads=2, priors=experiment.bundle)
    )
    monkeypatch.setattr(check2, "update_paired", _sticky_cuda_fault)
    monkeypatch.setattr(torch.cuda, "empty_cache", _sticky_cuda_fault if cache_raises else (lambda: None))
    if cache_raises:
        with pytest.raises(RuntimeError, match="illegal memory access"):
            experiment.run()
    else:
        assert experiment.run()["status"] == "halted"
    report = json.loads((experiment.state / "report.json").read_text())
    events = [json.loads(line) for line in (experiment.state / "events.jsonl").read_text().splitlines()]
    assert report["status"] == "halted" and report["faults"] == 1 and report["stop_reason"] == "RuntimeError"
    assert sum(ev.get("event") == "finished" for ev in events) == 1


def _make_looking_diagnostic(
    tmp_path, monkeypatch, *, exp="diag", pairs=2, updates=2, checkpoint_every=100, rate=1e-4, wrap_episode=None
):
    cfg = run.Check2Config.looking_diagnostic(
        parent_first=71,
        parent_scan_limit=1,
        parents=1,
        workers=1,
        pairs=pairs,
        learning_first=10_290_001,
        checkpoint_every=checkpoint_every,
        slice_size=20,
        decisions=4,
        updates=updates,
        rate=rate,
    )
    monkeypatch.setattr(run, "LIMITS", test_bridge.PARENT_LIMITS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (run.ROOT, run.ROOT / "env", run.ROOT / "tests_train"))))
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )

    def census(config, folder):
        folder.parent.mkdir(exist_ok=True)

        class Parent(test_bridge.ParentBot):
            name = run.REFERENCE

        test_bridge.saved_parent(folder.parent, monkeypatch, 71, name=folder.name, bot_cls=Parent)
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["stated"] = config.stated
        manifest["starts"][0]["git"] = "abc123"
        manifest["starts"][0]["machine"] = {"name": "test", "cpu": "test"}
        path.write_text(json.dumps(manifest))
        launcher.append_summary(folder, folder / "71.jsonl.gz")

    def episode(spec):
        ep = bridge.BridgeEpisode(
            spec,
            bundle(),
            python_cmd=bridge.local_command(),
            backend="test_bridge:saved_backend" if spec.branch else "test_bridge:Synthetic",
        )
        return wrap_episode(ep, spec) if wrap_episode is not None else ep

    return run.Experiment(
        cfg,
        exp,
        tmp_path / "state",
        tmp_path / "runs",
        bundle(),
        git="abc123",
        run_census=census,
        episode_factory=episode,
    )


def test_frozen_looking_diagnostic_criteria():
    for criterion, digest in (
        (run.LOOKING_DIAGNOSTIC_CRITERION, "ad6583e23c3424d0b2528244d93b34b49574c2ccc9ba3a7d75a3742b819b7ebd"),
        (
            run.LOOKING_DIAGNOSTIC_REWARD_V2_CRITERION,
            "a4bf32f5d94c8d29c76db4a518dfdac7186619aa5976dd4786b4c12001fad362",
        ),
        (
            run.LOOKING_DIAGNOSTIC_TIMESTEP_GAE_CRITERION,
            "885034dc9e75eade4abca3ebe905dbbb712fba6a510a8515f14426b1e934004a",
        ),
    ):
        assert hashlib.sha256(json.dumps(criterion, sort_keys=True).encode()).hexdigest() == digest
    old = run.LOOKING_DIAGNOSTIC_REWARD_V2_CRITERION
    new = run.LOOKING_DIAGNOSTIC_TIMESTEP_GAE_CRITERION
    assert old["decides"] in new["decides"]
    assert "train mean terminal reward u101-200 > u1-100 in >= 2/3 pairs" in new["decides"]
    assert new["stop"] == old["stop"].replace("10,230,001", "10,260,001")
    traj = run.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION["decides"]
    assert "E >= 0.60" in traj and "0.3 is expected for a random walk of 10 steps" in traj
    assert "forced-frame advance_event path efficiency E" in traj
    assert traj.index("Reported as information only (do not decide):") < traj.index("mean KL(trained||init)")


def test_looking_diagnostic_design_manifest_and_cli(tmp_path, monkeypatch):
    import numpy as np

    cfg = run.Check2Config.looking_diagnostic()
    assert (
        cfg.mode,
        cfg.pairs,
        cfg.parents,
        cfg.parent_scan_limit,
        cfg.max_parent_skips,
        cfg.parent_first,
        cfg.learning_first,
        cfg.slice_size,
        cfg.workers,
        cfg.decisions,
        cfg.updates,
        cfg.rate,
    ) == ("looking-diagnostic", 3, 20, 25, 5, 1, 10_290_001, 10_000, 8, 512, 1000, 3e-5)
    assert cfg.parent_seeds == range(1, 26)
    assert cfg.learning_seeds(0) == range(10_290_001, 10_300_001)
    assert cfg.learning_seeds(2) == range(10_310_001, 10_320_001)
    assert cfg.stated == run.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION | {"kind": "looking", "block": None}
    assert run.wall_cap(cfg) == run.LOOKING_DIAGNOSTIC_WALL_CAP == 64_800.0
    assert cfg.checkpoint_every == 100
    assert run.snapshot_updates(cfg) == tuple(range(100, 1000, 100))
    assert run.snapshot_updates(replace(cfg, updates=2)) == ()
    assert run.ARMS == ("init", "ppo-ge0", "uniform-v2", run.REFERENCE)
    assert run.arms_for(run.Check2Config.production()) == run.PRODUCTION_ARMS
    assert len(list(run.schedule(run.Check2Config.production()))) == 62
    sched = list(run.schedule(cfg))
    assert len(sched) == 32
    assert {arm for arm, _, _ in sched} == set(run.ALL_ARMS)

    # Census command includes the full pre-registered looking-diagnostic criterion.
    cmd = run.census_command(cfg, tmp_path / "diag-parents", container="ftl-pc", context=None, git="abc123")
    for key in ("question", "decides", "direction", "stop"):
        flag = f"--{key}"
        assert flag in cmd
        assert cmd[cmd.index(flag) + 1] == run.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION[key]

    # Invalid looking-diagnostic configs and production rate overrides are refused.
    for kwargs in (
        {"parent_first": 10_001},
        {"learning_first": 101},
        {"learning_first": 10_000_001},
        {"learning_first": 10_230_000},
        {"learning_first": 10_230_001},
        {"learning_first": 10_260_000},
        {"learning_first": 10_260_001},
        {"learning_first": 10_290_000},
        *({"checkpoint_every": v} for v in (None, 0, -1, True, 1.5)),
        {"rate": 0.0},
        {"rate": -1e-4},
        {"rate": float("nan")},
        {"rate": True},
    ):
        with pytest.raises(ValueError):
            run.Check2Config.looking_diagnostic(**kwargs)
    with pytest.raises(ValueError, match="production design is fixed"):
        replace(run.Check2Config.production(), rate=3e-5)

    # CLI refuses --rate on production and dirty git on looking-diagnostic.
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: b"")
    with pytest.raises(SystemExit, match="2"):
        run.main(
            [
                "--mode",
                "production",
                "--confirm-production",
                "--rate",
                "1e-4",
                "--experiment",
                "bad",
                "--state-dir",
                str(tmp_path / "s"),
                "--bundle",
                str(tmp_path / "b"),
            ]
        )
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: b" M learn/model.py\n")
    with pytest.raises(SystemExit, match="2"):
        run.main(
            [
                "--mode",
                "looking-diagnostic",
                "--experiment",
                "bad",
                "--state-dir",
                str(tmp_path / "s"),
                "--bundle",
                str(tmp_path / "b"),
            ]
        )

    # Looking-diagnostic never sets check2_passed=True even with 100% wins.
    starts = dict.fromkeys(cfg.parent_seeds[:20], 2)

    def all_win(_folder, seeds, _digest, _stated, arm, _branch, **_kw):
        val = 1 if arm in ("ppo-ge0", "ppo-ge0-sampled") else 0
        return np.full(len(seeds), val, dtype=np.int8), []

    monkeypatch.setattr(run, "read_arm_from_disk", all_win)
    judged = run.judge_from_disk(cfg, tmp_path, "diag", starts, {})
    assert judged["faults"] == 0 and judged["check2_passed"] is False
    assert judged["diagnostic_eval"]["greedy"]["wins_trained"] == 120
    assert judged["diagnostic_eval"]["sampled"]["wins_trained"] == 120
    assert judged["diagnostic_eval"]["sampled"]["pairs_improved"] == 3


def test_looking_diagnostic_end_to_end_vb_logging_and_determinism(tmp_path, monkeypatch):
    exp = _make_looking_diagnostic(tmp_path, monkeypatch, exp="diag-e2e", pairs=2, updates=2, rate=1e-4)
    report = exp.run()
    assert report["status"] == "complete", report
    assert report["faults"] == 0 and report["check2_passed"] is False
    assert "diagnostic_eval" in report
    assert set(report["wins"]) == set(run.ALL_ARMS)

    # Parent manifest and eval manifests carry the exact pre-registered criterion.
    parent_manifest = json.loads((exp.parent / "manifest.json").read_text())
    assert parent_manifest["stated"] == exp.config.stated
    train_manifest = json.loads((exp.runs / "diag-e2e-train-p0-ppo-ge0" / "manifest.json").read_text())
    assert train_manifest["stated"] == {"kind": "learning", "block": None, "training": "diag-e2e-train-p0-ppo-ge0"}
    assert train_manifest["conditions"]["expose_hidden"] is True
    for arm in run.SAMPLED_ARMS:
        for pair in range(2):
            for branch in (0, 1):
                m = json.loads((exp.runs / f"diag-e2e-eval-{arm}-p{pair}-b{branch}" / "manifest.json").read_text())
                assert m["stated"] == exp.config.stated
                assert not m["conditions"].get("expose_hidden")
                assert m["conditions"]["bot"] == arm
                assert m["conditions"]["bot_options"] == {
                    "sampling": "multinomial",
                    "generator_seed": run.sampled_eval_seed(pair, branch),
                }

    # Verify per-update V_B logging and per-pair init vs trained V_B summary at update 1 and update last.
    events = [json.loads(ln) for ln in (exp.state / "events.jsonl").read_text().splitlines()]
    train_evs = [ev for ev in events if ev["event"] == "training"]
    assert len(train_evs) == 2 and all(ev["settings"]["rate"] == pytest.approx(1e-4) for ev in train_evs)
    update_evs = [ev for ev in events if ev["event"] == "update"]
    assert len(update_evs) == 4
    for ev in update_evs:
        for key in run.V_B_KEYS:
            assert key in ev and isinstance(ev[key], float) and run.math.isfinite(ev[key])
    ckpt_evs = [ev for ev in events if ev["event"] == "checkpoint"]
    assert len(ckpt_evs) == 2
    for ckpt in ckpt_evs:
        summary = ckpt["v_b_summary"]
        assert summary["update_last"]["update"] == 2
        u1_ev = next(ev for ev in update_evs if ev["pair"] == ckpt["pair"] and ev["update"] == 1)
        for key in run.V_B_KEYS:
            assert summary["update_1"]["init"][key] == pytest.approx(u1_ev[key], abs=1e-5)

    # Eval events bind sampled generator_seed and net_sha256, while greedy events carry no generator_seed.
    eval_evs = [ev for ev in events if ev["event"] == "eval_folder"]
    init_hashes = {ev["pair"]: ev["init_sha256"] for ev in train_evs}
    ckpt_hashes = {ev["pair"]: ev["sha256"] for ev in ckpt_evs}
    for ev in eval_evs:
        if ev["arm"] in run.SAMPLED_ARMS:
            assert ev["generator_seed"] == run.sampled_eval_seed(ev["pair"], ev["branch"])
            want_net = init_hashes[ev["pair"]] if ev["arm"] == "init-sampled" else ckpt_hashes[ev["pair"]]
            assert ev["net_sha256"] == want_net
        else:
            assert "generator_seed" not in ev

    # Sampled evaluation with the same generator seed is reproducible across runs.
    exp2 = _make_looking_diagnostic(tmp_path / "repeat", monkeypatch, exp="diag-e2e", pairs=2, updates=2, rate=1e-4)
    report2 = exp2.run()
    assert report2["status"] == "complete" and report2["faults"] == 0
    for arm in run.SAMPLED_ARMS:
        s1 = (exp.runs / f"diag-e2e-eval-{arm}-p0-b0" / "summary.jsonl").read_text()
        s2 = (exp2.runs / f"diag-e2e-eval-{arm}-p0-b0" / "summary.jsonl").read_text()
        assert json.loads(s1)["decisions"] == json.loads(s2)["decisions"]
        assert json.loads(s1)["outcome"] == json.loads(s2)["outcome"]


def test_sampled_eval_forgeries_refused_on_real_entry_point(tmp_path, monkeypatch):
    import test_model

    guarded_sampled_frames = []

    class GuardedSampledEpisode:
        def __init__(self, inner, arm):
            self._inner = inner
            self._arm = arm
            self.spec = inner.spec

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def close(self):
            return self._inner.close()

        def send_reset(self):
            return self._inner.send_reset()

        def recv_reset(self):
            frame, info = self._inner.recv_reset()
            if frame is not None and self._arm in run.SAMPLED_ARMS:
                guarded_sampled_frames.append((self._arm, "reset"))
                return test_model.NoHidden(frame), info
            return frame, info

        def send_step(self, pick):
            return self._inner.send_step(pick)

        def recv_step(self):
            frame, reward, info = self._inner.recv_step()
            if frame is not None and self._arm in run.SAMPLED_ARMS:
                guarded_sampled_frames.append((self._arm, "step"))
                return test_model.NoHidden(frame), reward, info
            return frame, reward, info

        def send_play_bot(self, draw):
            return self._inner.send_play_bot(draw)

        def recv_play_bot(self):
            return self._inner.recv_play_bot()

    exp = _make_looking_diagnostic(
        tmp_path,
        monkeypatch,
        exp="diag-forgery",
        pairs=1,
        updates=2,
        rate=1e-4,
        wrap_episode=lambda ep, spec: GuardedSampledEpisode(ep, spec.bot),
    )
    report = exp.run()
    assert report["status"] == "complete", report
    assert report["faults"] == 0 and report["check2_passed"] is False
    # Prove the real evaluate_folder entry point guarded both sampled arms against hidden reads.
    assert {arm for arm, _ in guarded_sampled_frames} == set(run.SAMPLED_ARMS)

    starts = {71: 2}
    replay = launcher._load_replay()
    wholes = {71: replay.Parent(exp.parent / "71.jsonl.gz").whole()}

    def judge(*, digests=None, state_dir=exp.state):
        return run.judge_from_disk(
            exp.config,
            exp.runs,
            exp.exp,
            starts,
            exp.digests if digests is None else digests,
            wholes=wholes,
            state_dir=state_dir,
        )

    assert judge()["faults"] == 0

    # Forgery 1: greedy manifest + records presented as sampled (even if digest is updated to greedy manifest).
    for greedy_arm, sampled_arm in (("init", "init-sampled"), ("ppo-ge0", "ppo-ge0-sampled")):
        greedy_dir = exp.runs / f"diag-forgery-eval-{greedy_arm}-p0-b0"
        sampled_dir = exp.runs / f"diag-forgery-eval-{sampled_arm}-p0-b0"
        backup_dir = tmp_path / f"backup-{sampled_arm}"
        shutil.copytree(sampled_dir, backup_dir)
        try:
            shutil.rmtree(sampled_dir)
            shutil.copytree(greedy_dir, sampled_dir)
            forged_digests = exp.digests | {sampled_dir.name: launcher.manifest_digest(sampled_dir)}
            for state_arg in (None, exp.state):
                j = judge(digests=forged_digests, state_dir=state_arg)
                assert j["faults"] >= 1 and j["errors"][sampled_arm]
        finally:
            shutil.rmtree(sampled_dir)
            shutil.copytree(backup_dir, sampled_dir)
            shutil.rmtree(backup_dir)

    # Forgery 2: greedy records/summaries copied under sampled's intact manifest.
    for greedy_arm, sampled_arm in (("init", "init-sampled"), ("ppo-ge0", "ppo-ge0-sampled")):
        greedy_dir = exp.runs / f"diag-forgery-eval-{greedy_arm}-p0-b0"
        sampled_dir = exp.runs / f"diag-forgery-eval-{sampled_arm}-p0-b0"
        orig_rec = (sampled_dir / "71.jsonl.gz").read_bytes()
        orig_sum = kinds.summary_file(sampled_dir).read_bytes()
        try:
            shutil.copy2(greedy_dir / "71.jsonl.gz", sampled_dir / "71.jsonl.gz")
            shutil.copy2(kinds.summary_file(greedy_dir), kinds.summary_file(sampled_dir))
            for state_arg in (None, exp.state):
                j = judge(state_dir=state_arg)
                assert j["faults"] >= 1 and j["errors"][sampled_arm]
        finally:
            (sampled_dir / "71.jsonl.gz").write_bytes(orig_rec)
            kinds.summary_file(sampled_dir).write_bytes(orig_sum)

    # Forgery 3a: wrong generator_seed in sampled manifest (even re-hashing manifest digest).
    sampled_dir = exp.runs / "diag-forgery-eval-init-sampled-p0-b0"
    manifest_path = sampled_dir / "manifest.json"
    orig_manifest = manifest_path.read_bytes()
    try:
        tampered = json.loads(orig_manifest)
        tampered["conditions"]["bot_options"]["generator_seed"] = run.sampled_eval_seed(0, 0) + 1
        manifest_path.write_text(json.dumps(tampered))
        new_digest = launcher.manifest_digest(sampled_dir)
        _, arm_errs = run.read_arm_from_disk(
            sampled_dir, starts, new_digest, exp.config.stated, "init-sampled", 0, pair=0, wholes=wholes
        )
        assert arm_errs and "generator_seed" in arm_errs[0]
        j = judge(digests=exp.digests | {sampled_dir.name: new_digest}, state_dir=None)
        assert j["faults"] >= 1 and j["errors"]["init-sampled"]
    finally:
        manifest_path.write_bytes(orig_manifest)

    # Forgery 3b: wrong generator_seed in events.jsonl eval_folder event.
    events_path = exp.state / "events.jsonl"
    orig_events = events_path.read_text()
    rows = [json.loads(ln) for ln in orig_events.splitlines()]
    try:
        bad_seed_rows = [
            (r | {"generator_seed": run.sampled_eval_seed(0, 0) + 1})
            if r.get("event") == "eval_folder" and r.get("arm") == "init-sampled" and r.get("branch") == 0
            else r
            for r in rows
        ]
        events_path.write_text("\n".join(map(json.dumps, bad_seed_rows)) + "\n")
        j = judge()
        assert j["faults"] >= 1 and any("generator_seed" in msg for msg in j["errors"]["init-sampled"])
    finally:
        events_path.write_text(orig_events)

    # Forgery 3c: launcher and _worker refuse missing/invalid generator_seed and expose_hidden=True on sampled arms.
    with pytest.raises(ValueError, match="generator_seed"):
        launcher.claim_run(tmp_path / "bad-claim", "bad-s", [71], bot="init-sampled", stated=exp.config.stated)
    with pytest.raises(ValueError, match="sampled"):
        launcher.claim_run(
            tmp_path / "bad-claim2",
            "bad-g",
            [71],
            bot="init",
            stated=exp.config.stated,
            generator_seed=run.sampled_eval_seed(0, 0),
        )
    with pytest.raises(ValueError, match="visible-only"):
        launcher.claim_run(
            tmp_path / "bad-claim3",
            "bad-h",
            [71],
            bot="init-sampled",
            stated=exp.config.stated,
            generator_seed=run.sampled_eval_seed(0, 0),
            expose_hidden=True,
        )
    from learn import _worker

    good_manifest = json.loads(orig_manifest)
    bad_spec = run.FightSpec(
        71,
        bot="init-sampled",
        expose_hidden=True,
        record_path=str(sampled_dir / "71.jsonl.gz"),
        branch=launcher.BranchSpec(str(exp.parent), 2, 0, True, None, wholes[71]),
        **test_bridge.PARENT_LIMITS,
    ).to_dict()
    with pytest.raises(ValueError, match="expose_hidden"):
        _worker.check_manifest_conditions(good_manifest["conditions"] | {"expose_hidden": True}, bad_spec, "looking")
    no_opts_spec = bad_spec | {"expose_hidden": False}
    with pytest.raises(ValueError, match="sampled arm"):
        _worker.check_manifest_conditions(
            {k: v for k, v in good_manifest["conditions"].items() if k != "bot_options"}, no_opts_spec, "looking"
        )

    # Forgery 4: expose_hidden=True in sampled manifest refused by read_arm_from_disk.
    try:
        tampered = json.loads(orig_manifest)
        tampered["conditions"]["expose_hidden"] = True
        manifest_path.write_text(json.dumps(tampered))
        new_digest = launcher.manifest_digest(sampled_dir)
        _, arm_errs = run.read_arm_from_disk(
            sampled_dir, starts, new_digest, exp.config.stated, "init-sampled", 0, pair=0, wholes=wholes
        )
        assert arm_errs
    finally:
        manifest_path.write_bytes(orig_manifest)

    # Forgery 5: missing or corrupted v_b_summary on checkpoint event or V_B stats on update event refused.
    try:
        stripped = [
            {k: v for k, v in r.items() if k != "v_b_summary"} if r.get("event") == "checkpoint" else r for r in rows
        ]
        events_path.write_text("\n".join(map(json.dumps, stripped)) + "\n")
        j = judge()
        assert j["faults"] >= 1 and any("v_b_summary" in msg for msg in j["errors"]["ppo-ge0"])

        stripped_u = [
            {k: v for k, v in r.items() if k != "v_b_mean"}
            if r.get("event") == "update" and r.get("update") == 1
            else r
            for r in rows
        ]
        events_path.write_text("\n".join(map(json.dumps, stripped_u)) + "\n")
        j_u = judge()
        assert j_u["faults"] >= 1 and any("V_B stats" in msg for msg in j_u["errors"]["ppo-ge0"])
    finally:
        events_path.write_text(orig_events)

    assert judge()["faults"] == 0

    # Mutant teeth on the real evaluate_folder entry point: if ppo.sample touches frame.hidden, the guard catches it.
    real_sample = ppo.sample

    def leaky_sample(net, frame, draws):
        _ = frame.hidden
        return real_sample(net, frame, draws)

    with monkeypatch.context() as patch:
        patch.setattr(ppo, "sample", leaky_sample)
        leaky_exp = _make_looking_diagnostic(
            tmp_path / "leaky",
            patch,
            exp="diag-leaky",
            pairs=1,
            updates=1,
            rate=1e-4,
            wrap_episode=lambda ep, spec: GuardedSampledEpisode(ep, spec.bot),
        )
        leaky_report = leaky_exp.run()
        assert leaky_report["status"] == "halted" and leaky_report["faults"] == 1
        assert "hidden part of a frame was read" in leaky_report.get("detail", "")


def test_production_and_dry_run_events_and_config_match_main(experiment, monkeypatch, tmp_path):
    # Serialized dry-run config has main's exact 11 keys (no 'rate'); production adds its rate and the stack.
    main_config_keys = {
        "mode",
        "pairs",
        "parents",
        "parent_scan_limit",
        "max_parent_skips",
        "parent_first",
        "learning_first",
        "slice_size",
        "workers",
        "decisions",
        "updates",
    }
    assert run._serialized_config(run.Check2Config.production()) == {
        "mode": "production",
        "pairs": 10,
        "parents": 20,
        "parent_scan_limit": 25,
        "max_parent_skips": 5,
        "parent_first": 103_001,
        "learning_first": 10_490_001,
        "slice_size": 10_000,
        "workers": 8,
        "decisions": 512,
        "updates": 100,
        "rate": 1e-4,
        "readout": "ship",
        "two_stage": True,
        "whole_fight_gae": True,
        "wave_fights": 8,
        "separate_va_clip": True,
        "entropy_pk_detached": True,
        "micro_chunk": 64,
    }
    assert set(run._serialized_config(run.Check2Config.dry_run())) == main_config_keys
    assert set(run._serialized_config(run.Check2Config.looking_diagnostic())) == main_config_keys | {
        "rate",
        "checkpoint_every",
    }
    for cfg in (run.Check2Config.production(), run.Check2Config.dry_run()):
        assert run.snapshot_updates(cfg) == ()
        with pytest.raises(ValueError):
            replace(cfg, checkpoint_every=100)
    with pytest.raises(ValueError, match="looking-diagnostic"):
        replace(run.Check2Config.dry_run(), rate=1e-4)
    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **_kw: b"")
    with pytest.raises(SystemExit, match="2"):
        run.main(
            [
                "--mode",
                "dry-run",
                "--rate",
                "1e-4",
                "--experiment",
                "bad",
                "--state-dir",
                str(tmp_path / "s"),
                "--bundle",
                str(tmp_path / "b"),
            ]
        )

    # Dry-run shares train_arm and judge_from_disk with production: no V_B collection, snapshots, or extra keys.
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    monkeypatch.setattr(check2, "value_summary", lambda *_a, **_kw: pytest.fail("value_summary called outside diag"))
    monkeypatch.setattr(
        run, "_eval_v_b_summary", lambda *_a, **_kw: pytest.fail("_eval_v_b_summary called outside diag")
    )
    monkeypatch.setattr(
        run, "_verify_v_b_summary", lambda *_a, **_kw: pytest.fail("_verify_v_b_summary called outside diag")
    )

    exp = _make_two_pair_experiment(experiment, tmp_path, "mainkeys")
    report = exp.run()
    assert report["status"] == "complete" and report["faults"] == 0, report
    events = [json.loads(line) for line in (exp.state / "events.jsonl").read_text().splitlines()]
    by_kind = {}
    for ev in events:
        by_kind.setdefault(ev["event"], set()).update(ev)
    expected_event_keys = {
        "launch": {
            "event",
            "elapsed_s",
            "exp",
            "weights_policy",
            "config",
            "git",
            "device",
            "cuda_memory_fraction",
            "cap_basis",
            "launch_utc",
        },
        "selected": {"event", "elapsed_s", "starts", "wholes", "parent_manifest_sha256", "bundle_id", "schema_digest"},
        "claimed": {"event", "elapsed_s", "name_of_run", "manifest_sha256"},
        "training": {
            "event",
            "elapsed_s",
            "settings",
            "pair",
            "arm",
            "device",
            "init_seed",
            "init_sha256",
            "collect_seed",
            "update_seed",
        },
        "update": {
            "event",
            "elapsed_s",
            "arm",
            "pair",
            "update",
            "collect_wall_s",
            "update_wall_s",
            "picking",
            "expecting",
            "grading",
            "entropy",
            "whole",
            "steps",
            "share",
            "first_step_moved",
            "grad_norm_picker",
            "grad_norm_grader",
            "accepted_moved",
            "shortened",
            "rolled_back",
            "first_step_shortened",
            "completed",
            "wins",
            "truncated",
            "unstarted",
            "sim_frames",
            "estimate_a_mse",
            "estimate_b_mse",
        },
        "checkpoint": {
            "event",
            "elapsed_s",
            "arm",
            "pair",
            "path",
            "file_sha256",
            "schema_digest",
            "bundle_id",
            "init_seed",
            "sha256",
        },
        "eval_folder": {
            "event",
            "elapsed_s",
            "name_of_run",
            "arm",
            "pair",
            "branch",
            "net_sha256",
            "summary_sha256",
            "total",
            "wall_s",
        },
        "finished": {
            "event",
            "elapsed_s",
            "status",
            "stop_reason",
            "faults",
            "active_s",
            "paused_s",
            "total_s",
            "pauses",
        },
    }
    assert not list((exp.state / "weights").glob("*-u*.pt"))
    assert by_kind == expected_event_keys
    launch = next(ev for ev in events if ev["event"] == "launch")
    assert set(launch["config"]) == main_config_keys

    # Paused report.json config also omits 'rate' outside looking-diagnostic.
    paused_exp = _make_two_pair_experiment(experiment, tmp_path / "paused", "mainpause")
    orig_update = check2.update_paired
    seen_updates = []

    def pause_first(net, opt, batch, settings, draws, *, grader_draws=None):
        seen_updates.append(1)
        if len(seen_updates) == 1:
            (paused_exp.state / "pause.request").write_text("pause\n")
        return orig_update(net, opt, batch, settings, draws, grader_draws=grader_draws)

    monkeypatch.setattr(check2, "update_paired", pause_first)
    paused = paused_exp.run()
    monkeypatch.setattr(check2, "update_paired", orig_update)
    assert paused["status"] == "paused" and set(paused["config"]) == main_config_keys


def test_near_constant_large_vb_does_not_falsely_halt(experiment, monkeypatch, tmp_path):
    # Unit regression: float64 reduction + relative tolerance accept near-constant V_B across large magnitudes.
    for val in (0.0, 1.0, 62.7325172, 410.6834716796875, -410.6834716796875, 999.75, 1e5):
        base = torch.full((512,), val, dtype=torch.float32)
        up = torch.nextafter(base, torch.full_like(base, float("inf")))
        idx = torch.arange(512)
        tensor = torch.where(idx % 2 == 0, base, up)
        stats = check2.value_summary(tensor)
        assert stats["v_b_min"] <= stats["v_b_mean"] <= stats["v_b_max"]
        assert run._valid_v_b_stats(stats), (val, stats)
    # Corrupted ordering or out-of-range mean is still rejected.
    bad = check2.value_summary(torch.tensor([1.0, 2.0]))
    assert not run._valid_v_b_stats(bad | {"v_b_min": 3.0, "v_b_max": 2.0})
    assert not run._valid_v_b_stats(bad | {"v_b_mean": 2.5})

    # Real entry-point regression (reviewer R1 & R1b): collapsed Net.grade at 410.68347 +- 1 ulp completes cleanly.
    real_grade = Net.grade
    counter = [0]

    def collapsed_grade(self, seen, hidden):
        out = real_grade(self, seen, hidden)
        base = torch.full_like(out, 410.6834716796875)
        up = torch.nextafter(base, torch.full_like(base, float("inf")))
        counter[0] += 1
        idx = counter[0] + torch.arange(out.numel(), device=out.device).reshape(out.shape)
        return out - out.detach() + torch.where(idx % 2 == 0, base, up)

    monkeypatch.setattr(Net, "grade", collapsed_grade)
    monkeypatch.setattr(
        run, "Net", lambda schema, *, priors, **_kw: Net(schema, width=16, layers=1, heads=2, priors=priors)
    )
    dry_exp = _make_two_pair_experiment(experiment, tmp_path / "dry", "vb")
    dry_exp.config = replace(dry_exp.config, decisions=8)
    dry_rep = dry_exp.run()
    assert dry_rep["status"] == "complete" and dry_rep["faults"] == 0, dry_rep

    diag_exp = _make_looking_diagnostic(tmp_path / "diag", monkeypatch, exp="diag-vb", pairs=1, updates=2)
    diag_exp.config = replace(diag_exp.config, decisions=8)
    diag_rep = diag_exp.run()
    assert diag_rep["status"] == "complete" and diag_rep["faults"] == 0, diag_rep


def test_looking_diagnostic_pause_resume_across_greedy_to_sampled_boundary(tmp_path, monkeypatch):
    base = _make_looking_diagnostic(tmp_path / "base", monkeypatch, exp="diag-p", pairs=1, updates=1)
    base_rep = base.run()
    assert base_rep["status"] == "complete" and base_rep["faults"] == 0, base_rep

    sched = list(run.schedule(base.config))
    boundary = next(i for i, (arm, _, _) in enumerate(sched) if arm in run.SAMPLED_ARMS)
    exp = _make_looking_diagnostic(tmp_path / "pr", monkeypatch, exp="diag-p", pairs=1, updates=1)
    orig_eval = run.Experiment.evaluate_folder
    calls = []

    def pause_at_boundary(self, starts, wholes, arm, pair, branch):
        calls.append(arm)
        if len(calls) == boundary:
            (self.state / "pause.request").write_text("pause\n")
        return orig_eval(self, starts, wholes, arm, pair, branch)

    monkeypatch.setattr(run.Experiment, "evaluate_folder", pause_at_boundary)
    paused = exp.run()
    monkeypatch.setattr(run.Experiment, "evaluate_folder", orig_eval)
    assert paused["status"] == "paused" and paused["next_unit"]["arm"] == "init-sampled"

    resumed = _make_looking_diagnostic(tmp_path / "pr", monkeypatch, exp="diag-p", pairs=1, updates=1)
    final = resumed.resume(expect_events_sha256=paused["events_sha256"])
    assert final["status"] == "complete" and final["faults"] == 0, final
    assert final["wins"] == base_rep["wins"]
    assert final["diagnostic_eval"] == base_rep["diagnostic_eval"]
    for arm in run.SAMPLED_ARMS:
        for branch in (0, 1):
            name = f"diag-p-eval-{arm}-p0-b{branch}"
            s1 = json.loads((base.runs / name / "summary.jsonl").read_text())
            s2 = json.loads((resumed.runs / name / "summary.jsonl").read_text())
            assert (s1["decisions"], s1["outcome"]) == (s2["decisions"], s2["outcome"])
            with (
                gzip.open(base.runs / name / "71.jsonl.gz") as fh1,
                gzip.open(resumed.runs / name / "71.jsonl.gz") as fh2,
            ):
                r1 = [json.loads(x) for x in fh1.read().splitlines()]
                r2 = [json.loads(x) for x in fh2.read().splitlines()]
            assert len(r1) > 2 and r1[1:-1] == r2[1:-1]


def test_signed_calibration_band():
    from test_probes import number

    stats = check2.value_summary(torch.tensor([-1.101, -1.10, -0.9, 0, 1.1, 1.101], dtype=torch.float64))
    assert number(stats["v_b_frac_calibrated"], "fraction in signed band") == 4 / 6


def test_snapshot_pause_resume_and_forged_artifacts(tmp_path, monkeypatch):
    def experiment():
        return _make_looking_diagnostic(tmp_path, monkeypatch, pairs=2, updates=6, checkpoint_every=2)

    exp = experiment()
    original_event = exp.event

    def pause_on_snapshot(kind, **fields):
        original_event(kind, **fields)
        if kind == "checkpoint_snapshot":
            (exp.state / "pause.request").touch()

    monkeypatch.setattr(exp, "event", pause_on_snapshot)
    paused = exp.run()
    assert (paused["status"], paused.get("completed_pairs")) == ("paused", 1), paused
    anchor = paused["events_sha256"]
    path = run.snapshot_path(exp.state, "ppo-ge0", 0, 2)
    saved = path.read_bytes()
    path.unlink()
    with pytest.raises(run.ResumeRefused, match=path.name):
        experiment().resume(expect_events_sha256=anchor)
    path.write_bytes(saved + b"corrupt")
    with pytest.raises(run.ResumeRefused, match="file_sha256"):
        experiment().resume(expect_events_sha256=anchor)
    path.write_bytes(saved)
    extra = path.with_name("ppo-ge0-p1-u0002.pt")
    extra.touch()
    with pytest.raises(run.ResumeRefused, match="unexpected checkpoint file"):
        experiment().resume(expect_events_sha256=anchor)
    extra.unlink()

    log = exp.state / "events.jsonl"
    clean_prefix = log.read_bytes()
    events = [json.loads(line) for line in clean_prefix.splitlines()]
    orphan = next(ev for ev in events if ev["event"] == "checkpoint_snapshot") | {"pair": 1}
    events.insert(-1, orphan)
    log.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    starts = {int(k): v for k, v in next(ev["starts"] for ev in events if ev["event"] == "selected").items()}

    def verify(**kwargs):
        return run.verify_state_from_disk(exp.state, exp.config, exp.exp, starts, runs_dir=exp.runs, **kwargs)

    assert verify(prefix=(1, 0))["unexpected"]
    log.write_bytes(clean_prefix)
    report = experiment().resume(expect_events_sha256=anchor)
    assert report["status"] == "complete", report
    assert not any(verify().values())
    events = [json.loads(line) for line in log.read_text().splitlines()]
    expected_files = set()
    for pair in range(2):
        weights = [
            ev for ev in events if ev.get("pair") == pair and ev["event"] in ("checkpoint_snapshot", "checkpoint")
        ]
        assert [ev.get("update", 6) for ev in weights] == [2, 4, 6]
        for ev in weights:
            suffix = f"-u{ev['update']:04d}" if "update" in ev else ""
            name = f"ppo-ge0-p{pair}{suffix}.pt"
            expected_files.add(name)
            weight = exp.state / "weights" / name
            assert Path(ev["path"]) == weight and run.file_hash(weight) == ev["file_sha256"]
            ckpt = torch.load(weight, weights_only=True)
            assert run._state_dict_hash(ckpt["state_dict"]) == ev["sha256"] == ckpt["sha256"]
        evals = [
            ev
            for ev in events
            if ev["event"] == "eval_folder" and ev["pair"] == pair and ev["arm"] in ("ppo-ge0", "ppo-ge0-sampled")
        ]
        assert len(evals) == 4 and all(ev["net_sha256"] == weights[-1]["sha256"] for ev in evals)
    assert {p.name for p in path.parent.iterdir()} == expected_files

    # Mutate a post-resume pair so the pause anchor cannot mask a verifier that ignores snapshots.
    i = next(i for i, e in enumerate(events) if e["event"] == "checkpoint_snapshot" and e["pair"] == 1)
    snap = events[i]
    rest = events[:i] + events[i + 1 :]
    final = next(i for i, e in enumerate(rest) if e["event"] == "checkpoint" and e["pair"] == 1)
    for forged in (
        rest,
        [*events[:i], snap, *events[i:]],
        [*rest[: i - 1], snap, *rest[i - 1 :]],
        [*rest[: final + 1], snap, *rest[final + 1 :]],
        *(
            [*events[:i], snap | changes, *events[i + 1 :]]
            for changes in (
                {"update": True},
                {"update": 2.0},
                {"update": 3},
                {"pair": 2},
                {"arm": "init"},
                {"path": "wrong.pt"},
            )
        ),
    ):
        log.write_text("".join(json.dumps(ev) + "\n" for ev in forged))
        assert any(verify().values())
    weight = Path(snap["path"])
    ckpt = torch.load(weight, weights_only=True)
    next(iter(ckpt["state_dict"].values())).add_(1)
    torch.save(ckpt, weight)
    snap["file_sha256"] = run.file_hash(weight)
    log.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    assert any("state sha256" in msg for msg in verify()["ppo-ge0"])


@pytest.mark.parametrize("config", [run.Check2Config.production(), run.Check2Config.dry_run()])
def test_snapshot_event_refused_outside_diagnostic(config):
    event = {"event": "checkpoint_snapshot", "arm": "ppo-ge0", "pair": 0, "update": 1}
    errors = {arm: [] for arm in (*run.arms_for(config), "unexpected")}
    run._collect_training_events([event], {(0, "ppo-ge0")}, config, errors)
    assert any("checkpoint_snapshot" in msg for msg in errors["unexpected"])


def test_production_training_never_snapshots(experiment, monkeypatch):
    experiment.config = run.Check2Config.production()
    experiment.schema = run.encode.schema(experiment.bundle, hidden=run.HIDDEN_WIDTH)
    experiment.started = experiment.clock()
    (experiment.state / "weights").mkdir(parents=True)
    monkeypatch.setattr(experiment, "claim", lambda *_a, **_kw: (experiment.runs, "synthetic"))
    from test_check2_production import FakeWaveCollector, nudge_update, small_net

    monkeypatch.setattr(run, "Net", small_net)
    monkeypatch.setattr(run, "WholeFightCollector", FakeWaveCollector)
    monkeypatch.setattr(check2, "update_paired", nudge_update)
    experiment.train_arm(0)
    assert [p.name for p in (experiment.state / "weights").iterdir()] == ["ppo-ge0-p0.pt"]
    log = experiment.state / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [ev["event"] for ev in events] == ["training", *(["update"] * 100), "checkpoint"]
    forged = events[-1] | {"event": "checkpoint_snapshot", "update": 50}
    events.insert(51, forged)
    log.write_text("".join(json.dumps(ev) + "\n" for ev in events))
    errors = run.verify_state_from_disk(experiment.state, experiment.config, experiment.exp, {})
    assert any("checkpoint_snapshot" in msg for msg in errors["unexpected"])
