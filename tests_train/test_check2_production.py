"""Run the fixed production design end to end on synthetic ships, and forge its records.

Training is faked at the collector seam (each update is one wave of 8 complete fights that never reach a game)
and at `check2.update_paired` (one parameter is nudged), so 10 pairs x 100 updates run in seconds. Parents
(103,001..103,025) and all 62 evaluation folders (20 parents x 2 mixed branches) play through the real bridge
on saved synthetic ships, where the init-sampled arm always loses its ship.
"""

import gzip
import hashlib
import json
import os
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_bridge
import torch
from ftlenv import kinds, runner
from test_encode import bundle

from learn import bridge, check2, launcher, ppo
from learn import check2_runner as run
from learn.model import Net

EXP = "c2p"
GIT = "abc123"
WALL = 1_700_000_000.0
PRODUCTION = run.Check2Config.production()


class FakeWaveCollector:
    """Stands in for WholeFightCollector: one wave of complete, untruncated fights per update."""

    def __init__(self, _make_episode, seeds, workers, draws, *, on_episode_done, on_episode_fault=None):
        assert workers == 8 and 800 <= len(seeds) <= 10_000 and callable(on_episode_done) and callable(on_episode_fault)
        self.draws = draws

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def collect(self, _net, budget, gamma, lam):
        assert (budget, gamma, lam) == (8, 1.0, 0.95)
        wins = int(torch.randint(0, budget + 1, (), generator=self.draws))
        return SimpleNamespace(
            completed=budget,
            wins=wins,
            truncated=0,
            unstarted=0,
            sim_frames=budget,
            estimate_a_mse=0.0,
            estimate_b_mse=0.0,
            picks=[0] * (3 * budget),
            no_enemy_ship_frames=0,
        )


def nudge_update(net, _optim, _batch, settings, _draws, *, grader_draws):
    assert grader_draws is None
    assert (settings.rate, settings.separate_va_clip, settings.entropy_pk_detached, settings.micro_chunk) == (
        1e-4,
        True,
        True,
        64,
    )
    with torch.no_grad():
        next(net.parameters()).add_(1e-3)
    return {"steps": 2, "shortened": False, "rolled_back": False}


def small_net(schema, *, priors, width, layers, heads, **kw):
    assert (width, layers, heads, kw) == (128, 4, 4, {"readout": "ship", "two_stage": True})
    return Net(schema, width=16, layers=1, heads=2, priors=priors, **kw)


class Parent(test_bridge.ParentBot):
    name = run.REFERENCE


def census(config, folder):
    folder.mkdir(parents=True)
    conditions = {
        "backend": "vanilla",
        "bot": run.REFERENCE,
        "mode": "fast",
        "cheat": False,
        "salt": 0,
        "difficulty": 2,
        "advanced": True,
        "limits": test_bridge.PARENT_LIMITS,
        "max_game_hours": 3.0,
    }
    seeds = config.parent_seeds
    start = {
        "code": "synthetic",
        "seeds": f"{seeds.start}-{seeds.stop - 1}",
        "git": GIT,
        "started": "t",
        "machine": {"name": "test", "cpu": "test"},
    }
    manifest = {"conditions": conditions, "stated": config.stated, "starts": [start]}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    for seed in seeds:
        path = folder / f"{seed}.jsonl.gz"
        result = runner.play(test_bridge.SavedGame(), Parent(), seed, path, **test_bridge.PARENT_LIMITS)
        assert result["outcome"] == "decision_limit", result
        launcher.append_summary(folder, path)


def episode(spec):
    return bridge.BridgeEpisode(
        spec, bundle(), python_cmd=bridge.local_command(), backend="test_bridge:arm_saved_backend"
    )


def make_experiment(paths):
    return run.Experiment(
        run.Check2Config.production(),
        EXP,
        paths.state,
        paths.runs,
        bundle(),
        git=GIT,
        device="cpu",
        wall_clock=lambda: WALL,
        run_census=census,
        episode_factory=episode,
    )


def read_events(state):
    return [json.loads(line) for line in (state / "events.jsonl").read_text().splitlines()]


def write_events(state, rows):
    """Rewrite events.jsonl and re-anchor report.json, as a forger who controls every file would."""
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (state / "events.jsonl").write_bytes(raw)
    report_path = state / "report.json"
    report = json.loads(report_path.read_text())
    sha = hashlib.sha256(raw).hexdigest()
    report.update(events_sha256=sha, events_lines=len(rows))
    report_path.write_text(json.dumps(report))
    return sha


def strip_reward_version(folder, seed):
    """Turn one reward-v2 fight into a legacy binary-reward record: drop reward_version, reward = int(win)."""

    def legacy(summary):
        out = {k: v for k, v in summary.items() if k != "reward_version"}
        out["reward"] = int(out["win"])
        return out

    path = folder / f"{seed}.jsonl.gz"
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert rows[-1]["summary"]["reward_version"] == 2
    rows[-1] = {"summary": legacy(rows[-1]["summary"])}
    path.write_bytes(gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
    summary_path = kinds.summary_file(folder)
    lines = [json.loads(line) for line in summary_path.read_text().splitlines()]
    lines = [legacy(line) if line["seed"] == seed else line for line in lines]
    summary_path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return run.file_hash(summary_path)


class Snapshot:
    """Copy a directory tree aside and put it back, so each forgery starts from the genuine records."""

    def __init__(self, tmp, *dirs):
        self.pairs = [(d, tmp / f"clean-{i}-{d.name}") for i, d in enumerate(dirs)]
        for live, clean in self.pairs:
            shutil.copytree(live, clean)

    def restore(self):
        for live, clean in self.pairs:
            shutil.rmtree(live)
            shutil.copytree(clean, live)


@pytest.fixture(scope="module")
def production(tmp_path_factory):
    ppo.pin()  # the autouse pin in conftest is per test; this fixture runs before it
    torch.manual_seed(0)
    tmp = tmp_path_factory.mktemp("production")
    paths = SimpleNamespace(state=tmp / "state", runs=tmp / "runs")
    with pytest.MonkeyPatch.context() as mp:
        from ftlenv.bots import BOTS

        mp.setitem(BOTS, Parent.name, Parent)
        mp.setattr(run, "LIMITS", test_bridge.PARENT_LIMITS)
        mp.setenv("PYTHONPATH", os.pathsep.join(map(str, (run.ROOT, run.ROOT / "env", run.ROOT / "tests_train"))))
        mp.setattr(run, "Net", small_net)
        mp.setattr(run, "WholeFightCollector", FakeWaveCollector)
        mp.setattr(check2, "update_paired", nudge_update)
        sampled_specs = []
        real_specs = launcher.make_branch_specs

        def spy_specs(*args, **kwargs):
            specs = real_specs(*args, **kwargs)
            sampled_specs.extend(specs)
            return specs

        mp.setattr(launcher, "make_branch_specs", spy_specs)

        # Pause 1: after pair 1 finishes training (training-pair boundary).
        real_train = run.Experiment.train_arm

        def pause_after_pair1(self, pair):
            real_train(self, pair)
            if pair == 1:
                (self.state / "pause.request").write_text("pause\n")

        mp.setattr(run.Experiment, "train_arm", pause_after_pair1)
        paused1 = make_experiment(paths).run()
        mp.setattr(run.Experiment, "train_arm", real_train)
        assert paused1["status"] == "paused", paused1
        assert (paused1["completed_pairs"], paused1["completed_evals"]) == (2, 0)
        assert paused1["next_unit"] == {"phase": "train", "pair": 2}

        # Resume forgeries at the training-pair boundary, each re-anchored so only the forged fact can refuse it.
        clean = Snapshot(tmp / "p1", paths.state, paths.runs)
        refusals = {}
        rows = read_events(paths.state)
        for label, forge in (
            ("init_sha256 missing", lambda r: {k: v for k, v in r.items() if k != "init_sha256"}),
            ("init_sha256 altered", lambda r: r | {"init_sha256": "0" * 64}),
        ):
            forged = [forge(r) if r["event"] == "training" and r["pair"] == 0 else r for r in rows]
            sha = write_events(paths.state, forged)
            with pytest.raises(run.ResumeRefused) as refused:
                make_experiment(paths).resume(expect_events_sha256=sha)
            refusals[label] = str(refused.value)
            clean.restore()
        weights = paths.state / "weights" / "ppo-ge0-p0.pt"
        weights.write_bytes(weights.read_bytes()[:-7] + b"corrupt")
        with pytest.raises(run.ResumeRefused) as refused:
            make_experiment(paths).resume(expect_events_sha256=paused1["events_sha256"])
        refusals["checkpoint"] = str(refused.value)
        clean.restore()

        # Pause 2: at the sampled-eval boundary between init-sampled (20 folders) and ppo-ge0-sampled.
        real_eval = run.Experiment.evaluate_folder

        def pause_at_trained_arm(self, starts, wholes, arm, pair, branch):
            real_eval(self, starts, wholes, arm, pair, branch)
            if (arm, pair, branch) == ("init-sampled", 9, 1):
                (self.state / "pause.request").write_text("pause\n")

        mp.setattr(run.Experiment, "evaluate_folder", pause_at_trained_arm)
        paused2 = make_experiment(paths).resume(expect_events_sha256=paused1["events_sha256"])
        mp.setattr(run.Experiment, "evaluate_folder", real_eval)
        assert paused2["status"] == "paused", paused2
        assert (paused2["completed_pairs"], paused2["completed_evals"]) == (10, 20)
        assert paused2["next_unit"] == {
            "phase": "eval",
            "index": 20,
            "arm": "ppo-ge0-sampled",
            "pair": 0,
            "branch": 0,
        }

        # Resume forgery at the sampled-eval boundary: a legacy binary-reward summary, with every digest re-made.
        clean = Snapshot(tmp / "p2", paths.state, paths.runs)
        folder = paths.runs / run.eval_name(EXP, "init-sampled", 0, 0)
        summary_sha = strip_reward_version(folder, PRODUCTION.parent_first)
        rows = read_events(paths.state)
        forged = [
            (r | {"summary_sha256": summary_sha})
            if r.get("name_of_run") == folder.name and r["event"] == "eval_folder"
            else r
            for r in rows
        ]
        sha = write_events(paths.state, forged)
        with pytest.raises(run.ResumeRefused) as refused:
            make_experiment(paths).resume(expect_events_sha256=sha)
        refusals["reward_version"] = str(refused.value)
        clean.restore()

        experiment = make_experiment(paths)
        final = experiment.resume(expect_events_sha256=paused2["events_sha256"])
        replay = launcher._load_replay()
        selected = next(e for e in read_events(paths.state) if e["event"] == "selected")
        starts = {int(k): v for k, v in selected["starts"].items()}
        wholes = {s: replay.Parent(experiment.parent / f"{s}.jsonl.gz").whole() for s in starts}
        yield SimpleNamespace(
            tmp=tmp,
            paths=paths,
            experiment=experiment,
            final=final,
            pauses=(paused1, paused2),
            refusals=refusals,
            sampled_specs=sampled_specs,
            starts=starts,
            wholes=wholes,
        )


def judge(production, *, digests=None, state_dir=True):
    exp = production.experiment
    return run.judge_from_disk(
        exp.config,
        exp.runs,
        exp.exp,
        production.starts,
        exp.digests if digests is None else digests,
        wholes=production.wholes,
        state_dir=exp.state if state_dir else None,
    )


def verify(production):
    exp = production.experiment
    return run.verify_state_from_disk(exp.state, exp.config, exp.exp, production.starts, runs_dir=exp.runs)


def test_production_design_is_fixed():
    prod = run.Check2Config.production()
    assert {f: getattr(prod, f) for f in prod.__dataclass_fields__} == run._PRODUCTION_DESIGN
    assert prod.parent_seeds == range(103_001, 103_026)
    assert prod.stated["kind"] == "confirmation" and prod.stated["block"] == [103_001, 104_000]
    assert [prod.learning_seeds(p)[0] for p in (0, 9)] == [10_490_001, 10_580_001]
    assert prod.learning_seeds(9)[-1] == 10_590_000
    assert run.snapshot_updates(prod) == ()
    assert run.arms_for(prod) == ("init-sampled", "ppo-ge0-sampled", "uniform-v2", run.REFERENCE)
    assert run.judged_arms(prod) == run.SAMPLED_ARMS and run.requires_reward_version(prod)
    assert len(list(run.schedule(prod))) == 62
    for text in (
        "readout=ship",
        "two_stage=True",
        "whole_fight_gae=True",
        "wave_fights=8",
        "separate_va_clip=True",
        "entropy_pk_detached=True",
        "micro_chunk=64",
        "rate=0.0001",
        "U=100 updates/pair",
        "intermediate=0, gamma=1.0, surrender_wins=True",
    ):
        assert text in prod.stated["question"] + prod.stated["stop"], text
    assert "ppo-ge0-sampled minus init-sampled win rate > 0.05" in prod.stated["decides"]
    assert "T=1.0" in prod.stated["decides"]
    for text in ("103,001..103,025", "first 20 eligible of 25", "10,490,001 (10,000/pair)", ">5 parent skips"):
        assert text in prod.stated["stop"], text
    for text in ("update 50 of pair 0", ">25% rollback (>25/100)", ">50% first-step shortening (>50/100)"):
        assert text in prod.stated["stop"], text
    assert "48 hours active" in prod.stated["stop"] and run.wall_cap(prod) == 172_800.0

    legacy = {
        "pairs": 9,
        "parents": 19,
        "parent_scan_limit": 24,
        "max_parent_skips": 6,
        "parent_first": 101_001,
        "learning_first": 10_000_001,
        "slice_size": 9_999,
        "workers": 4,
        "decisions": 256,
        "updates": 200,
        "rate": 3e-5,
        "readout": "mean",
        "two_stage": False,
        "whole_fight_gae": False,
        "wave_fights": None,
        "separate_va_clip": False,
        "entropy_pk_detached": False,
        "micro_chunk": None,
    }
    assert set(legacy) | {"mode", "checkpoint_every"} == set(run._PRODUCTION_DESIGN)
    for field, value in (*legacy.items(), ("workers", 8.0), ("two_stage", 1), ("rate", 1), ("wave_fights", 4)):
        with pytest.raises(ValueError, match="production design is fixed"):
            replace(prod, **{field: value})
    with pytest.raises(ValueError, match="production design is fixed"):
        replace(prod, checkpoint_every=25)
    with pytest.raises(ValueError, match="production design is fixed"):
        run.Check2Config(mode="production")
    with pytest.raises(ValueError, match="production design is fixed"):
        run.Check2Config(**(run._PRODUCTION_DESIGN | legacy))
    assert run.Check2Config(**run._PRODUCTION_DESIGN) == prod
    assert replace(prod, rate=0.0001) == prod

    # Dry-run and looking-diagnostic keep their own defaults, arms and serialization.
    dry, diag = run.Check2Config.dry_run(), run.Check2Config.looking_diagnostic()
    for cfg in (dry, diag):
        assert {k: getattr(cfg, k) for k in run.FIVE_PART_DEFAULTS} == run.FIVE_PART_DEFAULTS
        assert cfg.rate == 3e-5 and not run._uses_five_part_options(cfg)
    assert (dry.pairs, dry.updates, dry.parent_first, dry.learning_first) == (1, 2, 1, 101)
    assert (diag.pairs, diag.updates, diag.checkpoint_every, diag.learning_first) == (3, 1000, 100, 10_290_001)
    assert run.arms_for(dry) == run.ARMS and run.arms_for(diag) == run.ALL_ARMS
    assert run.judged_arms(dry) == run.judged_arms(diag) == ("init", "ppo-ge0")
    assert not run.requires_reward_version(dry) and run.requires_reward_version(diag)
    assert "rate" not in run._serialized_config(dry) and len(run._serialized_config(dry)) == 11
    assert "checkpoint_every" not in run._serialized_config(PRODUCTION)
    assert run._serialized_config(PRODUCTION)["rate"] == 1e-4


@pytest.mark.parametrize(
    "flags",
    [
        ("--readout", "mean"),
        ("--readout", "ship"),
        ("--two-stage",),
        ("--whole-fight-gae",),
        ("--wave-fights", "8"),
        ("--separate-va-clip",),
        ("--entropy-pk-detached",),
        ("--micro-chunk", "64"),
        ("--rate", "1e-4"),
        ("--updates", "100"),
        ("--learning-first", "10490001"),
        ("--checkpoint-every", "25"),
        (),
    ],
)
def test_production_cli_refuses_every_design_flag(tmp_path, monkeypatch, flags):
    launched = []

    class Stub:
        def __init__(self, config, *_a, **_kw):
            launched.append(config)

        def run(self, **_kw):
            return {"status": "complete"}

    monkeypatch.setattr(run.subprocess, "check_output", lambda *_a, **kw: "a" * 40 if kw.get("text") else b"")
    monkeypatch.setattr(run, "verify_container_mount", lambda *_a, **_kw: None)
    monkeypatch.setattr(run, "Experiment", Stub)
    argv = [
        "--mode",
        "production",
        "--confirm-production",
        *flags,
        "--experiment",
        "c2-prod",
        "--state-dir",
        str(tmp_path / "state"),
        "--bundle",
        str(tmp_path / "bundle"),
        "--device",
        "cpu",
        "--lock",
        str(tmp_path / "timing.lock"),
    ]
    if flags:
        with pytest.raises(SystemExit) as stopped:
            run.main(argv)
        assert stopped.value.code == 2 and not launched
    else:
        assert run.main(argv) == 0
        assert launched == [run.Check2Config.production()]
    assert not (tmp_path / "timing.lock").exists()


def test_production_end_to_end_passes(production):
    final = production.final
    assert final["status"] == "complete" and final["faults"] == 0, final
    assert final["check2_passed"] is True and final["q1"]["passes"] is True
    assert final["wins"]["init-sampled"] == 0 and final["wins"]["ppo-ge0-sampled"] > 0
    assert set(final["wins"]) == set(run.PRODUCTION_ARMS) and final["pauses"] == 2
    for reason, text in (
        ("init_sha256 missing", "missing training init_sha256"),
        ("init_sha256 altered", "reconstructed step-0 weights differ for pair 0"),
        ("checkpoint", "checkpoint file digest differs"),
        ("reward_version", "missing reward version"),
    ):
        assert text in production.refusals[reason], production.refusals[reason]

    exp = production.experiment
    events = read_events(exp.state)
    trains = [e for e in events if e["event"] == "training"]
    assert len(trains) == 10 and all(e["settings"]["rate"] == 1e-4 for e in trains)
    for e in trains:
        assert (e["readout"], e["two_stage"], e["whole_fight_gae"], e["wave_fights"]) == ("ship", True, True, 8)
        assert {k: e["settings"][k] for k in ("separate_va_clip", "entropy_pk_detached", "micro_chunk")} == {
            "separate_va_clip": True,
            "entropy_pk_detached": True,
            "micro_chunk": 64,
        }
    updates = [e for e in events if e["event"] == "update"]
    assert len(updates) == 1000 and all(e["completed"] == 8 and e["truncated"] == 0 for e in updates)
    assert not any(k.startswith("v_b_") for e in updates for k in e)
    ckpts = [e for e in events if e["event"] == "checkpoint"]
    assert len(ckpts) == 10 and all((c["readout"], c["two_stage"]) == ("ship", True) for c in ckpts)
    assert not any("v_b_summary" in c for c in ckpts)
    assert not any(e["event"] == "checkpoint_snapshot" for e in events)
    assert sorted(p.name for p in (exp.state / "weights").iterdir()) == [f"ppo-ge0-p{p}.pt" for p in range(10)]
    assert events[0]["config"] == run._serialized_config(PRODUCTION)

    evals = [e for e in events if e["event"] == "eval_folder"]
    assert [(e["arm"], e["pair"], e["branch"]) for e in evals] == list(run.schedule(PRODUCTION))
    init_hashes = {e["pair"]: e["init_sha256"] for e in trains}
    trained_hashes = {c["pair"]: c["sha256"] for c in ckpts}
    for e in evals:
        if e["arm"] == "init-sampled":
            assert e["net_sha256"] == init_hashes[e["pair"]]
        elif e["arm"] == "ppo-ge0-sampled":
            assert e["net_sha256"] == trained_hashes[e["pair"]] != init_hashes[e["pair"]]
        if e["arm"] in run.SAMPLED_ARMS:
            assert e["generator_seed"] == run.sampled_eval_seed(e["pair"], e["branch"])
    owned = sorted(p.name for p in exp.runs.iterdir())
    assert len(owned) == 1 + 10 + 62
    assert not any("-eval-init-p" in name or "-eval-ppo-ge0-p" in name for name in owned)

    assert len(production.sampled_specs) == 62 * 20
    assert not any(spec.expose_hidden for spec in production.sampled_specs)
    for arm, pair, branch in run.schedule(PRODUCTION):
        folder = exp.runs / run.eval_name(EXP, arm, pair, branch)
        conditions = json.loads((folder / "manifest.json").read_text())["conditions"]
        assert not conditions.get("expose_hidden")
        if arm in run.SAMPLED_ARMS:
            assert conditions["bot_options"] == {
                "sampling": "multinomial",
                "generator_seed": run.sampled_eval_seed(pair, branch),
            }
        lines = [json.loads(line) for line in kinds.summary_file(folder).read_text().splitlines()]
        assert len(lines) == 20 and all(line["reward_version"] == 2 for line in lines)

    again = judge(production)
    assert again["faults"] == 0 and again["check2_passed"] is True
    assert again["q1"] == final["q1"]
    assert all(not msgs for msgs in verify(production).values())


def test_production_state_forgeries_fault_in_the_right_bucket(production, tmp_path):
    exp = production.experiment
    clean = Snapshot(tmp_path, exp.state)
    rows = read_events(exp.state)

    def judged(forged_rows=None):
        if forged_rows is not None:
            (exp.state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in forged_rows))
        out = judge(production)
        state = verify(production)
        clean.restore()
        assert out["faults"] > 0 and out["check2_passed"] is False and "q1" not in out
        return out["errors"], state

    def first(kind, pair=0, **match):
        return next(
            i
            for i, r in enumerate(rows)
            if r["event"] == kind and r.get("pair") == pair and all(r.get(k) == v for k, v in match.items())
        )

    def edited(index, change=None, drop=()):
        out = [dict(r) for r in rows]
        out[index] = {k: v for k, v in out[index].items() if k not in drop} | (change or {})
        return out

    # a) training event init_sha256 missing or altered: init-side faults, never KeyError('init').
    errors, state = judged(edited(first("training"), drop=("init_sha256",)))
    assert any("training event" in m for m in errors["init-sampled"])
    assert any("missing training init_sha256" in m for m in state["init-sampled"])
    errors, state = judged(edited(first("training"), {"init_sha256": "f" * 64}))
    assert any("net_sha256" in m for m in errors["init-sampled"])
    assert set(state) == {*run.PRODUCTION_ARMS, "unexpected"}

    # b) checkpoint and whole-fight counters: trained-side faults, never KeyError('ppo-ge0').
    weights = exp.state / "weights" / "ppo-ge0-p0.pt"
    weights.write_bytes(weights.read_bytes()[:-7] + b"corrupt")
    errors, _ = judged()
    assert any("checkpoint file digest differs" in m for m in errors["ppo-ge0-sampled"])

    ckpt = torch.load(weights, weights_only=True)
    torch.save({k: v for k, v in ckpt.items() if k not in ("readout", "two_stage")}, weights)
    stripped = edited(first("checkpoint"), {"file_sha256": run.file_hash(weights)}, drop=("readout", "two_stage"))
    errors, _ = judged(stripped)
    assert any("missing readout or two_stage" in m for m in errors["ppo-ge0-sampled"])

    torch.save(ckpt | {"readout": "mean"}, weights)
    errors, _ = judged(edited(first("checkpoint"), {"file_sha256": run.file_hash(weights), "readout": "mean"}))
    assert any("readout differs" in m for m in errors["ppo-ge0-sampled"])

    for change in ({"truncated": 1}, {"completed": 7}, {"completed": 9}, {"cumulative_decisions": 0}):
        errors, _ = judged(edited(first("update", update=5), change))
        assert any("whole-fight update counters" in m for m in errors["ppo-ge0-sampled"]), change

    errors, _ = judged(edited(first("training"), drop=("wave_fights",)))
    assert any("architecture metadata" in m for m in errors["ppo-ge0-sampled"])
    errors, _ = judged(edited(first("training"), {"settings": rows[first("training")]["settings"] | {"rate": 3e-5}}))
    assert any("unexpected settings" in m for m in errors["ppo-ge0-sampled"])
    errors, _ = judged(edited(0, {"config": rows[0]["config"] | {"updates": 200}}))
    assert any("launch event config" in m for m in errors["unexpected"])
    errors, _ = judged([r for i, r in enumerate(rows) if i != first("checkpoint", pair=3)])
    assert any("missing checkpoint event" in m for m in errors["ppo-ge0-sampled"])
    claimed_train = next(i for i, r in enumerate(rows) if r.get("name_of_run") == f"{EXP}-train-p2-ppo-ge0")
    errors, _ = judged([r for i, r in enumerate(rows) if i != claimed_train])
    assert any("missing claimed event" in m for m in errors["ppo-ge0-sampled"])

    assert judge(production)["faults"] == 0


def test_production_eval_forgeries_refused(production, tmp_path):
    exp = production.experiment
    clean = Snapshot(tmp_path, exp.state, exp.runs)
    seed = PRODUCTION.parent_first

    def judged(digests=None, state_dir=True):
        out = judge(production, digests=digests, state_dir=state_dir)
        assert out["faults"] > 0 and out["check2_passed"] is False and "q1" not in out
        return out["errors"]

    # c) a legacy binary-reward summary (no reward_version) in either judged arm is a fault, even off the state
    # or when read_arm_from_disk is called directly with require_reward_version=None.
    for arm in run.SAMPLED_ARMS:
        folder = exp.runs / run.eval_name(EXP, arm, 0, 0)
        strip_reward_version(folder, seed)
        _, direct_errors = run.read_arm_from_disk(
            folder,
            production.starts,
            exp.digests[folder.name],
            PRODUCTION.stated,
            arm,
            0,
            pair=0,
            wholes=production.wholes,
        )
        assert any("missing reward version" in m for m in direct_errors), direct_errors
        errors = judged(state_dir=False)
        assert any("missing reward version" in m for m in errors[arm]), errors[arm]
        clean.restore()

    # c) altered generator_seed or bot_options in a sampled manifest (including float 30000.0 and omitted pair),
    # re-hashed so only the content can refuse it.
    for arm in run.SAMPLED_ARMS:
        folder = exp.runs / run.eval_name(EXP, arm, 0, 0)
        _, no_pair_errors = run.read_arm_from_disk(
            folder,
            production.starts,
            exp.digests[folder.name],
            PRODUCTION.stated,
            arm,
            0,
            wholes=production.wholes,
        )
        assert any("requires pair" in m for m in no_pair_errors), no_pair_errors
        for options in (
            {"sampling": "multinomial", "generator_seed": run.sampled_eval_seed(0, 0) + 1},
            {"sampling": "multinomial", "generator_seed": float(run.sampled_eval_seed(0, 0))},
            {"sampling": "greedy", "generator_seed": run.sampled_eval_seed(0, 0)},
            None,
        ):
            manifest = json.loads((folder / "manifest.json").read_text())
            manifest["conditions"]["bot_options"] = options
            (folder / "manifest.json").write_text(json.dumps(manifest))
            new_digest = launcher.manifest_digest(folder)
            _, direct_errors = run.read_arm_from_disk(
                folder,
                production.starts,
                new_digest,
                PRODUCTION.stated,
                arm,
                0,
                pair=0,
                wholes=production.wholes,
            )
            assert any("sampled" in m and "bot_options" in m for m in direct_errors), (arm, options, direct_errors)
            errors = judged(digests=exp.digests | {folder.name: new_digest}, state_dir=False)
            assert any("sampled" in m and "bot_options" in m for m in errors[arm]), (arm, options, errors[arm])
            clean.restore()

    # c) altered generator_seed on an eval_folder event.
    rows = read_events(exp.state)
    for arm in run.SAMPLED_ARMS:
        forged = [
            (r | {"generator_seed": 0}) if r["event"] == "eval_folder" and r["arm"] == arm and r["pair"] == 0 else r
            for r in rows
        ]
        (exp.state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in forged))
        errors = judged()
        assert any("generator_seed" in m for m in errors[arm])
        clean.restore()

    # d) a stray greedy folder next to the sampled one.
    for greedy, sampled in (("ppo-ge0", "ppo-ge0-sampled"), ("init", "init-sampled")):
        stray = exp.runs / run.eval_name(EXP, greedy, 0, 0)
        shutil.copytree(exp.runs / run.eval_name(EXP, sampled, 0, 0), stray)
        errors = judged()
        assert any("unexpected experiment folder" in m and stray.name in m for m in errors["unexpected"])
        clean.restore()

    # d) unexpected greedy eval_folder and claimed events in the log.
    greedy_name = run.eval_name(EXP, "ppo-ge0", 0, 0)
    template = next(r for r in rows if r["event"] == "eval_folder" and r["arm"] == "ppo-ge0-sampled")
    for extra in (
        template | {"name_of_run": greedy_name, "arm": "ppo-ge0"},
        {"event": "claimed", "name_of_run": greedy_name, "manifest_sha256": "a" * 64},
    ):
        (exp.state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*rows[:-1], extra, rows[-1]]))
        errors = judged()
        assert any(greedy_name in m and "unexpected" in m for m in errors["unexpected"]), errors["unexpected"]
        clean.restore()

    assert judge(production)["faults"] == 0
