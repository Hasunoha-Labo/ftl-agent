"""Focused regression tests for looking-diagnostic CLI budget flags, truthful stated, and LATER-8."""

import json

import pytest
from ftlenv import kinds
from ftlenv import runner as game_runner

from learn import check2_runner as runner


def _stub_clean_git(monkeypatch):
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *_a, **kw: "a" * 40 if kw.get("text") else b"")


def _base_cli(tmp_path, mode, *extra):
    return [
        "--mode",
        mode,
        *extra,
        "--experiment",
        "lookdiag5",
        "--state-dir",
        str(tmp_path / "state"),
        "--bundle",
        str(tmp_path / "bundle"),
        "--lock",
        str(tmp_path / "timing.lock"),
        "--device",
        "cpu",
    ]


def test_cli_accepts_lookdiag5_budget_and_five_part_flags(tmp_path, monkeypatch):
    _stub_clean_git(monkeypatch)
    monkeypatch.setattr(runner, "verify_container_mount", lambda *_a, **_kw: None)
    captured = {}

    class _FakeExperiment:
        def __init__(self, config, *_a, **_kw):
            captured["config"] = config

        def run(self, **_kw):
            captured["called"] = "run"
            return {"status": "complete"}

        def resume(self, *, expect_events_sha256=None, **_kw):
            captured["called"] = ("resume", expect_events_sha256)
            return {"status": "complete"}

    monkeypatch.setattr(runner, "Experiment", _FakeExperiment)
    flags = (
        "--updates",
        "100",
        "--checkpoint-every",
        "25",
        "--learning-first",
        "10360001",
        "--rate",
        "0.0001",
        "--readout",
        "ship",
        "--two-stage",
        "--whole-fight-gae",
        "--wave-fights",
        "8",
        "--separate-va-clip",
        "--entropy-pk-detached",
        "--micro-chunk",
        "64",
    )
    rc = runner.main(_base_cli(tmp_path, "looking-diagnostic", *flags))
    assert rc == 0 and captured["called"] == "run"
    cfg = captured["config"]
    assert cfg.mode == "looking-diagnostic"
    assert (cfg.pairs, cfg.workers, cfg.updates, cfg.checkpoint_every, cfg.learning_first, cfg.rate) == (
        3,
        8,
        100,
        25,
        10_360_001,
        1e-4,
    )
    assert (
        cfg.readout,
        cfg.two_stage,
        cfg.whole_fight_gae,
        cfg.wave_fights,
        cfg.separate_va_clip,
        cfg.entropy_pk_detached,
        cfg.micro_chunk,
    ) == ("ship", True, True, 8, True, True, 64)
    assert runner.snapshot_updates(cfg) == (25, 50, 75)
    assert cfg.learning_seeds(0) == range(10_360_001, 10_370_001)
    assert cfg.learning_seeds(2) == range(10_380_001, 10_390_001)
    assert not (tmp_path / "timing.lock").exists()

    # --resume preserves the exact overridden config.
    anchor = "f" * 64
    rc_res = runner.main(
        _base_cli(tmp_path, "looking-diagnostic", "--resume", "--expect-events-sha256", anchor, *flags)
    )
    assert rc_res == 0 and captured["called"] == ("resume", anchor)
    assert captured["config"] == cfg


@pytest.mark.parametrize("mode", ("production", "dry-run"))
@pytest.mark.parametrize(
    ("flag", "value"),
    (
        ("--updates", "100"),
        ("--learning-first", "10360001"),
        ("--checkpoint-every", "25"),
    ),
)
def test_cli_rejects_budget_flags_outside_looking_diagnostic(tmp_path, monkeypatch, mode, flag, value):
    _stub_clean_git(monkeypatch)
    extra = ("--confirm-production", flag, value) if mode == "production" else (flag, value)
    with pytest.raises(SystemExit, match="2"):
        runner.main(_base_cli(tmp_path, mode, *extra))
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "timing.lock").exists()


@pytest.mark.parametrize(
    "bad_args",
    (
        ("--updates", "0"),
        ("--checkpoint-every", "0"),
        ("--learning-first", "10290000"),
        ("--learning-first", "500"),
        ("--whole-fight-gae", "--wave-fights", "20", "--updates", "600"),
    ),
)
def test_cli_rejects_invalid_budget_values_before_touching_disk(tmp_path, monkeypatch, bad_args):
    _stub_clean_git(monkeypatch)
    monkeypatch.setattr(runner, "verify_container_mount", lambda *_a, **_kw: pytest.fail("should fail earlier"))
    with pytest.raises(SystemExit, match="2"):
        runner.main(_base_cli(tmp_path, "looking-diagnostic", *bad_args))
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "timing.lock").exists()


def test_stated_truthfulness_for_default_overridden_and_short_looking_diagnostic(tmp_path):
    # Exact default looking-diagnostic stays bit-identical to legacy constant.
    default_cfg = runner.Check2Config.looking_diagnostic()
    assert default_cfg.stated == runner.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION | {
        "kind": "looking",
        "block": None,
    }
    assert runner._stated_requires_reward_version(default_cfg.stated)

    # lookdiag5 full 5-part config records exact overrides, rate, and omits D=512.
    ld5 = runner.Check2Config.looking_diagnostic(
        updates=100,
        checkpoint_every=25,
        learning_first=10_360_001,
        rate=3e-5,
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=8,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
    )
    ld5_text = " ".join(v for v in ld5.stated.values() if isinstance(v, str))
    assert "D=512" not in ld5_text
    assert "U=100" in ld5_text
    assert "10,360,001" in ld5_text
    assert "checkpoint_every=25" in ld5_text
    assert "rate=3e-05" in ld5_text
    assert "wave_fights=8" in ld5_text
    assert "no finish by update 50 of pair 0" in ld5.stated["stop"]
    assert runner._stated_requires_reward_version(ld5.stated)

    # Non-5-part override of updates / learning_first / checkpoint_every / rate also emits truthful stated.
    for overrides, needle in (
        ({"updates": 40}, "U=40"),
        ({"learning_first": 10_360_001}, "10,360,001"),
        ({"checkpoint_every": 50}, "checkpoint_every=50"),
        ({"rate": 1e-4}, "rate=0.0001"),
    ):
        cfg = runner.Check2Config.looking_diagnostic(**overrides)
        assert cfg.stated != default_cfg.stated
        joined = " ".join(v for v in cfg.stated.values() if isinstance(v, str))
        assert needle in joined
        assert runner._stated_requires_reward_version(cfg.stated)
        if cfg.updates < 50:
            assert "update 50" not in cfg.stated["stop"]

    # read_arm_from_disk enforces reward_version == 2 on lookdiag5.stated.
    folder = tmp_path / "eval"
    folder.mkdir()
    whole = "a" * 64
    mark = {"seed": 71, "index": 0, "at": 2, "whole": whole, "kind": kinds.MIXED, "mix": "k"}
    fixture = {"branch": mark}
    manifest = {
        "stated": ld5.stated,
        "conditions": {
            "backend": "vanilla",
            "mode": "fast",
            "cheat": False,
            "bot": "init",
            "difficulty": 2,
            "advanced": True,
            "salt": 0,
            "max_game_hours": 3.0,
            "limits": runner.LIMITS,
            "expose_hidden": False,
            "surrender_wins": True,
            "parent": {"kind": "branch", "marks": {"71": mark}},
        },
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    digest = runner.launcher.manifest_digest(folder)
    summary = {
        "seed": 71,
        "bot": "init",
        "manifest_sha256": digest,
        "outcome": "destroyed",
        "decisions": 5,
        "win": True,
        "reward": 1,
        "fixture": fixture,
    }
    rec = folder / "71.jsonl.gz"
    with game_runner.open_record(rec, fixture) as log:
        log.write(json.dumps({"raw": {"seed": 71}, "n": 0}) + "\n")
        log.write(json.dumps({"summary": summary}) + "\n")
    runner.launcher.append_summary(folder, rec)
    wins, errs = runner.read_arm_from_disk(folder, {71: 2}, digest, ld5.stated, "init", 0, pair=0, wholes={71: whole})
    assert wins.tolist() == [0] and len(errs) == 1 and "missing reward version" in errs[0]


def test_verify_and_judge_roundtrip_custom_budget_and_later_8_overflow(tmp_path):
    cfg = runner.Check2Config.looking_diagnostic(
        pairs=1,
        parents=1,
        parent_scan_limit=1,
        updates=100,
        checkpoint_every=25,
        learning_first=10_360_001,
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=8,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
    )
    good_launch = runner._serialized_config(cfg)
    good_settings = runner._serialized_settings(cfg)
    assert runner._valid_launch_config(good_launch, cfg)
    assert runner._valid_training_settings(good_settings, cfg)

    state = tmp_path / "state"
    state.mkdir()

    def _write_events(launch_cfg, train_settings):
        rows = [
            {"event": "launch", "exp": "ld5", "config": launch_cfg},
            {"event": "selected", "parent_manifest_sha256": "b" * 64, "bundle_id": "x", "schema_digest": "y"},
            {
                "event": "training",
                "pair": 0,
                "arm": "ppo-ge0",
                "init_sha256": "c" * 64,
                "settings": train_settings,
                "readout": "ship",
                "two_stage": True,
                "whole_fight_gae": True,
                "wave_fights": 8,
            },
        ]
        (state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # Matching custom updates / checkpoint_every / learning_first passes launch & settings verification.
    _write_events(good_launch, good_settings)
    errs_ok = runner.verify_state_from_disk(state, cfg, "ld5", {"1": 0})
    assert not any("launch event config" in m for m in errs_ok["unexpected"])
    assert not any("unexpected settings" in m for m in errs_ok["ppo-ge0"])

    # Tampered updates / checkpoint_every / learning_first rejected by verify_state_from_disk and judge_from_disk.
    for patch in ({"updates": 99}, {"checkpoint_every": 50}, {"learning_first": 10_290_001}):
        _write_events(good_launch | patch, good_settings)
        errs = runner.verify_state_from_disk(state, cfg, "ld5", {"1": 0})
        assert any("launch event config" in m for m in errs["unexpected"]), patch
        judged = runner.judge_from_disk(cfg, tmp_path / "runs", "ld5", {"1": 0}, {}, state_dir=state)
        assert judged["faults"] >= 1
        assert any("launch event config" in m for m in judged["errors"]["unexpected"]), patch

    # LATER-8: huge integer rate=10**400 yields clean audit error without OverflowError.
    huge = 10**400
    assert not runner._valid_launch_config(good_launch | {"rate": huge}, cfg)
    assert not runner._valid_training_settings(good_settings | {"rate": huge}, cfg)
    _write_events(good_launch | {"rate": huge}, good_settings | {"rate": huge})
    errs_huge = runner.verify_state_from_disk(state, cfg, "ld5", {"1": 0})
    assert any("launch event config" in m for m in errs_huge["unexpected"])
    assert any("unexpected settings" in m for m in errs_huge["ppo-ge0"])

    # Bonus LATER: Check2Config(rate=10**400) raises ValueError instead of OverflowError.
    with pytest.raises(ValueError, match="rate must be a positive finite number"):
        runner.Check2Config.looking_diagnostic(rate=huge)


def test_k3_1_omitted_checkpoint_every_restricted_to_genuine_pre_u1000_logs(tmp_path):
    v_b = {
        "v_b_mean": 0.0,
        "v_b_std": 0.1,
        "v_b_min": -0.2,
        "v_b_max": 0.2,
        "v_b_abs_mean": 0.05,
        "v_b_frac_calibrated": 1.0,
    }
    base_update = {
        "event": "update",
        "pair": 0,
        "arm": "ppo-ge0",
        "completed": 1,
        "rolled_back": False,
        "first_step_shortened": False,
        **v_b,
    }

    def _check(subdir, cfg, launch_cfg, extra_events):
        state = tmp_path / subdir
        state.mkdir()
        rows = [
            {"event": "launch", "exp": "e", "config": launch_cfg},
            {"event": "selected", "parent_manifest_sha256": "b" * 64, "bundle_id": "x", "schema_digest": "y"},
            {
                "event": "training",
                "pair": 0,
                "arm": "ppo-ge0",
                "init_sha256": "c" * 64,
                "settings": runner._serialized_settings(cfg),
            },
            *extra_events,
        ]
        (state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        v_errs = runner.verify_state_from_disk(state, cfg, "e", {"1": 0})
        j_res = runner.judge_from_disk(cfg, tmp_path / f"{subdir}-runs", "e", {"1": 0}, {}, state_dir=state)
        return v_errs, j_res

    # (a) Genuine 26ee6d4-style log (updates=2, default checkpoint_every=100, no snapshots/PR-#46 keys) passes.
    cfg_leg = runner.Check2Config.looking_diagnostic(pairs=1, parents=1, parent_scan_limit=1, updates=2)
    omitted_leg = {k: v for k, v in runner._serialized_config(cfg_leg).items() if k != "checkpoint_every"}
    v_ok, j_ok = _check("legacy", cfg_leg, omitted_leg, [base_update | {"update": 1}, base_update | {"update": 2}])
    assert not any("launch event config" in m for m in v_ok["unexpected"])
    assert not any("launch event config" in m for m in j_ok["errors"]["unexpected"])

    # (b1) Current run with overridden checkpoint_every (updates=3, checkpoint_every=2): omitting fails.
    cfg_ov = runner.Check2Config.looking_diagnostic(
        pairs=1, parents=1, parent_scan_limit=1, updates=3, checkpoint_every=2
    )
    omitted_ov = {k: v for k, v in runner._serialized_config(cfg_ov).items() if k != "checkpoint_every"}
    assert not runner._valid_launch_config(omitted_ov, cfg_ov)
    v_ov, j_ov = _check("ov", cfg_ov, omitted_ov, [base_update | {"update": i} for i in (1, 2, 3)])
    assert any("launch event config" in m for m in v_ov["unexpected"])
    assert any("launch event config" in m for m in j_ov["errors"]["unexpected"])

    # (b2) Current df92788 run with updates=2, checkpoint_every=100 (emits PR-#46 update keys): omitting fails.
    for marker in ({"total_picker_steps": 4}, {"step1_ratio_min": 1.0}, {"h_kind": 0.5}):
        tag = next(iter(marker))
        v_cur, j_cur = _check(
            f"cur-{tag}",
            cfg_leg,
            omitted_leg,
            [base_update | {"update": 1, **marker}, base_update | {"update": 2, **marker}],
        )
        assert any("launch event config" in m for m in v_cur["unexpected"]), tag
        assert any("launch event config" in m for m in j_cur["errors"]["unexpected"]), tag


@pytest.mark.parametrize("use_five_part", (False, True))
def test_k3_2_decides_diagnostics_match_emitted_update_events(tmp_path, monkeypatch, use_five_part):
    import torch
    from test_priors import objects

    from learn import encode, layout, model, ppo, priors

    ppo.pin()
    bundle = priors.build_from_objects(objects(), capacity=16, ae=True)
    schema = encode.schema(bundle, hidden=runner.HIDDEN_WIDTH)
    monkeypatch.setattr(
        runner,
        "Net",
        lambda sc, *, priors, readout="mean", two_stage=False, **_kw: model.Net(
            sc, width=16, layers=1, heads=2, priors=priors, readout=readout, two_stage=two_stage
        ),
    )
    monkeypatch.setattr(runner.launcher, "append_summary", lambda *_a, **_kw: {"win": True, "outcome": "destroyed"})

    b = layout.Builder(schema, situation=0)
    g = b.record("global")
    ps = b.record("player_ship", name=1, owner=g)
    b.record("enemy_ship", name=2, owner=g)
    b.candidate("advance_short")
    b.candidate("move", first=ps)
    b.hide([0.25] * runner.HIDDEN_WIDTH)
    frame = b.frame()

    class _Ep:
        def __init__(self, spec):
            self.spec = spec

        def reset(self):
            return frame, {}

        def step(self, _pick):
            return None, 1.0, {"sim_frames": 5, "win": True, "reason": "destroyed"}

        def close(self):
            pass

    extra = {"readout": "ship", "two_stage": True, "whole_fight_gae": True, "wave_fights": 2} if use_five_part else {}
    cfg = runner.Check2Config.looking_diagnostic(
        pairs=1,
        parents=1,
        parent_scan_limit=1,
        workers=2,
        decisions=4,
        updates=3,
        checkpoint_every=2,
        **extra,
    )
    decides = cfg.stated["decides"]
    assert "1 snapshot: u2" in decides

    state = tmp_path / f"state-{use_five_part}"
    runs = tmp_path / f"runs-{use_five_part}"
    (state / "weights").mkdir(parents=True)
    runs.mkdir()
    exp = runner.Experiment(
        cfg, f"k32-{int(use_five_part)}", state, runs, bundle, git="a" * 40, device=torch.device("cpu")
    )
    exp.started = exp.clock()
    exp.code = "c"
    exp.machine = "m"
    exp.schema = schema
    exp.episode = _Ep
    exp.train_arm(0)

    events = [json.loads(line) for line in (state / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    updates = [ev for ev in events if ev["event"] == "update"]
    assert len(updates) == 3
    for ev in updates:
        assert "h_kind" in ev and "h_within" in ev
        assert "clip_pol_bb_steps" in ev and "clip_v_a_head_steps" in ev and "clip_combined_picker_steps" in ev
        if use_five_part:
            assert "n_frames_no_enemy_ship" in ev
        else:
            assert "n_frames_no_enemy_ship" not in ev

    assert ("n_frames_no_enemy_ship" in decides) is use_five_part
    assert "h_kind/h_within" in decides and "separate clip counts" in decides

    # Also verify no-snapshot wording when checkpoint_every >= updates.
    no_snap_cfg = runner.Check2Config.looking_diagnostic(updates=40, checkpoint_every=100)
    assert "no intermediate snapshots (checkpoint_every=100 >= U=40)" in no_snap_cfg.stated["decides"]
