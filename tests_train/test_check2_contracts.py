"""Cross-surface config/audit contract tests and host env/runs writability preflight tests for check2_runner."""

import json
import os
import re
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_check2_crash as crash
from test_check2_crash import fresh as fresh
from test_check2_runner import experiment as experiment
from test_lookdiag_cli import _base_cli, _stub_clean_git

from learn import check2_runner as runner

_COMMON_CONFIG_KEYS = {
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
_FIVE_PART_KEYS = set(runner.FIVE_PART_DEFAULTS)


def _canonical_configs():
    return [
        ("production", runner.Check2Config.production()),
        ("dry_run", runner.Check2Config.dry_run()),
        ("looking_default", runner.Check2Config.looking_diagnostic()),
        (
            "looking_five_part",
            runner.Check2Config.looking_diagnostic(
                updates=100,
                checkpoint_every=25,
                learning_first=10_360_001,
                rate=1e-4,
                readout="ship",
                two_stage=True,
                whole_fight_gae=True,
                wave_fights=8,
                separate_va_clip=True,
                entropy_pk_detached=True,
                micro_chunk=64,
            ),
        ),
        (
            "looking_nonfive_custom_ckpt",
            runner.Check2Config.looking_diagnostic(updates=100, checkpoint_every=25),
        ),
    ]


def test_check2_config_fields_exhaustively_accounted_across_modes():
    all_fields = {f.name for f in fields(runner.Check2Config)}
    assert all_fields == _COMMON_CONFIG_KEYS | {"rate", "checkpoint_every"} | _FIVE_PART_KEYS

    expected_keys = {
        "production": _COMMON_CONFIG_KEYS | {"rate"} | _FIVE_PART_KEYS,
        "dry_run": _COMMON_CONFIG_KEYS,
        "looking_default": _COMMON_CONFIG_KEYS | {"rate", "checkpoint_every"},
        "looking_five_part": all_fields,
        "looking_nonfive_custom_ckpt": _COMMON_CONFIG_KEYS | {"rate", "checkpoint_every"},
    }
    for name, cfg in _canonical_configs():
        serialized = runner._serialized_config(cfg)
        assert set(serialized) == expected_keys[name], f"{name}: unexpected serialized keys"
        assert runner._valid_launch_config(serialized, cfg), f"{name}: serialized config rejected"
        if cfg.mode == "dry-run":
            assert cfg.stated is None
        else:
            assert isinstance(cfg.stated, dict)
            for key in ("question", "decides", "direction", "stop", "kind", "block"):
                assert key in cfg.stated, f"{name}: stated missing {key}"


def test_cli_flag_tables_match_config_fields(capsys):
    all_fields = {f.name for f in fields(runner.Check2Config)}
    diagnostic = {"rate", "updates", "learning_first", "checkpoint_every"}
    assert set(runner._LOOKING_DIAGNOSTIC_ONLY_FLAGS) == {("--" + k.replace("_", "-"), k) for k in diagnostic}
    cli_fields = diagnostic | _FIVE_PART_KEYS | {"mode"}
    assert cli_fields <= all_fields
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    options = set(re.findall(r"--[\w-]+", capsys.readouterr().out))
    run_options = {
        "--help",
        "--confirm-production",
        "--resume",
        "--recover-crash",
        "--expect-events-sha256",
        "--experiment",
        "--state-dir",
        "--bundle",
        "--device",
        "--cuda-memory-fraction",
        "--container",
        "--docker-context",
        "--machine",
        "--lock",
    }
    assert options == run_options | {"--" + k.replace("_", "-") for k in cli_fields}


@pytest.mark.parametrize(("name", "cfg"), _canonical_configs())
def test_current_launch_config_rejects_any_single_key_omission_extra_or_type_tamper(name, cfg):
    serialized = runner._serialized_config(cfg)
    current_events = [{"event": "launch", "config": serialized}, {"event": "update", "total_picker_steps": 4}]

    assert runner._valid_launch_config(serialized, cfg, events=current_events), name

    for key in sorted(serialized):
        omitted = {k: v for k, v in serialized.items() if k != key}
        assert not runner._valid_launch_config(omitted, cfg, events=current_events), (
            f"{name}: deleting {key!r} should fail _valid_launch_config"
        )

    assert not runner._valid_launch_config(serialized | {"unexpected_key": 1}, cfg, events=current_events)

    for key, value in serialized.items():
        if type(value) is bool:
            assert not runner._valid_launch_config(serialized | {key: int(value)}, cfg, events=current_events), (
                f"{name}: bool field {key!r} accepted int"
            )
        elif type(value) is int:
            for bogus in (True, False, float(value)):
                assert not runner._valid_launch_config(serialized | {key: bogus}, cfg, events=current_events), (
                    f"{name}: int field {key!r} accepted {bogus!r}"
                )
        elif key == "rate":
            for bad_rate in (True, False, float("nan"), float("inf"), float("-inf"), 10**400, "1e-4", None):
                assert not runner._valid_launch_config(serialized | {"rate": bad_rate}, cfg, events=current_events), (
                    f"{name}: rate accepted invalid value {bad_rate!r}"
                )


def test_frozen_legacy_launch_configs_stay_strictly_scoped():
    # Pre-u1000 legacy looking-diagnostic log (26ee6d4): omitted checkpoint_every, no snapshots, no PR-#46 keys.
    legacy_diag_cfg = runner.Check2Config.looking_diagnostic(pairs=1, updates=2)
    legacy_diag_actual = {
        k: v for k, v in runner._serialized_config(legacy_diag_cfg).items() if k != "checkpoint_every"
    }
    legacy_events = [
        {"event": "launch", "config": legacy_diag_actual},
        {"event": "training", "pair": 0, "arm": "ppo-ge0", "settings": {"rate": 3e-5}},
        {"event": "update", "pair": 0, "arm": "ppo-ge0", "update": 1, "completed": 1},
    ]
    assert runner._valid_launch_config(legacy_diag_actual, legacy_diag_cfg, events=legacy_events)
    for key in sorted(legacy_diag_actual):
        smaller = {k: v for k, v in legacy_diag_actual.items() if k != key}
        assert not runner._valid_launch_config(smaller, legacy_diag_cfg, events=legacy_events)
    for marker in (
        {"event": "checkpoint_snapshot", "pair": 0, "update": 1},
        {"event": "update", "step1_ratio_min": 1.0},
        {"event": "training", "readout": "mean"},
    ):
        assert not runner._valid_launch_config(legacy_diag_actual, legacy_diag_cfg, events=[*legacy_events, marker])

    # Pre-f7af4c2 legacy dry-run log: serialized default rate (3e-5) only.
    dry_cfg = runner.Check2Config.dry_run(updates=1)
    dry_legacy_actual = runner._serialized_config(dry_cfg) | {"rate": 3e-5}
    stats = {
        "v_b_mean": 0.0,
        "v_b_std": 0.0,
        "v_b_min": 0.0,
        "v_b_max": 0.0,
        "v_b_abs_mean": 0.0,
        "v_b_frac_calibrated": 1.0,
    }
    estimates = {"init": stats, "trained": stats}
    dry_events = [
        {"event": "launch", "config": dry_legacy_actual},
        {"event": "update", **stats},
        {
            "event": "checkpoint",
            "v_b_summary": {"update_1": estimates, "update_last": estimates | {"update": dry_cfg.updates}},
        },
    ]
    assert runner._valid_launch_config(dry_legacy_actual, dry_cfg, events=dry_events)
    assert not runner._valid_launch_config(dry_legacy_actual, dry_cfg, events=dry_events[:1])
    for marker in (
        {"event": "update", "completed": 1},
        {"event": "update", **stats, "v_b_std": -1},
        {"event": "update", **stats, "v_b_std": 10**400},
        {"event": "checkpoint"},
        {"event": "checkpoint", "v_b_summary": "garbage"},
        {"event": "checkpoint", "v_b_summary": {"update_1": estimates, "update_last": estimates | {"update": True}}},
        {"event": "checkpoint_snapshot"},
        {"event": "crash_recovered"},
    ):
        assert not runner._valid_launch_config(dry_legacy_actual, dry_cfg, events=[*dry_events, marker]), marker
    for rate in (1e-4, True):
        assert not runner._valid_launch_config(dry_legacy_actual | {"rate": rate}, dry_cfg, events=dry_events)
    for key in sorted(runner._serialized_config(dry_cfg)):
        smaller = {k: v for k, v in dry_legacy_actual.items() if k != key}
        assert not runner._valid_launch_config(smaller, dry_cfg, events=dry_events)


@pytest.mark.parametrize("cfg", [runner.Check2Config.looking_diagnostic(updates=2), runner.Check2Config.dry_run()])
@pytest.mark.parametrize("events", [42, [], [{"event": "launch"}], ["not-a-dict", None], [{"event": "update"}, None]])
def test_legacy_config_rejects_malformed_or_missing_updates(cfg, events):
    actual = runner._serialized_config(cfg)
    if cfg.mode == "dry-run":
        actual["rate"] = 3e-5
    else:
        del actual["checkpoint_every"]
    assert runner._valid_launch_config(actual, cfg)
    assert not runner._valid_launch_config(actual, cfg, events=events)


@pytest.mark.parametrize("forge_v_b", [False, True])
def test_completed_dry_run_rejects_injected_legacy_rate(fresh, forge_v_b):
    exp = fresh()
    report = exp.run()
    assert (report["status"], report["faults"]) == ("complete", 0), report
    assert crash.judge(exp)["faults"] == 0
    journal = exp.state / "events.jsonl"
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    events[0]["config"]["rate"] = 3e-5
    if forge_v_b:
        for ev in events:
            if ev["event"] == "update":
                ev.update(dict.fromkeys(runner.V_B_KEYS, "garbage"))
            elif ev["event"] == "checkpoint":
                ev["v_b_summary"] = "garbage"
    crash.write_event_history(exp, events)
    crash.assert_disk_fault(exp, "launch event config disagrees")
    assert not runner._valid_launch_config(events[0]["config"], exp.config, events=events)


def test_verify_state_from_disk_rejects_omitted_checkpoint_every_with_current_markers(tmp_path):
    cfg = runner.Check2Config.looking_diagnostic(pairs=1, updates=2)
    omitted_cfg = {k: v for k, v in runner._serialized_config(cfg).items() if k != "checkpoint_every"}
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    events = [
        {"event": "launch", "exp": "diag", "config": omitted_cfg, "git": "a" * 40, "device": "cpu"},
        {"event": "update", "pair": 0, "arm": "ppo-ge0", "update": 1, "total_picker_steps": 4},
        {"event": "finished", "status": "complete", "stop_reason": None, "faults": 0},
    ]
    (state_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    errors = runner.verify_state_from_disk(state_dir, cfg, "diag", {1: 1})
    assert any("launch event config disagrees" in msg for msg in errors["unexpected"]), errors


def test_verify_runs_dir_writable_checks_existing_missing_and_unwritable(tmp_path, monkeypatch):
    runs_dir = tmp_path / "env/runs"
    runs_dir.parent.mkdir(parents=True)

    # Missing dir is accepted when parent is writable and require_exists=False, rejected when require_exists=True.
    runner.verify_runs_dir_writable(runs_dir)
    assert not runs_dir.exists()
    with pytest.raises(ValueError, match="does not exist"):
        runner.verify_runs_dir_writable(runs_dir, require_exists=True)

    # Missing parent is rejected.
    with pytest.raises(ValueError, match="parent directory"):
        runner.verify_runs_dir_writable(tmp_path / "no-such-parent/runs")

    # Non-directory file or broken symlink at runs_dir is rejected.
    file_runs = tmp_path / "env/not-a-dir"
    file_runs.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        runner.verify_runs_dir_writable(file_runs)
    broken_link = tmp_path / "env/broken-runs"
    broken_link.symlink_to(tmp_path / "env/missing-target")
    with pytest.raises(ValueError, match="not a directory"):
        runner.verify_runs_dir_writable(broken_link)

    # Writable existing dir passes and leaves zero probe files behind.
    runs_dir.mkdir()
    runner.verify_runs_dir_writable(runs_dir, require_exists=True)
    assert list(runs_dir.iterdir()) == []

    # Simulated PermissionError on NamedTemporaryFile fails fast cleanly.
    def deny(*_args, **_kwargs):
        raise PermissionError("Permission denied")

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", deny)
        with pytest.raises(ValueError, match="not readable by current user"):
            runner.verify_runs_dir_writable(runs_dir)

    monkeypatch.setattr(runner, "NamedTemporaryFile", deny)
    with pytest.raises(ValueError, match="not writable by current user"):
        runner.verify_runs_dir_writable(runs_dir)
    monkeypatch.undo()

    # Real filesystem read-only mode test when not running as root (reproduces c2-prod4 root:root env/runs).
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        runs_dir.chmod(0o555)
        try:
            with pytest.raises(ValueError, match="not writable by current user"):
                runner.verify_runs_dir_writable(runs_dir)
        finally:
            runs_dir.chmod(0o755)


def test_cli_main_refuses_unwritable_runs_dir_before_lock_or_experiment(tmp_path, monkeypatch, capsys):
    env_dir = tmp_path / "env"
    runs_dir = env_dir / "runs"
    runs_dir.mkdir(parents=True)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    _stub_clean_git(monkeypatch)
    monkeypatch.setattr(runner, "verify_container_mount", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        runner,
        "NamedTemporaryFile",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("root-owned env/runs")),
    )
    monkeypatch.setattr(
        runner,
        "Experiment",
        lambda *_a, **_kw: pytest.fail("Experiment must not be constructed when env/runs is unwritable"),
    )
    with pytest.raises(SystemExit) as exc:
        runner.main(_base_cli(tmp_path, "dry-run"))
    assert exc.value.code == 2
    assert "not writable by current user" in capsys.readouterr().err
    assert not (tmp_path / "timing.lock").exists()
    assert not (tmp_path / "state").exists()


def test_experiment_run_creates_host_runs_dir_before_census_and_halts_if_unwritable(tmp_path, monkeypatch):
    cfg = runner.Check2Config.dry_run()
    bundle = SimpleNamespace(bundle_id="b" * 64, capacity=64)
    schema = SimpleNamespace(digest=lambda: "s" * 64)
    monkeypatch.setattr(runner.ppo, "pinned", lambda _dev: True)
    monkeypatch.setattr(runner.encode, "schema", lambda *_a, **_kw: schema)

    # Case 1: missing env/runs is created by host BEFORE run_census executes (prevents container root:root creation).
    runs_dir = tmp_path / "case1/env/runs"
    runs_dir.parent.mkdir(parents=True)
    observed = {}

    def fake_census(_cfg, folder):
        observed["existed_before_census"] = runs_dir.is_dir()
        observed["parent_folder"] = folder
        raise RuntimeError("stop-after-census-check")

    exp = runner.Experiment(
        cfg,
        "host-owns-runs",
        tmp_path / "case1/state",
        runs_dir,
        bundle,
        git="a" * 40,
        device="cpu",
        run_census=fake_census,
    )
    res = exp.run()
    assert observed["existed_before_census"] is True
    assert observed["parent_folder"] == runs_dir / "host-owns-runs-parents"
    assert res["status"] == "halted" and res["stop_reason"] == "RuntimeError"

    # Case 2: unwritable runs_dir halts BEFORE run_census is ever invoked.
    runs_ro = tmp_path / "case2/env/runs"
    runs_ro.mkdir(parents=True)
    census_called = False

    def fail_if_called(*_a, **_kw):
        nonlocal census_called
        census_called = True

    monkeypatch.setattr(
        runner,
        "NamedTemporaryFile",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("root-owned env/runs")),
    )
    exp_ro = runner.Experiment(
        cfg,
        "ro-halts-before-census",
        tmp_path / "case2/state",
        runs_ro,
        bundle,
        git="a" * 40,
        device="cpu",
        run_census=fail_if_called,
    )
    res_ro = exp_ro.run()
    assert census_called is False
    assert res_ro["status"] == "halted" and res_ro["faults"] == 1
    assert "not writable by current user" in res_ro.get("detail", "")
    assert Path(tmp_path / "case2/state/report.json").is_file()


@pytest.mark.parametrize("entry", ["cli", "experiment"])
@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("dangling", "not a directory"),
        ("loop", "not a directory"),
        ("file", "not a directory"),
        (0o333, "not readable"),
        (0o555, "not writable"),
        ("valid-link", None),
    ],
)
def test_runs_dir_at_entry_points(tmp_path, monkeypatch, capsys, entry, kind, error):
    runs = tmp_path / "env/runs"
    runs.parent.mkdir()
    target = tmp_path / "target"
    if kind == "valid-link":
        target.mkdir()
        runs.symlink_to(target)
    elif kind == "dangling":
        runs.symlink_to(target)
    elif kind == "loop":
        runs.symlink_to(runs.name)
    elif kind == "file":
        runs.touch()
    else:
        if os.geteuid() == 0:
            pytest.skip("root bypasses directory permissions")
        runs.mkdir()
        runs.chmod(kind)

    def census(_config, folder, **_kwargs):
        if error is not None:
            pytest.fail("census reached with an unusable runs directory")
        assert folder.parent.samefile(target)
        raise RuntimeError("reached census")

    state = tmp_path / "state"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    _stub_clean_git(monkeypatch)
    monkeypatch.setattr(runner, "verify_container_mount", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner.priors, "load_bundle", lambda *_: None)
    monkeypatch.setattr(runner.encode, "schema", lambda *_a, **_kw: None)
    monkeypatch.setattr(runner, "census", census)
    try:
        if entry == "cli":
            args = _base_cli(tmp_path, "dry-run")
            if error is None:
                assert runner.main(args) == 1
                assert json.loads((state / "report.json").read_bytes())["detail"] == "reached census"
            else:
                monkeypatch.setattr(runner, "TimingLock", lambda *_a, **_kw: pytest.fail("lock reached"))
                with pytest.raises(SystemExit) as exc:
                    runner.main(args)
                assert exc.value.code == 2
                assert error in capsys.readouterr().err
                assert not state.exists()
        else:
            try:
                exp = runner.Experiment(
                    runner.Check2Config.dry_run(), "check", state, runs, None, git="abc", run_census=census
                )
            except ValueError as exc:
                assert error and error in str(exc)
            else:
                report = exp.run()
                assert (report["status"], report["faults"]) == ("halted", 1)
                assert (error or "reached census") in report["detail"]
        if kind == "dangling":
            assert not target.exists()
    finally:
        if isinstance(kind, int):
            runs.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
@pytest.mark.parametrize(("mode", "error"), [(0o555, "not writable"), (0o333, "not readable")])
def test_direct_crash_recovery_refuses_before_moving_records(fresh, tmp_path, mode, error):
    exp = fresh()
    crash.interrupt(exp, lambda event, _: event == "update")
    anchor = crash.digest(exp)
    retry = fresh()
    before = crash.files(tmp_path)
    exp.runs.chmod(mode)
    try:
        with pytest.raises(runner.ResumeRefused, match=error):
            retry.recover_crash(expect_events_sha256=anchor)
    finally:
        exp.runs.chmod(0o755)
    assert crash.files(tmp_path) == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
@pytest.mark.parametrize(("mode", "error"), [(0o555, "not writable"), (0o333, "not readable")])
def test_direct_resume_refuses_before_changing_paused_records(fresh, tmp_path, mode, error):
    exp = fresh()
    exp.state.mkdir(parents=True, exist_ok=True)
    (exp.state / "pause.request").touch()
    paused = exp.run()
    assert paused["status"] == "paused", paused
    retry = fresh()
    before = crash.files(tmp_path)
    exp.runs.chmod(mode)
    try:
        with pytest.raises(runner.ResumeRefused, match=error):
            retry.resume(expect_events_sha256=paused["events_sha256"])
    finally:
        exp.runs.chmod(0o755)
    assert crash.files(tmp_path) == before
