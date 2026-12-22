"""Fixed-frame policy replay on synthetic mixed records and real checkpoint files."""

import ast
import gzip
import json
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ftlenv import candidates, kinds, visible
from test_bridge import state
from test_encode import bundle

from learn import check2_runner as runner
from learn import encode, model, priors
from learn import replay_dlogp as replay
from learn.fight import HIDDEN_WIDTH


def test_top_action_uses_scores_even_when_log_probabilities_round_to_a_tie():
    net = SimpleNamespace(scores=lambda _seen: torch.tensor([[0.0, 1e-18, 1.0]]))
    logs, top = replay.score_policy(net, SimpleNamespace(offered=torch.tensor([[True, True, False]])))
    assert logs[0, 0] == logs[0, 1] and top == [1]


def test_exact_forward_kl():
    p, q = [torch.tensor([[*row, 0.0]], dtype=torch.float64).log() for row in ([0.8, 0.2], [0.5, 0.5])]
    offered = torch.tensor([[True, True, False]])
    expected = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    assert replay.kl_divergence(p, q, offered).item() == pytest.approx(expected, abs=1e-15)
    assert replay.kl_divergence(q, p, offered).item() != pytest.approx(expected)
    assert replay.kl_divergence(p, p, offered).item() == 0


@pytest.mark.parametrize(
    ("ys", "rho"),
    [
        ([2, 3, 4, 5], 1.0),
        ([5, 4, 3, 2], -1.0),
        ([1, 3, 2, 4], 0.8),
        ([1, 2, 2, 4], 3 / math.sqrt(10)),
        ([2, 2, 2, 2], None),
        ([1], None),
    ],
)
def test_spearman(ys, rho):
    actual = replay.spearman_rho(range(len(ys)), ys)
    if rho is None:
        assert actual is None
    else:
        assert actual == pytest.approx(rho)


def test_accumulator_subsets_and_missing_advance():
    li = np.log([0.3, 0.7])
    lt = np.log([0.8, 0.2])
    offers = tuple({"type": t} for t in replay.ADVANCES)
    mode, traj = replay.ModeAccumulator(), replay.TrajectoryAccumulator()
    for forced, event, offered in [
        (False, False, offers),
        (False, True, offers[:1]),
        (True, False, offers),
        (True, False, offers[:1]),
    ]:
        info = replay.FrameInfo(0, forced, event, offered)
        ti = 1 if len(offered) == 2 else 0
        mode.add(info, li, lt, ti, 0, 0)
        traj.add(info, li, lt, ti, 0, ti, 0.3)
    m, t = mode.summary(), traj.summary()
    assert [m[k]["n"] for k in ("nonforced_all", "nonforced_combat_no_event", "nonforced_multi_offer")] == [2, 1, 1]
    assert m["nonforced_all"]["top1_agree_frac"] == 0.5
    assert m["nonforced_multi_offer"]["top5_init_picks"] == [('{"type":"advance_short"}', 1)]
    assert m["nonforced_combat_no_event"]["dlogp"]["median"] == pytest.approx(math.log(0.8 / 0.3))
    for out in (m, t):
        assert out["forced"]["n"] == out["forced"]["missing_adv"] == 1
        for k, delta in zip(replay.ADVANCES, (math.log(0.8 / 0.3), math.log(0.2 / 0.7)), strict=True):
            assert out["forced"][k]["dlogp"]["mean"] == pytest.approx(delta)
    assert [t[k]["n"] for k in ("kl_all", "kl_forced", "kl_nonforced_combat")] == [4, 2, 1]
    combat = t["nonforced_combat_final_top1"]
    assert combat["dlogp"]["median"] == pytest.approx(math.log(0.2 / 0.7))
    assert combat["top1_agree_with_final_frac"] == 0
    assert combat["top1_agree_with_init_frac"] == 0


def _synthetic_checkpoints(combat_medians, *, forced_medians=None, kl_means=None, updates=None):
    updates = list(updates) if updates is not None else [100 * (i + 1) for i in range(len(combat_medians))]
    forced = list(forced_medians) if forced_medians is not None else [0.0] * len(combat_medians)
    kls = list(kl_means) if kl_means is not None else [float(u) for u in updates]
    return [
        {
            "update": u,
            "kl_nonforced_combat": {"mean": kl},
            "nonforced_combat_final_top1": {"dlogp": {"median": m}},
            "forced": {"advance_event": {"dlogp": {"median": fm}}},
        }
        for u, kl, m, fm in zip(updates, kls, combat_medians, forced, strict=True)
    ]


@pytest.mark.parametrize(
    ("medians", "sign"),
    [
        ([1, 2], "positive"),
        ([-2, -1], "negative"),
        ([1, -1], "mixed_or_zero"),
        ([0, 1], "mixed_or_zero"),
        ([], "mixed_or_zero"),
        ([None, None], "mixed_or_zero"),
    ],
)
def test_sign_window(medians, sign):
    series = [-1, 0, *medians]
    checkpoints = _synthetic_checkpoints(series, updates=(100, 200, 300, 400)[: len(series)])
    result = replay.direction_summary(checkpoints, 300)
    assert result["sign_window_updates"] == [c["update"] for c in checkpoints[2:]]
    assert result["dlogp_combat_medians_window"] == medians
    assert result["dlogp_combat_single_nonzero_sign"] is (sign != "mixed_or_zero")
    assert result["dlogp_combat_sign"] == sign
    assert result["kl_final_gt_first"] is True
    assert result["kl_adjacent_increases"] == result["kl_adjacent_total"] == len(checkpoints) - 1
    assert result["kl_spearman_rho"] == pytest.approx(1.0)


def test_path_efficiency_monotone_passes_and_zigzag_with_same_endpoint_fails():
    monotone = [0.05 * i for i in range(1, 11)]
    zigzag = [0.30, 0.10, 0.40, 0.15, 0.45, 0.20, 0.55, 0.25, 0.60, 0.50]
    assert monotone[-1] == pytest.approx(zigzag[-1])

    pass_pos = replay.direction_summary(_synthetic_checkpoints(monotone, forced_medians=zigzag), 300)
    assert pass_pos["dlogp_combat_path_efficiency"] == pytest.approx(1.0)
    assert pass_pos["dlogp_combat_path_efficiency_intervals"] == 10
    assert pass_pos["dlogp_combat_path_efficiency_met"] is True
    assert pass_pos["dlogp_combat_single_nonzero_sign"] is True
    assert pass_pos["direction_consistency_met"] is True
    assert pass_pos["forced_advance_event_path_efficiency"] == pytest.approx(0.50 / 2.70)

    pass_neg = replay.direction_summary(_synthetic_checkpoints([-x for x in monotone]), 300)
    assert pass_neg["dlogp_combat_path_efficiency"] == pytest.approx(1.0)
    assert pass_neg["dlogp_combat_sign"] == "negative"
    assert pass_neg["direction_consistency_met"] is True

    # Same endpoint, strictly positive across u300..u1000, and strictly increasing KL, yet E < 0.60 fails.
    fail_zz = replay.direction_summary(_synthetic_checkpoints(zigzag, forced_medians=monotone), 300)
    assert fail_zz["kl_final_gt_first"] is True and fail_zz["kl_adjacent_increases"] == 9
    assert fail_zz["kl_spearman_rho"] == pytest.approx(1.0)
    assert fail_zz["dlogp_combat_single_nonzero_sign"] is True
    assert fail_zz["dlogp_combat_path_efficiency"] == pytest.approx(0.50 / 2.70)
    assert fail_zz["dlogp_combat_path_efficiency_met"] is False
    assert fail_zz["direction_consistency_met"] is False
    assert fail_zz["forced_advance_event_path_efficiency"] == pytest.approx(1.0)

    # High efficiency alone fails when u300..u1000 does not keep one strict non-zero sign.
    high_e_zero_sign = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    fail_sign = replay.direction_summary(_synthetic_checkpoints(high_e_zero_sign), 300)
    assert fail_sign["dlogp_combat_path_efficiency"] == pytest.approx(1.0)
    assert fail_sign["dlogp_combat_path_efficiency_met"] is True
    assert fail_sign["dlogp_combat_single_nonzero_sign"] is False
    assert fail_sign["direction_consistency_met"] is False

    # Exact dyadic boundary: 0.75 / (1.0 + 0.25) == 0.60 exactly in IEEE 754 float64.
    exact_060 = [0.5, 1.0, 1.0, 1.0, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75]
    below_060 = [0.5, 1.0, 1.0, 1.0, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74]
    assert replay.direction_summary(_synthetic_checkpoints(exact_060), 300)["direction_consistency_met"] is True
    assert replay.direction_summary(_synthetic_checkpoints(below_060), 300)["direction_consistency_met"] is False

    for bad in ([], [0.0, 0.0], [0.1, None], [0.1, float("nan")], [0.1, float("inf")]):
        assert replay.path_efficiency(bad) is None
    assert replay.direction_summary(_synthetic_checkpoints([0.0] * 10), 300)["direction_consistency_met"] is False

    for bad_updates in ([200, 100], [100, 100], [0, 100], [-100, 100], [True, 2]):
        with pytest.raises(ValueError, match="strictly increasing positive"):
            replay.direction_summary(_synthetic_checkpoints([0.1, 0.2], updates=bad_updates), 300)


def put_record(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def save_policies(root, schema):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        init = model.Net(schema, width=128, layers=4, heads=4, priors=bundle()).eval()
    nets = {0: init}
    events = [
        {"event": "launch", "exp": "test", "config": {"updates": 6, "checkpoint_every": 2}},
        {"event": "training", "pair": 0, "arm": "ppo-ge0", "init_seed": 0, "init_sha256": runner.state_hash(init)},
        {"event": "selected", "starts": {"71": 2}, "bundle_id": bundle().bundle_id, "schema_digest": schema.digest()},
    ]
    weights = root / "weights"
    weights.mkdir()
    for u, factor in ((2, -1.0), (4, 0.5), (6, 2.0)):
        net = deepcopy(init)
        with torch.no_grad():
            net.score[-1].weight.mul_(factor)
        nets[u] = net
        path = weights / ("ppo-ge0-p0.pt" if u == 6 else f"ppo-ge0-p0-u{u:04d}.pt")
        metadata = {
            "sha256": runner.state_hash(net),
            "bundle_id": bundle().bundle_id,
            "schema_digest": schema.digest(),
            "init_seed": 0,
        }
        if u != 6:
            metadata["update"] = u
        torch.save({"state_dict": net.state_dict(), **metadata}, path)
        events.append(
            {
                "event": "checkpoint" if u == 6 else "checkpoint_snapshot",
                "path": str(path),
                "pair": 0,
                "arm": "ppo-ge0",
                "file_sha256": runner.file_hash(path),
                **metadata,
            }
        )
    return nets, events


@torch.no_grad()
def fixed_episode(nets, schema, branch):
    # Score each individual frame independently of replay's batched log-softmax and accumulators.
    fixture = {"branch": {"kind": kinds.MIXED, "mix": branch}}
    summary = {"seed": 71, "fixture": fixture}
    rows = [{"record": {"format": kinds.FIRST}, "fixture": fixture}, {"n": 1, "actions": []}]
    hist = encode.initial_history()
    chosen = None
    facts = []
    for n, requests in enumerate((12, 0, 8), start=2):
        raw = state(5)
        raw["player"]["hull"] -= branch
        ask = {"requests": requests, "beacon": 300, "run": 4000, "aim": None}
        obs = visible.mask(raw, asking=ask)
        choices = candidates.candidates(obs)
        enc = encode.encode_decision(obs, choices, bundle(), schema=schema, history=hist, chosen_action=chosen)
        seen = model.see([enc.frame], schema)
        probabilities = {u: net.scores(seen)[0].double().softmax(-1).numpy() for u, net in nets.items()}
        pick = int(probabilities[6].argmax())
        assert pick != int(probabilities[2].argmax())
        action = enc.offers[pick]
        hist, chosen = enc.history, encode.chosen_triple(enc.index, action)
        adv_ev = next((i for i, off in enumerate(enc.offers) if off["type"] == "advance_event"), None)
        rows.append({"n": n, "raw": raw, "asking": ask, "actions": [action], "digest": visible.digest(obs)})
        facts.append((requests, pick, adv_ev, probabilities))
    rows.append({"summary": summary})
    return rows, summary, facts


def make_run(root):
    priors.save_bundle(bundle(), root / "bundle")
    schema = encode.schema(bundle(), hidden=HIDDEN_WIDTH)
    nets, events = save_policies(root, schema)
    facts = []
    for branch in (0, 1):
        rows, summary, branch_facts = fixed_episode(nets, schema, branch)
        facts.extend(branch_facts)
        for arm in ("init-sampled", "ppo-ge0", "ppo-ge0-sampled", "uniform-v2"):
            name = runner.eval_name("test", arm, 0, branch)
            folder = root / name
            folder.mkdir()
            summary_path = kinds.summary_file(folder)
            summary_path.write_text(json.dumps(summary) + "\n")
            put_record(folder / "71.jsonl.gz", rows)
            events.append(
                {
                    "event": "eval_folder",
                    "name_of_run": name,
                    "arm": arm,
                    "pair": 0,
                    "branch": branch,
                    "net_sha256": None
                    if arm == "uniform-v2"
                    else runner.state_hash(nets[0 if arm == "init-sampled" else 6]),
                    "summary_sha256": runner.file_hash(summary_path),
                }
            )
    (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (root / "report.json").write_text("{}")
    return facts


def command(root, analysis, *opts):
    return [
        "--experiment",
        "test",
        "--device",
        "cpu",
        "--pairs",
        "0",
        "--state-dir",
        str(root),
        "--runs-dir",
        str(root),
        "--bundle",
        str(root / "bundle"),
        "--lock",
        str(root / "timing.lock"),
        "--out",
        str(root / "out.json"),
        "--analysis",
        analysis,
        "--batch-size",
        "2",
        *opts,
    ]


def test_streamed_replays_against_framewise_reference(tmp_path, monkeypatch):
    facts = make_run(tmp_path)
    out = tmp_path / "out.json"

    def run(analysis, *opts):
        replay.main(command(tmp_path, analysis, *opts))
        return json.loads(out.read_text())

    encoded = []
    original = encode.encode_decision

    def count(*args, **kwargs):
        encoded.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(encode, "encode_decision", count)
    trajectory = run("trajectory")
    assert len(encoded) == 6
    assert trajectory["events_sha256"] == runner.file_hash(tmp_path / "events.jsonl")
    assert trajectory["report_sha256"] == runner.file_hash(tmp_path / "report.json")
    assert trajectory["script_sha256"] == runner.file_hash(replay.__file__)
    assert trajectory["priors_matrix_sha256"] == bundle().matrix_sha256
    assert trajectory["peak_rss_mib"] > 0 and trajectory["wall_s"] > 0
    assert trajectory["skip_state_hash_check"] is False
    series = trajectory["pairs"]["0"]["trajectory"]
    assert series["episodes"] == 2 and series["frames"] == 6
    assert series["direction_summary"]["updates"] == [2, 4, 6]
    combat_medians, forced_medians = [], []
    for row in series["checkpoints"]:
        u = row["update"]
        assert row["file_sha256"] == runner.file_hash(row["path"])
        expected_kl, expected_dl, expected_adv = [], [], []
        for requests, pick, adv_ev, prob in facts:
            if requests:
                expected_kl.append(np.dot(prob[u], np.log(prob[u] / prob[0])))
                expected_dl.append(math.log(prob[u][pick] / prob[0][pick]))
            elif adv_ev is not None:
                expected_adv.append(math.log(prob[u][adv_ev] / prob[0][adv_ev]))
        assert row["kl_nonforced_combat"]["n"] == len(expected_kl)
        assert row["kl_nonforced_combat"]["mean"] == pytest.approx(np.mean(expected_kl), abs=2e-8)
        assert row["nonforced_combat_final_top1"]["dlogp"]["median"] == pytest.approx(np.median(expected_dl), abs=2e-7)
        combat_medians.append(float(np.median(expected_dl)))
        forced_medians.append(float(np.median(expected_adv)))
    direction = series["direction_summary"]
    assert direction["dlogp_combat_path_efficiency_intervals"] == 3
    for key, seq in (
        ("dlogp_combat_path_efficiency", combat_medians),
        ("forced_advance_event_path_efficiency", forced_medians),
    ):
        pts = [0.0, *seq]
        expected_e = abs(pts[-1]) / sum(abs(pts[i + 1] - pts[i]) for i in range(len(seq)))
        assert direction[key] == pytest.approx(expected_e, abs=1e-6)

    result = run("eval-replay")["pairs"]["0"]
    for mode in replay.MODES:
        actual = result[mode]["nonforced_combat_no_event"]
        assert actual["n"] == 4
        assert actual["dlogp"]["mean"] == pytest.approx(np.mean(expected_dl), abs=2e-7)
        assert result[mode]["forced"]["n"] == 2
    assert result["greedy"]["batch_argmax_match_recorded"] == 6
    assert result["greedy"]["batch_argmax_mismatch_recorded"] == result["greedy"]["bs1_argmax_mismatch_recorded"] == 0

    record = tmp_path / "test-eval-init-sampled-p0-b0" / "71.jsonl.gz"
    rows = list(kinds.rows(record, take=(kinds.MIXED,)))
    for row in rows:
        if "raw" in row:
            row["raw"]["enemy"]["evasion"] = 321234
            row["hidden"] = [1e12]
    put_record(record, rows)
    assert run("trajectory")["pairs"]["0"]["trajectory"] == series
    assert (
        run("trajectory", "--frame-arm", "uniform-v2", "--max-episodes", "1")["pairs"]["0"]["trajectory"]["episodes"]
        == 1
    )
    greedy_record = tmp_path / "test-eval-ppo-ge0-p0-b0" / "71.jsonl.gz"
    bad_pick = deepcopy(rows)
    raw = bad_pick[-2]
    opts = candidates.candidates(visible.mask(raw["raw"], asking=raw["asking"]))
    raw["actions"] = [next(off for off in opts if off != raw["actions"][0])]
    put_record(greedy_record, bad_pick)
    greedy = run("eval-replay", "--modes", "greedy")["pairs"]["0"]["greedy"]
    assert greedy["batch_argmax_mismatch_recorded"] == greedy["bs1_argmax_mismatch_recorded"] == 1
    put_record(record, rows[:-1])
    with pytest.raises(ValueError, match="closing summary"):
        run("trajectory")
    rows[2]["digest"] = "bad"
    put_record(record, rows)
    with pytest.raises(ValueError, match="visible digest"):
        run("trajectory")


def test_refuses_forged_inputs_and_releases_lock(tmp_path):
    make_run(tmp_path)
    out = tmp_path / "out.json"
    log = tmp_path / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    for kind, key in (
        ("checkpoint_snapshot", "file_sha256"),
        ("checkpoint", "sha256"),
        ("training", "init_sha256"),
        ("eval_folder", "summary_sha256"),
        ("eval_folder", "net_sha256"),
    ):
        forged = deepcopy(events)
        event = next(e for e in forged if e["event"] == kind)
        event[key] = "bad"
        log.write_text("".join(json.dumps(e) + "\n" for e in forged))
        with pytest.raises(ValueError, match="differs"):
            replay.main(command(tmp_path, "trajectory"))
        assert not (tmp_path / "timing.lock").exists() and not out.exists()
    with pytest.raises(MemoryError, match="RSS"):
        replay.main(command(tmp_path, "trajectory", "--max-rss-mib", "0.001"))
    assert not (tmp_path / "timing.lock").exists() and not out.exists()


def test_vram_guard_checks_both_sides_of_lock(tmp_path, monkeypatch):
    lock = tmp_path / "timing.lock"
    checks = []

    def memory():
        checks.append(lock.exists())
        return 3500 if lock.exists() else 100

    monkeypatch.setattr(replay, "gpu_used_mib", memory)
    with pytest.raises(RuntimeError, match="VRAM"):
        replay.main(command(tmp_path, "trajectory", "--device", "cuda"))
    assert checks == [False, True] and not lock.exists()


def test_gpu_used_mib_queries_nvidia_smi_passively(monkeypatch):
    seen = []

    def fake_output(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return "812\n"

    monkeypatch.setattr(replay.subprocess, "check_output", fake_output)
    assert replay.gpu_used_mib() == 812.0
    assert seen[0][0][1:] == ["--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    assert seen[0][1] == {"text": True, "timeout": 10}


@pytest.mark.parametrize(
    "bad_config",
    [
        {"updates": True, "checkpoint_every": 2},
        {"updates": 0, "checkpoint_every": 2},
        {"updates": 6, "checkpoint_every": True},
        {"updates": 6, "checkpoint_every": 0},
    ],
)
def test_refuses_invalid_launch_config_integers(tmp_path, bad_config):
    make_run(tmp_path)
    log = tmp_path / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    events[0]["config"] = bad_config
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError, match="invalid"):
        replay.main(command(tmp_path, "trajectory"))


def test_streaming_module_has_no_process_pool_or_record_decompressor():
    tree = ast.parse(Path(replay.__file__).read_text())
    imported = {name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names}
    imported.update(node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom))
    assert not any(name.startswith(("multiprocessing", "concurrent.futures", "gzip", "zlib")) for name in imported)


def test_only_the_criterion_frame_set_can_decide_direction():
    assert replay.criterion_frame_set("init-sampled", 0, 300) is True
    assert replay.criterion_frame_set("ppo-ge0-sampled", 0, 300) is False
    assert replay.criterion_frame_set("ppo-ge0", 0, 300) is False
    assert replay.criterion_frame_set("uniform-v2", 0, 300) is False
    assert replay.criterion_frame_set("init-sampled", 2, 300) is False
    assert replay.criterion_frame_set("init-sampled", 0, 200) is False
