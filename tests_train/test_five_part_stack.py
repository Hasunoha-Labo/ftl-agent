"""Unit, autograd, and integration tests for the 5-part learning structural stack."""

import copy
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_priors import objects

from learn import check2, check2_collect, encode, layout, model, ppo, priors, probes, replay_dlogp
from learn import check2_runner as runner


def _ship_schema(*, hidden=4, names=16, bundle=None):
    return layout.Schema(
        kinds=("global", "player_ship", "enemy_ship", "system", "crew"),
        fields=((), ("hull", "max_hull"), ("hull", "max_hull"), ("power",), ("hp",)),
        acts=("wait", "fire", "move", "power_up", "vent"),
        slots=2,
        situations=3,
        names=names,
        hidden=hidden,
        bundle=bundle,
    )


def _build_frame(
    schema,
    *,
    situation=0,
    enemy_ships=1,
    player_ships=1,
    candidates=(("wait", 0, -1), ("move", 3, -1), ("move", 4, -1), ("fire", 1, 2)),
    hidden=(1.0, -2.0, 0.5, 3.0),
    hull_p=30.0,
    hull_e=10.0,
):
    b = layout.Builder(schema, situation=situation)
    g = b.record("global")
    for _ in range(player_ships):
        b.record("player_ship", (hull_p, 30.0), name=1, owner=g)
    for _ in range(enemy_ships):
        b.record("enemy_ship", (hull_e, 12.0), name=2, owner=g)
    b.record("system", (2.0,), name=3, owner=g)
    b.record("crew", (100.0,), name=4, owner=g)
    for act, first, second in candidates:
        b.candidate(act, first=first, second=second)
    if hidden is not None:
        b.hide(hidden)
    return b.frame()


def _mini_bundle():
    return priors.build_from_objects(objects(), capacity=16, ae=True)


# ---------------------------------------------------------------------------
# (a) two_stage distribution: probability unity, entropy identity, forced frame, determinism
# ---------------------------------------------------------------------------


def test_two_stage_distribution_identities_and_deterministic_backward():
    ppo.pin()
    torch.manual_seed(7)
    num_kinds = 5
    # Row 0: forced single candidate (kind 0).
    # Row 1: multi-kind, unequal fanout (kind 0: 1 cand, kind 2: 3 cands, kind 4: 2 cands); kinds 1, 3 unoffered.
    acts = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 2, 2, 2, 4, 4],
        ],
        dtype=torch.long,
    )
    offered = torch.tensor(
        [
            [True, False, False, False, False, False],
            [True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    kind_logits = torch.randn(2, num_kinds, requires_grad=True)
    raw_cand = torch.randn(2, 6, requires_grad=True)
    # Mirror Net._cand_logits: unoffered slots carry -inf.
    cand_logits = raw_cand.masked_fill(~offered, float("-inf"))

    log_p, h_total, h_kind, h_within, h_loss = model.two_stage_distribution(
        kind_logits, cand_logits, acts, offered, num_kinds
    )

    # Exact probability unity and -inf padding on unoffered slots.
    assert torch.isneginf(log_p[0, 1:]).all()
    p0 = log_p[0, :1].detach().double().exp()
    p1 = log_p[1, :6].detach().double().exp()
    assert abs(float(p0.sum()) - 1.0) < 1e-6
    assert abs(float(p1.sum()) - 1.0) < 1e-6

    # Forced single-candidate frame has exact log_p = 0 and zero entropies.
    assert abs(float(log_p[0, 0].detach())) < 1e-6
    for h_term in (h_total, h_kind, h_within, h_loss):
        assert abs(float(h_term[0].detach())) < 1e-6

    # Exact chain-rule entropy identity H(C) = H(K) + H(C | K).
    h_direct = float(-(p1 * log_p[1].detach().double()).sum())
    assert abs(float(h_total[1].detach()) - h_direct) < 1e-6
    assert abs(float((h_kind[1] + h_within[1]).detach()) - h_direct) < 1e-6
    assert abs(float((h_loss[1] - h_total[1]).detach())) < 1e-6

    # Deterministic backward through joint log_p and h_loss: finite everywhere, exact 0 on unoffered slots/kinds.
    loss = -(log_p[0, 0] + log_p[1, 2]) - 0.05 * h_loss.mean()
    loss.backward()
    assert torch.isfinite(kind_logits.grad).all()
    assert torch.isfinite(raw_cand.grad).all()
    assert (kind_logits.grad[0, 1:] == 0.0).all()
    assert (kind_logits.grad[1, [1, 3]] == 0.0).all()
    assert (raw_cand.grad[0, 1:] == 0.0).all()
    assert float(kind_logits.grad[1, [0, 2, 4]].abs().max()) > 0.0
    assert float(raw_cand.grad[1, 1:4].abs().max()) > 0.0


def test_two_stage_distribution_rejects_bad_inputs_and_propagates_nonfinite_offered():
    kl = torch.zeros(1, 3)
    cl = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="no offered"):
        model.two_stage_distribution(
            kl, cl, torch.zeros(1, 2, dtype=torch.long), torch.zeros(1, 2, dtype=torch.bool), 3
        )
    with pytest.raises(ValueError, match="out of range"):
        model.two_stage_distribution(kl, cl, torch.tensor([[0, 3]]), torch.tensor([[True, True]]), 3)
    cl_bad = torch.tensor([[0.0, float("-inf")]])
    _, h_tot, _, _, h_loss = model.two_stage_distribution(
        kl, cl_bad, torch.tensor([[0, 0]]), torch.tensor([[True, True]]), 3
    )
    assert torch.isnan(h_tot).all() and torch.isnan(h_loss).all()


# ---------------------------------------------------------------------------
# (b) entropy_pk_detached exact autograd & loud refusal on flat model
# ---------------------------------------------------------------------------


def test_entropy_pk_detached_exact_autograd_and_nonvacuous_contrast():
    num_kinds = 3
    # Kind 0 has 1 candidate (H_group=0), kind 1 has 4 candidates (H_group > 0) -> unequal fanout.
    acts = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.long)
    offered = torch.ones(1, 5, dtype=torch.bool)
    cases = (
        (torch.zeros(1, num_kinds), torch.zeros(1, 5)),
        (torch.tensor([[0.3, -0.4, 0.2]]), torch.tensor([[0.0, -0.5, 0.1, 0.7, -0.2]])),
    )
    saw_nonzero_undetached_diff = False
    saw_nonzero_cand_grad = False
    for k_base, c_base in cases:
        kl = k_base.clone().requires_grad_(True)
        cl = c_base.clone().requires_grad_(True)
        _, h_tot, h_kind, h_within, h_loss = model.two_stage_distribution(kl, cl, acts, offered, num_kinds)
        assert float((h_loss - h_tot).detach().abs().max()) < 1e-6

        gl_k, gl_c = torch.autograd.grad(h_loss.sum(), (kl, cl), retain_graph=True)
        gk_k = torch.autograd.grad(h_kind.sum(), kl, retain_graph=True)[0]
        gw_c = torch.autograd.grad(h_within.sum(), cl, retain_graph=True)[0]
        gt_k = torch.autograd.grad(h_tot.sum(), kl)[0]

        assert float((gl_k - gk_k).abs().max()) < 1e-6
        assert float((gl_c - gw_c).abs().max()) < 1e-6
        if float((gt_k - gk_k).abs().max()) > 0.1:
            saw_nonzero_undetached_diff = True
        if float(gl_c.abs().max()) > 1e-3:
            saw_nonzero_cand_grad = True

    assert saw_nonzero_undetached_diff, "contrast check must be non-vacuous"
    assert saw_nonzero_cand_grad, "candidate gradient must be nonzero for non-uniform logits"


def test_entropy_pk_detached_refused_on_flat_model_and_settings_validation():
    schema = _ship_schema()
    flat_net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=False)
    frame = _build_frame(schema)
    seen = model.see([frame, frame], schema)
    hid = model.hide([frame, frame], schema)
    collected = SimpleNamespace(
        seen=seen,
        hidden=hid,
        picks=torch.tensor([0, 1]),
        logs=torch.tensor([-1.0, -1.0]),
        rewards=torch.tensor([[0.0], [1.0]]),
    )
    settings = ppo.Settings(epochs=1, batches=1, entropy_pk_detached=True)
    with pytest.raises(ValueError, match="entropy_pk_detached=True requires a two_stage=True model"):
        ppo.update_targets(
            flat_net,
            ppo.optimizers(flat_net, 1e-3),
            collected,
            settings,
            torch.Generator().manual_seed(0),
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
        )
    for bad in (
        {"separate_va_clip": 1},
        {"entropy_pk_detached": "yes"},
        {"micro_chunk": 0},
        {"micro_chunk": -4},
        {"micro_chunk": True},
        {"move_chunk": True},
    ):
        with pytest.raises(ValueError):
            ppo.Settings(**bad)


# ---------------------------------------------------------------------------
# (c) ship readout + no-enemy-ship safety + hidden & V_B gradient isolation
# ---------------------------------------------------------------------------


def test_ship_readout_context_counts_validation_and_isolation():
    schema = _ship_schema()
    torch.manual_seed(11)
    net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    assert net.ctx_dim == 48 and net.n_frames_no_enemy_ship == 0

    with_enemy = _build_frame(schema, enemy_ships=1, situation=1)
    no_enemy = _build_frame(
        schema,
        enemy_ships=0,
        situation=2,
        candidates=(("wait", 0, -1), ("move", 2, -1), ("move", 3, -1)),
    )
    seen = model.see([with_enemy, no_enemy], schema)
    hid = model.hide([with_enemy, no_enemy], schema)

    with torch.no_grad():
        records, whole = net.read(seen)
        assert whole.shape == (2, 48)
        # Exact [player_ship, enemy_ship, situation] slices.
        assert torch.equal(whole[0, :16], records[0, 1])
        assert torch.equal(whole[0, 16:32], records[0, 2])
        assert torch.equal(whole[0, 32:], net.situation(torch.tensor(1)))
        assert torch.equal(whole[1, :16], records[1, 1])
        assert float(whole[1, 16:32].abs().max()) == 0.0
        assert torch.equal(whole[1, 32:], net.situation(torch.tensor(2)))
    assert net.n_frames_no_enemy_ship == 1

    # Finite forward/backward on es_count == 0 frame and counter increments.
    pv = net.policy_and_values(seen, hid)
    assert net.n_frames_no_enemy_ship == 2
    assert abs(float(pv.log_p[1, :3].detach().double().exp().sum()) - 1.0) < 1e-6
    assert all(torch.isfinite(t).all() for t in (pv.log_p[seen.offered], pv.h_total, pv.h_loss, pv.expected, pv.graded))
    assert net.reset_no_enemy_ship_count() == 2
    assert net.n_frames_no_enemy_ship == 0

    # Hidden perturbation gives exact 0.0 diff on policy and V_A, strictly > 0 on V_B.
    mut_hid = model.Hidden(hid.values * 0.0 + 77.5, hid.told.clone())
    with torch.no_grad():
        pv1 = net.policy_and_values(seen, hid)
        pv2 = net.policy_and_values(seen, mut_hid)
    assert float((pv1.log_p[seen.offered] - pv2.log_p[seen.offered]).abs().max()) == 0.0
    assert float((pv1.expected - pv2.expected).abs().max()) == 0.0
    assert float((pv1.graded - pv2.graded).abs().max()) > 0.0

    # V_B backward leaves zero/None gradient on every picker + encoder parameter.
    net.zero_grad()
    pv_grad = net.policy_and_values(seen, hid)
    (pv_grad.graded - torch.tensor([-0.5, 0.5])).pow(2).mean().backward()
    bb, pol, va_p, grd = net.param_groups()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in [*bb, *pol, *va_p])
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in grd)

    # Loud refusal on invalid ship record counts.
    for kwargs in (
        {"player_ships": 0, "candidates": (("wait", 0, -1),)},
        {"player_ships": 2, "candidates": (("wait", 0, -1),)},
        {"enemy_ships": 2, "candidates": (("wait", 0, -1),)},
    ):
        bad_seen = model.see([_build_frame(schema, **kwargs)], schema)
        with pytest.raises(ValueError, match="ship readout requires"):
            net.read(bad_seen)

    # Loud refusal when schema lacks ship record kinds.
    toy = layout.Schema(
        kinds=("global", "item"), fields=((), ("x",)), acts=("a",), slots=1, situations=1, names=4, hidden=2
    )
    with pytest.raises(ValueError, match="player_ship"):
        model.Net(toy, width=8, layers=1, heads=2, readout="ship")


# ---------------------------------------------------------------------------
# (d) param_groups strict disjointness & 100% parameter coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("readout", ("mean", "ship"))
@pytest.mark.parametrize("two_stage", (False, True))
@pytest.mark.parametrize("static_features", (0, 5))
def test_param_groups_strictly_disjoint_and_complete(readout, two_stage, static_features):
    schema = _ship_schema()
    net = model.Net(
        schema,
        width=16,
        layers=1,
        heads=2,
        static_features=static_features,
        readout=readout,
        two_stage=two_stage,
    )
    groups = net.param_groups()
    for group in groups:
        assert len({id(p) for p in group}) == len(group), "duplicate parameter inside a single group"
    id_sets = [{id(p) for p in group} for group in groups]
    assert all(len(s) > 0 for s in id_sets)
    union = set().union(*id_sets)
    assert sum(len(s) for s in id_sets) == len(union), "parameter groups must be pairwise disjoint"
    all_params = {id(p) for p in net.parameters()}
    assert union == all_params, "no orphan/inactive parameters allowed inside Net"
    assert {id(p) for p in net.picker()} == (id_sets[0] | id_sets[1] | id_sets[2])
    assert {id(p) for p in net.grader()} == id_sets[3]


# ---------------------------------------------------------------------------
# (e) separate_va_clip isolates policy_head from huge V_A gradients
# ---------------------------------------------------------------------------


def test_separate_va_clip_protects_policy_head_from_huge_va_gradient():
    ppo.pin()
    schema = _ship_schema()
    frames = [_build_frame(schema, hull_p=30.0 - i, hull_e=10.0 - i) for i in range(4)]
    seen = model.see(frames, schema)
    hid = model.hide(frames, schema)

    torch.manual_seed(23)
    base = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    with torch.no_grad():
        pv = base.policy_and_values(seen, hid)
    picks = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    logs = pv.log_p.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    advantage = torch.tensor([0.05, -0.05, 0.04, -0.04])
    huge_target_a = torch.full((4,), 2_000.0)
    target_b = torch.zeros(4)
    collected = SimpleNamespace(seen=seen, hidden=hid, picks=picks, logs=logs, rewards=torch.zeros(4, 1))

    # Measure true unclipped policy_head gradient on one single full batch.
    ref = copy.deepcopy(base)
    ref_pv = ref.policy_and_values(seen, hid)
    ratio = (ref_pv.log_p.gather(1, picks.unsqueeze(-1)).squeeze(-1) - logs).exp()
    l_pick = -(ratio * advantage).mean()
    l_exp = (ref_pv.expected - huge_target_a).pow(2).mean()
    l_whole = l_pick + 0.5 * l_exp - 0.01 * ref_pv.h_loss.mean()
    l_whole.backward()
    ref_bb, ref_pol, ref_va, _ = ref.param_groups()
    pol_grad_unclipped = [p.grad.detach().clone() for p in ref_pol]
    bb_grad_norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in ref_bb if p.grad is not None))
    pol_grad_norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in ref_pol if p.grad is not None))
    va_grad_norm = math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in ref_va if p.grad is not None))
    # Choose largest_step strictly between ||[bb, pol]|| and ||va|| so only V_A exceeds the threshold.
    pb_norm = math.hypot(bb_grad_norm, pol_grad_norm)
    assert va_grad_norm > 2.0 * pb_norm
    threshold = pb_norm * 1.25
    assert pb_norm < threshold < va_grad_norm

    net_sep = copy.deepcopy(base)
    net_comb = copy.deepcopy(base)
    opt_sep = ppo.optimizers(net_sep, 1e-3)
    opt_comb = ppo.optimizers(net_comb, 1e-3)
    common = {
        "epochs": 1,
        "batches": 1,
        "largest_step": threshold,
        "furthest": None,
        "entropy_pk_detached": True,
        "rate": 1e-3,
    }
    rep_sep = ppo.update_targets(
        net_sep,
        opt_sep,
        collected,
        ppo.Settings(separate_va_clip=True, **common),
        torch.Generator().manual_seed(0),
        advantage,
        huge_target_a,
        target_b,
        diagnostics=True,
    )
    rep_comb = ppo.update_targets(
        net_comb,
        opt_comb,
        collected,
        ppo.Settings(separate_va_clip=False, **common),
        torch.Generator().manual_seed(0),
        advantage,
        huge_target_a,
        target_b,
        diagnostics=True,
    )
    assert rep_sep["clip_v_a_head_steps"] == 1 and rep_sep["clip_pol_bb_steps"] == 0
    assert rep_sep["clip_combined_picker_steps"] == 0
    assert rep_comb["clip_combined_picker_steps"] == 1

    # Under separate_va_clip=True, policy_head.grad matches the unclipped gradient exactly.
    sep_pol_grads = [p.grad.detach() for p in net_sep.param_groups().policy_head]
    comb_pol_grads = [p.grad.detach() for p in net_comb.param_groups().policy_head]
    max_sep_err = max(float((a - b).abs().max()) for a, b in zip(sep_pol_grads, pol_grad_unclipped, strict=True))
    assert max_sep_err < 1e-4

    # Under separate_va_clip=False, policy_head.grad is shrunk substantially by V_A's huge norm.
    sep_norm = math.sqrt(sum(float(g.double().pow(2).sum()) for g in sep_pol_grads))
    comb_norm = math.sqrt(sum(float(g.double().pow(2).sum()) for g in comb_pol_grads))
    assert comb_norm < 0.5 * sep_norm


def test_separate_va_clip_faults_before_stepping_either_optimizer():
    schema = _ship_schema()
    net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    frame = _build_frame(schema)
    seen = model.see([frame, frame], schema)
    hid = model.hide([frame, frame], schema)
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    # Inject a NaN directly into grader bias gradient via hook so grader fails after backward.
    handle = net.graded[0].bias.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        collected = SimpleNamespace(
            seen=seen,
            hidden=hid,
            picks=torch.tensor([0, 1]),
            logs=torch.tensor([-1.0, -1.0]),
            rewards=torch.zeros(2, 1),
        )
        with pytest.raises(FloatingPointError, match="estimate B's side"):
            ppo.update_targets(
                net,
                ppo.optimizers(net, 1e-3),
                collected,
                ppo.Settings(epochs=1, batches=1, separate_va_clip=True, furthest=None),
                torch.Generator().manual_seed(0),
                torch.tensor([0.5, -0.5]),
                torch.zeros(2),
                torch.zeros(2),
            )
    finally:
        handle.remove()
    for name, tensor in net.state_dict().items():
        assert torch.equal(tensor, before[name]), f"{name} changed despite fault"


# ---------------------------------------------------------------------------
# (f) micro_chunk exact equivalence (dense + packed, shortening, rollback, grader_epochs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("furthest,rate", [(None, 3e-3), (1e-4, 5e-2), (1e-9, 1e-1)])
def test_micro_chunk_matches_unchunked_with_shortening_and_rollback(furthest, rate):
    ppo.pin()
    schema = _ship_schema()
    frames = [
        _build_frame(
            schema,
            situation=i % 3,
            enemy_ships=0 if i == 5 else 1,
            candidates=(
                (("wait", 0, -1), ("move", 2, -1))
                if i == 5
                else (("wait", 0, -1), ("move", 3, -1), ("move", 4, -1), ("fire", 1, 2))
            ),
            hull_p=30.0 - (i % 10),
            hull_e=12.0 - (i % 6),
            hidden=(float(i), -0.5 * i, 0.25, 1.0),
        )
        for i in range(19)
    ]
    torch.manual_seed(31)
    base = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    dense_seen = model.see(frames, schema)
    dense_hid = model.hide(frames, schema)
    packed = tuple(layout.pack_frame(f) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    packed_hid = model.PackedHidden(packed, schema)

    with torch.no_grad():
        pv = base.policy_and_values(dense_seen, dense_hid)
    picks = torch.tensor([i % len(frames[i].acts) for i in range(len(frames))], dtype=torch.long)
    logs = pv.log_p.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    gen = torch.Generator().manual_seed(99)
    adv = torch.randn(len(frames), generator=gen)
    ta = torch.randn(len(frames), generator=gen)
    tb = torch.randn(len(frames), generator=gen)

    c_dense = SimpleNamespace(seen=dense_seen, hidden=dense_hid, picks=picks, logs=logs, rewards=torch.zeros(19, 1))
    c_packed = SimpleNamespace(seen=packed_seen, hidden=packed_hid, picks=picks, logs=logs, rewards=torch.zeros(19, 1))

    net_ref = copy.deepcopy(base)
    net_chk = copy.deepcopy(base)
    opt_ref = ppo.optimizers(net_ref, rate)
    opt_chk = ppo.optimizers(net_chk, rate)

    s_ref = ppo.Settings(
        epochs=2,
        batches=3,
        rate=rate,
        furthest=furthest,
        grader_epochs=1,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=None,
    )
    s_chk = replace(s_ref, micro_chunk=2)
    rep_ref = ppo.update_targets(
        net_ref,
        opt_ref,
        c_dense,
        s_ref,
        torch.Generator().manual_seed(5),
        adv,
        ta,
        tb,
        grader_draws=torch.Generator().manual_seed(6),
        diagnostics=True,
    )
    rep_chk = ppo.update_targets(
        net_chk,
        opt_chk,
        c_packed,
        s_chk,
        torch.Generator().manual_seed(5),
        adv,
        ta,
        tb,
        grader_draws=torch.Generator().manual_seed(6),
        diagnostics=True,
    )

    assert all(math.isfinite(v) for v in rep_chk.values())
    assert abs(rep_chk["step1_ratio_min"] - 1.0) < 1e-5
    assert abs(rep_chk["step1_ratio_max"] - 1.0) < 1e-5
    assert abs(rep_chk["step1_ratio_mean"] - 1.0) < 1e-5
    assert rep_chk["steps"] == rep_ref["steps"]
    assert rep_chk["share"] == rep_ref["share"]
    assert rep_chk["shortened"] == rep_ref["shortened"]
    assert rep_chk["rolled_back"] == rep_ref["rolled_back"]
    if furthest == 1e-9:
        assert rep_chk["rolled_back"] is True and rep_chk["share"] == 0.0
        for p_chk, p_base in zip(net_chk.picker(), base.picker(), strict=True):
            assert torch.equal(p_chk, p_base)
    # Verify exact single-minibatch gradient accumulation (micro_chunk=2 vs unchunked) before Adam amplification.
    g_ref = copy.deepcopy(base)
    g_chk = copy.deepcopy(base)
    rows_all = torch.arange(len(frames))
    acc_ref, _ = ppo._accumulate_minibatch(
        g_ref,
        ppo.optimizers(g_ref, rate),
        c_dense,
        rows_all,
        adv,
        ta,
        tb,
        s_ref,
        picking=True,
        need_ratio=False,
    )
    acc_chk, _ = ppo._accumulate_minibatch(
        g_chk,
        ppo.optimizers(g_chk, rate),
        c_packed,
        rows_all,
        adv,
        ta,
        tb,
        s_chk,
        picking=True,
        need_ratio=False,
    )
    for key in ("picking", "expecting", "grading", "entropy", "h_kind", "h_within", "whole"):
        assert abs(acc_chk[key] - acc_ref[key]) < 1e-6, f"loss {key}: {acc_chk[key]} vs {acc_ref[key]}"
    for (nm, p_ref), (_, p_chk) in zip(g_ref.named_parameters(), g_chk.named_parameters(), strict=True):
        if p_ref.grad is None:
            assert p_chk.grad is None
        else:
            assert float((p_chk.grad - p_ref.grad).abs().max()) < 1e-5, f"grad mismatch in {nm}"

    for key in ("picking", "expecting", "grading", "entropy", "h_kind", "h_within", "first_step_moved"):
        assert math.isclose(rep_chk[key], rep_ref[key], rel_tol=2e-3, abs_tol=2e-3), (
            f"{key}: {rep_chk[key]} vs {rep_ref[key]}"
        )
    # Compare full multi-step outputs/log-probs (shift-invariant scalar score.2.bias has identically zero
    # analytic gradient, so Adam turns ~1e-9 float32 noise into +-rate with zero effect on log_p), plus
    # multi-step SGD where every single parameter tensor matches to < 1e-5.
    with torch.no_grad():
        pv_ref = net_ref.policy_and_values(dense_seen, dense_hid)
        pv_chk = net_chk.policy_and_values(dense_seen, dense_hid)
    assert float((pv_chk.log_p[dense_seen.offered] - pv_ref.log_p[dense_seen.offered]).abs().max()) < 1e-2
    assert float((pv_chk.expected - pv_ref.expected).abs().max()) < 1e-2
    assert float((pv_chk.graded - pv_ref.graded).abs().max()) < 1e-2
    if furthest is None:
        sgd_ref, sgd_chk = copy.deepcopy(base), copy.deepcopy(base)
        o_ref = ppo.Optimizers(torch.optim.SGD(sgd_ref.picker(), lr=rate), torch.optim.SGD(sgd_ref.grader(), lr=rate))
        o_chk = ppo.Optimizers(torch.optim.SGD(sgd_chk.picker(), lr=rate), torch.optim.SGD(sgd_chk.grader(), lr=rate))
        ppo.update_targets(
            sgd_ref,
            o_ref,
            c_dense,
            s_ref,
            torch.Generator().manual_seed(5),
            adv,
            ta,
            tb,
            grader_draws=torch.Generator().manual_seed(6),
        )
        ppo.update_targets(
            sgd_chk,
            o_chk,
            c_packed,
            s_chk,
            torch.Generator().manual_seed(5),
            adv,
            ta,
            tb,
            grader_draws=torch.Generator().manual_seed(6),
        )
        for name, t_ref in sgd_ref.state_dict().items():
            assert float((sgd_chk.state_dict()[name] - t_ref).abs().max()) < 1e-5, f"SGD weight drift in {name}"
        with torch.no_grad():
            spv_ref = sgd_ref.policy_and_values(dense_seen, dense_hid)
            spv_chk = sgd_chk.policy_and_values(dense_seen, dense_hid)
        assert float((spv_chk.log_p[dense_seen.offered] - spv_ref.log_p[dense_seen.offered]).abs().max()) < 1e-5
        assert float((spv_chk.expected - spv_ref.expected).abs().max()) < 1e-5
        assert float((spv_chk.graded - spv_ref.graded).abs().max()) < 1e-5


# ---------------------------------------------------------------------------
# (g) lossless bit-exact sparse frame packing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_hidden", (False, True))
def test_pack_unpack_frame_bit_exact_including_neg_zero_and_large_indices(with_hidden):
    values = np.array(
        [
            [0.0, -0.0, 3.1415927, -1e20],
            [float("nan"), 1e-30, 0.0, 42.0],
            [-0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    states = np.array([[0, 2, 2, 2], [1, 2, 0, 2], [0, 0, 1, 0]], dtype=np.int8)
    # Include indices > 127 (would overflow int8) and > 32767 (widens past int16).
    frame = layout.Frame(
        made="deadbeef" * 8,
        situation=2,
        kinds=np.array([0, 1, 200], dtype=np.int64),
        names=np.array([0, 50_000, 123], dtype=np.int64),
        owners=np.array([-1, 150, 40_000], dtype=np.int64),
        values=values,
        states=states,
        acts=np.array([0, 400], dtype=np.int64),
        first=np.array([-1, 35_000], dtype=np.int64),
        second=np.array([200, -1], dtype=np.int64),
        hidden=np.array([-0.0, 1.5, -9.25], dtype=np.float32) if with_hidden else None,
    )
    packed = layout.pack_frame(frame)
    restored = layout.unpack_frame(packed)
    assert restored.made == frame.made and restored.situation == frame.situation
    assert restored.states.dtype == np.int8
    assert restored.values.dtype == np.float32
    for field_name in ("kinds", "names", "owners", "acts", "first", "second"):
        got = getattr(restored, field_name)
        assert got.dtype == np.int64
        assert np.array_equal(got, getattr(frame, field_name))
    assert np.array_equal(restored.states, frame.states)
    assert np.array_equal(restored.values.view(np.uint32), frame.values.view(np.uint32))
    if with_hidden:
        assert restored.hidden is not None
        assert np.array_equal(restored.hidden.view(np.uint32), frame.hidden.view(np.uint32))
        restored.hidden[0] = 999.0
        assert layout.unpack_frame(packed).hidden.view(np.uint32)[0] == np.float32(-0.0).view(np.uint32)
        assert layout.unpack_frame(packed, include_hidden=False).hidden is None
    else:
        assert restored.hidden is None

    # Mutating restored visible arrays does not affect packed frame.
    restored.values[0, 2] = -999.0
    assert np.isclose(layout.unpack_frame(packed).values[0, 2], 3.1415927)


# ---------------------------------------------------------------------------
# (h) WholeFightCollector semantics + evaluate_episode concrete hidden guard
# ---------------------------------------------------------------------------


class _FakeFight:
    def __init__(self, seed, frames, steps, *, unstarted_reason=None):
        self.spec = SimpleNamespace(seed=seed, expose_hidden=True)
        self._frames = frames
        self._steps = steps  # list of (reward, sim_frames, win, reason)
        self._unstarted = unstarted_reason
        self._t = 0
        self.closed = False

    def reset(self):
        if self._unstarted is not None:
            return None, {"reason": self._unstarted, "win": None, "sim_frames": 0}
        return self._frames[0], {}

    def step(self, pick):
        del pick
        reward, sim_frames, win, reason = self._steps[self._t]
        self._t += 1
        nxt = None if self._t >= len(self._steps) else self._frames[self._t]
        return nxt, reward, {"sim_frames": sim_frames, "win": win, "reason": reason}

    def close(self):
        self.closed = True


def test_whole_fight_collector_exact_gae_unstarted_and_va_independence():
    ppo.pin()
    schema = _ship_schema()
    torch.manual_seed(41)
    net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)

    f_norm = _build_frame(schema, enemy_ships=1, hull_p=30.0, hull_e=10.0, hidden=(1.0, 0.0, 0.0, 0.0))
    f_no_es = _build_frame(
        schema,
        enemy_ships=0,
        candidates=(("wait", 0, -1), ("move", 2, -1)),
        hull_p=28.0,
        hidden=(0.0, 2.0, 0.0, 0.0),
    )
    scripts = {
        1: ("no_fight:empty", [], []),
        2: (None, [f_norm, f_no_es, f_norm], [(0.0, 0, None, ""), (0.0, 5, None, ""), (0.75, 10, True, "destroyed")]),
        3: (None, [f_norm, f_norm], [(0.0, 0, None, ""), (-0.5, 8, False, "defeat")]),
        4: (None, [f_no_es], [(1.0, 3, True, "surrendered")]),
    }
    closed = []

    def make(seed):
        reason, frames, steps = scripts[seed]
        return _FakeFight(seed, frames, steps, unstarted_reason=reason)

    with check2_collect.WholeFightCollector(
        make,
        [1, 2, 3, 4],
        workers=2,
        draws=torch.Generator().manual_seed(0),
        on_episode_done=lambda s: closed.append(s.seed),
    ) as collector:
        batch = collector.collect(net, fights=3, gamma=1.0, lam=0.95, record_v_b=True)

    assert isinstance(batch.seen, model.PackedSeen) and isinstance(batch.hidden, model.PackedHidden)
    assert batch.completed == 3 and batch.truncated == 0 and batch.wins == 2
    assert batch.unstarted == 1 and batch.start_reasons == ("no_fight:empty",)
    assert set(closed) == {1, 2, 3, 4}
    assert len(batch.picks) == 6 and sum(batch.prefix_lengths) == 6
    assert batch.no_enemy_ship_frames == 2
    assert batch.sim_frames == 26
    assert batch.v_b_mean is not None and math.isfinite(batch.v_b_mean)

    # Verify V_A self-target is strictly independent of V_B weights.
    net_alt_vb = copy.deepcopy(net)
    with torch.no_grad():
        for p in net_alt_vb.grader():
            p.add_(5.0)
    with check2_collect.WholeFightCollector(
        make, [1, 2, 3, 4], workers=2, draws=torch.Generator().manual_seed(0), on_episode_done=lambda _s: None
    ) as collector2:
        batch2 = collector2.collect(net_alt_vb, fights=3, gamma=1.0, lam=0.95)
    assert torch.equal(batch.target_a, batch2.target_a)
    assert not torch.allclose(batch.target_b, batch2.target_b)
    assert not torch.allclose(batch.advantage, batch2.advantage)

    # Verify advancing-only GAE manually on the 3-step fight (seed 2: sim_frames=[0, 5, 10], r=[0, 0, 0.75]).
    # Locate the unique length-3 fight trajectory in prefix_lengths.
    offset = 0
    for length in batch.prefix_lengths:
        if length == 3:
            ta_slice = batch.target_a[offset : offset + 3]
            with torch.no_grad():
                va = torch.tensor(
                    [ppo.expected(net, f_norm), ppo.expected(net, f_no_es), ppo.expected(net, f_norm)],
                    dtype=torch.float32,
                )
            d2 = 0.75 - va[2]
            g2 = d2
            d1 = 0.0 + va[2] - va[1]
            g1 = d1 + 0.95 * g2  # sim_frames=5 > 0 decays by lam=0.95
            d0 = 0.0 + va[1] - va[0]
            g0 = d0 + 1.0 * g1  # sim_frames=0 does NOT decay (effective lam=1.0)
            want_ta = torch.stack([g0 + va[0], g1 + va[1], g2 + va[2]])
            assert torch.allclose(ta_slice, want_ta, atol=1e-5)
            break
        offset += length
    else:
        pytest.fail("3-step fight missing from prefix_lengths")

    # Runs cleanly through check2.update_paired and does not pollute batch.no_enemy_ship_frames.
    saved_no_es = batch.no_enemy_ship_frames
    diag = check2.update_paired(
        net,
        ppo.optimizers(net, 1e-3),
        batch,
        ppo.Settings(epochs=1, batches=2, separate_va_clip=True, entropy_pk_detached=True, micro_chunk=2),
        torch.Generator().manual_seed(1),
    )
    assert all(math.isfinite(v) for v in diag.values())
    assert batch.no_enemy_ship_frames == saved_no_es == 2


def test_whole_fight_collector_refuses_duplicate_seed_intermediate_reward_and_excess_unstarted():
    schema = _ship_schema()
    net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    f = _build_frame(schema)

    with (
        pytest.raises(ValueError, match="duplicate training seed"),
        check2_collect.WholeFightCollector(
            lambda seed: _FakeFight(seed, [f], [(1.0, 1, True, "destroyed")]),
            [10, 10],
            workers=2,
            draws=torch.Generator().manual_seed(0),
            on_episode_done=lambda _s: None,
        ) as c,
    ):
        c.collect(net, fights=2)

    with (
        pytest.raises(ValueError, match="zero intermediate reward"),
        check2_collect.WholeFightCollector(
            lambda seed: _FakeFight(seed, [f, f], [(0.1, 1, None, ""), (0.9, 1, True, "destroyed")]),
            [20],
            workers=1,
            draws=torch.Generator().manual_seed(0),
            on_episode_done=lambda _s: None,
        ) as c,
    ):
        c.collect(net, fights=1)

    with (
        pytest.raises(ValueError, match="too many unstarted"),
        check2_collect.WholeFightCollector(
            lambda seed: _FakeFight(seed, [], [], unstarted_reason="no_fight:empty"),
            [30, 31, 32],
            workers=1,
            draws=torch.Generator().manual_seed(0),
            on_episode_done=lambda _s: None,
            max_unstarted=1,
        ) as c,
    ):
        c.collect(net, fights=1)

    # Concrete Frame with hidden != None is rejected by evaluate_episode.
    leaky_ep = _FakeFight(99, [f], [(1.0, 1, True, "destroyed")])
    leaky_ep.spec = SimpleNamespace(seed=99, expose_hidden=False)
    with pytest.raises(ValueError, match="hidden state"):
        check2.evaluate_episode(net, leaky_ep)


# ---------------------------------------------------------------------------
# (i) checkpoint() / restore() round-trip and strict rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("readout", ("mean", "ship"))
@pytest.mark.parametrize("two_stage", (False, True))
def test_model_checkpoint_roundtrip_and_strict_metadata(readout, two_stage):
    bundle = _mini_bundle()
    schema = _ship_schema(names=bundle.capacity, bundle=bundle.bundle_id)
    torch.manual_seed(55)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout=readout, two_stage=two_stage)
    frame = _build_frame(schema)
    seen = model.see([frame], schema)
    hid = model.hide([frame], schema)

    payload = model.checkpoint(net)
    assert payload["version"] == model.CHECKPOINT_VERSION == 3
    assert payload["readout"] == readout and payload["two_stage"] is two_stage
    restored = model.restore(payload, schema, priors=bundle)
    assert restored.readout == readout and restored.two_stage is two_stage
    assert torch.equal(restored.scores(seen), net.scores(seen))
    assert torch.equal(restored.expect(seen), net.expect(seen))
    assert torch.equal(restored.grade(seen, hid), net.grade(seen, hid))

    # Dropping readout or two_stage on v3 fails loudly.
    for key in ("readout", "two_stage"):
        with pytest.raises(ValueError, match="missing checkpoint metadata"):
            model.restore({k: v for k, v in payload.items() if k != key}, schema, priors=bundle)

    # Invalid metadata types/values fail loudly.
    with pytest.raises(ValueError, match="readout"):
        model.restore(payload | {"readout": "bogus"}, schema, priors=bundle)
    with pytest.raises(ValueError, match="two_stage"):
        model.restore(payload | {"two_stage": int(two_stage)}, schema, priors=bundle)

    # Swapped architecture metadata fails loudly against strict state_dict loading.
    with pytest.raises(RuntimeError):
        model.restore(payload | {"two_stage": not two_stage}, schema, priors=bundle)
    with pytest.raises(RuntimeError):
        model.restore(payload | {"readout": "mean" if readout == "ship" else "ship"}, schema, priors=bundle)

    # Legacy v2 smuggling non-legacy weights fails loudly; legacy v2 mean+flat succeeds.
    legacy_v2 = {k: v for k, v in payload.items() if k not in ("readout", "two_stage")} | {"version": 2}
    if readout == "mean" and not two_stage:
        r2 = model.restore(legacy_v2, schema, priors=bundle)
        assert r2.readout == "mean" and r2.two_stage is False
        assert torch.equal(r2.scores(seen), net.scores(seen))
    else:
        with pytest.raises(RuntimeError):
            model.restore(legacy_v2, schema, priors=bundle)


# ---------------------------------------------------------------------------
# (j) Toy-probe learning check with two_stage + separate_va_clip + entropy_pk_detached
# ---------------------------------------------------------------------------


def test_toy_probe_learns_with_two_stage_separate_va_clip_and_detached_entropy():
    ppo.pin()
    schema = layout.Schema(
        kinds=("global", "a", "b"),
        fields=(("x",), ("x",), ("x",)),
        acts=("p0", "p1", "p2"),
        slots=1,
        situations=1,
        names=4,
        hidden=1,
    )
    torch.manual_seed(0)
    net = model.Net(schema, width=32, layers=1, heads=2, readout="mean", two_stage=True)
    envs = [probes.Unseen(schema) for _ in range(8)]
    settings = ppo.Settings(
        gamma=0.99,
        lam=0.95,
        epochs=4,
        batches=4,
        rate=3e-3,
        steps=16,
        furthest=0.02,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=16,
    )
    ppo.train(net, envs, updates=100, settings=settings, seed=0)
    wins = 0
    eval_env = probes.Unseen(schema)
    for seed in range(50_000, 50_060):
        frame = eval_env.reset(seed)
        total = 0.0
        while frame is not None:
            frame, reward = eval_env.step(ppo.best(net, frame))
            total += reward
        wins += total > 0.5
    assert wins >= 57, f"expected >= 57/60 on probes.Unseen, got {wins}/60"


# ---------------------------------------------------------------------------
# (k) check2_runner config/CLI/provenance & replay_dlogp ship+two_stage restore
# ---------------------------------------------------------------------------


def test_check2_runner_config_and_cli_five_part_validation(monkeypatch, tmp_path):
    cfg = runner.Check2Config.looking_diagnostic(
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=4,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
    )
    ser = runner._serialized_config(cfg)
    assert ser["readout"] == "ship" and ser["two_stage"] is True
    assert ser["whole_fight_gae"] is True and ser["wave_fights"] == 4
    assert ser["separate_va_clip"] is True and ser["entropy_pk_detached"] is True and ser["micro_chunk"] == 64

    # Default dry-run and looking-diagnostic configs omit the 7 five-part keys to keep legacy serialization
    # identical; production serializes all seven because its fixed design turns the stack on.
    for default_cfg in (runner.Check2Config.dry_run(), runner.Check2Config.looking_diagnostic()):
        assert not (set(runner._serialized_config(default_cfg)) & set(runner.FIVE_PART_DEFAULTS))
    prod_ser = runner._serialized_config(runner.Check2Config.production())
    assert {k: prod_ser[k] for k in runner.FIVE_PART_DEFAULTS} == {
        "readout": "ship",
        "two_stage": True,
        "whole_fight_gae": True,
        "wave_fights": 8,
        "separate_va_clip": True,
        "entropy_pk_detached": True,
        "micro_chunk": 64,
    }

    # Invalid combinations fail loudly.
    with pytest.raises(ValueError, match="production design is fixed"):
        replace(runner.Check2Config.production(), readout="mean")
    with pytest.raises(ValueError, match="entropy_pk_detached requires two_stage"):
        runner.Check2Config.dry_run(entropy_pk_detached=True)
    with pytest.raises(ValueError, match="wave_fights requires whole_fight_gae"):
        runner.Check2Config.dry_run(wave_fights=4)
    with pytest.raises(ValueError, match="micro_chunk"):
        runner.Check2Config.dry_run(micro_chunk=0)
    with pytest.raises(ValueError, match="readout"):
        runner.Check2Config.dry_run(readout="invalid")

    # Production CLI refuses 5-part flags.
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *_a, **kw: "a" * 40 if kw.get("text") else b"")
    with pytest.raises(SystemExit, match="2"):
        runner.main(
            [
                "--mode",
                "production",
                "--confirm-production",
                "--readout",
                "ship",
                "--experiment",
                "bad",
                "--state-dir",
                str(tmp_path / "s"),
                "--bundle",
                str(tmp_path / "b"),
            ]
        )


def test_runner_and_replay_dlogp_ship_two_stage_checkpoint_and_legacy_compat(tmp_path):
    ppo.pin()
    bundle = _mini_bundle()
    schema = encode.schema(bundle, hidden=runner.HIDDEN_WIDTH)
    state_dir = tmp_path / "state"
    weights_dir = state_dir / "weights"
    weights_dir.mkdir(parents=True)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        init_net = model.Net(schema, width=128, layers=4, heads=4, priors=bundle, readout="ship", two_stage=True)
    init_sha = runner.state_hash(init_net)
    trained = copy.deepcopy(init_net)
    with torch.no_grad():
        trained.kind_head[0].bias.add_(0.25)
    trained_state = {k: v.detach().cpu() for k, v in trained.state_dict().items()}
    trained_sha = runner._state_dict_hash(trained_state)
    ckpt_path = weights_dir / "ppo-ge0-p0.pt"
    meta = {
        "schema_digest": schema.digest(),
        "bundle_id": bundle.bundle_id,
        "init_seed": 0,
        "sha256": trained_sha,
        "readout": "ship",
        "two_stage": True,
    }
    torch.save({"state_dict": trained_state, **meta}, ckpt_path)
    file_sha = runner.file_hash(ckpt_path)

    events = [
        {"event": "launch", "exp": "five", "config": {"updates": 2, "readout": "ship", "two_stage": True}},
        {
            "event": "training",
            "pair": 0,
            "arm": "ppo-ge0",
            "init_sha256": init_sha,
            "readout": "ship",
            "two_stage": True,
        },
        {
            "event": "checkpoint",
            "pair": 0,
            "arm": "ppo-ge0",
            "path": str(ckpt_path),
            "file_sha256": file_sha,
            **meta,
        },
    ]
    args = SimpleNamespace(
        state_dir=state_dir,
        device="cpu",
        analysis="endpoint",
        skip_state_hash_check=False,
        max_rss_mib=100_000.0,
    )
    policies = replay_dlogp.load_policies(args, 0, schema, bundle, events, events[0]["config"])
    assert policies.init.readout == "ship" and policies.init.two_stage is True
    assert policies.nets[2].readout == "ship" and policies.nets[2].two_stage is True

    # score_policy returns exact two-stage log-probabilities on a ship frame.
    b = layout.Builder(schema, situation=0)
    g = b.record("global")
    ps = b.record("player_ship", name=1, owner=g)
    es = b.record("enemy_ship", name=2, owner=g)
    b.candidate("advance_short")
    b.candidate("advance_medium")
    b.candidate("move", first=ps, second=es)
    seen = model.see([b.frame()], schema)
    with torch.no_grad():
        got_lp, got_top = replay_dlogp.score_policy(policies.nets[2], seen)
        want_lp = policies.nets[2].policy_and_values(seen).log_p.double()
    assert torch.allclose(got_lp, want_lp, atol=1e-6)
    assert got_top == [int(want_lp.argmax(dim=-1).item())]

    # Refuses mismatched or missing architecture metadata loudly.
    with pytest.raises(ValueError, match="readout"):
        runner.load_checkpoint(
            ckpt_path, events[2], 0, bundle.bundle_id, schema.digest(), readout="mean", two_stage=True
        )
    with pytest.raises(ValueError, match="missing readout or two_stage"):
        stripped_ev = {k: v for k, v in events[2].items() if k not in ("readout", "two_stage")}
        runner.load_checkpoint(
            ckpt_path, stripped_ev, 0, bundle.bundle_id, schema.digest(), readout="ship", two_stage=True
        )
    with pytest.raises(ValueError, match="partial"):
        replay_dlogp.load_policies(args, 0, schema, bundle, events, {"updates": 2, "readout": "ship"})

    # Legacy checkpoint without readout/two_stage still loads cleanly under default ("mean", False).
    legacy_dir = tmp_path / "legacy"
    (legacy_dir / "weights").mkdir(parents=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        leg_net = model.Net(schema, width=128, layers=4, heads=4, priors=bundle)
    leg_state = {k: v.detach().cpu() for k, v in leg_net.state_dict().items()}
    leg_sha = runner._state_dict_hash(leg_state)
    leg_path = legacy_dir / "weights" / "ppo-ge0-p0.pt"
    leg_meta = {"schema_digest": schema.digest(), "bundle_id": bundle.bundle_id, "init_seed": 0, "sha256": leg_sha}
    torch.save({"state_dict": leg_state, **leg_meta}, leg_path)
    leg_events = [
        {"event": "launch", "exp": "leg", "config": {"updates": 2}},
        {"event": "training", "pair": 0, "arm": "ppo-ge0", "init_sha256": leg_sha},
        {
            "event": "checkpoint",
            "pair": 0,
            "arm": "ppo-ge0",
            "path": str(leg_path),
            "file_sha256": runner.file_hash(leg_path),
            **leg_meta,
        },
    ]
    leg_args = SimpleNamespace(**(vars(args) | {"state_dir": legacy_dir}))
    leg_policies = replay_dlogp.load_policies(leg_args, 0, schema, bundle, leg_events, leg_events[0]["config"])
    assert leg_policies.init.readout == "mean" and leg_policies.init.two_stage is False


def test_end_to_end_runner_train_arm_five_part_stack(tmp_path, monkeypatch):
    ppo.pin()
    bundle = _mini_bundle()
    schema = encode.schema(bundle, hidden=runner.HIDDEN_WIDTH)
    monkeypatch.setattr(
        runner,
        "Net",
        lambda sc, *, priors, readout="mean", two_stage=False, **_kw: model.Net(
            sc, width=16, layers=1, heads=2, priors=priors, readout=readout, two_stage=two_stage
        ),
    )

    def build_game_frame(*, enemy=True, hidden=True):
        b = layout.Builder(schema, situation=0)
        g = b.record("global")
        ps = b.record("player_ship", name=1, owner=g)
        if enemy:
            b.record("enemy_ship", name=2, owner=g)
        b.candidate("advance_short")
        b.candidate("move", first=ps)
        b.candidate("move", first=g)
        if hidden:
            b.hide([0.5] * runner.HIDDEN_WIDTH)
        return b.frame()

    f_es = build_game_frame(enemy=True, hidden=True)
    f_no_es = build_game_frame(enemy=False, hidden=True)

    class _RunEpisode:
        def __init__(self, spec):
            self.spec = spec
            self._t = 0

        def reset(self):
            if self.spec.seed == 10_290_001:
                return None, {"reason": "no_fight:empty", "win": None, "sim_frames": 0}
            return f_es, {}

        def step(self, pick):
            del pick
            self._t += 1
            if self._t == 1:
                return f_no_es, 0.0, {"sim_frames": 0, "win": None, "reason": ""}
            return None, 1.0, {"sim_frames": 10, "win": True, "reason": "destroyed"}

        def close(self):
            pass

    monkeypatch.setattr(runner.launcher, "append_summary", lambda *_a, **_kw: {"win": True, "outcome": "destroyed"})
    cfg = runner.Check2Config.looking_diagnostic(
        pairs=1,
        parents=1,
        parent_scan_limit=1,
        workers=2,
        decisions=4,
        updates=2,
        checkpoint_every=1,
        rate=1e-4,
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=2,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=2,
    )
    state = tmp_path / "state"
    runs = tmp_path / "runs"
    (state / "weights").mkdir(parents=True)
    runs.mkdir()
    exp = runner.Experiment(cfg, "five-e2e", state, runs, bundle, git="a" * 40, device=torch.device("cpu"))
    exp.started = exp.clock()
    exp.code = "test-code"
    exp.machine = "test-machine"
    exp.schema = schema
    exp.episode = _RunEpisode
    exp.train_arm(0)

    events = [json.loads(line) for line in (state / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    training_ev = next(e for e in events if e["event"] == "training")
    assert training_ev["readout"] == "ship" and training_ev["two_stage"] is True
    assert training_ev["whole_fight_gae"] is True and training_ev["wave_fights"] == 2
    assert training_ev["settings"]["separate_va_clip"] is True
    assert training_ev["settings"]["entropy_pk_detached"] is True
    assert training_ev["settings"]["micro_chunk"] == 2

    update_evs = [e for e in events if e["event"] == "update"]
    assert len(update_evs) == 2
    assert update_evs[0]["unstarted"] == 1 and update_evs[0]["completed"] == 2 and update_evs[0]["truncated"] == 0
    assert update_evs[0]["batch_decisions"] == 4 and update_evs[0]["cumulative_decisions"] == 4
    assert update_evs[1]["cumulative_decisions"] == 8
    for ev in update_evs:
        assert ev["n_frames_no_enemy_ship"] == 2
        for k in (
            "h_kind",
            "h_within",
            "grad_norm_backbone",
            "grad_norm_policy_head",
            "grad_norm_pol_bb",
            "grad_norm_v_a_head",
            "clip_pol_bb_steps",
            "clip_v_a_head_steps",
            "clip_combined_picker_steps",
            "clip_grader_steps",
            "total_picker_steps",
            "total_grader_steps",
            "step1_ratio_min",
            "step1_ratio_max",
            "step1_ratio_mean",
        ):
            assert k in ev and math.isfinite(ev[k])

    ckpt_ev = next(e for e in events if e["event"] == "checkpoint")
    snap_ev = next(e for e in events if e["event"] == "checkpoint_snapshot")
    assert ckpt_ev["readout"] == "ship" and ckpt_ev["two_stage"] is True
    assert snap_ev["readout"] == "ship" and snap_ev["two_stage"] is True
    assert "v_b_summary" in ckpt_ev

    # Verify training + snapshot + checkpoint audit passes cleanly and restores properly.
    errors = {"init": [], "ppo-ge0": [], "unexpected": []}
    runner._verify_training_and_checkpoints(
        state,
        events,
        cfg,
        errors,
        completed_pairs=1,
        expected_bundle_id=bundle.bundle_id,
        expected_schema_digest=schema.digest(),
    )
    assert not any(errors.values()), errors
    restored_net = exp.restored(0, "ppo-ge0")
    assert restored_net.readout == "ship" and restored_net.two_stage is True


# ---------------------------------------------------------------------------
# (l) Adversarial review regressions: K1-1, K2-1, K3-1..K3-6, LATER-6
# ---------------------------------------------------------------------------


def test_k1_1_two_stage_single_normalization_bit_exact_ratio_one():
    ppo.pin()
    schema = _ship_schema()
    frame = _build_frame(
        schema,
        candidates=(
            ("wait", 0, -1),
            ("move", 3, -1),
            ("move", 4, -1),
            ("fire", 1, 2),
            ("power_up", 3, -1),
            ("vent", 0, -1),
        ),
    )
    seen = model.see([frame], schema)
    hid = model.hide([frame], schema)

    # Pick a deterministic init where a second log_softmax would shift at least one float32 bit.
    net = None
    for seed in range(200):
        torch.manual_seed(seed)
        cand_net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
        with torch.no_grad():
            lp = cand_net.policy_and_values(seen, hid).log_p
            renorm, _ = model.spread(lp, seen.offered)
        if not torch.equal(lp, renorm):
            net = cand_net
            break
    assert net is not None, "could not find non-vacuous double-log_softmax rounding difference"

    with torch.no_grad():
        pv = net.policy_and_values(seen, hid)
        # replay_dlogp.score_policy matches pv.log_p.double() bit-for-bit without re-normalizing.
        rep_lp, _ = replay_dlogp.score_policy(net, seen)
        assert torch.equal(rep_lp, pv.log_p.double())

    # WholeFightCollector: stored log_p is bit-exact with pv.log_p, moved == 0.0, step1_ratio == 1.0.
    with check2_collect.WholeFightCollector(
        lambda s: _FakeFight(s, [frame, frame], [(0.0, 0, None, ""), (1.0, 5, True, "destroyed")]),
        [100],
        workers=1,
        draws=torch.Generator().manual_seed(3),
        on_episode_done=lambda _s: None,
    ) as wf:
        wf_batch = wf.collect(net, fights=1, gamma=1.0, lam=0.95)
    with torch.no_grad():
        wf_seen = wf_batch.seen.materialize()
        wf_lp = net.policy_and_values(wf_seen).log_p.gather(1, wf_batch.picks[:, None]).squeeze(-1)
    assert torch.equal(wf_batch.logs, wf_lp)
    assert ppo.moved(net, wf_batch) == 0.0
    net_upd = copy.deepcopy(net)
    diag = check2.update_paired(
        net_upd,
        ppo.optimizers(net_upd, 1e-4),
        wf_batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True, furthest=None),
        torch.Generator().manual_seed(0),
    )
    assert diag["step1_ratio_min"] == 1.0
    assert diag["step1_ratio_max"] == 1.0
    assert diag["step1_ratio_mean"] == 1.0

    # PersistentCollector & collect_paired_batch & ppo.Collector also store bit-exact single-normalized log_p.
    with check2_collect.PersistentCollector(
        lambda s: _FakeFight(s, [frame, frame], [(0.0, 1, None, ""), (1.0, 1, True, "destroyed")]),
        [200, 201],
        workers=1,
        draws=torch.Generator().manual_seed(4),
        on_episode_done=lambda _s: None,
    ) as pc:
        pc_batch = pc.collect(net, decisions=2, gamma=1.0, lam=0.95)
    with torch.no_grad():
        pc_lp = net.policy_and_values(pc_batch.seen).log_p.gather(1, pc_batch.picks[:, None]).squeeze(-1)
    assert torch.equal(pc_batch.logs, pc_lp)

    ep_pair = _FakeFight(300, [frame, frame], [(0.0, 1, None, ""), (1.0, 1, True, "destroyed")])
    pb = check2.collect_paired_batch(net, [ep_pair], decisions=2, horizon=2, draws=torch.Generator().manual_seed(5))
    with torch.no_grad():
        pb_lp = net.policy_and_values(pb.seen).log_p.gather(1, pb.picks[:, None]).squeeze(-1)
    assert torch.equal(pb.logs, pb_lp)

    class _ToyEnv:
        worth = 0.0

        def reset(self, _seed):
            return frame

        def step(self, _pick):
            return None, 1.0

    col = ppo.Collector([_ToyEnv()], seed=6).collect(net, steps=2, gamma=1.0)
    with torch.no_grad():
        col_lp = net.policy_and_values(col.seen).log_p.gather(1, col.picks[:, None]).squeeze(-1)
    assert torch.equal(col.logs, col_lp)

    # ppo.sample and check2.evaluate_episode(greedy=False) sample identically with single normalization.
    expected_pick = int(torch.multinomial(pv.log_p.exp().cpu(), 1, generator=torch.Generator().manual_seed(9)).item())
    vis_frame = layout.without_hidden(frame)
    assert ppo.sample(net, vis_frame, torch.Generator().manual_seed(9)) == expected_pick
    ev_ep = _FakeFight(400, [vis_frame], [(1.0, 1, True, "destroyed")])
    ev_ep.spec = SimpleNamespace(seed=400, expose_hidden=False)
    res = check2.evaluate_episode(net, ev_ep, greedy=False, draws=torch.Generator().manual_seed(9))
    assert res.decisions == 1


def test_k2_1_eval_rejects_frame_subclasses_on_reset_and_step(tmp_path, monkeypatch):
    import test_model

    ppo.pin()
    bundle = _mini_bundle()
    schema = encode.schema(bundle, hidden=runner.HIDDEN_WIDTH)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)

    b = layout.Builder(schema, situation=0)
    g = b.record("global")
    b.record("player_ship", name=1, owner=g)
    b.record("enemy_ship", name=2, owner=g)
    b.candidate("advance_short")
    clean = b.frame()

    class HiddenSubclass(layout.Frame):
        pass

    class LeakyPropertyFrame(layout.Frame):
        @property
        def situation(self):
            hid = object.__getattribute__(self, "hidden")
            return 1 if (hid is not None and float(hid[0]) > 0.0) else 0

        @situation.setter
        def situation(self, value):
            object.__setattr__(self, "_orig_situation", value)

    raw_hidden = np.ones(runner.HIDDEN_WIDTH, dtype=np.float32)
    sub_with_hidden = HiddenSubclass(**(clean.__dict__ | {"hidden": raw_hidden}))
    sub_leaky_prop = LeakyPropertyFrame(**(clean.__dict__ | {"hidden": raw_hidden}))
    assert sub_leaky_prop.situation == 1
    sub_clean = HiddenSubclass(**clean.__dict__)

    # Non-Frame NoHidden trap proxy must still pass without touching `.hidden`.
    trap_ep = _FakeFight(1, [test_model.NoHidden(clean)], [(1.0, 1, True, "destroyed")])
    trap_ep.spec = SimpleNamespace(seed=1, expose_hidden=False)
    assert check2.evaluate_episode(net, trap_ep).decisions == 1

    # evaluate_episode rejects every Frame subclass on both reset and step.
    for bad in (sub_with_hidden, sub_leaky_prop, sub_clean):
        ep_reset = _FakeFight(2, [bad], [(1.0, 1, True, "destroyed")])
        ep_reset.spec = SimpleNamespace(seed=2, expose_hidden=False)
        with pytest.raises(ValueError, match="subclass"):
            check2.evaluate_episode(net, ep_reset)

        ep_step = _FakeFight(3, [clean, bad], [(0.0, 1, None, ""), (1.0, 1, True, "destroyed")])
        ep_step.spec = SimpleNamespace(seed=3, expose_hidden=False)
        with pytest.raises(ValueError, match="subclass"):
            check2.evaluate_episode(net, ep_step)

    # Runner evaluate_folder rejects Frame subclasses on both reset and step.
    for phase, frames in (("reset", [sub_leaky_prop]), ("step", [clean, sub_with_hidden])):
        sub_dir = tmp_path / phase
        state = sub_dir / "state"
        runs = sub_dir / "runs"
        (state / "weights").mkdir(parents=True)
        runs.mkdir()
        cfg = runner.Check2Config.dry_run(parents=1, parent_scan_limit=1, workers=1, decisions=2, updates=1)
        exp = runner.Experiment(cfg, f"k2-{phase}", state, runs, bundle, git="a" * 40, device=torch.device("cpu"))
        exp.started = exp.clock()
        exp.code = "code"
        exp.machine = "mach"
        exp.schema = schema

        def _make_eval_ep(seq):
            class _EvalEp:
                def __init__(self, spec):
                    self.spec = spec
                    self._i = 0

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def send_reset(self):
                    pass

                def recv_reset(self):
                    return seq[0], {}

                def send_step(self, _pick):
                    pass

                def recv_step(self):
                    self._i += 1
                    if self._i < len(seq):
                        return seq[self._i], 0.0, {"sim_frames": 1, "win": None, "reason": ""}
                    return None, 1.0, {"sim_frames": 1, "win": True, "reason": "destroyed"}

            return _EvalEp

        exp.episode = _make_eval_ep(frames)
        fake_spec = SimpleNamespace(seed=1, expose_hidden=False, record_path=str(runs / "1.jsonl.gz"))
        monkeypatch.setattr(exp, "claim", lambda *_a, _r=runs, **_kw: (_r, "d" * 64))
        monkeypatch.setattr(runner.launcher, "make_branch_specs", lambda *_a, _s=fake_spec, **_kw: [_s])
        monkeypatch.setattr(exp, "restored", lambda *_a, **_kw: net)
        with pytest.raises(ValueError, match="subclass"):
            exp.evaluate_folder({"1": 0}, {"1": "w"}, "init", 0, 0)


def test_k3_1_and_k3_2_legacy_settings_launch_config_and_training_arch(tmp_path):
    prod = runner.Check2Config.production()
    dry = runner.Check2Config.dry_run()
    diag = runner.Check2Config.looking_diagnostic()
    for default_cfg in (dry, diag):
        ser_s = runner._serialized_settings(default_cfg)
        assert not (set(ser_s) & set(runner._FIVE_PART_SETTINGS_DEFAULTS))
    assert {k: runner._serialized_settings(prod)[k] for k in runner._FIVE_PART_SETTINGS_DEFAULTS} == {
        "separate_va_clip": True,
        "entropy_pk_detached": True,
        "micro_chunk": 64,
    }

    five_cfg = runner.Check2Config.looking_diagnostic(
        pairs=1,
        parents=1,
        parent_scan_limit=1,
        workers=2,
        decisions=4,
        updates=1,
        checkpoint_every=1,
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=2,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=4,
    )
    five_settings = runner._serialized_settings(five_cfg)
    assert five_settings["separate_va_clip"] is True
    assert five_settings["entropy_pk_detached"] is True
    assert five_settings["micro_chunk"] == 4

    def _run_collect(cfg, training_ev, update_ev):
        errs = {"init": [], "ppo-ge0": [], "unexpected": []}
        runner._collect_training_events([training_ev, update_ev], {(0, "ppo-ge0")}, cfg, errs)
        return errs

    legacy_settings = runner._serialized_settings(dry)
    base_train = {
        "event": "training",
        "pair": 0,
        "arm": "ppo-ge0",
        "init_sha256": "a" * 64,
        "settings": legacy_settings,
    }
    base_update = {
        "event": "update",
        "pair": 0,
        "arm": "ppo-ge0",
        "update": 1,
        "completed": 1,
        "rolled_back": False,
        "first_step_shortened": False,
    }
    dry_one = replace(dry, updates=1)

    # K3-1: legacy training.settings without the 3 keys passes; with exact-type defaults also passes.
    assert not any(_run_collect(dry_one, base_train, base_update).values())
    with_defaults = base_train | {"settings": legacy_settings | runner._FIVE_PART_SETTINGS_DEFAULTS}
    assert not any(_run_collect(dry_one, with_defaults, base_update).values())

    # K3-1: wrong value, wrong type (0 for bool), or partial 5-part settings keys fail.
    for bad_extra in (
        {"separate_va_clip": True, "entropy_pk_detached": False, "micro_chunk": None},
        {"separate_va_clip": 0, "entropy_pk_detached": False, "micro_chunk": None},
        {"separate_va_clip": False},
    ):
        bad_ev = base_train | {"settings": legacy_settings | bad_extra}
        errs = _run_collect(dry_one, bad_ev, base_update)
        assert any("unexpected settings" in m for m in errs["ppo-ge0"]), bad_extra

    # K3-2: default config accepts full default arch keys, rejects partial, wrong value, and wrong type.
    full_default_arch = base_train | runner._TRAINING_ARCH_DEFAULTS
    assert not any(_run_collect(dry_one, full_default_arch, base_update).values())
    for bad_arch in (
        {"readout": "mean"},
        runner._TRAINING_ARCH_DEFAULTS | {"whole_fight_gae": True},
        runner._TRAINING_ARCH_DEFAULTS | {"two_stage": 0},
    ):
        errs = _run_collect(dry_one, base_train | bad_arch, base_update)
        assert any("architecture metadata" in m for m in errs["ppo-ge0"]), bad_arch

    # K3-2: verify_state_from_disk rejects tampered launch["config"] (whole_fight_gae: True -> False, type int vs bool).
    state = tmp_path / "state"
    state.mkdir()
    good_cfg = runner._serialized_config(five_cfg)
    for tampered_cfg in (good_cfg | {"whole_fight_gae": False}, good_cfg | {"two_stage": 1}):
        rows = [
            {"event": "launch", "exp": "e", "config": tampered_cfg},
            {"event": "selected", "parent_manifest_sha256": "b" * 64, "bundle_id": "x", "schema_digest": "y"},
        ]
        (state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        errs = runner.verify_state_from_disk(state, five_cfg, "e", {"1": 0})
        assert any("launch event config" in m for m in errs["unexpected"]), tampered_cfg


def test_k3_3_verify_pair_updates_rejects_tampered_whole_fight_and_five_part_counters():
    wf_cfg = runner.Check2Config.dry_run(updates=2, workers=2, decisions=4, whole_fight_gae=True, wave_fights=2)
    u1 = {
        "event": "update",
        "pair": 0,
        "arm": "ppo-ge0",
        "update": 1,
        "completed": 2,
        "wins": 1,
        "truncated": 0,
        "batch_decisions": 5,
        "cumulative_decisions": 5,
        "n_frames_no_enemy_ship": 1,
        "rolled_back": False,
        "first_step_shortened": False,
    }
    u2 = u1 | {"update": 2, "wins": 2, "batch_decisions": 4, "cumulative_decisions": 9, "n_frames_no_enemy_ship": 0}
    errs_ok = {"ppo-ge0": []}
    runner._verify_pair_updates(0, [u1, u2], wf_cfg, errs_ok)
    assert not errs_ok["ppo-ge0"]

    # Astra's exact tampered record + each violated field independently.
    bad_u1_cases = (
        {"completed": 0, "wins": 27, "truncated": 51, "batch_decisions": -3, "cumulative_decisions": -4},
        {"completed": 1},
        {"completed": 3},
        {"truncated": 1},
        {"truncated": False},
        {"wins": -1},
        {"wins": 3},
        {"wins": True},
        {"batch_decisions": 1},
        {"batch_decisions": -3},
        {"cumulative_decisions": 6},
        {"n_frames_no_enemy_ship": -1},
        {"n_frames_no_enemy_ship": 6},
        {"n_frames_no_enemy_ship": False},
    )
    for patch in bad_u1_cases:
        errs = {"ppo-ge0": []}
        runner._verify_pair_updates(0, [u1 | patch, u2], wf_cfg, errs)
        assert errs["ppo-ge0"], f"expected error for patch={patch}"

    # Non-whole-fight 5-part mode requires exact batch_decisions == decisions, cumulative sum, valid no_es.
    fp_cfg = runner.Check2Config.dry_run(updates=2, workers=2, decisions=4, readout="ship")
    f1 = u1 | {"completed": 1, "truncated": 1, "batch_decisions": 4, "cumulative_decisions": 4}
    f2 = f1 | {"update": 2, "cumulative_decisions": 8}
    errs_fp = {"ppo-ge0": []}
    runner._verify_pair_updates(0, [f1, f2], fp_cfg, errs_fp)
    assert not errs_fp["ppo-ge0"]
    for patch in (
        {"batch_decisions": 5, "cumulative_decisions": 5},
        {"cumulative_decisions": 3},
        {"n_frames_no_enemy_ship": 5},
    ):
        errs = {"ppo-ge0": []}
        runner._verify_pair_updates(0, [f1 | patch, f2], fp_cfg, errs)
        assert errs["ppo-ge0"], f"expected error for non-wf patch={patch}"


def test_k3_4_and_k3_5_truthful_stated_and_seed_slice_capacity():
    # K3-4: default looking-diagnostic stated is bit-identical to legacy constant.
    legacy = runner.Check2Config.looking_diagnostic()
    assert legacy.stated == runner.LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION | {"kind": "looking", "block": None}

    # K3-4: whole_fight_gae looking-diagnostic stated omits D=512 and reports actual wave_fights & updates.
    wf_cfg = runner.Check2Config.looking_diagnostic(
        updates=120,
        checkpoint_every=40,
        readout="ship",
        two_stage=True,
        whole_fight_gae=True,
        wave_fights=4,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
    )
    wf_stated = wf_cfg.stated
    assert wf_stated["kind"] == "looking" and wf_stated["block"] is None and wf_stated["direction"] == "higher"
    joined = " ".join(v for v in wf_stated.values() if isinstance(v, str))
    assert "D=512" not in joined
    assert "wave_fights=4" in joined and "4 complete non-truncated fights/update" in joined
    assert "U=120" in joined

    # K3-4: non-whole-fight 5-part looking-diagnostic records actual decisions D=256 and U=50.
    p_cfg = runner.Check2Config.looking_diagnostic(updates=50, decisions=256, readout="ship")
    p_joined = " ".join(v for v in p_cfg.stated.values() if isinstance(v, str))
    assert "D=512" not in p_joined and "D=256" in p_joined and "U=50" in p_joined

    # K3-5: upfront seed-slice capacity check for whole_fight_gae.
    with pytest.raises(ValueError, match="slice_size"):
        runner.Check2Config.looking_diagnostic(whole_fight_gae=True, wave_fights=20, updates=1000, slice_size=10_000)
    boundary = runner.Check2Config.looking_diagnostic(
        whole_fight_gae=True, wave_fights=10, updates=1000, slice_size=10_000
    )
    assert boundary.updates * runner._effective_wave_fights(boundary) == boundary.slice_size
    with pytest.raises(ValueError, match="slice_size"):
        runner.Check2Config.looking_diagnostic(whole_fight_gae=True, wave_fights=10, updates=1000, slice_size=9_999)


def test_k3_6_persistent_collector_no_enemy_ship_not_overcounted_by_bootstraps():
    ppo.pin()
    schema = _ship_schema()
    net = model.Net(schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    f_no_es = _build_frame(schema, enemy_ships=0, candidates=(("wait", 0, -1), ("move", 2, -1)))
    # Unfinished fight: reset returns f_no_es, step 1 returns f_no_es (triggers both V_A & V_B bootstraps).
    with check2_collect.PersistentCollector(
        lambda s: _FakeFight(s, [f_no_es, f_no_es], [(0.0, 1, None, ""), (1.0, 1, True, "destroyed")]),
        [77],
        workers=1,
        draws=torch.Generator().manual_seed(0),
        on_episode_done=lambda _s: None,
    ) as collector:
        batch = collector.collect(net, decisions=1, gamma=1.0, lam=0.95)
    assert batch.truncated == 1 and batch.completed == 0
    assert batch.no_enemy_ship_frames == 1


def test_later_6_moved_chunks_packed_seen_by_default(monkeypatch):
    ppo.pin()
    schema = _ship_schema()
    torch.manual_seed(13)
    net = model.Net(schema, width=8, layers=1, heads=2, readout="ship", two_stage=True)
    frame = _build_frame(schema)
    packed = (layout.pack_frame(frame),) * (ppo.DEFAULT_PACKED_MOVE_CHUNK + 44)
    seen = model.PackedSeen(packed, schema)
    hid = model.PackedHidden(packed, schema)
    with torch.no_grad():
        lp = net.policy_and_values(model.see([frame], schema)).log_p[0, 0].item()
    n = len(packed)
    batch = SimpleNamespace(
        seen=seen,
        hidden=hid,
        picks=torch.zeros(n, dtype=torch.long),
        logs=torch.full((n,), lp - 0.125, dtype=torch.float32),
        rewards=torch.zeros(n, 1),
    )

    slice_sizes = []
    real_take = model.PackedSeen.take

    def spy_take(self, rows):
        chosen = model._select_packed(self.frames, rows)
        slice_sizes.append(len(chosen))
        return real_take(self, rows)

    monkeypatch.setattr(model.PackedSeen, "materialize", lambda _self: pytest.fail("materialize() must not be called"))
    monkeypatch.setattr(model.PackedSeen, "take", spy_take)

    far_default = ppo.moved(net, batch, chunk=None)
    assert slice_sizes == [ppo.DEFAULT_PACKED_MOVE_CHUNK, 44]
    far_chunked = ppo.moved(net, batch, chunk=64)
    assert abs(far_default - far_chunked) < 1e-6
    assert abs(far_default - (-0.125)) < 1e-6


def test_k3_2_legacy_launch_config_and_numeric_rate_equality(tmp_path):
    # Pre-u1000 (26ee6d4-style) default looking-diagnostic omits checkpoint_every.
    diag = runner.Check2Config.looking_diagnostic(pairs=1, updates=2, learning_first=10_290_001, rate=1.0)
    legacy_diag_cfg = {k: v for k, v in runner._serialized_config(diag).items() if k != "checkpoint_every"}
    assert runner._valid_launch_config(legacy_diag_cfg, diag)
    # Numeric int/float equality for rate (rate=1 saved vs rate=1.0 validated) in both launch config and settings.
    assert runner._valid_launch_config(runner._serialized_config(diag) | {"rate": 1}, diag)
    assert runner._valid_launch_config(legacy_diag_cfg | {"rate": 1}, diag)
    assert runner._valid_training_settings(runner._serialized_settings(diag) | {"rate": 1}, diag)
    # Reject bool and nonfinite rates.
    for bad_rate in (True, False, float("nan"), float("inf")):
        assert not runner._valid_launch_config(runner._serialized_config(diag) | {"rate": bad_rate}, diag)
        assert not runner._valid_training_settings(runner._serialized_settings(diag) | {"rate": bad_rate}, diag)
    # Present checkpoint_every still requires strict int equality.
    assert not runner._valid_launch_config(runner._serialized_config(diag) | {"checkpoint_every": 50}, diag)
    assert not runner._valid_launch_config(runner._serialized_config(diag) | {"checkpoint_every": True}, diag)
    # Extra unknown key or partial 5-part key rejected.
    assert not runner._valid_launch_config(legacy_diag_cfg | {"readout": "mean"}, diag)
    assert not runner._valid_launch_config(legacy_diag_cfg | {"extra": 1}, diag)

    # Pre-f7af4c2 dry-run runs serialized default rate=3e-5.
    dry_base = runner._serialized_config(runner.Check2Config.dry_run())
    assert runner._valid_launch_config(dry_base | {"rate": 3e-5}, runner.Check2Config.dry_run())
    assert not runner._valid_launch_config(dry_base | {"rate": 1e-4}, runner.Check2Config.dry_run())
    assert not runner._valid_launch_config(dry_base | {"rate": True}, runner.Check2Config.dry_run())
    assert not runner._valid_launch_config(dry_base | {"readout": "mean"}, runner.Check2Config.dry_run())
    # Production serializes its own rate (1e-4) and refuses the legacy 3e-5, a missing rate, or any stack change.
    prod_cfg = runner.Check2Config.production()
    prod_base = runner._serialized_config(prod_cfg)
    assert runner._valid_launch_config(prod_base, prod_cfg)
    assert runner._valid_launch_config(prod_base | {"rate": 0.0001}, prod_cfg)
    for forged in (
        prod_base | {"rate": 3e-5},
        prod_base | {"rate": True},
        {k: v for k, v in prod_base.items() if k != "rate"},
        prod_base | {"readout": "mean"},
        prod_base | {"updates": 200},
        prod_base | {"checkpoint_every": None},
    ):
        assert not runner._valid_launch_config(forged, prod_cfg)

    # 5-part looking-diagnostic does NOT allow omitting checkpoint_every or tampering whole_fight_gae.
    five = runner.Check2Config.looking_diagnostic(
        pairs=1, updates=2, checkpoint_every=1, whole_fight_gae=True, wave_fights=2, rate=1.0
    )
    five_ser = runner._serialized_config(five)
    assert runner._valid_launch_config(five_ser | {"rate": 1}, five)
    assert not runner._valid_launch_config({k: v for k, v in five_ser.items() if k != "checkpoint_every"}, five)
    assert not runner._valid_launch_config(five_ser | {"whole_fight_gae": False}, five)

    # The on-disk verifier accepts the 26ee6d4-style config only after a legacy update.
    state = tmp_path / "state"
    state.mkdir()
    prefix = [
        {"event": "launch", "exp": "leg", "config": legacy_diag_cfg | {"rate": 1}},
        {"event": "selected", "parent_manifest_sha256": "b" * 64, "bundle_id": "x", "schema_digest": "y"},
    ]
    update = {"event": "update", "pair": 0, "arm": "ppo-ge0", "update": 1, "completed": 1}
    for rows, expect_config_error in ((prefix, True), ([*prefix, update], False)):
        (state / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        errs = runner.verify_state_from_disk(state, diag, "leg", {"1": 0})
        assert any("launch event config" in m for m in errs["unexpected"]) == expect_config_error, errs["unexpected"]


def test_k3_3_fixed_decision_five_part_update_counter_bounds():
    fp_cfg = runner.Check2Config.dry_run(updates=1, workers=1, decisions=4, whole_fight_gae=False, micro_chunk=2)
    valid = {
        "event": "update",
        "pair": 0,
        "arm": "ppo-ge0",
        "update": 1,
        "completed": 2,
        "wins": 1,
        "truncated": 1,
        "batch_decisions": 4,
        "cumulative_decisions": 4,
        "n_frames_no_enemy_ship": 0,
        "rolled_back": False,
        "first_step_shortened": False,
    }
    errs_ok = {"ppo-ge0": []}
    runner._verify_pair_updates(0, [valid], fp_cfg, errs_ok)
    assert not errs_ok["ppo-ge0"]

    for patch in (
        {"completed": 0, "wins": 27, "truncated": 51},
        {"wins": True},
        {"wins": -1},
        {"wins": 3},
        {"truncated": -1},
        {"truncated": 2},
        {"truncated": True},
        {"completed": 5},
    ):
        errs = {"ppo-ge0": []}
        runner._verify_pair_updates(0, [valid | patch], fp_cfg, errs)
        assert errs["ppo-ge0"], f"expected error for fixed-decision patch={patch}"


def test_k3_new_five_part_looking_diagnostic_requires_reward_version_two(tmp_path):
    from ftlenv import kinds
    from ftlenv import runner as game_runner

    def write_eval_folder(folder, *, stated, include_rv, rv=2, reward=1.0):
        folder.mkdir(parents=True)
        whole = "a" * 64
        mark = {"seed": 71, "index": 0, "at": 2, "whole": whole, "kind": kinds.MIXED, "mix": "k"}
        fixture = {"branch": mark}
        manifest = {
            "stated": stated,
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
            "reward": reward,
            "fixture": fixture,
        }
        if include_rv:
            summary["reward_version"] = rv
        rec_path = folder / "71.jsonl.gz"
        with game_runner.open_record(rec_path, fixture) as log:
            log.write(json.dumps({"raw": {"seed": 71}, "n": 0}) + "\n")
            log.write(json.dumps({"summary": summary}) + "\n")
        runner.launcher.append_summary(folder, rec_path)
        return digest, whole

    # Direct read_arm_from_disk rejects missing reward_version for 5-part looking-diagnostic configs.
    for label, cfg in (
        (
            "two_stage",
            runner.Check2Config.looking_diagnostic(
                pairs=1, parents=1, parent_scan_limit=1, updates=1, checkpoint_every=1, two_stage=True
            ),
        ),
        (
            "whole_fight",
            runner.Check2Config.looking_diagnostic(
                pairs=1,
                parents=1,
                parent_scan_limit=1,
                updates=1,
                checkpoint_every=1,
                whole_fight_gae=True,
                wave_fights=2,
            ),
        ),
    ):
        d_miss = tmp_path / f"{label}-miss"
        digest, whole = write_eval_folder(d_miss, stated=cfg.stated, include_rv=False, reward=1)
        wins, errs = runner.read_arm_from_disk(
            d_miss, {71: 2}, digest, cfg.stated, "init", 0, pair=0, wholes={71: whole}
        )
        assert wins.tolist() == [0] and len(errs) == 1 and "missing reward version" in errs[0]

        d_ok = tmp_path / f"{label}-ok"
        digest_ok, whole_ok = write_eval_folder(d_ok, stated=cfg.stated, include_rv=True, rv=2, reward=0.75)
        wins_ok, errs_ok = runner.read_arm_from_disk(
            d_ok, {71: 2}, digest_ok, cfg.stated, "init", 0, pair=0, wholes={71: whole_ok}
        )
        assert wins_ok.tolist() == [1] and not errs_ok

        d_bad_rv = tmp_path / f"{label}-badrv"
        digest_b, whole_b = write_eval_folder(d_bad_rv, stated=cfg.stated, include_rv=True, rv=1, reward=0.75)
        wins_b, errs_b = runner.read_arm_from_disk(
            d_bad_rv, {71: 2}, digest_b, cfg.stated, "init", 0, pair=0, wholes={71: whole_b}
        )
        assert wins_b.tolist() == [0] and len(errs_b) == 1

    # judge_from_disk also rejects missing reward_version on a 5-part looking-diagnostic folder.
    j_cfg = runner.Check2Config.looking_diagnostic(
        pairs=1, parents=1, parent_scan_limit=1, updates=1, checkpoint_every=1, two_stage=True
    )
    runs_dir = tmp_path / "runs"
    init_folder = runs_dir / runner.eval_name("exp", "init", 0, 0)
    digest_j, whole_j = write_eval_folder(init_folder, stated=j_cfg.stated, include_rv=False, reward=1)
    judged = runner.judge_from_disk(j_cfg, runs_dir, "exp", {71: 2}, {init_folder.name: digest_j}, wholes={71: whole_j})
    assert judged["faults"] >= 1
    assert any("missing reward version" in m for m in judged["errors"]["init"])

    # Legacy v1 LOOKING_DIAGNOSTIC_CRITERION binary-reward folder without reward_version still loads via direct call.
    v1_stated = runner.LOOKING_DIAGNOSTIC_CRITERION | {"kind": "looking", "block": None}
    d_v1 = tmp_path / "v1"
    digest_v1, whole_v1 = write_eval_folder(d_v1, stated=v1_stated, include_rv=False, reward=1)
    wins_v1, errs_v1 = runner.read_arm_from_disk(
        d_v1, {71: 2}, digest_v1, v1_stated, "init", 0, pair=0, wholes={71: whole_v1}
    )
    assert wins_v1.tolist() == [1] and not errs_v1
