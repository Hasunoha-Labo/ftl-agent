"""Visible crew orders, their joint policy odds and the two learnable adjustments."""

import copy
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ftlenv import candidates, visible
from test_fullgame import synthetic_bundle

from learn import encode, fullgame_runner, layout, model, ppo
from learn.fight import FULLGAME_HIDDEN_WIDTH
from learn.repair import (
    CLONEBAY,
    DOORS,
    ENGINES,
    HEALTH_BAR,
    MEDBAY,
    OXYGEN,
    OXYGEN_LOW_STRIPE,
    SHIELDS,
    TILE_PIXELS,
    WEAPONS,
    all_crew_signals,
    atmosphere_safety_signals,
    crew_signals,
    crew_survival_signals,
    dark_clean_airlock_signals,
    economy_guidance_signals,
    fire_vent_signals,
    is_frame_unready,
    loot_wait_frame_flags,
    medbay_power_signals,
    o2_broken_flags,
    pre_jump_readiness_hold_flags,
    repair_signals,
    spare_power_signals,
    survival_economy_crew_signals,
    survival_economy_spare_power_signals,
    tactical_crew_signals,
    waste_guard_signals,
)
from learn.route import fleet_gated_routing, fleet_safe_routing, survival_economy_routing
from tests.test_visible import door, ship, situated


@pytest.fixture
def setup():
    bundle = synthetic_bundle(oxygen=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    obs = visible.mask(situated(enemy=ship(name="Box", crew=[])))
    p = obs["player"]
    # Two crew in the damaged source, one currently repairing. The broken target is dark.
    p["crew"][0]["repairing"] = True
    p["crew"][1]["room"] = 0
    p["systems"][0]["health"] = 1
    p["systems"][1].update(room=7, health=0)
    p["rooms"][1].update(id=7, visible=False, oxygen=None, fires=None, breaches=None)
    p["rooms"].append(dict(p["rooms"][0], id=8))
    moves = [(1, 7), (0, 8), (0, 7), (0, 0), (1, 8)]
    offers = [{"type": "move", "crew": c, "room": room} for c, room in moves]
    offers.extend([{"type": "return_stations"}, {"type": "advance_event"}])
    available = list(candidates.candidates(obs))
    assert all(a in available for a in offers)

    def frame(player=p, actions=offers):
        return encode.encode_decision(obs | {"player": player}, actions, bundle, schema=schema).frame

    return bundle, schema, p, offers, frame


def test_independent_repair_markers_use_known_own_occupants_and_orders(setup):
    _, schema, p, offers, frame = setup

    def marked(**changes):
        flags = repair_signals([frame(p | changes)], schema, len(offers))[0]
        return tuple(np.flatnonzero(channel).tolist() for channel in flags.T)

    assert marked() == ([0, 2], [1, 2])
    worker, idle = p["crew"]
    source, target = p["systems"]
    mark = {"room": 7, "x": 0, "y": 0, "count": 1}
    assert marked(destinations=[mark | {"room": 8}]) == ([0, 2], [1, 2])
    for changes in (
        {"crew_count": None},
        {"crew_count": 3},
        {"crew": [worker, idle | {"room": None}]},
        {"crew": [worker, idle | {"room": 7}]},
        {"crew": [worker, idle | {"room": 7, "drone": True}], "crew_count": 1},
        {"destinations": None},
        {"destinations": [mark]},
        {"destinations": [mark | {"room": 99}]},
        {"systems": [source, target | {"health": None}]},
        {"systems": [source, target | {"health": target["max_health"]}]},
    ):
        assert marked(**changes) == ([], [1, 2])
    assert marked(crew=[worker | {"repairing": None}, idle]) == ([0, 2], [])
    assert marked(systems=[source | {"health": 2}, target]) == ([0, 2], [])
    assert marked(systems=[source, target | {"health": 1}]) == ([0, 2], [1, 2])
    assert marked(crew=[worker | {"controllable": False}, idle]) == ([0], [])
    assert marked(crew=[worker | {"drone": True}, idle], crew_count=1) == ([0], [])
    aboard = p | {"crew": [worker, idle | {"ship": 1, "repairing": True}]}
    mixed = frame(aboard, [offers[2], {"type": "move", "crew": 1, "room": 1}])
    assert repair_signals([mixed], schema, 2).tolist() == [[[0, 1], [0, 0]]]
    # A foreign destination must not look like a move away from the repair on our ship.
    own = frame()
    second = own.second.copy()
    second[2] = np.flatnonzero(own.kinds == schema.kind("enemy_room"))[0]
    assert not repair_signals([replace(own, second=second)], schema, len(offers))[0, 2].any()


def test_repair_joint_odds_entropy_and_learning(setup):
    bundle, schema, _, offers, frame = setup
    frames = [frame(), frame(actions=offers[-2:])]
    seen = model.see(frames, schema)
    assert seen.repair_signals[1].count_nonzero() == 0
    assert torch.equal(seen.repair_signals, model.Seen.join([model.see([f], schema) for f in frames]).repair_signals)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    with pytest.raises(ValueError):
        net.add_repair_crew()
    net.add_route_distance()
    old = net.scores(seen).detach()
    rng = torch.random.get_rng_state()
    net.add_repair_crew()
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        net.add_repair_crew()
    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    batch = SimpleNamespace(
        seen=model.PackedSeen(packed, schema),
        hidden=model.PackedHidden(packed, schema),
        picks=torch.tensor([0, 0]),
        rewards=torch.zeros(2),
    )
    hidden = batch.hidden.materialize()
    values = net.policy_and_values(batch.seen.materialize(), hidden)
    logs = values.log_p.detach()
    assert torch.equal(logs, net.scores(seen)) and torch.equal(logs, net(seen, hidden)[0])
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.equal(logs[1], old[1])
    assert torch.isneginf(logs[~seen.offered]).all()

    # Relative to an unmarked advance, both markers cancel. Include the other move and return orders.
    factors = torch.tensor([8.0, 1 / 8, 1, 1, 1, 1, 1])
    expected = (old[0] + factors.log()).log_softmax(0)
    torch.testing.assert_close(logs[0], expected)
    probs = expected.exp()
    kinds = torch.stack([probs[:5].sum(), probs[5], probs[6]])
    total = -(probs * expected).sum()
    kind = -(kinds * kinds.log()).sum()
    for actual, reference in zip(values[1:5], (total, kind, total - kind, total), strict=True):
        torch.testing.assert_close(actual[0], reference)
    head = net.repair_crew
    assert set(head.parameters()) <= set(net.param_groups().policy_head)
    # The move mass is detached only in the conditional entropy term, not in the kind entropy.
    bias = factors[:2].log().requires_grad_()
    tilted = (old[0] + seen.repair_signals[0] @ bias).softmax(0)
    mass = torch.stack([tilted[:5].sum(), tilted[5], tilted[6]])
    within = tilted[:5] / mass[0]
    regularizer = -(mass * mass.log()).sum() - mass[0].detach() * (within * within.log()).sum()
    grad = torch.autograd.grad(values.h_loss.sum(), head.bias, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(regularizer, bias)[0])
    values.graded.sum().backward()
    assert all(p.grad is None for p in head.parameters())

    # Reinforce the target-only move. Its own odds rise and the opposing marker loses weight.
    before = head.bias.detach().clone()
    batch.logs = logs[:, 0]
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([1.0, -1.0]),
        torch.zeros(2),
        torch.zeros(2),
    )
    assert head.bias[0] > before[0] and head.bias[1] < before[1]
    assert all(row.count_nonzero() for row in head.weight)
    restored = model.restore(model.checkpoint(net), schema, priors=bundle)
    assert torch.equal(restored.scores(seen), net.scores(seen))


def test_repair_crew_requires_explicit_conversion_of_bare_weights(setup):
    bundle, schema, _, _, frame = setup
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    seen = model.see([frame()], schema)
    legacy = model.checkpoint(net)
    assert legacy["version"] == 5 and "repair_crew" not in legacy
    assert torch.equal(net.scores(seen), model.restore(legacy, schema, priors=bundle).scores(seen))
    args = SimpleNamespace(
        room_links=None,
        route_distance=None,
        repair_crew=None,
        center_rooms=None,
        oxygen_response=None,
        mode="eval",
        dry_run=False,
    )
    old_config = {"room_links": True, "route_distance": True}
    for invalid in (False, 0, None, True):
        payload = {"model": legacy, "config": old_config | {"repair_crew": invalid}}
        with pytest.raises(ValueError, match="repair crew"):
            fullgame_runner._configure_architecture(args, net, payload, {})
    args.repair_crew = True
    with pytest.raises(ValueError):
        fullgame_runner._configure_architecture(args, net, {"model": legacy}, {})
    args.dry_run = True
    config = {}
    fullgame_runner._configure_architecture(args, net, {"model": legacy}, config)
    assert config["repair_crew"] is True
    enabled = model.checkpoint(net)
    assert enabled["version"] == 6 and enabled["repair_crew"] is True
    for bad in (legacy | {"repair_crew": True}, legacy | {"version": 6}, enabled | {"version": 5}):
        with pytest.raises(ValueError):
            model.restore(bad, schema, priors=bundle)
    for key in ("route_distance", "room_links"):
        with pytest.raises(ValueError):
            model.restore({k: v for k, v in enabled.items() if k != key}, schema, priors=bundle)


def test_centered_rooms_preserve_contrasts_and_project_gradients_from_zero(setup):
    bundle, schema, _, _, _ = setup
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    with pytest.raises(ValueError, match="requires repair crew"):
        net.add_center_rooms()
    net.add_repair_crew()

    def scene(rooms, owners):
        b = layout.Builder(schema)
        ship = b.record("player_ship")
        for _ in range(rooms):
            b.record("player_room", [None], owner=ship)
        for owner in owners:
            b.record("system", owner=owner)
        b.record("system", owner=ship)
        b.record("system")
        foreign = b.record("enemy_room")
        b.record("system", owner=foreign)
        if rooms:
            b.record("enemy_system", owner=1)
            b.record("crew", owner=1)
            b.record("destination", owner=1)
        b.candidate("advance_short")
        b.hide([1] * schema.hidden)
        return b.frame()

    cases = [(0, ()), (3, ()), (2, (1, 2)), (3, (2,)), (3, (1, 1, 2))]
    seen = model.see([scene(*case) for case in cases], schema)
    # A padded system would spuriously make an empty room equipped.
    seen.kinds[3, -1], seen.owners[3, -1] = schema.kind("system"), 1
    assert not seen.present[3, -1]
    own = torch.arange(seen.kinds.numel() * net.width).reshape(*seen.kinds.shape, net.width).float() / 1024
    weight = net.room_links["system"]
    with torch.no_grad():
        net.room_links["crew"].copy_(torch.eye(net.width))
        net.room_links["destination"].copy_(2 * torch.eye(net.width))
    baseline = net._link_rooms(seen, own, own).detach()
    rng = torch.random.get_rng_state()
    net.add_center_rooms()
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        net.add_center_rooms()
    initial = net._link_rooms(seen, own, own)
    assert torch.equal(initial, baseline)
    # The empty room receives one third of all three system messages, even at zero weights.
    children = own[-1, 4:7]
    grad = torch.autograd.grad(initial[-1, 3].sum(), weight)[0]
    torch.testing.assert_close(grad, children.mean(0).expand_as(weight))
    grad = torch.autograd.grad(net._link_rooms(seen, own, own)[-1, 1].sum(), weight)[0]
    torch.testing.assert_close(grad, (children[:2].sum(0) - children.sum(0) / 6).expand_as(weight))
    with torch.no_grad():
        weight.copy_(torch.eye(net.width))
        actual = net._link_rooms(seen, own, own)
        expected = baseline.clone()
        for i, (count, owners) in enumerate(cases):
            if not owners:
                continue
            sums = torch.zeros(count, net.width)
            for index, room in enumerate(owners, count + 1):
                sums[room - 1] += own[i, index]
            equipped = [r - 1 for r in set(owners)]
            centered = sums.clone()
            centered[equipped] -= sums[equipped].mean(0)
            centered += sums.mean(0)
            expected[i, 1 : 1 + count] += centered
            torch.testing.assert_close((actual[i] - baseline[i]).sum(0), sums.sum(0))
        torch.testing.assert_close(actual, expected)
        assert torch.equal(actual[:3], expected[:3])


def test_center_rooms_checkpoint_and_hidden_isolation(setup):
    bundle, schema, p, offers, frame = setup
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    with torch.no_grad():
        net.room_links["system"].copy_(torch.eye(net.width))
    old = model.checkpoint(net)
    config = {"room_links": True, "route_distance": True, "repair_crew": True}
    args = SimpleNamespace(
        room_links=None,
        route_distance=None,
        repair_crew=None,
        center_rooms=True,
        oxygen_response=None,
        mode="eval",
        dry_run=False,
    )
    for bad in (False, 1, True, None):
        with pytest.raises(ValueError, match="center rooms"):
            fullgame_runner._configure_architecture(
                args, net, {"model": old, "config": config | {"center_rooms": bad}}, {}
            )
    with pytest.raises(ValueError, match="only in training"):
        fullgame_runner._configure_architecture(args, net, {"model": old}, {})
    args.dry_run = True
    enabled = {}
    fullgame_runner._configure_architecture(args, net, {"model": old}, enabled)
    assert enabled == config | {"center_rooms": True}
    payload = model.checkpoint(net)
    assert payload["version"] == 7 and payload["center_rooms"] is True
    assert "center_rooms" not in old and old["version"] == 6
    for invalid in (
        old | {"center_rooms": True},
        old | {"version": 7},
        payload | {"version": 6},
        payload | {"repair_crew": False},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(invalid, schema, priors=bundle)
    frames = [frame(), frame(p | {"systems": p["systems"][:1]}, offers[-2:])]
    seen = model.see(frames, schema)
    hidden = model.hide([replace(f, hidden=np.ones(schema.hidden)) for f in frames], schema)
    scores = net.scores(seen)
    assert torch.equal(scores, net(seen, hidden)[0])
    assert torch.equal(scores, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.isneginf(scores[~seen.offered]).all()
    assert torch.equal(model.restore(payload, schema, priors=bundle).scores(seen), scores)
    assert not torch.equal(model.restore(old, schema, priors=bundle).scores(seen), scores)


@pytest.fixture
def oxygen(setup):
    bundle, schema, p, offers, frame = setup
    pilot, other = p["crew"]
    pilot.update(manning=True, repairing=False)
    other.update(manning=False)
    helm, life = p["systems"]
    helm.update(id=6, name="pilot", health=2, manned=1)
    life.update(id=2, name="oxygen", functioning=False)
    return bundle, schema, p, offers, frame


def test_oxygen_orders_require_visible_evidence(oxygen):
    _, schema, p, offers, frame = oxygen
    pilot, other = p["crew"]
    helm, life = p["systems"]
    mark = {"room": 7, "x": 0, "y": 0, "count": 1}

    def marked(actions=offers, **changes):
        flags = model.see([frame(p | changes, actions)], schema).oxygen_signals[0]
        return tuple(channel.nonzero().flatten().tolist() for channel in flags.T)

    none = ([], [], [])
    # The system is visible even when the room interior is dark. Pilot choice needs a real alternative.
    assert marked() == ([0, 2], [], [2])
    assert marked(offers[1:]) == ([1], [], [])
    assert marked(crew=[pilot, other | {"controllable": False}]) == ([2], [], [])
    assert marked(crew=[pilot, other | {"drone": True}], crew_count=1) == ([2], [], [])
    for changes in (
        {"crew": [pilot, other | {"manning": True}]},
        {"crew": [pilot, other | {"manning": None}]},
        {"systems": [helm | {"manned": 0}, life]},
        {"systems": [life]},
    ):
        assert marked(**changes) == ([0, 2], [], [])
    for changes in (
        {"crew_count": None},
        {"crew_count": 3},
        {"crew": [pilot, other | {"room": None}]},
        {"systems": [helm, life | {"health": None}]},
        {"systems": [helm, life | {"health": 1}]},
        {"systems": [helm, life | {"id": 3, "name": "system3"}]},
        {"systems": [helm]},
    ):
        assert marked(**changes) == marked(destinations=[mark], **changes) == none
    aboard = other | {"room": 7, "ship": 1, "repairing": True}
    assert marked([offers[2], offers[5]], crew=[pilot, aboard]) == none
    assert marked(destinations=None) == marked(destinations=[mark | {"room": 99}]) == none
    assert marked(destinations=[mark]) == ([], [5], [])
    assert marked(offers[:5], destinations=[mark]) == none
    for changes in ({"repairing": None}, {"repairing": False}, {"repairing": True, "drone": True}):
        member = other | {"room": 7} | changes
        assert marked(crew=[pilot, member], crew_count=2 - int(member["drone"]), destinations=[mark]) == none
    # Local work is direct evidence even without a complete list of destinations or any offered moves.
    working = other | {"room": 7, "repairing": True}
    assert marked(offers[-2:], crew=[pilot, working], destinations=None, crew_count=None) == ([], [0], [])


def test_oxygen_joint_and_conditional_odds_and_gradients(oxygen):
    bundle, schema, p, offers, frame = oxygen
    mark = {"room": 7, "x": 0, "y": 0, "count": 1}
    frames = [
        frame(),
        frame(p | {"destinations": [mark]}, offers[-2:]),
        frame(actions=offers[1:]),
        frame(actions=offers[-1:]),
    ]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    assert torch.equal(seen.oxygen_signals, joined.oxygen_signals)
    assert not seen.oxygen_signals[~seen.offered].any()
    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    hidden = model.PackedHidden(packed, schema).materialize()
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    with pytest.raises(ValueError):
        net.add_oxygen_response()
    net.add_center_rooms()
    old = net.scores(seen).detach()
    rng = torch.random.get_rng_state()
    net.add_oxygen_response()
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError):
        net.add_oxygen_response()
    values = net.policy_and_values(model.PackedSeen(packed, schema).materialize(), hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen)) and torch.equal(
        logs, net(seen, replace(hidden, values=-hidden.values))[0]
    )
    assert torch.isneginf(logs[~seen.offered]).all()
    assert torch.equal(logs[3], old[3])

    # Start with the full v7 joint distribution, including its existing learned repair odds.
    expected = old.exp()
    expected[0, [0, 2]] *= 8
    expected[1, 0] /= 8
    expected[2, 1] *= 8
    expected /= expected.sum(1, keepdim=True)
    dispatch = expected[0, [0, 2]]
    shifted = dispatch * torch.tensor([1.0, 1 / 8])
    expected[0, [0, 2]] = shifted * (dispatch.sum() / shifted.sum())
    torch.testing.assert_close(logs.exp(), expected)
    torch.testing.assert_close(logs.exp().sum(1), torch.ones(len(frames)))
    torch.testing.assert_close(values.h_total, torch.special.entr(expected).sum(1))
    head = net.oxygen_response
    assert set(head.parameters()) <= set(net.param_groups().policy_head)
    # No pilot preference may leak into the total dispatch mass or any unrelated candidate.
    ref = logs[0, 6]
    contrasts = [logs[0, [0, 2]].logsumexp(0) - ref, logs[1, 0] - logs[1, 1], logs[0, 2] - logs[0, 0]]
    for contrast, unit in zip(contrasts, torch.eye(3), strict=True):
        torch.testing.assert_close(torch.autograd.grad(contrast, head.bias, retain_graph=True)[0], unit)
    (logs[0, 2] + logs[1, 0] + values.h_loss.sum()).backward()
    for param in head.parameters():
        assert torch.isfinite(param.grad).all() and all(row.count_nonzero() for row in param.grad)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    with torch.no_grad():
        head.bias.zero_()
    torch.testing.assert_close(net.scores(seen), old)


def test_oxygen_response_requires_explicit_opt_in_on_centered_weights(oxygen):
    bundle, schema, _, _, frame = oxygen
    seen = model.see([frame()], schema)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    old = model.checkpoint(net)
    old_scores = net.scores(seen)
    assert net.oxygen_response is None and "oxygen_response" not in old and old["version"] == 7
    config = {"room_links": True, "route_distance": True, "repair_crew": True, "center_rooms": True}
    args = SimpleNamespace(**dict.fromkeys(config), oxygen_response=True, mode="eval", dry_run=False)
    for bad in (False, 1, True, None):
        with pytest.raises(ValueError, match="oxygen response"):
            fullgame_runner._configure_architecture(
                args, net, {"model": old, "config": config | {"oxygen_response": bad}}, {}
            )
    with pytest.raises(ValueError, match="only in training"):
        fullgame_runner._configure_architecture(args, net, {"model": old}, {})
    args.dry_run = True
    enabled = {}
    fullgame_runner._configure_architecture(args, net, {"model": old}, enabled)
    assert enabled == config | {"oxygen_response": True}
    payload = model.checkpoint(net)
    assert payload["version"] == 8 and payload["oxygen_response"] is True
    assert all(torch.equal(t, payload["state_dict"][key]) for key, t in old["state_dict"].items())
    for bad in (
        old | {"oxygen_response": True},
        old | {"version": 8},
        payload | {"version": 7},
        {k: v for k, v in payload.items() if k != "center_rooms"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    assert torch.equal(old_scores, model.restore(old, schema, priors=bundle).scores(seen))
    assert torch.equal(net.scores(seen), model.restore(payload, schema, priors=bundle).scores(seen))


@pytest.fixture
def survival():
    bundle = synthetic_bundle(oxygen=True, medbay=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    obs = visible.mask(situated(enemy=ship(name="Box", crew=[])))
    obs["can"]["save_stations"] = True
    obs["can"]["return_stations"] = True
    p = obs["player"]
    p["intruder_alert"] = False
    p["jumping"] = False
    # 4 lit rooms: room 0 (Piloting, 1x2=2 tiles), room 4 (Medbay, 2x1=2 tiles),
    # room 7 (Oxygen, 2x2=4 tiles), room 8 (empty, 2x2=4 tiles).
    r0 = dict(p["rooms"][0], id=0, w=35, h=70, system=6, visible=True, oxygen=26, fires=0, breaches=0)
    r4 = dict(r0, id=4, w=70, h=35, system=5)
    r7 = dict(r0, id=7, w=70, h=70, system=2)
    r8 = dict(r0, id=8, w=70, h=70, system=None)
    p["rooms"] = [r0, r4, r7, r8]
    helm = dict(
        p["systems"][0],
        id=6,
        name="pilot",
        room=0,
        health=2,
        max_health=2,
        power=1,
        functioning=True,
        manned=0,
        on_fire=False,
        breached=False,
    )
    med = dict(helm, id=5, name="medbay", room=4)
    life = dict(helm, id=2, name="oxygen", room=7)
    p["systems"] = [helm, med, life]
    c0 = dict(
        p["crew"][0],
        id=0,
        room=8,
        ship=0,
        drone=False,
        controllable=True,
        repairing=False,
        fighting=False,
        manning=False,
        health_bar=49,
    )
    c1 = dict(c0, id=1, room=7, name="crew1", box=2)
    c2 = dict(c0, id=2, room=8, name="crew2", box=3)
    p["crew"] = [c0, c1, c2]
    p["crew_count"] = 3
    p["destinations"] = []
    # Fixed offer list: moves for crew 0, 1, 2 to rooms 0, 4, 7, 8 (12 moves), then save, return, advance.
    offers = [{"type": "move", "crew": c, "room": r} for c in (0, 1, 2) for r in (0, 4, 7, 8)]
    offers.extend([{"type": "save_stations"}, {"type": "return_stations"}, {"type": "advance_event"}])
    available = list(candidates.candidates(obs))
    assert all(a in available for a in offers)
    enemy_base = copy.deepcopy(obs["enemy"])

    def frame(player=None, enemy=..., actions=offers):
        pl = copy.deepcopy(p) if player is None else player
        en = None if enemy is ... else enemy
        return encode.encode_decision(obs | {"player": pl, "enemy": en}, actions, bundle, schema=schema).frame

    return bundle, schema, p, enemy_base, offers, frame


def test_crew_survival_constants_and_helm_channels(survival):
    _, schema, p, _, offers, frame = survival
    assert HEALTH_BAR == visible.HEALTH_BAR == 49
    assert MEDBAY == 5
    assert OXYGEN_LOW_STRIPE == 2
    assert TILE_PIXELS == 35

    def marked(actions=offers, enemy=..., **changes):
        pl = copy.deepcopy(p) | changes
        f = frame(pl, enemy=enemy, actions=actions)
        r, o, s = all_crew_signals([f], schema, len(actions))
        assert s.dtype == np.float32 and s.shape == (1, len(actions), 6)
        r2, o2 = crew_signals([f], schema, len(actions))
        assert np.array_equal(r, r2) and np.array_equal(o, o2)
        assert np.array_equal(r, repair_signals([f], schema, len(actions)))
        assert np.array_equal(s, crew_survival_signals([f], schema, len(actions)))
        return tuple(np.flatnonzero(ch).tolist() for ch in s[0].T)

    # Offer indices: crew 0 -> [0:r0, 1:r4, 2:r7, 3:r8], crew 1 -> [4:r0, 5:r4, 6:r7, 7:r8],
    # crew 2 -> [8:r0, 9:r4, 10:r7, 11:r8], 12:save_stations, 13:return_stations, 14:advance_event.
    # Baseline: helm unmanned, empty, safe; all 3 crew healthy outside helm -> staff_helm (0, 4, 8), save (12).
    assert marked() == ([0, 4, 8], [], [12], [], [], [])

    r0, r4, r7, r8 = p["rooms"]
    helm, med, life = p["systems"]
    c0, c1, c2 = p["crew"]

    # Dark helm room is allowed to be staffed (nebula/sensors off) and still triggers save_unmanned_helm.
    dark_r0 = r0 | {"visible": False, "oxygen": None, "fires": None, "breaches": None}
    dark_helm = helm | {"on_fire": None, "breached": None}
    assert marked(rooms=[dark_r0, r4, r7, r8], systems=[dark_helm, med, life]) == ([0, 4, 8], [], [12], [], [], [])

    # Visibly hazardous helm blocks staff_helm (Ch 0), while save_unmanned_helm (Ch 2) still fires.
    for room_chg, sys_chg in (
        ({}, {"on_fire": True}),
        ({}, {"breached": True}),
        ({"fires": 1}, {}),
        ({"breaches": 1}, {}),
        ({"oxygen": OXYGEN_LOW_STRIPE}, {}),
    ):
        assert marked(rooms=[r0 | room_chg, r4, r7, r8], systems=[helm | sys_chg, med, life]) == (
            [],
            [],
            [12],
            [],
            [],
            [],
        )
    # Oxygen strictly above OXYGEN_LOW_STRIPE (3) is NOT visibly hazardous.
    assert marked(rooms=[r0 | {"oxygen": OXYGEN_LOW_STRIPE + 1}, r4, r7, r8]) == ([0, 4, 8], [], [12], [], [], [])

    # Helm manned, broken, unknown, or missing blocks Ch 0 and Ch 2.
    for sys_list in (
        [helm | {"manned": 1}, med, life],
        [helm | {"manned": None}, med, life],
        [helm | {"health": 0}, med, life],
        [helm | {"health": None}, med, life],
        [med, life],
    ):
        assert marked(systems=sys_list) == ([], [], [], [], [], [])
    # Duplicate PILOT system rows (mutated on Frame directly since encoder forbids duplicate handles) block Ch 0 & Ch 2.
    f_dup_helm = frame()
    sys_rows = np.flatnonzero(f_dup_helm.kinds == schema.kind("system"))
    id_slot = schema.fields[schema.kind("system")].index("id")
    dup_vals = f_dup_helm.values.copy()
    dup_vals[sys_rows[1], id_slot] = 6  # second system also has PILOT id
    assert not crew_survival_signals([replace(f_dup_helm, values=dup_vals)], schema, len(offers))[0, :, :3].any()

    # Human already in helm or destination inbound to helm blocks staff_helm; drone in helm does NOT block it.
    mark_helm = {"room": 0, "x": 0, "y": 0, "count": 1}
    assert marked(destinations=[mark_helm]) == ([], [], [12], [], [], [])
    assert marked(crew=[c0 | {"room": 0}, c1, c2]) == ([], [1, 2, 3], [12], [], [], [])
    # Drone in helm: human_occupied does NOT contain helm_room, so crew 1 and 2 still get staff_helm!
    assert marked(crew=[c0 | {"room": 0, "drone": True}, c1, c2], crew_count=2) == ([4, 8], [], [12], [], [], [])

    # Per-member exclusions on staff_helm: repairing, fighting, uncontrollable, drone,
    # still healing in safe medbay, or hurt (needs_heal) when medbay is usable.
    assert marked(crew=[c0 | {"repairing": True}, c1 | {"fighting": True}, c2]) == ([8], [], [12], [], [], [])
    assert marked(crew=[c0 | {"controllable": False}, c1, c2]) == ([4, 8], [], [12], [], [], [])
    assert marked(crew=[c0 | {"room": 4, "health_bar": 44}, c1, c2]) == ([4, 8], [], [12], [], [0, 2, 3], [13])
    assert marked(crew=[c0 | {"room": 4, "health_bar": 45}, c1, c2]) == ([0, 4, 8], [], [12], [], [], [])
    # Hurt crew eligible for medbay (noncombat <= 39; combat <= 24) excluded from staff_helm when medbay usable,
    # avoiding detour via helm before healing; allowed once above needs_heal threshold or when med unpowered.
    hostile_live = survival[3] | {"hostile": True, "destroyed": False}
    assert marked(crew=[c0 | {"health_bar": 24}, c1 | {"health_bar": 39}, c2]) == ([8], [], [12], [1, 5], [], [])
    assert marked(crew=[c0 | {"health_bar": 24}, c1 | {"health_bar": 40}, c2]) == ([4, 8], [], [12], [1], [], [])
    assert marked(
        enemy=hostile_live,
        crew=[c0 | {"health_bar": 24}, c1 | {"health_bar": 25}, c2],
    ) == ([4, 8], [], [12], [1], [], [])
    assert marked(
        crew=[c0 | {"health_bar": 24}, c1, c2], systems=[helm, med | {"power": 0, "functioning": False}, life]
    ) == ([0, 4, 8], [], [12], [], [], [])
    # UNKNOWN repairing or fighting (None) must NOT be treated as 0 (False) for staff_helm.
    assert marked(crew=[c0 | {"repairing": None}, c1 | {"fighting": None}, c2]) == ([8], [], [12], [], [], [])

    # Broken O2 & damaged-system walker protection: staff_helm must not pull walkers off broken O2 or damaged repairs.
    broken_o2 = [helm, med, life | {"health": 0}]
    # 1) Sole free crew with broken unoccupied O2: staff_helm suppressed so O2 repair isn't contested.
    assert marked(
        systems=broken_o2,
        crew=[c0 | {"room": 8}, c1 | {"room": 8, "repairing": True}, c2 | {"room": 8, "fighting": True}],
    ) == ([], [], [12], [], [], [])
    # 2) Two free crew with broken unoccupied O2 (not yet inbound): staff_helm still allowed for spare crew.
    assert marked(
        systems=broken_o2,
        crew=[c0 | {"room": 8}, c1 | {"room": 8}, c2 | {"room": 8, "repairing": True}],
    ) == ([0, 4], [], [12], [], [], [])
    # 3) Broken unoccupied O2 WITH inbound walker: staff_helm suppressed completely (marks are anonymous).
    assert marked(
        systems=broken_o2,
        crew=[c0 | {"room": 8}, c1 | {"room": 8}, c2 | {"room": 8}],
        destinations=[{"room": 7, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [12], [], [], [])
    # 4) Once someone enters broken O2 (oxygen in occupied), remaining free crew can staff helm again.
    assert marked(
        systems=broken_o2,
        crew=[c0 | {"room": 8}, c1 | {"room": 7, "repairing": True}, c2 | {"room": 8}],
    ) == ([0, 8], [], [12], [], [], [])
    # 5) Non-O2 damaged system with inbound walker: require spare staffers strictly above damaged_inbound.
    damaged_med = [helm, med | {"health": 1, "max_health": 2}, life]
    assert marked(
        systems=damaged_med,
        crew=[c0 | {"room": 8}, c1 | {"room": 8, "repairing": True}, c2 | {"room": 8, "fighting": True}],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [12], [], [], [])
    assert marked(
        systems=damaged_med,
        crew=[c0 | {"room": 8}, c1 | {"room": 8}, c2 | {"room": 8, "fighting": True}],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([0, 4], [], [12], [], [], [])
    # 6) Combined broken_o2_pending + damaged_inbound must not double-count walkers as spare crew for broken O2:
    #    with 2 free crew and 1 walking to damaged medbay, only 1 crew remains for broken O2 -> Ch 0 blocked;
    #    with 3 free crew and 1 walking to damaged medbay, 2 remain (> 1 + 1) -> Ch 0 allowed.
    broken_o2_and_damaged_med = [helm, med | {"health": 1, "max_health": 2}, life | {"health": 0}]
    assert marked(
        systems=broken_o2_and_damaged_med,
        crew=[c0 | {"room": 8}, c1 | {"room": 8}, c2 | {"room": 8, "fighting": True}],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [12], [], [], [])
    assert marked(
        systems=broken_o2_and_damaged_med,
        crew=[c0 | {"room": 8}, c1 | {"room": 8}, c2 | {"room": 8}],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([0, 4, 8], [], [12], [], [], [])
    # Invalid mark count (counts_complete=False) blocks staff_helm.
    assert marked(destinations=[{"room": 8, "x": 0, "y": 0, "count": 0}]) == ([], [], [12], [], [], [])

    # Incomplete roster blocks Ch 0 (staff_helm) and Ch 1 (abandon_helm), while Ch 2 (save_unmanned_helm) still fires!
    for incomplete in (
        {"crew_count": None},
        {"crew_count": 99},
        {"destinations": None},
        {"destinations": [{"room": 99, "x": 0, "y": 0, "count": 1}]},
        {"crew": [c0, c1, c2 | {"room": None}]},
    ):
        assert marked(**incomplete) == ([], [], [12], [], [], [])
    # Direct evidence for Ch 2 works even with ONLY save_stations + advance_event offered (zero moves) and crew aboard.
    aboard_crew = [c0, c1, c2 | {"ship": 1}]
    assert marked(actions=[offers[12], offers[14]], crew=aboard_crew, destinations=None, crew_count=None) == (
        [],
        [],
        [0],
        [],
        [],
        [],
    )

    # --- Ch 1 (abandon_helm) ---
    piloting = [c0 | {"room": 0, "manning": True}, c1, c2]
    manned_sys = [helm | {"manned": 1}, med, life]
    # Sole human in safe helm moving to rooms 4, 7, 8 -> indices 1, 2, 3.
    assert marked(crew=piloting, systems=manned_sys) == ([], [1, 2, 3], [], [], [], [])
    # 2 humans in helm -> NOT abandoning helm.
    assert marked(crew=[c0 | {"room": 0, "manning": True}, c1 | {"room": 0}, c2], systems=manned_sys) == (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    # 1 human + 1 drone in helm -> human_count_by_room == 1, so leaving STILL counts as abandon_helm!
    assert marked(
        crew=[c0 | {"room": 0, "manning": True}, c1 | {"room": 0, "drone": True}, c2],
        crew_count=2,
        systems=manned_sys,
    ) == ([], [1, 2, 3], [], [], [], [])
    # Unsafe or dark helm room blocks abandon_helm.
    for room_chg, sys_chg in (
        ({"visible": False, "oxygen": None, "fires": None, "breaches": None}, {"on_fire": None, "breached": None}),
        ({"oxygen": OXYGEN_LOW_STRIPE}, {}),
        ({"fires": 1}, {}),
        ({"breaches": 1}, {}),
        ({}, {"on_fire": True}),
        ({}, {"breached": True}),
    ):
        assert marked(
            crew=piloting, rooms=[r0 | room_chg, r4, r7, r8], systems=[helm | {"manned": 1} | sys_chg, med, life]
        ) == ([], [], [], [], [], [])
    # Intruder alert True or None blocks abandon_helm.
    for alert in (True, None):
        assert marked(crew=piloting, systems=manned_sys, intruder_alert=alert) == ([], [], [], [], [], [])
    # Moving to a damaged system room (room 7) or burning room (room 8) is NOT abandon_helm.
    assert marked(
        crew=piloting,
        rooms=[r0, r4, r7, r8 | {"fires": 1}],
        systems=[helm | {"manned": 1}, med, life | {"health": 1}],
    ) == ([], [1], [], [], [], [])
    # Retreating to powered medbay when hurt suppresses abandon_helm on medbay target (index 1) and fires Ch 3!
    assert marked(crew=[c0 | {"room": 0, "manning": True, "health_bar": 24}, c1, c2], systems=manned_sys) == (
        [],
        [2, 3],
        [],
        [1],
        [],
        [],
    )
    # Repairing pilot at hb=20 stays on repair (Ch 1 stays on 1); at hb=15 qualifies for retreat (Ch 3 fires).
    assert marked(crew=[c0 | {"room": 0, "repairing": True, "health_bar": 20}, c1, c2], systems=manned_sys) == (
        [],
        [1, 2, 3],
        [],
        [],
        [],
        [],
    )
    assert marked(crew=[c0 | {"room": 0, "repairing": True, "health_bar": 15}, c1, c2], systems=manned_sys) == (
        [],
        [2, 3],
        [],
        [1],
        [],
        [],
    )
    # Foreign target (enemy_room) never triggers abandon_helm.
    f_ab = frame(copy.deepcopy(p) | {"crew": piloting, "systems": manned_sys}, enemy=copy.deepcopy(survival[3]))
    second = f_ab.second.copy()
    second[3] = np.flatnonzero(f_ab.kinds == schema.kind("enemy_room"))[0]
    assert not crew_survival_signals([replace(f_ab, second=second)], schema, len(offers))[0, 3].any()


def test_crew_survival_medbay_channels_and_combat_hysteresis(survival):
    _, schema, p, enemy_base, offers, frame = survival
    r0, r4, r7, r8 = p["rooms"]
    helm, med, life = p["systems"]
    c0, c1, c2 = p["crew"]
    manned_sys = [helm | {"manned": 1}, med, life]

    def marked(actions=offers, enemy=..., **changes):
        pl = copy.deepcopy(p) | {"systems": manned_sys} | changes
        f = frame(pl, enemy=enemy, actions=actions)
        s = crew_survival_signals([f], schema, len(actions))[0]
        return tuple(np.flatnonzero(ch).tolist() for ch in s.T)

    # --- Combat vs noncombat HP hysteresis ---
    hostile_live = enemy_base | {"hostile": True, "destroyed": False}
    peaceful_ship = enemy_base | {"hostile": False, "destroyed": False}
    destroyed_ship = enemy_base | {"hostile": True, "destroyed": True}
    unknown_hostile = enemy_base | {"hostile": None, "destroyed": True}
    unknown_destroyed = enemy_base | {"hostile": False, "destroyed": None}

    # Noncombat cases: needs_heal <= 39 (40 False), still_healing <= 44 (45 False).
    for enemy_case in (..., peaceful_ship, destroyed_ship):
        # c0 in room 8 (outside medbay), c1 in room 4 (inside medbay), c2 in room 8 (not sole pilot).
        assert marked(
            enemy=enemy_case,
            crew=[c0 | {"room": 8, "health_bar": 39}, c1 | {"room": 4, "health_bar": 44}, c2 | {"room": 8}],
        ) == ([], [], [], [1], [4, 6, 7], [13])
        assert marked(
            enemy=enemy_case,
            crew=[c0 | {"room": 8, "health_bar": 40}, c1 | {"room": 4, "health_bar": 45}, c2 | {"room": 8}],
        ) == ([], [], [], [], [], [])

    # Combat & conservative unknown cases: needs_heal <= 24 (25 False), still_healing <= 34 (35 False).
    combat_cases = [
        (hostile_live, {}),
        (..., {"intruder_alert": True}),
        (..., {"jumping": True}),
        (..., {"jumping": None}),
        (..., {"intruder_alert": None}),
        (unknown_hostile, {}),
        (unknown_destroyed, {}),
    ]
    for enemy_case, pl_chg in combat_cases:
        assert marked(
            enemy=enemy_case,
            crew=[c0 | {"room": 8, "health_bar": 24}, c1 | {"room": 4, "health_bar": 34}, c2 | {"room": 8}],
            **pl_chg,
        ) == ([], [], [], [1], [4, 6, 7], [13])
        assert marked(
            enemy=enemy_case,
            crew=[c0 | {"room": 8, "health_bar": 25}, c1 | {"room": 4, "health_bar": 35}, c2 | {"room": 8}],
            **pl_chg,
        ) == ([], [], [], [], [], [])

    # health_bar == None or 0 never triggers healing channels.
    for bad_hb in (None, 0):
        assert marked(
            crew=[c0 | {"room": 8, "health_bar": bad_hb}, c1 | {"room": 4, "health_bar": bad_hb}, c2 | {"room": 8}]
        ) == ([], [], [], [], [], [])

    # --- Ch 3 (retreat_medbay) preconditions ---
    hurt_outside = [c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 7, "health_bar": 49}, c2 | {"room": 8}]
    # Dark medbay allows entering (Ch 3 fires), but blocks staying (Ch 4 & Ch 5 off).
    dark_r4 = r4 | {"visible": False, "oxygen": None, "fires": None, "breaches": None}
    dark_med = med | {"on_fire": None, "breached": None}
    assert marked(
        rooms=[r0, dark_r4, r7, r8],
        systems=[helm | {"manned": 1}, dark_med, life],
        crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
    ) == ([], [], [], [1], [], [])
    # Visibly hazardous medbay blocks Ch 3, Ch 4, and Ch 5.
    for room_chg, sys_chg in (
        ({}, {"on_fire": True}),
        ({}, {"breached": True}),
        ({"fires": 1}, {}),
        ({"breaches": 1}, {}),
        ({"oxygen": OXYGEN_LOW_STRIPE}, {}),
    ):
        assert marked(
            rooms=[r0, r4 | room_chg, r7, r8],
            systems=[helm | {"manned": 1}, med | sys_chg, life],
            crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
        ) == ([], [], [], [], [], [])
    # Oxygen == 3 (> OXYGEN_LOW_STRIPE) allows both entering and staying.
    assert marked(
        rooms=[r0, r4 | {"oxygen": OXYGEN_LOW_STRIPE + 1}, r7, r8],
        crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
    ) == ([], [], [], [1], [4, 6, 7], [13])

    # Unpowered / non-functioning / broken / hacked / unknown-hack / missing medbay blocks Ch 3, Ch 4, Ch 5.
    for sys_list in (
        [helm | {"manned": 1}, med | {"power": 0}, life],
        [helm | {"manned": 1}, med | {"functioning": False}, life],
        [helm | {"manned": 1}, med | {"health": 0}, life],
        [helm | {"manned": 1}, med | {"hack": 1}, life],
        [helm | {"manned": 1}, med | {"hack": 2}, life],
        [helm | {"manned": 1}, med | {"hack": None}, life],
        [helm | {"manned": 1}, life],
    ):
        assert marked(
            systems=sys_list,
            crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
        ) == ([], [], [], [], [], [])
    # Hacked medbay (hack=2, functioning=True, power=1) also must NOT exclude hurt crew from staff_helm (Ch 0).
    assert marked(
        systems=[helm, med | {"hack": 2}, life],
        crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 7}, c2 | {"room": 8}],
    ) == ([0, 4, 8], [], [12], [], [], [])
    # Duplicate MEDBAY system rows block Ch 3, Ch 4, Ch 5.
    f_dup_med = frame(
        copy.deepcopy(p)
        | {
            "systems": manned_sys,
            "crew": [c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
        }
    )
    sys_rows = np.flatnonzero(f_dup_med.kinds == schema.kind("system"))
    id_slot = schema.fields[schema.kind("system")].index("id")
    dup_vals = f_dup_med.values.copy()
    dup_vals[sys_rows[2], id_slot] = MEDBAY
    assert not crew_survival_signals([replace(f_dup_med, values=dup_vals)], schema, len(offers))[0, :, 3:].any()

    # Room capacity (medbay room 4 is 70x35 = 2 tiles) and inbound_counts.
    assert marked(crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 49}, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [1],
        [],
        [],
    )
    # 1 human inside + 1 inbound mark (count=1) == 2 tiles -> full (Ch 3 off), while Ch 5 protects hurt c0 walking in.
    assert marked(
        crew=[c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 49}, c2 | {"room": 8}],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [], [], [], [13])
    # 0 humans inside + 1 inbound mark (count=2) == 2 tiles -> full (Ch 3 off), Ch 5 protects walk.
    assert marked(crew=hurt_outside, destinations=[{"room": 4, "x": 0, "y": 0, "count": 2}]) == (
        [],
        [],
        [],
        [],
        [],
        [13],
    )
    # 0 humans inside + 2 inbound marks on different tiles (count=1 each) == 2 tiles -> full (Ch 3 off), Ch 5 protects.
    assert marked(
        crew=hurt_outside,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}, {"room": 4, "x": 1, "y": 0, "count": 1}],
    ) == ([], [], [], [], [], [13])
    # 4-tile Kestrel A Medbay (70x70): Ch 3 turns off once inbound_counts[med] >= n_retreat_eligible (no pause-spam!).
    big_r4 = r4 | {"w": 70, "h": 70}
    # 1 hurt crew outside + 0 inbound -> Ch 3 fires; + 1 inbound -> Ch 3 turns off, Ch 5 protects walk!
    assert marked(rooms=[r0, big_r4, r7, r8], crew=hurt_outside) == ([], [], [], [1], [], [])
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        crew=hurt_outside,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [], [], [], [13])
    # 2 hurt crew outside 4-tile medbay + 1 inbound -> Ch 3 still fires for the 2nd; + 2 inbound -> Ch 3 turns off.
    two_hurt = [c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 7, "health_bar": 20}, c2 | {"room": 8}]
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        crew=two_hurt,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [], [1, 5], [], [13])
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        crew=two_hurt,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 2}],
    ) == ([], [], [], [], [], [13])
    # Hurt pilot already inbound to 4-tile medbay: Ch 3 turns off, abandon_helm stays suppressed on med_room (idx 1),
    # and Ch 5 protects the pilot's walk from return_stations!
    hurt_pilot = [c0 | {"room": 0, "manning": True, "health_bar": 20}, c1 | {"room": 7}, c2 | {"room": 8}]
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        crew=hurt_pilot,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [2, 3], [], [], [], [13])
    # Healthy crew walking to medbay (nobody outside needs heal) does NOT trigger Ch 5.
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([], [], [], [], [], [])
    # Hurt crew walking to medbay when unmanned helm: staff_helm must NOT pull hurt walker off walking to medbay!
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        systems=[helm, med, life],
        crew=hurt_outside,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
    ) == ([4, 8], [], [12], [], [], [13])
    # 1 human + 1 drone in medbay -> human_count_by_room == 1 < 2 -> space!
    assert marked(
        crew=[
            c0 | {"room": 8, "health_bar": 20},
            c1 | {"room": 4, "health_bar": 49},
            c2 | {"room": 4, "drone": True},
        ],
        crew_count=2,
    ) == ([], [], [], [1], [], [])
    # Invalid mark count in another room sets counts_complete=False -> blocks Ch 3!
    assert marked(crew=hurt_outside, destinations=[{"room": 8, "x": 0, "y": 0, "count": 0}]) == (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    # Invalid mark count (counts_complete=False) on medbay blocks Ch 3, Ch 5, AND Ch 1 retreat exemption!
    assert marked(
        rooms=[r0, big_r4, r7, r8],
        crew=hurt_pilot,
        destinations=[{"room": 4, "x": 0, "y": 0, "count": 0}],
    ) == ([], [1, 2, 3], [], [], [], [])
    # Bad medbay tile dimensions block Ch 3 (and inbound Ch 5).
    for bad_dim in ({"w": 50}, {"w": 0}, {"h": None}):
        assert marked(crew=hurt_outside, rooms=[r0, r4 | bad_dim, r7, r8]) == ([], [], [], [], [], [])
        assert marked(
            crew=hurt_outside,
            rooms=[r0, r4 | bad_dim, r7, r8],
            destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}],
        ) == ([], [], [], [], [], [])

    # UNKNOWN repairing=None must NOT be treated as 0 for Ch 3 at hb > 15; emergency hb <= 15 still overrides.
    assert marked(crew=[c0 | {"room": 8, "health_bar": 20, "repairing": None}, c1, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    assert marked(crew=[c0 | {"room": 8, "health_bar": 15, "repairing": None}, c1, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [1],
        [],
        [],
    )
    # Mind-controlled (or unknown mind_controlled) hurt crew in medbay must NOT trigger Ch 5.
    for mc in (True, None):
        assert marked(
            crew=[
                c0 | {"room": 8},
                c1 | {"room": 4, "health_bar": 20, "mind_controlled": mc, "controllable": False},
                c2,
            ]
        ) == ([], [], [], [], [], [])

    # Repairing crew override (<= 15 retreats, 16 stays repairing); fighting crew always retreats.
    assert marked(crew=[c0 | {"room": 8, "health_bar": 16, "repairing": True}, c1, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    assert marked(crew=[c0 | {"room": 8, "health_bar": 15, "repairing": True}, c1, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [1],
        [],
        [],
    )
    assert marked(crew=[c0 | {"room": 8, "health_bar": 24, "fighting": True}, c1, c2 | {"room": 8}]) == (
        [],
        [],
        [],
        [1],
        [],
        [],
    )
    # Uncontrollable / drone crew cannot get Ch 3 or Ch 4.
    assert marked(
        crew=[
            c0 | {"room": 8, "health_bar": 15, "controllable": False},
            c1 | {"room": 4, "health_bar": 15, "drone": True},
            c2 | {"room": 8},
        ],
        crew_count=2,
    ) == ([], [], [], [], [], [])

    # --- Ch 4 (leave_medbay) broken O2 priority + direct evidence ---
    # Broken O2 in room 7: crew 1 moving to room 7 (idx 6) is NOT flagged by Ch 4; rooms 0 and 8 (idx 4, 7) ARE.
    assert marked(
        systems=[helm | {"manned": 1}, med, life | {"health": 0}],
        crew=[c0 | {"room": 8}, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 8}],
    ) == ([], [], [], [], [4, 7], [13])
    # Foreign target never triggers Ch 4.
    f_lm = frame(
        copy.deepcopy(p) | {"systems": manned_sys, "crew": [c0, c1 | {"room": 4, "health_bar": 20}, c2 | {"room": 0}]},
        enemy=copy.deepcopy(enemy_base),
    )
    sec = f_lm.second.copy()
    sec[7] = np.flatnonzero(f_lm.kinds == schema.kind("enemy_room"))[0]
    assert not crew_survival_signals([replace(f_lm, second=sec)], schema, len(offers))[0, 7].any()

    # --- Ch 4 & Ch 5 direct evidence without complete roster (and Ch 5 without offered moves) ---
    healing_aboard = [c0 | {"room": 8, "health_bar": 20}, c1 | {"room": 4, "health_bar": 20}, c2 | {"ship": 1}]
    # complete is False -> Ch 3 blocked, while Ch 4 and Ch 5 STILL fire!
    own_offers = [*offers[:8], offers[12], offers[13], offers[14]]
    assert marked(actions=own_offers, crew=healing_aboard, destinations=None, crew_count=None) == (
        [],
        [],
        [],
        [],
        [4, 6, 7],
        [9],
    )
    # Ch 5 fires with ONLY return_stations + advance_event offered!
    assert marked(actions=[offers[13], offers[14]], crew=healing_aboard, destinations=None, crew_count=None) == (
        [],
        [],
        [],
        [],
        [],
        [0],
    )
    # Crew aboard enemy ship (ship=1) whose room id happens to match medbay does NOT trigger Ch 5.
    assert marked(
        actions=[offers[13], offers[14]],
        crew=[c0, c1, c2 | {"room": 4, "ship": 1, "health_bar": 20}],
    ) == ([], [], [], [], [], [])

    # Toy schema lacking ship/room/crew fields never throws and returns zeros.
    toy_schema = layout.Schema(
        kinds=("global", "player_ship", "enemy_ship", "player_room", "system", "crew", "destination"),
        fields=((), (), (), (), (), (), ()),
        acts=("move", "save_stations", "return_stations", "advance_event"),
        slots=2,
        situations=8,
        names=8,
        hidden=4,
    )
    b = layout.Builder(toy_schema)
    ps = b.record("player_ship")
    pr = b.record("player_room", owner=ps)
    cw = b.record("crew", owner=pr)
    b.candidate("move", cw, pr)
    b.candidate("save_stations")
    b.candidate("return_stations")
    toy_seen = model.see([b.frame()], toy_schema)
    assert toy_seen.survival_signals.shape == (1, 3, 6) and toy_seen.survival_signals.count_nonzero() == 0


def test_crew_survival_joint_odds_jacobian_entropy_learning_and_checkpoints(survival):
    bundle, schema, p, _, offers, frame = survival
    helm, med, life = p["systems"]
    c0, c1, c2 = p["crew"]

    # Frame 0: unmanned helm + powered safe medbay; c0 healthy in r8 (staff_helm on idx 0),
    # c1 hurt (hb=20) in r7 (retreat_medbay on idx 5), c2 healing (hb=20) in r4 (leave_medbay on idx 8,10,11),
    # save_stations (idx 12 -> Ch 2), return_stations (idx 13 -> Ch 5), advance_event (idx 14 -> unmarked).
    p0 = copy.deepcopy(p) | {
        "crew": [
            c0 | {"room": 8, "health_bar": 49},
            c1 | {"room": 7, "health_bar": 20},
            c2 | {"room": 4, "health_bar": 20},
        ]
    }
    # Frame 1: sole pilot c0 in safe manned helm (abandon_helm on idx 1, 2, 3), c1 & c2 healthy in r7/r8.
    p1 = copy.deepcopy(p) | {
        "systems": [helm | {"manned": 1}, med, life],
        "crew": [c0 | {"room": 0, "manning": True}, c1 | {"room": 7}, c2 | {"room": 8}],
    }
    # Frame 2: only unmarked advance_event offered (zero survival signals, shorter candidate count for padding test).
    frames = [frame(p0), frame(p1), frame(p1, actions=[offers[14]])]

    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    assert torch.equal(seen.survival_signals, joined.survival_signals)
    assert not seen.survival_signals[~seen.offered].any()
    # Verify exact active indices on frames 0 and 1.
    f0_ch = [seen.survival_signals[0, :, j].nonzero().flatten().tolist() for j in range(6)]
    assert f0_ch == [[0], [], [12], [5], [8, 10, 11], [13]]
    f1_ch = [seen.survival_signals[1, :, j].nonzero().flatten().tolist() for j in range(6)]
    assert f1_ch == [[], [1, 2, 3], [], [], [], []]
    assert seen.survival_signals[2].count_nonzero() == 0

    # Prerequisite checks: requires split_critic and save_stations in schema.acts.
    torch.manual_seed(2026)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    with pytest.raises(ValueError, match="requires split critic"):
        net.add_crew_survival()
    net.add_split_critic()

    no_save_schema = layout.Schema(
        kinds=schema.kinds,
        fields=schema.fields,
        acts=tuple(a for a in schema.acts if a != "save_stations"),
        slots=schema.slots,
        situations=schema.situations,
        names=schema.names,
        hidden=schema.hidden,
        bundle=schema.bundle,
    )
    no_save_net = model.Net(no_save_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    no_save_net.add_room_links()
    no_save_net.add_route_distance()
    no_save_net.add_repair_crew()
    no_save_net.add_center_rooms()
    no_save_net.add_oxygen_response()
    no_save_net.add_split_critic()
    with pytest.raises(ValueError, match="missing save stations"):
        no_save_net.add_crew_survival()

    v9_ckpt = model.checkpoint(net)
    assert v9_ckpt["version"] == model.SPLIT_CRITIC_VERSION == 9 and "crew_survival" not in v9_ckpt
    old = net.scores(seen).detach()

    # Zero RNG draws on attachment, cannot attach twice, parameter partition strictly in policy_head.
    rng = torch.random.get_rng_state()
    net.add_crew_survival()
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_crew_survival()
    head = net.crew_survival
    groups = net.param_groups()
    assert set(head.parameters()) <= set(groups.policy_head)
    assert {id(x) for x in head.parameters()}.isdisjoint(
        {id(x) for g in (groups.backbone, groups.v_a_head, groups.grader) for x in g}
    )

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    mat_seen = packed_seen.materialize()
    assert torch.equal(mat_seen.survival_signals, seen.survival_signals)

    values = net.policy_and_values(mat_seen, hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, hidden)[0])
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.isneginf(logs[~seen.offered]).all()
    assert torch.equal(logs[2], old[2])

    # Exact joint odds shift from v9 distribution for all 6 channels.
    expected = old.exp()
    expected[0, [0, 5]] *= 8
    expected[0, [8, 10, 11, 12, 13]] /= 8
    expected[1, [1, 2, 3]] /= 8
    expected /= expected.sum(1, keepdim=True)
    torch.testing.assert_close(logs.exp(), expected)
    torch.testing.assert_close(logs.exp().sum(1), torch.ones(len(frames)))
    torch.testing.assert_close(values.h_total, values.h_kind + values.h_within)
    torch.testing.assert_close(values.h_total, torch.special.entr(expected).sum(1))

    # Exact h_loss gradient w.r.t. head.bias (pk detached from within-kind entropy).
    bias_ref = head.bias.detach().clone().requires_grad_()
    logits_f0 = old[0] + seen.survival_signals[0] @ bias_ref
    probs_f0 = logits_f0.softmax(0)
    kind_mass = torch.stack([probs_f0[:12].sum(), probs_f0[12], probs_f0[13], probs_f0[14]])
    within_move = probs_f0[:12] / kind_mass[0]
    h_loss_ref_0 = (
        -(kind_mass * kind_mass.log()).sum() - kind_mass[0].detach() * (within_move * within_move.log()).sum()
    )
    logits_f1 = old[1] + seen.survival_signals[1] @ bias_ref
    probs_f1 = logits_f1.softmax(0)
    kind_mass_1 = torch.stack([probs_f1[:12].sum(), probs_f1[12], probs_f1[13], probs_f1[14]])
    within_move_1 = probs_f1[:12] / kind_mass_1[0]
    h_loss_ref_1 = (
        -(kind_mass_1 * kind_mass_1.log()).sum() - kind_mass_1[0].detach() * (within_move_1 * within_move_1.log()).sum()
    )
    grad_h = torch.autograd.grad(values.h_loss.sum(), head.bias, retain_graph=True)[0]
    grad_ref = torch.autograd.grad(h_loss_ref_0 + h_loss_ref_1, bias_ref)[0]
    torch.testing.assert_close(grad_h, grad_ref)

    # Exact unit contrast Jacobian torch.eye(6) across all 6 channels vs unmarked advance_event (idx 14).
    contrasts = [
        logs[0, 0] - logs[0, 14],  # Ch 0: staff_helm
        logs[1, 1] - logs[1, 14],  # Ch 1: abandon_helm
        logs[0, 12] - logs[0, 14],  # Ch 2: save_unmanned_helm
        logs[0, 5] - logs[0, 14],  # Ch 3: retreat_medbay
        logs[0, 8] - logs[0, 14],  # Ch 4: leave_medbay
        logs[0, 13] - logs[0, 14],  # Ch 5: recall_during_medbay
    ]
    jacobian = torch.stack([torch.autograd.grad(c, head.bias, retain_graph=True)[0] for c in contrasts])
    torch.testing.assert_close(jacobian, torch.eye(6))

    # Zero gradient from graded value head (hidden isolation).
    values.graded.sum().backward()
    assert all(param.grad is None for param in head.parameters())

    # Zeroing bias recovers exact v9 scores.
    saved_bias = head.bias.detach().clone()
    with torch.no_grad():
        head.bias.zero_()
    torch.testing.assert_close(net.scores(seen), old)
    assert torch.equal(net.scores(seen), old)
    with torch.no_grad():
        head.bias.copy_(saved_bias)

    # PPO update_targets moves weights & biases in expected direction.
    # Picks: frame 0 picks staff_helm (idx 0, positive adv); frame 1 picks abandon_helm (idx 1, negative adv);
    # frame 2 picks advance_event (idx 0, neutral adv).
    before_bias = head.bias.detach().clone()
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=torch.tensor([0, 1, 0]),
        logs=logs[torch.arange(3), torch.tensor([0, 1, 0])].detach(),
        rewards=torch.zeros(3),
    )
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4, grader_rate=3e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([1.0, -1.0, 0.0]),
        torch.zeros(3),
        torch.zeros(3),
    )
    assert head.bias[0] > before_bias[0] and head.bias[1] < before_bias[1]
    assert head.weight[0].count_nonzero() and head.weight[1].count_nonzero()
    assert all(torch.isfinite(param).all() for param in head.parameters())

    # Strict v10 checkpoint save/restore, v9 backward-compatibility, and tamper rejection.
    v10_ckpt = model.checkpoint(net)
    assert v10_ckpt["version"] == model.CREW_SURVIVAL_VERSION == 10
    assert v10_ckpt["crew_survival"] is True and v10_ckpt["split_critic"] is True
    restored = model.restore(v10_ckpt, schema, priors=bundle)
    assert restored.crew_survival is not None
    assert torch.equal(restored.scores(seen), net.scores(seen))
    assert torch.equal(restored.expect(seen), net.expect(seen))
    assert torch.equal(restored.grade(seen, hidden), net.grade(seen, hidden))
    restored_v9 = model.restore(v9_ckpt, schema, priors=bundle)
    assert restored_v9.crew_survival is None and torch.equal(restored_v9.scores(seen), old)
    for bad in (
        v9_ckpt | {"crew_survival": True},
        v9_ckpt | {"version": 10},
        v10_ckpt | {"version": 9},
        v10_ckpt | {"crew_survival": False},
        v10_ckpt | {"crew_survival": 1},
        {k: v for k, v in v10_ckpt.items() if k != "crew_survival"},
        {k: v for k, v in v10_ckpt.items() if k != "split_critic"},
        {k: v for k, v in v10_ckpt.items() if k != "oxygen_response"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v10_ckpt | {"state_dict": v9_ckpt["state_dict"]}, schema, priors=bundle)


@pytest.fixture
def atmosphere():
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    raw = situated(
        enemy=ship(
            name="Box",
            crew=[
                {
                    "id": 9,
                    "species": "human",
                    "room": 0,
                    "health": 100,
                    "max_health": 100,
                    "owner": 1,
                    "mind_controlled": False,
                    "fighting": False,
                    "drone": False,
                    "dead": False,
                    "x": 10,
                    "y": 10,
                    "stun": "none",
                }
            ],
        )
    )
    raw["player"]["doors"] = [
        door(0, room1=0, room2=4, open=False),
        door(1, room1=4, room2=7, open=False),
    ]
    raw["player"]["airlocks"] = [
        door(0, room1=0, room2=-1, open=False),
        door(1, room1=7, room2=-1, open=False),
    ]
    raw["player"]["reactor"].update(used=4, installed=8, max=8, available=4, battery=0, battery_max=0)
    raw["input"]["door_buttons"] = {"open": True, "close": True}
    obs = visible.mask(raw)
    obs["can"].update(
        power_up=True,
        power_down=True,
        door=True,
        open_all=True,
        close_all=True,
    )
    p = obs["player"]
    p["intruder_alert"] = False
    p["jumping"] = False
    r0 = dict(p["rooms"][0], id=0, w=35, h=70, system=6, visible=True, oxygen=26, fires=0, breaches=0)
    r4 = dict(r0, id=4, w=70, h=35, system=5)
    r7 = dict(r0, id=7, w=70, h=70, system=2)
    r8 = dict(r0, id=8, w=70, h=70, system=0)
    p["rooms"] = [r0, r4, r7, r8]
    shields = dict(
        p["systems"][0],
        id=0,
        name="system0",
        room=8,
        power=2,
        capacity=2,
        effective_power=2,
        max_power=2,
        bonus_power=0,
        battery_power=0,
        health=2,
        max_health=2,
        ion_locks=0,
        hack=0,
        on_fire=False,
        breached=False,
        functioning=True,
        subsystem=False,
        power_cap=1000,
    )
    o2 = dict(
        shields,
        id=2,
        name="oxygen",
        room=7,
        power=0,
        capacity=1,
        effective_power=0,
        max_power=1,
        functioning=False,
    )
    helm = dict(
        shields,
        id=6,
        name="pilot",
        room=0,
        power=1,
        capacity=1,
        effective_power=1,
        max_power=1,
        manned=1,
        subsystem=True,
    )
    med = dict(shields, id=5, name="medbay", room=4, power=1, capacity=1, effective_power=1, max_power=1)
    p["systems"] = [shields, o2, helm, med]
    p["crew"] = [
        dict(p["crew"][0], id=0, room=0, ship=0, drone=False, mind_controlled=False, controllable=True),
        dict(p["crew"][1], id=1, room=7, ship=0, drone=False, mind_controlled=False, controllable=True),
    ]
    p["crew_count"] = 2
    p["boarders"] = []
    p["boarders_complete"] = True
    p["destinations"] = []
    for d in (*p["doors"], *p["airlocks"]):
        d["setting"] = False
        d["drawn"] = "closed"
        d["hacked"] = False
        d["locked_down"] = False

    def frame(player=None, enemy=..., actions=None, directional_airlocks=True):
        pl = copy.deepcopy(p) if player is None else player
        en = copy.deepcopy(obs["enemy"]) if enemy is ... else enemy
        full = obs | {"player": pl, "enemy": en}
        if actions is None:
            actions = list(candidates.candidates(full))
        return encode.encode_decision(
            full, actions, bundle, schema=schema, directional_airlocks=directional_airlocks
        ).frame

    return bundle, schema, obs, p, frame


def test_atmosphere_safety_o2_power_channels(atmosphere):
    _, schema, _, p, frame = atmosphere
    shields, o2, helm, med = p["systems"]
    offers_up = [
        {"type": "power", "system": 2, "level": 1},  # idx 0: power_up O2
        {"type": "power", "system": 0, "level": 2},  # idx 1: power_up Shields (set power=1 below)
        {"type": "advance_event"},  # idx 2
    ]
    offers_down = [
        {"type": "power", "system": 2, "level": 0},  # idx 0: power_down O2
        {"type": "power", "system": 0, "level": 1},  # idx 1: power_down Shields
        {"type": "advance_event"},  # idx 2
    ]

    def marked(actions, **changes):
        pl = copy.deepcopy(p) | changes
        f = frame(pl, actions=actions)
        sig = atmosphere_safety_signals([f], schema, len(actions))
        assert sig.dtype == np.float32 and sig.shape == (1, len(actions), 3)
        return tuple(np.flatnonzero(ch).tolist() for ch in sig[0].T)

    # Ch 0: repower_o2 fires ONLY on O2 power_up (idx 0), NOT on Shields power_up (idx 1).
    sh1 = shields | {"power": 1, "effective_power": 1}
    assert marked(offers_up, systems=[sh1, o2, helm, med]) == ([0], [], [])

    # Ion Storm trap: reactor.available=4 while reactor.max == reactor.used == 4 and battery_max == 0 -> NO Ch 0!
    storm_full = p["reactor"] | {"used": 4, "max": 4, "available": 4, "battery": 0, "battery_max": 0}
    assert marked(offers_up, systems=[sh1, o2, helm, med], reactor=storm_full) == ([], [], [])
    # Ion Storm + Backup Battery with 1 spare cell -> Ch 0 FIRES!
    storm_bat_ok = storm_full | {"battery": 1, "battery_max": 2}
    assert marked(offers_up, systems=[sh1, o2, helm, med], reactor=storm_bat_ok) == ([0], [], [])
    # Ion Storm + Backup Battery full (2/2 used) -> NO Ch 0!
    storm_bat_full = storm_full | {"battery": 2, "battery_max": 2}
    assert marked(offers_up, systems=[sh1, o2, helm, med], reactor=storm_bat_full) == ([], [], [])
    # Over-used reactor (max=4, used=5) with 1 spare battery -> spare=0 -> NO Ch 0; with 2 spare battery -> FIRES!
    assert marked(
        offers_up, systems=[sh1, o2, helm, med], reactor=storm_full | {"used": 5, "battery": 1, "battery_max": 2}
    ) == ([], [], [])
    assert marked(
        offers_up, systems=[sh1, o2, helm, med], reactor=storm_full | {"used": 5, "battery": 0, "battery_max": 2}
    ) == ([0], [], [])
    # UNKNOWN reactor fields must NOT be coerced to 0!
    for field in ("max", "used", "battery", "battery_max"):
        assert marked(offers_up, systems=[sh1, o2, helm, med], reactor=p["reactor"] | {field: None}) == ([], [], [])

    # Unrenderable/dark rooms do NOT block O2 power channels (system bar is always visible).
    assert marked(offers_up, systems=[sh1, o2, helm, med], rooms=None, boarders=None, boarders_complete=None) == (
        [0],
        [],
        [],
    )

    # Blocked Ch 0 cases: broken, ionized, hacked, capped, Zoltan-powered, already powered, UNKNOWN fields.
    o2_l2 = o2 | {"capacity": 2, "max_power": 2}
    for bad_o2 in (
        o2 | {"health": 0},
        o2 | {"health": None},
        o2 | {"ion_locks": 1},
        o2 | {"ion_locks": -1},
        o2 | {"ion_locks": None},
        o2 | {"hack": 1},
        o2 | {"hack": 2},
        o2 | {"hack": None},
        o2 | {"power_cap": 0},
        o2 | {"power_cap": None},
        o2 | {"max_power": 0},
        o2 | {"max_power": None},
        o2 | {"capacity": 0},
        o2 | {"effective_power": None},
    ):
        assert marked(offers_up, systems=[sh1, bad_o2, helm, med]) == ([], [], [])
    # UNKNOWN bonus_power/power/battery_power mutated directly on Frame (encoder requires known power sum for offers).
    f_up_base = frame(copy.deepcopy(p) | {"systems": [sh1, o2, helm, med]}, actions=offers_up)
    sys_rows_up = np.flatnonzero(f_up_base.kinds == schema.kind("system"))
    for field_name in ("bonus_power", "power", "battery_power"):
        slot = schema.fields[schema.kind("system")].index(field_name)
        st_unk = f_up_base.states.copy()
        st_unk[sys_rows_up[1], slot] = layout.UNKNOWN
        assert not atmosphere_safety_signals([replace(f_up_base, states=st_unk)], schema, len(offers_up)).any()
    # Already powered by Zoltan (bonus=1) or reactor (power=1) or battery (battery=1) -> power_up to level 2 NOT Ch 0!
    offers_up_2 = [{"type": "power", "system": 2, "level": 2}, {"type": "advance_event"}]
    for powered_o2 in (
        o2_l2 | {"power": 1, "effective_power": 1},
        o2_l2 | {"battery_power": 1, "effective_power": 1},
        o2_l2 | {"bonus_power": 1, "effective_power": 1},
    ):
        assert marked(offers_up_2, systems=[shields, powered_o2, helm, med]) == ([], [], [])

    # Ch 1: depower_o2 fires on turning O2 completely OFF (1 reactor bar -> 0 OR 1 battery bar -> 0), NOT Shields!
    o2_1r = o2 | {"power": 1, "battery_power": 0, "bonus_power": 0, "effective_power": 1, "functioning": True}
    o2_1b = o2 | {"power": 0, "battery_power": 1, "bonus_power": 0, "effective_power": 1, "functioning": True}
    assert marked(offers_down, systems=[shields, o2_1r, helm, med]) == ([], [0], [])
    assert marked(offers_down, systems=[shields, o2_1b, helm, med]) == ([], [0], [])
    assert marked(
        offers_down, systems=[shields, o2_1r, helm, med], rooms=None, boarders=None, boarders_complete=None
    ) == ([], [0], [])

    # L2 O2 dropping 2 -> 1 (reactor+reactor, reactor+battery, reactor+Zoltan) MUST NOT trigger Ch 1!
    offers_down_2 = [{"type": "power", "system": 2, "level": 1}, {"type": "advance_event"}]
    for safe_drop in (
        o2_l2 | {"power": 2, "effective_power": 2, "functioning": True},
        o2_l2 | {"power": 1, "battery_power": 1, "effective_power": 2, "functioning": True},
        o2_l2 | {"power": 1, "bonus_power": 1, "effective_power": 2, "functioning": True},
    ):
        assert marked(offers_down_2, systems=[shields, safe_drop, helm, med]) == ([], [], [])
    # Zoltan-only O2 (effective_power=1, bonus=1, power=0) MUST NOT trigger Ch 1!
    o2_zoltan_only = o2 | {"power": 0, "battery_power": 0, "bonus_power": 1, "effective_power": 1, "functioning": True}
    assert marked(offers_down, systems=[shields, o2_zoltan_only, helm, med]) == ([], [], [])
    # Broken / ionized / hacked / UNKNOWN fields MUST NOT trigger Ch 1!
    for bad_down in (
        o2_1r | {"health": 0},
        o2_1r | {"health": None},
        o2_1r | {"ion_locks": 1},
        o2_1r | {"ion_locks": -1},
        o2_1r | {"hack": 1},
        o2_1r | {"hack": 2},
        o2_1r | {"hack": None},
        o2_1r | {"effective_power": None},
    ):
        assert marked(offers_down, systems=[shields, bad_down, helm, med]) == ([], [], [])
    f_dn_base = frame(copy.deepcopy(p) | {"systems": [shields, o2_1r, helm, med]}, actions=offers_down)
    sys_rows_dn = np.flatnonzero(f_dn_base.kinds == schema.kind("system"))
    for field_name in ("bonus_power", "power", "battery_power"):
        slot = schema.fields[schema.kind("system")].index(field_name)
        st_unk = f_dn_base.states.copy()
        st_unk[sys_rows_dn[1], slot] = layout.UNKNOWN
        assert not atmosphere_safety_signals([replace(f_dn_base, states=st_unk)], schema, len(offers_down)).any()

    # Duplicate O2 system rows (mutated directly on Frame) suppress both Ch 0 and Ch 1.
    for actions, sh_sys, sys_o2 in ((offers_up, sh1, o2), (offers_down, shields, o2_1r)):
        f_dup = frame(copy.deepcopy(p) | {"systems": [sh_sys, sys_o2, helm, med]}, actions=actions)
        sys_rows = np.flatnonzero(f_dup.kinds == schema.kind("system"))
        id_slot = schema.fields[schema.kind("system")].index("id")
        dup_vals = f_dup.values.copy()
        dup_vals[sys_rows[0], id_slot] = 2  # Shields row mutated to OXYGEN id
        assert not atmosphere_safety_signals([replace(f_dup, values=dup_vals)], schema, len(actions)).any()


def test_atmosphere_safety_airlock_channel(atmosphere):
    _, schema, _, p, frame = atmosphere
    r0, r4, r7, r8 = p["rooms"]
    shields, o2, helm, med = p["systems"]
    c0, c1 = p["crew"]
    d0, d1 = p["doors"]
    a0, a1 = p["airlocks"]

    # Offers: [0: airlock 0, 1: airlock 1, 2: open_all, 3: close_all, 4: advance_event]
    offers = [
        {"type": "airlock", "airlock": 0},
        {"type": "airlock", "airlock": 1},
        {"type": "all_doors", "open": True},
        {"type": "all_doors", "open": False},
        {"type": "advance_event"},
    ]

    def marked(actions=offers, **changes):
        pl = copy.deepcopy(p) | changes
        f = frame(pl, actions=actions)
        sig = atmosphere_safety_signals([f], schema, len(actions))[0]
        return tuple(np.flatnonzero(ch).tolist() for ch in sig.T)

    # Clean ship (even with visible enemy crew on ENEMY ship!):
    # All doors & airlocks closed -> airlock_open (0, 1) flagged; 1st-press open_all (2) ALLOWED (not flagged)!
    assert marked() == ([], [], [0, 1])

    # 2nd-press open_all: all unhacked interior doors open (setting=True), airlocks closed -> open_all (2) FLAGGED!
    assert marked(doors=[d0 | {"setting": True}, d1 | {"setting": True}]) == ([], [], [0, 1, 2])
    # Realistic visible.mask() sets setting=None on hacked/locked-down doors.
    # Hacked interior door (setting=None, hacked=True) is skipped by Ship::ManipulateAllDoors -> 2nd-press FLAGGED!
    assert marked(doors=[d0 | {"setting": True}, d1 | {"setting": None, "hacked": True}]) == ([], [], [0, 1, 2])
    # Hacked interior door with an already-open airlock -> 1st-press open_all STILL vents -> FLAGGED!
    assert marked(
        doors=[d0 | {"setting": False}, d1 | {"setting": None, "hacked": True}],
        airlocks=[a0 | {"setting": True, "drawn": "open"}, a1],
    ) == ([], [], [1, 2])
    # Locked-down unhacked interior door (setting=None) is NOT skipped -> conservatively unflagged if airlocks closed.
    assert marked(doors=[d0 | {"setting": True}, d1 | {"setting": None, "locked_down": True}]) == ([], [], [0, 1])
    # Hacked or locked-down closed airlock (setting=None, drawn="closed") IS opened by outer airlocks loop -> FLAGGED!
    assert marked(
        actions=offers[2:],
        doors=[d0 | {"setting": True}, d1 | {"setting": True}],
        airlocks=[
            a0 | {"setting": None, "hacked": True, "drawn": "closed"},
            a1 | {"setting": None, "locked_down": True},
        ],
    ) == ([], [], [0])
    # Unknown unhacked/unlocked airlock setting (setting=None) stays conservatively unflagged.
    assert marked(
        actions=offers[2:],
        doors=[d0 | {"setting": True}, d1 | {"setting": True}],
        airlocks=[a0 | {"setting": None, "drawn": "closed"}, a1 | {"setting": None, "drawn": "closed"}],
    ) == ([], [], [])

    # 1st-press open_all WITH an already-open or still-closing airlock -> FLAGGED!
    # a0 setting=True -> idx 0 is airlock_close (NOT flagged!), idx 1 is airlock_open (flagged), idx 2 open_all FLAGGED!
    assert marked(airlocks=[a0 | {"setting": True, "drawn": "open"}, a1]) == ([], [], [1, 2])
    # a0 setting=False but drawn="open" or "between" -> both airlock_open AND 1st-press open_all FLAGGED!
    assert marked(airlocks=[a0 | {"setting": False, "drawn": "open"}, a1]) == ([], [], [0, 1, 2])
    assert marked(airlocks=[a0 | {"setting": False, "drawn": "between"}, a1]) == ([], [], [0, 1, 2])
    # Unknown door/airlock metadata suppresses open_all flagging without false positives.
    assert marked(
        actions=offers[2:],
        doors=[d0 | {"setting": None}, d1 | {"setting": True}],
    ) == ([], [], [])
    assert marked(
        actions=offers[2:],
        airlocks=[a0 | {"drawn": None}, a1],
    ) == ([], [], [])

    # 0.00% hidden-fire FP and unclean-ship guards: ALL suppress Ch 2 on BOTH airlock_open and venting open_all!
    venting_doors = [d0 | {"setting": True}, d1 | {"setting": True}]
    unclean_cases = (
        {"rooms": [r0, r4, r7 | {"visible": False, "oxygen": None, "fires": None, "breaches": None}, r8]},
        {"rooms": [r0, r4, r7 | {"fires": 1}, r8]},
        {"rooms": [r0, r4, r7 | {"fires": None}, r8]},
        {"systems": [shields, o2 | {"on_fire": True}, helm, med]},
        {"systems": [shields, o2 | {"on_fire": None}, helm, med]},
        {"intruder_alert": True},
        {"intruder_alert": None},
        {"boarders": None},
        {"boarders_complete": False},
        {"boarders_complete": None},
        {
            "boarders": [
                {
                    "species": "human",
                    "room": 8,
                    "x": 10,
                    "y": 10,
                    "health": 100,
                    "max_health": 100,
                    "stun": "none",
                    "mind_controlled": False,
                    "fighting": False,
                    "drone": False,
                }
            ]
        },
        {"crew": [c0 | {"mind_controlled": True}, c1]},
        {"crew": [c0 | {"mind_controlled": None}, c1]},
        {"crew": [c0 | {"drone": None}, c1]},
        {"crew": [c0 | {"ship": None}, c1]},
    )
    for bad in unclean_cases:
        assert marked(doors=venting_doors, **bad) == ([], [], [])

    # Mind-controlled own crew aboard ENEMY ship (ship=1) does NOT make player ship unclean!
    assert marked(doors=venting_doors, crew=[c0, c1 | {"ship": 1, "mind_controlled": True}]) == ([], [], [0, 1, 2])
    # Hull breach without fire/intruders still marks gratuitous airlock opens (airlocks never help breaches).
    assert marked(doors=venting_doors, rooms=[r0, r4, r7 | {"breaches": 1}, r8]) == ([], [], [0, 1, 2])

    # Toy schema lacking atmosphere actions/kinds returns zeros without throwing.
    toy_schema = layout.Schema(
        kinds=("global", "player_ship"),
        fields=((), ()),
        acts=("advance_event",),
        slots=2,
        situations=8,
        names=8,
        hidden=4,
    )
    b = layout.Builder(toy_schema)
    b.record("player_ship")
    b.candidate("advance_event")
    toy_seen = model.see([b.frame()], toy_schema)
    assert toy_seen.atmosphere_signals.shape == (1, 1, 3) and toy_seen.atmosphere_signals.count_nonzero() == 0


def test_atmosphere_safety_joint_odds_invariance_jacobian_and_v11_checkpoints(atmosphere):
    bundle, schema, _, p, frame = atmosphere
    shields, o2, helm, med = p["systems"]
    d0, d1 = p["doors"]
    a0, a1 = p["airlocks"]

    # Frame 0: unpowered O2, 1-bar Shields, open interior doors, a0 open (airlock_close), a1 closed (airlock_open).
    p0 = copy.deepcopy(p) | {
        "systems": [shields | {"power": 1, "effective_power": 1}, o2, helm, med],
        "doors": [d0 | {"setting": True}, d1 | {"setting": True}],
        "airlocks": [a0 | {"setting": True, "drawn": "open"}, a1],
    }
    offers0 = [
        {"type": "power", "system": 2, "level": 1},  # idx 0: power_up O2 -> Ch 0
        {"type": "power", "system": 0, "level": 2},  # idx 1: power_up Shields -> UNFLAGGED
        {"type": "airlock", "airlock": 0},  # idx 2: airlock_close -> UNFLAGGED
        {"type": "airlock", "airlock": 1},  # idx 3: airlock_open -> Ch 2
        {"type": "all_doors", "open": True},  # idx 4: venting open_all -> Ch 2
        {"type": "advance_event"},  # idx 5: UNFLAGGED
    ]
    # Frame 1: 1-bar O2 + 2-bar Shields + closed interior doors + closed airlocks (1st-press safe open_all).
    o2_on = o2 | {"power": 1, "effective_power": 1, "functioning": True}
    p1 = copy.deepcopy(p) | {
        "systems": [shields, o2_on, helm, med],
        "doors": [d0 | {"setting": False}, d1 | {"setting": False}],
        "airlocks": [a0 | {"setting": False, "drawn": "closed"}, a1 | {"setting": False, "drawn": "closed"}],
    }
    offers1 = [
        {"type": "power", "system": 2, "level": 0},  # idx 0: power_down O2 -> Ch 1
        {"type": "power", "system": 0, "level": 1},  # idx 1: power_down Shields -> UNFLAGGED
        {"type": "all_doors", "open": True},  # idx 2: safe 1st-press open_all -> UNFLAGGED
        {"type": "advance_event"},  # idx 3: UNFLAGGED
    ]
    # Frame 2: only advance_event (zero atmosphere signals, shorter length for padding/join).
    offers2 = [{"type": "advance_event"}]
    frames = [frame(p0, actions=offers0), frame(p1, actions=offers1), frame(p1, actions=offers2)]

    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    assert torch.equal(seen.atmosphere_signals, joined.atmosphere_signals)
    assert not seen.atmosphere_signals[~seen.offered].any()
    assert [seen.atmosphere_signals[0, :, j].nonzero().flatten().tolist() for j in range(3)] == [[0], [], [3, 4]]
    assert [seen.atmosphere_signals[1, :, j].nonzero().flatten().tolist() for j in range(3)] == [[], [0], []]
    assert seen.atmosphere_signals[2].count_nonzero() == 0

    # Prerequisite checks: requires crew_survival and all 4 atmosphere actions.
    torch.manual_seed(2026)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    with pytest.raises(ValueError, match="requires crew survival"):
        net.add_atmosphere_safety()
    net.add_crew_survival()

    for missing_act in ("power_up", "power_down", "airlock_open", "open_all"):
        trimmed_schema = layout.Schema(
            kinds=schema.kinds,
            fields=schema.fields,
            acts=tuple(a for a in schema.acts if a != missing_act),
            slots=schema.slots,
            situations=schema.situations,
            names=schema.names,
            hidden=schema.hidden,
            bundle=schema.bundle,
        )
        tnet = model.Net(trimmed_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        tnet.add_room_links()
        tnet.add_route_distance()
        tnet.add_repair_crew()
        tnet.add_center_rooms()
        tnet.add_oxygen_response()
        tnet.add_split_critic()
        tnet.add_crew_survival()
        with pytest.raises(ValueError, match="missing atmosphere safety actions"):
            tnet.add_atmosphere_safety()

    v10_ckpt = model.checkpoint(net)
    assert v10_ckpt["version"] == model.CREW_SURVIVAL_VERSION == 10 and "atmosphere_safety" not in v10_ckpt
    old = net.scores(seen).detach()

    # Zero RNG draws, single attachment, parameters strictly in policy_head.
    rng = torch.random.get_rng_state()
    net.add_atmosphere_safety()
    assert torch.equal(rng, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_atmosphere_safety()
    head = net.atmosphere_safety
    groups = net.param_groups()
    assert set(head.parameters()) <= set(groups.policy_head)
    assert {id(x) for x in head.parameters()}.isdisjoint(
        {id(x) for g in (groups.backbone, groups.v_a_head, groups.grader) for x in g}
    )

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    mat_seen = packed_seen.materialize()
    assert torch.equal(mat_seen.atmosphere_signals, seen.atmosphere_signals)

    values = net.policy_and_values(mat_seen, hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, hidden)[0])
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.isneginf(logs[~seen.offered]).all()
    assert torch.equal(logs[2], old[2])

    # Exact joint odds shift from v10 distribution.
    expected = old.exp()
    expected[0, 0] *= 8
    expected[0, [3, 4]] /= 8
    expected[1, 0] /= 8
    expected /= expected.sum(1, keepdim=True)
    torch.testing.assert_close(logs.exp(), expected)
    torch.testing.assert_close(logs.exp().sum(1), torch.ones(len(frames)))
    torch.testing.assert_close(values.h_total, values.h_kind + values.h_within)
    torch.testing.assert_close(values.h_total, torch.special.entr(expected).sum(1))

    # EXACT relative log-odds invariance on non-flagged power_up/power_down/airlock_close/safe open_all!
    torch.testing.assert_close(logs[0, 1] - logs[0, 5], old[0, 1] - old[0, 5])  # power_up Shields vs advance
    torch.testing.assert_close(logs[0, 2] - logs[0, 5], old[0, 2] - old[0, 5])  # airlock_close vs advance
    torch.testing.assert_close(logs[1, 1] - logs[1, 3], old[1, 1] - old[1, 3])  # power_down Shields vs advance
    torch.testing.assert_close(logs[1, 2] - logs[1, 3], old[1, 2] - old[1, 3])  # safe 1st-press open_all vs advance

    # Exact unit contrast Jacobian torch.eye(3) on flagged channels & exact zero Jacobian on non-flagged peers!
    contrasts = [
        logs[0, 0] - logs[0, 5],  # Ch 0: repower_o2
        logs[1, 0] - logs[1, 3],  # Ch 1: depower_o2
        logs[0, 3] - logs[0, 5],  # Ch 2: gratuitous airlock_open
    ]
    jacobian = torch.stack([torch.autograd.grad(c, head.bias, retain_graph=True)[0] for c in contrasts])
    torch.testing.assert_close(jacobian, torch.eye(3))
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 4] - logs[0, 5], head.bias, retain_graph=True)[0],
        torch.tensor([0.0, 0.0, 1.0]),
    )
    for invariant_contrast in (
        logs[0, 1] - logs[0, 5],
        logs[0, 2] - logs[0, 5],
        logs[1, 1] - logs[1, 3],
        logs[1, 2] - logs[1, 3],
    ):
        g = torch.autograd.grad(invariant_contrast, head.bias, retain_graph=True)[0]
        torch.testing.assert_close(g, torch.zeros(3))

    # Exact h_loss gradient w.r.t. head.bias (pk detached from within-kind entropy).
    bias_ref = head.bias.detach().clone().requires_grad_()
    probs_f0 = (old[0] + seen.atmosphere_signals[0] @ bias_ref).softmax(0)
    # Frame 0 kinds: power_up=[0,1], airlock_close=[2], airlock_open=[3], open_all=[4], advance=[5].
    km0 = torch.stack([probs_f0[:2].sum(), probs_f0[2], probs_f0[3], probs_f0[4], probs_f0[5]])
    wp0 = probs_f0[:2] / km0[0]
    h_loss_ref_0 = -(km0 * km0.log()).sum() - km0[0].detach() * (wp0 * wp0.log()).sum()
    probs_f1 = (old[1, :4] + seen.atmosphere_signals[1, :4] @ bias_ref).softmax(0)
    # Frame 1 kinds: power_down=[0,1], open_all=[2], advance=[3].
    km1 = torch.stack([probs_f1[:2].sum(), probs_f1[2], probs_f1[3]])
    wp1 = probs_f1[:2] / km1[0]
    h_loss_ref_1 = -(km1 * km1.log()).sum() - km1[0].detach() * (wp1 * wp1.log()).sum()
    grad_h = torch.autograd.grad(values.h_loss.sum(), head.bias, retain_graph=True)[0]
    grad_ref = torch.autograd.grad(h_loss_ref_0 + h_loss_ref_1, bias_ref)[0]
    torch.testing.assert_close(grad_h, grad_ref)

    # Zero gradient from graded value head (hidden isolation).
    values.graded.sum().backward()
    assert all(param.grad is None for param in head.parameters())

    # Zeroing bias recovers exact v10 scores bit-for-bit.
    saved_bias = head.bias.detach().clone()
    with torch.no_grad():
        head.bias.zero_()
    assert torch.equal(net.scores(seen), old)
    with torch.no_grad():
        head.bias.copy_(saved_bias)

    # PPO update_targets moves weights & biases in expected direction.
    before_bias = head.bias.detach().clone()
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=torch.tensor([0, 0, 0]),
        logs=logs[torch.arange(3), torch.tensor([0, 0, 0])].detach(),
        rewards=torch.zeros(3),
    )
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4, grader_rate=3e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([1.0, -1.0, 0.0]),
        torch.zeros(3),
        torch.zeros(3),
    )
    assert head.bias[0] > before_bias[0] and head.bias[1] < before_bias[1]
    assert head.weight[0].count_nonzero() and head.weight[1].count_nonzero()
    assert all(torch.isfinite(param).all() for param in head.parameters())

    # Strict v11 checkpoint save/restore, v10 backward compatibility, and tamper rejections.
    v11_ckpt = model.checkpoint(net)
    assert v11_ckpt["version"] == model.ATMOSPHERE_SAFETY_VERSION == 11
    assert v11_ckpt["atmosphere_safety"] is True and v11_ckpt["crew_survival"] is True
    restored = model.restore(v11_ckpt, schema, priors=bundle)
    assert restored.atmosphere_safety is not None
    assert torch.equal(restored.scores(seen), net.scores(seen))
    assert torch.equal(restored.expect(seen), net.expect(seen))
    assert torch.equal(restored.grade(seen, hidden), net.grade(seen, hidden))
    restored_v10 = model.restore(v10_ckpt, schema, priors=bundle)
    assert restored_v10.atmosphere_safety is None and torch.equal(restored_v10.scores(seen), old)
    for bad in (
        v10_ckpt | {"atmosphere_safety": True},
        v10_ckpt | {"version": 11},
        v11_ckpt | {"version": 10},
        v11_ckpt | {"atmosphere_safety": False},
        v11_ckpt | {"atmosphere_safety": 1},
        {k: v for k, v in v11_ckpt.items() if k != "atmosphere_safety"},
        {k: v for k, v in v11_ckpt.items() if k != "crew_survival"},
        {k: v for k, v in v11_ckpt.items() if k != "split_critic"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v11_ckpt | {"state_dict": v10_ckpt["state_dict"]}, schema, priors=bundle)


def _permute_frame(frame, rec_perm, cand_perm):
    inv = np.empty_like(rec_perm)
    inv[rec_perm] = np.arange(len(rec_perm))

    def remap(refs):
        return np.where(refs >= 0, inv[np.maximum(refs, 0)], refs)

    return replace(
        frame,
        kinds=frame.kinds[rec_perm],
        names=frame.names[rec_perm],
        owners=remap(frame.owners[rec_perm]),
        values=frame.values[rec_perm],
        states=frame.states[rec_perm],
        acts=frame.acts[cand_perm],
        first=remap(frame.first[cand_perm]),
        second=remap(frame.second[cand_perm]),
    )


def test_dark_clean_airlock_signals_and_permutation_invariance(atmosphere):
    _, schema, _, p, frame = atmosphere
    d0, d1 = p["doors"]
    a0, a1 = p["airlocks"]
    actions = [
        {"type": "airlock", "airlock": 0},  # idx 0: airlock_close (a0 open)
        {"type": "airlock", "airlock": 1},  # idx 1: airlock_open (a1 closed)
        {"type": "all_doors", "open": True},  # idx 2: open_all (vents when a0 open or interior open)
        {"type": "advance_event"},  # idx 3
    ]
    dark_rooms = [
        dict(r, visible=False, oxygen=None, fires=None, breaches=None) if r["id"] == 7 else dict(r) for r in p["rooms"]
    ]
    dark_systems = [
        dict(s, on_fire=None, breached=None, occupied=None, repair_progress=None, damage_progress=None)
        if s["room"] == 7
        else dict(s)
        for s in p["systems"]
    ]
    dark_base = copy.deepcopy(p) | {
        "rooms": dark_rooms,
        "systems": dark_systems,
        "boarders_complete": False,
        "doors": [d0 | {"setting": True}, d1 | {"setting": True}],
        "airlocks": [a0 | {"setting": True, "drawn": "open"}, a1],
    }

    def eval_dark(player_dict, offers=actions):
        f = frame(player_dict, actions=offers)
        atm = atmosphere_safety_signals([f], schema, len(offers))[0, :, 2]
        dark = dark_clean_airlock_signals([f], schema, len(offers))[0]
        return atm.tolist(), dark.tolist(), f

    # Dark room + boarders_complete=False: v11 stays 0, dark_clean marks airlock_open & venting open_all!
    atm, dark, f_dark = eval_dark(dark_base)
    assert atm == [0.0, 0.0, 0.0, 0.0]
    assert dark == [0.0, 1.0, 1.0, 0.0]

    # Safe 1st-press open_all (all interior doors and airlocks closed): only airlock_open marked, open_all=0!
    safe_open_all = copy.deepcopy(dark_base) | {
        "doors": [d0 | {"setting": False}, d1 | {"setting": False}],
        "airlocks": [a0 | {"setting": False, "drawn": "closed"}, a1],
    }
    _, dark_safe, _ = eval_dark(safe_open_all)
    assert dark_safe == [1.0, 1.0, 0.0, 0.0]

    # Blockers must zero out dark_clean_airlock_signals completely.
    # 1. Visible room on fire
    fire_vis = copy.deepcopy(dark_base)
    fire_vis["rooms"][0]["fires"] = 1
    assert eval_dark(fire_vis)[1] == [0.0] * 4
    # 2. Visible room with UNKNOWN fires (cannot claim clean)
    unk_vis = copy.deepcopy(dark_base)
    unk_vis["rooms"][0]["fires"] = None
    assert eval_dark(unk_vis)[1] == [0.0] * 4
    # 3. System visibly on_fire
    sys_fire = copy.deepcopy(dark_base)
    sys_fire["systems"][0]["on_fire"] = True
    assert eval_dark(sys_fire)[1] == [0.0] * 4
    # 4. Intruder alert
    assert eval_dark(copy.deepcopy(dark_base) | {"intruder_alert": True})[1] == [0.0] * 4
    # 5. Boarder present
    boarder = {
        "species": "human",
        "room": 0,
        "x": 10,
        "y": 10,
        "health": 100,
        "max_health": 100,
        "stun": "none",
        "mind_controlled": False,
        "fighting": False,
        "drone": False,
    }
    assert eval_dark(copy.deepcopy(dark_base) | {"boarders": [boarder]})[1] == [0.0] * 4
    # 6. Mind-controlled own crew
    mc_crew = copy.deepcopy(dark_base)
    mc_crew["crew"][0]["mind_controlled"] = True
    assert eval_dark(mc_crew)[1] == [0.0] * 4
    # 7. Dark room with synthetic known fires=1 -> blocked
    pr_kind = schema.kind("player_room")
    fires_slot = schema.fields[pr_kind].index("fires")
    vis_slot = schema.fields[pr_kind].index("visible")
    dark_row = next(r for r in np.flatnonzero(f_dark.kinds == pr_kind) if f_dark.values[r, vis_slot] == 0.0)
    vals_bad = f_dark.values.copy()
    states_bad = f_dark.states.copy()
    vals_bad[dark_row, fires_slot] = 1.0
    states_bad[dark_row, fires_slot] = layout.KNOWN
    assert not dark_clean_airlock_signals(
        [replace(f_dark, values=vals_bad, states=states_bad)], schema, len(actions)
    ).any()
    # 8. Room with UNKNOWN visible state -> rejected conservatively (not treated as dark clean)
    states_unk_vis = f_dark.states.copy()
    states_unk_vis[dark_row, vis_slot] = layout.UNKNOWN
    assert not dark_clean_airlock_signals([replace(f_dark, states=states_unk_vis)], schema, len(actions)).any()

    # Strict permutation invariance across both records and candidates.
    rng = np.random.default_rng(1234)
    rec_perm = rng.permutation(len(f_dark.kinds))
    cand_perm = rng.permutation(len(f_dark.acts))
    f_perm = _permute_frame(f_dark, rec_perm, cand_perm)
    got_perm = dark_clean_airlock_signals([f_perm], schema, len(actions))[0]
    np.testing.assert_array_equal(got_perm, np.array(dark, dtype=np.float32)[cand_perm])


def test_v12_bounded_safety_exit_dark_airlocks_bounds_invariance_and_checkpoints(atmosphere):
    from test_fullgame import route_map

    bundle, schema, obs_base, p, _ = atmosphere
    d0, d1 = p["doors"]
    a0, a1 = p["airlocks"]
    burning_id = bundle.lookup("sound", "burning")

    def make_frame(obs_dict, actions):
        return encode.encode_decision(obs_dict, actions, bundle, schema=schema, directional_airlocks=True).frame

    # Frame 0: Dark room + boarders_complete=False + burning loop OFF (active=0) -> dark_clean activates grat_air!
    dark_rooms = [
        dict(r, visible=False, oxygen=None, fires=None, breaches=None) if r["id"] == 7 else dict(r) for r in p["rooms"]
    ]
    dark_systems = [
        dict(s, on_fire=None, breached=None, occupied=None, repair_progress=None, damage_progress=None)
        if s["room"] == 7
        else dict(s)
        for s in p["systems"]
    ]
    p_dark = copy.deepcopy(p) | {
        "rooms": dark_rooms,
        "systems": dark_systems,
        "boarders_complete": False,
        "doors": [d0 | {"setting": True}, d1 | {"setting": True}],
        "airlocks": [a0 | {"setting": True, "drawn": "open"}, a1],
    }
    loops_off = dict.fromkeys(visible.SOUND_LOOPS, False)
    loops_on = loops_off | {"burning": True}
    loops_unk = loops_off | {"burning": None}
    air_offers = [
        {"type": "airlock", "airlock": 0},  # idx 0: airlock_close (unflagged)
        {"type": "airlock", "airlock": 1},  # idx 1: airlock_open (dark clean)
        {"type": "all_doors", "open": True},  # idx 2: venting open_all (dark clean)
        {"type": "advance_event"},  # idx 3: unflagged
    ]
    f_dark_off = make_frame(obs_base | {"player": p_dark, "loops": loops_off}, air_offers)
    f_dark_on = make_frame(obs_base | {"player": p_dark, "loops": loops_on}, air_offers)
    f_dark_unk = make_frame(obs_base | {"player": p_dark, "loops": loops_unk}, air_offers)

    # Bright clean rooms + burning loop ON (e.g. enemy ship on fire) -> atmosphere_signals[..., 2] STILL fires!
    p_bright = copy.deepcopy(p) | {
        "doors": [d0 | {"setting": True}, d1 | {"setting": True}],
        "airlocks": [a0 | {"setting": True, "drawn": "open"}, a1],
    }
    f_bright_on = make_frame(obs_base | {"player": p_bright, "loops": loops_on}, air_offers)

    # Exit-beacon map (at exit beacon 11 in sector 6, with bidirectional links to 5 and 9).
    rmap = route_map()
    for loc in rmap["map"]["locations"]:
        if loc["id"] == 11:
            loc["links"] = [5, 9]
    rmap["map"]["here"] = 11
    obs_exit = visible.mask(rmap)
    exit_offers = [
        {"type": "jump", "beacon": 5, "arrive": False},  # idx 0: distance 1 from exit -> exit_jump_progress = -1
        {"type": "jump", "beacon": 9, "arrive": False},  # idx 1: dead end (no path back to exit) -> 0
        {"type": "open_sector_map"},  # idx 2: boosted by +log(4) when at_exit=1
        {"type": "close_windows"},  # idx 3: baseline
    ]
    f_exit = make_frame(obs_exit, exit_offers)

    # Exit beacon with NO jump candidates (only open_sector_map and close_windows): verifies finite 0.0 delta_jump.
    f_exit_no_jumps = make_frame(obs_exit, [{"type": "open_sector_map"}, {"type": "close_windows"}])

    # Sector 8 (sector == 7): at_exit MUST be 0.0 and exit_jump_progress MUST be 0.0.
    obs_s8 = copy.deepcopy(obs_exit)
    obs_s8["map"]["sector"] = 7
    f_s8 = make_frame(obs_s8, exit_offers)

    frames = [f_dark_off, f_dark_on, f_dark_unk, f_bright_on, f_exit, f_exit_no_jumps, f_s8]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    for attr in ("exit_jump_progress", "at_exit", "dark_visibly_clean_airlock"):
        assert torch.equal(getattr(seen, attr), getattr(joined, attr))
    assert seen.at_exit.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]
    assert seen.exit_jump_progress[4].tolist() == [-1.0, 0.0, 0.0, 0.0]
    assert seen.exit_jump_progress[6].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert seen.dark_visibly_clean_airlock[0].tolist() == [0.0, 1.0, 1.0, 0.0]

    # Build v11 net and verify prerequisite rejections before adding v12.
    torch.manual_seed(202612)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    with pytest.raises(ValueError, match="requires atmosphere safety"):
        net.add_bounded_safety(priors=bundle)
    net.add_atmosphere_safety()

    v11_ckpt = model.checkpoint(net)
    assert v11_ckpt["version"] == model.ATMOSPHERE_SAFETY_VERSION == 11
    assert "bounded_safety" not in v11_ckpt and "burning_sound_id" not in v11_ckpt
    v11_scores = net.scores(seen).detach()

    # Invalid burning_sound_id arguments refused cleanly without mutating net.
    with pytest.raises(ValueError, match="disagrees with priors"):
        net.add_bounded_safety(priors=bundle, burning_sound_id=burning_id + 1)
    with pytest.raises(ValueError, match="disagrees with priors"):
        net.add_bounded_safety(priors=bundle, burning_sound_id=True)
    for bad_id in (None, True, -1, "burning"):
        with pytest.raises(ValueError, match="burning_sound_id"):
            net.add_bounded_safety(burning_sound_id=bad_id)

    # Missing required schema fields/actions rejected.
    loop_idx = schema.kind("loop_state")
    for trim, match_err in (
        (
            layout.Schema(
                kinds=schema.kinds,
                fields=schema.fields,
                acts=tuple(a for a in schema.acts if a != "open_sector_map"),
                slots=schema.slots,
                situations=schema.situations,
                names=schema.names,
                hidden=schema.hidden,
                bundle=schema.bundle,
            ),
            "missing bounded safety actions",
        ),
        (
            layout.Schema(
                kinds=tuple(k for k in schema.kinds if k != "loop_state"),
                fields=tuple(f for i, f in enumerate(schema.fields) if i != loop_idx),
                acts=schema.acts,
                slots=schema.slots,
                situations=schema.situations,
                names=schema.names,
                hidden=schema.hidden,
                bundle=schema.bundle,
            ),
            "missing loop_state record kind",
        ),
        (
            layout.Schema(
                kinds=schema.kinds,
                fields=tuple(() if i == loop_idx else f for i, f in enumerate(schema.fields)),
                acts=schema.acts,
                slots=schema.slots,
                situations=schema.situations,
                names=schema.names,
                hidden=schema.hidden,
                bundle=schema.bundle,
            ),
            "missing loop_state active field",
        ),
    ):
        tnet = model.Net(trim, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        tnet.add_room_links()
        tnet.add_route_distance()
        tnet.add_repair_crew()
        tnet.add_center_rooms()
        tnet.add_oxygen_response()
        tnet.add_split_critic()
        tnet.add_crew_survival()
        tnet.add_atmosphere_safety()
        with pytest.raises(ValueError, match=match_err):
            tnet.add_bounded_safety(priors=bundle)

    # Zero RNG draws, single attachment.
    rng_state = torch.random.get_rng_state()
    net.add_bounded_safety(priors=bundle)
    assert torch.equal(rng_state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_bounded_safety(priors=bundle)

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    mat_seen = packed_seen.materialize()
    assert torch.equal(mat_seen.exit_jump_progress, seen.exit_jump_progress)
    assert torch.equal(mat_seen.at_exit, seen.at_exit)
    assert torch.equal(mat_seen.dark_visibly_clean_airlock, seen.dark_visibly_clean_airlock)

    values = net.policy_and_values(mat_seen, hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.isfinite(logs[seen.offered]).all()
    assert torch.isneginf(logs[~seen.offered]).all()

    # 1. Dark room airlock gating by burning_off:
    # Frame 0 (dark + burning OFF): airlock_open & venting open_all divided by 8 vs v11; airlock_close invariant!
    exp0 = v11_scores[0].exp()
    exp0[[1, 2]] /= 8
    exp0 /= exp0.sum()
    torch.testing.assert_close(logs[0].exp(), exp0)
    torch.testing.assert_close(logs[0, 0] - logs[0, 3], v11_scores[0, 0] - v11_scores[0, 3])
    # Frame 1 (dark + burning ON) and Frame 2 (dark + burning UNKNOWN): identical to v11 (no dark airlock penalty)!
    torch.testing.assert_close(logs[1], v11_scores[1])
    torch.testing.assert_close(logs[2], v11_scores[2])
    # Frame 3 (bright clean + burning ON): atmosphere_signals[..., 2] already active in v11 -> identical to v11!
    torch.testing.assert_close(logs[3], v11_scores[3])

    # 2. Exit beacon routing at init:
    # Frame 4 (at exit in sector 6): jump away (idx 0) /= 4, dead-end (idx 1) unchanged, open_sector_map *= 4!
    # Relative odds open_sector_map vs jump-away = 16x!
    exp4 = v11_scores[4].exp()
    exp4[0] /= 4
    exp4[2] *= 4
    exp4 /= exp4.sum()
    torch.testing.assert_close(logs[4].exp(), exp4)
    torch.testing.assert_close(
        (logs[4, 2] - logs[4, 0]) - (v11_scores[4, 2] - v11_scores[4, 0]),
        torch.tensor(math.log(16.0)),
    )
    # Frame 5 (at exit with NO jumps): open_sector_map *= 4 vs close_windows, finite gradients!
    torch.testing.assert_close(
        (logs[5, 0] - logs[5, 1]) - (v11_scores[5, 0] - v11_scores[5, 1]),
        torch.tensor(math.log(4.0)),
    )
    # Frame 6 (sector 8 at exit): identical to v11 (at_exit == 0, exit_jump_progress == 0)!
    torch.testing.assert_close(logs[6], v11_scores[6])

    # Unit slope at init for exit_sector_map and atmosphere_safety.
    g_exit = torch.autograd.grad(logs[4, 2] - logs[4, 3], net.exit_sector_map.bias, retain_graph=True)[0]
    torch.testing.assert_close(g_exit, torch.tensor([1.0]))
    g_dark = torch.autograd.grad(logs[0, 1] - logs[0, 3], net.atmosphere_safety.bias, retain_graph=True)[0]
    torch.testing.assert_close(g_dark, torch.tensor([0.0, 0.0, 1.0]))
    # Zero gradient from graded value head (hidden isolation).
    values.graded.sum().backward()
    assert all(param.grad is None for param in net.exit_sector_map.parameters())

    # 3. Record & candidate permutation invariance of v12 forward scores!
    prng = np.random.default_rng(777)
    perm_frames = [
        _permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in (f_dark_off, f_exit)
    ]
    with torch.no_grad():
        orig_2 = net.scores(model.see([f_dark_off, f_exit], schema))
        perm_2 = net.scores(model.see(perm_frames, schema))
    # Re-apply the exact candidate permutations to compare per-candidate log-probs.
    prng = np.random.default_rng(777)
    for row_idx, f in enumerate((f_dark_off, f_exit)):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_2[row_idx, : len(c_perm)], orig_2[row_idx, c_perm], atol=1e-5, rtol=1e-5)

    # 4. Hard sign-flip immunity: slam all 6 bounded head biases/weights to +/- 100!
    saved_state = copy.deepcopy(net.state_dict())
    try:
        for extreme in (-100.0, 100.0):
            with torch.no_grad():
                for head in (
                    net.route_distance,
                    net.exit_sector_map,
                    net.repair_crew,
                    net.oxygen_response,
                    net.crew_survival,
                    net.atmosphere_safety,
                ):
                    head.bias.fill_(extreme)
                    head.weight.fill_(extreme * 0.1)
            _, whole = net.read(seen)
            cap = net.bound_cap
            log4, log8 = math.log(4), math.log(8)
            for head, init_b in (
                (net.route_distance, log4),
                (net.exit_sector_map, log4),
                (net.repair_crew, (log8, -log8)),
                (net.oxygen_response, (log8, -log8, -log8)),
                (net.crew_survival, (log8, -log8, -log8, log8, -log8, -log8)),
                (net.atmosphere_safety, (log8, -log8, -log8)),
            ):
                bounded_w = model._bound(head(whole), init_b, cap)
                ref = bounded_w.new_tensor(init_b) if isinstance(init_b, tuple) else torch.tensor(init_b)
                assert ((bounded_w >= ref - cap - 1e-6) & (bounded_w <= ref + cap + 1e-6)).all()
                assert (torch.sign(bounded_w) == torch.sign(ref)).all()
            ext_vals = net.policy_and_values(seen, hidden)
            assert torch.isfinite(ext_vals.log_p[seen.offered]).all()
            assert torch.isfinite(ext_vals.h_loss).all()
    finally:
        net.load_state_dict(saved_state)

    # 5. PPO update_targets moves exit_sector_map cleanly with finite gradients.
    before_exit_bias = net.exit_sector_map.bias.item()
    picks = torch.tensor([0, 0, 0, 0, 2, 0, 0])
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=picks,
        logs=logs[torch.arange(len(frames)), picks].detach(),
        rewards=torch.zeros(len(frames)),
    )
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4, grader_rate=3e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]),
        torch.zeros(len(frames)),
        torch.zeros(len(frames)),
    )
    assert net.exit_sector_map.bias.item() > before_exit_bias
    assert net.exit_sector_map.weight.count_nonzero()
    assert all(torch.isfinite(param).all() for param in net.exit_sector_map.parameters())

    # 6. Strict v12 checkpoint save/restore, v11 backward compatibility, and tamper rejections.
    v12_ckpt = model.checkpoint(net)
    assert v12_ckpt["version"] == model.BOUNDED_SAFETY_VERSION == 12
    assert v12_ckpt["bounded_safety"] is True and v12_ckpt["burning_sound_id"] == burning_id
    restored = model.restore(v12_ckpt, schema, priors=bundle)
    assert restored.bounded_safety is True and restored.burning_sound_id == burning_id
    assert torch.equal(restored.scores(seen), net.scores(seen))
    assert torch.equal(restored.expect(seen), net.expect(seen))
    assert torch.equal(restored.grade(seen, hidden), net.grade(seen, hidden))
    restored_v11 = model.restore(v11_ckpt, schema, priors=bundle)
    assert restored_v11.bounded_safety is False and torch.equal(restored_v11.scores(seen), v11_scores)
    for bad in (
        v11_ckpt | {"bounded_safety": True},
        v11_ckpt | {"burning_sound_id": burning_id},
        v11_ckpt | {"bounded_safety": True, "burning_sound_id": burning_id},
        v11_ckpt | {"version": 12},
        v12_ckpt | {"version": 11},
        v12_ckpt | {"bounded_safety": False},
        v12_ckpt | {"bounded_safety": 1},
        v12_ckpt | {"burning_sound_id": True},
        v12_ckpt | {"burning_sound_id": -1},
        {k: v for k, v in v12_ckpt.items() if k != "bounded_safety"},
        {k: v for k, v in v12_ckpt.items() if k != "burning_sound_id"},
        {k: v for k, v in v12_ckpt.items() if k != "atmosphere_safety"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(ValueError, match="disagrees with priors"):
        model.restore(v12_ckpt | {"burning_sound_id": burning_id + 1}, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v12_ckpt | {"state_dict": v11_ckpt["state_dict"]}, schema, priors=bundle)


def test_o2_broken_flags_and_permutation_invariance(atmosphere):
    _, schema, _, p, frame = atmosphere
    shields, o2, helm, med = p["systems"]
    offers = [{"type": "return_stations"}, {"type": "advance_event"}]

    def flag_for(systems_list):
        f = frame(copy.deepcopy(p) | {"systems": systems_list}, actions=offers)
        out = o2_broken_flags([f], schema)
        assert out.dtype == np.float32 and out.shape == (1,)
        return float(out[0]), f

    # 1. O2 health == 0 -> 1.0 (both max_health=1 and max_health=2).
    val0, f_broken = flag_for([shields, o2 | {"health": 0, "max_health": 1}, helm, med])
    assert val0 == 1.0
    assert flag_for([shields, o2 | {"health": 0, "max_health": 2}, helm, med])[0] == 1.0

    # 2. Partial damage 0 < health < max_health MUST remain strictly 0.0!
    assert flag_for([shields, o2 | {"health": 1, "max_health": 2}, helm, med])[0] == 0.0
    assert flag_for([shields, o2 | {"health": 1, "max_health": 1}, helm, med])[0] == 0.0

    # 3. Unknown O2 health, missing O2 system, or duplicate O2 system -> 0.0!
    assert flag_for([shields, o2 | {"health": None, "max_health": 1}, helm, med])[0] == 0.0
    assert flag_for([shields, helm, med])[0] == 0.0
    sys_kind = schema.kind("system")
    id_slot = schema.fields[sys_kind].index("id")
    h_slot = schema.fields[sys_kind].index("health")
    vals_dup = f_broken.values.copy()
    states_dup = f_broken.states.copy()
    non_o2 = next(r for r in np.flatnonzero(f_broken.kinds == sys_kind) if f_broken.values[r, id_slot] != 2.0)
    vals_dup[non_o2, id_slot] = 2.0
    vals_dup[non_o2, h_slot] = 0.0
    states_dup[non_o2, h_slot] = layout.KNOWN
    assert o2_broken_flags([replace(f_broken, values=vals_dup, states=states_dup)], schema).tolist() == [0.0]

    # 4. Record & candidate permutation invariance.
    rng = np.random.default_rng(1301)
    f_perm = _permute_frame(f_broken, rng.permutation(len(f_broken.kinds)), rng.permutation(len(f_broken.acts)))
    assert o2_broken_flags([f_perm], schema).tolist() == [1.0]


def test_spare_power_signals_channels_exemptions_and_permutation_invariance(atmosphere):
    bundle, schema, obs_base, p, _ = atmosphere
    shields, o2, helm, med = p["systems"]
    weapons_sys = dict(
        shields,
        id=3,
        name="system3",
        room=4,
        power=2,
        capacity=3,
        effective_power=2,
        max_power=3,
        health=3,
        max_health=3,
        bonus_power=0,
        battery_power=0,
        ion_locks=0,
        hack=0,
        power_cap=1000,
    )
    drones_sys = dict(
        weapons_sys,
        id=4,
        name="Weaver",
        room=7,
        power=0,
        capacity=2,
        effective_power=0,
        max_power=2,
        health=2,
        max_health=2,
    )
    w_bl2 = dict(p["weapons"][0], slot=0, name="LASER_BURST_2", power=2, bonus_power=0, powered=True)
    w_art = dict(p["weapons"][0], slot=1, name="MISSILES_1", power=1, bonus_power=0, powered=False)
    d_base = dict.fromkeys((*visible.OWN_DRONE, "rebuilding")) | {
        "slot": 0,
        "name": "Pebble",
        "type": 1,
        "power": 2,
        "bonus_power": 0,
        "powered": False,
        "deployed": False,
        "dead": False,
        "destroyed_timer": 0,
        "rebuilding": False,
    }
    base_player = copy.deepcopy(p) | {
        "reactor": {
            "used": 6,
            "installed": 8,
            "max": 8,
            "available": 2,
            "battery": 0,
            "battery_max": 0,
            "upgrade_cost": 20,
        },
        "systems": [shields, o2 | {"power": 1, "effective_power": 1, "functioning": True}, weapons_sys, helm, med],
        "weapons": [w_bl2, w_art],
        "drones": [],
    }
    non_combat_obs = obs_base | {"hazards": obs_base["hazards"] | {"storm": False}, "enemy": None}
    combat_enemy = copy.deepcopy(obs_base["enemy"]) | {"hostile": True, "destroyed": False}

    def eval_sp(player_dict, offers, *, enemy=None, hazards=None):
        full = non_combat_obs | {"player": player_dict, "enemy": enemy}
        if hazards is not None:
            full["hazards"] = non_combat_obs["hazards"] | hazards
        f = encode.encode_decision(full, offers, bundle, schema=schema, directional_airlocks=True).frame
        sig = spare_power_signals([f], schema, len(offers))
        assert sig.dtype == np.float32 and sig.shape == (1, len(offers), 2)
        return tuple(np.flatnonzero(ch).tolist() for ch in sig[0].T), f

    # 1. Channel 0 (unnecessary_depower): storm-free, spare=2, max_unpowered_weapon=1 <= 2 -> no_swap_needed!
    down_offers = [
        {"type": "power", "system": 0, "level": 1},  # idx 0: power_down shields -> Ch0 (combat & macro)
        {"type": "power", "system": 3, "level": 1},  # idx 1: power_down weapons -> Ch0 (combat & macro)
        {"type": "power", "system": 2, "level": 0},  # idx 2: power_down oxygen -> NOT Ch0
        {"type": "weapon_power", "slot": 0, "on": False},  # idx 3: weapon_power_off -> Ch0 ONLY non-combat!
        {"type": "advance_event"},  # idx 4
    ]
    ch_nc, f_nc = eval_sp(base_player, down_offers, enemy=None)
    assert ch_nc == ([0, 1, 3], [])
    # In combat: power_down shields/weapons stay marked, weapon_power_off strictly EXEMPT!
    ch_cb, _ = eval_sp(base_player, down_offers, enemy=combat_enemy)
    assert ch_cb == ([0, 1], [])
    # Destroyed or neutral enemy is non-combat -> weapon_power_off fires!
    assert eval_sp(base_player, down_offers, enemy=combat_enemy | {"destroyed": True})[0] == ([0, 1, 3], [])
    assert eval_sp(base_player, down_offers, enemy=combat_enemy | {"hostile": False})[0] == ([0, 1, 3], [])

    # Plasma storm / throttled reactor / unknown storm / zero spare exemptions -> ALL zero!
    assert eval_sp(base_player, down_offers, hazards={"storm": True})[0] == ([], [])
    assert eval_sp(base_player, down_offers, hazards={"storm": None})[0] == ([], [])
    throttled = copy.deepcopy(base_player)
    throttled["reactor"]["max"] = 7  # r_max != r_inst
    assert eval_sp(throttled, down_offers)[0] == ([], [])
    unk_inst = copy.deepcopy(base_player)
    unk_inst["reactor"]["installed"] = None
    assert eval_sp(unk_inst, down_offers)[0] == ([], [])
    no_spare = copy.deepcopy(base_player)
    no_spare["reactor"]["used"] = 8
    assert eval_sp(no_spare, down_offers)[0] == ([], [])
    # Backup battery spare works when reactor is full (and storm-free, r_max == r_inst)!
    bat_spare = copy.deepcopy(no_spare)
    bat_spare["reactor"] |= {"battery": 1, "battery_max": 2}
    assert eval_sp(bat_spare, down_offers)[0] == ([0, 1, 3], [])

    # Swap-needed exemptions: unpowered 2-bar weapon with spare=1 -> no_swap_needed=False!
    swap_wep = copy.deepcopy(base_player)
    swap_wep["reactor"]["used"] = 7  # spare = 1
    swap_wep["weapons"] = [w_bl2, w_art | {"power": 2, "bonus_power": 0, "powered": False}]
    assert eval_sp(swap_wep, down_offers)[0] == ([], [])
    # With Zoltan bonus_power=1 on that 2-bar weapon (need=1 <= spare=1) -> fires!
    swap_wep_z = copy.deepcopy(swap_wep)
    swap_wep_z["weapons"][1]["bonus_power"] = 1
    assert eval_sp(swap_wep_z, down_offers)[0] == ([0, 1, 3], [])
    # Zoltan in weapons MUST NOT double-count bonus_power as free_wep (need=3-1=2 > spare=1)!
    zoltan_nodouble = copy.deepcopy(base_player)
    zoltan_nodouble["reactor"]["used"] = 7  # spare = 1
    zoltan_nodouble["systems"][2] |= {"power": 0, "bonus_power": 1, "effective_power": 1}
    zoltan_nodouble["weapons"] = [
        w_bl2 | {"power": 3, "bonus_power": 1, "powered": False},
        w_art | {"power": 1, "bonus_power": 0, "powered": False},
    ]
    assert eval_sp(zoltan_nodouble, [down_offers[0], down_offers[4]])[0] == ([], [])
    # Unpowered 2-bar drone with spare=1 -> no_swap_needed=False! 1-bar drone with spare=1 -> fires!
    swap_dr = copy.deepcopy(base_player)
    swap_dr["reactor"]["used"] = 7
    swap_dr["systems"].append(drones_sys)
    swap_dr["drones"] = [d_base]  # power=2
    assert eval_sp(swap_dr, down_offers)[0] == ([], [])
    swap_dr["drones"] = [d_base | {"power": 1}]
    assert eval_sp(swap_dr, down_offers)[0] == ([0, 1, 3], [])
    # Unknown weapon/drone fields -> conservatively 0!
    unk_wep = copy.deepcopy(base_player)
    unk_wep["weapons"][1]["power"] = None
    assert eval_sp(unk_wep, down_offers)[0] == ([], [])

    # Weapons-system capacity swap exemption (Finding #1):
    # Damaged weapons (max_power=2, eff=1: Artemis 1 on, BL2 2 off) with spare=5 -> shields power_down STILL guarded,
    # while weapons power_down and weapon_power_off are EXEMPT so Artemis can be swapped out for BL2!
    dmg_wep_swap = copy.deepcopy(base_player)
    dmg_wep_swap["reactor"]["used"] = 3  # spare = 5
    dmg_wep_swap["systems"][2] |= {"health": 2, "max_power": 2, "power": 1, "effective_power": 1}
    dmg_wep_swap["weapons"] = [
        w_bl2 | {"powered": False},
        w_art | {"powered": True},
    ]
    swap_down_offers = [
        {"type": "power", "system": 0, "level": 1},  # idx 0: shields power_down -> Ch0 STILL marked
        {"type": "power", "system": 3, "level": 0},  # idx 1: weapons power_down -> EXEMPT (swap needed!)
        {"type": "weapon_power", "slot": 1, "on": False},  # idx 2: weapon_power_off Artemis -> EXEMPT!
        {"type": "advance_event"},
    ]
    assert eval_sp(dmg_wep_swap, swap_down_offers, enemy=None)[0] == ([0], [])
    assert eval_sp(dmg_wep_swap, swap_down_offers, enemy=combat_enemy)[0] == ([0], [])
    # Full 3/3 weapons with a 3rd 1-bar non-missile weapon unpowered -> shields guarded, weapons swap exempt!
    full3_swap = copy.deepcopy(base_player)
    full3_swap["systems"][2] |= {"power": 3, "effective_power": 3}
    w_third = copy.deepcopy(w_bl2) | {"slot": 2, "power": 1, "bonus_power": 0, "powered": False, "missiles": 0}
    full3_swap["weapons"] = [w_bl2 | {"powered": True}, w_art | {"powered": True}, w_third]
    full3_down_offers = [
        down_offers[0],
        {"type": "power", "system": 3, "level": 2},
        down_offers[2],
        down_offers[3],
        down_offers[4],
    ]
    assert eval_sp(full3_swap, full3_down_offers, enemy=None)[0] == ([0], [])
    # If the blocked 3rd weapon needs missiles and player has 0 missiles, no swap is possible -> weapons guarded again!
    full3_nomis = copy.deepcopy(full3_swap)
    full3_nomis["missiles"] = 0
    full3_nomis["weapons"][2]["missiles"] = 1
    assert eval_sp(full3_nomis, full3_down_offers, enemy=None)[0] == ([0, 1, 3], [])
    # If the unpowered 3rd weapon exceeds max_power (need=4 > max_power=3), no swap can fit it -> weapons guarded!
    full3_toobig = copy.deepcopy(full3_swap)
    full3_toobig["weapons"][2]["power"] = 4
    full3_toobig["reactor"]["used"] = 4  # spare=4 so reactor no_swap_needed stays True
    assert eval_sp(full3_toobig, full3_down_offers, enemy=None)[0] == ([0, 1, 3], [])
    # Unknown player missiles while blocked missile weapon exists -> conservatively exempt weapons swap!
    full3_unkmis = copy.deepcopy(full3_nomis)
    full3_unkmis["missiles"] = None
    assert eval_sp(full3_unkmis, full3_down_offers, enemy=None)[0] == ([0], [])

    # 2. Channel 1 (repower_combat_core): strictly non-combat, storm-free!
    depowered = copy.deepcopy(base_player)
    depowered["reactor"]["used"] = 2  # spare = 6
    depowered["systems"][0] |= {"power": 0, "effective_power": 0, "functioning": False}
    depowered["systems"][2] |= {"power": 0, "effective_power": 0, "functioning": False}
    depowered["weapons"] = [w_bl2 | {"powered": False}, w_art | {"powered": False}]
    up_offers = [
        {"type": "power", "system": 0, "level": 1},  # idx 0: power_up shields
        {"type": "power", "system": 3, "level": 1},  # idx 1: power_up weapons (NOT Ch1; weapon_power_on is Ch1)
        {"type": "weapon_power", "slot": 0, "on": True},  # idx 2: weapon_power_on BL2 (need=2)
        {"type": "weapon_power", "slot": 1, "on": True},  # idx 3: weapon_power_on Artemis (need=1)
        {"type": "advance_event"},  # idx 4
    ]
    ch_up, f_up = eval_sp(depowered, up_offers, enemy=None)
    assert ch_up == ([], [0, 2, 3])
    # STRICTLY ZERO in combat (hostile enemy, intruder_alert, jumping, or unknown combat flags)!
    for enemy_c, pl_chg in (
        (combat_enemy, {}),
        (None, {"intruder_alert": True}),
        (None, {"jumping": True}),
        (None, {"intruder_alert": None}),
        (combat_enemy | {"hostile": None}, {}),
        (combat_enemy | {"destroyed": None}, {}),
    ):
        assert eval_sp(copy.deepcopy(depowered) | pl_chg, up_offers, enemy=enemy_c)[0][1] == []
    # Plasma storm -> Ch1 strictly 0!
    assert eval_sp(depowered, up_offers, hazards={"storm": True})[0][1] == []
    # Spare = 1: shields needs 2 (0->2) so NOT marked, BL2 needs 2 so NOT marked, Artemis needs 1 so MARKED!
    one_spare = copy.deepcopy(depowered)
    one_spare["reactor"]["used"] = 7
    assert eval_sp(one_spare, up_offers)[0] == ([], [3])
    # Shields with 1 Zoltan bonus bar (sh_cur=1, sh_lim=2) + spare=1 -> shields power_up MARKED!
    one_spare_z = copy.deepcopy(one_spare)
    one_spare_z["systems"][0] |= {"bonus_power": 1, "effective_power": 1}
    assert eval_sp(one_spare_z, [up_offers[0] | {"level": 2}, *up_offers[1:]])[0] == ([], [0, 3])
    # Shields already at 2 bars (capacity=4, sh_lim=2) -> NOT marked; ioned/hacked/capped -> NOT marked!
    sh_full = copy.deepcopy(depowered)
    sh_full["systems"][0] |= {"power": 2, "capacity": 4, "max_power": 4, "health": 4, "effective_power": 2}
    assert eval_sp(sh_full, [up_offers[0] | {"level": 3}, *up_offers[1:]])[0] == ([], [2, 3])
    for sh_chg in (
        {"ion_locks": 1},
        {"ion_locks": -1},
        {"hack": 1},
        {"power_cap": 0},
        {"health": 0},
        {"health": 1, "max_power": 1},  # Damaged 1-bar Shields: Bars.key(True) is False (2-bar bubble step)
    ):
        bad_sh = copy.deepcopy(depowered)
        bad_sh["systems"][0] |= sh_chg
        assert eval_sp(bad_sh, up_offers)[0] == ([], [2, 3])
    # 0-missile player (or unknown missiles) exempts missile weapon_power_on (Bars.slot is False), keeps laser marked!
    for mis_val in (0, None):
        no_mis = copy.deepcopy(depowered) | {"missiles": mis_val}
        no_mis["weapons"][1]["missiles"] = 1
        assert eval_sp(no_mis, up_offers)[0] == ([], [0, 2])
    unk_wep_mis = copy.deepcopy(depowered)
    unk_wep_mis["weapons"][1]["missiles"] = None
    assert eval_sp(unk_wep_mis, up_offers)[0] == ([], [0, 2])
    # Weapons effective_power >= 2, ioned, hacked, or max_power=1 (damaged) exemptions!
    wep_ge2 = copy.deepcopy(depowered)
    wep_ge2["systems"][2] |= {"power": 2, "effective_power": 2}
    wep_ge2["weapons"][0]["powered"] = True
    assert eval_sp(wep_ge2, [up_offers[0], up_offers[3], up_offers[4]])[0] == ([], [0])
    wep_dmg = copy.deepcopy(depowered)
    wep_dmg["systems"][2] |= {"health": 1, "max_power": 1}
    assert eval_sp(wep_dmg, up_offers)[0] == ([], [0, 3])  # BL2 (need 2) blocked, Artemis (need 1) ok!
    for wep_chg in ({"ion_locks": 1}, {"hack": 2}):
        bad_wep = copy.deepcopy(depowered)
        bad_wep["systems"][2] |= wep_chg
        assert eval_sp(bad_wep, up_offers)[0] == ([], [0])

    # 3. Record & candidate permutation invariance on both Ch0 and Ch1!
    rng = np.random.default_rng(1302)
    for f_orig, offers_orig in ((f_nc, down_offers), (f_up, up_offers)):
        orig = spare_power_signals([f_orig], schema, len(offers_orig))[0]
        rec_p = rng.permutation(len(f_orig.kinds))
        cand_p = rng.permutation(len(f_orig.acts))
        f_perm = _permute_frame(f_orig, rec_p, cand_p)
        np.testing.assert_array_equal(spare_power_signals([f_perm], schema, len(offers_orig))[0], orig[cand_p])


def test_waste_guard_signals_and_permutation_invariance(atmosphere):
    bundle, schema, obs_base, p, _ = atmosphere
    shields, o2, helm, med = p["systems"]
    drones_sys = dict(shields, id=4, name="Weaver", room=7, power=0, effective_power=0)
    hacking_sys = dict(shields, id=15, name="Weaver", room=4, power=0, effective_power=0)
    shop = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 1,
        "sell": [],
        "items": [
            {
                "id": 10,
                "kind": "drone_parts",
                "page": None,
                "name": None,
                "system": None,
                "price": 8,
                "free": None,
                "left": 3,
                "available": True,
            },
            {
                "id": 11,
                "kind": "fuel",
                "page": None,
                "name": None,
                "system": None,
                "price": 3,
                "free": None,
                "left": 3,
                "available": True,
            },
            {
                "id": 12,
                "kind": "repair",
                "page": None,
                "name": None,
                "system": None,
                "price": 2,
                "free": None,
                "left": None,
                "available": True,
            },
        ],
    }
    crew_screen = {
        "open": True,
        "locked": False,
        "rows": [
            {"name": "c0", "species": "human", "row": 0, "crew": 0},
            {"name": "c1", "species": "human", "row": 1, "crew": 1},
        ],
    }
    offers = [
        {"type": "buy", "item": 10},  # idx 0: buy drone_parts -> Ch0 without drones/hacking
        {"type": "buy", "item": 11},  # idx 1: buy fuel -> NEVER Ch0
        {"type": "buy", "item": 12},  # idx 2: buy repair -> NEVER Ch0
        {"type": "dismiss", "row": 0},  # idx 3: dismiss -> Ch1 when crew_over_full == 0
        {"type": "dismiss", "row": 1},  # idx 4: dismiss -> Ch1 when crew_over_full == 0
        {"type": "close_windows"},  # idx 5
    ]

    def eval_wg(systems_list, over_full=False):
        pl = copy.deepcopy(p) | {"systems": systems_list, "crew_over_full": over_full}
        full = obs_base | {"player": pl, "shop": shop, "crew_screen": crew_screen}
        f = encode.encode_decision(full, offers, bundle, schema=schema, directional_airlocks=True).frame
        sig = waste_guard_signals([f], schema, len(offers))
        assert sig.dtype == np.float32 and sig.shape == (1, len(offers), 2)
        return tuple(np.flatnonzero(ch).tolist() for ch in sig[0].T), f

    # Without Drones or Hacking and crew_over_full == False -> Ch0=[0], Ch1=[3, 4]!
    ch_base, f_base = eval_wg([shields, o2, helm, med], over_full=False)
    assert ch_base == ([0], [3, 4])

    # Owning Drones (id=4) OR Hacking (id=15) exempts drone_parts purchase!
    assert eval_wg([shields, o2, helm, med, drones_sys], over_full=False)[0] == ([], [3, 4])
    assert eval_wg([shields, o2, helm, med, hacking_sys], over_full=False)[0] == ([], [3, 4])

    # 9th-crew overflow (crew_over_full=True) or UNKNOWN crew_over_full -> dismiss strictly EXEMPT!
    assert eval_wg([shields, o2, helm, med], over_full=True)[0] == ([0], [])
    assert eval_wg([shields, o2, helm, med], over_full=None)[0] == ([0], [])

    # Unknown system ID or incomplete system count -> conservatively exempt Ch0!
    sys_kind = schema.kind("system")
    id_slot = schema.fields[sys_kind].index("id")
    st_unk_sys = f_base.states.copy()
    st_unk_sys[np.flatnonzero(f_base.kinds == sys_kind)[0], id_slot] = layout.UNKNOWN
    got_unk = waste_guard_signals([replace(f_base, states=st_unk_sys)], schema, len(offers))[0]
    assert np.flatnonzero(got_unk[:, 0]).tolist() == []
    assert np.flatnonzero(got_unk[:, 1]).tolist() == [3, 4]

    # Strict record & candidate permutation invariance.
    rng = np.random.default_rng(1303)
    rec_p = rng.permutation(len(f_base.kinds))
    cand_p = rng.permutation(len(f_base.acts))
    f_perm = _permute_frame(f_base, rec_p, cand_p)
    orig = waste_guard_signals([f_base], schema, len(offers))[0]
    np.testing.assert_array_equal(waste_guard_signals([f_perm], schema, len(offers))[0], orig[cand_p])


def test_v13_combat_readiness_end_to_end_bounds_gradients_invariance_and_checkpoints(atmosphere):
    from test_fullgame import route_map

    bundle, schema, obs_base, p, _ = atmosphere
    shields, o2, helm, med = p["systems"]
    weapons_sys = dict(
        shields,
        id=3,
        name="system3",
        room=4,
        power=0,
        capacity=3,
        effective_power=0,
        max_power=3,
        health=3,
        max_health=3,
        bonus_power=0,
        battery_power=0,
        ion_locks=0,
        hack=0,
        power_cap=1000,
    )
    w_bl2 = dict(p["weapons"][0], slot=0, name="LASER_BURST_2", power=2, bonus_power=0, powered=False)
    w_art = dict(p["weapons"][0], slot=1, name="MISSILES_1", power=1, bonus_power=0, powered=False)
    combat_enemy = copy.deepcopy(obs_base["enemy"]) | {"hostile": True, "destroyed": False}
    nc_hazards = obs_base["hazards"] | {"storm": False}
    loops_off = dict.fromkeys(visible.SOUND_LOOPS, False)

    def make_frame(obs_dict, actions):
        return encode.encode_decision(obs_dict, actions, bundle, schema=schema, directional_airlocks=True).frame

    # Frame 0 & Frame 1: Exit-beacon routing in non-combat vs combat!
    rmap = route_map()
    for loc in rmap["map"]["locations"]:
        if loc["id"] == 11:
            loc["links"] = [5, 9]
    rmap["map"]["here"] = 11
    obs_exit_nc = visible.mask(rmap) | {"enemy": None, "hazards": nc_hazards, "loops": loops_off}
    obs_exit_cb = obs_exit_nc | {"enemy": combat_enemy}
    exit_offers = [
        {"type": "jump", "beacon": 5, "arrive": False},  # idx 0: exit_jump_progress = -1
        {"type": "jump", "beacon": 9, "arrive": False},  # idx 1: unreachable -> 0
        {"type": "open_sector_map"},  # idx 2: at_exit -> +log(4) non-combat only
        {"type": "close_windows"},  # idx 3: baseline
    ]
    f_exit_nc = make_frame(obs_exit_nc, exit_offers)
    f_exit_cb = make_frame(obs_exit_cb, exit_offers)

    # Frames 2, 3, 4: O2-broken recall protection (broken+offered, broken+not-offered, partial-damage exempt)
    # No crew repairing or dispatched to O2 so v12 oxygen_signals[..., 1] (hold) == 0!
    p_o2_base = copy.deepcopy(p) | {
        "systems": [shields, o2 | {"health": 0, "max_health": 2}, helm, med],
        "crew": [dict(c, room=0, repairing=False) for c in p["crew"]],
        "destinations": [],
    }
    f_o2_brk_ret = make_frame(
        obs_base | {"player": p_o2_base, "enemy": None, "hazards": nc_hazards, "loops": loops_off},
        [{"type": "return_stations"}, {"type": "advance_event"}],
    )
    f_o2_brk_noret = make_frame(
        obs_base | {"player": p_o2_base, "enemy": None, "hazards": nc_hazards, "loops": loops_off},
        [{"type": "save_stations"}, {"type": "advance_event"}],
    )
    p_o2_part = copy.deepcopy(p_o2_base)
    p_o2_part["systems"][1]["health"] = 1  # 0 < health < max_health -> EXEMPT!
    f_o2_partial = make_frame(
        obs_base | {"player": p_o2_part, "enemy": None, "hazards": nc_hazards, "loops": loops_off},
        [{"type": "return_stations"}, {"type": "advance_event"}],
    )

    # Frame 5 & Frame 6: SparePower in non-combat vs combat!
    p_sp_nc = copy.deepcopy(p) | {
        "reactor": {
            "used": 3,
            "installed": 8,
            "max": 8,
            "available": 5,
            "battery": 0,
            "battery_max": 0,
            "upgrade_cost": 20,
        },
        "systems": [
            shields | {"power": 0, "effective_power": 0, "functioning": False},
            o2 | {"power": 1, "effective_power": 1, "functioning": True},
            weapons_sys | {"power": 1, "effective_power": 1, "functioning": True},
            helm,
            med,
        ],
        "weapons": [w_bl2 | {"powered": False}, w_art | {"powered": True}],
        "drones": [],
    }
    sp_offers = [
        {"type": "power", "system": 0, "level": 1},  # idx 0: power_up shields -> Ch1 (*4 nc only)
        {"type": "power", "system": 3, "level": 0},  # idx 1: power_down weapons -> Ch0 (/8 both)
        {"type": "weapon_power", "slot": 0, "on": True},  # idx 2: weapon_power_on BL2 -> Ch1 (*4 nc only)
        {"type": "weapon_power", "slot": 1, "on": False},  # idx 3: weapon_power_off Art -> Ch0 (/8 nc only)
        {"type": "advance_event"},  # idx 4: baseline
    ]
    f_sp_nc = make_frame(
        obs_base | {"player": p_sp_nc, "enemy": None, "hazards": nc_hazards, "loops": loops_off},
        sp_offers,
    )
    f_sp_cb = make_frame(
        obs_base | {"player": p_sp_nc, "enemy": combat_enemy, "hazards": nc_hazards, "loops": loops_off},
        sp_offers,
    )

    # Frame 7 & Frame 8: WasteGuard (drone_parts + dismiss normal vs dismiss over_full)
    shop = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 1,
        "sell": [],
        "items": [
            {
                "id": 10,
                "kind": "drone_parts",
                "page": None,
                "name": None,
                "system": None,
                "price": 8,
                "free": None,
                "left": 3,
                "available": True,
            },
            {
                "id": 11,
                "kind": "fuel",
                "page": None,
                "name": None,
                "system": None,
                "price": 3,
                "free": None,
                "left": 3,
                "available": True,
            },
        ],
    }
    crew_screen = {
        "open": True,
        "locked": False,
        "rows": [{"name": "c0", "species": "human", "row": 0, "crew": 0}],
    }
    wg_offers = [
        {"type": "buy", "item": 10},  # idx 0: drone_parts -> /8
        {"type": "buy", "item": 11},  # idx 1: fuel -> unchanged
        {"type": "dismiss", "row": 0},  # idx 2: dismiss -> /8 when not over_full, unchanged when over_full
        {"type": "close_windows"},  # idx 3: baseline
    ]
    p_wg_norm = copy.deepcopy(p) | {"crew_over_full": False}
    p_wg_over = copy.deepcopy(p) | {"crew_over_full": True}
    f_wg_norm = make_frame(
        obs_base
        | {
            "player": p_wg_norm,
            "enemy": None,
            "hazards": nc_hazards,
            "loops": loops_off,
            "shop": shop,
            "crew_screen": crew_screen,
        },
        wg_offers,
    )
    f_wg_over = make_frame(
        obs_base
        | {
            "player": p_wg_over,
            "enemy": None,
            "hazards": nc_hazards,
            "loops": loops_off,
            "shop": shop,
            "crew_screen": crew_screen,
        },
        wg_offers,
    )

    frames = [f_exit_nc, f_exit_cb, f_o2_brk_ret, f_o2_brk_noret, f_o2_partial, f_sp_nc, f_sp_cb, f_wg_norm, f_wg_over]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    for attr in ("o2_broken", "spare_power_signals", "waste_guard_signals"):
        assert torch.equal(getattr(seen, attr), getattr(joined, attr))
    assert seen.o2_broken.tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Build v11 and v12 nets, verify prerequisite rejections before adding v13.
    torch.manual_seed(202613)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()
    v11_ckpt = model.checkpoint(net)
    v11_scores = net.scores(seen).detach()
    with pytest.raises(ValueError, match="requires bounded safety"):
        net.add_combat_readiness()
    net.add_bounded_safety(priors=bundle)
    v12_ckpt = model.checkpoint(net)
    assert v12_ckpt["version"] == model.BOUNDED_SAFETY_VERSION == 12 and "combat_readiness" not in v12_ckpt
    v12_scores = net.scores(seen).detach()

    # Missing required action in trimmed schema rejected cleanly.
    for drop_act in ("weapon_power_on", "weapon_power_off", "buy", "dismiss"):
        trim = layout.Schema(
            kinds=schema.kinds,
            fields=schema.fields,
            acts=tuple(a for a in schema.acts if a != drop_act),
            slots=schema.slots,
            situations=schema.situations,
            names=schema.names,
            hidden=schema.hidden,
            bundle=schema.bundle,
        )
        tnet = model.Net(trim, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        tnet.add_room_links()
        tnet.add_route_distance()
        tnet.add_repair_crew()
        tnet.add_center_rooms()
        tnet.add_oxygen_response()
        tnet.add_split_critic()
        tnet.add_crew_survival()
        tnet.add_atmosphere_safety()
        tnet.add_bounded_safety(priors=bundle)
        with pytest.raises(ValueError, match="missing combat readiness actions"):
            tnet.add_combat_readiness()

    # Zero RNG draws, single attachment.
    rng_state = torch.random.get_rng_state()
    net.add_combat_readiness()
    assert torch.equal(rng_state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_combat_readiness()

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    mat_seen = packed_seen.materialize()
    assert torch.equal(mat_seen.o2_broken, seen.o2_broken)
    assert torch.equal(mat_seen.spare_power_signals, seen.spare_power_signals)
    assert torch.equal(mat_seen.waste_guard_signals, seen.waste_guard_signals)

    values = net.policy_and_values(mat_seen, hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])
    assert torch.isfinite(logs[seen.offered]).all()
    assert torch.isneginf(logs[~seen.offered]).all()

    # 1. Combat-gated exit routing:
    # Frame 0 (non-combat at exit): bit-identical to v12!
    torch.testing.assert_close(logs[0], v12_scores[0], rtol=0, atol=0)
    # Frame 1 (combat at exit): removes jump-away /4 and open_sector_map *4 relative to v12!
    exp1 = v12_scores[1].exp()
    exp1[0] *= 4
    exp1[2] /= 4
    exp1 /= exp1.sum()
    torch.testing.assert_close(logs[1].exp(), exp1)

    # 2. Full O2-broken recall protection:
    # Frame 2 (o2.health==0, return_stations offered, hold==0): return_stations /= 8 vs v12!
    torch.testing.assert_close(
        (logs[2, 0] - logs[2, 1]) - (v12_scores[2, 0] - v12_scores[2, 1]),
        torch.tensor(-math.log(8.0)),
    )
    # Frame 3 (o2.health==0, return_stations NOT offered): bit-identical to v12 & ZERO grad on oxygen_response.bias[1]!
    torch.testing.assert_close(logs[3], v12_scores[3], rtol=0, atol=0)
    g_noret = torch.autograd.grad(
        logs[3, 0] - logs[3, 1], net.oxygen_response.bias, retain_graph=True, allow_unused=True
    )[0]
    assert g_noret is None or float(g_noret[1].item()) == 0.0
    # Frame 4 (0 < o2.health < max_health): bit-identical to v12!
    torch.testing.assert_close(logs[4], v12_scores[4], rtol=0, atol=0)
    # Broken O2 with crew repairing (hold == 1 AND o2_broken == 1): OR not double-counted (bit-identical to v12)!
    p_o2_repair = copy.deepcopy(p_o2_base)
    p_o2_repair["crew"][1].update(room=7, repairing=True)
    f_o2_rep = make_frame(
        obs_base | {"player": p_o2_repair, "enemy": None, "hazards": nc_hazards, "loops": loops_off},
        [{"type": "return_stations"}, {"type": "advance_event"}],
    )
    seen_rep = model.see([f_o2_rep], schema)
    assert seen_rep.o2_broken.tolist() == [1.0] and seen_rep.oxygen_signals[0, 0, 1].item() == 1.0
    v12_rep_net = model.restore(v12_ckpt, schema, priors=bundle)
    torch.testing.assert_close(net.scores(seen_rep), v12_rep_net.scores(seen_rep), rtol=0, atol=0)

    # 3. SparePower exact step-0 init shifts:
    # Frame 5 (non-combat): idx 0 (*4), idx 1 (/8), idx 2 (*4), idx 3 (/8) vs idx 4!
    exp5 = v12_scores[5].exp()
    exp5[0] *= 4
    exp5[1] /= 8
    exp5[2] *= 4
    exp5[3] /= 8
    exp5 /= exp5.sum()
    torch.testing.assert_close(logs[5].exp(), exp5)
    # Frame 6 (combat): ONLY idx 1 (/8) changes; idx 0, 2, 3 unchanged vs idx 4!
    exp6 = v12_scores[6].exp()
    exp6[1] /= 8
    exp6 /= exp6.sum()
    torch.testing.assert_close(logs[6].exp(), exp6)
    # Defensive combat gate in _policy_bounded: even if synthetic spare_power_signals sets repower_core=1 or
    # weapon_power_off unnec_dep=1 on a combat frame, _policy_bounded MUST still zero them!
    cb_seen = seen.take([6])
    forced_sp = cb_seen.spare_power_signals.clone()
    forced_sp[0, 0, 1] = 1.0  # shields power_up repower_core
    forced_sp[0, 2, 1] = 1.0  # weapon_power_on repower_core
    forced_sp[0, 3, 0] = 1.0  # weapon_power_off unnec_dep
    torch.testing.assert_close(
        net.scores(replace(cb_seen, spare_power_signals=forced_sp)),
        logs[6:7].detach(),
        rtol=0,
        atol=0,
    )

    # 4. WasteGuard exact step-0 init shifts:
    # Frame 7 (not over_full): idx 0 (/8), idx 1 (unchanged), idx 2 (/8) vs idx 3!
    exp7 = v12_scores[7].exp()
    exp7[0] /= 8
    exp7[2] /= 8
    exp7 /= exp7.sum()
    torch.testing.assert_close(logs[7].exp(), exp7)
    # Frame 8 (over_full): ONLY idx 0 (/8), idx 2 (dismiss) 100% exempt!
    exp8 = v12_scores[8].exp()
    exp8[0] /= 8
    exp8 /= exp8.sum()
    torch.testing.assert_close(logs[8].exp(), exp8)

    # 5. Exact unit gradient sech^2(0) == 1.0 at init for SparePower & WasteGuard + hidden isolation!
    g_sp0 = torch.autograd.grad(logs[5, 1] - logs[5, 4], net.spare_power.bias, retain_graph=True)[0]
    g_sp1 = torch.autograd.grad(logs[5, 0] - logs[5, 4], net.spare_power.bias, retain_graph=True)[0]
    torch.testing.assert_close(g_sp0, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(g_sp1, torch.tensor([0.0, 1.0]))
    g_wg0 = torch.autograd.grad(logs[7, 0] - logs[7, 3], net.waste_guard.bias, retain_graph=True)[0]
    g_wg1 = torch.autograd.grad(logs[7, 2] - logs[7, 3], net.waste_guard.bias, retain_graph=True)[0]
    torch.testing.assert_close(g_wg0, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(g_wg1, torch.tensor([0.0, 1.0]))
    values.graded.sum().backward()
    assert all(param.grad is None for param in (*net.spare_power.parameters(), *net.waste_guard.parameters()))

    # 6. Record & candidate permutation invariance of v13 forward scores!
    prng = np.random.default_rng(1313)
    perm_subset = (f_exit_cb, f_o2_brk_ret, f_sp_nc, f_wg_norm)
    perm_frames = [
        _permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in perm_subset
    ]
    with torch.no_grad():
        orig_s = net.scores(model.see(list(perm_subset), schema))
        perm_s = net.scores(model.see(perm_frames, schema))
    prng = np.random.default_rng(1313)
    for row_idx, f in enumerate(perm_subset):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_s[row_idx, : len(c_perm)], orig_s[row_idx, c_perm], atol=1e-5, rtol=1e-5)

    # 7. Hard sign-flip immunity across ALL 8 bounded heads (+/- 100)!
    saved_state = copy.deepcopy(net.state_dict())
    try:
        log4, log8 = math.log(4), math.log(8)
        all_heads = (
            (net.route_distance, log4),
            (net.exit_sector_map, log4),
            (net.repair_crew, (log8, -log8)),
            (net.oxygen_response, (log8, -log8, -log8)),
            (net.crew_survival, (log8, -log8, -log8, log8, -log8, -log8)),
            (net.atmosphere_safety, (log8, -log8, -log8)),
            (net.spare_power, (-log8, log4)),
            (net.waste_guard, (-log8, -log8)),
        )
        for extreme in (-100.0, 100.0):
            with torch.no_grad():
                for head, _ in all_heads:
                    head.bias.fill_(extreme)
                    head.weight.fill_(extreme * 0.1)
            _, whole = net.read(seen)
            cap = net.bound_cap
            for head, init_b in all_heads:
                bounded_w = model._bound(head(whole), init_b, cap)
                ref = bounded_w.new_tensor(init_b) if isinstance(init_b, tuple) else torch.tensor(init_b)
                assert ((bounded_w >= ref - cap - 1e-6) & (bounded_w <= ref + cap + 1e-6)).all()
                assert (torch.sign(bounded_w) == torch.sign(ref)).all()
            ext_vals = net.policy_and_values(seen, hidden)
            assert torch.isfinite(ext_vals.log_p[seen.offered]).all()
            assert torch.isfinite(ext_vals.h_loss).all()
    finally:
        net.load_state_dict(saved_state)

    # 8. PPO update_targets moves spare_power and waste_guard cleanly with finite gradients.
    sp_before = net.spare_power.bias.detach().clone()
    wg_before = net.waste_guard.bias.detach().clone()
    picks = torch.tensor([0, 0, 0, 0, 0, 0, 1, 0, 0])
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=picks,
        logs=logs[torch.arange(len(frames)), picks].detach(),
        rewards=torch.zeros(len(frames)),
    )
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4, grader_rate=3e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]),
        torch.zeros(len(frames)),
        torch.zeros(len(frames)),
    )
    assert not torch.equal(net.spare_power.bias, sp_before)
    assert not torch.equal(net.waste_guard.bias, wg_before)
    assert all(torch.isfinite(param).all() for param in (*net.spare_power.parameters(), *net.waste_guard.parameters()))

    # 9. Strict v13 checkpoint save/restore, v11 & v12 bit-identical backward compat, and tamper rejections.
    v13_ckpt = model.checkpoint(net)
    assert v13_ckpt["version"] == model.COMBAT_READINESS_VERSION == 13
    assert v13_ckpt["combat_readiness"] is True and v13_ckpt["bounded_safety"] is True
    assert v13_ckpt["burning_sound_id"] == bundle.lookup("sound", "burning")
    restored = model.restore(v13_ckpt, schema, priors=bundle)
    assert restored.combat_readiness is True and restored.bounded_safety is True
    assert torch.equal(restored.scores(seen), net.scores(seen))
    assert torch.equal(restored.expect(seen), net.expect(seen))
    assert torch.equal(restored.grade(seen, hidden), net.grade(seen, hidden))
    restored_v12 = model.restore(v12_ckpt, schema, priors=bundle)
    assert restored_v12.bounded_safety is True and restored_v12.combat_readiness is False
    assert torch.equal(restored_v12.scores(seen), v12_scores)
    restored_v11 = model.restore(v11_ckpt, schema, priors=bundle)
    assert restored_v11.bounded_safety is False and restored_v11.combat_readiness is False
    assert torch.equal(restored_v11.scores(seen), v11_scores)
    for bad in (
        v12_ckpt | {"combat_readiness": True},
        v11_ckpt | {"combat_readiness": True},
        v12_ckpt | {"version": 13},
        v13_ckpt | {"version": 12},
        v13_ckpt | {"combat_readiness": False},
        v13_ckpt | {"combat_readiness": 1},
        {k: v for k, v in v13_ckpt.items() if k != "combat_readiness"},
        {k: v for k, v in v13_ckpt.items() if k != "bounded_safety"},
        {k: v for k, v in v13_ckpt.items() if k != "burning_sound_id"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v13_ckpt | {"state_dict": v12_ckpt["state_dict"]}, schema, priors=bundle)


def _v14_ship_fixture(atmosphere):
    """Build a 4-room connected ship (0=Pilot, 4=Medbay, 7=O2, 8=Shields) with Doors, Weapons, Engines."""
    bundle, schema, obs_base, p, _ = atmosphere
    shields, o2, helm, med = p["systems"]
    doors_sys = dict(
        shields,
        id=DOORS,
        name="doors",
        room=4,
        power=1,
        capacity=1,
        effective_power=1,
        max_power=1,
        health=1,
        max_health=1,
        subsystem=True,
        functioning=True,
        ion_locks=0,
        hack=0,
    )
    weapons_sys = dict(
        shields,
        id=3,
        name="system3",
        room=8,
        power=2,
        capacity=3,
        effective_power=2,
        max_power=3,
        health=3,
        max_health=3,
        functioning=True,
        ion_locks=0,
        hack=0,
        power_cap=1000,
    )
    engines_sys = dict(
        shields,
        id=ENGINES,
        name="system0",
        room=7,
        power=1,
        capacity=2,
        effective_power=1,
        max_power=2,
        health=2,
        max_health=2,
        functioning=True,
        ion_locks=0,
        hack=0,
        power_cap=1000,
    )
    # Doors graph: 0 --d0-- 4 --d1-- 7 --d2-- 8, airlock a0 on room 0, a1 on room 7.
    # Also room 8 connects to room 4 via d3 for equal-length multi-path testing when enabled.
    d0 = dict(
        p["doors"][0], place=0, id=0, room1=0, room2=4, setting=False, drawn="closed", hacked=False, locked_down=False
    )
    d1 = dict(
        p["doors"][1], place=1, id=1, room1=4, room2=7, setting=False, drawn="closed", hacked=False, locked_down=False
    )
    d2 = dict(
        p["doors"][1], place=2, id=2, room1=7, room2=8, setting=False, drawn="closed", hacked=False, locked_down=False
    )
    a0 = dict(
        p["airlocks"][0],
        place=0,
        id=-1,
        room1=0,
        room2=-1,
        setting=False,
        drawn="closed",
        hacked=False,
        locked_down=False,
    )
    a1 = dict(
        p["airlocks"][1],
        place=1,
        id=-1,
        room1=7,
        room2=-1,
        setting=False,
        drawn="closed",
        hacked=False,
        locked_down=False,
    )
    pl = copy.deepcopy(p) | {
        "oxygen": 100,
        "missiles": 4,
        "scrap": 50,
        "hull": 25,
        "crew_count": 2,
        "intruder_alert": False,
        "boarders": [],
        "boarders_complete": True,
        "destinations": [],
        "doors": [d0, d1, d2],
        "airlocks": [a0, a1],
        "systems": [
            shields
            | {"power": 2, "effective_power": 2, "health": 2, "max_health": 2, "max_power": 2, "power_cap": 1000},
            o2 | {"power": 1, "effective_power": 1, "health": 1, "max_health": 1, "max_power": 1, "power_cap": 1000},
            helm | {"health": 1, "max_health": 1},
            med | {"power": 0, "effective_power": 0, "health": 1, "max_health": 1, "max_power": 1, "power_cap": 1000},
            doors_sys,
            weapons_sys,
            engines_sys,
        ],
        "reactor": {
            "used": 6,
            "installed": 8,
            "max": 8,
            "available": 2,
            "battery": 0,
            "battery_max": 0,
            "upgrade_cost": 20,
        },
        "weapons": [
            dict(p["weapons"][0], slot=0, name="LASER_BURST_2", power=2, bonus_power=0, powered=True, missiles=0),
            dict(p["weapons"][0], slot=1, name="MISSILES_1", power=1, bonus_power=0, powered=False, missiles=1),
        ],
        "drones": [],
    }
    pl["crew"][0].update(room=0, health_bar=49, repairing=False, controllable=True, mind_controlled=False, manning=True)
    pl["crew"][1].update(
        room=4, health_bar=49, repairing=False, controllable=True, mind_controlled=False, manning=False
    )
    obs = obs_base | {
        "player": pl,
        "enemy": None,
        "hazards": dict.fromkeys(visible.HAZARDS, False),
        "loops": dict.fromkeys(visible.SOUND_LOOPS, False),
        "limits": {"requests": 100, "beacon": 54000, "run": 100000},
    }
    return bundle, schema, obs


def test_tactical_crew_signals_fire_safe_o2_dedup_exemptions_and_permutation(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def eval_tac(pl_override, offers):
        obs = base_obs | {"player": pl_override}
        f = encode.encode_decision(obs, offers, bundle, schema=schema, directional_airlocks=True).frame
        rep, ox, dark, o2_brk = tactical_crew_signals([f], schema, len(offers))
        return rep[0], ox[0], dark[0], float(o2_brk[0]), f

    # 1. O2 de-duplication: broken O2 (room 7) safe & unstaffed -> tac_ox[0]=1 AND tac_rep[0]=0!
    pl_o2 = copy.deepcopy(base_obs["player"])
    pl_o2["systems"][1].update(health=0, max_health=1, effective_power=0, power=0)  # O2 broken
    pl_o2["systems"][0].update(health=1, max_health=2)  # Shields (room 8) also damaged
    offers_o2 = [
        {"type": "move", "crew": 0, "room": 7},  # idx 0: pilot -> O2 (dispatch + pilot relief)
        {"type": "move", "crew": 1, "room": 7},  # idx 1: non-pilot -> O2 (dispatch)
        {"type": "move", "crew": 1, "room": 8},  # idx 2: non-pilot -> Shields (repair dispatch)
        {"type": "return_stations"},  # idx 3
    ]
    rep, ox, dark, o2_brk, f_o2 = eval_tac(pl_o2, offers_o2)
    assert rep[:, 0].tolist() == [0.0, 0.0, 1.0, 0.0]  # O2 de-duplicated! Shields kept!
    assert ox[:, 0].tolist() == [1.0, 1.0, 0.0, 0.0]  # Single +log(8) on O2 dispatch!
    assert ox[:, 2].tolist() == [1.0, 0.0, 0.0, 0.0]  # Pilot relief intact!
    assert o2_brk == 1.0 and dark.tolist() == [0.0, 0.0, 0.0, 0.0]

    # 2. Fire-safe dispatch suppression:
    # (a) vis_fires >= 2 -> suppress even with full HP and no vent path (broken doors).
    pl_f2 = copy.deepcopy(pl_o2)
    pl_f2["systems"][4]["functioning"] = False  # doors broken -> not ventable
    pl_f2["rooms"][3]["fires"] = 2  # room 8 has 2 fires
    rep, _, _, _, _ = eval_tac(pl_f2, offers_o2)
    assert rep[2, 0] == 0.0

    # (b) vis_fires == 1:
    # - safe ventable room (doors ok, o2 healthy+powered, ship o2>=40, crew not in path): SUPPRESS!
    pl_fv = copy.deepcopy(base_obs["player"])
    pl_fv["systems"][0].update(health=1, max_health=2)  # room 8 damaged
    pl_fv["rooms"][3]["fires"] = 1  # room 8 has 1 fire; path 8 -> 7 -> airlock a1 is crew-free!
    rep, _, _, _, _ = eval_tac(pl_fv, [{"type": "move", "crew": 1, "room": 8}])
    assert rep[0, 0] == 0.0
    # - NOT ventable (doors broken), hb==30, o2==26 -> NOT suppressed!
    pl_f1_ok = copy.deepcopy(pl_fv)
    pl_f1_ok["systems"][4]["functioning"] = False
    pl_f1_ok["crew"][1]["health_bar"] = 30
    assert eval_tac(pl_f1_ok, [{"type": "move", "crew": 1, "room": 8}])[0][0, 0] == 1.0
    # - NOT ventable, hb==29 -> SUPPRESS!
    pl_f1_hp = copy.deepcopy(pl_f1_ok)
    pl_f1_hp["crew"][1]["health_bar"] = 29
    assert eval_tac(pl_f1_hp, [{"type": "move", "crew": 1, "room": 8}])[0][0, 0] == 0.0
    # - NOT ventable, hb==49, vis_o2==2 -> SUPPRESS!
    pl_f1_o2 = copy.deepcopy(pl_f1_ok)
    pl_f1_o2["crew"][1]["health_bar"] = 49
    pl_f1_o2["rooms"][3]["oxygen"] = OXYGEN_LOW_STRIPE
    assert eval_tac(pl_f1_o2, [{"type": "move", "crew": 1, "room": 8}])[0][0, 0] == 0.0

    # (c) (vis_o2 <= 2 OR vis_breaches >= 1) AND hb <= 24 -> SUPPRESS; hb == 25 -> KEEP!
    for room_mod in ({"oxygen": 2}, {"breaches": 1}):
        pl_ob = copy.deepcopy(base_obs["player"])
        pl_ob["systems"][0].update(health=1, max_health=2)
        pl_ob["rooms"][3].update(room_mod)
        pl_ob["crew"][1]["health_bar"] = 24
        assert eval_tac(pl_ob, [{"type": "move", "crew": 1, "room": 8}])[0][0, 0] == 0.0
        pl_ob["crew"][1]["health_bar"] = 25
        assert eval_tac(pl_ob, [{"type": "move", "crew": 1, "room": 8}])[0][0, 0] == 1.0

    # (d) Dark room (visible == False): hb <= 17 tags dark_low_hp_move=1; hb == 18 tags 0!
    pl_dark = copy.deepcopy(base_obs["player"])
    pl_dark["systems"][0].update(health=1, max_health=2)
    pl_dark["rooms"][3].update(visible=False, oxygen=None, fires=None, breaches=None)
    pl_dark["crew"][1]["health_bar"] = 17
    rep_d, _, dark_d, _, _ = eval_tac(pl_dark, [{"type": "move", "crew": 1, "room": 8}])
    assert rep_d[0, 0] == 1.0 and dark_d[0] == 1.0
    pl_dark["crew"][1]["health_bar"] = 18
    rep_d2, _, dark_d2, _, _ = eval_tac(pl_dark, [{"type": "move", "crew": 1, "room": 8}])
    assert rep_d2[0, 0] == 1.0 and dark_d2[0] == 0.0

    # 3. Exempt repair_crew[1] (leave_repair) & oxygen_response[1] (recall_hold_o2 + tactical_o2_broken):
    pl_leave = copy.deepcopy(pl_o2)
    pl_leave["crew"][1].update(room=7, repairing=True, health_bar=25)
    offers_leave = [{"type": "move", "crew": 1, "room": 4}, {"type": "return_stations"}]
    rep_s, ox_s, _, o2_s, _ = eval_tac(pl_leave, offers_leave)
    assert rep_s[0, 1] == 1.0 and ox_s[1, 1] == 1.0 and o2_s == 1.0  # Safe room + hb=25 -> kept!

    boarder_r7 = {
        "species": "human",
        "room": 7,
        "x": 10,
        "y": 10,
        "health": 100,
        "max_health": 100,
        "mind_controlled": False,
        "fighting": True,
        "drone": False,
        "stun": "none",
    }
    for mutate in (
        lambda pl: pl["rooms"][2].update(fires=1),  # vis_fires >= 1
        lambda pl: pl["rooms"][2].update(oxygen=2),  # vis_o2 <= 2
        lambda pl: pl.update(boarders=[boarder_r7], intruder_alert=True),  # visible hostile boarder
        lambda pl: pl["crew"][1].update(health_bar=24),  # crew hb <= 24
    ):
        pl_ex = copy.deepcopy(pl_leave)
        mutate(pl_ex)
        rep_e, ox_e, _, o2_e, _ = eval_tac(pl_ex, offers_leave)
        assert rep_e[0, 1] == 0.0 and ox_e[1, 1] == 0.0 and o2_e == 0.0

    # 4. Record & candidate permutation invariance!
    rng = np.random.default_rng(1403)
    rec_p = rng.permutation(len(f_o2.kinds))
    cand_p = rng.permutation(len(f_o2.acts))
    f_perm = _permute_frame(f_o2, rec_p, cand_p)
    r0, o0, d0, b0 = tactical_crew_signals([f_o2], schema, len(offers_o2))
    r1, o1, d1, b1 = tactical_crew_signals([f_perm], schema, len(offers_o2))
    np.testing.assert_array_equal(r1[0], r0[0, cand_p])
    np.testing.assert_array_equal(o1[0], o0[0, cand_p])
    np.testing.assert_array_equal(d1[0], d0[0, cand_p])
    np.testing.assert_array_equal(b1, b0)


def test_fire_vent_signals_bfs_guards_close_clean_and_permutation(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def eval_fv(pl, offers):
        f = encode.encode_decision(
            base_obs | {"player": pl}, offers, bundle, schema=schema, directional_airlocks=True
        ).frame
        sig = fire_vent_signals([f], schema, len(offers))
        return sig[0], f

    # 1. Multi-hop shortest-path BFS (burning room 8 -> d2 -> room 7 -> airlock a1; crew in room 0 and room 4).
    pl_burn = copy.deepcopy(base_obs["player"])
    pl_burn["rooms"][3]["fires"] = 1  # room 8 burning
    vent_offers = [
        {"type": "airlock", "airlock": 0},  # idx 0: a0 on pilot room 0 -> NOT marked!
        {"type": "airlock", "airlock": 1},  # idx 1: a1 on room 7 -> Ch0 MARKED!
        {"type": "door", "door": 0},  # idx 2: d0 (0-4) -> NOT marked!
        {"type": "door", "door": 1},  # idx 3: d1 (4-7) -> NOT marked!
        {"type": "door", "door": 2},  # idx 4: d2 (7-8) -> Ch0 MARKED!
        {"type": "all_doors", "open": False},  # idx 5: close_all
    ]
    sig, _ = eval_fv(pl_burn, vent_offers)
    assert sig[:, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert sig[:, 1].tolist() == [0.0] * 6

    # Already-open intermediate door (d2 setting=True) is traversed but NOT marked (never toggled shut!).
    pl_d2_open = copy.deepcopy(pl_burn)
    pl_d2_open["doors"][2].update(setting=True, drawn="open")
    assert eval_fv(pl_d2_open, vent_offers)[0][:, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]

    # 2. Equal-length shortest-path union: 2 paths from burning room 8 to airlocks -> union is permutation-invariant!
    # Add room 9 (unoccupied, airlock a2) and door d3 (8-9) so 8->7->a1 and 8->9->a2 are both 1-hop!
    pl_tie = copy.deepcopy(pl_burn)
    r9 = dict(pl_tie["rooms"][3], id=9, system=None, fires=0)
    pl_tie["rooms"].append(r9)
    d3 = dict(pl_tie["doors"][2], place=3, id=3, room1=8, room2=9, setting=False, drawn="closed")
    a2 = dict(pl_tie["airlocks"][1], place=2, id=-1, room1=9, room2=-1, setting=False, drawn="closed")
    pl_tie["doors"].append(d3)
    pl_tie["airlocks"].append(a2)
    tie_offers = [*vent_offers[:5], {"type": "door", "door": 3}, {"type": "airlock", "airlock": 2}]
    sig_tie, f_tie = eval_fv(pl_tie, tie_offers)
    assert sig_tie[:, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]

    # 3. 0 own-crew venting & blocking guards:
    # - crew in room 7 blocks path 8->7->a1!
    pl_c7 = copy.deepcopy(pl_burn)
    pl_c7["crew"][1]["room"] = 7
    assert eval_fv(pl_c7, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - destination in room 7 blocks path 8->7->a1!
    pl_dst7 = copy.deepcopy(pl_burn)
    pl_dst7["destinations"] = [{"room": 7, "x": 0, "y": 0, "count": 1}]
    assert eval_fv(pl_dst7, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - pilot room 0 burning (even if crew walked out of room 0!) is ALWAYS blocked!
    pl_pilot_burn = copy.deepcopy(base_obs["player"])
    pl_pilot_burn["crew"][0]["room"] = 4
    pl_pilot_burn["rooms"][0]["fires"] = 1
    assert eval_fv(pl_pilot_burn, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - hacked or locked_down door d2 blocks path!
    for d_mod in ({"hacked": True}, {"locked_down": True}):
        pl_blk = copy.deepcopy(pl_burn)
        pl_blk["doors"][2].update(d_mod)
        assert eval_fv(pl_blk, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - open interior door (setting=True, drawn="open") bordering crew room 4 -> blocks room 7 & venting!
    pl_open_leak = copy.deepcopy(pl_burn)
    pl_open_leak["doors"][1].update(setting=True, drawn="open")  # d1 connects crew room 4 to airlock room 7
    assert eval_fv(pl_open_leak, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - hacked-open interior door (hacked=True, setting=None, drawn="open") bordering crew room 4 -> blocks venting!
    pl_hack_open = copy.deepcopy(pl_burn)
    pl_hack_open["doors"][1].update(hacked=True, setting=None, drawn="open")
    sig_ho, f_ho = eval_fv(pl_hack_open, vent_offers)
    assert sig_ho[:, 0].tolist() == [0.0] * 6
    # - mid-animation non-closed door (setting=None, drawn="between") bordering crew room 4 -> fails closed!
    pl_between = copy.deepcopy(pl_burn)
    pl_between["doors"][1].update(setting=None, drawn="between")
    assert eval_fv(pl_between, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - open/hacked-open interior door bordering pilot room 0 (even if unoccupied) propagates transitively!
    pl_pilot_leak = copy.deepcopy(pl_burn)
    pl_pilot_leak["crew"][0]["room"] = 0
    pl_pilot_leak["crew"][1]["room"] = 0  # crew only in pilot room 0; room 4 unoccupied!
    # d0 (0-4) hacked-open + d1 (4-7) open -> transitive open chain 0--4--7 blocks room 7 & venting!
    pl_pilot_leak["doors"][0].update(hacked=True, setting=None, drawn="open")
    pl_pilot_leak["doors"][1].update(setting=True, drawn="open")
    assert eval_fv(pl_pilot_leak, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - hacked-CLOSED interior door (hacked=True, setting=None, drawn="closed") safely seals room 4 -> venting OK!
    pl_hack_closed = copy.deepcopy(pl_burn)
    pl_hack_closed["doors"][1].update(hacked=True, setting=None, drawn="closed")
    assert eval_fv(pl_hack_closed, vent_offers)[0][:, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    # - permutation invariance holds under open-door blocked-room closure!
    rng_ho = np.random.default_rng(1414)
    f_ho_perm = _permute_frame(f_ho, rng_ho.permutation(len(f_ho.kinds)), rng_ho.permutation(len(f_ho.acts)))
    assert fire_vent_signals([f_ho_perm], schema, len(vent_offers))[0][:, 0].tolist() == [0.0] * 6
    # - doors broken / ioned / hack > 1, o2 broken / unpowered, ship oxygen < 40 -> ALL 0!
    for mutate in (
        lambda pl: pl["systems"][4].update(functioning=False),
        lambda pl: pl["systems"][4].update(ion_locks=1),
        lambda pl: pl["systems"][4].update(hack=2),
        lambda pl: pl["systems"][1].update(health=0),
        lambda pl: pl["systems"][1].update(effective_power=0, power=0),
        lambda pl: pl.update(oxygen=39),
    ):
        pl_g = copy.deepcopy(pl_burn)
        mutate(pl_g)
        assert eval_fv(pl_g, vent_offers)[0][:, 0].tolist() == [0.0] * 6
    # - doors hack == 1 (attached, not pulsing) and oxygen == 40 STILL allowed!
    pl_h1 = copy.deepcopy(pl_burn)
    pl_h1["systems"][4]["hack"] = 1
    pl_h1["oxygen"] = 40
    assert eval_fv(pl_h1, vent_offers)[0][:, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]

    # 4. Ch 1 (close_clean_airlock): open airlock on clean ship marks airlock_close + close_all!
    pl_clean_open = copy.deepcopy(base_obs["player"])
    pl_clean_open["airlocks"][1].update(setting=True, drawn="open")
    sig_cl, f_cl = eval_fv(pl_clean_open, vent_offers)
    assert sig_cl[:, 0].tolist() == [0.0] * 6
    assert sig_cl[:, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    # Blocked when visible fire, intruder_alert, or boarders present!
    for bad_clean in (
        lambda pl: pl["rooms"][3].update(fires=1),
        lambda pl: pl.update(intruder_alert=True),
        lambda pl: pl.update(
            boarders=[
                {
                    "species": "human",
                    "room": 8,
                    "x": 10,
                    "y": 10,
                    "health": 100,
                    "max_health": 100,
                    "mind_controlled": False,
                    "fighting": False,
                    "drone": False,
                    "stun": "none",
                }
            ]
        ),
    ):
        pl_bc = copy.deepcopy(pl_clean_open)
        bad_clean(pl_bc)
        assert eval_fv(pl_bc, vent_offers)[0][:, 1].tolist() == [0.0] * 6

    # 5. Record & candidate permutation invariance on multi-path tie & close_clean_airlock!
    rng = np.random.default_rng(1404)
    for f_orig, offers_orig in ((f_tie, tie_offers), (f_cl, vent_offers)):
        orig = fire_vent_signals([f_orig], schema, len(offers_orig))[0]
        rec_p = rng.permutation(len(f_orig.kinds))
        cand_p = rng.permutation(len(f_orig.acts))
        f_perm = _permute_frame(f_orig, rec_p, cand_p)
        np.testing.assert_array_equal(fire_vent_signals([f_perm], schema, len(offers_orig))[0], orig[cand_p])


def test_medbay_power_signals_medbay_vs_clonebay_zoltan_combat_and_permutation(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)
    combat_enemy = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}

    def eval_mp(pl, offers, *, enemy=None):
        f = encode.encode_decision(
            base_obs | {"player": pl, "enemy": enemy}, offers, bundle, schema=schema, directional_airlocks=True
        ).frame
        return medbay_power_signals([f], schema, len(offers))[0], f

    up_offers = [{"type": "power", "system": MEDBAY, "level": 1}, {"type": "power", "system": ENGINES, "level": 2}]

    # 1. Ch 0: injured controllable crew in medbay (hb <= 44 noncombat, <= 34 combat).
    pl_in = copy.deepcopy(base_obs["player"])
    pl_in["crew"][1].update(room=4, health_bar=40)
    sig_nc, f_up = eval_mp(pl_in, up_offers, enemy=None)
    assert sig_nc[:, 0].tolist() == [1.0, 0.0]
    assert eval_mp(pl_in, up_offers, enemy=combat_enemy)[0][:, 0].tolist() == [0.0, 0.0]  # 40 > 34 in combat
    pl_in["crew"][1]["health_bar"] = 34
    assert eval_mp(pl_in, up_offers, enemy=combat_enemy)[0][:, 0].tolist() == [1.0, 0.0]

    # Destination in medbay + injured crew elsewhere (hb <= 39 noncombat, <= 24 combat).
    pl_dest = copy.deepcopy(base_obs["player"])
    pl_dest["crew"][1].update(room=8, health_bar=35)
    pl_dest["destinations"] = [{"room": 4, "x": 0, "y": 0, "count": 1}]
    assert eval_mp(pl_dest, up_offers, enemy=None)[0][:, 0].tolist() == [1.0, 0.0]
    assert eval_mp(pl_dest, up_offers, enemy=combat_enemy)[0][:, 0].tolist() == [0.0, 0.0]
    pl_dest["crew"][1]["health_bar"] = 24
    assert eval_mp(pl_dest, up_offers, enemy=combat_enemy)[0][:, 0].tolist() == [1.0, 0.0]

    # NEVER Clone Bay (id == 13)!
    pl_cb = copy.deepcopy(pl_in)
    pl_cb["systems"][3]["id"] = CLONEBAY
    assert eval_mp(pl_cb, [{"type": "power", "system": CLONEBAY, "level": 1}], enemy=None)[0][:, 0].tolist() == [0.0]

    # Hazardous medbay (fire or o2 <= 2) or 0 spare -> NOT marked!
    for bad_up in (
        lambda pl: pl["rooms"][1].update(fires=1),
        lambda pl: pl["rooms"][1].update(oxygen=2),
        lambda pl: pl["reactor"].update(used=8),
    ):
        pl_b = copy.deepcopy(pl_in)
        bad_up(pl_b)
        assert eval_mp(pl_b, up_offers, enemy=None)[0][:, 0].tolist() == [0.0, 0.0]

    # 2. Ch 1: combat medbay_power_down (idle medbay, healthy crew, core system missing power, Zoltan-safe!).
    pl_down = copy.deepcopy(base_obs["player"])
    pl_down["crew"][1].update(room=8, health_bar=49)  # moved out of medbay (room 4)
    pl_down["systems"][3].update(power=1, effective_power=1, bonus_power=0, battery_power=0)
    down_offers = [{"type": "power", "system": MEDBAY, "level": 0}, {"type": "power", "system": ENGINES, "level": 0}]
    sig_dn, f_dn = eval_mp(pl_down, down_offers, enemy=combat_enemy)
    assert sig_dn[:, 1].tolist() == [1.0, 0.0]  # Engines has eff=1 < health=2!
    # Non-combat -> strictly 0!
    assert eval_mp(pl_down, down_offers, enemy=None)[0][:, 1].tolist() == [0.0, 0.0]
    # Zoltan bonus power ONLY (power=0, battery_power=0, bonus_power=1) -> strictly 0!
    pl_zol = copy.deepcopy(pl_down)
    pl_zol["systems"][3].update(power=0, battery_power=0, bonus_power=1, effective_power=1)
    assert eval_mp(pl_zol, down_offers, enemy=combat_enemy)[0][:, 1].tolist() == [0.0, 0.0]
    # Exempt when crew in medbay, destination in medbay, crew hb <= 44, or all core systems full!
    for bad_dn in (
        lambda pl: pl["crew"][1].update(room=4),
        lambda pl: pl.update(destinations=[{"room": 4, "x": 0, "y": 0, "count": 1}]),
        lambda pl: pl["crew"][1].update(health_bar=44),
        lambda pl: (
            pl["systems"][5].update(power=3, effective_power=3),  # weapons 3/3
            pl["systems"][6].update(power=2, effective_power=2),  # engines 2/2
        ),
    ):
        pl_bd = copy.deepcopy(pl_down)
        bad_dn(pl_bd)
        assert eval_mp(pl_bd, [{"type": "power", "system": MEDBAY, "level": 0}], enemy=combat_enemy)[0][
            :, 1
        ].tolist() == [0.0]

    # 3. Record & candidate permutation invariance!
    rng = np.random.default_rng(1405)
    for f_orig, offers_orig in ((f_up, up_offers), (f_dn, down_offers)):
        orig = medbay_power_signals([f_orig], schema, len(offers_orig))[0]
        rec_p = rng.permutation(len(f_orig.kinds))
        cand_p = rng.permutation(len(f_orig.acts))
        f_perm = _permute_frame(f_orig, rec_p, cand_p)
        np.testing.assert_array_equal(medbay_power_signals([f_perm], schema, len(offers_orig))[0], orig[cand_p])


def test_pre_jump_readiness_all_deficits_and_all_eight_escape_valves(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)
    burning_id = bundle.lookup("sound", "burning")
    # Make base ship 100% ready: power Artemis too so no unpowered core weapon, full hull/health/systems.
    ready_obs = copy.deepcopy(base_obs)
    ready_obs["player"]["weapons"][1]["powered"] = True
    ready_obs["player"]["systems"][5].update(power=3, effective_power=3)
    ready_obs["player"]["reactor"]["used"] = 7

    def flags_of(obs_dict):
        f = encode.encode_decision(
            obs_dict,
            [{"type": "open_map"}, {"type": "advance_event"}],
            bundle,
            schema=schema,
            directional_airlocks=True,
        ).frame
        fl = pre_jump_readiness_hold_flags([f], schema)[0]
        return (float(fl[0]), float(fl[1])), is_frame_unready(f, schema, burning_sound_id=burning_id), f

    # 0. Clean ready ship -> base_hold=0, burn_eligible=1, is_frame_unready=False.
    (bh, be), unready, _ = flags_of(ready_obs)
    assert (bh, be) == (0.0, 1.0) and unready is False

    # Combat -> strictly (0, 0)!
    cb_obs = copy.deepcopy(ready_obs)
    cb_obs["enemy"] = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}
    cb_obs["player"]["systems"][0]["health"] = 1
    assert flags_of(cb_obs)[:2] == ((0.0, 0.0), False)

    # 1. All 5 deficits trigger base_hold (or burning_loop -> is_frame_unready):
    # (a) damaged system
    obs_a = copy.deepcopy(ready_obs)
    obs_a["player"]["systems"][0]["health"] = 1
    assert flags_of(obs_a)[:2] == ((1.0, 1.0), True)
    # (b) visible fire & burning_loop == True
    obs_b_vis = copy.deepcopy(ready_obs)
    obs_b_vis["player"]["rooms"][3]["fires"] = 1
    assert flags_of(obs_b_vis)[:2] == ((1.0, 1.0), True)
    obs_b_loop = copy.deepcopy(ready_obs)
    obs_b_loop["loops"]["burning"] = True
    assert flags_of(obs_b_loop)[:2] == ((0.0, 1.0), True)
    # (c) visible breach
    obs_c = copy.deepcopy(ready_obs)
    obs_c["player"]["rooms"][3]["breaches"] = 1
    assert flags_of(obs_c)[:2] == ((1.0, 1.0), True)
    # (d) injured controllable crew (hb <= 36) + usable Medbay
    obs_d = copy.deepcopy(ready_obs)
    obs_d["player"]["crew"][1]["health_bar"] = 36
    assert flags_of(obs_d)[:2] == ((1.0, 1.0), True)
    obs_d_ok = copy.deepcopy(ready_obs)
    obs_d_ok["player"]["crew"][1]["health_bar"] = 37
    assert flags_of(obs_d_ok)[:2] == ((0.0, 1.0), False)
    # (e) unpowered core Shields (spare >= 2) or unpowered fitting Weapon
    obs_e_sh = copy.deepcopy(ready_obs)
    obs_e_sh["player"]["systems"][0].update(power=0, effective_power=0)
    obs_e_sh["player"]["reactor"]["used"] = 5  # spare = 3 >= 2
    assert flags_of(obs_e_sh)[:2] == ((1.0, 1.0), True)
    obs_e_wep = copy.deepcopy(base_obs)  # Artemis unpowered, missiles=4, spare=2
    assert flags_of(obs_e_wep)[:2] == ((1.0, 1.0), True)

    # 2. ALL 8 Deadlock-Free Escape Valves!
    # Valve 1: Active damage hazard (sun, pulsar, asteroids, pds) disables full hold!
    for haz in ("sun_level", "pulsar_level", "asteroids", "pds"):
        obs_v1 = copy.deepcopy(obs_a)
        obs_v1["hazards"][haz] = True
        assert flags_of(obs_v1)[:2] == ((0.0, 0.0), False)

    # Valve 2: Ion storm exempts power deficit (e), keeps repair/fire/heal checks!
    obs_v2_pow = copy.deepcopy(obs_e_wep)
    obs_v2_pow["hazards"]["storm"] = True
    assert flags_of(obs_v2_pow)[:2] == ((0.0, 1.0), False)
    obs_v2_rep = copy.deepcopy(obs_a)
    obs_v2_rep["hazards"]["storm"] = True
    assert flags_of(obs_v2_rep)[:2] == ((1.0, 1.0), True)

    # Valve 3: Rebel fleet on current beacon (when map open) disables full hold!
    rmap = route_map()
    for loc in rmap["map"]["locations"]:
        if loc["id"] == rmap["map"]["here"]:
            loc["fleet"] = True
    obs_v3 = copy.deepcopy(obs_a)
    obs_v3["map"] = visible.mask(rmap)["map"]
    assert flags_of(obs_v3)[:2] == ((0.0, 0.0), False)

    # Valve 4: Low beacon timer (< 3600) disables full hold; 3600 keeps hold!
    obs_v4_low = copy.deepcopy(obs_a)
    obs_v4_low["limits"]["beacon"] = 3599
    assert flags_of(obs_v4_low)[:2] == ((0.0, 0.0), False)
    obs_v4_ok = copy.deepcopy(obs_a)
    obs_v4_ok["limits"]["beacon"] = 3600
    assert flags_of(obs_v4_ok)[:2] == ((1.0, 1.0), True)

    # Valve 5: Critical broken O2 (oxygen < 35 and o2.health == 0) disables full hold; oxygen == 35 keeps hold!
    obs_v5 = copy.deepcopy(ready_obs)
    obs_v5["player"]["systems"][1].update(health=0, effective_power=0, power=0)
    obs_v5["player"]["oxygen"] = 34
    assert flags_of(obs_v5)[:2] == ((0.0, 0.0), False)
    obs_v5["player"]["oxygen"] = 35
    assert flags_of(obs_v5)[:2] == ((1.0, 1.0), True)

    # Valve 6: 1-crew hazard guard (crew_count <= 1 and (medbay absent/broken or min_hb <= 29))!
    obs_v6 = copy.deepcopy(ready_obs)
    obs_v6["player"]["crew"] = [obs_v6["player"]["crew"][0]]
    obs_v6["player"]["crew_count"] = 1
    obs_v6["player"]["systems"][3]["health"] = 0  # medbay broken -> 1-crew hazard!
    obs_v6["player"]["systems"][3]["max_health"] = 0  # treat as absent for testing pure fire/breach/damaged-airless
    obs_v6["player"]["systems"] = [s for s in obs_v6["player"]["systems"] if s["id"] != MEDBAY]
    # Breach & fire & burning_loop & damaged-in-airless ALL exempted!
    obs_v6_br = copy.deepcopy(obs_v6)
    obs_v6_br["player"]["rooms"][3]["breaches"] = 1
    assert flags_of(obs_v6_br)[:2] == ((0.0, 0.0), False)
    obs_v6_fire = copy.deepcopy(obs_v6)
    obs_v6_fire["player"]["rooms"][3]["fires"] = 1
    obs_v6_fire["loops"]["burning"] = True
    assert flags_of(obs_v6_fire)[:2] == ((0.0, 0.0), False)
    obs_v6_airless = copy.deepcopy(obs_v6)
    obs_v6_airless["player"]["systems"][0]["health"] = 1  # shields in room 8
    obs_v6_airless["player"]["rooms"][3]["oxygen"] = 2
    assert flags_of(obs_v6_airless)[:2] == ((0.0, 0.0), False)
    # Safe damaged room with 1 crew STILL holds!
    obs_v6_safe = copy.deepcopy(obs_v6)
    obs_v6_safe["player"]["systems"][0]["health"] = 1
    assert flags_of(obs_v6_safe)[:2] == ((1.0, 0.0), True)
    # 1 crew with healthy medbay and hb==29 triggers Valve 6 for fire/breach, while hb==30 does NOT!
    obs_v6_hp = copy.deepcopy(ready_obs)
    obs_v6_hp["player"]["crew"] = [dict(obs_v6_hp["player"]["crew"][0], health_bar=29)]
    obs_v6_hp["player"]["crew_count"] = 1
    obs_v6_hp["player"]["rooms"][3]["breaches"] = 1
    assert flags_of(obs_v6_hp)[0][1] == 0.0  # burn_eligible disabled!
    obs_v6_hp["player"]["crew"][0]["health_bar"] = 30
    assert flags_of(obs_v6_hp)[0] == (1.0, 1.0)

    # Valve 7: Unpowered Medbay with 0 spare power (or capacity=0 / power_cap=0) disables deficit (d)!
    obs_v7 = copy.deepcopy(obs_d)
    obs_v7["player"]["systems"][3].update(power=0, effective_power=0)
    obs_v7["player"]["reactor"]["used"] = 8  # spare == 0!
    assert flags_of(obs_v7)[:2] == ((0.0, 1.0), False)
    for bad_med_cap in ({"capacity": 0}, {"power_cap": 0}):
        obs_v7_cap = copy.deepcopy(obs_d)
        obs_v7_cap["player"]["systems"][3].update(power=0, effective_power=0, **bad_med_cap)
        assert flags_of(obs_v7_cap)[:2] == ((0.0, 1.0), False)

    # Finding 1 regressions: broken/hazardous Medbay never defeats Valve 6/7 or triggers heal hold!
    # (1) 1 injured crew (hb=20) + broken breached/airless Medbay (health=0, max=1, breaches=1, o2=0, spare=0)
    obs_f1_1 = copy.deepcopy(ready_obs)
    obs_f1_1["player"]["crew"] = [dict(obs_f1_1["player"]["crew"][0], health_bar=20)]
    obs_f1_1["player"]["crew_count"] = 1
    obs_f1_1["player"]["systems"][3].update(health=0, max_health=1, power=0, effective_power=0)
    obs_f1_1["player"]["rooms"][1].update(breaches=1, oxygen=0)  # Medbay is room 4 (index 1)
    obs_f1_1["player"]["reactor"]["used"] = 8  # spare == 0
    assert flags_of(obs_f1_1)[:2] == ((0.0, 0.0), False)
    # (2) 1 injured crew (hb=20) + intact powered breached/airless Medbay (health=1, eff=1, breaches=1, oxygen=0)
    obs_f1_2 = copy.deepcopy(ready_obs)
    obs_f1_2["player"]["crew"] = [dict(obs_f1_2["player"]["crew"][0], health_bar=20)]
    obs_f1_2["player"]["crew_count"] = 1
    obs_f1_2["player"]["systems"][3].update(health=1, max_health=1, power=1, effective_power=1)
    obs_f1_2["player"]["rooms"][1].update(breaches=1, oxygen=0)
    assert flags_of(obs_f1_2)[:2] == ((0.0, 0.0), False)
    # (3) 2 crew (1 injured hb=20) + intact powered airless Medbay (oxygen=0, no breach/fire) -> base_hold=0,
    #     is_frame_unready=False (burn_eligible stays 1.0 on a 2-crew ship for dark-room burning-loop safety).
    obs_f1_3 = copy.deepcopy(ready_obs)
    obs_f1_3["player"]["crew"][1]["health_bar"] = 20
    obs_f1_3["player"]["systems"][3].update(health=1, max_health=1, power=1, effective_power=1)
    obs_f1_3["player"]["rooms"][1].update(breaches=0, fires=0, oxygen=0)
    assert flags_of(obs_f1_3)[:2] == ((0.0, 1.0), False)

    # Valve 8: Unpowered missile weapon with 0 player missiles disables deficit (e)!
    obs_v8 = copy.deepcopy(obs_e_wep)
    obs_v8["player"]["missiles"] = 0
    assert flags_of(obs_v8)[:2] == ((0.0, 1.0), False)

    # Finding 4 regressions: _core_power_deficit fails closed on missing GLOBAL, unknown storm, unknown max_power,
    # and weapons capacity/power_cap limits!
    for wep_lim in ({"power_cap": 2}, {"capacity": 2}):
        obs_wlim = copy.deepcopy(obs_e_wep)
        obs_wlim["player"]["systems"][5].update(wep_lim)
        assert flags_of(obs_wlim)[:2] == ((0.0, 1.0), False)

    def _without_global(frame_obj):
        keep = [i for i, k in enumerate(frame_obj.kinds) if int(k) != schema.kind("global")]
        rem = {old: new for new, old in enumerate(keep)}
        return replace(
            frame_obj,
            kinds=frame_obj.kinds[keep],
            names=frame_obj.names[keep],
            owners=np.array([rem.get(int(o), -1) for o in frame_obj.owners[keep]], dtype=frame_obj.owners.dtype),
            values=frame_obj.values[keep],
            states=frame_obj.states[keep],
            first=np.array([rem.get(int(x), -1) for x in frame_obj.first], dtype=frame_obj.first.dtype),
            second=np.array([rem.get(int(x), -1) for x in frame_obj.second], dtype=frame_obj.second.dtype),
        )

    def _mask_slot(frame_obj, kind_name, field_name, *, row_pred=None):
        k_id = schema.kind(kind_name)
        slot = schema.fields[k_id].index(field_name)
        st = frame_obj.states.copy()
        for r in np.flatnonzero(frame_obj.kinds == k_id):
            if row_pred is None or row_pred(frame_obj, r):
                st[r, slot] = layout.UNKNOWN
        return replace(frame_obj, states=st)

    _, _, f_e_wep = flags_of(obs_e_wep)
    _, _, f_e_sh = flags_of(obs_e_sh)
    assert pre_jump_readiness_hold_flags([_without_global(f_e_wep)], schema)[0].tolist() == [0.0, 1.0]
    assert pre_jump_readiness_hold_flags([_mask_slot(f_e_wep, "global", "hazards.storm")], schema)[0].tolist() == [
        0.0,
        1.0,
    ]
    sys_id_slot = schema.fields[schema.kind("system")].index("id")
    f_sh_unk_mp = _mask_slot(
        f_e_sh, "system", "max_power", row_pred=lambda fr, r: int(fr.values[r, sys_id_slot]) == SHIELDS
    )
    assert pre_jump_readiness_hold_flags([f_sh_unk_mp], schema)[0].tolist() == [0.0, 1.0]
    f_wep_unk_mp = _mask_slot(
        f_e_wep, "system", "max_power", row_pred=lambda fr, r: int(fr.values[r, sys_id_slot]) == WEAPONS
    )
    assert pre_jump_readiness_hold_flags([f_wep_unk_mp], schema)[0].tolist() == [0.0, 1.0]

    # Record permutation invariance!
    _, _, f_a = flags_of(obs_a)
    rng = np.random.default_rng(1406)
    f_perm = _permute_frame(f_a, rng.permutation(len(f_a.kinds)), rng.permutation(len(f_a.acts)))
    np.testing.assert_array_equal(
        pre_jump_readiness_hold_flags([f_perm], schema), pre_jump_readiness_hold_flags([f_a], schema)
    )


def test_fleet_gated_routing_explore_rush_exit_backtrack_s8_and_permutation(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def make_map_obs(
        *,
        here=0,
        sector=0,
        fleet_x=-500,
        fleet_y=180,
        fleet_r=500,
        fuel=10,
        scrap=50,
        hull=30,
        visited=(1, 0, 0, 0),
    ):
        raw = route_map()
        # Clean symmetric undirected 4-beacon map:
        # 0 (x=100,y=180, visited=1) -- 1 (x=200,y=180, unvisited) -- 3 (x=400,y=180, EXIT)
        # 0 -- 2 (x=180,y=100, unvisited, STORE) -- 3
        locs = [
            {
                "id": 0,
                "x": 100,
                "y": 180,
                "links": [1, 2],
                "visited": visited[0],
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 1,
                "x": 200,
                "y": 180,
                "links": [0, 3],
                "visited": visited[1],
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 2,
                "x": 180,
                "y": 100,
                "links": [0, 3],
                "visited": visited[2],
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": True,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 3,
                "x": 400,
                "y": 180,
                "links": [1, 2],
                "visited": visited[3],
                "exit": True,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
        ]
        raw["map"].update(
            sector=sector,
            here=here,
            open=True,
            choosing_sector=False,
            danger_zone={"x": fleet_x, "y": fleet_y},
            danger_radius=fleet_r,
            locations=locs,
        )
        m_obs = copy.deepcopy(base_obs)
        m_obs["map"] = visible.mask(raw)["map"]
        m_obs["player"].update(fuel=fuel, scrap=scrap, hull=hull)
        return m_obs

    offers_0 = [
        {"type": "jump", "beacon": 1, "arrive": False},
        {"type": "jump", "beacon": 2, "arrive": False},
        {"type": "close_windows"},
    ]
    # 1. Explore mode: fx=-500, r=500 -> edge_x(y=180)=0; exit x=400 -> dx=400 -> fjte=ceil(400/64)-1=6;
    #    hops(0, 3)=2 -> m_here = 6 - 2 = 4 > 2, fuel=10 > 3 -> EXPLORE MODE!
    obs_exp = make_map_obs(here=0, fleet_x=-500, fuel=10, scrap=30, hull=30)
    f_exp = encode.encode_decision(obs_exp, offers_0, bundle, schema=schema, directional_airlocks=True).frame
    prog, at_ex, exp = fleet_gated_routing([f_exp], schema, len(offers_0))
    assert prog[0].tolist() == [0.0, 0.0, 0.0] and at_ex[0] == 0.0
    assert exp[0, :, 0].tolist() == [1.0, 1.0, 0.0]  # both safe unvisited neighbors
    assert exp[0, :, 1].tolist() == [0.0, 1.0, 0.0]  # store neighbor marked (scrap >= 30)!

    # Store gate: scrap=29, hull=23 -> store Ch1 == 0; hull=22 -> store Ch1 == 1!
    f_nost = encode.encode_decision(
        make_map_obs(here=0, fleet_x=-500, fuel=10, scrap=29, hull=23), offers_0, bundle, schema=schema
    ).frame
    assert fleet_gated_routing([f_nost], schema, len(offers_0))[2][0, :, 1].tolist() == [0.0, 0.0, 0.0]
    f_hull = encode.encode_decision(
        make_map_obs(here=0, fleet_x=-500, fuel=10, scrap=0, hull=22), offers_0, bundle, schema=schema
    ).frame
    assert fleet_gated_routing([f_hull], schema, len(offers_0))[2][0, :, 1].tolist() == [0.0, 1.0, 0.0]

    # 2. Rush mode boundary:
    # (a) m_here == 2: fx = -360, r = 500 -> edge_x = 140 -> dx_exit = 260
    #     fjte = ceil(260/64) - 1 = 4 -> m_here = 4 - 2 = 2 <= 2 -> RUSH!
    f_rush_m = encode.encode_decision(
        make_map_obs(here=0, fleet_x=-360, fuel=10), offers_0, bundle, schema=schema
    ).frame
    prog_r, at_r, exp_r = fleet_gated_routing([f_rush_m], schema, len(offers_0))
    assert prog_r[0].tolist() == [1.0, 1.0, 0.0] and at_r[0] == 0.0 and exp_r.sum() == 0.0

    # (b) Low fuel valve: hops(0,3)=2, fuel == 3 (not > 3) -> RUSH!
    f_rush_f = encode.encode_decision(make_map_obs(here=0, fleet_x=-500, fuel=3), offers_0, bundle, schema=schema).frame
    prog_rf, _, exp_rf = fleet_gated_routing([f_rush_f], schema, len(offers_0))
    assert prog_rf[0].tolist() == [1.0, 1.0, 0.0] and exp_rf.sum() == 0.0

    # 3. Exit backtracking: at_exit (here=3), m_here=6 > 2:
    #    fuel=3 (>2) with safe unvisited neighbors 1,2 -> EXPLORE MODE (at_exit=0, neighbors marked)!
    #    fuel=2 (not >2) -> RUSH MODE (at_exit=1, jump progress=-1, explore=0)!
    offers_exit = [
        {"type": "jump", "beacon": 1, "arrive": False},
        {"type": "jump", "beacon": 2, "arrive": False},
        {"type": "open_sector_map"},
    ]
    f_ex_bt = encode.encode_decision(
        make_map_obs(here=3, fleet_x=-500, fuel=3), offers_exit, bundle, schema=schema
    ).frame
    p_bt, at_bt, e_bt = fleet_gated_routing([f_ex_bt], schema, len(offers_exit))
    assert at_bt[0] == 0.0 and p_bt[0].tolist() == [0.0, 0.0, 0.0]
    assert e_bt[0, :, 0].tolist() == [1.0, 1.0, 0.0]

    f_ex_lowf = encode.encode_decision(
        make_map_obs(here=3, fleet_x=-500, fuel=2), offers_exit, bundle, schema=schema
    ).frame
    p_lf, at_lf, e_lf = fleet_gated_routing([f_ex_lowf], schema, len(offers_exit))
    assert at_lf[0] == 1.0 and p_lf[0].tolist() == [-1.0, -1.0, 0.0] and e_lf.sum() == 0.0

    # 4. |by - fy| >= r (dx = inf -> no OverflowError!) and Sector 8 (sector == 7 -> all zero)!
    f_inf = encode.encode_decision(
        make_map_obs(here=0, fleet_x=-500, fleet_y=1000, fleet_r=100, fuel=10), offers_0, bundle, schema=schema
    ).frame
    _, _, e_inf = fleet_gated_routing([f_inf], schema, len(offers_0))
    assert e_inf[0, :, 0].tolist() == [1.0, 1.0, 0.0]

    f_s8 = encode.encode_decision(make_map_obs(here=0, sector=7, fuel=10), offers_0, bundle, schema=schema).frame
    p8, a8, e8 = fleet_gated_routing([f_s8], schema, len(offers_0))
    assert p8.sum() == 0.0 and a8.sum() == 0.0 and e8.sum() == 0.0

    # Finding 5 regression: integer visited=1 masks to True and receives explore_out == [0.0, 0.0]!
    obs_vis1 = make_map_obs(here=0, fleet_x=-500, fuel=10, scrap=50, hull=30, visited=(1, 1, 0, 0))
    assert obs_vis1["map"]["locations"][0]["visited"] is True
    assert obs_vis1["map"]["locations"][1]["visited"] is True
    assert obs_vis1["map"]["locations"][2]["visited"] is False
    f_vis1 = encode.encode_decision(obs_vis1, offers_0, bundle, schema=schema, directional_airlocks=True).frame
    prog_v1, at_v1, exp_v1 = fleet_gated_routing([f_vis1], schema, len(offers_0))
    assert prog_v1[0].tolist() == [0.0, 0.0, 0.0] and at_v1[0] == 0.0
    assert exp_v1[0, 0].tolist() == [0.0, 0.0]  # visited=1 neighbor 1 excluded!
    assert exp_v1[0, 1].tolist() == [1.0, 1.0]  # unvisited store neighbor 2 marked!

    # Finding 3 regression: 3-beacon map where ALL beacons have visited=1, here=1, m_here=5 (>2), fuel=10 ->
    # zero safe unvisited beacons exist in sector -> fall back to base_progress (exit routing)!
    raw_all_vis = route_map()
    raw_all_vis["map"].update(
        sector=0,
        here=1,
        open=True,
        choosing_sector=False,
        danger_zone={"x": -500, "y": 180},
        danger_radius=500,
        locations=[
            {
                "id": 0,
                "x": 100,
                "y": 180,
                "links": [1],
                "visited": 1,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 1,
                "x": 200,
                "y": 180,
                "links": [0, 2],
                "visited": 1,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 2,
                "x": 400,
                "y": 180,
                "links": [1],
                "visited": 1,
                "exit": True,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
        ],
    )
    obs_all_vis = copy.deepcopy(base_obs)
    obs_all_vis["map"] = visible.mask(raw_all_vis)["map"]
    assert all(loc["visited"] is True for loc in obs_all_vis["map"]["locations"])
    obs_all_vis["player"].update(fuel=10, scrap=50, hull=30)
    offers_1 = [
        {"type": "jump", "beacon": 0, "arrive": False},
        {"type": "jump", "beacon": 2, "arrive": False},
        {"type": "close_windows"},
    ]
    f_all_vis = encode.encode_decision(obs_all_vis, offers_1, bundle, schema=schema, directional_airlocks=True).frame
    prog_av, at_av, exp_av = fleet_gated_routing([f_all_vis], schema, len(offers_1))
    assert prog_av[0].tolist() == [-1.0, 1.0, 0.0] and at_av[0] == 0.0 and exp_av.sum() == 0.0

    # 5. Record & candidate permutation invariance!
    rng = np.random.default_rng(1407)
    rec_p = rng.permutation(len(f_exp.kinds))
    cand_p = rng.permutation(len(f_exp.acts))
    f_perm = _permute_frame(f_exp, rec_p, cand_p)
    p_p, a_p, e_p = fleet_gated_routing([f_perm], schema, len(offers_0))
    np.testing.assert_array_equal(p_p[0], prog[0, cand_p])
    np.testing.assert_array_equal(a_p, at_ex)
    np.testing.assert_array_equal(e_p[0], exp[0, cand_p])


def test_v14_tactical_routing_end_to_end_shifts_grads_bounds_isolation_and_checkpoints(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)
    combat_enemy = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    # Frame 0: fire_vent Ch0 (burning room 8 -> airlock a1 & door d2 both *4 vs advance_event)
    obs_fv0 = copy.deepcopy(base_obs)
    obs_fv0["player"]["rooms"][3]["fires"] = 1
    f_fv0 = mk(
        obs_fv0,
        [{"type": "airlock", "airlock": 1}, {"type": "door", "door": 2}, {"type": "advance_event"}],
    )
    # Frame 1: fire_vent Ch1 (clean open airlock, burning_loop=False -> airlock_close & close_all *4)
    obs_fv1 = copy.deepcopy(base_obs)
    obs_fv1["player"]["airlocks"][1].update(setting=True, drawn="open")
    f_fv1 = mk(
        obs_fv1,
        [{"type": "airlock", "airlock": 1}, {"type": "all_doors", "open": False}, {"type": "advance_event"}],
    )
    # Frame 2: fire_vent Ch1 gated OFF when burning_loop=True!
    obs_fv1_burn = copy.deepcopy(obs_fv1)
    obs_fv1_burn["loops"]["burning"] = True
    f_fv1_burn = mk(
        obs_fv1_burn,
        [{"type": "airlock", "airlock": 1}, {"type": "all_doors", "open": False}, {"type": "advance_event"}],
    )
    # Frame 3: medbay_power Ch0 (injured in medbay -> power_up(MEDBAY) *4)
    obs_mp0 = copy.deepcopy(base_obs)
    obs_mp0["player"]["crew"][1].update(room=4, health_bar=30)
    f_mp0 = mk(obs_mp0, [{"type": "power", "system": MEDBAY, "level": 1}, {"type": "advance_event"}])
    # Frame 4: medbay_power Ch1 (combat, idle medbay, engines missing power -> power_down(MEDBAY) *4)
    obs_mp1 = copy.deepcopy(base_obs)
    obs_mp1["enemy"] = combat_enemy
    obs_mp1["player"]["crew"][1].update(room=8, health_bar=49)
    obs_mp1["player"]["systems"][3].update(power=1, effective_power=1)
    f_mp1 = mk(obs_mp1, [{"type": "power", "system": MEDBAY, "level": 0}, {"type": "advance_event"}])
    # Frame 5: explore_routing (ready ship, map open, Explore mode -> safe beacon *4, safe store *16!)
    raw_map = route_map()
    raw_map["map"].update(
        sector=0,
        here=0,
        open=True,
        choosing_sector=False,
        danger_zone={"x": -500, "y": 180},
        danger_radius=500,
        locations=[
            {
                "id": 0,
                "x": 100,
                "y": 180,
                "links": [1, 2],
                "visited": 1,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 1,
                "x": 200,
                "y": 180,
                "links": [0, 3],
                "visited": 0,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 2,
                "x": 180,
                "y": 100,
                "links": [0, 3],
                "visited": 0,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": True,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 3,
                "x": 400,
                "y": 180,
                "links": [1, 2],
                "visited": 0,
                "exit": True,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
        ],
    )
    obs_exp = copy.deepcopy(base_obs)
    obs_exp["map"] = visible.mask(raw_map)["map"]
    obs_exp["player"]["weapons"][1]["powered"] = True
    obs_exp["player"]["systems"][5].update(power=3, effective_power=3)
    obs_exp["player"]["reactor"]["used"] = 7
    obs_exp["player"].update(fuel=10, scrap=50, hull=30)
    map_offers = [
        {"type": "jump", "beacon": 1, "arrive": False},
        {"type": "jump", "beacon": 2, "arrive": False},
        {"type": "close_windows"},
    ]
    f_exp = mk(obs_exp, map_offers)
    # Frame 6: pre_jump_readiness hold active (damaged shields on same map -> zeroes explore/route, /8 on jump!)
    obs_pjr = copy.deepcopy(obs_exp)
    obs_pjr["player"]["systems"][0]["health"] = 1
    f_pjr = mk(obs_pjr, map_offers)
    # Frame 7: dark low-HP repair dispatch suppressed when burning_loop=True vs active when burning_loop=False!
    obs_dark_b = copy.deepcopy(base_obs)
    obs_dark_b["player"]["systems"][0].update(health=1, max_health=2)
    obs_dark_b["player"]["rooms"][3].update(visible=False, oxygen=None, fires=None, breaches=None)
    obs_dark_b["player"]["crew"][1]["health_bar"] = 17
    obs_dark_b["loops"]["burning"] = True
    f_dark_burn = mk(obs_dark_b, [{"type": "move", "crew": 1, "room": 8}, {"type": "advance_event"}])
    obs_dark_ok = copy.deepcopy(obs_dark_b)
    obs_dark_ok["loops"]["burning"] = False
    f_dark_ok = mk(obs_dark_ok, [{"type": "move", "crew": 1, "room": 8}, {"type": "advance_event"}])

    frames = [f_fv0, f_fv1, f_fv1_burn, f_mp0, f_mp1, f_exp, f_pjr, f_dark_burn, f_dark_ok]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    for attr in (
        "tactical_exit_jump_progress",
        "tactical_at_exit",
        "explore_routing_signals",
        "tactical_repair_signals",
        "tactical_oxygen_signals",
        "tactical_dark_low_hp_move",
        "tactical_o2_broken",
        "fire_vent_signals",
        "medbay_power_signals",
        "pre_jump_hold_flags",
    ):
        assert torch.equal(getattr(seen, attr), getattr(joined, attr))

    # Build v11, v12, v13, then v14 and verify backward compat & zero RNG draws.
    ppo.pin()
    torch.manual_seed(202614)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    v11_ckpt, v11_scores = model.checkpoint(net), net.scores(seen).detach()
    net.add_bounded_safety(priors=bundle)
    v12_ckpt, v12_scores = model.checkpoint(net), net.scores(seen).detach()
    net.add_combat_readiness()
    v13_ckpt, v13_scores = model.checkpoint(net), net.scores(seen).detach()

    # Missing required record kind / action rejected cleanly.
    for drop_act in ("airlock_close", "close_all", "open_map"):
        trim = layout.Schema(
            kinds=schema.kinds,
            fields=schema.fields,
            acts=tuple(a for a in schema.acts if a != drop_act),
            slots=schema.slots,
            situations=schema.situations,
            names=schema.names,
            hidden=schema.hidden,
            bundle=schema.bundle,
        )
        tnet = model.Net(trim, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        for fn in (
            tnet.add_room_links,
            tnet.add_route_distance,
            tnet.add_repair_crew,
            tnet.add_center_rooms,
            tnet.add_oxygen_response,
            tnet.add_split_critic,
            tnet.add_crew_survival,
            tnet.add_atmosphere_safety,
        ):
            fn()
        tnet.add_bounded_safety(priors=bundle)
        tnet.add_combat_readiness()
        with pytest.raises(ValueError, match="missing tactical routing actions"):
            tnet.add_tactical_routing()

    rng_state = torch.random.get_rng_state()
    net.add_tactical_routing()
    assert torch.equal(rng_state, torch.random.get_rng_state())

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    values = net.policy_and_values(packed_seen.materialize(), hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])

    # 1. Exact step-0 init odds shifts vs v13!
    # Frame 0 (fire_vent Ch0): airlock_open *4, door *4 vs advance_event!
    torch.testing.assert_close(
        (logs[0, 0] - logs[0, 2]) - (v13_scores[0, 0] - v13_scores[0, 2]), torch.tensor(math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[0, 1] - logs[0, 2]) - (v13_scores[0, 1] - v13_scores[0, 2]), torch.tensor(math.log(4.0))
    )
    # Frame 1 (fire_vent Ch1, burning_off): airlock_close *4, close_all *4 vs advance_event!
    torch.testing.assert_close(
        (logs[1, 0] - logs[1, 2]) - (v13_scores[1, 0] - v13_scores[1, 2]), torch.tensor(math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[1, 1] - logs[1, 2]) - (v13_scores[1, 1] - v13_scores[1, 2]), torch.tensor(math.log(4.0))
    )
    # Frame 2 (burning_on): close_clean_airlock gated OFF -> bit-identical to v13!
    torch.testing.assert_close(logs[2], v13_scores[2], rtol=0, atol=0)
    # Frame 3 (medbay_power Ch0): power_up(MEDBAY) *4!
    torch.testing.assert_close(
        (logs[3, 0] - logs[3, 1]) - (v13_scores[3, 0] - v13_scores[3, 1]), torch.tensor(math.log(4.0))
    )
    # Frame 4 (medbay_power Ch1): combat power_down(MEDBAY) *4!
    torch.testing.assert_close(
        (logs[4, 0] - logs[4, 1]) - (v13_scores[4, 0] - v13_scores[4, 1]), torch.tensor(math.log(4.0))
    )
    # Frame 5 (explore_routing): v13 gave route_distance +1 (*4) to both jumps;
    #   v14 zeroes route_distance and gives Ch0 (*4) to beacon 1, Ch0+Ch1 (*16) to store beacon 2!
    #   So vs v13: beacon 1 unchanged (*4 / *4 = 1), store beacon 2 *4!
    torch.testing.assert_close(
        (logs[5, 0] - logs[5, 2]) - (v13_scores[5, 0] - v13_scores[5, 2]), torch.tensor(0.0), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        (logs[5, 1] - logs[5, 2]) - (v13_scores[5, 1] - v13_scores[5, 2]), torch.tensor(math.log(4.0))
    )
    # Frame 6 (pre_jump_readiness hold): zeroes routing AND applies /8 to jump!
    #   v13 gave route_distance +1 (*4); v14 removes *4 and applies /8 -> /32 vs v13!
    torch.testing.assert_close(
        (logs[6, 0] - logs[6, 2]) - (v13_scores[6, 0] - v13_scores[6, 2]), torch.tensor(-math.log(32.0))
    )
    torch.testing.assert_close(
        (logs[6, 1] - logs[6, 2]) - (v13_scores[6, 1] - v13_scores[6, 2]), torch.tensor(-math.log(32.0))
    )
    # Frame 7 vs Frame 8 (dark low-HP repair suppression gated by burning_loop):
    #   Frame 7 (burning_on): suppresses +log(8) repair dispatch -> /8 vs v13!
    #   Frame 8 (burning_off): keeps +log(8) repair dispatch -> bit-identical to v13!
    torch.testing.assert_close(
        (logs[7, 0] - logs[7, 1]) - (v13_scores[7, 0] - v13_scores[7, 1]), torch.tensor(-math.log(8.0))
    )
    torch.testing.assert_close(logs[8], v13_scores[8], rtol=0, atol=0)

    # O2 de-duplication at model logit level: v14 gives single +log(8) on O2 dispatch (v13 gave +2*log(8) -> /8 vs v13)!
    obs_o2_dd = copy.deepcopy(base_obs)
    obs_o2_dd["player"]["systems"][1].update(health=0, max_health=1, effective_power=0, power=0)
    f_o2_dd = mk(obs_o2_dd, [{"type": "move", "crew": 1, "room": 7}, {"type": "advance_event"}])
    seen_o2_dd = model.see([f_o2_dd], schema)
    v13_net_ref = model.restore(v13_ckpt, schema, priors=bundle)
    with torch.no_grad():
        s14_o2 = net.scores(seen_o2_dd)[0]
        s13_o2 = v13_net_ref.scores(seen_o2_dd)[0]
    torch.testing.assert_close((s14_o2[0] - s14_o2[1]) - (s13_o2[0] - s13_o2[1]), torch.tensor(-math.log(8.0)))

    # Record & candidate permutation invariance of v14 forward scores!
    prng = np.random.default_rng(1414)
    perm_sub = (f_fv0, f_fv1, f_mp0, f_mp1, f_exp, f_pjr)
    perm_frames = [_permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in perm_sub]
    with torch.no_grad():
        orig_s = net.scores(model.see(list(perm_sub), schema))
        perm_s = net.scores(model.see(perm_frames, schema))
    prng = np.random.default_rng(1414)
    for row_idx, f in enumerate(perm_sub):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_s[row_idx, : len(c_perm)], orig_s[row_idx, c_perm], atol=1e-5, rtol=1e-5)

    # 2. Exact unit gradients (sech^2(0) == 1.0) on all 4 new heads + hidden isolation!
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 0] - logs[0, 2], net.fire_vent.bias, retain_graph=True)[0],
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[1, 0] - logs[1, 2], net.fire_vent.bias, retain_graph=True)[0],
        torch.tensor([0.0, 1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[3, 0] - logs[3, 1], net.medbay_power.bias, retain_graph=True)[0],
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[4, 0] - logs[4, 1], net.medbay_power.bias, retain_graph=True)[0],
        torch.tensor([0.0, 1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[5, 0] - logs[5, 2], net.explore_routing.bias, retain_graph=True)[0],
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[5, 1] - logs[5, 2], net.explore_routing.bias, retain_graph=True)[0],
        torch.tensor([1.0, 1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[6, 0] - logs[6, 2], net.pre_jump_readiness.bias, retain_graph=True)[0],
        torch.tensor([1.0]),
    )
    values.graded.sum().backward()
    new_heads = (net.fire_vent, net.medbay_power, net.pre_jump_readiness, net.explore_routing)
    assert all(p.grad is None for h in new_heads for p in h.parameters())

    # 3. Hard +/- 100 sign-flip immunity across ALL 12 bounded heads!
    saved_state = copy.deepcopy(net.state_dict())
    try:
        log4, log8 = math.log(4), math.log(8)
        all_12_heads = (
            (net.route_distance, log4),
            (net.exit_sector_map, log4),
            (net.repair_crew, (log8, -log8)),
            (net.oxygen_response, (log8, -log8, -log8)),
            (net.crew_survival, (log8, -log8, -log8, log8, -log8, -log8)),
            (net.atmosphere_safety, (log8, -log8, -log8)),
            (net.spare_power, (-log8, log4)),
            (net.waste_guard, (-log8, -log8)),
            (net.fire_vent, (log4, log4)),
            (net.medbay_power, (log4, log4)),
            (net.pre_jump_readiness, -log8),
            (net.explore_routing, (log4, log4)),
        )
        assert len(all_12_heads) == 12
        for extreme in (-100.0, 100.0):
            with torch.no_grad():
                for head, _ in all_12_heads:
                    head.bias.fill_(extreme)
                    head.weight.fill_(extreme * 0.1)
            _, whole = net.read(seen)
            cap = net.bound_cap
            for head, init_b in all_12_heads:
                bw = model._bound(head(whole), init_b, cap)
                ref = bw.new_tensor(init_b) if isinstance(init_b, tuple) else torch.tensor(init_b)
                assert ((bw >= ref - cap - 1e-6) & (bw <= ref + cap + 1e-6)).all()
                assert (torch.sign(bw) == torch.sign(ref)).all()
            ext_vals = net.policy_and_values(seen, hidden)
            assert torch.isfinite(ext_vals.log_p[seen.offered]).all()
            assert torch.isfinite(ext_vals.h_loss).all()
    finally:
        net.load_state_dict(saved_state)

    # 4. PPO update with decouple_clip=True updates all 4 new heads cleanly.
    before_biases = [h.bias.detach().clone() for h in new_heads]
    picks = torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0])
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=picks,
        logs=logs[torch.arange(len(frames)), picks].detach(),
        rewards=torch.zeros(len(frames)),
    )
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4, grader_rate=1.5e-4),
        batch,
        ppo.Settings(epochs=1, batches=1, separate_va_clip=True, decouple_clip=True, entropy_pk_detached=True),
        torch.Generator(),
        torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
        torch.zeros(len(frames)),
        torch.zeros(len(frames)),
    )
    for h, old_b in zip(new_heads, before_biases, strict=True):
        assert not torch.equal(h.bias, old_b)
        assert all(torch.isfinite(p).all() for p in h.parameters())

    # 5. v14 save/restore, v11/v12/v13 bit-identical restore, and tamper rejections!
    v14_ckpt = model.checkpoint(net)
    assert v14_ckpt["version"] == model.TACTICAL_ROUTING_VERSION == 14
    assert v14_ckpt["tactical_routing"] is True and v14_ckpt["combat_readiness"] is True
    r14 = model.restore(v14_ckpt, schema, priors=bundle)
    assert torch.equal(r14.scores(seen), net.scores(seen))
    assert torch.equal(r14.expect(seen), net.expect(seen))
    assert torch.equal(r14.grade(seen, hidden), net.grade(seen, hidden))
    assert torch.equal(model.restore(v13_ckpt, schema, priors=bundle).scores(seen), v13_scores)
    assert torch.equal(model.restore(v12_ckpt, schema, priors=bundle).scores(seen), v12_scores)
    assert torch.equal(model.restore(v11_ckpt, schema, priors=bundle).scores(seen), v11_scores)
    for bad in (
        v13_ckpt | {"tactical_routing": True},
        v13_ckpt | {"version": 14},
        v14_ckpt | {"version": 13},
        v14_ckpt | {"tactical_routing": False},
        v14_ckpt | {"tactical_routing": 1},
        {k: v for k, v in v14_ckpt.items() if k != "tactical_routing"},
        {k: v for k, v in v14_ckpt.items() if k != "combat_readiness"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v14_ckpt | {"state_dict": v13_ckpt["state_dict"]}, schema, priors=bundle)


def test_v15_fleet_safe_routing_unit(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    # 6-beacon sector:
    #   0 (x=100, y=180, left of 1, dist=3) <-> 1 (here, x=200, y=180, dist=2)
    #   1 <-> 2 (neutral lateral store, x=200, y=100, dist=2 -> progress=0)
    #   1 <-> 3 (forward toward exit, x=300, y=180, dist=1 -> progress=+1)
    #   2 <-> 3, 2 <-> 4 (non-adjacent to 1, x=300, y=100, dist=1), 3 <-> 5 (exit, x=450, y=180, dist=0), 4 <-> 5.
    def make_map_obs(
        *,
        here=1,
        sector=0,
        fleet_x=-500,
        fleet_y=180,
        fleet_r=500,
        fuel=10,
        scrap=30,
        hull=30,
        visited=(0, 1, 0, 0, 0, 0),
        fleet=(False, False, False, False, False, False),
        links_override=None,
    ):
        raw = route_map()
        coords = [(100, 180), (200, 180), (200, 100), (300, 180), (300, 100), (450, 180)]
        links = [[1], [0, 2, 3], [1, 3, 4], [1, 2, 5], [2, 5], [3, 4]]
        if links_override:
            for bid, nbs in links_override.items():
                links[bid] = list(nbs)
        locs = [
            {
                "id": bid,
                "x": coords[bid][0],
                "y": coords[bid][1],
                "links": links[bid],
                "visited": visited[bid],
                "exit": bid == 5,
                "nebula": False,
                "fleet": fleet[bid],
                "boss": False,
                "store": bid == 2,
                "distress": False,
                "quest": False,
                "known": True,
            }
            for bid in range(6)
        ]
        raw["map"].update(
            sector=sector,
            here=here,
            open=True,
            choosing_sector=False,
            danger_zone={"x": fleet_x, "y": fleet_y},
            danger_radius=fleet_r,
            locations=locs,
        )
        m_obs = copy.deepcopy(base_obs)
        m_obs["map"] = visible.mask(raw)["map"]
        m_obs["player"].update(fuel=fuel, scrap=scrap, hull=hull)
        return m_obs

    offers_1 = [
        {"type": "jump", "beacon": 0, "arrive": False},  # leftward (progress = -1)
        {"type": "jump", "beacon": 2, "arrive": False},  # neutral lateral store (progress = 0)
        {"type": "jump", "beacon": 3, "arrive": False},  # forward (progress = +1)
        {"type": "jump", "beacon": 4, "arrive": False},  # non-adjacent unvisited safe beacon!
        {"type": "close_windows"},
    ]
    # 1. Explore mode: base_progress ALWAYS active, leftward beacon 0 & non-adjacent beacon 4 EXCLUDED from explore,
    #    forward (3) & neutral (2) safe unvisited outgoing_here neighbors INCLUDED, store (2) marked!
    obs_exp = make_map_obs(here=1, fleet_x=-500, fuel=10, scrap=30, hull=30)
    f_exp = encode.encode_decision(obs_exp, offers_1, bundle, schema=schema, directional_airlocks=True).frame
    prog, at_ex, exp, fa = fleet_safe_routing([f_exp], schema, len(offers_1))
    assert prog[0].tolist() == [-1.0, 0.0, 1.0, 1.0, 0.0]
    assert at_ex[0] == 0.0
    assert exp[0, :, 0].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert exp[0, :, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert fa[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # Confirm v14 fleet_gated_routing is completely untouched (zeroes progress and marks global current)!
    prog14, _, exp14 = fleet_gated_routing([f_exp], schema, len(offers_1))
    assert prog14[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert exp14[0, :, 0].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]

    # 2. Store tie-break gate: scrap=29 & hull=23 -> 0; hull=22 -> 1; scrap=30 -> 1.
    f_nost = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-500, fuel=10, scrap=29, hull=23), offers_1, bundle, schema=schema
    ).frame
    assert fleet_safe_routing([f_nost], schema, len(offers_1))[2][0, :, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    f_hull = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-500, fuel=10, scrap=0, hull=22), offers_1, bundle, schema=schema
    ).frame
    assert fleet_safe_routing([f_hull], schema, len(offers_1))[2][0, :, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]

    # 3. Never explore at Exit: here=5 with high fuel & safe unvisited neighbors 3, 4 -> at_exit=1, progress=-1, exp=0!
    offers_exit = [
        {"type": "jump", "beacon": 3, "arrive": False},
        {"type": "jump", "beacon": 4, "arrive": False},
        {"type": "open_sector_map"},
    ]
    f_exit = encode.encode_decision(
        make_map_obs(here=5, fleet_x=-500, fuel=10, visited=(1, 1, 1, 0, 0, 1)), offers_exit, bundle, schema=schema
    ).frame
    p_ex, a_ex, e_ex, fa_ex = fleet_safe_routing([f_exit], schema, len(offers_exit))
    assert p_ex[0].tolist() == [-1.0, -1.0, 0.0] and a_ex[0] == 1.0 and e_ex.sum() == 0.0 and fa_ex.sum() == 0.0

    # 4. Rush mode (low margin or low fuel): explore=0, base_progress STILL active!
    #    edge_x = 140 -> exit x=450 -> dx=310 -> fjte=ceil(310/64)-1=4, hops(1,5)=2 -> m_here=2 <= 2 -> Rush!
    f_rush = encode.encode_decision(make_map_obs(here=1, fleet_x=-360, fuel=10), offers_1, bundle, schema=schema).frame
    p_rm, a_rm, e_rm, _ = fleet_safe_routing([f_rush], schema, len(offers_1))
    assert p_rm[0].tolist() == [-1.0, 0.0, 1.0, 1.0, 0.0] and a_rm[0] == 0.0 and e_rm.sum() == 0.0

    f_lowf = encode.encode_decision(make_map_obs(here=1, fleet_x=-500, fuel=3), offers_1, bundle, schema=schema).frame
    p_lf, _, e_lf, _ = fleet_safe_routing([f_lowf], schema, len(offers_1))
    assert p_lf[0].tolist() == [-1.0, 0.0, 1.0, 1.0, 0.0] and e_lf.sum() == 0.0

    # 5. fleet_avoid:
    # (a) Fleet on neighbor 0 (and non-fleet neighbors 2, 3 exist) -> fleet_avoid=1.0 on beacon 0 ONLY!
    f_fa1 = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-360, fuel=10, fleet=(True, False, False, False, False, False)),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    _, _, _, fa1 = fleet_safe_routing([f_fa1], schema, len(offers_1))
    assert fa1[0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    # (b) Fleet on neighbors 0 & 2, non-fleet on 3 -> fleet_avoid=1.0 on 0 & 2, 0.0 on 3 (also works at Exit!).
    f_fa2 = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-500, fuel=10, fleet=(True, False, True, False, False, False)),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    _, _, e_fa2, fa2 = fleet_safe_routing([f_fa2], schema, len(offers_1))
    assert fa2[0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert e_fa2[0, :, 0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]  # fleet beacon 2 excluded from explore!
    # (c) ALL outgoing_here neighbors (0, 2, 3) are fleet-occupied -> fail-closed 0.0 (never blocks forced escape!).
    f_fa_all = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-500, fuel=10, fleet=(True, False, True, True, False, False)),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    _, _, _, fa_all = fleet_safe_routing([f_fa_all], schema, len(offers_1))
    assert fa_all[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    # (d) One neighbor fleet=1, all other neighbors fleet=UNKNOWN -> fail-closed 0.0!
    f_fa_unk = copy.deepcopy(f_fa1)
    beacon_kind = schema.kind("beacon")
    fleet_slot = schema.fields[beacon_kind].index("fleet")
    id_slot = schema.fields[beacon_kind].index("id")
    for row in range(len(f_fa_unk.kinds)):
        if f_fa_unk.kinds[row] == beacon_kind and int(f_fa_unk.values[row, id_slot]) in (2, 3):
            f_fa_unk.states[row, fleet_slot] = layout.UNKNOWN
    assert fleet_safe_routing([f_fa_unk], schema, len(offers_1))[3][0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]

    # (e) Finding 3 regression: self-loop here -> here (fleet=0) while all real neighbors (0, 2, 3) are fleet=1
    #     must stay fail-closed 0.0 (never fakes a non-fleet escape neighbor!).
    f_self_loop = encode.encode_decision(
        make_map_obs(
            here=1,
            fleet_x=-500,
            fuel=10,
            fleet=(True, False, True, True, False, False),
            links_override={1: [1, 0, 2, 3]},
        ),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    assert fleet_safe_routing([f_self_loop], schema, len(offers_1))[3][0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]

    # (f) Finding 2 regression: dead-end store neighbor (links=[]) and unknown-links store neighbor (links=UNKNOWN)
    #     are omitted from directed base_progress and MUST fail closed (explore[0]==0, explore[1]==0)!
    f_dead_end = encode.encode_decision(
        make_map_obs(here=1, fleet_x=-500, fuel=10, scrap=50, hull=30, links_override={2: []}),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    p_de, _, e_de, _ = fleet_safe_routing([f_dead_end], schema, len(offers_1))
    assert p_de[0, 1] == 0.0 and e_de[0, 1].tolist() == [0.0, 0.0]
    assert e_de[0, 2].tolist() == [1.0, 0.0]  # forward reachable neighbor 3 stays explored!

    f_unk_links = copy.deepcopy(f_exp)
    links_slot = schema.fields[beacon_kind].index("links")
    for row in range(len(f_unk_links.kinds)):
        if f_unk_links.kinds[row] == beacon_kind and int(f_unk_links.values[row, id_slot]) == 2:
            f_unk_links.states[row, links_slot] = layout.UNKNOWN
    p_ul, _, e_ul, _ = fleet_safe_routing([f_unk_links], schema, len(offers_1))
    assert p_ul[0, 1] == 0.0 and e_ul[0, 1].tolist() == [0.0, 0.0]
    assert e_ul[0, 2].tolist() == [1.0, 0.0]

    # 6. Sector 8 fallback (sector == 7) -> all 4 outputs 0.0!
    f_s8 = encode.encode_decision(
        make_map_obs(here=1, sector=7, fuel=10, fleet=(True, False, False, False, False, False)),
        offers_1,
        bundle,
        schema=schema,
    ).frame
    p8, a8, e8, fa8 = fleet_safe_routing([f_s8], schema, len(offers_1))
    assert p8.sum() == 0.0 and a8.sum() == 0.0 and e8.sum() == 0.0 and fa8.sum() == 0.0

    # 7. Record & candidate permutation invariance!
    rng = np.random.default_rng(1509)
    rec_p = rng.permutation(len(f_fa2.kinds))
    cand_p = rng.permutation(len(f_fa2.acts))
    f_perm = _permute_frame(f_fa2, rec_p, cand_p)
    p_orig, a_orig, e_orig, fa_orig = fleet_safe_routing([f_fa2], schema, len(offers_1))
    p_p, a_p, e_p, fa_p = fleet_safe_routing([f_perm], schema, len(offers_1))
    np.testing.assert_array_equal(p_p[0], p_orig[0, cand_p])
    np.testing.assert_array_equal(a_p, a_orig)
    np.testing.assert_array_equal(e_p[0], e_orig[0, cand_p])
    np.testing.assert_array_equal(fa_p[0], fa_orig[0, cand_p])


def test_v15_fleet_safe_routing_end_to_end_shifts_grads_bounds_isolation_and_checkpoints(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)
    combat_enemy = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    def ready_map_obs(*, here=1, fleet_flags=(False, False, False, False, False), damaged=False, map_open=True):
        raw = route_map()
        raw["map"].update(
            sector=0,
            here=here,
            open=map_open,
            choosing_sector=False,
            danger_zone={"x": -500, "y": 180},
            danger_radius=500,
            locations=[
                {
                    "id": 0,
                    "x": 100,
                    "y": 180,
                    "links": [1],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[0],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 1,
                    "x": 200,
                    "y": 180,
                    "links": [0, 2, 3],
                    "visited": 1,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[1],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 2,
                    "x": 200,
                    "y": 100,
                    "links": [1, 3],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[2],
                    "boss": False,
                    "store": True,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 3,
                    "x": 320,
                    "y": 180,
                    "links": [1, 2, 4],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[3],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 4,
                    "x": 450,
                    "y": 180,
                    "links": [3],
                    "visited": 0,
                    "exit": True,
                    "nebula": False,
                    "fleet": fleet_flags[4],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
            ],
        )
        o = copy.deepcopy(base_obs)
        o["map"] = visible.mask(raw)["map"]
        o["player"]["weapons"][1]["powered"] = True
        o["player"]["systems"][5].update(power=3, effective_power=3)
        o["player"]["reactor"]["used"] = 7
        o["player"].update(fuel=10, scrap=50, hull=30)
        if damaged:
            o["player"]["systems"][0]["health"] = 1
        return o

    map_offers = [
        {"type": "jump", "beacon": 0, "arrive": False},  # leftward (prog=-1)
        {"type": "jump", "beacon": 2, "arrive": False},  # neutral store (prog=0, exp=1, store=1)
        {"type": "jump", "beacon": 3, "arrive": False},  # forward unvisited (prog=+1, exp=1)
        {"type": "close_windows"},
    ]
    # Frame 0: Ready ship, Explore mode, fleet on beacon 0 (non-fleet on 2 & 3)!
    f_exp_fa = mk(ready_map_obs(here=1, fleet_flags=(True, False, False, False, False)), map_offers)
    # Frame 1: Unready ship (pre_jump_hold=True) on same map (no fleet) -> routing_active STAYS ON, jump gets -log(4)!
    f_pjr_map = mk(ready_map_obs(here=1, damaged=True), map_offers)
    # Frame 2: Unready ship, map CLOSED -> open_map gets 0 shift (dropped from pre_jump_readiness)!
    f_pjr_closed = mk(
        ready_map_obs(here=1, damaged=True, map_open=False),
        [{"type": "open_map"}, {"type": "advance_event"}],
    )
    # Frame 3: At Exit (here=4, ready) -> open_sector_map gets +log(4), explore=0, jump back gets -log(4)!
    exit_offers = [
        {"type": "jump", "beacon": 3, "arrive": False},
        {"type": "open_sector_map"},
        {"type": "close_windows"},
    ]
    f_at_exit = mk(ready_map_obs(here=4), exit_offers)
    # Frame 4: At Exit with pre_jump_hold=True -> open_sector_map gets +log(4) - log(4) = 0, jump gets -log(4) - log(4)!
    f_at_exit_pjr = mk(ready_map_obs(here=4, damaged=True), exit_offers)
    # Frame 5: All neighbors fleet-occupied -> fail-closed fleet_avoid=0!
    f_all_fleet = mk(ready_map_obs(here=1, fleet_flags=(True, False, True, True, False)), map_offers)
    # Frame 6: Combat frame on open map -> routing_active=0 (all routing & fleet_avoid & pjr OFF)!
    obs_cb_map = ready_map_obs(here=1, fleet_flags=(True, False, False, False, False), damaged=True)
    obs_cb_map["enemy"] = combat_enemy
    f_cb_map = mk(obs_cb_map, map_offers)

    frames = [f_exp_fa, f_pjr_map, f_pjr_closed, f_at_exit, f_at_exit_pjr, f_all_fleet, f_cb_map]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    for attr in (
        "fleet_safe_exit_jump_progress",
        "fleet_safe_at_exit",
        "fleet_safe_explore_signals",
        "fleet_avoid_signals",
    ):
        assert torch.equal(getattr(seen, attr), getattr(joined, attr))

    # Build v11..v14, capture scores & checkpoints, then add v15 with zero RNG draws!
    ppo.pin()
    torch.manual_seed(202615)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    v11_ckpt, v11_scores = model.checkpoint(net), net.scores(seen).detach()
    net.add_bounded_safety(priors=bundle)
    v12_ckpt, v12_scores = model.checkpoint(net), net.scores(seen).detach()
    net.add_combat_readiness()
    v13_ckpt, v13_scores = model.checkpoint(net), net.scores(seen).detach()
    with pytest.raises(ValueError, match="requires tactical routing"):
        net.add_fleet_safe_routing()
    net.add_tactical_routing()
    v14_ckpt, v14_scores = model.checkpoint(net), net.scores(seen).detach()

    rng_state = torch.random.get_rng_state()
    net.add_fleet_safe_routing()
    assert torch.equal(rng_state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_fleet_safe_routing()

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    values = net.policy_and_values(packed_seen.materialize(), hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])

    # 1. Exact step-0 odds shifts vs v13 (pure route_distance + exit_sector_map without explore/pjr/fleet_avoid)!
    # Frame 0 (ready Explore + fleet on beacon 0):
    #   beacon 0: v13 gave route(-log4); v15 keeps route(-log4) + adds fleet_avoid(-log8) -> delta = -log(8)!
    #   beacon 2 (neutral store): v13 gave route(0); v15 adds explore[0](+log2) + explore[1](+log4) -> delta = +log(8)!
    #   beacon 3 (forward unvisited): v13 gave route(+log4); v15 keeps route(+log4) + adds explore[0](+log2) -> +log(2)!
    torch.testing.assert_close(
        (logs[0, 0] - logs[0, 3]) - (v13_scores[0, 0] - v13_scores[0, 3]), torch.tensor(-math.log(8.0))
    )
    torch.testing.assert_close(
        (logs[0, 1] - logs[0, 3]) - (v13_scores[0, 1] - v13_scores[0, 3]), torch.tensor(math.log(8.0))
    )
    torch.testing.assert_close(
        (logs[0, 2] - logs[0, 3]) - (v13_scores[0, 2] - v13_scores[0, 3]), torch.tensor(math.log(2.0))
    )
    # Also check eastward (beacon 3, prog=+1) vs leftward (beacon 0, prog=-1) in Frame 1 (pre_jump_hold=True)!
    # In v14, pre_jump_hold masked out routing so prog+ vs prog- diff was 0; in v15, routing_active STAYS ON:
    #   beacon 0 vs close: v13 had -log4; v15 keeps -log4 + pjr(-log4) -> delta vs v13 = -log(4)!
    #   beacon 2 vs close: v13 had 0; v15 has explore(+log8) + pjr(-log4) -> delta vs v13 = +log(2)!
    #   beacon 3 vs close: v13 had +log4; v15 has +log4 + explore(+log2) + pjr(-log4) -> delta vs v13 = -log(2)!
    torch.testing.assert_close(
        (logs[1, 0] - logs[1, 3]) - (v13_scores[1, 0] - v13_scores[1, 3]), torch.tensor(-math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[1, 1] - logs[1, 3]) - (v13_scores[1, 1] - v13_scores[1, 3]), torch.tensor(math.log(2.0))
    )
    torch.testing.assert_close(
        (logs[1, 2] - logs[1, 3]) - (v13_scores[1, 2] - v13_scores[1, 3]), torch.tensor(-math.log(2.0))
    )
    # Forward vs leftward ranking in Frame 1 preserved: (beacon 3 - beacon 0) = +2*log(4) + log(2) = log(32) above base!
    torch.testing.assert_close(
        (logs[1, 2] - logs[1, 0]) - (v14_scores[1, 2] - v14_scores[1, 0]), torch.tensor(math.log(32.0))
    )
    # Frame 2 (pre_jump_hold=True, map CLOSED): open_map dropped from pre_jump_readiness -> bit-identical to v13!
    # (Whereas v14 penalized open_map by -log(8)!)
    torch.testing.assert_close(logs[2, :2], v13_scores[2, :2], rtol=0, atol=0)
    torch.testing.assert_close(
        (logs[2, 0] - logs[2, 1]) - (v14_scores[2, 0] - v14_scores[2, 1]), torch.tensor(math.log(8.0))
    )
    # Frame 3 (At Exit, ready): matches v13 bit-for-bit (never explore at exit -> open_sector_map +log4, jump -log4)!
    torch.testing.assert_close(logs[3, :3], v13_scores[3, :3], rtol=0, atol=0)
    # Frame 4 (At Exit, pre_jump_hold=True): open_sector_map keeps +log4 + pjr(-log4) -> delta vs v13 = -log(4)!
    torch.testing.assert_close(
        (logs[4, 1] - logs[4, 2]) - (v13_scores[4, 1] - v13_scores[4, 2]), torch.tensor(-math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[4, 0] - logs[4, 2]) - (v13_scores[4, 0] - v13_scores[4, 2]), torch.tensor(-math.log(4.0))
    )
    # Frame 5 (all neighbors fleet-occupied): fleet_avoid fail-closed 0.0 -> matches v13 bit-for-bit!
    torch.testing.assert_close(logs[5, :4], v13_scores[5, :4], rtol=0, atol=0)
    # Frame 6 (combat frame on open map): routing_active=0 -> matches v13 bit-for-bit!
    torch.testing.assert_close(logs[6, :4], v13_scores[6, :4], rtol=0, atol=0)

    # 2. Exact unit gradients (sech^2(0) == 1.0) on fleet_avoid, explore_routing (incl cap=0.5!), & pre_jump_readiness!
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 0] - logs[0, 3], net.fleet_avoid.bias, retain_graph=True)[0],
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 2] - logs[0, 3], net.explore_routing.bias, retain_graph=True)[0],
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 1] - logs[0, 3], net.explore_routing.bias, retain_graph=True)[0],
        torch.tensor([1.0, 1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[1, 0] - logs[1, 3], net.pre_jump_readiness.bias, retain_graph=True)[0],
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[4, 1] - logs[4, 2], net.pre_jump_readiness.bias, retain_graph=True)[0],
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 0] - logs[2, 1], net.pre_jump_readiness.bias, retain_graph=True)[0],
        torch.tensor([0.0]),
    )
    # Hidden isolation: graded backward leaves zero/None grad on fleet_avoid & all policy heads!
    values.graded.sum().backward()
    assert all(p.grad is None for p in net.fleet_avoid.parameters())
    assert all(p.grad is None for p in net.explore_routing.parameters())
    assert all(p.grad is None for p in net.pre_jump_readiness.parameters())

    # 3. Record & candidate permutation invariance of v15 forward scores!
    prng = np.random.default_rng(1515)
    perm_sub = (f_exp_fa, f_pjr_map, f_at_exit, f_all_fleet)
    perm_frames = [_permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in perm_sub]
    with torch.no_grad():
        orig_s = net.scores(model.see(list(perm_sub), schema))
        perm_s = net.scores(model.see(perm_frames, schema))
    prng = np.random.default_rng(1515)
    for row_idx, f in enumerate(perm_sub):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_s[row_idx, : len(c_perm)], orig_s[row_idx, c_perm], atol=1e-5, rtol=1e-5)

    # 4. Hard +/- 100 sign-flip immunity across ALL 13 bounded heads (including explore_routing ch0 cap=0.5)!
    saved_state = copy.deepcopy(net.state_dict())
    try:
        log2, log4, log8 = math.log(2), math.log(4), math.log(8)
        all_13_heads = (
            (net.route_distance, log4, 1.0),
            (net.exit_sector_map, log4, 1.0),
            (net.repair_crew, (log8, -log8), 1.0),
            (net.oxygen_response, (log8, -log8, -log8), 1.0),
            (net.crew_survival, (log8, -log8, -log8, log8, -log8, -log8), 1.0),
            (net.atmosphere_safety, (log8, -log8, -log8), 1.0),
            (net.spare_power, (-log8, log4), 1.0),
            (net.waste_guard, (-log8, -log8), 1.0),
            (net.fire_vent, (log4, log4), 1.0),
            (net.medbay_power, (log4, log4), 1.0),
            (net.pre_jump_readiness, -log4, 1.0),
            (net.explore_routing, (log2, log4), (0.5, 1.0)),
            (net.fleet_avoid, -log8, 1.0),
        )
        assert len(all_13_heads) == 13
        for extreme in (-100.0, 100.0):
            with torch.no_grad():
                for head, _, _ in all_13_heads:
                    head.bias.fill_(extreme)
                    head.weight.fill_(extreme * 0.1)
            _, whole = net.read(seen)
            for head, init_b, h_cap in all_13_heads:
                bw = model._bound(head(whole), init_b, h_cap)
                ref = bw.new_tensor(init_b) if isinstance(init_b, tuple) else torch.tensor(init_b)
                lim = bw.new_tensor(h_cap) if isinstance(h_cap, tuple) else torch.tensor(h_cap)
                assert ((bw >= ref - lim - 1e-6) & (bw <= ref + lim + 1e-6)).all()
                assert (torch.sign(bw) == torch.sign(ref)).all()
            # Explicitly check explore_routing ch0 stays in [+0.193, +1.193] < route_distance step-0 (+1.386)!
            exp_bw = model._bound(net.explore_routing(whole), (log2, log4), (0.5, 1.0))
            assert (exp_bw[:, 0] >= log2 - 0.5 - 1e-6).all() and (exp_bw[:, 0] <= log2 + 0.5 + 1e-6).all()
            assert (exp_bw[:, 0] > 0.19).all() and (exp_bw[:, 0] < log4).all()
            ext_vals = net.policy_and_values(seen, hidden)
            assert torch.isfinite(ext_vals.log_p[seen.offered]).all()
            assert torch.isfinite(ext_vals.h_loss).all()
    finally:
        net.load_state_dict(saved_state)

    # 5. PPO update with decouple_clip=True & macro_grader_rate=5e-5 updates fleet_avoid/explore/pjr cleanly.
    tracked_heads = (net.fleet_avoid, net.explore_routing, net.pre_jump_readiness)
    before_biases = [h.bias.detach().clone() for h in tracked_heads]
    picks = torch.tensor([0, 0, 0, 1, 1, 0, 0])
    batch = SimpleNamespace(
        seen=packed_seen,
        hidden=model.PackedHidden(packed, schema),
        picks=picks,
        logs=logs[torch.arange(len(frames)), picks].detach(),
        rewards=torch.zeros(len(frames)),
    )
    b9_settings = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        macro_grader_rate=5e-5,
        epochs=1,
        batches=1,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )
    ppo.update_targets(
        net,
        ppo.make_optimizers(net, b9_settings),
        batch,
        b9_settings,
        torch.Generator(),
        torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        torch.zeros(len(frames)),
        torch.zeros(len(frames)),
    )
    for h, old_b in zip(tracked_heads, before_biases, strict=True):
        assert not torch.equal(h.bias, old_b)
        assert all(torch.isfinite(p).all() for p in h.parameters())

    # 6. v15 save/restore, v11/v12/v13/v14 bit-identical restore, and tamper rejections!
    v15_ckpt = model.checkpoint(net)
    assert v15_ckpt["version"] == model.FLEET_SAFE_ROUTING_VERSION == 15
    assert v15_ckpt["fleet_safe_routing"] is True and v15_ckpt["tactical_routing"] is True
    r15 = model.restore(v15_ckpt, schema, priors=bundle)
    assert torch.equal(r15.scores(seen), net.scores(seen))
    assert torch.equal(r15.expect(seen), net.expect(seen))
    assert torch.equal(r15.grade(seen, hidden), net.grade(seen, hidden))
    assert torch.equal(model.restore(v14_ckpt, schema, priors=bundle).scores(seen), v14_scores)
    assert torch.equal(model.restore(v13_ckpt, schema, priors=bundle).scores(seen), v13_scores)
    assert torch.equal(model.restore(v12_ckpt, schema, priors=bundle).scores(seen), v12_scores)
    assert torch.equal(model.restore(v11_ckpt, schema, priors=bundle).scores(seen), v11_scores)
    for bad in (
        v14_ckpt | {"fleet_safe_routing": True},
        v14_ckpt | {"version": 15},
        v15_ckpt | {"version": 14},
        v15_ckpt | {"fleet_safe_routing": False},
        v15_ckpt | {"fleet_safe_routing": 1},
        {k: v for k, v in v15_ckpt.items() if k != "fleet_safe_routing"},
        {k: v for k, v in v15_ckpt.items() if k != "tactical_routing"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v15_ckpt | {"state_dict": v14_ckpt["state_dict"]}, schema, priors=bundle)


def test_v16_survival_economy_crew_signals_unit(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    def o2_obs(
        *,
        o2_health=0,
        o2_room_o2=0,
        o2_fires=0,
        o2_breaches=0,
        ship_o2=30,
        c0_hp=49,
        c1_hp=20,
        c1_room=4,
        c1_repairing=False,
        med_health=1,
        boarder_in_o2=False,
        c1_drone=False,
    ):
        o = copy.deepcopy(base_obs)
        p = o["player"]
        p["oxygen"] = ship_o2
        # Room 7 is O2, room 0 is Pilot, room 4 is Medbay, room 8 is Shields.
        p["systems"][1].update(health=o2_health, max_health=1, room=7)
        p["systems"][3].update(health=med_health, max_health=1, room=4)
        p["systems"][0].update(health=1, max_health=2, room=8)  # damaged non-O2 room
        for r in p["rooms"]:
            if r["id"] == 7:
                r.update(visible=True, oxygen=o2_room_o2, fires=o2_fires, breaches=o2_breaches)
            elif r["id"] == 8:
                r.update(visible=True, oxygen=o2_room_o2, fires=0, breaches=o2_breaches)
        p["crew"][0].update(room=0, health_bar=c0_hp, repairing=False, manning=True, controllable=True, drone=False)
        p["crew"][1].update(
            room=c1_room, health_bar=c1_hp, repairing=c1_repairing, manning=False, controllable=True, drone=c1_drone
        )
        if boarder_in_o2:
            p["boarders"] = [
                {
                    "species": "human",
                    "room": 7,
                    "x": 10,
                    "y": 10,
                    "health": 100,
                    "max_health": 100,
                    "mind_controlled": False,
                    "fighting": False,
                    "drone": False,
                    "stun": "none",
                }
            ]
        return o

    offers = [
        {"type": "move", "crew": 0, "room": 7},  # idx 0: pilot -> O2
        {"type": "move", "crew": 1, "room": 7},  # idx 1: non-pilot -> O2
        {"type": "move", "crew": 1, "room": 8},  # idx 2: non-pilot -> non-O2 damaged (shields)
        {"type": "move", "crew": 1, "room": 4},  # idx 3: non-pilot -> medbay (leave if in O2)
        {"type": "return_stations"},  # idx 4
        {"type": "advance_event"},  # idx 5
    ]

    # 1. Broken O2 with low O2 (0) AND breach (1) and hb=20:
    #    - v14/v15 tactical_crew_signals suppresses c1->O2 (hb<=24 on low O2/breach), sets o2_exempt=True (o2_brk=0),
    #      AND zeroes rep[dispatch, 0] (single +log(8))!
    #    - v16 survival_economy_crew_signals allows BOTH c0->O2 & c1->O2, keeps rep[dispatch,0]=1 AND ox[dispatch,0]=1
    #      (+2*log(8) dual boost!), sets o2_brk=1.0, marks pilot relief on c0, and keeps non-O2 room 8 suppressed!
    f_low_o2 = mk(o2_obs(o2_room_o2=0, o2_breaches=1, c0_hp=49, c1_hp=20), offers)
    t_rep, t_ox, _, t_brk = tactical_crew_signals([f_low_o2], schema, len(offers))
    s_rep, s_ox, s_dark, s_brk, s_feats = survival_economy_crew_signals([f_low_o2], schema, len(offers))
    assert t_rep[0, 0, 0] == 0.0 and t_ox[0, 0, 0] == 1.0  # v14/v15 de-duplicated
    assert t_ox[0, 1, 0] == 0.0 and t_brk[0] == 0.0  # v14/v15 suppressed c1 & exempted O2!
    assert s_rep[0, 0, 0] == 1.0 and s_ox[0, 0, 0] == 1.0 and s_ox[0, 0, 2] == 1.0  # dual boost + pilot relief
    assert s_rep[0, 1, 0] == 1.0 and s_ox[0, 1, 0] == 1.0 and s_ox[0, 1, 2] == 0.0  # dual boost, non-pilot
    assert s_rep[0, 2, 0] == 0.0  # non-O2 room 8 still suppressed by _dispatch_hazard (hb=20 <= 24 on low O2/breach)!
    assert s_brk[0] == 1.0
    assert s_feats[0].tolist() == [1.0, 1.0, 0.0]

    # 2. Broken O2 dispatch suppression boundaries & O2 fire-venting (v16 _o2_room_ventable):
    #    - hb<=10, fires>=2, or (fires==1 & hb<=24) suppressed;
    #    - fires==1 & hb=25 in a directly ventable broken O2 room (room 7 has airlock a1):
    #      suppressed at ship_o2==100 (>=50), DISPATCHED at ship_o2==40 (<50) or when doors are broken!
    f_hb10 = mk(o2_obs(o2_room_o2=0, c1_hp=10), offers)
    r_hb10, ox_hb10, _, _, _ = survival_economy_crew_signals([f_hb10], schema, len(offers))
    assert r_hb10[0, 1, 0] == 0.0 and ox_hb10[0, 1, 0] == 0.0
    assert r_hb10[0, 0, 0] == 1.0 and ox_hb10[0, 0, 0] == 1.0

    f_f2 = mk(o2_obs(o2_fires=2, c0_hp=49, c1_hp=49), offers)
    r_f2, ox_f2, _, brk_f2, _ = survival_economy_crew_signals([f_f2], schema, len(offers))
    assert r_f2[0, 0, 0] == 0.0 and ox_f2[0, 0, 0] == 0.0 and r_f2[0, 1, 0] == 0.0 and brk_f2[0] == 0.0

    # Ventable broken O2 with 1 fire and ship_o2==100: hb=25 suppressed via _o2_room_ventable!
    f_f1_vent = mk(o2_obs(ship_o2=100, o2_fires=1, c0_hp=25, c1_hp=24), offers)
    r_f1v, ox_f1v, _, brk_f1v, _ = survival_economy_crew_signals([f_f1_vent], schema, len(offers))
    assert r_f1v[0, 0, 0] == 0.0 and ox_f1v[0, 0, 0] == 0.0  # ventable & ship_o2>=50 -> suppressed!
    assert r_f1v[0, 1, 0] == 0.0 and ox_f1v[0, 1, 0] == 0.0
    assert brk_f1v[0] == 1.0  # 1 fire does NOT exempt broken O2!

    # Same ventable broken O2 at ship_o2==40 (<50): hb=25 IS dispatched (+2*log(8) dual boost), hb=24 still suppressed!
    f_f1_low = mk(o2_obs(ship_o2=40, o2_fires=1, c0_hp=25, c1_hp=24), offers)
    r_f1l, ox_f1l, _, brk_f1l, _ = survival_economy_crew_signals([f_f1_low], schema, len(offers))
    assert r_f1l[0, 0, 0] == 1.0 and ox_f1l[0, 0, 0] == 1.0  # hb=25 allowed at ship_o2<50!
    assert r_f1l[0, 1, 0] == 0.0 and ox_f1l[0, 1, 0] == 0.0  # hb=24 still suppressed on 1 fire!
    assert brk_f1l[0] == 1.0

    # Doors broken at ship_o2==100: broken O2 is NOT ventable -> hb=25 IS dispatched!
    obs_f1_nodoor = o2_obs(ship_o2=100, o2_fires=1, c0_hp=25, c1_hp=24)
    obs_f1_nodoor["player"]["systems"][4].update(functioning=False, health=0)
    f_f1_nd = mk(obs_f1_nodoor, offers)
    r_f1nd, ox_f1nd, _, _, _ = survival_economy_crew_signals([f_f1_nd], schema, len(offers))
    assert r_f1nd[0, 0, 0] == 1.0 and ox_f1nd[0, 0, 0] == 1.0
    assert r_f1nd[0, 1, 0] == 0.0 and ox_f1nd[0, 1, 0] == 0.0

    # Unknown health_bar fail-closed: suppress O2 dispatch (even with 1 fire or 0 fires) & exempt from forced stay!
    crew_kind = schema.kind("crew")
    hb_slot = schema.fields[crew_kind].index("health_bar")
    f_unk_base = mk(o2_obs(ship_o2=40, o2_fires=1, c0_hp=49, c1_hp=49), offers)
    unk_states = f_unk_base.states.copy()
    c0_row = int(f_unk_base.first[0])
    unk_states[c0_row, hb_slot] = layout.UNKNOWN
    f_unk_disp = replace(f_unk_base, states=unk_states)
    r_ud, ox_ud, _, _, _ = survival_economy_crew_signals([f_unk_disp], schema, len(offers))
    assert r_ud[0, 0, 0] == 0.0 and ox_ud[0, 0, 0] == 0.0  # c0 with health_bar=None suppressed!
    assert r_ud[0, 1, 0] == 1.0 and ox_ud[0, 1, 0] == 1.0  # c1 with known hb=49 still dispatched!

    f_unk_rep_base = mk(o2_obs(o2_room_o2=0, o2_fires=0, c1_hp=49, c1_room=7, c1_repairing=True), offers)
    unk_rep_states = f_unk_rep_base.states.copy()
    c1_row = int(f_unk_rep_base.first[3])
    unk_rep_states[c1_row, hb_slot] = layout.UNKNOWN
    f_unk_rep = replace(f_unk_rep_base, states=unk_rep_states)
    r_ur, ox_ur, _, brk_ur, _ = survival_economy_crew_signals([f_unk_rep], schema, len(offers))
    assert r_ur[0, 3, 1] == 0.0 and ox_ur[0, 4, 1] == 0.0 and brk_ur[0] == 0.0  # fail-closed exempt!

    # 3. Repairing crew in broken O2: NOT exempted on low O2 (0) or 1 fire or hb=18..24;
    #    EXEMPTED ONLY on hb<=17, fires>=2, or boarders in O2!
    f_rep_ok = mk(o2_obs(o2_room_o2=0, o2_fires=1, c1_hp=18, c1_room=7, c1_repairing=True), offers)
    r_rok, ox_rok, _, brk_rok, ft_rok = survival_economy_crew_signals([f_rep_ok], schema, len(offers))
    assert r_rok[0, 3, 1] == 1.0 and ox_rok[0, 4, 1] == 1.0 and brk_rok[0] == 1.0
    assert ft_rok[0].tolist() == [1.0, 0.0, 0.0]  # occupied by human -> o2_unocc_down == 0.0!

    f_rep_hp17 = mk(o2_obs(o2_room_o2=0, c1_hp=17, c1_room=7, c1_repairing=True), offers)
    r_hp17, ox_hp17, _, brk_hp17, _ = survival_economy_crew_signals([f_rep_hp17], schema, len(offers))
    assert r_hp17[0, 3, 1] == 0.0 and ox_hp17[0, 4, 1] == 0.0 and brk_hp17[0] == 0.0

    f_rep_brd = mk(o2_obs(o2_room_o2=100, c1_hp=49, c1_room=7, c1_repairing=True, boarder_in_o2=True), offers)
    r_brd, ox_brd, _, brk_brd, _ = survival_economy_crew_signals([f_rep_brd], schema, len(offers))
    assert r_brd[0, 3, 1] == 0.0 and ox_brd[0, 4, 1] == 0.0 and brk_brd[0] == 0.0

    # 4. o2_feats: intact O2 + broken medbay -> [0, 0, 1]; drone-only in broken O2 -> [1, 1, 1]!
    f_med = mk(o2_obs(o2_health=1, med_health=0), offers)
    assert survival_economy_crew_signals([f_med], schema, len(offers))[4][0].tolist() == [0.0, 0.0, 1.0]
    f_drone = mk(o2_obs(o2_health=0, med_health=0, c1_room=7, c1_drone=True), offers)
    assert survival_economy_crew_signals([f_drone], schema, len(offers))[4][0].tolist() == [1.0, 1.0, 1.0]

    # 5. Permutation invariance!
    rng = np.random.default_rng(1602)
    rp, cp = rng.permutation(len(f_low_o2.kinds)), rng.permutation(len(f_low_o2.acts))
    f_perm = _permute_frame(f_low_o2, rp, cp)
    p_rep, p_ox, p_dark, p_brk, p_feats = survival_economy_crew_signals([f_perm], schema, len(offers))
    np.testing.assert_array_equal(p_rep[0], s_rep[0, cp])
    np.testing.assert_array_equal(p_ox[0], s_ox[0, cp])
    np.testing.assert_array_equal(p_dark[0], s_dark[0, cp])
    np.testing.assert_array_equal(p_brk, s_brk)
    np.testing.assert_array_equal(p_feats, s_feats)


@pytest.fixture
def survival_map(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def map_frame(
        *, here=1, fuel=10, fx=-500.0, fleet_flags=(False, False, False, False, False), scrap=50, hull=30, combat=False
    ):
        raw = route_map()
        raw["map"].update(
            sector=0,
            here=here,
            open=True,
            choosing_sector=False,
            danger_zone={"x": fx, "y": 180},
            danger_radius=500,
            locations=[
                {
                    "id": 0,
                    "x": 100,
                    "y": 180,
                    "links": [1],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[0],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 1,
                    "x": 200,
                    "y": 180,
                    "links": [0, 2, 3],
                    "visited": 1,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[1],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 2,
                    "x": 200,
                    "y": 100,
                    "links": [1, 3],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[2],
                    "boss": False,
                    "store": True,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 3,
                    "x": 320,
                    "y": 180,
                    "links": [1, 2, 4],
                    "visited": 0,
                    "exit": False,
                    "nebula": False,
                    "fleet": fleet_flags[3],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
                {
                    "id": 4,
                    "x": 450,
                    "y": 180,
                    "links": [3],
                    "visited": 0,
                    "exit": True,
                    "nebula": False,
                    "fleet": fleet_flags[4],
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                    "known": True,
                },
            ],
        )
        o = copy.deepcopy(base_obs)
        o["map"] = visible.mask(raw)["map"]
        o["player"].update(fuel=fuel, scrap=scrap, hull=hull, intruder_alert=combat)
        offers = [
            {"type": "jump", "beacon": 0, "arrive": False},  # backward (-1)
            {"type": "jump", "beacon": 2, "arrive": False},  # neutral unvisited store (0)
            {"type": "jump", "beacon": 3, "arrive": False},  # forward unvisited (+1)
            {"type": "close_windows"},
        ]
        return encode.encode_decision(o, offers, bundle, schema=schema, directional_airlocks=True).frame, offers

    return bundle, schema, map_frame


def test_v16_survival_economy_routing_unit(survival_map):
    _, schema, map_frame = survival_map
    # Explore mode: +1 -> +0.25, 0 -> 0.0, -1 -> -1.0; fleet_safe_routing stays +1.0!
    f_exp, offers = map_frame(here=1, fuel=10, fx=-500.0, fleet_flags=(True, False, False, False, False))
    p15, a15, e15, fa15 = fleet_safe_routing([f_exp], schema, len(offers))
    p16, a16, e16, fa16 = survival_economy_routing([f_exp], schema, len(offers))
    assert p15[0].tolist() == pytest.approx([-1.0, 0.0, 1.0, 0.0])
    assert p16[0].tolist() == pytest.approx([-1.0, 0.0, 0.25, 0.0])
    assert a16[0] == a15[0] == 0.0
    np.testing.assert_array_equal(e16, e15)
    np.testing.assert_array_equal(fa16, fa15)

    # Rush mode (low margin m_here <= 2): full {-1.0, 0.0, +1.0} preserved!
    f_rush, _ = map_frame(here=1, fuel=10, fx=-200.0)
    p_r, _, e_r, _ = survival_economy_routing([f_rush], schema, len(offers))
    assert p_r[0].tolist() == pytest.approx([-1.0, 0.0, 1.0, 0.0])
    assert float(e_r.sum()) == 0.0

    # Rush mode (low fuel <= hops_here + 1 = 3): full {-1.0, 0.0, +1.0} preserved!
    f_lf, _ = map_frame(here=1, fuel=3, fx=-500.0)
    p_lf, _, e_lf, _ = survival_economy_routing([f_lf], schema, len(offers))
    assert p_lf[0].tolist() == pytest.approx([-1.0, 0.0, 1.0, 0.0])
    assert float(e_lf.sum()) == 0.0

    # Permutation invariance!
    rng = np.random.default_rng(1603)
    rp, cp = rng.permutation(len(f_exp.kinds)), rng.permutation(len(f_exp.acts))
    f_perm = _permute_frame(f_exp, rp, cp)
    pp, ap, ep, fap = survival_economy_routing([f_perm], schema, len(offers))
    np.testing.assert_array_equal(pp[0], p16[0, cp])
    np.testing.assert_array_equal(ap, a16)
    np.testing.assert_array_equal(ep[0], e16[0, cp])
    np.testing.assert_array_equal(fap[0], fa16[0, cp])


def test_v16_economy_guidance_signals_unit(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    def item(item_id, kind, *, price=10, left=1, name=None, system=None):
        return {
            "id": item_id,
            "kind": kind,
            "page": 0 if kind in ("weapon", "drone", "augment", "crew", "system") else None,
            "name": name,
            "system": system,
            "price": price,
            "free": None,
            "left": left,
            "available": True,
        }

    # 1. Upgrades: shields@3 (complete bubble=1), weapons empty bar (sum(power)=3 <= cap=3 -> suppress=1),
    #    upgrade_reactor when shields@4 & reactor.installed=8 (<10) -> 1!
    o1 = copy.deepcopy(base_obs)
    o1["player"]["systems"][0]["capacity"] = 3  # odd shields -> complete_shield_bubble = 1
    o1["player"]["systems"][5]["capacity"] = 3  # sum(weapon powers)=2+1=3 <= 3 -> suppress_empty_weapons = 1
    o1["player"]["reactor"]["installed"] = 8
    up_offers = [
        {"type": "upgrade", "system": SHIELDS},
        {"type": "upgrade", "system": WEAPONS},
        {"type": "upgrade", "system": ENGINES},
        {"type": "upgrade_reactor"},
        {"type": "advance_event"},
    ]
    e1 = economy_guidance_signals([mk(o1, up_offers)], schema, len(up_offers))[0]
    assert e1[:, 0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert e1[:, 1].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert e1[:, 2].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]  # shields cap=3 < 4 -> reactor ch2 = 0!

    # Shields@4 + installed=8 -> ch0=0, ch2=1! Add extra weapon so sum(power)=4 > cap=3 -> ch1=0!
    o2 = copy.deepcopy(o1)
    o2["player"]["systems"][0]["capacity"] = 4
    w_extra = copy.deepcopy(o2["player"]["weapons"][1])
    w_extra.update(slot=2, power=1)
    o2["player"]["weapons"].append(w_extra)
    e2 = economy_guidance_signals([mk(o2, up_offers)], schema, len(up_offers))[0]
    assert e2[:, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert e2[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert e2[:, 2].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]

    # Reactor installed == 10 -> ch2=0!
    o2_cap = copy.deepcopy(o2)
    o2_cap["player"]["reactor"]["installed"] = 10
    assert economy_guidance_signals([mk(o2_cap, up_offers)], schema, len(up_offers))[0, 3, 2] == 0.0

    # 2. store_open_ready (ch 3): 3 OR triggers & boundaries!
    so_offers = [{"type": "store_open"}, {"type": "advance_event"}]
    for hull, scrap, fuel, want in (
        (20, 12, 10, 1.0),
        (21, 12, 10, 0.0),
        (20, 11, 10, 0.0),
        (30, 55, 10, 1.0),
        (30, 54, 10, 0.0),
        (30, 6, 4, 1.0),
        (30, 5, 4, 0.0),
        (30, 6, 5, 0.0),
    ):
        os_ = copy.deepcopy(base_obs)
        os_["player"].update(hull=hull, scrap=scrap, fuel=fuel)
        assert economy_guidance_signals([mk(os_, so_offers)], schema, 2)[0, 0, 3] == want

    # 3. buy_needed (ch 4): repair, repair_all, fuel, missiles (with/without missile weapon), weapon (<4 vs 4), system,
    #    plus negative kinds (drone_parts, crew, augment)!
    w_name = base_obs["player"]["weapons"][0]["name"]
    shop_items = [
        item(1, "repair", left=None),  # idx 0
        item(2, "repair_all", left=None),  # idx 1
        item(3, "fuel", left=5),  # idx 2
        item(4, "missiles", left=5),  # idx 3
        item(5, "weapon", left=1, name=w_name),  # idx 4
        item(6, "system", left=1, name="doors", system=DOORS),  # idx 5
        item(7, "drone_parts", left=3),  # idx 6
        item(8, "crew", left=1, name="human"),  # idx 7
    ]
    buy_offers = [
        *({"type": "buy", "item": it["id"]} for it in shop_items),
        {"type": "buy", "item": 6, "confirm": True},  # idx 8: buy_confirm for system item -> 1.0!
        {"type": "buy", "item": 6, "confirm": False},  # idx 9: buy_decline for system item -> 0.0!
        {"type": "close_windows"},  # idx 10
    ]
    ob = copy.deepcopy(base_obs)
    ob["player"].update(hull=22, fuel=5, missiles=4, scrap=100)
    ob["player"]["weapons"][1]["missiles"] = 1
    ob["shop"] = {"open": True, "tab": "buy", "page": 0, "pages": 1, "sell": [], "items": shop_items}
    f_buy = mk(ob, buy_offers)
    assert schema.acts[int(f_buy.acts[5])] == "buy"
    assert schema.acts[int(f_buy.acts[8])] == "buy_confirm"
    assert schema.acts[int(f_buy.acts[9])] == "buy_decline"
    eb = economy_guidance_signals([f_buy], schema, len(buy_offers))[0]
    assert eb[:, 4].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    # Above thresholds / no missile weapon / 4 weapons -> repair, fuel, missiles, weapon turn 0;
    # system buy AND buy_confirm stay 1.0, buy_decline stays 0.0!
    ob_full = copy.deepcopy(ob)
    ob_full["player"].update(hull=23, fuel=6, missiles=4)
    ob_full["player"]["weapons"][0]["missiles"] = 0
    ob_full["player"]["weapons"][1]["missiles"] = 0
    for slot in (2, 3):
        ob_full["player"]["weapons"].append(dict(ob_full["player"]["weapons"][0], slot=slot))
    eb_full = economy_guidance_signals([mk(ob_full, buy_offers)], schema, len(buy_offers))[0]
    assert eb_full[:, 4].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    # Permutation invariance!
    rng = np.random.default_rng(1604)
    rp, cp = rng.permutation(len(f_buy.kinds)), rng.permutation(len(f_buy.acts))
    ep = economy_guidance_signals([_permute_frame(f_buy, rp, cp)], schema, len(buy_offers))[0]
    np.testing.assert_array_equal(ep, eb[cp])


def test_v16_survival_economy_spare_power_ion_storm_unit(atmosphere):
    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    def storm_obs(*, storm=True, eng_pow=0, r_max=4, r_used=4, combat=False, eng_health=2, eng_ion=0):
        o = copy.deepcopy(base_obs)
        o["hazards"]["storm"] = storm
        p = o["player"]
        # systems: [0]=shields, [1]=o2, [2]=helm, [3]=medbay, [4]=doors, [5]=weapons, [6]=engines
        p["systems"][0].update(power=2, effective_power=2)
        p["systems"][1].update(power=1, effective_power=1)
        p["systems"][3].update(power=1, effective_power=1)
        p["systems"][5].update(power=2, effective_power=2)
        p["systems"][6].update(
            power=eng_pow, effective_power=eng_pow, health=eng_health, ion_locks=eng_ion, max_power=2, power_cap=1000
        )
        p["weapons"][0]["powered"] = True
        p["weapons"][1]["powered"] = False
        p["reactor"].update(installed=8, max=r_max, used=r_used, available=max(0, r_max - r_used))
        if combat:
            o["enemy"] = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}
        return o

    offers = [
        {"type": "power", "system": ENGINES, "level": 1},  # idx 0: power_up(engines)
        {"type": "power", "system": SHIELDS, "level": 1},  # idx 1: power_down(shields)
        {"type": "power", "system": OXYGEN, "level": 0},  # idx 2: power_down(oxygen) -- NEVER touched!
        {"type": "power", "system": MEDBAY, "level": 0},  # idx 3: power_down(medbay)
        {"type": "power", "system": WEAPONS, "level": 1},  # idx 4: power_down(weapons)
        {"type": "weapon_power", "slot": 0, "on": False},  # idx 5: weapon_power_off(powered)
        {"type": "advance_event"},  # idx 6
    ]

    # 1. Ion Storm, non-combat, engines==0, cur_spare==0 (r_max=4, r_used=4):
    #    v13 spare_power_signals returns all zeros; v16 boosts shed on shields/medbay/weapons/wpo, NEVER O2!
    f_s0 = mk(storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4), offers)
    assert float(spare_power_signals([f_s0], schema, len(offers)).sum()) == 0.0
    sp0 = survival_economy_spare_power_signals([f_s0], schema, len(offers))[0]
    assert sp0[:, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert sp0[:, 1].tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    # 2. Ion Storm, non-combat, engines==0, cur_spare==1 (r_max=4, r_used=3): boosts power_up(engines) ONLY!
    f_s1 = mk(storm_obs(storm=True, eng_pow=0, r_max=4, r_used=3), offers)
    sp1 = survival_economy_spare_power_signals([f_s1], schema, len(offers))[0]
    assert sp1[:, 1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # 2b. Active Backup Battery with spare power (r_max==r_used==4, battery_max=2, battery=1 -> cur_spare==1):
    #     boosts power_up(engines) ONLY instead of shedding other systems!
    o_bat_spare = storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4)
    o_bat_spare["player"]["reactor"].update(battery_max=2, battery=1)
    sp_bs = survival_economy_spare_power_signals([mk(o_bat_spare, offers)], schema, len(offers))[0]
    assert sp_bs[:, 1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # 2c. Active Backup Battery with 0 spare (battery_max=2, battery=2) powering medbay (power=0, battery_power=1):
    #     shedding medbay frees a usable battery bar -> boosted! Leftover dead battery (b_max=0) -> NOT boosted!
    o_bat_full = storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4)
    o_bat_full["player"]["reactor"].update(battery_max=2, battery=2)
    o_bat_full["player"]["systems"][3].update(power=0, battery_power=1, effective_power=1)
    sp_bf = survival_economy_spare_power_signals([mk(o_bat_full, offers)], schema, len(offers))[0]
    assert sp_bf[3, 1] == 1.0 and sp_bf[2, 1] == 0.0

    o_bat_dead = copy.deepcopy(o_bat_full)
    o_bat_dead["player"]["reactor"].update(battery_max=0, battery=0)
    sp_bd = survival_economy_spare_power_signals([mk(o_bat_dead, offers)], schema, len(offers))[0]
    assert sp_bd[3, 1] == 0.0

    # 2d. Zoltan-powered weapon (weapons.power==0, bonus_power==1, weapon.powered==1, weapon.power==1):
    #     turning off weapon frees ZERO reactor/battery bars -> weapon_power_off AND power_down(weapons) stay 0.0!
    zol_offers = [*offers[:4], {"type": "power", "system": WEAPONS, "level": 0}, *offers[5:]]
    for w_bp in (0, 1):
        o_zol = storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4)
        o_zol["player"]["systems"][5].update(power=0, bonus_power=1, battery_power=0, effective_power=1)
        o_zol["player"]["weapons"][0].update(powered=True, power=1, bonus_power=w_bp)
        sp_z = survival_economy_spare_power_signals([mk(o_zol, zol_offers)], schema, len(zol_offers))[0]
        assert sp_z[4, 1] == 0.0 and sp_z[5, 1] == 0.0
        assert sp_z[1, 1] == 1.0 and sp_z[3, 1] == 1.0  # reactor-powered shields & medbay still shed!

    # 2e. Mixed Zoltan + reactor weapons (weapons.power==1, bonus_power==1):
    #     slot 0 (power=1, bonus_power=1, need=0) NOT boosted; slot 1 (power=1, bonus_power=0, need=1) IS boosted!
    o_mix = storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4)
    o_mix["player"]["systems"][5].update(power=1, bonus_power=1, battery_power=0, effective_power=2)
    o_mix["player"]["weapons"][0].update(powered=True, power=1, bonus_power=1)
    o_mix["player"]["weapons"][1].update(powered=True, power=1, bonus_power=0)
    mix_offers = [*offers, {"type": "weapon_power", "slot": 1, "on": False}]
    sp_mix = survival_economy_spare_power_signals([mk(o_mix, mix_offers)], schema, len(mix_offers))[0]
    assert sp_mix[5, 1] == 0.0  # Zoltan-covered slot 0 (need=0) -> 0.0!
    assert sp_mix[7, 1] == 1.0  # Reactor-powered slot 1 (need=1) -> 1.0!
    assert sp_mix[4, 1] == 1.0  # power_down(weapons) frees 1 reactor bar -> 1.0!

    # 2f. Multi-bar system power_down with mixed reactor + dead battery (power=1, battery_power=1, b_max=0):
    #     Shields (even eff=2 -> drops 2 bars) & Weapons (2-bar weapon -> drops 2 bars) free a reactor bar!
    #     Odd shields (eff=3 with bonus=1 -> drops 1 dead bar) & 1-bar weapon stay 0.0.
    o_multi = storm_obs(storm=True, eng_pow=0, r_max=4, r_used=4)
    o_multi["player"]["reactor"].update(battery_max=0, battery=0)
    o_multi["player"]["systems"][0].update(power=1, battery_power=1, bonus_power=0, effective_power=2)
    o_multi["player"]["systems"][5].update(power=1, battery_power=1, bonus_power=0, effective_power=2)
    o_multi["player"]["weapons"][0].update(powered=True, power=2, bonus_power=0)
    o_multi["player"]["weapons"][1].update(powered=False, power=1, bonus_power=0)
    sp_multi = survival_economy_spare_power_signals([mk(o_multi, offers)], schema, len(offers))[0]
    assert sp_multi[1, 1] == 1.0  # Shields power_down drops 2 bars (dead bat + reactor) -> 1.0!
    assert sp_multi[4, 1] == 1.0  # Weapons power_down drops 2 bars (dead bat + reactor) -> 1.0!
    assert sp_multi[5, 1] == 1.0  # weapon_power_off(slot 0) drops 2 bars -> 1.0!

    # Odd shields (bonus=1, eff=3 -> 1 dead bar) & 1-bar weapon (1 dead bar) -> 0.0!
    o_multi_1 = copy.deepcopy(o_multi)
    o_multi_1["player"]["systems"][0].update(power=1, battery_power=1, bonus_power=1, effective_power=3)
    o_multi_1["player"]["weapons"][0].update(powered=True, power=1, bonus_power=0)
    offers_sh3 = [offers[0], {"type": "power", "system": SHIELDS, "level": 2}, *offers[2:]]
    sp_multi_1 = survival_economy_spare_power_signals([mk(o_multi_1, offers_sh3)], schema, len(offers_sh3))[0]
    assert sp_multi_1[1, 1] == 0.0 and sp_multi_1[4, 1] == 0.0 and sp_multi_1[5, 1] == 0.0

    # Weapons _last_off skips Zoltan-only last slot (need=0) and drops prior 2-bar weapon (need=2 -> frees reactor)!
    o_skip_z = copy.deepcopy(o_multi)
    o_skip_z["player"]["systems"][5].update(power=1, battery_power=1, bonus_power=1, effective_power=3)
    o_skip_z["player"]["weapons"][0].update(powered=True, power=2, bonus_power=0)
    o_skip_z["player"]["weapons"][1].update(powered=True, power=1, bonus_power=1)
    offers_w3 = [*offers[:4], {"type": "power", "system": WEAPONS, "level": 2}, *offers[5:]]
    sp_skip_z = survival_economy_spare_power_signals([mk(o_skip_z, offers_w3)], schema, len(offers_w3))[0]
    assert sp_skip_z[4, 1] == 1.0 and sp_skip_z[5, 1] == 1.0

    # 3. Does NOT fire in combat, when engines already powered, when engines broken/ioned, or when r_max==0!
    for bad_kw in (
        {"combat": True, "r_used": 4},
        {"combat": True, "r_used": 3},
        {"eng_health": 0, "r_used": 4},
        {"eng_ion": 1, "r_used": 4},
        {"r_max": 0, "r_used": 0},
    ):
        fb = mk(storm_obs(storm=True, **bad_kw), offers)
        assert float(survival_economy_spare_power_signals([fb], schema, len(offers)).sum()) == 0.0

    # Engines already powered (eng_pow=1): no recovery needed!
    offers_e1 = [{"type": "power", "system": ENGINES, "level": 2}, *offers[1:]]
    fe1 = mk(storm_obs(storm=True, eng_pow=1, r_max=4, r_used=4), offers_e1)
    assert float(survival_economy_spare_power_signals([fe1], schema, len(offers_e1)).sum()) == 0.0

    # Permutation invariance!
    rng = np.random.default_rng(1605)
    rp, cp = rng.permutation(len(f_s0.kinds)), rng.permutation(len(f_s0.acts))
    spp = survival_economy_spare_power_signals([_permute_frame(f_s0, rp, cp)], schema, len(offers))[0]
    np.testing.assert_array_equal(spp, sp0[cp])


def test_v16_survival_economy_end_to_end_shifts_grads_bounds_isolation_and_checkpoints(atmosphere):
    from test_fullgame import route_map

    bundle, schema, base_obs = _v14_ship_fixture(atmosphere)
    combat_enemy = copy.deepcopy(atmosphere[2]["enemy"]) | {"hostile": True, "destroyed": False}

    def mk(obs_dict, offers):
        return encode.encode_decision(obs_dict, offers, bundle, schema=schema, directional_airlocks=True).frame

    # Frame 0: O2 broken & unoccupied (room 7) with vis_o2=0, c1 hp=20, c0 pilot hp=49 -> dual +2*log(8) + kind +log(4)!
    o_o2 = copy.deepcopy(base_obs)
    o_o2["player"]["systems"][1].update(health=0, max_health=1, room=7)
    for r in o_o2["player"]["rooms"]:
        if r["id"] == 7:
            r.update(visible=True, oxygen=0, fires=0, breaches=0)
    o_o2["player"]["crew"][0].update(room=0, health_bar=49, manning=True, repairing=False)
    o_o2["player"]["crew"][1].update(room=4, health_bar=20, manning=False, repairing=False)
    o_o2["enemy"] = combat_enemy
    o2_offers = [
        {"type": "move", "crew": 0, "room": 7},  # idx 0: pilot -> O2
        {"type": "move", "crew": 1, "room": 7},  # idx 1: non-pilot -> O2
        {"type": "move", "crew": 1, "room": 4},  # idx 2: stay/other move
        {"type": "advance_event"},  # idx 3: non-move baseline
    ]
    f_o2 = mk(o_o2, o2_offers)

    # Frame 1: Non-combat Explore jump frame (beacon 0 backward, beacon 2 neutral unvisited, beacon 3 forward visited,
    #          plus close_windows) verifying balanced progress (+0.25) & explore_routing ch0 (log3, cap 0.5)!
    raw = route_map()
    raw["map"].update(
        sector=0,
        here=1,
        open=True,
        choosing_sector=False,
        danger_zone={"x": -500, "y": 180},
        danger_radius=500,
        locations=[
            {
                "id": 0,
                "x": 100,
                "y": 180,
                "links": [1],
                "visited": 0,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 1,
                "x": 200,
                "y": 180,
                "links": [0, 2, 3],
                "visited": 1,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 2,
                "x": 200,
                "y": 100,
                "links": [1, 3],
                "visited": 0,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 3,
                "x": 320,
                "y": 180,
                "links": [1, 2, 4],
                "visited": 1,  # visited forward!
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
            {
                "id": 4,
                "x": 450,
                "y": 180,
                "links": [3],
                "visited": 0,
                "exit": True,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
                "known": True,
            },
        ],
    )
    o_exp = copy.deepcopy(base_obs)
    o_exp["map"] = visible.mask(raw)["map"]
    o_exp["player"]["weapons"][1]["powered"] = True
    o_exp["player"]["systems"][5].update(power=3, effective_power=3)
    o_exp["player"]["reactor"]["used"] = 7
    o_exp["player"].update(fuel=10, scrap=50, hull=30)
    exp_offers = [
        {"type": "jump", "beacon": 0, "arrive": False},  # idx 0: backward (-1.0)
        {"type": "jump", "beacon": 2, "arrive": False},  # idx 1: lateral unvisited (0.0 + exp0)
        {"type": "jump", "beacon": 3, "arrive": False},  # idx 2: forward visited (+0.25)
        {"type": "close_windows"},  # idx 3
    ]
    f_exp = mk(o_exp, exp_offers)

    # Frame 2 & Frame 3: Economy guidance (non-combat active vs combat masked to 0.0)!
    o_ec = copy.deepcopy(base_obs)
    o_ec["player"]["systems"][0]["capacity"] = 3
    o_ec["player"]["systems"][5]["capacity"] = 3
    o_ec["player"]["reactor"]["installed"] = 8
    o_ec["player"].update(hull=18, scrap=60, fuel=4)
    o_ec["shop"] = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 1,
        "sell": [],
        "items": [
            {
                "id": 21,
                "kind": "repair",
                "page": None,
                "name": None,
                "system": None,
                "price": 2,
                "free": None,
                "left": None,
                "available": True,
            },
            {
                "id": 22,
                "kind": "system",
                "page": 0,
                "name": "doors",
                "system": DOORS,
                "price": 60,
                "free": None,
                "left": 1,
                "available": True,
            },
        ],
    }
    ec_offers = [
        {"type": "upgrade", "system": SHIELDS},  # idx 0: ch0 (+log4)
        {"type": "upgrade", "system": WEAPONS},  # idx 1: ch1 (-log4)
        {"type": "upgrade", "system": ENGINES},  # idx 2: baseline upgrade (0)
        {"type": "store_open"},  # idx 3: ch3 (+log2)
        {"type": "buy", "item": 21},  # idx 4: ch4 (+log3)
        {"type": "advance_event"},  # idx 5: baseline
        {"type": "buy", "item": 22, "confirm": True},  # idx 6: buy_confirm ch4 (+log3)
        {"type": "buy", "item": 22, "confirm": False},  # idx 7: buy_decline (0)
    ]
    f_ec_nc = mk(o_ec, ec_offers)
    o_ec_cb = copy.deepcopy(o_ec)
    o_ec_cb["enemy"] = combat_enemy
    f_ec_cb = mk(o_ec_cb, ec_offers)

    # Frame 4: Reactor upgrade (shields@4, installed=8 -> ch2 +log3)!
    o_rc = copy.deepcopy(o_ec)
    o_rc["player"]["systems"][0]["capacity"] = 4
    rc_offers = [{"type": "upgrade_reactor"}, {"type": "advance_event"}]
    f_rc = mk(o_rc, rc_offers)

    # Frame 5: Ion Storm non-combat engines==0, spare==0 -> sheds shields (+log4), NEVER O2!
    o_st = copy.deepcopy(base_obs)
    o_st["hazards"]["storm"] = True
    o_st["player"]["systems"][0].update(power=2, effective_power=2)
    o_st["player"]["systems"][1].update(power=1, effective_power=1)
    o_st["player"]["systems"][6].update(power=0, effective_power=0, health=2, max_power=2, power_cap=1000)
    o_st["player"]["reactor"].update(installed=8, max=4, used=4, available=0)
    st_offers = [
        {"type": "power", "system": SHIELDS, "level": 1},  # idx 0: shed (+log4)
        {"type": "power", "system": OXYGEN, "level": 0},  # idx 1: O2 (untouched by recovery, -log8 from atm)
        {"type": "advance_event"},  # idx 2
    ]
    f_st = mk(o_st, st_offers)

    frames = [f_o2, f_exp, f_ec_nc, f_ec_cb, f_rc, f_st]
    seen = model.see(frames, schema)
    joined = model.Seen.join([model.see([f], schema) for f in frames])
    for attr in (
        "survival_repair_signals",
        "survival_oxygen_signals",
        "survival_dark_low_hp_move",
        "survival_o2_broken",
        "survival_o2_feats",
        "survival_exit_jump_progress",
        "survival_at_exit",
        "survival_explore_signals",
        "survival_fleet_avoid_signals",
        "survival_spare_power_signals",
        "economy_guidance_signals",
    ):
        assert torch.equal(getattr(seen, attr), getattr(joined, attr))

    ppo.pin()
    torch.manual_seed(202616)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    v14_ckpt, v14_scores = model.checkpoint(net), net.scores(seen).detach()
    net.add_fleet_safe_routing()
    v15_ckpt, v15_scores = model.checkpoint(net), net.scores(seen).detach()

    rng_state = torch.random.get_rng_state()
    net.add_survival_economy()
    assert torch.equal(rng_state, torch.random.get_rng_state())

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    packed_seen = model.PackedSeen(packed, schema)
    hidden = model.PackedHidden(packed, schema).materialize()
    values = net.policy_and_values(packed_seen.materialize(), hidden)
    logs = values.log_p
    assert torch.equal(logs, net.scores(seen))
    assert torch.equal(logs, net(seen, replace(hidden, values=-hidden.values))[0])

    # 1. Exact step-0 shifts vs v15!
    # Frame 0 (O2 broken unoccupied): non-pilot move->O2 (idx 1) vs other move (idx 2):
    #   v15 suppressed idx 1 completely (delta=0); v16 gives +2*log(8) = +log(64)!
    #   Wait: idx 0 (pilot) and idx 1 (non-pilot) are both in dispatch, so pilot relief redistributes mass
    #   within dispatch while keeping total dispatch mass at +2*log(8) above base!
    #   Also check o2_rescue_kind shifts move kind_logits by exact +log(4) (gradient wrt o2_rescue_kind.bias == 1.0)!
    torch.testing.assert_close(
        torch.autograd.grad(logs[0, 1] - logs[0, 3], net.o2_rescue_kind.bias, retain_graph=True)[0],
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(
        (logs[0, 2] - logs[0, 3]) - (v15_scores[0, 2] - v15_scores[0, 3]),
        torch.tensor(math.log(4.0)),
    )  # non-dispatch move vs advance_event shifts by exact +log(4) from o2_rescue_kind!

    # Frame 1 (Explore jump): lateral unvisited (idx 1) vs visited forward (idx 2):
    #   v15: idx1=+log2, idx2=+log4 -> diff = log2 - log4 = -log2
    #   v16: idx1=+log3, idx2=+0.25*log4 -> diff = log3 - 0.25*log4
    #   So v16 - v15 shift on (idx1 - idx2) = (log3 - log2) + 0.75*log4!
    torch.testing.assert_close(
        (logs[1, 1] - logs[1, 2]) - (v15_scores[1, 1] - v15_scores[1, 2]),
        torch.tensor((math.log(3.0) - math.log(2.0)) + 0.75 * math.log(4.0)),
    )

    # Frame 2 (non-combat economy guidance): exact shifts vs v15!
    torch.testing.assert_close(
        (logs[2, 0] - logs[2, 2]) - (v15_scores[2, 0] - v15_scores[2, 2]), torch.tensor(math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[2, 1] - logs[2, 2]) - (v15_scores[2, 1] - v15_scores[2, 2]), torch.tensor(-math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[2, 3] - logs[2, 5]) - (v15_scores[2, 3] - v15_scores[2, 5]), torch.tensor(math.log(2.0))
    )
    torch.testing.assert_close(
        (logs[2, 4] - logs[2, 5]) - (v15_scores[2, 4] - v15_scores[2, 5]), torch.tensor(math.log(3.0))
    )
    torch.testing.assert_close(
        (logs[2, 6] - logs[2, 7]) - (v15_scores[2, 6] - v15_scores[2, 7]), torch.tensor(math.log(3.0))
    )
    torch.testing.assert_close(
        (logs[2, 7] - logs[2, 5]) - (v15_scores[2, 7] - v15_scores[2, 5]), torch.tensor(0.0), atol=1e-6, rtol=1e-6
    )
    # Frame 3 (combat economy guidance): masked to exact 0.0 -> bit-identical to v15!
    torch.testing.assert_close(logs[3, :8], v15_scores[3, :8], rtol=0, atol=0)
    # Frame 4 (reactor_for_shields): exact +log(3) shift vs v15!
    torch.testing.assert_close(
        (logs[4, 0] - logs[4, 1]) - (v15_scores[4, 0] - v15_scores[4, 1]), torch.tensor(math.log(3.0))
    )
    # Frame 5 (Ion Storm engines==0, spare==0): shields power_down +log(4), O2 power_down untouched (0 delta vs v15)!
    torch.testing.assert_close(
        (logs[5, 0] - logs[5, 2]) - (v15_scores[5, 0] - v15_scores[5, 2]), torch.tensor(math.log(4.0))
    )
    torch.testing.assert_close(
        (logs[5, 1] - logs[5, 2]) - (v15_scores[5, 1] - v15_scores[5, 2]), torch.tensor(0.0), atol=1e-6, rtol=1e-6
    )

    # 2. Exact unit gradients (sech^2(0) == 1.0) on all 5 economy_guidance channels + o2_rescue_kind!
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 0] - logs[2, 2], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 1] - logs[2, 2], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[4, 0] - logs[4, 1], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 3] - logs[2, 5], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 4] - logs[2, 5], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
    )
    torch.testing.assert_close(
        torch.autograd.grad(logs[2, 6] - logs[2, 7], net.economy_guidance.bias, retain_graph=True)[0],
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]),
    )

    # 3. Hard +/- 100 sign-flip immunity across ALL 15 bounded heads!
    saved_state = copy.deepcopy(net.state_dict())
    try:
        log2, log3, log4, log8 = math.log(2), math.log(3), math.log(4), math.log(8)
        all_15_heads = (
            (net.route_distance, log4, 1.0),
            (net.exit_sector_map, log4, 1.0),
            (net.repair_crew, (log8, -log8), 1.0),
            (net.oxygen_response, (log8, -log8, -log8), 1.0),
            (net.crew_survival, (log8, -log8, -log8, log8, -log8, -log8), 1.0),
            (net.atmosphere_safety, (log8, -log8, -log8), 1.0),
            (net.spare_power, (-log8, log4), 1.0),
            (net.waste_guard, (-log8, -log8), 1.0),
            (net.fire_vent, (log4, log4), 1.0),
            (net.medbay_power, (log4, log4), 1.0),
            (net.pre_jump_readiness, -log4, 1.0),
            (net.explore_routing, (log3, log4), (0.5, 1.0)),
            (net.fleet_avoid, -log8, 1.0),
            (net.o2_rescue_kind, log4, 1.0),
            (net.economy_guidance, (log4, -log4, log3, log2, log3), (1.0, 1.0, 0.5, 0.5, 0.5)),
        )
        assert len(all_15_heads) == 15
        for extreme in (-100.0, 100.0):
            with torch.no_grad():
                for head, _, _ in all_15_heads:
                    head.bias.fill_(extreme)
                    head.weight.fill_(extreme * 0.1)
            _, whole = net.read(seen)
            for head, init_b, h_cap in all_15_heads:
                bw = model._bound(head(whole), init_b, h_cap)
                ref = bw.new_tensor(init_b) if isinstance(init_b, tuple) else torch.tensor(init_b)
                lim = bw.new_tensor(h_cap) if isinstance(h_cap, tuple) else torch.tensor(h_cap)
                assert ((bw >= ref - lim - 1e-6) & (bw <= ref + lim + 1e-6)).all()
                assert (torch.sign(bw) == torch.sign(ref)).all()
            # Explore ch0 floor (+0.5986) strictly beats visited forward ceiling (0.25 * (log4 + 1) = +0.5966)!
            exp_bw = model._bound(net.explore_routing(whole), (log3, log4), (0.5, 1.0))
            assert (exp_bw[:, 0] > 0.25 * (log4 + 1.0)).all()
            ext_vals = net.policy_and_values(seen, hidden)
            assert torch.isfinite(ext_vals.log_p[seen.offered]).all()
            assert torch.isfinite(ext_vals.h_loss).all()
    finally:
        net.load_state_dict(saved_state)

    # 4. Permutation invariance of v16 forward scores!
    prng = np.random.default_rng(1616)
    perm_frames = [_permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in frames]
    with torch.no_grad():
        orig_s = net.scores(seen)
        perm_s = net.scores(model.see(perm_frames, schema))
    prng = np.random.default_rng(1616)
    for row_idx, f in enumerate(frames):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_s[row_idx, : len(c_perm)], orig_s[row_idx, c_perm], atol=1e-5, rtol=1e-5)

    # 5. v16 checkpoint save/restore, v14/v15 bit-identical restore, and tamper rejections!
    v16_ckpt = model.checkpoint(net)
    assert v16_ckpt["version"] == model.SURVIVAL_ECONOMY_VERSION == 16
    assert v16_ckpt["survival_economy"] is True and v16_ckpt["fleet_safe_routing"] is True
    r16 = model.restore(v16_ckpt, schema, priors=bundle)
    assert torch.equal(r16.scores(seen), net.scores(seen))
    assert torch.equal(r16.expect(seen), net.expect(seen))
    assert torch.equal(r16.grade(seen, hidden), net.grade(seen, hidden))
    assert torch.equal(model.restore(v15_ckpt, schema, priors=bundle).scores(seen), v15_scores)
    assert torch.equal(model.restore(v14_ckpt, schema, priors=bundle).scores(seen), v14_scores)
    for bad in (
        v15_ckpt | {"survival_economy": True},
        v15_ckpt | {"version": 16},
        v16_ckpt | {"version": 15},
        v16_ckpt | {"survival_economy": False},
        v16_ckpt | {"survival_economy": 1},
        {k: v for k, v in v16_ckpt.items() if k != "survival_economy"},
        {k: v for k, v in v16_ckpt.items() if k != "fleet_safe_routing"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(v16_ckpt | {"state_dict": v15_ckpt["state_dict"]}, schema, priors=bundle)
    # Nonfinite v16 parameter rejection in restore()!
    bad_nan_sd = {k: v.clone() for k, v in v16_ckpt["state_dict"].items()}
    bad_nan_sd["v_combat_o2_b.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite restored parameter"):
        model.restore(v16_ckpt | {"state_dict": bad_nan_sd}, schema, priors=bundle)


def _loot_wait_obs(*, map_open=False, choosing_sector=False, fleet=False, burning=False):
    obs = visible.mask(situated(enemy=ship(name="Box", crew=[])))
    obs["enemy"]["destroyed"] = True
    obs["enemy"]["hostile"] = True
    obs["player"]["jumping"] = False
    obs["player"]["intruder_alert"] = False
    obs["player"]["hull"] = 20
    obs["player"]["oxygen"] = 100
    base_sys = obs["player"]["systems"][0]
    obs["player"]["systems"].append(
        dict(base_sys, id=OXYGEN, name="oxygen", room=1, health=1, max_health=1, power=1, effective_power=1)
    )
    for member in obs["player"]["crew"]:
        member.update(ship=0, controllable=True, drone=False, health_bar=30)
    for room in obs["player"]["rooms"]:
        room.update(visible=True, fires=0)
    obs["hazards"] = {
        "nebula": False,
        "storm": False,
        "sun_level": False,
        "pulsar_level": False,
        "pds": False,
        "asteroids": False,
    }
    obs["projectiles"] = []
    obs["event"] = None
    obs["can"]["choose"] = False
    obs["limits"] = {"requests": 100, "beacon": 50000, "run": 600000}
    obs["loops"] = dict.fromkeys(visible.SOUND_LOOPS, False)
    obs["loops"]["burning"] = burning
    obs["map"].update(open=map_open, choosing_sector=choosing_sector)
    if map_open and not choosing_sector:
        obs["map"]["here"] = 0
        obs["map"]["locations"] = [
            {
                "id": 0,
                "x": 100,
                "y": 100,
                "links": [1, 2],
                "visited": True,
                "exit": False,
                "nebula": False,
                "fleet": fleet,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
            },
            {
                "id": 1,
                "x": 200,
                "y": 100,
                "links": [0],
                "visited": False,
                "exit": False,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
            },
            {
                "id": 2,
                "x": 200,
                "y": 200,
                "links": [0],
                "visited": False,
                "exit": True,
                "nebula": False,
                "fleet": False,
                "boss": False,
                "store": False,
                "distress": False,
                "quest": False,
            },
        ]
    elif map_open and choosing_sector:
        obs["map"]["here"] = None
        obs["map"]["locations"] = None
        obs["map"]["current_sector"] = 0
        obs["map"]["sectors"] = [
            {"id": 0, "level": 0, "kind": 0, "type": None, "links": [1, 2], "visited": True},
            {"id": 1, "level": 1, "kind": 0, "type": None, "links": [], "visited": False},
            {"id": 2, "level": 1, "kind": 0, "type": None, "links": [], "visited": False},
        ]
    else:
        obs["map"]["here"] = None
        obs["map"]["locations"] = None
    return obs


def _set_frame_field(frame, schema, kind, field, *, value=None, state=layout.KNOWN, row_index=0):
    kind_id = schema.kind(kind)
    rows = np.flatnonzero(frame.kinds == kind_id)
    row = int(rows[row_index])
    slot = schema.fields[kind_id].index(field)
    values = frame.values.copy()
    states = frame.states.copy()
    states[row, slot] = state
    if value is not None:
        values[row, slot] = value
    return replace(frame, values=values, states=states)


def test_v17_loot_wait_frame_flags_all_conditions_and_fail_closed(atmosphere):
    bundle, schema, *_ = atmosphere
    base_offers = [{"type": "open_map"}, {"type": "advance_short"}]

    def enc(obs, offers=base_offers, *, history=None):
        return encode.encode_decision(
            obs, offers, bundle, history=history, schema=schema, directional_airlocks=True
        ).frame

    def flags_for(obs, offers=base_offers, *, history=None):
        return loot_wait_frame_flags([enc(obs, offers, history=history)], schema)[0].tolist()

    # Baseline valid map-closed frame -> [1.0, 0.0].
    base = _loot_wait_obs()
    assert flags_for(base) == [1.0, 0.0]

    # 1. Destroyed hostile enemy checks + missing / duplicate ship checks.
    for mut in (
        lambda o: o.update(enemy=None),
        lambda o: o["enemy"].update(destroyed=False),
        lambda o: o["enemy"].update(destroyed=None),
        lambda o: o["enemy"].update(hostile=False),
        lambda o: o["enemy"].update(hostile=None),
    ):
        o = copy.deepcopy(base)
        mut(o)
        assert flags_for(o) == [0.0, 0.0]

    # 2. Player not jumping / no intruder alert.
    for key in ("jumping", "intruder_alert"):
        for val in (True, None):
            o = copy.deepcopy(base)
            o["player"][key] = val
            assert flags_for(o) == [0.0, 0.0]

    # 3. No active damaging hazards (nebula and storm are allowed!).
    o_ns = copy.deepcopy(base)
    o_ns["hazards"].update(nebula=True, storm=True)
    assert flags_for(o_ns) == [1.0, 0.0]
    for hkey in ("sun_level", "asteroids", "pulsar_level", "pds"):
        for val in (True, None):
            o = copy.deepcopy(base)
            o["hazards"][hkey] = val
            assert flags_for(o) == [0.0, 0.0]

    # 4. Hull >= 5 and ship oxygen >= 35.0 boundaries + UNKNOWN.
    for hull, want in ((4, 0.0), (5, 1.0), (None, 0.0)):
        o = copy.deepcopy(base)
        o["player"]["hull"] = hull
        assert flags_for(o) == [want, 0.0]
    for o2_val, want in ((34.9, 0.0), (35.0, 1.0), (None, 0.0)):
        o = copy.deepcopy(base)
        o["player"]["oxygen"] = o2_val
        assert flags_for(o) == [want, 0.0]

    # 5. Unique O2 system intact & powered + systems completeness.
    for mut in (
        lambda o: o["player"].update(systems=[s for s in o["player"]["systems"] if s["id"] != OXYGEN]),
        lambda o: o["player"]["systems"][-1].update(health=0),
        lambda o: o["player"]["systems"][-1].update(health=None),
        lambda o: o["player"]["systems"][-1].update(effective_power=0),
        lambda o: o["player"]["systems"][-1].update(effective_power=None),
    ):
        o = copy.deepcopy(base)
        mut(o)
        assert flags_for(o) == [0.0, 0.0]
    f_base = enc(base)
    assert loot_wait_frame_flags(
        [_set_frame_field(f_base, schema, "player_ship", "systems", state=layout.UNKNOWN)], schema
    )[0].tolist() == [0.0, 0.0]
    assert loot_wait_frame_flags([_set_frame_field(f_base, schema, "player_ship", "systems", value=99.0)], schema)[
        0
    ].tolist() == [0.0, 0.0]

    # 6. Own controllable non-drone crew healthy (hb > 10, roster complete, >=1 own human).
    for hb, want in ((10, 0.0), (11, 1.0), (None, 0.0)):
        o = copy.deepcopy(base)
        o["player"]["crew"][0]["health_bar"] = hb
        assert flags_for(o) == [want, 0.0]
    # Drone with low health_bar is ignored when at least 1 healthy own human exists.
    o_drone = copy.deepcopy(base)
    o_drone["player"]["crew"][1].update(drone=True, health_bar=5)
    assert flags_for(o_drone) == [1.0, 0.0]
    # Zero own controllable non-drone crew (empty, all drones, all mind-controlled, or all aboard enemy) -> [0, 0].
    for mut in (
        lambda o: o["player"].update(crew=[]),
        lambda o: [c.update(drone=True) for c in o["player"]["crew"]],
        lambda o: [c.update(controllable=False) for c in o["player"]["crew"]],
        lambda o: [c.update(ship=1) for c in o["player"]["crew"]],
        lambda o: o["player"]["crew"][1].update(ship=None),
        lambda o: o["player"]["crew"][1].update(controllable=None),
        lambda o: o["player"]["crew"][1].update(drone=None),
    ):
        o = copy.deepcopy(base)
        mut(o)
        assert flags_for(o) == [0.0, 0.0]
    assert loot_wait_frame_flags(
        [_set_frame_field(f_base, schema, "player_ship", "crew", state=layout.UNKNOWN)], schema
    )[0].tolist() == [0.0, 0.0]
    assert loot_wait_frame_flags([_set_frame_field(f_base, schema, "player_ship", "crew", value=99.0)], schema)[
        0
    ].tolist() == [0.0, 0.0]

    # 7. No visible fire in visible player rooms (dark room allowed; unknown visible or rooms count fails closed).
    o_dark = copy.deepcopy(base)
    o_dark["player"]["rooms"][1].update(visible=False, fires=None, oxygen=None, breaches=None)
    assert flags_for(o_dark) == [1.0, 0.0]
    for mut in (
        lambda o: o["player"]["rooms"][0].update(fires=1),
        lambda o: o["player"]["rooms"][0].update(fires=None),
        lambda o: o["player"]["rooms"][0].update(visible=None),
    ):
        o = copy.deepcopy(base)
        mut(o)
        assert flags_for(o) == [0.0, 0.0]
    assert loot_wait_frame_flags(
        [_set_frame_field(f_base, schema, "player_ship", "rooms", state=layout.UNKNOWN)], schema
    )[0].tolist() == [0.0, 0.0]

    # 8. No in-flight enemy or unknown-owner projectiles (player owner=0 allowed).
    o_p0 = copy.deepcopy(base)
    o_p0["projectiles"] = [{"position": {"x": 10, "y": 20}, "owner": 0, "space": 1, "type": 1}]
    assert flags_for(o_p0) == [1.0, 0.0]
    for owner in (1, -1, None):
        o = copy.deepcopy(base)
        o["projectiles"] = [{"position": {"x": 10, "y": 20}, "owner": owner, "space": 0, "type": 1}]
        assert flags_for(o) == [0.0, 0.0]
    assert loot_wait_frame_flags(
        [_set_frame_field(f_base, schema, layout.GLOBAL, "projectiles", state=layout.UNKNOWN)], schema
    )[0].tolist() == [0.0, 0.0]

    # 9. No pending event choice (option rows, dialog.options unknown, global.can.choose).
    o_ev = copy.deepcopy(base)
    o_ev["event"] = {
        "text": None,
        "options": [
            {
                "index": 0,
                "text": None,
                "enabled": True,
                "kind": 0,
                "rewards": dict.fromkeys(visible.REWARDS),
            }
        ],
    }
    assert flags_for(o_ev) == [0.0, 0.0]
    o_ev_unk = copy.deepcopy(base)
    o_ev_unk["event"] = {"text": None, "options": None}
    assert flags_for(o_ev_unk) == [0.0, 0.0]
    o_can = copy.deepcopy(base)
    o_can["can"]["choose"] = True
    assert flags_for(o_can) == [0.0, 0.0]
    o_can_unk = copy.deepcopy(base)
    o_can_unk["can"]["choose"] = None
    assert flags_for(o_can_unk) == [0.0, 0.0]

    # 10. Pause-request (>10) & beacon-time (>3600) headroom boundaries + UNKNOWN.
    for reqs, want in ((10, 0.0), (11, 1.0), (None, 0.0)):
        o = copy.deepcopy(base)
        o["limits"]["requests"] = reqs
        assert flags_for(o) == [want, 0.0]
    for bcn, want in ((3600, 0.0), (3601, 1.0), (None, 0.0)):
        o = copy.deepcopy(base)
        o["limits"]["beacon"] = bcn
        assert flags_for(o) == [want, 0.0]
    o_nlim = copy.deepcopy(base)
    o_nlim["limits"] = None
    assert flags_for(o_nlim) == [0.0, 0.0]

    # 11. Map / Fleet visibility contract:
    # 11a. Map closed with remembered fleet=True beacons in history STILL passes [1.0, 0.0]!
    open_fleet = _loot_wait_obs(map_open=True, choosing_sector=False, fleet=True)
    hist_after_fleet = encode.encode_decision(
        open_fleet, [{"type": "close_windows"}], bundle, schema=schema, directional_airlocks=True
    ).history
    assert flags_for(base, history=hist_after_fleet) == [1.0, 0.0]
    # 11b. Sector map open passes [1.0, 1.0] without inspecting beacon fleet!
    sec_open = _loot_wait_obs(map_open=True, choosing_sector=True)
    assert flags_for(sec_open, [{"type": "next_sector", "sector": 1}, {"type": "close_windows"}]) == [1.0, 1.0]
    # 11c. Live beacon map open: fleet=False -> [1.0, 1.0]; fleet=True or None -> [0.0, 0.0].
    bcn_open = _loot_wait_obs(map_open=True, choosing_sector=False, fleet=False)
    bcn_offers = [{"type": "jump", "beacon": 1}, {"type": "close_windows"}]
    assert flags_for(bcn_open, bcn_offers) == [1.0, 1.0]
    assert flags_for(open_fleet, bcn_offers) == [0.0, 0.0]
    bcn_fleet_unk = _loot_wait_obs(map_open=True, choosing_sector=False, fleet=None)
    assert flags_for(bcn_fleet_unk, bcn_offers) == [0.0, 0.0]
    # Remembered beacons while map open (locations=None with prior chart) -> fail closed [0.0, 0.0]!
    hist_live = encode.encode_decision(bcn_open, bcn_offers, bundle, schema=schema, directional_airlocks=True).history
    bcn_rem = copy.deepcopy(bcn_open)
    bcn_rem["map"]["locations"] = None
    bcn_rem["map"]["here"] = None
    assert flags_for(bcn_rem, [{"type": "close_windows"}], history=hist_live) == [0.0, 0.0]
    # Missing here_id / missing current beacon / unknown map flags -> [0.0, 0.0].
    for mut in (
        lambda o: o["map"].update(here=None),
        lambda o: o["map"].update(here=99),
        lambda o: o["map"].update(open=None),
        lambda o: o["map"].update(choosing_sector=None),
    ):
        o = copy.deepcopy(bcn_open)
        mut(o)
        assert flags_for(o, [{"type": "close_windows"}]) == [0.0, 0.0]
    # Duplicate current beacon id on open beacon map fails closed.
    f_bcn = enc(bcn_open, bcn_offers)
    f_dup_bcn = _set_frame_field(f_bcn, schema, "beacon", "id", value=0.0, row_index=1)
    assert loot_wait_frame_flags([f_dup_bcn], schema)[0].tolist() == [0.0, 0.0]

    # Record permutation invariance!
    prng = np.random.default_rng(1717)
    for f_orig, want in ((f_base, [1.0, 0.0]), (f_bcn, [1.0, 1.0])):
        fp = _permute_frame(f_orig, prng.permutation(len(f_orig.kinds)), prng.permutation(len(f_orig.acts)))
        assert loot_wait_frame_flags([fp], schema)[0].tolist() == want


def _survival_net(bundle, schema):
    net16 = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net16.add_room_links,
        net16.add_route_distance,
        net16.add_repair_crew,
        net16.add_center_rooms,
        net16.add_oxygen_response,
        net16.add_split_critic,
        net16.add_crew_survival,
        net16.add_atmosphere_safety,
    ):
        fn()
    net16.add_bounded_safety(priors=bundle)
    net16.add_combat_readiness()
    net16.add_tactical_routing()
    net16.add_fleet_safe_routing()
    net16.add_survival_economy()
    return net16


def test_v17_loot_wait_policy_shift_burning_within_kind_noop_and_invariance(atmosphere):
    bundle, schema, *_ = atmosphere

    def enc(obs, offers):
        return encode.encode_decision(obs, offers, bundle, schema=schema, directional_airlocks=True).frame

    offers_closed = [
        {"type": "open_map"},
        {"type": "open_sector_map"},
        {"type": "advance_short"},
        {"type": "advance_event"},
    ]
    offers_bcn = [
        {"type": "jump", "beacon": 1},
        {"type": "jump", "beacon": 2},
        {"type": "open_sector_map"},
        {"type": "close_windows"},
    ]
    offers_sec = [
        {"type": "next_sector", "sector": 1},
        {"type": "next_sector", "sector": 2},
        {"type": "close_windows"},
    ]
    # 0: map closed active; 1: beacon map open active; 2: sector map open active
    f0 = enc(_loot_wait_obs(map_open=False, burning=False), offers_closed)
    f1 = enc(_loot_wait_obs(map_open=True, choosing_sector=False, fleet=False, burning=False), offers_bcn)
    f2 = enc(_loot_wait_obs(map_open=True, choosing_sector=True, burning=False), offers_sec)
    # 3: burning=True (dark-room fire!); 4: burning=None; 5: loops=None; 6: duplicate burning loop rows
    f3 = enc(_loot_wait_obs(map_open=False, burning=True), offers_closed)
    f4 = enc(_loot_wait_obs(map_open=False, burning=None), offers_closed)
    o_nolp = _loot_wait_obs(map_open=False, burning=False)
    o_nolp["loops"] = None
    f5 = enc(o_nolp, offers_closed)
    ls_kind = schema.kind("loop_state")
    ls_rows = np.flatnonzero(f0.kinds == ls_kind)
    burn_id = int(bundle.lookup("sound", "burning"))
    burn_row = next(int(r) for r in ls_rows if int(f0.names[r]) == burn_id)
    # Duplicate burning row with active=1 alongside active=0 -> must fail closed!
    dup_vals = f0.values[burn_row : burn_row + 1].copy()
    dup_vals[0, 0] = 1.0
    f6 = replace(
        f0,
        kinds=np.concatenate([f0.kinds, f0.kinds[burn_row : burn_row + 1]]),
        names=np.concatenate([f0.names, f0.names[burn_row : burn_row + 1]]),
        owners=np.concatenate([f0.owners, f0.owners[burn_row : burn_row + 1]]),
        values=np.concatenate([f0.values, dup_vals]),
        states=np.concatenate([f0.states, f0.states[burn_row : burn_row + 1]]),
    )
    # 7: all-target no-op; 8: zero-target no-op; 9: enemy projectile; 10: non-matching (no enemy)
    f7 = enc(_loot_wait_obs(map_open=False, burning=False), [{"type": "open_map"}, {"type": "open_sector_map"}])
    f8 = enc(_loot_wait_obs(map_open=False, burning=False), [{"type": "advance_short"}, {"type": "advance_event"}])
    o_ep = _loot_wait_obs(map_open=False, burning=False)
    o_ep["projectiles"] = [{"position": {"x": 5, "y": 5}, "owner": 1, "space": 0, "type": 1}]
    f9 = enc(o_ep, offers_closed)
    o_ne = _loot_wait_obs(map_open=False, burning=False)
    o_ne["enemy"] = None
    f10 = enc(o_ne, offers_closed)

    frames = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]
    seen = model.see(frames, schema)
    assert seen.loot_wait_flags.shape == (len(frames), 2)
    assert seen.loot_wait_flags.dtype == torch.float32
    # Seen.join parity
    joined = model.Seen.join([model.see(frames[:5], schema), model.see(frames[5:], schema)])
    assert torch.equal(seen.loot_wait_flags, joined.loot_wait_flags)

    ppo.pin()
    torch.manual_seed(202617)
    net16 = _survival_net(bundle, schema)

    net17 = copy.deepcopy(net16)
    rng_before = torch.random.get_rng_state()
    net17.add_loot_wait()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert [n for n, _ in net16.named_parameters()] == [n for n, _ in net17.named_parameters()]
    assert sum(p.numel() for p in net16.parameters()) == sum(p.numel() for p in net17.parameters())
    for k, v in net16.state_dict().items():
        assert torch.equal(v, net17.state_dict()[k])

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    hidden = model.PackedHidden(packed, schema).materialize()
    with torch.no_grad():
        pv16 = net16.policy_and_values(seen, hidden)
        pv17 = net17.policy_and_values(seen, hidden)
        s17_packed = net17.scores(model.PackedSeen(packed, schema).materialize())
        s17_neg = net17(seen, replace(hidden, values=-hidden.values))[0]
    assert torch.equal(pv17.log_p, s17_packed)
    assert torch.equal(pv17.log_p, s17_neg)
    assert torch.equal(pv17.expected, pv16.expected)
    assert torch.equal(pv17.graded, pv16.graded)

    # Active frames 0, 1, 2: exact match to independent -log(32) formula (<= 1e-6) + within-kind ratio preserved!
    delta = -math.log(32.0)
    assert delta == model.LOOT_WAIT_SHIFT
    for row_idx, target_mask in (
        (0, [True, True, False, False]),
        (1, [True, True, True, False]),
        (2, [True, True, False]),
    ):
        n_c = len(target_mask)
        base_lp = pv16.log_p[row_idx, :n_c]
        got_lp = pv17.log_p[row_idx, :n_c]
        shift = torch.tensor([delta if m else 0.0 for m in target_mask], dtype=base_lp.dtype)
        ref_lp = torch.log_softmax(base_lp + shift, dim=0)
        assert float((got_lp - ref_lp).abs().max().item()) <= 1e-6
        assert float((got_lp.exp() - ref_lp.exp()).abs().max().item()) <= 1e-6
    # Within-kind ratios for jump (frame 1, cands 0 vs 1) and next_sector (frame 2, cands 0 vs 1) are preserved!
    torch.testing.assert_close(
        pv17.log_p[1, 0] - pv17.log_p[1, 1], pv16.log_p[1, 0] - pv16.log_p[1, 1], atol=1e-6, rtol=0
    )
    torch.testing.assert_close(
        pv17.log_p[2, 0] - pv17.log_p[2, 1], pv16.log_p[2, 0] - pv16.log_p[2, 1], atol=1e-6, rtol=0
    )

    # Inactive / fail-closed / degenerate no-op frames 3..10: EXACT 0.0 diff vs v16!
    for row_idx in range(3, len(frames)):
        offered = seen.offered[row_idx]
        assert float((pv17.log_p[row_idx, offered] - pv16.log_p[row_idx, offered]).abs().max().item()) == 0.0
        assert float((pv17.h_total[row_idx] - pv16.h_total[row_idx]).abs().item()) == 0.0

    # Permutation invariance of v17 forward scores across all frames!
    prng = np.random.default_rng(17017)
    perm_frames = [_permute_frame(f, prng.permutation(len(f.kinds)), prng.permutation(len(f.acts))) for f in frames]
    with torch.no_grad():
        perm_s = net17.scores(model.see(perm_frames, schema))
    prng = np.random.default_rng(17017)
    for row_idx, f in enumerate(frames):
        _ = prng.permutation(len(f.kinds))
        c_perm = prng.permutation(len(f.acts))
        torch.testing.assert_close(perm_s[row_idx, : len(c_perm)], pv17.log_p[row_idx, c_perm], atol=1e-5, rtol=1e-5)


def test_v19_forward_progress_matches_isolated_explore_change_and_gradients(survival_map):
    bundle, schema, map_frame = survival_map
    frames = [
        map_frame(**options)[0]
        for options in (
            {},
            {"fleet_flags": (False, False, False, True, False)},  # Forward is outside the Explore targets.
            {"combat": True},
            {"fuel": 3},
            {"fx": -200},
            {"here": 4},
        )
    ]
    seen = model.see(frames, schema)
    base = _survival_net(bundle, schema)
    assert base.state_combat_mask(seen).tolist() == [False, False, True, False, False, False]
    # Reproduce the probe on v16 by replacing only the positive progress in the three Explore rows.
    progress = seen.survival_exit_jump_progress.clone()
    assert progress[:3].tolist() == [[-1.0, 0.0, 0.25, 0.0]] * 3
    progress[:3, 2] = 1.0
    assert torch.equal(progress, seen.fleet_safe_exit_jump_progress)
    reference = replace(seen, survival_exit_jump_progress=progress)
    net = copy.deepcopy(base)
    rng = torch.random.get_rng_state()
    net.add_forward_progress()
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(net.state_dict(), base.state_dict(), rtol=0, atol=0)
    assert net.explore_routing.bias.tolist() == pytest.approx([math.log(3), math.log(4)])
    old = base.scores(seen)
    scores = net.scores(seen)
    assert torch.equal(scores[2:], old[2:])  # Combat, Rush (fuel or fleet), and exit.
    delta = scores[:2] - old[:2]
    torch.testing.assert_close(delta - delta[:, 3:], torch.tensor([[0, 0, 0.75 * math.log(4), 0]] * 2))
    assert torch.equal(scores, base.scores(reference))
    assert torch.equal(net.expect(seen), base.expect(seen))

    # Move both heads away from their initial centers. Compare the actual training distribution and derivatives.
    for n in (net, base):
        with torch.no_grad():
            n.route_distance.bias.add_(0.4)
            n.explore_routing.bias.sub_(0.25)
    actual = net.policy_and_values(seen, None)
    expected = base.policy_and_values(reference, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(actual.log_p, net.scores(seen))
    assert torch.equal(actual.log_p[2:], base.scores(seen)[2:])
    for n, values in ((net, actual), (base, expected)):
        (values.log_p[:, 2] + 0.005 * values.h_loss).sum().backward()
        assert n.route_distance.bias.grad.abs().sum() > 0
        assert n.explore_routing.bias.grad.abs().sum() > 0
    for a, b in zip(net.parameters(), base.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_v19_forward_progress_checkpoint_is_exclusive_and_strict(survival_map):
    bundle, schema, map_frame = survival_map
    seen = model.see([map_frame()[0]], schema)
    base = _survival_net(bundle, schema)
    net = copy.deepcopy(base)
    net.add_forward_progress()
    saved = model.checkpoint(net)
    assert saved["version"] == 19 and saved["forward_progress"] is True
    assert torch.equal(model.restore(saved, schema, priors=bundle).scores(seen), net.scores(seen))
    for add in (net.add_forward_progress, net.add_loot_wait, net.add_action_score):
        with pytest.raises(ValueError):
            add()
    for version, extras in (
        (16, ()),
        (17, ("loot_wait",)),
        (18, ("action_score",)),
        (18, ("loot_wait", "action_score")),
    ):
        legacy = copy.deepcopy(base)
        for extra in extras:
            getattr(legacy, f"add_{extra}")()
        payload = model.checkpoint(legacy)
        assert payload["version"] == version and "forward_progress" not in payload
        assert torch.equal(model.restore(payload, schema, priors=bundle).scores(seen), legacy.scores(seen))
        if extras:
            with pytest.raises(ValueError):
                legacy.add_forward_progress()
        for flag in (True, False):
            with pytest.raises(ValueError):
                model.restore(payload | {"forward_progress": flag}, schema, priors=bundle)
    for bad in (
        saved | {"forward_progress": 1},
        saved | {"forward_progress": False},
        saved | {"loot_wait": True},
        saved | {"action_score": True, "score_bound": 2.5},
        saved | {"score_bound": 2.5},
        saved | {"version": 16},
        *({k: v for k, v in saved.items() if k != missing} for missing in ("forward_progress", "survival_economy")),
    ):
        with pytest.raises(ValueError):
            model.restore(bad, schema, priors=bundle)
