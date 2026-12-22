"""Offline contract tests, using only synthetic assets and the public mask."""

import builtins
import io
from copy import deepcopy
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch
from ftlenv import advance, candidates, visible
from test_priors import objects

from learn import encode, layout, model, ppo, priors
from tests.test_visible import (
    IN_REACH,
    OTHER_HEALTH,
    OUT_OF_REACH,
    SAME_PICTURE,
    _at,
    _drawn_state,
    _under,
    crew,
    door,
    ship,
    situated,
    with_doors,
)


@pytest.fixture(autouse=True)
def no_assets(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    roots = (root, root.parents[2]) if root.parent.name == "lanes" else (root,)
    forbidden = [r / k for r in roots for k in ("data", "game")]

    def guard(original):
        def opened(file, *args, **kwargs):
            if not isinstance(file, int) and any(Path(file).resolve().is_relative_to(p) for p in forbidden):
                raise AssertionError("opened project assets")
            return original(file, *args, **kwargs)

        return opened

    for module in (io, builtins):
        monkeypatch.setattr(module, "open", guard(module.open))


@cache
def bundle():
    tables = objects()
    obs = visible.mask(situated())
    player = obs["player"]
    for source, names in {
        "player_ships": [player["name"]],
        "systems": [*(s["name"] for s in player["systems"]), "doors"],
        "enemy_ships": ["Box"],
        "crew": [p["species"] for p in player["crew"]],
        "weapons": [b["name"] for b in obs["equipment"] if b["holds"] == "weapon"],
        "augments": [b["name"] for b in obs["equipment"] if b["holds"] == "augment"],
        "items": ["fuel", "missiles", "drones"],
    }.items():
        tables[source].update({n: {} for n in names})
    tables["sectors"]["sectors"].update({s["type"]: {} for s in situated()["map"]["sectors"] if s.get("type")})
    return priors.build_from_objects(tables, sounds=priors.sound_labels(), capacity=256)


def encoded(obs, offers=None, **kwargs):
    return encode.encode_decision(obs, [{"kind": "advance_short"}] if offers is None else offers, bundle(), **kwargs)


def rows(f, kind):
    return np.flatnonzero(f.kinds == encode.schema(bundle()).kind(kind))


def cell(f, kind, key, i=0):
    spec = encode.schema(bundle())
    r = rows(f, kind)[i]
    s = spec.fields[spec.kind(kind)].index(key)
    return (f.values[r, s], f.states[r, s])


def rich():
    raw = with_doors(enemy=ship(name="Box", hostile=True, crew=[crew(0, 1, 0)], systems=[]))
    obs = visible.mask(raw)
    # This synthetic encoding fixture exercises both disjoint navigation tables.
    screens = deepcopy(raw)
    screens["input"]["clicks"] = "map"
    screens["map"].update(open=True, buttons={k: {"active": False} for k in ("next_sector", "wait", "distress")})
    obs["map"]["locations"] = visible.mask(screens)["map"]["locations"]
    obs["map"]["here"] = screens["map"]["here"]
    screens["map"]["choosing_sector"] = True
    obs["map"]["sectors"] = visible.mask(screens)["map"]["sectors"]
    obs["enemy"]["crew"] = [{**{k: crew(0, 1, 0)[k] for k in visible.OTHER_CREW}, "stun": None}]
    p = obs["player"]
    p["boarders"] = deepcopy(obs["enemy"]["crew"])
    p["crew"][1].update(ship=1, room=0)
    p["crew"][0]["name"] = "凪"
    p["crew"][0]["ability"] = {"ready": True, "charge": 1, "need": 2}
    p["crew"][1]["ability"] = None
    p["weapons"][0].update(slot=4, charge=10, max_charge=10, charge_level=1, charge_levels=1, powered=True)
    p["weapons"].append(dict(p["weapons"][0], slot=8))
    p["systems"][0].update(power=1, bonus_power=2, battery_power=3)
    p["drones"] = [dict.fromkeys((*visible.OWN_DRONE, "rebuilding")) | {"slot": i, "name": "Pebble"} for i in (3, 9)]
    obs["crew_screen"] = {
        "open": True,
        "locked": True,
        "rows": [{"name": "a", "species": "Wisp", "row": i, "crew": None} for i in range(9)],
    }
    obs["crew_message"] = "é"
    obs["shop"] = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 2,
        "sell": [{"box": 0, "price": 10}, {"box": 5, "price": None}],
        "items": [
            {
                "id": 70,
                "kind": "drone",
                "page": 0,
                "name": None,
                "system": None,
                "price": None,
                "free": None,
                "left": 0,
                "available": False,
            }
        ],
    }
    obs["event"] = {
        "text": "Look up",
        "options": [
            {
                "index": 3,
                "text": "Look up",
                "enabled": True,
                "kind": 0,
                "rewards": dict.fromkeys(visible.REWARDS)
                | {"scrap": 1, "weapon": "Pebble", "drone": "Pebble", "augment": "Ribbon"},
            }
        ],
    }
    obs.update(
        cloak={"lit": True, "on": True, "fill": 3},
        battery={"lit": False, "on": False, "fill": 2},
        mind={"armed": 1, "lit": True, "fill": 4, "room": 0, "ship": 1, "player_rooms": [], "enemy_rooms": [0]},
        hacking={
            "armed": 1,
            "launched": True,
            "pulse": False,
            "lit": True,
            "fill": 2,
            "room": 0,
            "drone": {"space": 1, "position": {"x": 12, "y": 13}, "attached": True},
        },
        teleporter={"armed": 1, "send": True, "recall": False, "cooldown": 3, "room": 0, "mode": 1},
        leave_crew={"yes": True, "no": False},
    )
    label = next(iter(visible.SOUND_CLASSES))
    obs.update(
        sounds=[{"class": label, "what": "played", "frame": i} for i in [3, 3, 17]],
        loops={k: (True, False, None)[i % 3] for i, k in enumerate(visible.SOUND_LOOPS)},
        music="quiet",
    )
    return obs


def test_mask_and_rich_fields():
    basic = encoded(visible.mask(situated())).frame
    assert cell(basic, "global", "sounds_known") == (0, layout.UNKNOWN)
    assert cell(basic, "crew", "ability") == (0, layout.KNOWN)
    assert cell(basic, "crew", "ability.need") == (0, layout.NOT_APPLICABLE)
    obs = rich()
    result = encoded(obs)
    f = result.frame
    assert encode.schema(bundle()).kinds[: 1 + len(visible.TABLES)] == (layout.GLOBAL, *visible.TABLES)
    assert np.all(f.owners < np.arange(len(f.owners)))
    for kind, key, value in [
        ("player_room", "side", 0),
        ("enemy_room", "side", 1),
        ("player_room", "burning", 0),
        ("global", "music", 1),
        ("crew_screen", "open", 1),
        ("crew_screen", "locked", 1),
        ("crew_screen", "rows", 9),
        ("box", "name", 1),
        ("crew", "ability.ready", 1),
        ("crew", "name", 3),
        ("global", "crew_message", 2),
        ("mind_room", "side", 1),
        ("hacking_panel", "drone.position.y", 13),
        ("teleporter_panel", "mode", 1),
        ("cloak_panel", "fill", 3),
        ("battery_panel", "on", 0),
        ("leave_crew_panel", "yes", 1),
        ("option", "rewards.scrap", 1),
        ("sound_event", "count", 3),
        ("sound_event", "first_frame", 3),
        ("sound_event", "last_frame", 17),
        ("tactical_summary", "ready_laser_shots", 6),
        ("tactical_summary", "enemy_shield_margin", 0),
    ]:
        assert cell(f, kind, key) == (value, layout.KNOWN)
    assert cell(f, "box", "name", 1) == (0, layout.NOT_APPLICABLE)
    assert cell(f, "crew", "ability", 1) == (0, layout.UNKNOWN)
    assert cell(f, "store_item", "price") == cell(f, "store_item", "affordable") == (0, layout.UNKNOWN)
    assert len(rows(f, "anon_crew")) == 2
    assert len(rows(f, "link")) == sum(len(p["links"]) for k in ("locations", "sectors") for p in obs["map"][k])
    assert len(rows(f, "identity")) == 3
    for i, r in enumerate(rows(f, "loop_state")):
        label = sorted(visible.SOUND_LOOPS)[i]
        assert f.names[r] == bundle().lookup("sound", label)
        active = obs["loops"][label]
        assert cell(f, "loop_state", "active", i) == (
            (0, layout.UNKNOWN) if active is None else (int(active), layout.KNOWN)
        )
    for owner, text in [(0, "é"), (result.index.resolve("crew", 0), "凪")]:
        data = rows(f, "text_byte")
        assert bytes(round(float(f.values[r, 2]) * 255) for r in data if f.owners[r] == owner) == text.encode()
    assert f.owners[result.index.resolve("crew", 1)] == result.index.resolve("enemy_room", 0)
    assert f.names[result.index.resolve("weapon", 4)] == f.names[result.index.resolve("weapon", 8)]


def test_empty_and_unknown():
    obs = rich()
    for value, state in (([], layout.KNOWN), (None, layout.UNKNOWN)):
        for side in ("player", "enemy"):
            obs[side]["drones"] = value
        obs["player"]["doors"] = value
        f = encoded(obs).frame
        for kind, key in (("enemy_ship", "drones"), ("player_ship", "drones"), ("player_ship", "doors")):
            assert cell(f, kind, key) == (0, state)


def test_non_decisions():
    h = encode.initial_history()
    assert encoded({"version": 24, "started": False}, [], history=h) == encode.NonDecision("not_started", 24, h)
    for reason in ("gameover", "victory"):
        obs = rich()
        obs[reason] = True
        result = encoded(obs, [])
        assert result.reason == reason and result.history.cs == 1000
        obs["player"]["bad"] = 1
        with pytest.raises(encode.EncodeFault):
            encoded(obs, [])


def test_unknown_root():
    with pytest.raises(encode.EncodeFault, match="unexpected"):
        encoded(visible.mask(situated()) | {"unexpected": None})


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("version", 20),
        ("version", 22),
        ("player.scrap", float("nan")),
        ("time", float("inf")),
        ("player.hull", 2**24 + 1),
        ("player.hull", True),
        ("player.crew.0.skills", []),
        ("player.crew.0.skills", [1] * 5),
        ("event.options.0.text", "unissued"),
        ("event.text", "unissued"),
        ("crew_message", "\ud800"),
        ("sounds.0.class", "unissued"),
        ("sounds.0.what", "unheard"),
        ("sounds.0.frame", -1),
        ("sounds.0.frame", False),
        ("loops.extra", None),
        ("player.shields.extra", False),
        ("crew_screen.open", 1),
    ],
)
def test_faults(path, value):
    obs = rich()
    obj = obs
    parts = path.split(".")
    for k in parts[:-1]:
        obj = obj[int(k) if k.isdigit() else k]
    obj[parts[-1]] = value
    with pytest.raises(encode.EncodeFault) as caught:
        encoded(obs)
    assert caught.value.path and caught.value.version is not None


def beam_observation(aim=None):
    raw = situated(enemy=ship(name="Box", hostile=True))
    raw["player"]["weapons"][0]["type"] = "BEAM"
    return visible.mask(raw, asking={"requests": 8, "beacon": None, "run": 0, "aim": aim})


def test_two_stage_beam():
    spec = encode.schema(bundle())
    net = model.Net(spec, width=32, layers=1, heads=2, priors=bundle())
    for pending in (None, (0, 1)):
        obs = beam_observation(pending)
        offers = candidates.candidates(obs)
        result = encoded(obs, offers)
        f, index = result.frame, result.index
        triples = [(encode.ACTS[a], x, y) for a, x, y in zip(f.acts, f.first, f.second, strict=True)]
        weapon = index.resolve("weapon", 0)
        assert index.aim_pending == pending
        assert cell(f, "global", "aim_pending") == (int(pending is not None), layout.KNOWN)
        if pending is None:
            assert not len(rows(f, "pending_beam"))
            assert [t for t in triples if t[0] == "aim_first"] == [
                ("aim_first", weapon, index.resolve("enemy_room", room)) for room in (0, 1)
            ]
            assert not any("to_room" in offer for offer in offers)
        else:
            assert f.owners[rows(f, "pending_beam")].tolist() == [weapon]
            for key, handle in zip(("slot", "room"), pending, strict=True):
                assert cell(f, "pending_beam", key) == (handle, layout.KNOWN)
            target = index.resolve("enemy_room", 0)
            assert triples == [
                ("beam_end", weapon, target),
                ("beam_end_autofire", weapon, target),
                ("aim_cancel", -1, -1),
            ]
        scores = net.scores(model.see([f], spec))
        assert scores.numel() == len(offers) and torch.isfinite(scores).all()


@pytest.mark.parametrize(
    ("pending", "slot", "room", "to_room", "message"),
    [
        (None, 0, 0, 1, "two-stage"),
        ((0, 1), 0, 0, 1, "does not match"),
        ((0, 0), 1, 0, 1, "does not match"),
        ((0, 0), 0, 0, 0, "must differ"),
    ],
)
def test_invalid_beam_completion(pending, slot, room, to_room, message):
    obs = beam_observation(pending)
    with pytest.raises(encode.EncodeFault, match=message):
        encoded(obs, [{"type": "aim", "slot": slot, "room": room, "to_room": to_room, "autofire": False}])


@pytest.mark.parametrize("pending", [(99, 0), (0, 99)])
def test_unknown_pending_handle(pending):
    with pytest.raises(encode.EncodeFault, match="unknown handle"):
        encoded(beam_observation(pending))


def test_limits_and_gates():
    obs = beam_observation()
    f = encoded(obs).frame
    for key, value, state in (
        ("limits", 1, layout.KNOWN),
        ("limits.requests", 8, layout.KNOWN),
        ("limits.beacon", 0, layout.UNKNOWN),
        ("limits.run", 0, layout.KNOWN),
    ):
        assert cell(f, "global", key) == (value, state), key
    obs["limits"]["run"] = -1
    with pytest.raises(encode.EncodeFault, match="negative limit"):
        encoded(obs)
    untracked = visible.mask(situated())
    f = encoded(untracked).frame
    for key in (
        "limits",
        "limits.requests",
        "limits.beacon",
        "limits.run",
        "aim_pending",
        "can.aim_first",
        "can.aim_cancel",
    ):
        assert cell(f, "global", key) == (0, layout.UNKNOWN), key
    for flag in (True, False, None):
        for key in (*visible.TIME_ACTIONS, *visible.PICKS):
            untracked["can"][key] = flag
        f = encoded(untracked).frame
        for key in (*visible.TIME_ACTIONS, *visible.PICKS):
            assert cell(f, "global", "can." + key) == (
                (0, layout.UNKNOWN) if flag is None else (int(flag), layout.KNOWN)
            )


def test_directional_airlocks_only_relabel_toggles_from_current_visible_settings():
    raw = with_doors()
    raw["player"]["airlocks"].append(door(1, 0, -1))
    obs = visible.mask(raw)
    close = {"type": "airlock", "airlock": 0}
    open_ = {"type": "airlock", "airlock": 1}
    offers = [open_, {"type": "door", "door": 0}, close, {"type": "all_doors", "open": True}]
    original = deepcopy(offers)
    spec = encode.schema(bundle())
    legacy = encoded(obs, offers)
    split = encoded(obs, offers, directional_airlocks=True)
    assert legacy.frame.acts.tolist() == [spec.act(k) for k in ("airlock", "door", "airlock", "open_all")]
    assert split.frame.acts.tolist() == [spec.act(k) for k in ("airlock_open", "door", "airlock_close", "open_all")]
    assert split.offers == legacy.offers == tuple(original) and offers == original
    assert np.array_equal(split.frame.first, legacy.frame.first)
    assert np.array_equal(split.frame.second, legacy.frame.second)
    last = encode.chosen_triple(split.index, close)
    assert last == ("airlock", 0, -1)
    obs["player"]["airlocks"][0]["setting"] = False
    after = encoded(obs, [close], directional_airlocks=True, history=split.history, chosen_action=last)
    assert after.frame.acts.tolist() == [spec.act("airlock_open")]
    assert after.history.orders[-1] == (0, spec.act("airlock"), 0, -1)
    with pytest.raises(encode.EncodeFault, match="duplicate candidate"):
        encoded(obs, [close, close | {"open": True}], directional_airlocks=True)
    obs["player"]["airlocks"][0]["setting"] = None
    with pytest.raises(encode.EncodeFault, match=r"airlock\.setting"):
        encoded(obs, [close], directional_airlocks=True)
    explicit = [close | {"open": flag} for flag in (True, False)]
    assert encoded(obs, explicit, directional_airlocks=True).frame.acts.tolist() == [
        spec.act("airlock_open"),
        spec.act("airlock_close"),
    ]
    obs["player"]["airlocks"] = None
    assert encoded(obs, directional_airlocks=True).frame.acts.tolist() == [spec.act("advance_short")]
    with pytest.raises(encode.EncodeFault, match="unknown handle"):
        encoded(obs, [close], directional_airlocks=True)


def test_all_operation_families_and_variants():
    args = {
        "jump": {"beacon": 1, "arrive": False},
        "next_sector": {"sector": 1, "arrive": False},
        "wait": {"arrive": False},
        "power": {"system": 0, "level": 7},
        "buy": {"item": 70},
        "sell": {"box": 0},
        "move": {"crew": 1, "room": 0},
        "equip": {"source": 0, "target": 7},
        "reorder_weapon": {"slot": 4, "to": 8},
        "reorder_drone": {"slot": 3, "to": 9},
        "aim": {"slot": 4, "room": 0, "autofire": False},
        "aim_self": {"slot": 4, "room": 0, "autofire": False},
        "all_doors": {"open": True},
        "door": {"door": 0},
        "airlock": {"airlock": 0},
        "lockdown": {"crew": 0},
        "dismiss": {"row": 8},
        "upgrade": {"system": 3},
        "hold_fire": {"slot": 4},
        "choose": {"choice": 3},
        "weapon_power": {"slot": 8, "on": True},
        "drone_power": {"slot": 9, "on": True},
        "leave_crew": {"leave": True},
        **{k: {"room": 0} for k in ("hacking_target", "teleport_target", "mind_target", "mind_target_self")},
    }
    empty = [
        "advance_frame",
        "advance_short",
        "advance_medium",
        "advance_event",
        "close_windows",
        "cloak",
        "battery",
        "hacking_pulse",
        "teleport_send_arm",
        "teleport_return_arm",
        "mind_arm",
        "mind_disarm",
        "hacking_arm",
        "save_stations",
        "return_stations",
        "upgrade_reactor",
        "store_open",
        "open_map",
        "open_sector_map",
        "open_leave_crew",
        "distress_signal",
    ]
    assert set(args) | set(empty) == set(encode.frame.OPERATIONS)
    offers = [{"kind": k, **args.get(k, {})} for k in (*args, *empty)]
    extras = [
        ("power", {"level": 5}),
        ("aim", {"autofire": True}),
        ("aim_self", {"autofire": True}),
        ("buy", {"confirm": True}),
        ("leave_crew", {"leave": False}),
        ("all_doors", {"open": False}),
        ("move", {"crew": 0}),
        ("weapon_power", {"on": False}),
        ("drone_power", {"on": False}),
    ]
    offers.extend({"kind": k, **args[k], **extra} for k, extra in extras)
    offers.extend(
        [
            {"type": "aim_first", "slot": 4, "room": 1},
            {"type": "aim_cancel"},
            {"type": "next_sector"},
            {"type": "buy", "item": 70, "confirm": False},
        ]
    )
    result = encoded(rich(), offers)
    f = result.frame
    triples = list(zip(f.acts, f.first, f.second, strict=True))
    assert len(set(triples)) == len(offers)
    assert all(got is original for got, original in zip(result.offers, offers, strict=True))
    acts = [encode.ACTS[i] for i in f.acts]
    assert set(acts) == (set(candidates.ORDER) - {"leave_crew"}) | {
        "aim_autofire",
        "aim_self_autofire",
        "buy_confirm",
        "buy_decline",
        "leave_crew_yes",
        "leave_crew_no",
    }
    for act, table in (("move", "player_room"), ("move_aboard", "enemy_room")):
        assert f.second[acts.index(act)] == result.index.resolve(table, 0)


@pytest.mark.parametrize(
    "offer",
    [
        {"kind": "move", "crew": 1, "room": 0},
        {"kind": "sell", "box": 5},
        {"kind": "sell", "box": 1},
        {"kind": "jump", "beacon": True},
        {"kind": "hold_fire", "slot": 0},
        {"kind": "power", "system": 0, "level": 4},
        {"kind": "power", "system": 0, "level": 6},
        {"kind": "wait", "arrive": True},
        {"kind": "next_sector", "extra": None},
        {"kind": "jump", "beacon": 7},
    ],
)
def test_invalid_offers(offer):
    obs = rich()
    obs["player"]["crew"][1]["ship"] = -1
    with pytest.raises(encode.EncodeFault):
        encoded(obs, [offer])


def test_duplicate_triple():
    with pytest.raises(encode.EncodeFault, match="duplicate"):
        encoded(rich(), [{"kind": "wait"}, {"kind": "wait", "arrive": False}])


@pytest.mark.parametrize("advance", ["advance_short", "advance_medium", "advance_event"])
def test_history(advance):
    obs = rich()
    h = encode.step_history(encode.initial_history(), obs)
    assert h.fight_start == 1000
    obs["enemy"]["rooms"][0]["visible"] = False
    obs["enemy"]["crew"] = []
    obs["enemy"]["cloaked"] = True
    obs["time"] = 10.01
    h = encode.step_history(h, obs, ("move", 400, 3))
    assert dict(h.memory)[1, 0] == (1000, (("human", 1),))
    assert h.cs == 1001 and h.orders == ((0, encode.ACTS.index("move"), 400, 3),)
    assert encode.history_values(h)["cloak_ended_age_cs"] is None
    assert encode.history_values(h)["cloak_started_age_cs"] == 0
    for act in ("aim_first", "aim_cancel"):
        h = encode.step_history(h, obs, (act, -1, -1))
    obs["time"] = 10.02
    h = encode.step_history(h, obs, ("advance_frame", -1, -1))
    assert [encode.ACTS[order[1]] for order in h.orders] == ["move", "aim_first", "aim_cancel", "advance_frame"]
    assert set(encode.history_values(h)) == {
        "fight_elapsed_cs",
        "cloak_started_age_cs",
        "cloak_ended_age_cs",
        "pause_orders",
    }
    obs["time"] = 15
    h = encode.step_history(h, obs, (advance, -1, -1))
    assert h.orders == ()
    assert encode.history_values(h)["fight_elapsed_cs"] == 500
    obs["map"]["here"] = 1
    h = encode.step_history(h, obs)
    assert (1, 0) not in dict(h.memory) and h.fight_start == 1500
    obs["enemy"] = None
    assert encode.step_history(h, obs).fight_start is None
    obs["time"] = 1
    with pytest.raises(encode.EncodeFault, match="backwards"):
        encode.step_history(h, obs)
    obs["player"]["weapons"][0]["charge_level"] = None  # what says a weapon is charged (encode.volley)
    f = encoded(obs, history=encode.initial_history(track_orders=False)).frame
    for kind, key in (
        ("global", "pause_orders"),
        ("tactical_summary", "ready_laser_shots"),
        ("tactical_summary", "enemy_shield_margin"),
    ):
        assert cell(f, kind, key) == (0, layout.UNKNOWN)


def frames_differ(f, g):
    """The fields of two encoded decisions that are not the same to the bit."""
    out = [name for name in ("index", "history", "offers") if getattr(f, name) != getattr(g, name)]
    for name, value in vars(f.frame).items():
        other = getattr(g.frame, name)
        if isinstance(value, np.ndarray):
            same = value.dtype == other.dtype and value.shape == other.shape and value.tobytes() == other.tobytes()
        else:
            same = value == other
        out += [] if same else [name]
    return out


@pytest.mark.parametrize("name", SAME_PICTURE)
def test_two_readings_under_one_picture_are_encoded_alike_and_the_next_picture_as_another(name):
    """What is under a pixel of a bar, or under a whole number of a tooltip, reaches neither the encoded decision
    nor the history carried from step to step: two readings of the game's that it draws as one picture (the
    arithmetic: tests/test_visible.SAME_PICTURE) are one input to the model, to the bit; the reading it draws
    as the next picture is another, so the first two are alike for the picture and not for want of the entry."""
    where, one, same, other = SAME_PICTURE[name][:4]

    def given(value):
        state = _drawn_state()
        state["enemy"]["name"] = "Box"  # (the one enemy ship of these tables, and their one drone)
        for drone in (*state["player"]["drones"], *state["enemy"]["drones"], *state["space"]["drones"]):
            drone["name"] = "Pebble"
        holder, key = _at(state, where)
        holder[key] = value
        if where[-1] == "drawn_oxygen":  # the stored level beside it is never given
            holder["oxygen"] = value
        return visible.mask(state)

    first, second, third = given(one), given(same), given(other)
    carried = [encode.step_history(encode.initial_history(), obs) for obs in (first, second, third)]
    assert carried[0] == carried[1]
    f, g, h = (
        encoded(obs, candidates.candidates(obs), history=encode.initial_history()) for obs in (first, second, third)
    )
    assert frames_differ(f, g) == []
    assert "values" in frames_differ(f, h)  # (and what is offered, where the picture is the charged drive's)


def test_hidden_changes_cannot_change_logits():
    a = situated(enemy=ship(name="Box", crew=[crew(0, 1, 0)]))
    a["enemy"]["rooms"][0]["blacked_out"] = True
    b = deepcopy(a)
    b["enemy"]["crew"][0].update(name="invisible", health=17)
    b["enemy"]["systems"][0]["power"] += 1
    b["enemy"]["weapons"][0]["charge"] += 1
    b["rng"] = "other"
    b["map"]["locations"][0]["event_name"] = "hidden"
    left, right = (visible.mask(raw) for raw in (a, b))
    assert left == right
    offers = [{"kind": "advance_event"}, {"kind": "advance_short"}]
    f, g = (encoded(obs, offers).frame for obs in (left, right))
    for k, v in vars(f).items():
        if isinstance(v, np.ndarray):
            assert v.tobytes() == getattr(g, k).tobytes()
    spec = encode.schema(bundle())
    net = model.Net(spec, width=32, layers=1, heads=2, priors=bundle())
    scores = [net.scores(model.see([one], spec)).detach().numpy().tobytes() for one in (f, g)]
    assert scores[0] == scores[1]


def test_model_update_and_checkpoint(tmp_path):
    spec = encode.schema(bundle())
    net = model.Net(spec, width=32, layers=1, heads=2, priors=bundle())
    f = encoded(rich(), [{"type": "advance_short"}, {"type": "advance_frame"}], schema=spec).frame
    assert f.made == spec.digest()
    seen = model.see([f], spec)
    assert torch.isfinite(net.scores(seen)).all()
    assert ppo.best(net, f) in (0, 1)

    class Episode:
        worth = 0

        def reset(self, _seed):
            return f

        def step(self, pick):
            return None, float(pick)

    settings = ppo.Settings(epochs=1, batches=1)
    collector = ppo.Collector([Episode()], 1)
    data = collector.collect(net, 2, settings.gamma)
    ppo.update(net, ppo.optimizers(net, settings.rate), data, settings, collector.draws)
    file = tmp_path / "checkpoint.pt"
    model.save_checkpoint(net, file)
    restored = model.load_checkpoint(file, spec, priors=bundle())
    assert torch.equal(restored.scores(seen), net.scores(seen))


def test_beam_end_act():
    obs = beam_observation((0, 0))
    offer = next(one for one in candidates.candidates(obs) if one.get("autofire"))
    assert encode.ACTS[encoded(obs, [offer]).frame.acts[0]] == "beam_end_autofire"


def test_hearing_from_mask():
    label, samples = next(iter(visible.SOUND_CLASSES.items()))
    hearing = {
        "held": [],
        "sounding": [],
        "muted": False,
        "unsure": [],
        "told": [],
        "sounds": [[7, 1, 0, 0, "played", samples[0], 0, 1]],
        "music": "combat",
    }
    f = encoded(visible.mask(situated(), hearing)).frame
    assert f.names[rows(f, "sound_event")[0]] == bundle().lookup("sound", label)
    assert cell(f, "sound_event", "first_frame") == (7, layout.KNOWN)
    assert cell(f, "global", "music") == (0, layout.KNOWN)


def test_missing_fields_and_duplicate_public_handle():
    obs = rich()
    del obs["cloak"]["on"]
    with pytest.raises(encode.EncodeFault, match="cloak"):
        encoded(obs)
    obs = rich()
    obs["player"]["weapons"][1]["slot"] = 4
    with pytest.raises(encode.EncodeFault, match="duplicate"):
        encoded(obs)


def test_visible_derivations():
    obs = rich()
    obs["player"]["hull"] -= 4
    obs["player"]["rooms"][0]["fires"] = None
    obs["shop"]["items"][0]["price"] = obs["player"]["scrap"]
    obs["enemy"]["shields"]["layers"] = 8
    h = encode.step_history(encode.initial_history(), obs)
    obs["time"] += 12.34
    f = encoded(obs, history=h).frame
    for kind, key, value in [
        ("player_ship", "missing_hull", 4),
        ("store_item", "affordable", 1),
        ("tactical_summary", "enemy_shield_margin", 2),
    ]:
        assert cell(f, kind, key) == (value, layout.KNOWN)
    assert cell(f, "player_room", "burning") == (0, layout.UNKNOWN)


def test_store_resources_repairs_charge_laser_and_direct_history_fault():
    obs = rich()
    obs["shop"]["items"].extend(
        [
            {
                "id": 71,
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
                "id": 72,
                "kind": "repair",
                "page": None,
                "name": None,
                "system": None,
                "price": 2,
                "free": None,
                "left": None,
                "available": True,
            },
        ]
    )
    obs["player"]["weapons"][1].update(charge_levels=4, charge_level=2, shots=1, charge=3, max_charge=10)
    result = encoded(obs)
    f = result.frame
    assert f.names[result.index.resolve("store_item", 71)] == bundle().lookup("item", "drones")
    assert cell(f, "store_item", "name", 1) == (1, layout.KNOWN)
    assert cell(f, "store_item", "page", 1) == (0, layout.NOT_APPLICABLE)
    assert f.names[result.index.resolve("store_item", 72)] == 0
    assert cell(f, "store_item", "name", 2) == (0, layout.NOT_APPLICABLE)
    assert cell(f, "tactical_summary", "ready_laser_shots") == (5, layout.KNOWN)
    obs["map"] = None
    with pytest.raises(encode.EncodeFault, match="player, map and clock"):
        encode.step_history(encode.initial_history(), obs)


def test_nested_unknown():
    obs = rich()
    obs["player"]["crew"][0]["ability"] = False
    obs["hacking"]["drone"] = obs["can"] = None
    f = encoded(obs).frame
    for field in ("ability.ready", "ability.charge", "ability.need"):
        assert cell(f, "crew", field, 1)[1] == layout.UNKNOWN, field
        assert cell(f, "crew", field, 0)[1] == layout.NOT_APPLICABLE, field
    for field in ("drone.space", "drone.position", "drone.position.x", "drone.position.y", "drone.attached"):
        assert cell(f, "hacking_panel", field)[1] == layout.UNKNOWN, field
    for gate in encode.GATES:
        assert cell(f, "global", "can." + gate)[1] == layout.UNKNOWN, gate


def test_power_direction():
    offers = [{"kind": "power", "system": 0, "level": n} for n in (7, 5)]
    acts = encoded(rich(), offers).frame.acts
    assert encode.ACTS[acts[0]] == "power_up", "target 7 increases power from 6"
    assert encode.ACTS[acts[1]] == "power_down", "target 5 decreases power from 6"


def test_cloak_transitions():
    obs = rich()
    h = encode.initial_history()
    for here, time, cloaked, started, ended in (
        (0, 10, False, None, None),
        (0, 12, True, 0, None),
        (0, 15, True, 300, None),
        (0, 17, False, 500, 0),
        (0, 22, False, 1000, 500),
        (0, 23, None, 1100, 600),
        (0, 24, True, 1200, 700),
        (1, 25, True, None, None),
        (1, 28, True, None, None),
        (1, 31, False, None, 0),
    ):
        obs["map"]["here"], obs["time"], obs["enemy"]["cloaked"] = here, time, cloaked
        h = encode.step_history(h, obs)
        values = encode.history_values(h)
        assert (values["cloak_started_age_cs"], values["cloak_ended_age_cs"]) == (started, ended), time


def test_map_situation():
    obs = rich()
    obs.update(windows=[], leave_crew=None, event=None, shop=None, crew_screen=None)
    for flag in ("open", "choosing_sector"):
        obs["map"].update(open=False, choosing_sector=False, distress_signal=None)
        obs["map"][flag] = True
        assert encoded(obs).frame.situation == 4, flag
    obs["map"].update(open=False, choosing_sector=False, distress_signal=False)
    obs["can"].update(power_up=False, jump=True)
    assert encode.situation(obs) == 1
    obs["enemy"] = None
    assert encode.situation(obs) == 0


def test_dialog_suffix_flags():
    obs = rich()
    for event, option, expected in (
        ("Look up", "Look up", (0, 0, 0, 0, 0)),
        ("Look up \n \nVelvet comet", "Look up Violet kettle", (1, 0, 0, 1, 0)),
        ("Look up \n\nMint orbit \n\nCopper fern", "Look up", (0, 1, 1, 0, 0)),
        ("Look up \n\nAmber spool", "Look up", (0, 0, 0, 0, 1)),
        ("Look up \n\nAmber spool \n\nCopper fern", "Look up", (0, 0, 1, 0, 1)),
        (None, None, (None, None, None, None, None)),
    ):
        obs["event"]["text"] = event
        obs["event"]["options"][0]["text"] = option
        f = encoded(obs).frame
        for kind, ns, text in (("dialog", "event_text", event), ("option", "choice_text", option)):
            assert f.names[rows(f, kind)[0]] == (0 if text is None else bundle().lookup(ns, "Look up"))
            assert cell(f, kind, "text") == ((0, layout.UNKNOWN) if text is None else (1, layout.KNOWN))
        for (kind, flag), value in zip(
            (
                ("dialog", "has_tip"),
                ("dialog", "quest_added"),
                ("dialog", "ship_unlocked"),
                ("option", "crew_full_warning"),
                ("dialog", "distraction_buoys"),
            ),
            expected,
            strict=True,
        ):
            assert cell(f, kind, flag) == ((0, layout.UNKNOWN) if value is None else (value, layout.KNOWN)), flag


def test_dialog_suffix_only_event_text_encodes_and_scores_cleanly():
    base_obs = visible.mask(situated())
    player = base_obs["player"]
    tables = objects()
    for source, names in {
        "player_ships": [player["name"]],
        "systems": [*(s["name"] for s in player["systems"]), "doors"],
        "enemy_ships": ["Box"],
        "crew": [p["species"] for p in player["crew"]],
        "weapons": [box["name"] for box in base_obs["equipment"] if box["holds"] == "weapon"],
        "augments": [box["name"] for box in base_obs["equipment"] if box["holds"] == "augment"],
        "items": ["fuel", "missiles", "drones"],
    }.items():
        tables[source].update({n: {} for n in names})
    tables["sectors"]["sectors"].update({s["type"]: {} for s in situated()["map"]["sectors"] if s.get("type")})
    tables["text_en"].update(no_time="Silver lantern", intruder_energy="Quartz beacon")

    ext_bundle = priors.build_from_objects(tables, sounds=priors.sound_labels(), capacity=256)
    spec = encode.schema(ext_bundle)
    dialog_kind = spec.kind("dialog")
    dialog_fields = spec.fields[dialog_kind]
    net = model.Net(spec, width=32, layers=1, heads=2, priors=ext_bundle)
    offers = [{"kind": "choose", "choice": 3}, {"kind": "advance_short"}]
    expected_bundle_id = ext_bundle.bundle_id
    expected_digest = spec.digest()

    for text, expected_flags in (
        (" \n\nMint orbit", {"has_tip": 0, "quest_added": 1, "distraction_buoys": 0, "ship_unlocked": 0}),
        (
            " \n\nCopper fern \n\nMint orbit",
            {"has_tip": 0, "quest_added": 1, "distraction_buoys": 0, "ship_unlocked": 1},
        ),
        (" \n\nSilver lantern", {"has_tip": 0, "quest_added": 0, "distraction_buoys": 0, "ship_unlocked": 0}),
        (" \n\nQuartz beacon", {"has_tip": 0, "quest_added": 0, "distraction_buoys": 0, "ship_unlocked": 0}),
        (" \n \nVelvet comet", {"has_tip": 1, "quest_added": 0, "distraction_buoys": 0, "ship_unlocked": 0}),
        (" \n\nAmber spool", {"has_tip": 0, "quest_added": 0, "distraction_buoys": 1, "ship_unlocked": 0}),
    ):
        obs = rich()
        obs["event"]["text"] = text
        obs["event"]["options"][0]["text"] = "Look up"

        # Check encode_observation directly.
        enc_obs = encode.encode_observation(obs, ext_bundle)
        dialog_rows = [rec for rec in enc_obs.builder.records if rec[0] == dialog_kind]
        assert len(dialog_rows) == 1
        _, obs_name, _, obs_values, obs_states = dialog_rows[0]
        assert obs_name == 0
        text_slot = dialog_fields.index("text")
        assert (obs_values[text_slot], obs_states[text_slot]) == (1, layout.KNOWN)
        for flag, expected_val in expected_flags.items():
            slot = dialog_fields.index(flag)
            assert (obs_values[slot], obs_states[slot]) == (expected_val, layout.KNOWN), (text, flag)

        # Check encode_decision + model.Net forward pass.
        decision = encode.encode_decision(obs, offers, ext_bundle, schema=spec)
        frame = decision.frame
        assert frame.made == expected_digest
        frame_dialog_rows = np.flatnonzero(frame.kinds == dialog_kind)
        assert len(frame_dialog_rows) == 1
        row = frame_dialog_rows[0]
        assert frame.names[row] == 0
        assert (frame.values[row, text_slot], frame.states[row, text_slot]) == (1, layout.KNOWN)
        for flag, expected_val in expected_flags.items():
            slot = dialog_fields.index(flag)
            assert (frame.values[row, slot], frame.states[row, slot]) == (expected_val, layout.KNOWN), (text, flag)

        seen = model.see([frame], spec)
        scores = net.scores(seen)
        expected_v = net.expect(seen)
        assert scores.shape == (1, len(offers)) and torch.isfinite(scores).all()
        assert torch.isfinite(expected_v).all()

    assert ext_bundle.bundle_id == expected_bundle_id
    assert encode.schema(ext_bundle).digest() == expected_digest

    # Suffix-only choice text and malformed empty-base event text still fault.
    for event_text, option_text in (
        ("", "Look up"),
        (" ", "Look up"),
        ("  \n\nMint orbit", "Look up"),
        ("\n\nMint orbit", "Look up"),
        (" \n\nMint orbit", " Violet kettle"),
    ):
        bad_obs = rich()
        bad_obs["event"]["text"] = event_text
        bad_obs["event"]["options"][0]["text"] = option_text
        with pytest.raises(encode.EncodeFault):
            encode.encode_observation(bad_obs, ext_bundle)
        with pytest.raises(encode.EncodeFault):
            encode.encode_decision(bad_obs, offers, ext_bundle, schema=spec)


def test_warned_and_drawn_fields_reach_the_model_with_unknowns_intact():
    raw = situated(enemy=ship(name="Box", doors=[door(0, 0, 1, frame=2)], airlocks=[door(0, 1, -1)]))
    raw["space"]["warnings"] = {"surge": True, "ftl": "delayed", "sun": False}
    frame = encoded(visible.mask(raw)).frame
    for field, value in (("surge", 1), ("sun", 0), ("ftl", 2)):
        assert cell(frame, "global", "warnings." + field) == (value, layout.KNOWN)
    assert cell(frame, "global", "warnings.pds")[1] == layout.UNKNOWN
    assert cell(frame, "enemy_door", "drawn") == (2, layout.KNOWN)
    assert cell(frame, "enemy_airlock", "room2") == (-1, layout.KNOWN)
    raw["enemy"]["drawn"] = "hull"
    del raw["space"]["warnings"]
    frame = encoded(visible.mask(raw)).frame
    assert not len(rows(frame, "enemy_door")) and not len(rows(frame, "enemy_airlock"))
    assert cell(frame, "global", "warnings.surge")[1] == layout.UNKNOWN


def test_last_seen_charts_follow_their_pages_without_granting_action_handles():
    raw = situated()

    def decision(history=None):
        obs = visible.mask(raw)
        return encoded(obs, candidates.candidates(obs), history=history)

    first = decision()
    assert not len(rows(first.frame, "beacon")) and not len(rows(first.frame, "sector"))
    raw["map"].update(open=True, buttons={k: {"active": False} for k in ("next_sector", "wait", "distress")})
    raw["input"].update(keys="map", clicks="map")
    chart = decision(first.history)
    assert cell(chart.frame, "beacon", "remembered") == (0, layout.KNOWN)
    original = visible.mask(raw)["map"]
    raw["map"]["choosing_sector"] = True
    tree = decision(chart.history)
    assert cell(tree.frame, "beacon", "remembered") == (1, layout.KNOWN)
    assert cell(tree.frame, "sector", "remembered") == (0, layout.KNOWN)
    raw["map"].update(open=False, choosing_sector=False, here=53, current_sector=33, sectors=[], locations=[])
    raw["map"]["danger_zone"]["x"] += 999
    raw["shop"].update(here=True, tab=0, page=1, pages=1, sell=[])
    h = tree.history
    for window in ("store", "upgrades", "choice"):
        if window == "choice":
            raw["event"] = {"text": "Look up", "options": [{"index": 0, "text": "Look up", "enabled": True, "kind": 0}]}
        route = "ship_screens" if window == "upgrades" else window
        raw["windows"] = ["ship", "upgrades"] if window == "upgrades" else [window]
        raw["input"].update(clicks=route, keys=route)
        raw["sim_time"] += 0.25
        seen = decision(h)
        assert not any(table in ("beacon", "sector") for table, _ in seen.index.rows)
        assert len(rows(seen.frame, "beacon")) == len(original["locations"])
        assert len(rows(seen.frame, "sector")) == len(rows(tree.frame, "sector"))
        assert cell(seen.frame, "map", "here") == (original["here"], layout.KNOWN)
        assert cell(seen.frame, "map", "fleet.x") == (original["fleet"]["x"], layout.KNOWN)
        for kind in ("beacon", "sector"):
            assert cell(seen.frame, kind, "remembered") == (1, layout.KNOWN)
        assert cell(seen.frame, "map", "map_age_cs") == (seen.history.cs - chart.history.cs, layout.KNOWN)
        h = seen.history
    raw["map"]["sector"] += 1
    unseen = decision(h)
    assert not len(rows(unseen.frame, "beacon")) and len(rows(unseen.frame, "sector"))
    for key in ("map_age_cs", "here", "fleet", "secret_sector"):
        assert cell(unseen.frame, "map", key)[1] == layout.UNKNOWN


def test_chosen_triple_uses_public_beam_handles():
    offer = {"type": "aim", "slot": 0, "room": 1, "to_room": 0, "autofire": False}
    original = dict(offer)
    index = encoded(beam_observation((0, 1)), [offer]).index
    assert encode.chosen_triple(index, offer) == ("beam_end", 0, 0)
    assert encode.candidate(index, offer) != encode.chosen_triple(index, offer)
    assert offer == original


@pytest.mark.parametrize("drawn", ["jump", "explosion", "hull", "none"])
def test_undrawn_map_and_interiors_cannot_change_a_decision(drawn):
    raw = with_doors(enemy=ship(name="Box", hostile=True, crew=[crew(0, 1, 0), crew(1, 0, 1, on_ship=1)]))
    for side in ("player", "enemy"):
        raw[side].update(drawn=drawn, destinations=False)
    changed = deepcopy(raw)
    changed["map"].update(
        here=37,
        current_sector=40,
        locations=[],
        sectors=[],
        secret_sector=True,
        danger_radius=7,
        danger_zone={"x": 22, "y": 55},
    )
    for side in ("player", "enemy"):
        for room in changed[side]["rooms"]:
            room.update(oxygen=17, fires=5, breaches=3, blacked_out=True)
        for member in changed[side]["crew"]:
            member.update(room=7, x=11, y=29, repairing=True, fighting=True, manning=True)
    a, b = (visible.mask(source) for source in (raw, changed))
    assert a == b
    assert all(a["map"][k] is None for k in ("fleet", "here", "current_sector", "locations", "sectors"))
    assert a["player"]["rooms"] is a["enemy"]["rooms"] is a["enemy"]["crew"] is a["player"]["boarders"] is None
    assert all(c["room"] is None and c["x"] is None for c in a["player"]["crew"])
    assert candidates.listed(a) == candidates.listed(b)
    assert not advance.changes(advance.Step(a, b))
    f, g = (encoded(obs, candidates.candidates(obs)) for obs in (a, b))
    assert (f.index, f.history, f.offers) == (g.index, g.history, g.offers)
    for field, value in vars(f.frame).items():
        other = getattr(g.frame, field)
        if isinstance(value, np.ndarray):
            assert value.dtype == other.dtype and value.shape == other.shape and value.tobytes() == other.tobytes(), (
                field
            )
        else:
            assert value == other, field
    for side in ("player", "enemy"):
        raw[side].update(drawn="interior", destinations=[])
    shown = visible.mask(raw)
    assert not advance.changes(advance.Step(a, shown))
    assert not advance.changes(advance.Step(shown, a))


def test_fight_and_cloak_clocks_survive_a_closed_map_and_an_undrawn_interior():
    raw = situated(enemy=ship(name="Box", hostile=True, crew=[crew(0, 1, 0)]))
    raw["enemy"]["rooms"][0]["blacked_out"] = False
    first = encode.step_history(encode.initial_history(), visible.mask(raw))
    raw["enemy"].update(drawn="hull", destinations=False, cloaked=True)
    raw["sim_time"] += 2
    later = encode.step_history(first, visible.mask(raw))
    enemy_before = {key: value for key, value in first.memory if key[0] == 1}
    assert enemy_before and dict(later.memory).items() >= enemy_before.items()
    assert encode.history_values(later)["fight_elapsed_cs"] == 200
    assert encode.history_values(later)["cloak_started_age_cs"] == 0


@pytest.mark.parametrize("hidden,shown", [("enemy", "player"), ("player", "enemy")])
def test_each_crew_position_follows_the_interior_that_draws_it(hidden, shown):
    raw = with_doors(enemy=ship(name="Box", hostile=True, crew=[crew(0, 0, 1, on_ship=1)]))
    raw["input"]["crew_boxes"].append({"ship": 1, "id": 0})  # its portrait remains visible on either floor
    raw["player"]["weapons"][0].update(targets=1, target_ship=1)
    before = visible.mask(raw)
    raw[hidden].update(drawn="jump", destinations=False)
    obs = visible.mask(raw)
    assert obs[hidden]["rooms"] is None
    assert obs[shown]["rooms"] == before[shown]["rooms"]
    for seen, was in zip(obs["player"]["crew"], before["player"]["crew"], strict=True):
        aboard = ("player", "enemy")[seen["ship"]]
        assert seen["room"] == (None if aboard == hidden else was["room"])
        # the number is its tooltip's, read by pointing at its picture on a drawn floor; the bar is its box's
        assert seen["health"] == (None if aboard == hidden else was["health"]) and was["health"] is not None
        for field in ("box", "name", "species", "health_bar", "ability", "selected"):
            assert seen[field] == was[field] and (field == "selected" or was[field] is not None)
    assert obs["player"]["weapons"] == before["player"]["weapons"]
    for field in ("hull", "shields", "systems"):
        assert obs["enemy"][field] == before["enemy"][field]


@pytest.mark.parametrize("drawn", ["hull", "jump", "explosion", "none"])
@pytest.mark.parametrize(("side", "drone"), [("enemy", True), ("player", True), ("player", False)])
def test_an_unboxed_body_cannot_change_the_encoded_decision(side, drawn, drone):
    from tests.test_visible import unboxed_states

    decisions = []
    for raw in unboxed_states(side, drawn, drone):
        obs = visible.mask(raw)
        decisions.append(encoded(obs, candidates.candidates(obs)))
    first = decisions[0]
    for other in decisions[1:]:
        assert (first.history, first.index, first.offers) == (other.history, other.index, other.offers)
        for name, value in vars(first.frame).items():
            actual = getattr(other.frame, name)
            if isinstance(value, np.ndarray):
                assert (actual.shape, actual.dtype, actual.tobytes()) == (value.shape, value.dtype, value.tobytes()), (
                    name
                )
            else:
                assert actual == value, name


def test_jumping_out_forgets_a_departing_fight_even_if_the_next_enemy_looks_the_same():
    obs = rich()
    first = encode.step_history(encode.initial_history(), obs)
    assert dict(first.memory)[1, 0] == (1000, (("human", 1),))
    obs["map"]["here"] = None
    obs["player"]["jumping"] = True
    obs["time"] += 1
    departure = encode.step_history(first, obs, ("jump", -1, -1))
    assert (departure.encounter, departure.memory, departure.fight_start) == ((), (), None)
    obs["player"]["jumping"] = False
    obs["time"] += 2
    obs["enemy"]["rooms"][0]["visible"] = False
    arrived = encode.step_history(departure, obs)
    assert arrived.fight_start == arrived.cs == 1300
    assert (1, 0) not in dict(arrived.memory)


# ---- the health a tooltip writes, where the pointer cannot be put on the picture ----


@cache
def store_bundle():
    """bundle(), with what the store of tests/test_visible sells."""
    tables = objects()
    obs = visible.mask(_under("the store"))
    player = obs["player"]
    for source, names in {
        "player_ships": [player["name"]],
        "systems": [*(s["name"] for s in player["systems"]), "doors", "clonebay", "drones"],
        "enemy_ships": ["Box"],
        "crew": [p["species"] for p in player["crew"]],
        "weapons": [*(b["name"] for b in obs["equipment"] if b["holds"] == "weapon"), "ION_1", "BEAM_1"],
        "drones": ["DEFENSE_1", "COMBAT_1"],
        "augments": [*(b["name"] for b in obs["equipment"] if b["holds"] == "augment"), "REPAIR_ARM"],
        "items": ["fuel", "missiles", "drones"],
    }.items():
        tables[source].update({n: {} for n in names})
    tables["sectors"]["sectors"].update({s["type"]: {} for s in situated()["map"]["sectors"] if s.get("type")})
    return priors.build_from_objects(tables, sounds=priors.sound_labels(), capacity=256)


def under(name, *changes):
    """tests/test_visible's fight with something over the ship (`name`), some of its crew at another health
    (`changes`: OTHER_HEALTH's). -> (the observation, the encoded decision or what says it is none, the history
    after one step)"""
    state = _under(name)
    state["enemy"]["name"] = "Box"  # (the one enemy ship of these tables, their one drone, their one event)
    for drone in (*state["player"]["drones"], *state["enemy"]["drones"], *state["space"]["drones"]):
        drone["name"] = "Pebble"
    if state.get("event"):
        state["event"]["text"] = "Look up"
    for path, health in changes:
        holder, key = _at(state, path)
        assert holder[key]["health"] != health
        holder[key]["health"] = health
    obs = visible.mask(state)
    offers = candidates.candidates(obs) or [{"kind": "advance_short"}]
    result = encode.encode_decision(obs, offers, store_bundle(), history=encode.initial_history())
    return obs, result, encode.step_history(encode.initial_history(), obs)


def unlike(first, second):
    """How two results of the encoder differ: the fields of two decisions, or that two that are none do."""
    if isinstance(first, encode.NonDecision) or isinstance(second, encode.NonDecision):
        return [] if first == second else ["no decision"]
    return frames_differ(first, second)


def health_cells(result):
    """The cells of an encoded decision that hold a health in numbers: (the value, whether it is known) of each
    of ours and of each of anyone else's."""
    spec, frame, out = encode.schema(store_bundle()), result.frame, []
    for kind in ("crew", "anon_crew"):
        at = spec.fields[spec.kind(kind)].index("health")
        out += [
            (frame.values[row, at], frame.states[row, at]) for row in np.flatnonzero(frame.kinds == spec.kind(kind))
        ]
    return out


# (of a window not known here the encoder takes no observation: its windows are a list of the ones it knows)
ENCODED = [name for name in OUT_OF_REACH if name != "a window not known here"]


@pytest.mark.parametrize("name", ENCODED)
def test_health_no_tooltip_can_show_reaches_neither_the_encoded_decision_nor_the_history(name):
    """Under an event's dialog, the crew screen the game holds open, a star map that waits, the end of the run
    and while the ship jumps, no input that passes no game time puts the pointer on a crew member's picture
    (visible.pointed_at). The health of ours under one pixel of the crew box's bar, and any health at all of a
    boarder, of the enemy's crew and of our crew drone, which has no box, is then no input to the model: the
    same observation, the same encoded decision to the bit, the same history."""
    obs, first, carried = under(name)
    for change in (*([one] for one in OTHER_HEALTH), OTHER_HEALTH):
        again, second, history = under(name, *change)
        assert again == obs, change
        assert unlike(first, second) == [], change
        assert history == carried, change
        assert encode.step_history(carried, again) == encode.step_history(carried, obs), change
    # the next pixel of the bar is on the screen: another observation, and where a decision is taken another input
    lower, encoded_lower, _ = under(name, (("player", "crew", 0), 85.7))
    assert lower != obs
    if not isinstance(first, encode.NonDecision):
        assert "values" in unlike(first, encoded_lower)
        # what is not shown is unknown to the model, and no health of nothing
        assert health_cells(first) == [(0, layout.UNKNOWN)] * 5


def test_the_states_no_decision_is_taken_in_are_the_ended_run_s_alone():
    none = [name for name in ENCODED if isinstance(under(name)[1], encode.NonDecision)]
    assert none == ["the end of the run", "the run ended and its screen not up yet"]


@pytest.mark.parametrize("name", IN_REACH)
def test_health_a_tooltip_shows_is_another_input_to_the_model(name):
    """So the decisions above are alike for what is over the ship, and not for want of the entry."""
    _, first, _ = under(name)
    assert health_cells(first) == [(health, layout.KNOWN) for health in (87, 99, 17, 33, 61)]
    for one in OTHER_HEALTH:
        assert "values" in unlike(first, under(name, one)[1]), one
