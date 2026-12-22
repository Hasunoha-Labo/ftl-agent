"""The observation mask: only what a player can see passes, and unknown is never zero.

The raw states here are written by hand (recorded runs contain the game's text and stay out of
the repository)."""

import copy
import itertools
import json
from dataclasses import replace

import pytest
from ftlenv import operations as _operations  # noqa: F401 - registers the operations on the frame
from ftlenv import shape
from ftlenv.frame import Named, NotShown, make, resolve
from ftlenv.visible import (
    AIMED_SYSTEMS,
    CREW_ACTIONS,
    DOORS,
    HANDLES,
    TABLES,
    UNDER_A_CURSOR,
    VERSION,
    ObservationError,
    equipment_block,
    escape_closes,
    handles,
    held,
    map_buttons,
    mask,
    refusal,
    shown_windows,
    store_asks,
    store_button,
    upgrade_block,
)

MARKS = {
    **dict.fromkeys(("crew", "player"), "1/9"),
    "dialog": "4",
    "gear": "1/9/0",
    "enemy": "5/9",
    "map": "2/9",
    "store": False,
}


def crew(index, owner, room, **extra):
    return {
        "id": index,
        "number": 654321 + index,  # the game has none: the record's own
        "name": f"crew{index}",
        "species": "human",
        "owner": owner,
        "on_ship": 0,
        "room": room,
        "x": 10 * index,
        "y": 5,
        "health": 100,
        "max_health": 100,
        "dead": False,
        "controllable": owner == 0,
        "intruder": owner != 0,
        "drone": False,
        "mind_controlled": False,
        "repairing": False,
        "fighting": False,
        "manning": False,
        "at_goal": True,
        "stun": "none",
        "skills": [0, 1, 2, 0, 0, 0],
        **extra,
    }


def system(system_id, room, **extra):
    return {
        "id": system_id,
        "name": f"system{system_id}",
        "room": room,
        "power": 1,
        "capacity": 2,
        "effective_power": 1,
        "bonus_power": 0,
        "battery_power": 0,
        "health": 2,
        "max_health": 2,
        "repair_progress": 0,
        "damage_progress": 0,
        "ion_locks": 0,
        "hack": 0,
        "manned": 0,
        "on_fire": False,
        "breached": False,
        "occupied": False,
        "functioning": True,
        "subsystem": False,
        "power_cap": 1000,
        "power_loss": 0,
        **extra,
    }


def room(room_id, dark, **extra):
    return {
        "id": room_id,
        "x": 0,
        "y": 0,
        "w": 70,
        "h": 70,
        "blacked_out": dark,
        "oxygen": 100,
        "drawn_oxygen": 100,
        "fires": 0,
        "breaches": 0,
        "system": None,
        **extra,
    }


def weapon(slot):
    return {
        "slot": slot,
        "name": "LASER_BURST_2",
        "type": "LASER",
        "power": 2,
        "charge": 3.5,
        "max_charge": 12.0,
        "cooldown_modifier": 1.0,
        "drawn_powered": True,
        "drawn_show_charge": False,
        "drawn_level": 3.5 / 12.0,
        "drawn_hack": 0,
        "powered": True,
        "autofire": False,
        "targets": 0,
        "target_ship": -1,
        "charge_level": 0,
        "boost_level": 0,
        "hack": 0,
        "shots": 3,
        "missiles": 0,
        "damage": 1,
        "shield_piercing": 0,
        "ion": 0,
        "system_damage": 0,
        "crew_damage": 0,
        "fire_chance": 1,
        "breach_chance": 0,
        "stun": 0,
        "length": -1,
    }


ANIM_ENDS = 0.5  # the length of a door's animation in these states


def rested(item):
    """The picture a door of these flags comes to rest at, and its animation there."""
    if item["forced_open"]:
        at, frame, done = 0.30000001192092896, 3, False  # 3/5 of the length in single precision
    elif item["open"] or item["fake_open"]:
        at, frame, done = ANIM_ENDS, 4, True
    else:
        at, frame, done = 0.0, 0, True
    anim = {"at": at, "ends": ANIM_ENDS, "running": True, "reverse": frame == 0, "done": done}
    return {"frame": frame, "frames": 5, "anim": anim}


def flagged(item, **flags):
    """A door given other flags, at rest."""
    item.update(flags)
    item.update(rested(item))
    return item


def door(place, room1, room2, **extra):
    """A door of our ship: an airlock's `room2` is -1 and its number too."""
    flags = {
        "place": place,
        "id": -1 if room2 == -1 else 10 + place,
        "room1": room1,
        "room2": room2,
        "open": False,
        "level": 1,
        "forced_open": False,
        "locked_down": False,
        "x": 35 + 70 * place,
        "y": 70 if room2 == -1 else 35,
        "vertical": True,
        "hacked": 0,
        "fake_open": False,
        "hit": False,
        **extra,
    }
    return {**flags, **rested(flags), **extra}


def ship(**extra):
    return {
        "destinations": [],
        "drawn": "interior",
        "hull": 30,
        "max_hull": 30,
        "fuel": 16,
        "missiles": 8,
        "drone_parts": 2,
        "scrap": 30,
        "jumping": False,
        "jump_animation": False,
        "destroyed": False,
        "hostile": False,
        "automated": False,
        "cloaked": False,
        "ftl_charge": 0.0,
        "ftl_charge_max": 85.0,
        "jump_ready": False,
        "evasion": 15,
        "oxygen": 100,
        "intruders": 0,
        "crew_count": 3,
        "player_crew_aboard": False,
        "player_crew_count": 0,
        "name": "PLAYER_SHIP_HARD",
        "systems": [system(0, 0), system(3, 1)],
        "rooms": [room(0, False), room(1, False)],
        "doors": [],
        "crew": [crew(0, 0, 0), crew(1, 0, 1)],
        "weapons": [weapon(0)],
        "drones": [],
        "shields": {"layers": 1, "max_layers": 1, "charge": 0.4, "charge_time": 2.0, "super": 0, "super_max": 0},
        "sensors": [True, False, False, False],
        "reactor": {"used": 5, "installed": 8, "max": 8, "available": 3, "battery": 0},
        **extra,
    }


def raw_state(**extra):
    return {
        "started": True,
        "sim_frames": 600,
        "sim_time": 10.0,
        "rng": "00",
        "seed": 1,
        "gameover": False,
        "victory": False,
        "windows": [],
        "jumping": False,
        "difficulty": 2,
        # beside the state (lua/observe.lua, "aside"): no state no operation produces, which weapon each
        # slot holds (the number of the bridge's it has; made up), and what the bot's handles are numbers in
        "aside": {
            "impossible": [],
            "arrival": False,
            "weapons": [8000],
            "containers": {**MARKS, "enemy": False},
        },
        "player": ship(),
        "enemy": None,
        "space": {
            "nebula": False,
            "storm": False,
            "sun_level": False,
            "pulsar_level": False,
            "pds": False,
            "pds_target": 0,
            "asteroids": False,
            "projectiles": [],
            "drones": [],
        },
        "map": {
            "sector": 0,
            "here": 0,
            "revealed": False,
            "open": False,
            "choosing_sector": False,
            "waiting": False,
            "enemy_ship": False,
            "boss_level": False,
            "secret_sector": False,
            "current_sector": 0,
            "danger_zone": {"x": -900, "y": 200},
            "danger_radius": 700.0,
            "locations": [
                {
                    "id": 0,
                    "x": 1,
                    "y": 2,
                    "links": [1],
                    "visited": 1,
                    "known": True,
                    "exit": False,
                    "nebula": False,
                    "fleet": False,
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": "",
                    "event_name": "START_BEACON",
                    "environment": 0,
                },
                {
                    "id": 1,
                    "x": 9,
                    "y": 2,
                    "links": [0],
                    "visited": 0,
                    "known": False,
                    "exit": True,
                    "nebula": False,
                    "fleet": False,
                    "boss": False,
                    "store": True,
                    "distress": False,
                    "quest": "",
                    "event_name": "STORE",
                    "environment": 0,
                },
            ],
            "sectors": [
                {"id": 0, "level": 0, "kind": 0, "links": [1], "visited": True, "type": "CIVILIAN_SECTOR"},
                {"id": 1, "level": 1, "kind": 1, "links": [2], "visited": False, "type": "PIRATE_SECTOR"},
                {"id": 2, "level": 2, "kind": 2, "links": [], "visited": False, "type": "NEBULA_SECTOR"},
            ],
        },
        **extra,
    }


def no_store():
    """A beacon without a store, as the collector tells it."""
    return {"here": False, "button": {"active": False}, "boxes": []}


def store_box(index, kind, page, price, left=None, **extra):
    out = {"id": index, "kind": kind, "page": page, "price": price, "left": left, "on_sale": True, "lit": True}
    return {name: value for name, value in {**out, **extra}.items() if value is not None}


def a_store(**extra):
    """A beacon with a store, closed, its STORE button lit: a box of every kind, one sold out, one greyed out
    and one empty (made-up prices). The raw state of a ship without drones."""
    return {
        "here": True,
        "button": {"active": True},
        "tab": 0,
        "page": 1,
        "pages": 2,
        "boxes": [
            store_box(0, "weapon", 1, 50, 1, name="ION_1"),
            store_box(1, "weapon", 1, 60, 0, name="BEAM_1", on_sale=False, lit=False),
            store_box(2, "empty", 1, 0, 0, on_sale=False, lit=False),
            store_box(3, "system", 1, 45, 1, name="clonebay", system=13),
            store_box(4, "system", 1, 70, 1, name="drones", system=4, free="COMBAT_1"),
            store_box(5, "drone", 1, 55, 1, name="DEFENSE_1", lit=False),
            store_box(6, "crew", 2, 40, 1, name="human"),
            store_box(7, "augment", 2, 30, 1, name="REPAIR_ARM"),
            store_box(8, "fuel", None, 3, 4),
            store_box(9, "missiles", None, 6, 1),
            store_box(10, "drone_parts", None, 8, 2),
            store_box(11, "repair", None, 2),
            store_box(12, "repair_all", None, 20),
        ],
        **extra,
    }


def in_store(**extra):
    """A state at a store that is open."""
    return situated("store", "store", windows=["store"], shop=a_store(**extra))


def equipment(weapons, drones):
    """The equipment screen of a ship with three weapon and two drone slots, as the collector reads it."""
    boxes = [("weapon", slot, weapons) for slot in range(3)] + [("drone", slot, drones) for slot in range(2)]
    boxes = [(kind, slot, items[slot]["name"] if slot < len(items) else None) for kind, slot, items in boxes]
    boxes += [("augment", 0, "SCRAP_COLLECTOR"), ("augment", 1, None), ("cargo", 0, "MISSILES_1"), ("cargo", 1, None)]
    boxes += [("over_capacity", 0, None), ("over_augment", 0, None)]
    out = []
    for number, (kind, slot, name) in enumerate(boxes):
        box = {"id": number, "kind": kind, "slot": slot, "drawn": not kind.startswith("over")}
        out.append({**box, "holds": "weapon" if kind == "cargo" else kind, "name": name} if name else box)
    return {"way": "key", "boxes": out}


def wired(state):
    """A state as the bridge sends it (ftlenv/shape.py): no field null, and the fields the tests of the
    mask leave out filled in."""

    def without_nulls(value):
        if isinstance(value, dict):
            return {name: without_nulls(item) for name, item in value.items() if item is not None}
        return [without_nulls(item) for item in value] if isinstance(value, list) else value

    state = without_nulls(state)
    for drone in state["space"]["drones"]:
        drone.setdefault("in_view", False)  # synthetic current-format collector row
    where = {
        "keys": "ship",
        "clicks": "ship",
        "rclicks": "ship",
        "armed_slot": -1,
        "autofire": False,
        "selected_crew": [],
    }
    where["armed"] = False
    boxes = [{"ship": 0, "id": member["id"]} for member in state["player"]["crew"]]
    given = {
        "tick": 100,
        "ship_updates": 500,
        "jump_key": {"engines": True, "pilot": True},
        "ftl_button": {"active": True},
        "upgrade_button": {"active": True},
        "input": {**where, "crew_boxes": boxes},
        "crew_screen": {"locked": False, "counted": len(boxes), "full": False, "over_full": False},
        "equipment": equipment(state["player"]["weapons"], state["player"]["drones"]),
        "special": {
            "leave_crew": False,
            "cloak": False,
            "battery": False,
            "teleporter": False,
            "hacking": False,
            "mind": False,
        },
        "shop": a_store() if "store" in state["windows"] else no_store(),
        "advanced_edition": True,
        "door_buttons": False,
    }
    for name, value in given.items():
        state.setdefault(name, value)
    if state["shop"]["here"]:  # (made-up prices)
        if "store" in state["windows"] and state["equipment"]["way"] == "key":
            state["equipment"]["way"] = "shown" if state["shop"]["tab"] == 1 else "tab"
        sold = [{"id": box["id"], "price": 10 + box["id"]} for box in state["equipment"]["boxes"]]
        for row, box in zip(sold, state["equipment"]["boxes"], strict=True):
            if "name" not in box:
                del row["price"]
        state["shop"].setdefault("sell", sold)
    state["input"].setdefault("autofire", False)
    state["input"].setdefault("armed", False)
    state["map"].setdefault("ftl_button", state["ftl_button"])
    state["map"].setdefault("distress_signal", False)
    for ship_of in (state["player"], state.get("enemy")):
        for item in ship_of["systems"] if ship_of else ():
            item.setdefault("max_level", 8)
            item.setdefault("max_power", item["capacity"])
        for item in ship_of["weapons"] if ship_of else ():
            for name, value in (("last_targets", 0), ("fire_when_ready", False), ("charge_levels", 1)):
                item.setdefault(name, value)
        for item in [*ship_of["weapons"], *ship_of["drones"]] if ship_of else ():
            item.setdefault("bonus_power", 0)
        for name, value in (("weapon_slots", 3), ("drone_slots", 2)) if ship_of else ():
            ship_of.setdefault(name, value)
        if ship_of:
            ship_of.setdefault("airlocks", [])
    state["player"]["reactor"].setdefault("battery_max", 0)
    if "rows" not in state["crew_screen"]:
        listed = [member for member in state["player"]["crew"] if member["owner"] == 0 and not member["dead"]]
        rows = [{"ship": 0, **{key: member[key] for key in ("id", "name", "species")}} for member in listed]
        state["crew_screen"]["rows"] = rows + [False] * (9 - len(rows))
    state["crew_screen"].setdefault("listed", sum(1 for box in state["crew_screen"]["rows"] if box))
    marks = [{"system": item["id"], "key_pressed": 0.0, "warning": False} for item in state["player"]["systems"]]
    state["player"].setdefault(
        "power_marks", {"boxes": marks, "failed_powerup": False, "weapons_battery": 0, "drones_battery": 0}
    )
    state["player"].setdefault("drawn", "interior")  # how the last picture drew our ship (lua/observe.lua)
    if "buttons" in state["map"]:
        for name in ("next_sector", "wait", "distress"):
            state["map"]["buttons"].setdefault(name, {"active": False})
    for option in (state.get("event") or {}).get("options", ()):
        gives = dict.fromkeys(("scrap", "fuel", "missiles", "drones", "crew", "hull"), 0)
        option.setdefault("rewards", gives)
    if state.get("enemy") and "aside" in state and state["aside"]["containers"]["enemy"] is False:
        state["aside"]["containers"]["enemy"] = "5/9"
    if isinstance(state.get("aside"), dict):
        state["aside"]["dialog"] = state.get("event") is not None
    return state


def hostile(sensors):
    enemy = ship(
        hostile=True,
        name="REBEL_FAT",
        rooms=[room(0, True), room(1, True)],
        crew=[crew(0, 1, 0), crew(1, 1, 1)],
        drones=[
            {
                "slot": 0,
                "name": "COMBAT_1",
                "type": 1,
                "power": 2,
                "powered": True,
                "deployed": False,
                "dead": False,
                "destroyed_timer": 0,
            }
        ],
    )
    for theirs in enemy["weapons"]:  # the game sets the pictures' flag from the sensors before it draws the ship
        theirs["drawn_show_charge"] = sensors[3]
    state = raw_state(enemy=enemy)
    state["player"]["sensors"] = sensors
    return state


def test_a_field_added_to_the_raw_state_never_reaches_the_observation():
    state = hostile([True, True, True, True])

    def plant(value):
        if isinstance(value, dict):
            for child in list(value.values()):
                plant(child)
            value["planted_secret"] = 1
        elif isinstance(value, list):
            for child in value:
                plant(child)

    plant(state)
    assert "planted_secret" not in json.dumps(mask(state))


# the kinds of the fight record that tell what the game hides from the player (a crew member's exact
# health, its cause; a fire tile by tile, a breach section by section, an intruder; ftlenv/events.py): planted with
# every field into the raw state, none passes
HIDDEN_KINDS = ("crew", "fire_tile", "breach", "intruder")


def test_the_fight_record_s_hidden_kinds_never_reach_the_observation():
    from ftlenv import events

    state = hostile([True, True, True, True])
    secret = 987654.25
    records = {kind: dict.fromkeys(events.FIELDS[kind], secret) for kind in HIDDEN_KINDS}

    def plant(value):
        if isinstance(value, dict):
            for child in list(value.values()):
                plant(child)
            value.update({f"{kind}_record": dict(record) for kind, record in records.items()})
            value["events"] = [[kind, *record.values()] for kind, record in records.items()]
        elif isinstance(value, list):
            for child in value:
                plant(child)

    plant(state)
    seen = json.dumps(mask(state))
    assert str(secret) not in seen and "987654" not in seen
    assert not any(f'"{kind}_record":' in seen for kind in HIDDEN_KINDS)


def on_map(state, *, choosing=False, **lit):
    state.setdefault("input", {}).update(keys="map", clicks="map")
    state["map"].update(open=True, choosing_sector=choosing, buttons=buttons(**lit))
    return state


def test_the_observation_shares_nothing_with_the_raw_state():
    state = on_map(raw_state())
    before = copy.deepcopy(state)
    observation = mask(state)
    observation["player"]["crew"][0]["skills"].append(99)
    observation["map"]["locations"][0]["links"].append(99)
    observation["windows"].append("store")
    assert state == before


def test_contents_of_a_dark_room_are_unknown_not_zero():
    state = raw_state()
    state["player"]["rooms"][1].update(blacked_out=True, fires=3, breaches=1, oxygen=20)
    state["player"]["systems"][1].update(on_fire=True, breached=True, occupied=True, damage_progress=12.5)
    seen = mask(state)["player"]
    assert seen["rooms"][1]["fires"] is None
    assert seen["rooms"][1]["breaches"] is None
    assert seen["rooms"][1]["oxygen"] is None
    for key in ("on_fire", "breached", "occupied", "damage_progress"):
        assert seen["systems"][1][key] is None
    # the power bar at the bottom of the screen still shows the system's power and damage
    assert seen["systems"][1]["power"] == 1


@pytest.mark.parametrize("level", [-7.74, -10.152514457703, -250.0, 0, -0.0])
def test_room_oxygen_stays_inside_what_the_screen_can_show(level):
    """The game's stored level undershoots zero while a fire burns in a room, and the game gives that no floor
    (-10.15 seen on the game: lim-far, seed 431; a floor of -10 made a fault of it)."""
    state = raw_state()
    state["player"]["rooms"][0].update(oxygen=level, drawn_oxygen=level)
    state["player"]["rooms"][1].update(oxygen=37.5, drawn_oxygen=37.5)
    seen = mask(state)["player"]
    assert seen["rooms"][0]["oxygen"] == 0
    assert seen["rooms"][1]["oxygen"] == 11  # the sixteenth shade of red, no stripes


@pytest.mark.parametrize("level", [1000, 100.5, float("nan"), float("inf"), float("-inf"), "full", True, [0.0]])
def test_a_room_oxygen_level_the_game_does_not_produce_is_refused_not_pulled_into_range(level):
    state = raw_state()
    state["player"]["rooms"][0].update(oxygen=level, drawn_oxygen=level)
    with pytest.raises(ObservationError):
        mask(state)
    del state["player"]["rooms"][0]["drawn_oxygen"]  # as recorded before the drawn level was read
    with pytest.raises(ObservationError):
        mask(state)


def test_a_store_open_where_there_is_none_is_a_fault_that_names_it():
    state = situated("store", "store", windows=["store"], shop=no_store())
    with pytest.raises(ObservationError):  # the mask makes nothing of it either
        mask(state)
    aside = state.pop("aside")
    assert shape.fault(state, aside) == ".windows has a store open, and .shop says that there is no store here"
    assert shape.fault({**state, "windows": []}, aside) is None  # by the store's window alone
    assert (
        shape.fault(wired({**state, "shop": a_store(), "equipment": {**state["equipment"], "way": "tab"}}), aside)
        is None
    )


def test_the_digest_of_an_observation_changes_with_any_value_in_it():
    from ftlenv.visible import digest

    state = raw_state()
    before = digest(mask(state))
    assert digest(mask(copy.deepcopy(state))) == before
    state["player"]["rooms"][0].update(drawn_oxygen=95.5)  # a shade redder
    assert digest(mask(state)) != before


def test_a_visible_room_of_a_ship_without_an_oxygen_system_is_drawn_empty():
    """The game draws the floors of a ship with no oxygen system from a level of nothing (Room::lastO2). A state
    recorded before that was read has no level to give."""
    state = raw_state()
    state["player"]["rooms"][0].update(oxygen=None, drawn_oxygen=0.0)
    assert mask(state)["player"]["rooms"][0]["oxygen"] == 0
    del state["player"]["rooms"][0]["drawn_oxygen"]
    assert mask(state)["player"]["rooms"][0]["oxygen"] is None


def test_boarders_in_dark_rooms_are_not_listed_and_not_counted():
    state = raw_state()
    state["player"]["rooms"][1]["blacked_out"] = True
    state["player"]["intruders"] = 2
    state["player"]["crew"] = [crew(0, 1, 1), crew(1, 0, 0), crew(2, 1, 1), crew(3, 0, 0)]
    seen = mask(state)["player"]
    assert seen["intruder_alert"] is True
    assert "intruders" not in seen
    assert seen["boarders"] == []
    assert seen["boarders_complete"] is False
    # the player's own crew keep handles 0 and 1 whatever sits before them in the game's list
    assert [member["id"] for member in seen["crew"]] == [0, 1]


def beside(**extra):
    return {"weapons": [8000], "containers": MARKS, **extra}


def test_crew_handles_translate_back_to_the_game_index():
    state = raw_state(enemy=ship(hostile=True, crew=[]))
    state["player"]["crew"] = [crew(0, 1, 1), crew(1, 0, 0), crew(2, 1, 1), crew(3, 0, 0)]
    state["player"]["crew"][1]["on_ship"] = 1
    shown_beside = beside()
    shown = handles(state, shown_beside)
    # the place in the list is the handle the bot was given; what it stands for is the member itself
    first, second = shown.thing("crew", 0), shown.thing("crew", 1)
    assert (first.row, first.what["ship"]) == (".player.crew[1]", 1)
    assert (second.row, second.what["ship"]) == (".player.crew[3]", 0)
    assert second.what == {"name": "crew3", "species": "human", "drone": False, "ship": 0}
    assert shown.thing("crew", 2) is None and shown.thing("crew", -1) is None
    # by what it looks like, of those given (one not ours is not found, as one off the list)
    given = shown.things("crew")
    assert shown.found("crew", 1, second, given) == (second, None)
    state["player"]["crew"][3]["owner"] = 1
    assert handles(state, shown_beside).found("crew", 1, second, given) == (None, "gone")
    state["player"]["crew"][3]["owner"] = 0
    order = make({"type": "move", "crew": 1, "room": 0})
    resolve(shown, order)
    assert order.crew == Named("crew", 1, "crew", "1/9", second, (first, second))
    # a room of the ship the member stands in
    assert (order.room.table, order.room.mark) == ("player_room", "1/9")
    other = make({"type": "move", "crew": 0, "room": 0})
    resolve(shown, other)
    assert (other.room.table, other.room.mark) == ("enemy_room", "5/9")
    for crew_handle, room_handle in ((2, 0), (-1, 0), (1, 2), (1, -1)):
        with pytest.raises(NotShown, match="no such"):
            resolve(shown, make({"type": "move", "crew": crew_handle, "room": room_handle}))
    # every container must be told beside a state
    for told in (
        beside(containers={**MARKS, "map": None}),
        {},
        None,
    ):
        with pytest.raises(ObservationError):
            handles(state, told)


def test_our_crew_aboard_the_enemy_ship_have_handles_after_those_in_our_own_list():
    state = raw_state(enemy=ship(hostile=True, crew=[crew(0, 1, 0), crew(1, 0, 1), crew(2, 0, 0), crew(3, 0, 0)]))
    state["player"]["crew"] = [crew(0, 0, 0), crew(1, 1, 0), crew(2, 0, 0)]
    for place in (1, 2, 3):
        state["enemy"]["crew"][place].update(on_ship=1, name=f"away{place}")
    state["enemy"]["crew"][2]["dead"] = True
    state["input"] = {
        **(state.get("input") or {}),
        "crew_boxes": [{"ship": 1, "id": 3}, {"ship": 0, "id": 2}],
        "selected_crew": [{"ship": 1, "id": 3}, {"ship": 0, "id": 0}],
    }
    given = mask(state)["player"]["crew"]
    assert [(one["id"], one["ship"], one["name"]) for one in given] == [
        *((0, 0, "crew0"), (1, 0, "crew2")),
        *((2, 1, "away1"), (3, 1, "away3")),
    ]
    assert [(one["box"], one["selected"]) for one in given] == [(None, True), (2, False), (None, False), (1, True)]
    shown = handles(state, beside())
    rows = [thing.row for thing in shown.things("crew")]
    assert rows == [".player.crew[0]", ".player.crew[2]", ".enemy.crew[1]", ".enemy.crew[3]"]
    assert [thing.what["name"] for thing in shown.things("crew")] == [one["name"] for one in given]
    order = make({"type": "move", "crew": 3, "room": 0})
    resolve(shown, order)
    assert order.room.table == "enemy_room" and order.crew.thing.row == ".enemy.crew[3]"
    # back aboard, it has another handle, and is the one it was by what it looks like, on another ship
    was, before = shown.thing("crew", 3), shown.things("crew")
    state["player"]["crew"].insert(0, {**state["enemy"]["crew"].pop(3), "on_ship": 0, "id": 0})
    found, why = handles(state, beside()).found("crew", 3, was, before)
    assert why is None and found.row == ".player.crew[0]" and found.what["ship"] == 0


def test_what_a_handle_is_found_by_is_the_one_under_the_handle_however_handles_are_numbered(monkeypatch):
    """A table says how its handles are numbered by its entries: not by their place in the list."""
    spec = TABLES["crew"]

    def by_tens(raw):
        return [(row, {**entry, "id": 10 * entry["id"] + 5}) for row, entry in spec.entries(raw)]

    monkeypatch.setitem(TABLES, "crew", replace(spec, entries=by_tens))
    state = raw_state()
    state["player"]["crew"] = [crew(0, 0, 0), crew(1, 0, 0), crew(2, 0, 0)]
    shown = handles(state, beside())
    assert shown.thing("crew", 1) is None
    was, given = shown.thing("crew", 15), shown.things("crew")
    state["player"]["crew"].pop(0)
    found, why = handles(state, beside()).found("crew", 15, was, given)
    assert why is None and found.what["name"] == "crew1" and found.row == ".player.crew[0]"


def test_the_dead_have_no_handle_as_they_have_no_entry_in_what_the_bot_sees():
    state = raw_state()
    state["player"]["crew"] = [crew(0, 0, 0), crew(1, 0, 0), crew(2, 0, 0)]
    state["player"]["crew"][1]["dead"] = True
    shown = handles(state, beside())
    assert [shown.thing("crew", handle).row.place for handle in (0, 1)] == [0, 2]
    assert shown.thing("crew", 2) is None
    assert [member["id"] for member in mask(state)["player"]["crew"]] == [0, 1]
    assert [thing.what["name"] for thing in shown.things("crew")] == ["crew0", "crew2"]


def given_entries(observation):
    """table -> the entries of the observation the bot reads its handles from."""
    return {
        "option": observation["event"]["options"],
        "system": observation["player"]["systems"],
        "weapon": observation["player"]["weapons"],
        "drone": observation["player"]["drones"],
        "box": observation["equipment"],
        "crew": observation["player"]["crew"],
        "crew_row": observation["crew_screen"]["rows"] or [],
        "player_room": observation["player"]["rooms"],
        "enemy_room": observation["enemy"]["rooms"],
        "door": observation["player"]["doors"],
        "airlock": observation["player"]["airlocks"],
        "beacon": observation["map"]["locations"],
        "sector": observation["map"]["sectors"],
        "store_item": observation["shop"]["items"],
    }


def test_every_field_the_bot_reads_beside_a_handle_is_held_or_said_why_not():
    options = [{"index": 0, "text": "ok", "enabled": True, "kind": 0}, {"index": 1, "text": "ok", "enabled": True}]
    state = wired(hostile([True, True, True, True]))
    state["event"] = {"text": "?", "options": options}
    state["shop"] = a_store()
    drone = {"type": 1, "power": 1, "powered": False, "bonus_power": 0, "deployed": False, "dead": False}
    state["player"]["drones"] = [{"slot": 0, "name": "COMBAT_1", **drone, "destroyed_timer": 0.0}]
    state["player"].update(doors=[door(0, 0, 1)], airlocks=[door(0, 1, -1)])
    base = copy.deepcopy(state)
    seen = given_entries(mask(wired(state)))
    assert set(seen) == set(TABLES) == {table for kind in HANDLES.values() for table in tables_of(kind)}
    for name, table in TABLES.items():
        state = copy.deepcopy(base)
        if name in ("sector", "beacon"):
            on_map(state, choosing=name == "sector")
            seen[name] = mask(state)["map"]["sectors" if name == "sector" else "locations"]
        shown = handles(state, state["aside"])
        assert seen[name], name
        for entry in seen[name]:
            assert set(entry) == {*table.what, *table.stands} and not {*table.what} & {*table.stands}, name
            thing = shown.thing(name, entry[table.handle])  # the same entry the mask gives, by the same handle
            assert all(thing.what[field] == entry[field] for field in table.what if name != "option"), name
        assert all(why for why in table.stands.values())


def tables_of(kind):
    return (kind,) if isinstance(kind, str) else tuple(kind[1].values())


def test_a_sectors_name_is_shown_where_one_is_where_one_was_and_where_one_can_go_next():
    state = raw_state()
    on_map(state, choosing=True)
    sectors, here = state["map"]["sectors"], state["map"]["current_sector"]
    for one in sectors:
        one["visited"] = False

    def named():
        return {one["id"] for one in mask(state)["map"]["sectors"] if one["type"] is not None}

    assert named() == {here, *sectors[here]["links"]} and len(named()) < len(sectors)
    last = (set(range(len(sectors))) - named()).pop()
    sectors[last]["visited"] = True
    assert last in named()
    sectors[last]["visited"] = False
    state["map"]["current_sector"] = None  # a secret sector is none of them
    assert named() == set()


def test_what_a_handle_stands_for_is_held_by_what_says_which_thing_it_is():
    state = wired(hostile([True, True, True, True]))
    shown = handles(state, state["aside"])
    (weapon,) = held("weapon", shown.thing("weapon", 0))  # (and no number: Table.together)
    assert weapon["path"] == ".player.weapons[0]" and weapon["want"]["name"] == "LASER_BURST_2"
    assert not {"powered", "charge", "targets", "autofire"} & {*weapon["want"], *weapon["lacks"]}
    (row,) = held("crew", shown.thing("crew", 1))
    # what makes the row an entry is held with what the entry says
    looks = {"name": "crew1", "species": "human", "drone": False}
    assert row["want"] == {**looks, "owner": 0, "dead": False, "on_ship": 0}
    assert row["path"] == ".player.crew[1]" and "while" not in row
    (room,) = held("player_room", shown.thing("player_room", 1))
    assert room["lacks"] == ["system"]  # a room with no system must go on having none
    # a beacon as the entry gives it: whether it was visited and not how often, its labels where it has
    # any, and nothing of what the entry does not say (the raw flags the labels are made from, a quest's name)
    on_map(state)
    (beacon,) = held("beacon", shown.thing("beacon", 1))
    unlabelled = {"store", "distress", "quest", "known"}
    assert not unlabelled & {*beacon["want"], *beacon["lacks"], *beacon["as"]}
    assert beacon["want"]["visited"] is False and beacon["as"] == {"visited": ">0"}
    state["map"]["locations"][1]["known"] = True
    (beacon,) = held("beacon", handles(state, state["aside"]).thing("beacon", 1))
    assert beacon["as"] == {"visited": ">0", "store": "some", "distress": "some", "quest": "some"}
    labels = {name: beacon["want"][name] for name in ("store", "distress", "quest")}
    assert labels == {"store": True, "distress": False, "quest": False}
    # while one of these holds the labels are shown, else no label is there to be compared
    shown_while = [("known", "true"), (".map.revealed", "true"), ("visited", ">0")]
    row = ".map.locations[1]"
    one_of = [{"path": p if p[0] == "." else f"{row}.{p}", "as": form} for p, form in shown_while]
    assert beacon["while"] == [{"fields": ["store", "distress", "quest"], "holds": {"any": one_of}}]
    # a sector's name where the bot reads it, and a dialog's rewards field by field
    on_map(state, choosing=True)
    (near,), (far,) = (held("sector", shown.thing("sector", number)) for number in (1, 2))
    assert "type" in near["want"] and "type" not in {*far["want"], *far["lacks"]}
    gives = dict.fromkeys(("scrap", "fuel", "missiles", "drones", "crew", "hull"), 0)
    state["event"] = {
        "text": "?",
        "options": [{"index": 0, "text": "ok", "enabled": True, "kind": 0, "rewards": gives}],
    }
    option, rewards = held("option", handles(state, state["aside"]).thing("option", 0))
    assert option["path"] == ".event.options[0]" and "rewards" not in option["want"]
    assert rewards == {"path": ".event.options[0].rewards", "want": gives, "lacks": ["weapon", "drone", "augment"]}


def test_a_store_box_is_held_by_what_the_screen_draws_of_it_and_a_box_of_the_ships_while_it_is_drawn():
    state = wired(situated(shop=a_store()))
    shown = handles(state, state["aside"])
    drawn = {"id": 4, "kind": "system", "page": 1, "name": "drones", "system": 4, "price": 70, "free": "COMBAT_1"}
    (box,) = held("store_item", shown.thing("store_item", 4))
    assert box["path"] == ".shop.boxes[4]" and box["want"] == drawn and not box["lacks"]
    on_sale = {"path": ".shop.boxes[4].on_sale", "as": "true"}
    assert box["while"] == [{"fields": ["name", "system", "price", "free"], "holds": on_sale}]
    (gone,) = held("store_item", shown.thing("store_item", 1))  # sold out: nothing of what it was is told or held
    assert gone["want"] == {"id": 1, "kind": "weapon", "page": 1} and not gone["lacks"] and "while" not in gone
    (own,) = held("box", shown.thing("box", 0))
    assert own["path"] == ".equipment.boxes[0]" and own["want"]["drawn"] is True


def test_a_number_that_says_which_thing_one_is_never_says_it_of_two():
    """A thing the bot was given is never looked up by what two things can share (found in another lane: two
    entries alike at the decision, one of them gone at the request, and the other answers for it). A number
    told twice in a list is a state the bridge cannot have given, a fault where it is received; and two
    entries of one handle are none."""
    state = wired(raw_state())
    assert shape.fault(state, state["aside"]) is None
    for name in ("player", "enemy"):
        twice = wired(hostile([True, True, True, True]))
        assert shape.fault(twice, twice["aside"]) is None
        twice[name]["crew"][1]["number"] = twice[name]["crew"][0]["number"]
        assert shape.fault(twice, twice["aside"]) == f".{name}.crew names two things 654321"
    state["player"]["weapons"].append({**state["player"]["weapons"][0], "slot": 1})
    assert "names two things 8000" in shape.fault(state, {**state["aside"], "weapons": [8000, 8000]})
    state = wired(raw_state())
    state["player"]["systems"][1]["id"] = 0
    assert ".player.systems names two things 0" in shape.fault(state, state["aside"])
    with pytest.raises(ObservationError, match="two entries"):
        handles(state, state["aside"]).thing("system", 0)
    for name, table in (("rooms", "player_room"), ("crew", "crew"), ("weapons", "weapon")):
        state = wired(raw_state())
        rows = state["player"][name]
        rows.append(copy.deepcopy(rows[0]))  # the same handle and the same thing to look at, once more
        fault = shape.fault(state, {**state["aside"], "weapons": [1, 2]})
        assert "not its place" in fault, table


@pytest.mark.parametrize(
    ("sensors", "sees_power", "sees_charge"),
    [
        ([True, False, False, False], False, False),
        ([True, True, False, False], False, False),
        # the game's capability 4 (weapon charge) needs sensor power above 2, capability 3 (power use) above 3
        ([True, True, False, True], False, True),
        ([True, True, True, True], True, True),
    ],
)
def test_enemy_power_and_weapon_charge_follow_the_sensor_level(sensors, sees_power, sees_charge):
    enemy = mask(hostile(sensors))["enemy"]
    assert (enemy["systems"][0]["power"] is not None) is sees_power
    assert (enemy["weapons"][0]["charge"] is not None) is sees_charge
    assert (enemy["weapons"][0]["powered"] is not None) is sees_charge


def test_a_crew_member_s_number_in_the_record_never_reaches_the_observation():
    state = hostile([True, True, True, True])
    assert all(any("number" in member for member in state[key]["crew"]) for key in ("player", "enemy"))
    assert "65432" not in str(mask(state))


def test_the_enemy_interior_stays_hidden_without_sight():
    enemy = mask(hostile([True, False, False, False]))["enemy"]
    assert enemy["crew"] == []
    assert enemy["crew_complete"] is False
    assert enemy["drones"] == []  # an undeployed drone is not seen
    assert "evasion" not in enemy
    assert "charge" not in enemy["shields"]  # how long until the shield returns is not shown


def test_a_visible_enemy_crew_member_shows_no_skills_and_no_index():
    state = hostile([True, True, False, False])
    state["enemy"]["rooms"][0]["blacked_out"] = False
    member = mask(state)["enemy"]["crew"][0]
    assert "skills" not in member
    assert "id" not in member
    assert "name" not in member
    assert member["health"] == 100


def test_an_unvisited_unknown_beacon_does_not_say_what_is_there():
    there = mask(on_map(raw_state()))["map"]["locations"][1]
    assert there["store"] is None
    assert "event_name" not in there
    assert there["exit"] is True


def test_sector_types_are_known_only_for_sectors_in_reach_or_visited():
    sectors = mask(on_map(raw_state(), choosing=True))["map"]["sectors"]
    assert [sector["type"] for sector in sectors] == ["CIVILIAN_SECTOR", "PIRATE_SECTOR", None]


def test_shots_show_where_they_are_not_where_they_will_land():
    state = hostile([True, False, False, False])
    state["space"]["projectiles"] = [
        {
            "position": {"x": 60, "y": -695},
            "target": {"x": 70, "y": 227},
            "owner": 1,
            "space": 1,
            "destination": 0,
            "type": 1,
            "damage": 2,
            "ion": 0,
            "missed": False,
            "dead": False,
        }
    ]
    shot = mask(state)["projectiles"][0]
    assert shot == {"position": {"x": 60, "y": -695}, "owner": 1, "space": 1, "type": 1}


def test_internal_counters_and_the_seed_do_not_pass():
    observation = mask(raw_state())
    for key in ("frame", "sim_frames", "rng", "seed", "tick"):
        assert key not in observation
    assert observation["time"] == 10.0


def test_a_failed_reading_is_refused_instead_of_guessed():
    state = raw_state(errors=["rooms: something went wrong"])
    with pytest.raises(ObservationError):
        mask(state)
    state = raw_state()
    del state["player"]["rooms"]
    with pytest.raises(ObservationError):
        mask(state)
    state = raw_state()
    state["player"]["sensors"] = [True, False]
    with pytest.raises(ObservationError):
        mask(state)


def test_a_room_with_an_unreadable_visibility_flag_counts_as_dark():
    state = raw_state()
    state["player"]["rooms"][0]["blacked_out"] = None
    state["player"]["rooms"][0]["fires"] = 2
    assert mask(state)["player"]["rooms"][0]["fires"] is None


def test_before_the_game_starts_there_is_nothing_to_see():
    assert mask({"started": False}) == {"version": VERSION, "started": False}


def upgradable_state():
    """A state read with the upgrade screen (made-up prices: the game's own stay out of the repository)."""
    state = raw_state(upgrade_button={"x": 1, "y": 2, "w": 3, "h": 4, "active": True})
    state["player"]["systems"][0].update(max_level=8, upgrade_cost=7)
    state["player"]["systems"][1].update(capacity=3, max_level=3, upgrade_cost=None)
    state["player"]["reactor"]["upgrade_cost"] = 11
    return state


def test_the_upgrade_screen_passes_by_name():
    seen = mask(upgradable_state())
    assert seen["upgrades_allowed"] is True
    shields, weapons = seen["player"]["systems"]
    assert (shields["max_level"], shields["upgrade_cost"]) == (8, 7)
    assert (weapons["max_level"], weapons["upgrade_cost"]) == (3, None)
    assert seen["player"]["reactor"]["upgrade_cost"] == 11
    # nothing else of the button (its place on the screen) reaches the bot
    assert "upgrade_button" not in seen


def test_a_state_read_without_the_upgrade_screen_gives_unknown():
    seen = mask(raw_state())
    assert seen["upgrades_allowed"] is None
    assert all(s["max_level"] is None and s["upgrade_cost"] is None for s in seen["player"]["systems"])
    assert seen["player"]["reactor"]["upgrade_cost"] is None


def situated(keys="ship", clicks="ship", rclicks=None, **extra):
    """A state that says where input goes and what the JUMP button tells (visible.refusal)."""
    state = raw_state(
        input={
            "keys": keys,
            "clicks": clicks,
            "rclicks": clicks if rclicks is None else rclicks,
            "armed_slot": -1,
            "armed": False,
            "selected_crew": [],
            "crew_boxes": [{"ship": 0, "id": 0}, {"ship": 0, "id": 1}],
        },
        jump_key={"engines": True, "pilot": True},
        ftl_button={"active": True},
        **{"out_of_fuel": False, **extra},
    )
    state["player"]["ftl_charge"] = state["player"]["ftl_charge_max"]
    return wired(state)


def with_doors(buttons=True, **extra):
    """A situated state of a ship with a doors system, a door between its rooms and an airlock."""
    state = situated(door_buttons={"open": buttons, "close": buttons} if buttons is not None else False, **extra)
    state["player"]["systems"].append(system(DOORS, 1, name="doors", subsystem=True, max_level=3))
    state["player"]["doors"] = [door(0, 0, 1)]
    state["player"]["airlocks"] = [door(0, 1, -1, open=True)]
    state["player"]["power_marks"]["boxes"].append({"system": DOORS, "key_pressed": 0.0, "warning": False})
    return state


def test_a_state_read_without_where_input_goes_gives_unknown_not_refused():
    assert mask(raw_state())["can"] is None


def test_at_peace_with_the_drive_charged_the_ship_takes_orders_and_the_map_opens():
    can = mask(situated())["can"]
    assert can == {
        "power_up": True,
        "power_down": True,
        "aim": False,  # no enemy ship
        "move": True,
        "move_aboard": False,
        "choose": False,  # no dialog
        "jump": False,
        "open_sector_map": False,
        "next_sector": False,  # not at the exit beacon
        "wait": False,  # fuel left
        "close": True,  # nothing to close
        "dismiss": True,  # the crew screen's key reaches the ship, and more than one of ours is aboard
        "lockdown": True,  # the crew key and the lockdown key reach the ship
        "distress_signal": False,  # fuel left: the distress button is off
        "save_stations": True,  # their keys reach the ship
        "return_stations": True,
        "store_open": False,  # no store here
        "buy": False,
        "sell": False,
        "weapon_power_on": True,
        "weapon_power_off": True,
        "drone_power_on": True,
        "drone_power_off": True,
        "hold_fire": True,
        "aim_self": True,
        "reorder_weapon": True,
        "reorder_drone": True,
        "equip": True,
        "cloak": False,
        "battery": False,
        "teleport_send_arm": False,
        "teleport_return_arm": False,
        "teleport_target": False,
        "hacking_arm": False,
        "hacking_target": False,
        "hacking_pulse": False,
        "mind_arm": False,
        "mind_disarm": False,
        "mind_target": False,
        "mind_target_self": False,
        "leave_crew": False,
        "open_leave_crew": False,
        "door": False,  # no doors system
        "open_all": False,
        "close_all": False,
        "open_map": True,  # the drive charged, the map closed
        "advance": True,  # nothing stands in the way of game time
        "advance_frame": True,
        "aim_first": None,  # the picks of the loop that asks: it holds none here
        "aim_cancel": None,
    }


def test_while_the_ship_jumps_no_key_or_click_reaches_it():
    state = situated(keys="nowhere: the ship is jumping", clicks="nowhere: the ship is jumping")
    can = mask(state)["can"]
    assert not any(can[name] for name in ("power_up", "power_down", "move", "jump", "choose"))


def test_the_store_the_game_opened_on_arriving_is_shown_only_once_the_ship_has_jumped_in():
    """The game opens the store as the ship arrives (CommandGui::SetStore). At a beacon whose dialog does not come
    again the store is then the first open window while the ship still jumps in: the game draws no window
    (CommandGui::RenderStatic 0x4fded8) and hands the pointer to none (CommandGui::OnLoop 0x4fee5e). Seen on the
    game (lim-far, seed 433): the equipment tab's button never took the pointer, a fault of the frame's."""
    jumping = in_store()
    jumping["input"].update(keys="nowhere: the ship is jumping", rclicks="nowhere: the ship is jumping")
    jumping["jumping"] = jumping["player"]["jumping"] = True
    assert jumping["equipment"]["way"] == "tab" and jumping["input"]["clicks"] == "store"
    seen = seen_jumping = mask(jumping)
    assert seen["windows"] == [] and seen["shop"] is None and seen["equipment"] is None
    said = {name for name, can in seen["can"].items() if can}
    assert said == {"advance", "advance_frame", "close"}  # (close: nothing shown to close, done as it stands)
    assert refusal(jumping, "equip") == "input goes to nowhere: the ship is jumping"  # as by the key: one reason
    for way in ("shown", "tab"):  # whichever tab the window shows: the pointer goes to none
        jumping["equipment"]["way"] = way
        assert equipment_block(jumping) is not None
    # what must still be shown: the same store once the ship has jumped in, and the store behind the arrival's dialog
    arrived = in_store()
    seen = mask(arrived)
    assert seen["windows"] == ["store"] and seen["shop"]["open"] and seen["can"]["equip"] and seen["can"]["buy"]
    behind = in_store()
    behind["input"].update(keys="nowhere: the ship is jumping", clicks="choice", rclicks="nowhere: the ship is jumping")
    behind["windows"] = ["choice", "store"]
    behind["jumping"] = behind["player"]["jumping"] = True
    # the arrival's dialog with the store behind it, the ship still jumping in: neither is drawn yet, neither named
    assert behind.get("event") is None and mask(behind) == seen_jumping
    behind["jumping"] = behind["player"]["jumping"] = False
    behind["input"].update(keys="choice", rclicks="choice")
    behind["event"] = {"text": "?", "options": [{"index": 0, "text": "ok", "enabled": True, "kind": 0}]}
    assert mask(behind)["windows"] == ["choice"]  # the ship in: the dialog, and nothing of the store behind it


def test_an_open_dialog_takes_the_keys_and_holds_the_map():
    state = situated(keys="choice", clicks="choice", windows=["choice"])
    state["event"] = {"text": "?", "options": [{"index": 0, "text": "ok", "enabled": True, "kind": 0}]}
    can = mask(state)["can"]
    assert can["choose"] is True
    assert (can["jump"], can["power_up"], can["close"]) == (False, False, True)


def test_a_charging_drive_or_a_broken_pilot_holds_the_map():
    charging = situated()
    charging["player"]["ftl_charge"] = 10.0
    assert mask(charging)["can"]["jump"] is False
    no_pilot = situated()
    no_pilot["jump_key"]["pilot"] = False
    assert mask(no_pilot)["can"]["jump"] is False


def test_a_cloaked_enemy_cannot_be_aimed_at_unless_our_crew_is_aboard():
    state = hostile([True, True, False, False])
    state.update(situated())
    state["enemy"] = hostile([True, True, False, False])["enemy"]
    state["enemy"]["cloaked"] = True
    assert mask(state)["can"]["aim"] is False
    state["enemy"]["crew"].append(crew(2, 0, 1))
    state["enemy"]["player_crew_aboard"], state["enemy"]["player_crew_count"] = True, 1  # as the game counts
    seen = mask(state)["can"]
    assert seen["aim"] is True
    assert seen["jump"] is False  # the game would ask to leave them


def test_a_hostile_ship_drawn_without_its_floor_gives_no_room_and_of_a_ship_that_is_no_enemy_the_flag_alone_is_asked():
    """The frame the cloak comes on: the flag still down, the floor already not drawn (visible.rooms_withheld). A ship
    that is not hostile is drawn without its floor whatever its cloak, so its picture says nothing of the cloak."""
    from ftlenv.visible import rooms_withheld

    state = hostile([True, True, False, False])
    state.update(situated())
    state["enemy"] = hostile([True, True, False, False])["enemy"]
    assert mask(state)["can"]["aim"] is True
    state["enemy"].update(drawn="hull", destinations=False)
    assert state["enemy"]["cloaked"] is False and mask(state)["can"]["aim"] is False
    state["enemy"].update(drawn="jump")
    assert mask(state)["can"]["aim"] is False
    neutral = {**state["enemy"], "hostile": False, "drawn": "hull"}
    assert rooms_withheld(neutral) is False
    assert rooms_withheld({**neutral, "cloaked": True}) is True
    assert rooms_withheld({**neutral, "cloaked": True, "player_crew_aboard": True}) is False


def test_our_crew_aboard_is_what_the_game_counts_a_boarding_drone_lets_aim_and_not_hold_the_jump():
    # the cloak asks bContainsPlayerCrew, the jump key CountPlayerCrew, which leaves drones out
    state = hostile([True, True, False, False])
    state.update(situated())
    state["enemy"] = hostile([True, True, False, False])["enemy"]
    state["enemy"]["cloaked"] = True
    state["enemy"]["crew"].append(crew(2, 0, 1, drone=True))
    state["enemy"]["player_crew_aboard"], state["enemy"]["player_crew_count"] = True, 0
    seen = mask(state)["can"]
    assert (seen["aim"], seen["open_map"]) == (True, True)


def test_an_armed_weapon_takes_the_right_click_so_no_crew_order_can_be_given():
    state = situated(rclicks="disarm")
    state["input"]["armed_slot"] = 0
    seen = mask(state)
    assert seen["can"]["move"] is False
    assert [w["armed"] for w in seen["player"]["weapons"]] == [True]


def test_the_crew_list_place_and_the_selection_are_shown_for_our_crew():
    state = situated()
    state["input"]["selected_crew"] = [{"ship": 0, "id": 1}]
    state["input"]["crew_boxes"] = [{"ship": 0, "id": 1}, {"ship": 0, "id": 0}]
    crew_seen = mask(state)["player"]["crew"]
    assert [(m["id"], m["box"], m["selected"]) for m in crew_seen] == [(0, 2, False), (1, 1, True)]
    assert all(m["box"] is None and m["selected"] is None for m in mask(raw_state())["player"]["crew"])


def test_out_of_fuel_at_the_exit_beacon_the_map_offers_waiting_and_neither_the_next_sector_nor_a_jump():
    # shown on the game (seed 213, the fuel set to 0 at the exit beacon): the map lights WAIT, turns
    # the next-sector button off and selects no beacon
    state = situated()
    state["player"]["fuel"] = 0
    state["map"]["here"] = 1
    on_map(state, wait=True)
    can = mask(state)["can"]
    assert (can["wait"], can["next_sector"], can["jump"]) == (True, False, False)
    state["player"]["fuel"] = 1
    on_map(state, next_sector=True)
    can = mask(state)["can"]
    assert (can["wait"], can["next_sector"], can["jump"]) == (False, False, True)
    assert can["open_sector_map"] is True


def test_the_open_map_is_judged_by_its_buttons_and_the_sector_choice_takes_no_beacon():
    state = situated(keys="map", clicks="map")
    state["map"].update(open=True, choosing_sector=False, waiting=False, here=1)
    state["map"]["buttons"] = buttons(next_sector=True)
    can = mask(state)["can"]
    assert (can["next_sector"], can["wait"], can["jump"]) == (False, False, True)
    assert can["open_sector_map"] is True
    state["map"]["choosing_sector"] = True  # shown on the game: the sector choice selects no beacon
    can = mask(state)["can"]
    assert (can["next_sector"], can["wait"], can["jump"]) == (True, False, False)


def test_while_a_wait_runs_the_map_offers_nothing_and_cannot_be_closed():
    state = situated(keys="map", clicks="map")
    state["player"]["fuel"] = 0
    state["map"].update(open=True, choosing_sector=False, waiting=True)
    state["map"]["buttons"] = buttons()
    can = mask(state)["can"]
    assert not any(can[name] for name in ("jump", "next_sector", "wait", "close"))


def test_a_wait_turns_both_buttons_off_also_on_a_map_that_is_closed():
    # StarMap::OnLoop sets them when the map opens: neither while a wait runs, whatever else holds
    for fuel, boss in ((1, False), (0, False), (0, True), (1, True)):
        state = situated()
        state["player"]["fuel"] = fuel
        state["map"].update(here=1, waiting=True, boss_level=boss, enemy_ship=False)
        assert map_buttons(state) == {"next_sector": False, "wait": False}
        state["map"]["waiting"] = False
        assert map_buttons(state) == {"next_sector": False, "wait": False}


def test_what_escape_closes_is_the_first_of_the_games_order_of_what_is_shown():
    # CommandGui::KeyDown's branch for Escape (0x4fd6b0): the leave-crew dialog, the store, the star map,
    # the options, the ship screens, the menu; no question about the event dialog
    def closes(keys="ship", clicks="ship", **changes):
        state = situated(keys=keys, clicks=clicks)
        for name, value in changes.items():
            (state["map"] if name in state["map"] else state)[name] = value
        return escape_closes(state)[0], escape_closes(state)[1] is None

    assert closes(clicks="leave_crew", windows=["leave_crew"], open=True) == ("leave_crew", True)
    assert closes(clicks="store", windows=["equipment", "store"], open=True) == ("store", True)
    assert closes(clicks="options", windows=["options"], open=True) == ("map", True)
    # the map's own bOpen alone (0x4fd712); the sector choice does not stand without it (StarMap::Close
    # takes both flags down, 0x614df3 and 0x614df7)
    assert closes(clicks="options", windows=["options"], open=False, choosing_sector=True) == ("options", True)
    assert closes(clicks="ship_screens", windows=["ship", "upgrades"]) == ("ship", True)
    assert closes(clicks="menu", windows=["menu"]) == ("menu", True)
    assert closes(clicks="choice", windows=["choice"], keys="choice") == (None, False)  # it would open the menu
    # (the store it would close there is not shown: CloseWindows asks nothing to be closed behind a dialog)
    assert closes(clicks="choice", windows=["choice", "store"], keys="choice") == (None, False)
    assert closes(clicks="store", windows=["store"], open=True, waiting=True) == ("store", True)
    assert closes(clicks="map", open=True, waiting=True) == ("map", False)  # StarMap::Close returns at once (0x614d70)
    # the menu's controls screen takes Escape ahead of all of them (0x537e20)
    for keys in ("write_error", "gameover", "input", "menu", "nowhere: the ship is jumping"):
        assert closes(clicks="store", windows=["store"], keys=keys) == (None, False)
    assert closes(clicks="store", windows=["store"], gameover=True) == (None, False)


@pytest.mark.parametrize(
    "windows, clicks, shown",
    [
        ([], "ship", []),
        (["choice"], "choice", ["choice"]),
        (["store"], "store", ["store"]),
        (["equipment", "store"], "store", ["equipment", "store"]),
        (["ship", "upgrades"], "ship_screens", ["ship", "upgrades"]),
        (["crew", "ship"], "ship_screens", ["crew", "ship"]),
        (["equipment", "ship"], "ship_screens", ["equipment", "ship"]),
        (["choice", "store"], "choice", ["choice"]),  # the arrival at a store with an event
        (["leave_crew"], "leave_crew", ["leave_crew"]),
        # seen in no record: what is not known to be drawn is not named
        (["equipment", "store"], "choice", []),
        (["choice", "ship", "upgrades"], "choice", ["choice"]),
        (["leave_crew", "store"], "leave_crew", ["leave_crew"]),
        (["menu", "options"], "options", ["options"]),
        (["store"], "map", []),
        (["choice", "gameover"], "gameover", ["gameover"]),
        (["write_error"], "write_error", ["write_error"]),
    ],
)
def test_a_window_the_screen_does_not_draw_is_not_named(windows, clicks, shown):
    state = situated("ship", clicks, windows=windows)
    assert shown_windows(state) == shown == mask(state)["windows"]
    assert "a window is open: " + ", ".join(shown) == upgrade_block(state) if shown else True


def test_an_open_star_map_is_something_to_close():
    state = situated(keys="map", clicks="map")
    state["map"].update(open=True, choosing_sector=False, waiting=False)
    state["map"]["buttons"] = buttons()
    assert mask(state)["can"]["close"] is True


def test_in_the_last_sector_wait_is_lit_only_without_an_enemy_ship_or_without_fuel():
    # StarMap::OnLoop: in the last sector (bossLevel) the next-sector button is off, and WAIT is lit
    # with no enemy ship there (bEnemyShip) or with no fuel
    state = situated()
    state["map"].update(here=1, boss_level=True, enemy_ship=False)
    can = mask(on_map(state, wait=True))["can"]
    assert (can["wait"], can["next_sector"]) == (True, False)
    state["map"]["enemy_ship"] = True
    on_map(state)
    can = mask(state)["can"]
    assert (can["wait"], can["next_sector"]) == (False, False)
    state["player"]["fuel"] = 0
    assert mask(on_map(state, wait=True))["can"]["wait"] is True


def test_in_a_secret_sector_the_current_sector_is_none_of_the_list_and_the_button_is_lit_at_the_exit():
    # StarMap::StartSecretSector makes the secret sector, not one of StarMap::sectors, the current one
    state = situated()
    on_map(state, next_sector=True)
    state["map"].update(here=1, secret_sector=True)
    del state["map"]["current_sector"]
    seen = mask(state)
    assert (seen["map"]["secret_sector"], seen["map"]["current_sector"]) == (True, None)
    assert seen["can"]["next_sector"] is True
    assert seen["map"]["sectors"] is None


# ---- the crew's own (mask version 12) ----


def own_crew(number, rows=None, **changes):
    """A state with `number` of ours aboard and a crew screen of their rows (or of `rows`)."""
    state = situated(**changes)
    state["player"]["crew"] = [{**crew(n, 0, 0), "name": f"crew{n}"} for n in range(number)]
    state["input"]["crew_boxes"] = [{"ship": 0, "id": n} for n in range(number)]
    rows = [row(n) for n in range(number)] if rows is None else rows
    state["crew_screen"].update(counted=number, listed=sum(1 for box in rows if box), rows=rows)
    return state


def row(place, ship=0, name=None, species="human"):
    return {"ship": ship, "id": place, "name": name or f"crew{place}", "species": species}


AWAY, WAITS = row(0, 1, "Away", "crystal"), row(17, -1, "Waits")


def held_open(number=9):
    """The ship has more crew than it takes: the game holds the crew screen open."""
    state = own_crew(number, windows=["crew", "ship"], keys="ship_screens", clicks="ship_screens")
    state["crew_screen"].update(locked=True, full=True, over_full=True)
    return state


def test_the_rows_of_the_crew_screen_are_names_species_and_the_handles_of_those_aboard():
    state = own_crew(3, [row(0), row(2), False, AWAY, WAITS])
    state["player"]["crew"][1].update(owner=1)  # an intruder takes a place in the list, not a handle
    assert mask(state)["crew_screen"] == {
        "open": False,
        "locked": False,
        "rows": [  # an empty row is none: the handle is the place among those given
            {"row": 0, "name": "crew0", "species": "human", "crew": 0},
            {"row": 1, "name": "crew2", "species": "human", "crew": 1},
            {"row": 2, "name": "Away", "species": "crystal", "crew": None},
            {"row": 3, "name": "Waits", "species": "human", "crew": None},
        ],
    }
    # ours aboard the enemy ship, by its place in that ship's list: the handle after those aboard ours
    state = own_crew(
        2, [row(0), row(1), row(2, 1, "Away", "crystal"), row(0, 1)], enemy=hostile([True, True, True, True])["enemy"]
    )
    state["enemy"]["crew"].append({**crew(2, 0, 1), "name": "Away", "species": "crystal"})
    assert [r["crew"] for r in mask(state)["crew_screen"]["rows"]] == [0, 1, 2, None]
    assert [(m["id"], m["name"]) for m in mask(state)["player"]["crew"]][2:] == [(2, "Away")]
    # place 0 of the enemy's list, place 0 of the waiting: neither is our member 0
    state = own_crew(1, [row(0), row(0, 1), row(0, -1)])
    assert [r["crew"] for r in mask(state)["crew_screen"]["rows"]] == [0, None, None]


def test_the_rows_are_given_where_the_crew_screen_is_open_or_one_input_opens_it_and_nowhere_else():
    opened = held_open()
    on_a_tab = own_crew(2, windows=["ship", "upgrades"], keys="ship_screens", clicks="ship_screens")
    for state in (own_crew(1), opened, on_a_tab):
        assert mask(state)["crew_screen"]["rows"][0]["name"] == "crew0"
    assert mask(opened)["crew_screen"]["open"] is mask(opened)["crew_screen"]["locked"] is True
    store = own_crew(1, shop=a_store(), windows=["store"], keys="store", clicks="store")
    danger = own_crew(1, upgrade_button={"x": 1, "y": 2, "w": 3, "h": 4, "active": False})
    elsewhere = own_crew(1, keys="input")
    locked_tab = own_crew(2, windows=["ship", "upgrades"], keys="ship_screens", clicks="ship_screens")
    locked_tab["crew_screen"]["locked"] = True
    opening = held_open()  # by the game: the ship screens are not yet around it
    opening["windows"] = ["crew"]
    covered = held_open()
    covered["windows"] = ["store", "crew", "ship"]
    covered["shop"] = a_store()
    covered["input"].update(keys="store", clicks="store")
    jumping = held_open()
    jumping["jumping"] = True
    for state in (store, danger, elsewhere, locked_tab, opening, covered, jumping):
        assert mask(state)["crew_screen"]["rows"] is None
    # what the screen says besides its rows is said while it is open alone
    assert mask(locked_tab)["crew_screen"]["locked"] is mask(opening)["crew_screen"]["open"] is False


# What can stand in front of the ship screens: the windows open with it, where its input goes, and what of the
# state besides is its own.
IN_FRONT = {
    "dialog": (["choice"], "choice", {"event": {"text": "?", "options": []}}),
    "store": (["store"], "store", {}),
    "star map": ([], "map", {}),
    "end of the run": (["gameover"], "gameover", {"gameover": True}),
}


def in_front(name, behind=("crew", "ship")):
    """Too many crew and a window in front, with `behind` open behind it: the crew screen and the ship screens
    around it, as the game opens them there one and two loops after it counts the crew (seen behind a dialog).
    The ship has doors: what is given of them goes by the windows too (doors_hidden)."""
    windows, goes, extra = IN_FRONT[name]
    state, doors = own_crew(9, windows=sorted([*windows, *behind]), keys=goes, clicks=goes, **extra), with_doors()
    state["door_buttons"] = doors["door_buttons"]
    state["player"].update({part: doors["player"][part] for part in ("systems", "doors", "airlocks", "power_marks")})
    state["crew_screen"].update(locked=True, full=True, over_full=True)
    if name == "star map":
        state["map"].update(open=True, choosing_sector=False, waiting=False, buttons=buttons())
    return state


@pytest.mark.parametrize("name", IN_FRONT)
def test_a_crew_screen_open_behind_another_window_is_not_said_open_nor_locked(name):
    behind, without = in_front(name), in_front(name, behind=())
    assert {"crew", "ship"} <= set(behind["windows"]) and behind["crew_screen"]["locked"] is True
    seen = mask(behind)
    assert not {"crew", "ship"} & set(seen["windows"])
    assert (seen["crew_screen"]["open"], seen["crew_screen"]["locked"]) == (False, False)
    # the bot is given the same with them behind the window as without: nothing tells that they are there
    assert seen == mask(without)


def test_the_crew_screen_is_said_open_where_the_windows_given_name_it_with_the_ship_screens():
    tab = own_crew(2, windows=["ship", "upgrades"], keys="ship_screens", clicks="ship_screens")
    opening = held_open()
    opening["windows"] = ["crew"]
    states = [held_open(), tab, opening, own_crew(2), *(in_front(name) for name in IN_FRONT)]
    states += [in_front(name, behind=()) for name in IN_FRONT]
    for state in states:
        seen = mask(state)
        assert seen["crew_screen"]["open"] is ({"crew", "ship"} <= set(seen["windows"]))
        assert seen["crew_screen"]["locked"] is (seen["crew_screen"]["open"] and state["crew_screen"]["locked"])
    assert [mask(state)["crew_screen"]["open"] for state in states[:4]] == [True, False, False, False]


def test_a_state_recorded_before_the_crew_screen_was_read_gives_none_of_it():
    old = situated()
    del old["crew_screen"], old["map"]["distress_signal"]
    seen = mask(old)
    assert seen["crew_screen"] is seen["crew_message"] is seen["map"]["distress_signal"] is None
    assert [seen["can"][name] for name in CREW_ACTIONS] == [None] * 5 and seen["can"]["move"] is True
    player = seen["player"]
    assert [player[name] for name in ("crew_waiting", "crew_between", "crew_count", "crew_full", "crew_over_full")] == [
        None
    ] * 5
    assert all(member["ability"] is None for member in player["crew"])


def test_the_count_of_the_crew_passes_as_the_game_has_it():
    for counted, full, over in ((2, False, False), (8, True, False), (9, True, True)):
        state = situated()
        state["crew_screen"].update(counted=counted, full=full, over_full=over)
        seen = mask(state)["player"]
        assert (seen["crew_count"], seen["crew_full"], seen["crew_over_full"]) == (counted, full, over)


def test_the_message_by_the_crew_list_passes_while_it_is_drawn():
    assert mask(situated())["crew_message"] is None
    assert mask(situated(crew_message="Stations saved"))["crew_message"] == "Stations saved"


def test_the_ability_passes_as_the_crew_box_shows_it():
    state = own_crew(3)
    state["player"]["crew"][1]["ability"] = {"ready": False, "charge": 12.5, "need": 50, "address": 4711}
    seen = [member["ability"] for member in mask(state)["player"]["crew"]]
    assert seen == [False, {"ready": False, "charge": 5, "need": 21}, False]  # 12.5 in 50 of the bar's 21 pixels
    state["input"]["crew_boxes"] = [{"ship": 0, "id": 0}]  # no box, no bar
    assert [member["ability"] for member in mask(state)["player"]["crew"]] == [False, None, None]


def test_one_that_waits_for_the_clone_bay_is_shown_as_its_box_shows_it_and_has_no_handle():
    state = own_crew(2)
    charge = {"ready": True, "charge": 50.0, "need": 50}
    waits = {"ship": -1, "id": 17, "away": "clone_bay", "name": "Waits", "species": "crystal", "ability": charge}
    waits |= {"health": 0.0, "max_health": 100.0}
    state["input"]["crew_boxes"] += [waits, False, {**waits, "name": "Two"}]
    del state["input"]["crew_boxes"][4]["ability"]
    assert mask(state)["player"]["crew_waiting"] == [
        {"box": 3, "name": "Waits", "species": "crystal", "ability": {"ready": True, "charge": 21, "need": 21}},
        {"box": 5, "name": "Two", "species": "crystal", "ability": False},
    ]
    assert mask(state)["player"]["crew_between"] == []
    assert mask(own_crew(2))["player"]["crew_waiting"] == []
    dead = own_crew(2)  # still on the ship's list
    dead["player"]["crew"][1]["dead"] = True
    assert [m["box"] for m in mask(dead)["player"]["crew_waiting"]] == [2]
    assert [entry["id"] for entry in mask(dead)["player"]["crew"]] == [0]


def test_one_on_neither_ship_is_shown_as_its_box_shows_it_with_no_place_and_no_handle():
    state = own_crew(2)
    between = {"ship": -1, "id": 17, "away": "between_ships", "name": "Back", "species": "human"}
    between |= {"health": 40.5, "max_health": 100.0}
    state["input"]["crew_boxes"] += [{**between, "id": 4, "away": "clone_bay"}, between, {**between, "id": 18}]
    state["input"]["selected_crew"] = [{"ship": -1, "id": 18, "away": "between_ships"}]
    seen = mask(state)["player"]
    back = {"box": 4, "name": "Back", "species": "human", "health_bar": 19, "ability": False}  # 40.5 in 100 of 49
    assert seen["crew_between"] == [{**back, "selected": False}, {**back, "box": 5, "selected": True}]
    assert [one["box"] for one in seen["crew_waiting"]] == [3]
    assert [one["id"] for one in seen["crew"]] == [0, 1]
    state["input"]["crew_boxes"].append({**between, "away": "dead"})  # (between two inputs of a dismissal)
    assert mask(state)["player"]["crew_between"] == seen["crew_between"]
    assert mask(state)["player"]["crew_waiting"] == seen["crew_waiting"]
    assert len(handles(state, beside()).things("crew")) == 2
    state["input"]["crew_boxes"][3]["ability"] = {"ready": False, "charge": 1.0, "need": 50}
    assert mask(state)["player"]["crew_between"][0]["ability"] == {"ready": False, "charge": 0, "need": 21}
    del state["input"]["crew_boxes"][3]["away"]  # what it is cannot be told: no guess
    with pytest.raises(ObservationError):
        mask(state)


def test_those_on_neither_ship_are_none_known_only_where_the_boxes_were_not_read_and_empty_where_no_one_is():
    state = own_crew(2)
    assert mask(state)["player"]["crew_between"] == []
    state["input"]["crew_boxes"] = []
    assert mask(state)["player"]["crew_between"] == []
    del state["input"]["crew_boxes"]  # read, and not there: refused, neither empty nor unknown
    with pytest.raises(ObservationError):
        mask(state)
    before = own_crew(2)  # recorded before what the boxes hold of one in no list was read
    del before["crew_screen"]
    assert mask(before)["player"]["crew_between"] is None


def buttons(next_sector=False, wait=False, distress=False):
    given = {"next_sector": next_sector, "wait": wait, "distress": distress}
    return {name: {"active": value} for name, value in given.items()}


def adrift(signal, star_map=False):
    state = situated(**({"keys": "map", "clicks": "map"} if star_map else {}))
    state["player"]["fuel"] = 0
    state["map"].update(distress_signal=signal)
    if star_map:
        state["map"].update(open=True, choosing_sector=False, waiting=False)
        state["map"]["buttons"] = {
            name: {"active": name != "next_sector"} for name in ("next_sector", "wait", "distress")
        }
    return state


def but(signal=True, star_map=True, windows=None, goes=None, lit=True, **changes):
    raw = adrift(signal, star_map)
    raw["windows"] = windows or []
    if goes:
        raw["input"].update(keys=goes, clicks=goes)
    if star_map:
        raw["map"]["buttons"]["distress"]["active"] = lit
    for name, value in changes.items():
        (raw["player"] if name in raw["player"] else raw["map"])[name] = value
    return raw


def signal_of(raw):
    seen = mask(raw)
    return seen["map"]["distress_signal"], seen["can"]["distress_signal"]


@pytest.mark.parametrize("signal", [True, False])
def test_the_signal_is_given_exactly_while_its_text_is_drawn(signal):
    assert signal_of(but(signal)) == (signal, True)
    through = but(signal)
    through["jumping"] = True
    through["input"]["keys"] = "nowhere: the ship is jumping"
    for raw in (
        but(signal, star_map=False),  # closed: opening it moves the game
        but(signal, star_map=False, waiting=True),
        but(signal, fuel=1, lit=False),
        but(signal, choosing_sector=True),
        but(signal, windows=["menu"], goes="menu"),  # the menu is the window drawn, not the map
        through,  # none is, and the map is the window the clicks go to all the same (frame.lua, click_goes)
    ):
        assert signal_of(raw)[0] is None
    # drawn, and not to be pressed now: a wait under way
    waiting = but(signal, waiting=True)
    waiting["map"]["buttons"] = {name: {"active": False} for name in ("next_sector", "wait", "distress")}
    assert signal_of(waiting) == (signal, False)


def test_a_closed_map_tells_nothing_of_the_signal():
    """The signal turned over on a closed map leaves what the bot is given as it was, without fuel and with it."""
    for fuel in (0, 3):
        on, off = (but(signal, star_map=False, fuel=fuel) for signal in (True, False))
        assert mask(on) == mask(off)
        assert mask(on)["can"]["distress_signal"] is False


@pytest.mark.parametrize("signal", [False, True])
def test_the_distress_button_shows_the_signal_but_cannot_take_the_pointer_while_waiting(signal):
    raw = but(signal, waiting=True)
    raw["map"]["buttons"]["wait"]["active"] = False
    assert signal_of(raw) == (signal, False)
    assert refusal(raw, "distress_signal") == "the star map is waiting: the distress button cannot be pointed at"
    raw["map"]["waiting"] = False  # the WAIT button being off alone does not block this one
    assert signal_of(raw) == (signal, True)
    assert refusal(raw, "distress_signal") is None


def test_the_distress_button_needs_its_own_light_but_not_wait_or_the_drive():
    assert refusal(but(), "distress_signal") is None
    assert refusal(but(star_map=False), "distress_signal") == "the star map is closed"
    assert refusal(but(choosing_sector=True), "distress_signal") == "the sector choice is open"
    assert refusal(but(lit=False), "distress_signal") == "the distress button is off"
    assert refusal(but(windows=["menu"], goes="menu"), "distress_signal") == "clicks go to menu"
    # neither the WAIT button, nor the drive, nor the engines are asked
    off = but(ftl_charge=10.0)
    off["map"]["buttons"]["wait"]["active"] = off["jump_key"]["engines"] = off["jump_key"]["pilot"] = False
    assert refusal(off, "distress_signal") is None and refusal(off, "wait")
    lit = but(lit=False)  # nor does WAIT ask the distress button
    assert refusal(lit, "wait") is None


def test_the_ship_screens_the_game_holds_open_are_not_closed_and_what_is_over_them_is():
    held = held_open()
    told = (
        "the game holds the crew screen open while it counts more crew than the ship takes: "
        "Escape closes it and the game opens it again"
    )
    assert escape_closes(held) == ("ship", told)
    assert refusal(held, "close") == told
    assert mask(held)["can"]["close"] is False
    held["crew_screen"]["over_full"] = False
    assert escape_closes(held) == ("ship", None)  # locked by a question alone: TabbedWindow::Close asks no lock
    stale = held_open()  # nine counted and eight listed (made: no way to it found, escape_closes)
    stale["crew_screen"].update(listed=8, rows=[*[row(n) for n in range(8)], False], locked=False)
    assert escape_closes(stale) == ("ship", told) and "nine" not in told and "eight" not in told
    assert (mask(stale)["can"]["close"], mask(stale)["can"]["dismiss"]) == (False, True)
    over = held_open()
    over["windows"] = ["store", "crew", "ship"]
    over["input"].update(keys="store", clicks="store")
    assert escape_closes(over) == ("store", None)


def test_a_dismissal_is_taken_where_the_rows_are_and_more_than_one_of_ours_is_left():
    tab = own_crew(2, windows=["ship", "upgrades"], keys="ship_screens", clicks="ship_screens")
    for state in (own_crew(2), held_open(), tab):
        assert refusal(state, "dismiss") is None and mask(state)["can"]["dismiss"] is True
    tab["crew_screen"]["locked"] = True
    opening, covered = held_open(), held_open()
    opening["windows"] = ["crew"]
    covered["windows"] = ["choice", "crew", "ship"]
    covered["input"].update(keys="choice", clicks="choice")
    danger = own_crew(2, upgrade_button={"x": 1, "y": 2, "w": 3, "h": 4, "active": False})
    for state, why in (
        (own_crew(1), "one crew member left"),
        (tab, "the ship screens are locked"),
        (opening, "the crew screen is opening"),
        (covered, "clicks go to choice"),
        (own_crew(2, keys="store", windows=["store"]), "keys go to store"),
        (danger, upgrade_block(danger)),
    ):
        assert why in refusal(state, "dismiss"), why
        assert mask(state)["can"]["dismiss"] is False


def test_a_dismissal_asks_the_count_the_game_asks_and_not_how_many_it_lists():
    stale = own_crew(1)  # an event took the other: counted before it
    stale["crew_screen"].update(counted=2)
    assert refusal(stale, "dismiss") is None and mask(stale)["can"]["dismiss"] is True
    assert mask(stale)["player"]["crew_count"] == 2 and [r["row"] for r in mask(stale)["crew_screen"]["rows"]] == [0]
    nobody = own_crew(0)
    seen = mask(nobody)
    assert (seen["player"]["crew"], seen["crew_screen"]["rows"], seen["player"]["crew_count"]) == ([], [], 0)
    assert seen["can"]["dismiss"] is False


def test_how_many_the_game_lists_is_not_given_and_refuses_nothing():
    for state, listed in itertools.product((own_crew(3), own_crew(1), held_open()), (0, 1, 2, 77)):
        other = copy.deepcopy(state)
        other["crew_screen"]["listed"] = listed
        assert mask(other) == mask(state) and escape_closes(other) == escape_closes(state)
        for kind in ("dismiss", "close"):
            assert refusal(other, kind) == refusal(state, kind)


def test_a_row_is_one_of_the_crew_screens_boxes_and_stands_for_the_member_in_it():
    state = own_crew(3, [row(0), False, AWAY, WAITS])
    shown = handles(state, state["aside"])
    assert [(thing.row.place, thing.what["name"]) for thing in shown.things("crew_row")] == [
        (0, "crew0"),
        (2, "Away"),
        (3, "Waits"),
    ]
    (held_row,) = held("crew_row", shown.thing("crew_row", 1))
    assert held_row["path"] == ".crew_screen.rows[2]"
    assert held_row["want"] == {"name": "Away", "species": "crystal"}


@pytest.mark.parametrize("name", ["lockdown", "save_stations", "return_stations"])
def test_the_crews_keys_are_refused_where_keys_do_not_reach_the_ship(name):
    assert refusal(situated(), name) is None
    assert refusal(situated(keys="store"), name) and refusal(situated(keys="ship", clicks="store"), name) is None


# ---- the store ----


def store_can(state):
    return tuple(mask(state)["can"][name] for name in ("store_open", "buy", "sell"))


@pytest.mark.parametrize(
    "clicks, known",
    [(clicks, True) for clicks in ("ship", "choice", "store", "map", "ship_screens", "menu", "leave_crew")]
    + [("nowhere: the ship is jumping", True)]
    + [(clicks, False) for clicks in ("options", "input", "gameover", "write_error", "window+9000")],
)
def test_the_store_button_is_told_wherever_a_picture_shows_it(clicks, known):
    for shop, drawn in ((a_store(), True), (a_store(button={"active": False}), False), (no_store(), False)):
        state = situated("ship", clicks, shop=shop)
        assert store_button(state) is mask(state)["store_button"] is (drawn if known else None)
        state["gameover"] = True
        assert mask(state)["store_button"] is None
    assert store_button({name: value for name, value in situated().items() if name != "shop"}) is None


def test_no_button_shown_is_one_reason_whether_there_is_no_store_or_danger():
    for hidden in (situated(), situated(shop=a_store(button={"active": False}))):
        assert {refusal(hidden, name) for name in ("store_open", "buy", "sell")} == {"no STORE button is shown"}
    for windows in (["choice"], ["choice", "store"]):
        under = situated("choice", "choice", shop=a_store(), windows=windows)
        assert {refusal(under, name) for name in ("store_open", "buy", "sell")} == {"clicks go to choice"}
        assert mask(under)["can"]["close"] is True  # nothing to close, whatever stands behind
    assert refusal(in_store(), "store_open") == "the store is open already"
    unknown = situated("options", "options", shop=a_store(), windows=["options"])
    assert refusal(unknown, "store_open") == "clicks go to options"


def test_the_store_is_shown_while_a_player_can_look_at_it():
    closed = situated(shop=a_store())
    seen = mask(closed)["shop"]
    assert (seen["open"], seen["tab"], seen["page"], seen["pages"]) == (False, None, None, 2)
    assert len(seen["items"]) == 12 and 2 not in [item["id"] for item in seen["items"]]  # the empty box
    opened = mask(in_store(page=2))["shop"]
    assert (opened["open"], opened["tab"], opened["page"]) == (True, "buy", 2) and opened["items"] == seen["items"]
    assert mask(in_store(tab=1))["shop"]["tab"] == "sell"
    for hidden in (
        situated(),  # no store here
        situated(shop=a_store(button={"active": False})),  # danger: the button is not drawn
        situated("choice", "choice", shop=a_store(), windows=["choice"]),  # a dialog takes the click
        situated("choice", "choice", shop=a_store(), windows=["choice", "store"]),  # or lies over the store
        situated("choice", "store", shop=a_store(), windows=["choice", "store"]),
        situated("store", "choice", shop=a_store(), windows=["choice", "store"]),
        situated("nowhere: the ship is jumping", "nowhere: the ship is jumping", shop=a_store(), jumping=True),
    ):
        assert mask(hidden)["shop"] is None
        assert store_can(hidden) == (False, False, False)
    assert store_can(closed) == (True, True, True)
    assert store_can(in_store()) == (False, True, True)


def test_what_the_store_pays_is_shown_of_each_box_that_holds_something_while_its_sell_tab_can_be_had():
    prices = {1: 11, 3: 13, 5: 15, 7: 17}  # made up (wired), by the box's number
    for state in (situated(shop=a_store()), in_store(), in_store(tab=1)):
        sell = mask(state)["shop"]["sell"]
        held = [box["id"] for box in mask(state)["equipment"] if box["holds"] is not None]
        assert [row["box"] for row in sell] == held and 7 in held
        assert all(row["price"] == prices.get(row["box"], 10 + row["box"]) for row in sell)
    for way in ("locked", "question"):  # the store can be looked at, its sell tab not brought up
        state = in_store()
        state["equipment"]["way"] = way
        assert mask(state)["shop"]["sell"] is None and store_can(state) == (False, True, False)
    closed = situated(shop=a_store())
    closed["equipment"]["boxes"][9].update(holds="weapon", name="ION_1")  # over capacity, and not drawn
    closed["shop"]["sell"][9]["price"] = 12
    assert 9 not in [row["box"] for row in mask(closed)["shop"]["sell"]]


def test_a_store_box_shows_what_the_screen_draws_of_it():
    seen = {item["id"]: item for item in mask(situated(shop=a_store()))["shop"]["items"]}
    drone = {"id": 4, "kind": "system", "page": 1, "name": "drones", "system": 4, "price": 70, "free": "COMBAT_1"}
    assert seen[4] == {**drone, "left": 1, "available": True}
    of_none = {"name": None, "system": None, "price": None, "free": None}
    assert seen[1] == {"id": 1, "kind": "weapon", "page": 1, **of_none, "left": 0, "available": False}  # sold out
    assert seen[5]["available"] is False and seen[5]["price"] == 55  # greyed out
    repair = {"id": 11, "kind": "repair", "page": None, "name": None, "system": None, "price": 2, "free": None}
    assert seen[11] == {**repair, "left": None, "available": True}


def test_what_the_game_will_ask_of_a_system_is_told_by_what_is_shown():
    def aboard(*systems, advanced=True):
        state = situated(shop=a_store(), advanced_edition=advanced)
        state["player"]["systems"] = [system(n, 0, subsystem=n in (6, 7, 8, 12)) for n in systems]
        return state

    six = (0, 1, 2, 3, 9, 10)
    assert store_asks(aboard(0, 5), 13) == "confirm_buy_clonebay"
    assert store_asks(aboard(0, 13), 5) == "confirm_buy_medbay"
    assert store_asks(aboard(*six, 6), 4) is None  # six main systems and one that takes no bars
    assert store_asks(aboard(*six, 5, 6), 4) == "confirm_buy_last_system"
    assert store_asks(aboard(*six, 5), 4) == "confirm_buy_last_system"
    assert store_asks(aboard(*six, 5), 12) is None  # the battery takes no main slot
    assert store_asks(aboard(*six, 5, advanced=False), 4) is None
    assert store_asks(aboard(0, 1, 2, 3, 9, 10, 11, advanced=False), 4) == "confirm_buy_last_system"
    assert store_asks(aboard(*six, 5), 13) == "confirm_buy_clonebay"  # the swap before the last slot


def test_a_state_recorded_before_the_store_was_read_shows_none():
    state = situated()
    del state["shop"], state["advanced_edition"]
    seen = mask(state)
    assert seen["shop"] is None and seen["advanced_edition"] is None
    assert all(seen["can"][name] is None for name in ("store_open", "buy", "sell"))


def test_how_the_last_picture_drew_our_ship_is_held_by_its_form_and_not_given():
    """One of five words; the mask passes it to no bot by itself (it is allow-listed by what it is needed for)."""
    seen = mask(wired(hostile([True] * 4)))
    for drawn in ("interior", "hull", "jump", "explosion", "none"):
        state = wired(hostile([True] * 4))
        state["player"]["drawn"] = drawn
        state["player"]["destinations"] = [] if drawn == "interior" else False
        view = mask(state)
        assert view["player"]["rooms"] == (seen["player"]["rooms"] if drawn == "interior" else None)
        assert view["player"]["destinations"] == ([] if drawn == "interior" else None)
        assert view["can"]["move"] == (drawn == "interior")
        assert "drawn" not in view["player"]
        assert shape.fault({k: v for k, v in state.items() if k != "aside"}, state["aside"]) is None
    state["player"]["drawn"] = "a picture"
    assert ".player.drawn" in shape.fault({k: v for k, v in state.items() if k != "aside"}, state["aside"])


def test_destinations_show_counts_on_tile_centres_in_room_and_tile_order():
    state = situated()
    player = state["player"]
    left = {"room": 0, "x": 17, "y": 17}
    right = {"room": 0, "x": 52, "y": 17}
    below = {"room": 0, "x": 17, "y": 52}
    for layers in (1, 2, 3):
        player["destinations"] = [below, *([right] * layers), left]
        expected = [{**left, "count": 1}, {**right, "count": layers}, {**below, "count": 1}]
        assert mask(state)["player"]["destinations"] == expected
        player["destinations"].reverse()
        assert mask(state)["player"]["destinations"] == expected

    player["destinations"] = []
    assert mask(state)["player"]["destinations"] == []
    player["destinations"] = False
    assert mask(state)["player"]["destinations"] is None
    del player["destinations"]
    assert mask(state)["player"]["destinations"] is None  # old recording
    assert ".player.destinations" in shape.fault(state, state["aside"])


def test_destination_reading_faults_on_a_bad_room_or_tile():
    state = situated()
    for mark in ({"room": 7, "x": 17, "y": 17}, {"room": 0, "x": 18, "y": 17}, {"room": 0, "x": True}):
        state["player"]["destinations"] = [mark]
        assert ".player.destinations[0]" in shape.fault(state, state["aside"])


def test_stun_is_a_state_on_the_member_and_blackout_does_not_hide_our_destination():
    state = hostile([False] * 4)
    enemy = state["enemy"]
    stranger = enemy["crew"][0]
    room = next(r for r in enemy["rooms"] if r["id"] == stranger["room"])
    tile = {"room": room["id"], "x": room["x"] + 17, "y": room["y"] + 17}
    enemy["destinations"] = [tile]
    stranger["stun"] = "stunned"
    for covered in (False, True):
        room["blacked_out"] = covered
        result = mask(state)["enemy"]
        assert result["destinations"] == [{**tile, "count": 1}]
        if covered:
            assert all(m["room"] != room["id"] for m in result["crew"])
        else:
            assert any(m["stun"] == "stunned" for m in result["crew"])
    mine = state["player"]["crew"][0]
    for value, shown in (("none", "none"), ("stunned", "stunned"), (False, None)):
        mine["stun"] = value
        assert mask(state)["player"]["crew"][0]["stun"] == shown
    del mine["stun"]
    assert mask(state)["player"]["crew"][0]["stun"] is None


def test_order_gates_follow_the_drawn_interior_of_the_members_ship():
    raw = wired(hostile([True] * 4))
    for home, aboard in ((False, True), (True, False)):
        for side, drawn in (("player", home), ("enemy", aboard)):
            raw[side]["destinations"] = [] if drawn else False
            raw[side]["drawn"] = "interior" if drawn else "explosion"
        can = mask(raw)["can"]
        assert (can["move"], can["move_aboard"]) == (home, aboard)


@pytest.mark.parametrize("name", ["doors", "airlocks"])
def test_enemy_door_pictures_follow_the_floor_and_pause_loops(name):
    raw = situated(enemy=ship())
    raw["enemy"]["rooms"][0]["blacked_out"] = True
    raw["enemy"][name] = [door(0, 0, -1 if name == "airlocks" else 1, frame=2, level=2, locked_down=True)]
    shown = mask(raw)["enemy"][name][0]
    assert (shown["drawn"], shown["level"], shown["locked_down"]) == ("between", 2, True)
    assert "setting" not in shown
    raw["enemy"][name][0]["hacked"] = 2
    assert mask(raw)["enemy"][name][0]["level"] is None
    raw["windows"] = ["options"]
    raw["input"].update(keys="options", clicks="options")
    hidden = mask(raw)["enemy"][name][0]
    assert hidden["drawn"] is hidden["hit"] is None
    assert hidden["locked_down"] is (True if name == "doors" else None)
    for picture in ("hull", "jump", "explosion", "none"):
        raw["enemy"]["drawn"] = picture
        assert mask(raw)["enemy"][name] is None
    raw["enemy"]["drawn"] = "interior"
    del raw["enemy"][name][0]["frame"]
    assert mask(raw)["enemy"][name] is None


def test_screen_warnings_have_no_value_under_a_window_or_in_old_records():
    raw = situated()
    assert mask(raw)["warnings"] is None
    raw["space"]["warnings"] = {"sun": True, "pulsar": False, "pds": False, "surge": True, "ftl": "delayed"}
    assert mask(raw)["warnings"] == raw["space"]["warnings"]
    raw["windows"] = ["choice"]
    raw["input"].update(clicks="choice", keys="choice")
    assert mask(raw)["warnings"] is None


def test_hidden_enemy_drawn_word_alone_does_not_change_the_mask_or_its_digest():
    from ftlenv.visible import digest

    raw = wired(hostile([True] * 4))
    raw["enemy"]["drawn"] = "explosion"
    first = mask(raw)
    raw["enemy"]["drawn"] = "jump"
    assert mask(raw) == first and digest(mask(raw)) == digest(first)


def test_a_stun_reading_with_an_unknown_word_faults():
    raw = raw_state()
    raw["player"]["crew"][0]["stun"] = "dazed"
    with pytest.raises(ObservationError, match="unreadable crew stun"):
        mask(raw)


def test_the_boarders_attack_target_changes_neither_the_observation_nor_seen():
    from ftlenv.visible import digest

    state = raw_state()
    boarder = crew(len(state["player"]["crew"]), 1, 1, on_ship=0, fighting=True)
    state["player"]["crew"].append(boarder)
    given = mask(state)
    seen = digest(given)
    for number in (0, 12, 16):
        boarder["attacked_door"] = number
        assert mask(state) == given and digest(mask(state)) == seen


@pytest.mark.parametrize("owner", [0, 1])
def test_a_drone_between_views_contributes_neither_a_row_nor_a_hacking_position(owner):
    state = wired(raw_state())
    point = {"x": 42, "y": 60}
    drone = {"owner": owner, "space": 1, "name": "DRONE_HACKING", "deployed": True, "position": point}
    state["space"]["drones"] = [drone]
    box = {"armed": 0, "room": -1, "launched": True, "lit": False, "pulse": False, "fill": 0}
    state["special"]["hacking"] = {**box, "drone": {"position": point, "space": 1, "attached": False}}
    historical = copy.deepcopy(state)
    del historical["special"]
    old = mask(historical)
    assert old["space_drones"] is None
    historical["space"]["drones"] = []
    assert mask(historical) == old
    with pytest.raises(ObservationError, match="in_view"):
        mask(state)
    drone["in_view"] = True
    drawn = mask(state)
    assert drawn["space_drones"] == [{"owner": owner, "space": 1, "name": "DRONE_HACKING", "position": point}]
    assert drawn["hacking"]["drone"] == ({"position": point, "space": 1, "attached": False} if owner == 0 else None)
    state["input"]["keys"] = "map"
    assert mask(state)["space_drones"] is None
    state["space"]["drones"] = []
    assert mask(state)["space_drones"] is None
    state["space"]["drones"] = [drone]
    assert drone["in_view"] is True  # opening the map covers a view without moving the drone
    state["input"]["keys"] = "ship"
    drone["in_view"] = False
    between = mask(state)
    assert between["space_drones"] == [] and between["hacking"]["drone"] is None
    drone.update(position={"x": -400, "y": 888}, space=0)
    state["special"]["hacking"]["drone"].update(position=drone["position"], space=0, attached=True)
    assert mask(state) == between


@pytest.mark.parametrize("cover", ["leave_crew", "enemy panel absent"])
def test_aimed_rooms_only_reveal_a_target_in_the_room_view(cover):
    state = wired(hostile([True] * 4))
    boxes = state["special"]
    boxes["teleporter"] = {"armed": 0, "send": True, "recall": False, "cooldown": 0, "room": 0, "mode": 2}
    boxes["hacking"] = {
        "armed": 0,
        "launched": False,
        "lit": True,
        "pulse": False,
        "fill": 0,
        "drone": False,
        "room": 0,
    }
    boxes["mind"] = {"armed": 1, "lit": True, "fill": 0, "dark": False, "shield": False, "room": 0, "ship": 1}
    assert all(mask(state)[name]["room"] == 0 for name in ("teleporter", "hacking", "mind"))
    if cover == "leave_crew":
        state["input"]["clicks"] = "leave_crew"
        state["windows"] = ["leave_crew"]
    else:
        state["enemy"]["drawn"] = "none"
    hidden = mask(state)
    assert all(hidden[name]["room"] is None for name in ("teleporter", "hacking", "mind"))
    assert hidden["teleporter"]["mode"] is hidden["mind"]["ship"] is hidden["mind"]["enemy_rooms"] is None
    assert hidden["can"]["mind_target"] is False
    for name in ("teleporter", "hacking", "mind"):
        boxes[name]["room"] = 1
    boxes["teleporter"]["mode"] = 1
    boxes["mind"]["shield"] = True
    assert mask(state) == hidden
    if cover == "leave_crew":
        boxes["leave_crew"] = {"yes": True, "no": True, "enemy_clear": True}
        beside = mask(state)
        assert all(beside[name]["room"] == 1 for name in ("teleporter", "hacking", "mind"))
        assert beside["teleporter"]["mode"] == 1
        assert beside["mind"]["enemy_rooms"] is None and beside["can"]["mind_target"] is False


READY_BOXES = {
    "teleporter": {"armed": 0, "send": True, "recall": True, "cooldown": 0, "room": -1, "mode": 0},
    "hacking": {"armed": 0, "launched": False, "lit": True, "pulse": False, "fill": 0, "drone": False, "room": -1},
    "mind": {"armed": 0, "lit": True, "fill": 0, "dark": False, "shield": False, "room": -1, "ship": -1},
}


@pytest.mark.parametrize("armed", sorted(READY_BOXES))
def test_an_armed_cursor_refuses_the_weapon_and_drone_requests_and_the_other_systems_own(armed):
    state = wired(hostile([True] * 4))
    state["special"].update(copy.deepcopy(READY_BOXES))
    others = [name for system, names in AIMED_SYSTEMS.items() if system != armed for name in names]
    arming = [name for name in others if name.endswith("_arm")]
    assert len(UNDER_A_CURSOR) == 9 and len(arming) >= 2
    # with nothing armed, none of them is refused for a cursor
    assert all(refusal(state, name) is None for name in (*UNDER_A_CURSOR, *arming))
    state["special"][armed]["armed"] = 1
    state["input"]["armed"] = True
    why = f"the {armed} is armed"
    assert {name: refusal(state, name) for name in (*UNDER_A_CURSOR, *others)} == dict.fromkeys(
        (*UNDER_A_CURSOR, *others), why
    )
    can = mask(state)["can"]
    assert not any(can[name] for name in (*UNDER_A_CURSOR, *others))
    # its own requests are judged by its own box, not by the cursor
    assert all(refusal(state, name) != why for name in AIMED_SYSTEMS[armed])
    # where the keys do not reach the ship no reason names the cursor
    state["input"]["keys"] = "map"
    assert all(refusal(state, name) != why for name in (*UNDER_A_CURSOR, *others))


def test_the_question_before_leaving_crew_covers_the_drones_in_space_though_the_keys_reach_the_ship():
    state = wired(raw_state())
    row = {"owner": 1, "space": 0, "name": "COMBAT_1", "position": {"x": 3, "y": 4}}
    state["space"]["drones"] = [{**row, "deployed": True, "in_view": True}]
    assert mask(state)["space_drones"] == [row]
    state["input"]["clicks"] = "leave_crew"
    state["windows"] = ["leave_crew"]
    state["special"]["leave_crew"] = {"yes": True, "no": True, "enemy_clear": True}
    assert state["input"]["keys"] == "ship"
    covered = mask(state)
    assert covered["windows"] == ["leave_crew"] and covered["space_drones"] is None
    state["space"]["drones"] = []
    assert mask(state) == covered


def test_older_ship_readings_leave_version_17_observations_unknown():
    raw = wired(hostile([True] * 4))
    for side in ("player", "enemy"):
        del raw[side]["destinations"]
        for member in raw[side]["crew"]:
            del member["stun"]
    obs = mask(raw)
    assert obs["can"]["move"] is obs["can"]["move_aboard"] is None
    for side in ("player", "enemy"):
        assert obs[side]["destinations"] is None
        assert all(member["stun"] is None for member in obs[side]["crew"])


@pytest.mark.parametrize("cover", ["jump", "window", "closed"])
def test_covered_map_neither_exposes_nor_resolves_handles(cover):
    raw = on_map(situated())
    if cover == "jump":
        raw["jumping"] = True
    elif cover == "window":
        raw["input"]["clicks"] = "store"
    else:
        raw["map"]["open"] = False
        raw["input"].update(keys="ship", clicks="ship")
    for choosing in (False, True):
        raw["map"]["choosing_sector"] = choosing
        obs = mask(raw)
        assert not any(obs["can"][action] for action in ("next_sector", "open_sector_map", "wait", "jump"))
        assert all(obs["map"][field] is None for field in ("locations", "here", "sectors", "current_sector", "fleet"))
        named = handles(raw, raw["aside"])
        for table in ("beacon", "sector"):
            assert named.things(table) == [] and named.thing(table, 0) is None


def unboxed_states(side, drawn, drone):
    """An unboxed body, with the same HUD and manifest through damage and (for drones) removal."""
    raw = situated(enemy=ship(name="Box", crew=[]))
    ship_id = ("player", "enemy").index(side)
    if not drone:
        raw = held_open()
        raw["input"]["crew_boxes"] = raw["input"]["crew_boxes"][:8]
        member = raw["player"]["crew"][8]
    else:
        name = "Boarding Drone" if ship_id else "System Repair Drone"
        member = crew(len(raw[side]["crew"]), 0, 0, name=name, on_ship=ship_id, drone=True, health=150, max_health=150)
        raw[side]["crew"].append(member)
    member["stun"] = False
    raw[side].update(drawn=drawn, destinations=False)
    changed = copy.deepcopy(raw)
    changed[side]["crew"][-1].update(
        health=37.5,
        room=1,
        x=52,
        y=17,
        repairing=True,
        fighting=True,
        manning=True,
        controllable=False,
        mind_controlled=True,
    )
    gone = copy.deepcopy(raw)
    if drone:
        gone[side]["crew"].pop()
    else:
        gone[side]["crew"][-1]["dead"] = True  # the manifest row is still displayed
    states = [raw, changed, gone]
    for state in states:
        assert shape.fault(state, state["aside"]) is None
    return states


@pytest.mark.parametrize("drawn", ["hull", "jump", "explosion", "none"])
@pytest.mark.parametrize(("side", "drone"), [("player", False), ("enemy", True), ("player", True)])
def test_unboxed_bodies_need_a_drawn_interior(side, drawn, drone):
    states = unboxed_states(side, drawn, drone)
    raw = states[0]
    obs = mask(raw)
    assert all(mask(state) == obs for state in states[1:])
    members = obs["player"]["crew"]
    assert len(members) == (2 if drone else 8)
    assert [m["id"] for m in members] == list(range(len(members)))
    shown = handles(raw, raw["aside"])
    assert [t.entry for t in shown.things("crew")] == [{k: v for k, v in m.items() if k != "selected"} for m in members]
    if not drone:
        assert obs["crew_screen"]["rows"][-1] == {"row": 8, "crew": None, "name": "crew8", "species": "human"}
        assert shown.thing("crew_row", 8).entry == obs["crew_screen"]["rows"][-1]
    raw[side].update(drawn="interior", destinations=[])
    last = mask(raw)["player"]["crew"][-1]
    assert (last["name"], last["x"]) == (raw[side]["crew"][-1]["name"], raw[side]["crew"][-1]["x"])
    # (the nine of ours are under the crew screen the game holds open: no tooltip there, visible.pointed_at)
    assert last["health"] == (raw[side]["crew"][-1]["health"] if drone else None)
    if side == "player":
        assert obs["can"]["aim_self"] is False


def test_hidden_body_before_a_portrait_does_not_shift_its_handle_or_manifest_link():
    raw = unboxed_states("enemy", "hull", True)[0]
    boarder = crew(1, 0, 0, on_ship=1, name="Away")
    raw["enemy"]["crew"].append(boarder)
    raw["input"]["crew_boxes"].append({"ship": 1, "id": 1})
    raw["crew_screen"]["rows"][2] = row(1, 1, "Away")
    assert shape.fault(raw, raw["aside"]) is None
    obs = mask(raw)
    shown = handles(raw, raw["aside"])
    assert [c["name"] for c in obs["player"]["crew"]] == ["crew0", "crew1", "Away"]
    assert obs["crew_screen"]["rows"][2]["crew"] == 2
    assert shown.thing("crew", 2).row == ".enemy.crew[1]"
    assert shown.thing("crew_row", 2).entry == obs["crew_screen"]["rows"][2]


def test_an_older_state_without_portrait_readings_still_shows_ordinary_crew():
    raw = raw_state()
    raw["player"].update(drawn="jump", destinations=False)
    raw["player"]["crew"].append(crew(2, 0, 0, drone=True, stun=False))
    members = mask(raw)["player"]["crew"]
    assert [c["name"] for c in members] == ["crew0", "crew1"]
    assert all(c["box"] is c["selected"] is c["room"] is None for c in members)


# ---- bars are pixels, numbers are numbers ----
# Each row: a reading of the game's, two values of it that the game draws as one picture, and a third it draws as
# the next. The two must give the same observation, to the digest; the third another, by exactly the entry named.


def _drawn_state():
    """A fight with everything that is drawn as a bar on the screen: the enemy's weapons under sensors that show
    their charge, a drone of ours being rebuilt, a Crystal with its ability, a shot and a drone in space."""
    state = own_crew(2, enemy=hostile([True] * 4)["enemy"])
    state["player"]["sensors"] = [True] * 4
    state["player"]["ftl_charge"] = 42.6
    second = {**weapon(1), "max_charge": 6.0, "charge": 1.0}
    second.update(last_targets=0, fire_when_ready=False, charge_levels=1, bonus_power=0)  # (as wired() gives the first)
    state["player"]["weapons"].append(second)
    state["aside"]["weapons"].append(8001)
    rebuilt = {"slot": 0, "name": "COMBAT_1", "type": 1, "power": 2, "powered": False, "deployed": True}
    state["player"]["drones"] = [{**rebuilt, "dead": False, "destroyed_timer": 5.0, "bonus_power": 0}]
    state["player"]["crew"][1]["ability"] = {"ready": False, "charge": 12.5, "need": 50}
    state["enemy"]["rooms"][0]["blacked_out"] = False
    state["enemy"]["crew"][0].update(room=0, x=100.2, y=40.0, health=61.5)
    state["player"]["crew"].append(crew(2, 1, 1, x=30.25, y=5.0, health=33.3, name="boarder"))
    shot = {"position": {"x": 10.2, "y": 7.0}, "owner": 1, "space": 0, "type": 1, "dead": False}
    state["space"]["projectiles"] = [shot]
    out = {"owner": 1, "space": 0, "name": "COMBAT_1", "deployed": True, "in_view": True}
    state["space"]["drones"] = [{**out, "position": {"x": 300.2, "y": 90.0}}]
    return state


def _at(state, path):
    for key in path[:-1]:
        state = state[key]
    return state, path[-1]


SAME_PICTURE = {
    # what -> (where the reading is, one picture's two readings, the next picture's, the entry and its two values)
    "the jump button's bar": (("player", "ftl_charge"), 42.6, 43.6, 43.7, ("player", "ftl_charge"), 37, 38),
    "the jump button's bar, a hair from charged": (
        *(("player", "ftl_charge"), 84.0, 84.99, 85.0),
        *(("player", "ftl_charge"), 73, 74),
    ),
    "the shields' recharge": (
        *(("player", "shields", "charge"), 0.385, 0.4, 0.41),
        *(("player", "shields", "charge"), 18, 19),
    ),
    "a weapon box's bar": (
        *(("player", "weapons", 0, "charge"), 3.5, 3.8, 3.9),
        *(("player", "weapons", 0, "charge"), 10, 11),
    ),
    "a weapon box's height": (
        *(("player", "weapons", 1, "max_charge"), 6.0, 6.1, 6.2),
        *(("player", "weapons", 1, "max_charge"), 16, 17),
    ),
    "an enemy weapon's bar": (
        *(("enemy", "weapons", 0, "drawn_level"), 0.3, 0.32, 0.33),
        *(("enemy", "weapons", 0, "charge"), 10, 11),
    ),
    "a room's air": (
        *(("player", "rooms", 0, "drawn_oxygen"), 100.0, 96.5, 95.5),
        *(("player", "rooms", 0, "oxygen"), 26, 25),
    ),
    "a room's air at the stripes": (
        *(("player", "rooms", 0, "drawn_oxygen"), 5.5, 5.01, 5.0),
        *(("player", "rooms", 0, "oxygen"), 3, 2),
    ),
    "a system's repair": (
        *(("player", "systems", 0, "repair_progress"), 47.0, 53.0, 54.0),
        *(("player", "systems", 0, "repair_progress"), 8, 9),
    ),
    "a system's sabotage": (
        *(("player", "systems", 0, "damage_progress"), 50.0, 55.0, 57.0),
        *(("player", "systems", 0, "damage_progress"), 8, 9),
    ),
    "a drone's rebuilding": (
        *(("player", "drones", 0, "destroyed_timer"), 5.0, 5.1, 5.2),
        *(("player", "drones", 0, "destroyed_timer"), 19, 20),
    ),
    "the health in the tooltip of one of ours": (
        *(("player", "crew", 0, "health"), 87.2, 87.6, 88.0),  # (one reading, two pictures: the bar below)
        *(("player", "crew", 0, "health"), 87, 88),
    ),
    "the health bar of a crew box": (
        *(("player", "crew", 0, "health"), 87.2, 87.6, 88.0),
        *(("player", "crew", 0, "health_bar"), 42, 43),
    ),
    "the ability's bar": (
        *(("player", "crew", 1, "ability", "charge"), 12.0, 14.0, 14.5),
        *(("player", "crew", 1, "ability", "charge"), 5, 6),
    ),
    "where one of ours stands": (
        *(("player", "crew", 0, "x"), 100.2, 100.4, 100.6),
        *(("player", "crew", 0, "x"), 100, 101),
    ),
    "the health in the tooltip of one of theirs": (
        *(("enemy", "crew", 0, "health"), 61.5, 61.99, 62.0),
        *(("enemy", "crew", 0, "health"), 61, 62),
    ),
    "where one of theirs stands": (
        *(("enemy", "crew", 0, "y"), 40.0, 40.49, 40.51),
        *(("enemy", "crew", 0, "y"), 40, 41),
    ),
    "the health in the tooltip of a boarder": (
        *(("player", "crew", 2, "health"), 33.3, 33.9, 34.2),
        *(("player", "boarders", 0, "health"), 33, 34),
    ),
    "where a boarder stands": (
        *(("player", "crew", 2, "x"), 30.25, 30.5, 30.75),
        *(("player", "boarders", 0, "x"), 30, 31),
    ),
    "where a shot flies": (
        *(("space", "projectiles", 0, "position", "x"), 10.2, 10.4, 10.6),
        *(("projectiles", 0, "position", "x"), 10, 11),
    ),
    "where a drone flies": (
        *(("space", "drones", 0, "position", "y"), 90.0, 90.3, 90.7),
        *(("space_drones", 0, "position", "y"), 90, 91),
    ),
}


@pytest.mark.parametrize("name", SAME_PICTURE)
def test_two_readings_the_game_draws_as_one_picture_are_one_observation(name):
    from ftlenv.visible import digest

    where, one, same, other, entry, drawn, next_drawn = SAME_PICTURE[name]

    def given(value):
        state = _drawn_state()
        holder, key = _at(state, where)
        holder[key] = value
        if where[-1] == "drawn_oxygen":  # the stored level beside it is never given
            holder["oxygen"] = value
        return mask(state)

    first, second, third = given(one), given(same), given(other)
    assert first == second and digest(first) == digest(second)
    holder, key = _at(first, entry)
    assert holder[key] == drawn and type(holder[key]) is int
    holder, key = _at(third, entry)
    assert holder[key] == next_drawn
    assert third != first


def _numbers(value, path=""):
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _numbers(inner, f"{path}.{key}")
    elif isinstance(value, list):
        for inner in value:
            yield from _numbers(inner, f"{path}[*]")
    elif type(value) is float:
        yield path


def test_nothing_in_the_observation_is_a_number_with_a_fraction_but_the_time():
    state = _drawn_state()
    for member in state["player"]["crew"] + state["enemy"]["crew"]:
        member.update(x=member["x"] + 0.37, y=member["y"] + 0.61, health=member["health"] - 0.123)
    state["player"]["rooms"][1].update(oxygen=41.7, drawn_oxygen=41.7)
    state["player"]["systems"][0].update(repair_progress=33.3, damage_progress=12.1)
    state["player"]["shields"]["charge"] = 0.777
    assert set(_numbers(mask(state))) == {".time"}


def test_the_bars_of_a_state_recorded_before_they_could_be_told_are_unknown_not_guessed():
    state = _drawn_state()
    del state["player"]["shields"]["charge_time"], state["enemy"]["jump_animation"]
    for one in state["player"]["weapons"] + state["enemy"]["weapons"]:
        del one["cooldown_modifier"], one["drawn_level"]
    seen = mask(state)
    assert seen["player"]["shields"]["charge"] is None
    assert [(w["charge"], w["max_charge"]) for w in seen["player"]["weapons"]] == [(None, None)] * 2
    assert [(w["powered"], w["charge"], w["max_charge"]) for w in seen["enemy"]["weapons"]] == [(None, None, None)]


def test_the_shields_bar_is_not_drawn_under_a_super_shield():
    state = _drawn_state()
    state["player"]["shields"].update(super=2, super_max=5)
    assert mask(state)["player"]["shields"]["charge"] is None


@pytest.mark.parametrize(
    "change, seen",
    [
        ({}, (True, 10, 31)),
        ({"level": 0.0}, (True, 0, 31)),
        ({"level": 30.01 / 31}, (True, 31, 31)),  # the last pixel is lit before the weapon is charged
        ({"powered": False}, (False, None, None)),  # the sensors would show a bar, and there is none
        ({"show_charge": False}, (None, None, None)),
        ({"show_charge": False, "hack": 1}, (True, 10, 31)),  # a hacked weapon shows its bar without sensors
        ({"show_charge": False, "hack": 1, "powered": False}, (None, None, None)),
    ],
)
def test_an_enemy_weapon_is_given_the_bar_the_game_draws_by_it_and_nothing_without_one(change, seen):
    state = _drawn_state()
    state["enemy"]["weapons"][0].update(
        {"drawn_level": 0.3, **{f"drawn_{name}": value for name, value in change.items()}}
    )
    weapon_seen = mask(state)["enemy"]["weapons"][0]
    assert (weapon_seen["powered"], weapon_seen["charge"], weapon_seen["max_charge"]) == seen


@pytest.mark.parametrize("change", [{"jump_animation": True}, {"destroyed": True}])
def test_no_enemy_weapon_has_a_bar_while_the_ship_jumps_away_or_is_destroyed(change):
    state = _drawn_state()
    state["enemy"].update(change)
    weapon_seen = mask(state)["enemy"]["weapons"][0]
    assert (weapon_seen["powered"], weapon_seen["charge"], weapon_seen["max_charge"]) == (None, None, None)


def test_the_health_of_one_of_ours_is_a_number_only_where_its_picture_can_be_pointed_at():
    state = _drawn_state()
    state["player"]["crew"][0]["health"] = 0.4  # alive: the tooltip writes 1, and the bar keeps a pixel
    seen = mask(state)["player"]["crew"][0]
    assert (seen["health"], seen["max_health"], seen["health_bar"]) == (1, 100, 1)
    state["player"]["drawn"] = "jump"  # no floor: the box alone
    seen = mask(state)["player"]["crew"][0]
    assert (seen["health"], seen["max_health"], seen["health_bar"], seen["x"]) == (None, None, 1, None)
    state["player"]["drawn"] = "interior"
    state["input"]["crew_boxes"][0] = False  # no box: the tooltip alone
    seen = mask(state)["player"]["crew"][0]
    assert (seen["health"], seen["max_health"], seen["health_bar"]) == (1, 100, None)


def test_a_reading_the_game_s_arithmetic_cannot_take_is_refused():
    for path, value in (
        (("player", "ftl_charge"), float("nan")),
        (("player", "shields", "charge_time"), 0.0),
        (("player", "weapons", 0, "max_charge"), 0.0),
        (("player", "crew", 0, "max_health"), 0.0),
        (("player", "crew", 0, "x"), float("inf")),
        (("player", "systems", 0, "repair_progress"), "half"),
    ):
        state = _drawn_state()
        holder, key = _at(state, path)
        holder[key] = value
        with pytest.raises(ObservationError):
            mask(state)


# ---- the health a tooltip writes, where the pointer cannot be put on the picture ----

JUMPS_IN = "nowhere: the ship is jumping"
HELD = {"locked": True, "full": True, "over_full": True}  # the crew screen the game holds open over a full crew
# what stands over the ship -> (the windows open, where the keys and the clicks go, what else the state says)
# No input that passes no game time puts the pointer on a picture of the ship under these (visible.pointed_at):
OUT_OF_REACH = {
    "an event's dialog": (["choice"], "choice", "choice", {"event": {"text": "?", "options": []}}),
    "a dialog over the store the arrival opened": (
        *(["choice", "store"], "choice", "choice"),
        {"event": {"text": "?", "options": []}},
    ),
    "the crew screen held open over a full crew": (["crew", "ship"], "ship_screens", "ship_screens", {"crew": HELD}),
    "the store over the crew screen held open": (["crew", "ship", "store"], "store", "store", {"crew": HELD}),
    "the star map over a full crew": ([], "map", "map", {"map": {"open": True}, "crew": HELD}),
    "a star map that waits": ([], "map", "map", {"map": {"open": True, "waiting": True}}),
    "a wait that the star map has closed over": ([], "ship", "ship", {"map": {"waiting": True}}),
    "the end of the run": (["gameover"], "gameover", "gameover", {"gameover": True}),
    "the run ended and its screen not up yet": ([], "ship", "ship", {"gameover": True}),
    "the ship jumping": ([], JUMPS_IN, JUMPS_IN, {"jumping": True}),
    "a dialog the arrival opened, the ship jumping in": (
        *(["choice"], JUMPS_IN, "choice"),
        {"jumping": True, "event": {"text": "?", "options": []}},
    ),
    "a window not known here": (["window+312"], "window+312", "window+312", {}),
}
# and under these Escape takes the window away in a paused loop, or nothing is over the ship at all:
IN_REACH = {
    "nothing": ([], "ship", "ship", {}),
    "the store": (["store"], "store", "store", {}),
    "the store's sell tab": (["equipment", "store"], "store", "store", {}),
    "the ship screens": (["ship", "upgrades"], "ship_screens", "ship_screens", {}),
    "the crew screen, not held": (["crew", "ship"], "ship_screens", "ship_screens", {}),
    "the star map": ([], "map", "map", {"map": {"open": True}}),
    "the leave-crew question": (["leave_crew"], "ship", "leave_crew", {"leave_crew": True}),
}


def _under(name):
    """The fight of _drawn_state (two of ours with their boxes, a boarder in a room of ours and one of the
    enemy's crew in a room of its ship, both seen into, a crew drone of ours without a box) with something
    over the ship."""
    windows, keys, clicks, extra = {**OUT_OF_REACH, **IN_REACH}[name]
    extra = dict(extra)
    state = _drawn_state()
    state["player"]["crew"].append(crew(3, 0, 1, x=44.0, name="drone", drone=True, health=17.0))
    state["player"]["crew"][0].update(health=87.2)  # the 42nd pixel of its bar: 85.8 to 87.7 of 100
    state["player"]["crew"][1].update(health=99.9)  # the 48th: the bar is full at 100 alone
    state["windows"] = windows
    state["input"].update(keys=keys, clicks=clicks, rclicks=JUMPS_IN if extra.get("jumping") else clicks)
    state["map"].update({"buttons": buttons(), **extra.pop("map", {})})
    state["crew_screen"].update(extra.pop("crew", {}))
    if "store" in windows:
        state["shop"] = a_store(tab=int("equipment" in windows))
        state["equipment"]["way"] = "shown" if "equipment" in windows else "tab"
        sold = [{"id": box["id"], "price": 10 + box["id"]} for box in state["equipment"]["boxes"]]  # (as wired())
        state["shop"]["sell"] = [
            row if "name" in box else {"id": row["id"]}
            for row, box in zip(sold, state["equipment"]["boxes"], strict=True)
        ]
    if extra.pop("leave_crew", False):
        state["special"]["leave_crew"] = {"yes": True, "no": True, "enemy_clear": True}
    if extra.get("jumping"):
        state["player"]["jumping"] = True  # (its floor still drawn here: the pointer alone is what is asked)
    state.update(extra)
    return state


def _told(seen):
    """The health in numbers of everyone the observation gives: ours, the boarders, the enemy's crew."""
    listed = [*seen["player"]["crew"], *seen["player"]["boarders"], *seen["enemy"]["crew"]]
    return [(member["health"], member["max_health"]) for member in listed]


TOLD_IN_REACH = [(87, 100), (99, 100), (17, 100), (33, 100), (61, 100)]  # ours, our drone, the boarder, theirs
# another health for each of them: ours with a box within the same pixel of its bar, anyone else's any at all
OTHER_HEALTH = (
    (("player", "crew", 0), 85.9),  # one of ours with a box: the tooltip would write 85 for 87
    (("player", "crew", 1), 98.2),  # the other with a box: 98 for 99
    (("player", "crew", 2), 3.0),  # the boarder, of 33.3
    (("player", "crew", 3), 99.0),  # our crew drone, which has no box, of 17
    (("enemy", "crew", 0), 12.0),  # the enemy's, of 61.5
)


@pytest.mark.parametrize("name", OUT_OF_REACH)
def test_no_health_in_numbers_is_given_where_the_pointer_cannot_be_put_on_the_ship(name):
    from ftlenv.visible import digest

    state = _under(name)
    seen = mask(state)
    assert _told(seen) == [(None, None)] * 5
    # what the crew boxes draw stays: the bars of the two of ours that have one
    assert [member["health_bar"] for member in seen["player"]["crew"]] == [42, 48, None]
    assert len(seen["player"]["boarders"]) == len(seen["enemy"]["crew"]) == 1
    for path, health in OTHER_HEALTH:
        other = copy.deepcopy(state)
        holder, key = _at(other, path)
        assert holder[key]["health"] != health
        holder[key]["health"] = health
        again = mask(other)
        assert again == seen and digest(again) == digest(seen), path
    together = copy.deepcopy(state)
    for path, health in OTHER_HEALTH:
        holder, key = _at(together, path)
        holder[key].update(health=health, max_health=150.0 if path != ("player", "crew", 0) else 100.0)
    together["player"]["crew"][1]["health"] = 148.5  # the 48th pixel of 150
    assert mask(together) == seen


@pytest.mark.parametrize("name", OUT_OF_REACH)
def test_the_bar_of_a_crew_box_still_tells_a_pixel_where_the_tooltip_tells_nothing(name):
    state = _under(name)
    lower = copy.deepcopy(state)
    lower["player"]["crew"][0]["health"] = 85.7  # the 41st pixel
    assert mask(lower)["player"]["crew"][0]["health_bar"] == 41
    assert mask(lower) != mask(state)


@pytest.mark.parametrize("name", IN_REACH)
def test_the_health_in_numbers_is_given_where_escape_leaves_the_ship_to_the_pointer(name):
    state = _under(name)
    seen = mask(state)
    assert _told(seen) == TOLD_IN_REACH
    for path, health in OTHER_HEALTH:
        other = copy.deepcopy(state)
        holder, key = _at(other, path)
        holder[key]["health"] = health
        assert mask(other) != seen, path


def test_a_state_recorded_before_it_said_where_input_goes_gives_the_health_with_nothing_over_the_ship_alone():
    state = _under("nothing")
    del state["input"]["armed"]  # (recorded before mask version 12: no Escape is known to close anything)
    assert _told(mask(state)) == TOLD_IN_REACH
    state["map"].update(open=True)
    state["input"].update(keys="map", clicks="map", rclicks="map")
    assert _told(mask(state)) == [(None, None)] * 5
