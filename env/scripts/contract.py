"""Check the observation contract on recorded runs, at every decision.

    contract.py NAME [NAME ...]        (census folders under env/runs)

For every recorded decision the raw state is put through ftlenv.visible.mask again and the result
is held against a second, independent statement of the contract written out below:
  1. names   every key of the observation is listed here, and every listed key is present
             (so nothing passes the mask that is not named, and nothing named has gone missing);
  2. types   every value has one of the listed types;
  3. ranges  numbers are inside the ranges the game allows;
  4. unknown what the player cannot see is None (never 0, False or an empty list), and what the
             player can see is not None; visibility is re-derived here from the raw state. Where
             the observation may hold None (an enemy, an event dialog, shields, rewards, a room's
             system), None must stand for "absent in the raw state" too, and what the mask derives
             from one raw value (a room's oxygen) must agree with that value, which must itself be
             in range: a mask that drops or pulls a value into range is caught here;
  drawn      every bar is the whole pixels the game draws and every number one a tooltip writes
             (DRAWN below, a second writing of the game's arithmetic): nothing in the observation is
             a number with a fraction but `time`, and each such value is the one counted here from
             the raw state;
  5. given   where the run recorded a digest of what the bot was given ("seen", runner.play), it is
             the digest of the mask applied to the recorded raw state; only for a run recorded
             under this mask's version (its summary line, mask_version): another mask gives
             another digest, so such a run is not checked for this, and the report says so. A decision
             recorded under this mask with no digest is a violation.
The raw state itself must carry no collector error. Exit code 1 if anything is violated.

What this can and cannot catch about `can` (whether the situation lets a player make each action):
the statement here is a second writing of the same reading of the game as visible.refusal (what was
read from the binary or shown on the game), from the same raw state. It catches a slip in one of the
two writings, and a raw value the rule needs that is missing; it cannot catch a belief both share
that the game does not hold. The game itself answers only one way, and only for the actions a bot
asked for: a `can` true that the game does not take is a fault in the run (env.py gives the input
and reads the game's answer), with two exceptions refused after the input instead: a power key that
moves no bar and changes nothing else (the marks a declined key writes allowed, env.py
declined_key_marks), and a crew order whose parked picture shows the same destination marks after
the click. The check derives that answer from the recorded drawings on either side of the order.
A `can` true for an action no bot asked for in a run is never put to the game there. `can` is per action,
not per target: a target the environment does not offer (a beacon off the links, a named sector in a secret sector)
is refused before any input whatever `can` says. A `can` false is never put to the game, since the
environment refuses before any input: a situation the game would take but `can` calls closed is
seen by no run, only where it was tried on the game by hand.
"""

import array
import collections
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import kinds
from ftlenv.visible import SOUND_LOOPS, VERSION, ObservationError, destinations, digest, mask
from runs import by_seed

RUNS = Path(__file__).resolve().parents[1] / "runs"
NONE = type(None)
INT, NUM, FLAG, TEXT = (int,), (int, float), (bool,), (str,)


def maybe(kinds):
    return (*kinds, NONE)


DOOR = {
    "place": maybe(INT),
    "id": INT,
    "room1": INT,
    "room2": INT,
    "drawn": maybe(TEXT),
    "setting": maybe(FLAG),  # only while the pointer could be put on it
    "level": maybe(INT),  # not drawn while the door is hacked
    "locked_down": maybe(FLAG),  # not given under a window that hides it
    "x": INT,
    "y": INT,
    "vertical": FLAG,
    # unknown in a state recorded before mask version 12
    "hacked": maybe(FLAG),
    "hit": maybe(FLAG),
}
ROOM = {
    "id": INT,
    "x": INT,
    "y": INT,
    "w": INT,
    "h": INT,
    "system": maybe(INT),
    "visible": FLAG,
    "oxygen": maybe(INT),
    "fires": maybe(INT),
    "breaches": maybe(INT),
}
OTHER_CREW = {
    "stun": maybe(TEXT),
    "species": TEXT,
    "room": INT,
    "x": INT,
    "y": INT,
    "health": maybe(INT),  # None where the pointer cannot be put on the picture
    "max_health": maybe(INT),
    "mind_controlled": FLAG,
    "fighting": FLAG,
    "drone": FLAG,
}
SHIP = {
    "destinations": maybe(([{"room": INT, "x": INT, "y": INT, "count": INT}],)),
    "hull": INT,
    "max_hull": INT,
    "cloaked": FLAG,
    "destroyed": FLAG,
    "hostile": FLAG,
    "jumping": FLAG,
    "name": TEXT,
}
ABILITY = {"ready": FLAG, "charge": INT, "need": INT}
PLAYER = {
    **SHIP,
    "fuel": INT,
    "missiles": INT,
    "drone_parts": INT,
    "scrap": INT,
    "ftl_charge": INT,
    "ftl_charge_max": INT,
    "evasion": INT,
    "oxygen": INT,
    "weapon_slots": maybe(INT),
    "drone_slots": maybe(INT),
    "autofire_button": maybe(FLAG),
    "shields": maybe(({"layers": INT, "max_layers": INT, "charge": maybe(INT), "super": INT, "super_max": INT},)),
    "reactor": {
        "used": INT,
        "installed": INT,
        "max": INT,
        "available": INT,
        "battery": INT,
        "battery_max": maybe(INT),
        "upgrade_cost": maybe(INT),
    },
    "rooms": maybe(([ROOM],)),
    "systems": [
        {
            "id": INT,
            "name": TEXT,
            "room": INT,
            "power": INT,
            "capacity": INT,
            "effective_power": INT,
            "max_power": maybe(INT),
            "bonus_power": INT,
            "battery_power": INT,
            "health": INT,
            "max_health": INT,
            "ion_locks": INT,
            "hack": INT,
            "manned": INT,
            "functioning": FLAG,
            "subsystem": FLAG,
            "power_cap": INT,
            "power_loss": INT,
            "max_level": maybe(INT),
            "upgrade_cost": maybe(INT),
            "on_fire": maybe(FLAG),
            "breached": maybe(FLAG),
            "occupied": maybe(FLAG),
            "repair_progress": maybe(INT),
            "damage_progress": maybe(INT),
        }
    ],
    "weapons": [
        {
            "slot": INT,
            "name": TEXT,
            "type": TEXT,
            "power": INT,
            "charge": maybe(INT),  # None in a state recorded before the box's height could be told
            "max_charge": maybe(INT),
            "powered": FLAG,
            "autofire": FLAG,
            "targets": INT,
            "target_ship": INT,
            "charge_level": INT,
            "boost_level": INT,
            "hack": INT,
            "charge_levels": maybe(INT),
            "bonus_power": maybe(INT),
            "shots": INT,
            "missiles": INT,
            "damage": INT,
            "shield_piercing": INT,
            "ion": INT,
            "system_damage": INT,
            "crew_damage": INT,
            "fire_chance": INT,
            "breach_chance": INT,
            "stun": INT,
            "length": INT,
            "armed": maybe(FLAG),
        }
    ],
    "drones": [
        {
            "slot": INT,
            "name": TEXT,
            "type": INT,
            "power": INT,
            "powered": FLAG,
            "bonus_power": maybe(INT),
            "deployed": FLAG,
            "dead": FLAG,
            "destroyed_timer": INT,
            "rebuilding": maybe(FLAG),
        }
    ],
    "doors": maybe(([DOOR],)),  # unknown while the star map waits
    "airlocks": maybe(([DOOR],)),
    "crew": [
        {
            "stun": maybe(TEXT),
            "name": TEXT,
            "species": TEXT,
            "room": maybe(INT),
            "x": maybe(INT),
            "y": maybe(INT),
            "health": maybe(INT),
            "max_health": maybe(INT),
            "health_bar": maybe(INT),
            "controllable": FLAG,
            "mind_controlled": FLAG,
            "repairing": maybe(FLAG),
            "fighting": maybe(FLAG),
            "manning": maybe(FLAG),
            "drone": FLAG,
            "skills": [INT],
            "id": maybe(INT),
            "ship": maybe(INT),
            "box": maybe(INT),
            "selected": maybe(FLAG),
            "ability": maybe((bool, ABILITY)),
        }
    ],
    "crew_waiting": maybe(([{"box": INT, "name": TEXT, "species": TEXT, "ability": (bool, ABILITY)}],)),
    "crew_between": maybe(
        (
            [
                {
                    "box": INT,
                    "name": TEXT,
                    "species": TEXT,
                    "health_bar": INT,
                    "selected": FLAG,
                    "ability": (bool, ABILITY),
                }
            ],
        )
    ),
    "crew_count": maybe(INT),
    "crew_full": maybe(FLAG),
    "crew_over_full": maybe(FLAG),
    "intruder_alert": FLAG,
    "boarders": maybe(([OTHER_CREW],)),
    "boarders_complete": maybe(FLAG),
}
ENEMY_DOOR = {k: v for k, v in DOOR.items() if k != "setting"}
ENEMY = {
    **SHIP,
    "doors": maybe(([ENEMY_DOOR],)),
    "airlocks": maybe(([ENEMY_DOOR],)),
    "automated": FLAG,
    "shields": maybe(({"layers": INT, "max_layers": INT, "super": INT, "super_max": INT},)),
    "systems": [
        {
            "id": INT,
            "name": TEXT,
            "room": INT,
            "condition": TEXT,
            "ioned": FLAG,
            "hacked": FLAG,
            "power": maybe(INT),
            "capacity": maybe(INT),
        }
    ],
    "weapons": [
        {
            "slot": INT,
            "name": TEXT,
            "type": TEXT,
            "powered": maybe(FLAG),
            "charge": maybe(INT),
            "max_charge": maybe(INT),
        },
    ],
    "drones": [{"name": TEXT, "type": INT}],
    "rooms": maybe(([ROOM],)),
    "crew": maybe(([OTHER_CREW],)),
    "crew_complete": maybe(FLAG),
}
POINT = {"x": INT, "y": INT}
STORE_KINDS = {
    "weapon",
    "drone",
    "augment",
    "crew",
    "system",
    "fuel",
    "missiles",
    "drone_parts",
    "repair",
    "repair_all",
}
SHOP = {
    "open": FLAG,
    "tab": maybe(TEXT),
    "page": maybe(INT),
    "pages": INT,
    "items": [
        {
            "id": INT,
            "kind": TEXT,
            "name": maybe(TEXT),
            "system": maybe(INT),
            "page": maybe(INT),
            "price": maybe(INT),
            "left": maybe(INT),
            "free": maybe(TEXT),
            "available": FLAG,
        }
    ],
    "sell": maybe(([{"box": INT, "price": INT}],)),
}
STORE_ACTIONS = ("store_open", "buy", "sell")
# the gear's operations (mask version 16): unknown in a state recorded before
POWER = ("weapon_power_on", "weapon_power_off", "drone_power_on", "drone_power_off")
GEAR = (*POWER, "hold_fire", "aim_self", "reorder_weapon", "reorder_drone", "equip")
BOX = {"id": INT, "kind": TEXT, "slot": INT, "holds": maybe(TEXT), "name": maybe(TEXT)}
REWARDS = {
    "scrap": INT,
    "fuel": INT,
    "missiles": INT,
    "drones": INT,
    "crew": INT,
    "hull": INT,
    "weapon": maybe(TEXT),
    "drone": maybe(TEXT),
    "augment": maybe(TEXT),
}
OBSERVATION = {
    "version": INT,
    "started": FLAG,
    "time": NUM,
    "gameover": FLAG,
    "victory": FLAG,
    "windows": [TEXT],
    "difficulty": INT,
    "upgrades_allowed": maybe(FLAG),
    **dict.fromkeys(("cloak", "battery"), maybe(({"lit": FLAG, "on": FLAG, "fill": INT},))),
    "mind": maybe(
        (
            {
                "armed": INT,
                "lit": FLAG,
                "fill": INT,
                "room": maybe(INT),
                "ship": maybe(INT),
                "player_rooms": maybe(([INT],)),
                "enemy_rooms": maybe(([INT],)),
            },
        )
    ),
    "hacking": maybe(
        (
            {
                "armed": INT,
                "launched": FLAG,
                "lit": FLAG,
                "room": maybe(INT),
                "pulse": FLAG,
                "fill": INT,
                "drone": maybe(({"space": INT, "attached": FLAG, "position": POINT},)),
            },
        )
    ),
    "teleporter": maybe(
        ({"armed": INT, "send": FLAG, "recall": FLAG, "cooldown": INT, "room": maybe(INT), "mode": maybe(INT)},)
    ),
    "leave_crew": maybe(({"yes": FLAG, "no": FLAG},)),
    "door_buttons": maybe(({"open": FLAG, "close": FLAG},)),
    "can": maybe(
        (
            {
                **dict.fromkeys(
                    (
                        "power_up",
                        "power_down",
                        "aim",
                        "choose",
                        "jump",
                        "next_sector",
                        "wait",
                        "close",
                        "door",
                        "open_all",
                        "close_all",
                    ),
                    FLAG,
                ),
                "move": maybe(FLAG),
                "move_aboard": maybe(FLAG),
                **dict.fromkeys(
                    (
                        *GEAR,
                        *STORE_ACTIONS,
                        "cloak",
                        "battery",
                        "teleport_send_arm",
                        "teleport_return_arm",
                        "teleport_target",
                        "hacking_arm",
                        "hacking_target",
                        "hacking_pulse",
                        "mind_arm",
                        "mind_disarm",
                        "mind_target",
                        "mind_target_self",
                        "open_leave_crew",
                        "leave_crew",
                        # the two picks the loop that asks holds: not known where it holds none
                        "aim_first",
                        "aim_cancel",
                    ),
                    maybe(FLAG),
                ),
                **dict.fromkeys(("open_map", "open_sector_map", "advance", "advance_frame"), FLAG),
                # unknown in a state recorded before the crew screen was read
                **dict.fromkeys(
                    ("dismiss", "lockdown", "distress_signal", "save_stations", "return_stations"), maybe(FLAG)
                ),
            },
        )
    ),
    "crew_screen": maybe(
        (
            {
                "open": FLAG,
                "locked": FLAG,
                "rows": maybe(([{"row": INT, "name": TEXT, "species": TEXT, "crew": maybe(INT)}],)),
            },
        )
    ),
    "crew_message": maybe(TEXT),
    "sensors": {"own_interior": FLAG, "enemy_interior": FLAG, "enemy_power": FLAG, "enemy_weapon_charge": FLAG},
    "player": PLAYER,
    "enemy": maybe((ENEMY,)),
    "warnings": maybe(({**dict.fromkeys(("sun", "pulsar", "pds", "surge"), maybe(FLAG)), "ftl": maybe(TEXT)},)),
    "hazards": {"nebula": FLAG, "storm": FLAG, "sun_level": FLAG, "pulsar_level": FLAG, "pds": FLAG, "asteroids": FLAG},
    "projectiles": [{"position": POINT, "owner": INT, "space": INT, "type": INT}],
    "space_drones": maybe(([{"position": POINT, "owner": INT, "space": INT, "name": TEXT}],)),
    "map": {
        "sector": INT,
        "here": maybe(INT),
        "locations": maybe(
            (
                [
                    {
                        "id": INT,
                        "x": INT,
                        "y": INT,
                        "links": [INT],
                        "visited": FLAG,
                        "exit": FLAG,
                        "nebula": FLAG,
                        "fleet": FLAG,
                        "boss": FLAG,
                        "store": maybe(FLAG),
                        "distress": maybe(FLAG),
                        "quest": maybe(FLAG),
                    }
                ],
            )
        ),
        "sectors": maybe(
            ([{"id": INT, "level": INT, "kind": INT, "links": [INT], "visited": FLAG, "type": maybe(TEXT)}],)
        ),
        "current_sector": maybe(INT),
        "secret_sector": maybe(FLAG),
        "open": FLAG,
        "choosing_sector": FLAG,
        "distress_signal": maybe(FLAG),
        "fleet": maybe(({"x": INT, "y": INT, "radius": INT},)),
    },
    "sounds": maybe(([{"class": TEXT, "what": TEXT, "frame": INT}],)),
    "loops": maybe((dict.fromkeys(SOUND_LOOPS, maybe(FLAG)),)),
    "music": maybe(TEXT),
    # the count of the loop that asks (runner.Asking), no part of the game: not there where the loop counts nothing
    "limits": maybe(({"requests": maybe(INT), "beacon": maybe(INT), "run": maybe(INT)},)),
    "aim_pending": maybe(({"slot": INT, "room": INT},)),
    "event": maybe(
        (
            {
                "text": TEXT,
                "options": [{"index": INT, "text": TEXT, "enabled": FLAG, "kind": INT, "rewards": maybe((REWARDS,))}],
            },
        )
    ),
    "equipment": maybe(([BOX],)),
    "shop": maybe((SHOP,)),
    "store_button": maybe(FLAG),
    "advanced_edition": maybe(FLAG),
}
ARTILLERY = 11


# ---- DRAWN: what the game draws of a number, written a second time ----
# Every length is counted here pixel by pixel, in none of visible.py's words. The game's arithmetic is single
# precision (single, by an array of C floats); where it cuts a length to a whole number itself the count is that
# number (int() cuts as cvttss2si does), and where it hands the renderer a length with a fraction the count is of
# the pixels whose centre lies inside (centres).
def single(value):
    return array.array("f", [value])[0]


def ratio(part, whole):
    return single(single(part) / single(whole))


def centres(start, end, most):
    """How many of the pixels 0..most-1 have their centre at `start` or after it and before `end`."""
    return sum(1 for pixel in range(most) if start <= pixel + 0.5 < end)


def nearest_pixel(place):
    """The first pixel whose centre is at `place` or after it."""
    pixel = math.floor(single(place))
    return pixel if pixel + 0.5 >= single(place) else pixel + 1


def drawn_ftl(charge, full):  # 74 pixels, all of them only when charged
    return 74 if single(charge) >= single(full) else max(0, math.floor(single(ratio(charge, full) * 74)))


def drawn_shield(shields):  # 92 pixels; no bar while a super shield stands
    if shields["super"] > 0:
        return None
    return centres(0, single(ratio(shields["charge"], shields["charge_time"]) * 92), 92)


def drawn_weapon(weapon, weapons):  # -> (lit, height): a box at most 33 high, by the longest weapon's time
    longest = max(-100.0, *(single(one["max_charge"]) for one in weapons))
    height = single(single(ratio(weapon["max_charge"], longest) * 33) * single(weapon["cooldown_modifier"]))
    height = max(1, int(height))
    return centres(0, single(ratio(weapon["charge"], weapon["max_charge"]) * height), height), height


def drawn_enemy_weapon(raw_ship, weapon):  # -> (powered, lit, of): a bar of 31, rounded up
    if raw_ship["jump_animation"] or raw_ship["destroyed"]:
        return None, None, None
    if not weapon["drawn_powered"]:
        return (False if weapon["drawn_show_charge"] else None), None, None
    if not weapon["drawn_show_charge"] and weapon["drawn_hack"] <= 0:
        return None, None, None
    level = single(weapon["drawn_level"])
    return True, (min(31, math.ceil(single(level * 31))) if level > 0 else 0), 31


def drawn_system(system):  # -> (repair, sabotage): 16 pixels each, the repair's from the right
    repair, sabotage = ratio(system["repair_progress"], 100), ratio(system["damage_progress"], 100)
    return (
        centres(single(single(1 - repair) * 16), 16.5, 16) if repair > 0 else 0,
        min(16, int(single(16 * sabotage))) if sabotage > 0 else 0,
    )


def drawn_drone(timer):  # 39 pixels for ten seconds
    return min(39, int(single(ratio(timer, 10) * 39))) if timer > 0 else 0


def drawn_air(level):  # 26 shades, the last four striped: 0 empty .. 26 full
    level = max(0.0, single(level))
    shade = int(single(single(100 - level) * 0.25))
    return 26 - shade - (1 if level <= 5 else 0)


def told_health(member):  # the tooltip's two whole numbers
    return max(1, int(single(member["health"]))), int(single(member["max_health"]))


def drawn_health(member):  # the crew box's bar, 49 pixels, never none for one with health
    lit = int(single(ratio(member["health"], member["max_health"]) * 49))
    return 1 if member["health"] > 0 and lit <= 0 else min(49, max(0, lit))


def drawn_ability(ability):  # the crew box's other bar, 21 pixels
    lit = int(single(ratio(ability["charge"], ability["need"]) * 21))
    return {"ready": ability["ready"], "charge": min(21, max(0, lit)), "need": 21}


def drawn_point(point):
    return {"x": nearest_pixel(point["x"]), "y": nearest_pixel(point["y"])}


REACTOR_LIMIT = 25  # the most reactor bars the upgrade screen sells up to (ReactorButton::OnClick)
# a room's stored oxygen level: it undershoots zero while a fire burns in the room, with no floor of the game's
# (visible.OXYGEN_FULL), and the screen shows it as empty; it never exceeded 100
OXYGEN_RAW = (-math.inf, 100)
WINDOWS = {
    "choice",
    "menu",
    "gameover",
    "options",
    "input",
    "ship",
    "store",
    "upgrades",
    "crew",
    "equipment",
    "leave_crew",
    "write_error",
}


def selectable(ship):
    """Whether the game selects a room of the other ship under the pointer, as far as its cloak goes, by what the
    screen has of it: its flag down or crew of ours aboard, and, of a hostile ship, its floor not withheld from the
    picture (the game draws a hostile ship's floor by the cloak's own switch, which the flag follows a frame late)."""
    flag = ship["player_crew_aboard"] is True or ship["cloaked"] is False
    return flag and not (ship["hostile"] is True and ship.get("drawn") == "hull")


def situation(raw):
    """`can`, stated again from the raw state (a second writing, apart from ftlenv.visible; gearcheck.py
    uses it too): None unless the state says where input goes and what the JUMP button tells; then each
    action as the game's input path decides it (keys and clicks to the ship, the dialog or the star
    map; the JUMP key's conditions). Per action, not per target: which beacon, sector, room or crew
    member is the environment's to refuse."""
    inputs, jump_key = raw.get("input"), raw.get("jump_key")
    known = isinstance(inputs, dict) and isinstance(jump_key, dict) and "rclicks" in inputs
    known = known and (not raw.get("enemy") or "player_crew_count" in raw["enemy"])
    known = known and "enemy_ship" in raw["map"]
    if not known or "armed" not in inputs or "door_buttons" not in raw:
        return None
    keys, clicks = inputs["keys"], inputs["clicks"]
    enemy, event, world, player = raw.get("enemy"), raw.get("event"), raw["map"], raw["player"]
    ours = bool(enemy) and enemy["player_crew_count"] > 0  # the jump key's count
    ship = keys == "ship" and clicks == "ship"
    on_map = world.get("open") is True or world.get("choosing_sector") is True
    if event or world.get("waiting") is True:
        star_map = False
    elif on_map:
        star_map = clicks == "map" and keys == "map"
    else:
        star_map = (
            keys == "ship"
            and player["ftl_charge"] >= player["ftl_charge_max"]
            and jump_key["engines"] is True
            and jump_key["pilot"] is True
            and raw["ftl_button"]["active"] is True
            and not ours
        )
    others = set(seen_windows(raw)) - {"choice"}
    escape = keys not in ("write_error", "input") and not keys.startswith("nowhere")
    ahead_of_map = bool(others & {"leave_crew", "store"})  # what Escape closes before it looks at the star map
    stuck = not ahead_of_map and on_map and world.get("waiting") is True
    if raw.get("crew_screen", {}).get("over_full") and "ship" in others:
        stuck = stuck or not (ahead_of_map or on_map or "options" in others)
    fuel = player["fuel"] >= 1
    choosing = world.get("choosing_sector") is True
    drawn = world["open"] and not raw["jumping"] and clicks == "map"
    beacon = star_map and drawn and not choosing
    end_lit = beacon and world["buttons"]["next_sector"]["active"]
    wait_lit = beacon and world["buttons"]["wait"]["active"]
    expected = {
        "power_up": keys == "ship",
        "power_down": keys == "ship",
        "aim": bool(enemy)
        and enemy["hostile"] is True
        and enemy["destroyed"] is False
        and enemy.get("drawn") == "interior"
        and selectable(enemy)
        and ship,
        "move": (ship and inputs["rclicks"] == "ship" and player.get("drawn") == "interior")
        if "destinations" in player
        else None,
        "move_aboard": (ship and inputs["rclicks"] == "ship" and bool(enemy) and enemy.get("drawn") == "interior")
        if "destinations" in player
        else None,
        "choose": bool(event) and keys == "choice",
        "jump": beacon and fuel,
        "next_sector": (drawn and star_map and choosing) or (end_lit and world["secret_sector"]),
        "open_sector_map": end_lit and not world["secret_sector"],
        "wait": star_map and not choosing and wait_lit,
        "close": (not others and not on_map)
        or "gameover" in others
        or (
            escape
            and raw["gameover"] is False
            and (ahead_of_map or on_map or bool(others & {"options", "ship", "menu"}))
            and not stuck
        ),
    }
    # the star map's key with the map closed, and whether game time would pass: nothing that ends a step at once
    # (a dialog, the game over, a window that is not a dialog still opening and not under a jump), nor the star map
    # open with no WAIT running
    expected["open_map"] = star_map and not on_map
    windows = raw["windows"]
    held = bool(event) or raw["gameover"] is not False or (bool(windows) and "choice" not in windows)
    held = held and (bool(event) or raw["gameover"] is not False or raw["jumping"] is False)
    passes = not held and not (on_map and world.get("waiting") is not True)
    expected["advance"] = expected["advance_frame"] = passes
    # the two picks that send the game nothing: the loop's own (runner.Asking), not known from the state
    expected |= dict.fromkeys(("aim_first", "aim_cancel"))
    buttons = raw.get("special", {}).get("leave_crew")
    expected["leave_crew"] = (
        None if buttons is None else bool(clicks == "leave_crew" and buttons and (buttons["yes"] or buttons["no"]))
    )
    expected["open_leave_crew"] = (
        None
        if buttons is None
        else bool(
            not on_map
            and not event
            and not world["waiting"]
            and "leave_crew" not in others
            and keys == "ship"
            and ours
            and player["ftl_charge"] >= player["ftl_charge_max"]
            and jump_key["engines"]
            and jump_key["pilot"]
            and raw["ftl_button"]["active"]
        )
    )
    if isinstance(raw.get("crew_screen"), dict):
        lit = world.get("open") is True and not choosing and clicks == "map"
        expected["distress_signal"] = (
            lit and world["waiting"] is False and world["buttons"]["distress"]["active"] is True
        )
        expected |= dict.fromkeys(("lockdown", "save_stations", "return_stations"), keys == "ship")
        expected["dismiss"] = crew_rows_shown(raw, on_map) and raw["crew_screen"]["counted"] > 1
    else:
        expected |= dict.fromkeys(("dismiss", "lockdown", "distress_signal", "save_stations", "return_stations"))
    rclicks = inputs["rclicks"] in ("ship", "disarm")
    gear = {
        "weapon_power_on": keys == "ship",
        "weapon_power_off": clicks == "ship" and rclicks,
        "drone_power_on": keys == "ship",
        "drone_power_off": clicks == "ship" and rclicks,
        "hold_fire": ship and rclicks,
        "aim_self": ship and player.get("drawn") == "interior",
        "reorder_weapon": clicks == "ship",
        "reorder_drone": clicks == "ship",
        "equip": isinstance(raw.get("equipment"), dict) and screen(raw),
    }
    for name in ("cloak", "battery"):
        expected[name] = (
            (keys == "ship" and raw["special"][name] is not False) if name in raw.get("special", {}) else None
        )
    tele = raw.get("special", {}).get("teleporter")
    for name in ("teleport_send_arm", "teleport_return_arm"):
        expected[name] = None if tele is None else keys == "ship" and bool(tele)
    expected["teleport_target"] = (
        None
        if tele is None
        else bool(
            clicks == "ship"
            and tele
            and tele["armed"]
            and enemy
            and enemy["drawn"] == "interior"
            and not enemy["destroyed"]
            and selectable(enemy)
        )
    )
    hack = raw.get("special", {}).get("hacking")
    for name in ("hacking_arm", "hacking_pulse"):
        expected[name] = (
            None if hack is None else bool(keys == "ship" and hack and hack["launched"] == (name == "hacking_pulse"))
        )
    expected["hacking_target"] = (
        None
        if hack is None
        else bool(
            clicks == "ship"
            and hack
            and not hack["launched"]
            and hack["armed"]
            and enemy
            and enemy["drawn"] == "interior"
            and not enemy["destroyed"]
            and selectable(enemy)
        )
    )
    mind = raw.get("special", {}).get("mind")
    if mind is None:
        expected.update(dict.fromkeys(("mind_arm", "mind_disarm", "mind_target", "mind_target_self")))
    else:
        expected["mind_arm"] = bool(mind and keys == "ship")
        aimed = bool(mind and mind["armed"] and clicks == "ship")
        expected["mind_disarm"] = aimed and inputs["rclicks"] == "disarm"
        for name, side in (("mind_target", "enemy"), ("mind_target_self", "player")):
            target = raw.get(side)
            sees = (
                target
                and target["drawn"] == "interior"
                and (side == "player" or (not target["destroyed"] and not mind["shield"] and selectable(target)))
                if mind
                else False
            )
            expected[name] = bool(aimed and sees and any(mind["dark"] or not r["blacked_out"] for r in target["rooms"]))
    families = (
        (tele, ("teleport_send_arm", "teleport_return_arm", "teleport_target")),
        (hack, ("hacking_arm", "hacking_target", "hacking_pulse")),
        (mind, ("mind_arm", "mind_disarm", "mind_target", "mind_target_self")),
    )
    if keys == "ship" and any(box and box["armed"] for box, _ in families):
        for box, names in families:
            if box is not None and not (box and box["armed"]):
                expected.update(dict.fromkeys(names, False))
        expected["aim"] = False
        for name in (
            "aim_self",
            "hold_fire",
            "reorder_weapon",
            "reorder_drone",
            "weapon_power_on",
            "drone_power_on",
            "weapon_power_off",
            "drone_power_off",
        ):
            gear[name] = False
    works = Check.doors_work(raw)
    lit = raw["door_buttons"] or {"open": False, "close": False}
    expected["open_all"] = works and keys == "ship" and lit["open"] is True
    expected["close_all"] = works and keys == "ship" and lit["close"] is True
    expected["door"] = works and clicks == "ship" and inputs["armed"] is False
    expected.update(
        Check.store_situation(raw, keys, clicks) if isinstance(raw.get("shop"), dict) else dict.fromkeys(STORE_ACTIONS)
    )
    return {**expected, **(gear if isinstance(raw.get("equipment"), dict) else dict.fromkeys(GEAR))}


def shown_crew(raw):
    inputs = raw.get("input") or {}
    listed = "crew_boxes" in inputs and "selected_crew" in inputs
    boxes = {(box["ship"], box["id"]): n for n, box in enumerate(inputs.get("crew_boxes", ()), 1) if box}
    for side, name in enumerate(("player", "enemy")):
        ship = raw.get(name) or {}
        for member in ship.get("crew", ()):
            if member["owner"] == 0 and not member["dead"]:
                box = boxes.get((side, member["id"]))
                if ship.get("drawn") == "interior" or box is not None or (not listed and not member.get("drone")):
                    yield side, member, box


def crew_rows_shown(raw, on_map):
    inputs, windows, screen = raw["input"], raw["windows"], raw["crew_screen"]
    in_front = inputs["clicks"] == "ship_screens" and raw["jumping"] is False
    opened = "crew" in windows and "ship" in windows
    if "crew" in windows:
        known = opened and in_front
    elif "ship" in windows:
        known = in_front and screen["locked"] is False
    else:
        button = isinstance(raw.get("upgrade_button"), dict) and raw["upgrade_button"]["active"] is True
        known = inputs["keys"] == "ship" and button and not windows and not on_map and raw["jumping"] is False
    return known


def screen(raw):
    """Whether a player has the equipment screen before them or can bring it there now, stated again from the
    raw state: a tab of the ship's screens or the store that shows or takes the click, or its key."""
    inputs, way = raw["input"], raw["equipment"]["way"]
    if inputs["clicks"] in ("ship_screens", "store"):
        return way in ("shown", "tab")
    return way == "key" and inputs["keys"] == "ship" and inputs["clicks"] == "ship"


def seen_windows(raw):
    """The front focus window and its tabs, plus any separately drawn overlay.
    The arrival sets the store and dialog flags before the jump animation finishes."""
    windows = raw["windows"]
    front = (raw.get("input") or {}).get("clicks")
    if front is None:
        return windows
    if raw.get("jumping") and front in ("choice", "store"):
        return [w for w in windows if w in ("leave_crew", "write_error")]
    tabs = {"ship_screens": {"ship", "upgrades", "crew", "equipment"}, "store": {"store", "equipment"}}
    return [
        w for w in windows if (front != "ship" and w in tabs.get(front, {front})) or w in ("leave_crew", "write_error")
    ]


class Check:
    """Collects violations of one run; `problems` counts them by kind and keeps the first of each."""

    def __init__(self, current=False):
        self.current = current
        self.unanchored = collections.Counter()
        self.problems = collections.OrderedDict()
        self.refused = "mask refused the raw state"  # the kind of that finding

    def fail(self, kind, where, detail=""):
        entry = self.problems.setdefault(kind, {"count": 0, "first": f"{where} {detail}".strip()})
        entry["count"] += 1

    def expect(self, condition, kind, where, detail=""):
        if not condition:
            self.fail(kind, where, detail)

    # ---- 1 and 2: names and types ----
    def shape(self, value, spec, path, where):
        if isinstance(spec, dict):
            if not isinstance(value, dict):
                return self.fail(f"type {path}", where, f"{type(value).__name__}, object expected")
            for key in value.keys() - spec.keys():
                self.fail(f"not named {path}.{key}", where)
            for key in spec.keys() - value.keys():
                self.fail(f"missing {path}.{key}", where)
            for key in value.keys() & spec.keys():
                self.shape(value[key], spec[key], f"{path}.{key}", where)
        elif isinstance(spec, list):
            if not isinstance(value, list):
                return self.fail(f"type {path}", where, f"{type(value).__name__}, list expected")
            for item in value:
                self.shape(item, spec[0], f"{path}[]", where)
        else:
            for kind in spec:
                if isinstance(kind, type(value)) and isinstance(kind, (dict, list)):
                    return self.shape(value, kind, path, where)
            # bool is an int in Python: a flag where a number is expected is still a mistake
            if type(value) not in [kind for kind in spec if not isinstance(kind, (dict, list))]:
                self.fail(f"type {path}", where, f"{type(value).__name__} {value!r}")
        return None

    # ---- 3: ranges ----
    def ship_ranges(self, ship, name, where):
        self.expect(0 <= ship["hull"] <= ship["max_hull"], f"range {name}.hull", where, f"{ship['hull']}")
        shields = ship["shields"]
        if shields:
            # five, not the player's four: some enemy blueprints allow a shield system of level 10
            # (JELLY_CROISSANT_DLC was met with it in a late sector)
            self.expect(
                0 <= shields["layers"] <= shields["max_layers"] <= 5, f"range {name}.shields", where, f"{shields}"
            )
            self.expect(0 <= shields["super"] <= max(shields["super_max"], 5), f"range {name}.super", where)
        rooms = {room["id"] for room in ship["rooms"] or ()}
        self.expect(len(rooms) == len(ship["rooms"] or ()), f"range {name}.rooms unique", where)
        for room in ship["rooms"] or ():
            self.expect(room["w"] > 0 and room["h"] > 0, f"range {name}.room size", where)
            if room["oxygen"] is not None:
                self.expect(0 <= room["oxygen"] <= 26, f"range {name}.room oxygen", where, f"{room['oxygen']}")
            for key in ("fires", "breaches"):
                if room[key] is not None:
                    self.expect(room[key] >= 0, f"range {name}.room {key}", where)
            self.expect(room["system"] is None or 0 <= room["system"] <= 15, f"range {name}.room system", where)
        # one system of a kind, except artillery: the flagship carries four
        ids = [system["id"] for system in ship["systems"] if system["id"] != ARTILLERY]
        self.expect(len(set(ids)) == len(ids), f"range {name}.systems unique", where)
        for system in ship["systems"]:
            self.expect(0 <= system["id"] <= 15, f"range {name}.system id", where, f"{system['id']}")
            self.expect(
                ship["rooms"] is None or system["room"] in rooms,
                f"range {name}.system room",
                where,
                f"{system['room']}",
            )
        marks = ship["destinations"]
        if marks is not None:
            tiles = [(m["room"], m["y"], m["x"]) for m in marks]
            self.expect(tiles == sorted(set(tiles)), f"range {name}.destinations sorted tiles", where)
            for mark in marks:
                self.expect(mark["room"] in rooms and mark["count"] > 0, f"range {name}.destination", where)
        for member in (ship["crew"] or []) + (ship.get("boarders") or []):
            self.expect(member["stun"] in (None, "none", "stunned"), f"range {name}.crew stun", where)
            if member["health"] is not None:  # None where its picture cannot be pointed at
                self.expect(
                    1 <= member["health"] <= member["max_health"],
                    f"range {name}.crew health",
                    where,
                    f"{member['health']}/{member['max_health']}",
                )

    def ranges(self, raw, obs, where):
        player, enemy, world = obs["player"], obs["enemy"], obs["map"]
        self.expect(obs["difficulty"] in (0, 1, 2), "range difficulty", where)
        self.expect(set(obs["windows"]) <= WINDOWS, "range windows", where, f"{obs['windows']}")
        self.ship_ranges(player, "player", where)
        for key in ("fuel", "missiles", "drone_parts", "scrap"):
            self.expect(player[key] >= 0, f"range player.{key}", where, f"{player[key]}")
        self.expect(
            0 <= player["ftl_charge"] <= player["ftl_charge_max"] == 74,
            "range player.ftl_charge",
            where,
            f"{player['ftl_charge']}/{player['ftl_charge_max']}",
        )
        if player["shields"] and player["shields"]["charge"] is not None:
            self.expect(0 <= player["shields"]["charge"] <= 92, "range player.shields charge", where)
        self.expect(0 <= player["evasion"] <= 100, "range player.evasion", where, f"{player['evasion']}")
        self.expect(0 <= player["oxygen"] <= 100, "range player.oxygen", where, f"{player['oxygen']}")
        reactor = player["reactor"]
        self.expect(0 <= reactor["used"] <= reactor["max"] <= reactor["installed"] <= 25, "range reactor", where)
        self.expect(reactor["battery"] >= 0, "range reactor.battery", where)
        for system in player["systems"]:
            self.expect(
                0 <= system["power"] <= system["capacity"],
                "range player.system power",
                where,
                f"{system['name']} {system['power']}/{system['capacity']}",
            )
            self.expect(
                0 <= system["health"] <= system["max_health"] <= system["capacity"],
                "range player.system health",
                where,
                f"{system['name']} {system['health']}/{system['max_health']}/{system['capacity']}",
            )
            self.expect(system["hack"] in (0, 1, 2), "range player.system hack", where, f"{system['hack']}")
            for key in ("repair_progress", "damage_progress"):
                self.expect(system[key] is None or 0 <= system[key] <= 16, f"range player.system {key}", where)
            if system["max_level"] is not None:
                self.expect(
                    1 <= system["capacity"] <= system["max_level"] <= 8,
                    "range player.system max_level",
                    where,
                    f"{system['name']} {system['capacity']}/{system['max_level']}",
                )
            if system["upgrade_cost"] is not None:
                self.expect(system["upgrade_cost"] > 0, "range player.system upgrade_cost", where)
        if reactor["upgrade_cost"] is not None:
            self.expect(reactor["upgrade_cost"] > 0, "range reactor.upgrade_cost", where)
        for weapon in player["weapons"]:
            if weapon["charge"] is not None:
                self.expect(
                    0 <= weapon["charge"] <= weapon["max_charge"] <= 33 and weapon["max_charge"] >= 1,
                    "range player.weapon charge",
                    where,
                    f"{weapon['name']} {weapon['charge']}/{weapon['max_charge']}",
                )
            self.expect(weapon["power"] >= 0 and weapon["targets"] >= 0, "range player.weapon", where)
        self.expect(
            [m["id"] for m in player["crew"]] == list(range(len(player["crew"]))), "range player.crew handles", where
        )
        for drone in player["drones"]:
            self.expect(0 <= drone["destroyed_timer"] <= 39, "range player.drone destroyed_timer", where)
        for member in (*player["crew"], *(player["crew_between"] or ())):
            self.expect(member["health_bar"] is None or 0 <= member["health_bar"] <= 49, "range crew health_bar", where)
        for member in (*player["crew"], *(player["crew_between"] or ()), *(player["crew_waiting"] or ())):
            if member["ability"]:
                self.expect(
                    0 <= member["ability"]["charge"] <= member["ability"]["need"] == 21, "range crew ability", where
                )
        for member in player["crew"]:
            self.expect(len(member["skills"]) == 6, "range player.crew skills", where)
            # CrewMember::GetSkillLevel: 1 untrained, 2 and 3 the two trained levels
            self.expect(all(1 <= level <= 3 for level in member["skills"]), "range player.crew skills", where)
        if enemy:
            self.ship_ranges(enemy, "enemy", where)
            for system in enemy["systems"]:
                self.expect(system["condition"] in ("ok", "damaged", "destroyed"), "range enemy.system", where)
                if system["power"] is not None:
                    self.expect(0 <= system["power"] <= system["capacity"], "range enemy.system power", where)
            for weapon in enemy["weapons"]:
                if weapon["charge"] is not None:
                    self.expect(0 <= weapon["charge"] <= weapon["max_charge"] == 31, "range enemy.weapon charge", where)
        count = len(world["locations"] or ())
        here = world["here"]
        beacons = world["open"] and not world["choosing_sector"]
        self.expect(here == (raw["map"].get("here") if beacons else None), "range map.here", where)
        self.expect(here is None or 0 <= here < count, "range map.here", where)
        self.expect(0 <= world["sector"] <= 7, "range map.sector", where)
        current = world["current_sector"]
        self.expect(current is None or 0 <= current < len(world["sectors"] or ()), "range map.current_sector", where)
        for index, place in enumerate(world["locations"] or ()):
            self.expect(place["id"] == index, "range map.location id", where)
            self.expect(all(0 <= link < count for link in place["links"]), "range map.links", where)
        for index, sector in enumerate(world["sectors"] or ()):
            self.expect(sector["id"] == index and 0 <= sector["level"] <= 7, "range map.sectors", where)
            self.expect(all(0 <= link < len(world["sectors"]) for link in sector["links"]), "range sector links", where)
        shop = obs["shop"]
        if shop:
            self.expect(shop["tab"] in (("buy", "sell") if shop["open"] else (None,)), "range shop.tab", where)
            self.expect(shop["pages"] in (1, 2), "range shop.pages", where)
            self.expect(
                1 <= shop["page"] <= shop["pages"] if shop["open"] else shop["page"] is None, "range shop.page", where
            )
            for item in shop["items"]:
                self.expect(item["kind"] in STORE_KINDS, "range shop.item kind", where, item["kind"])
                self.expect(item["left"] is None or item["left"] >= 0, "range shop.item left", where, f"{item}")
                self.expect(item["page"] in (None, 1, 2), "range shop.item page", where, f"{item}")
                gone = item["left"] == 0  # a sold-out box: the screen draws neither name nor price
                self.expect((item["price"] is None) == gone, "range shop.item price", where, f"{item}")
                self.expect(gone or item["price"] >= 0, "range shop.item price", where, f"{item}")
                named = not gone and item["kind"] in ("weapon", "drone", "augment", "crew", "system")
                self.expect((item["name"] is not None) == named, "range shop.item name", where, f"{item}")
                self.expect(
                    (item["system"] is not None) == (named and item["kind"] == "system"),
                    "range shop.item system",
                    where,
                )
                self.expect(item["free"] is None or item["system"] == 4, "range shop.item free", where, f"{item}")
                self.expect(not (item["available"] and gone), "range shop.item available", where, f"{item}")
        if obs["event"]:
            options = obs["event"]["options"]
            self.expect([o["index"] for o in options] == list(range(len(options))), "range event.options", where)

    # ---- 4: unknown is None, known is not ----
    def hidden(self, value, kind, where):
        self.expect(value is None, kind, where, f"{value!r} where the player cannot see")

    def shown(self, value, kind, where):
        self.expect(value is not None, kind, where, "None where the player can see")

    def interior(self, raw_ship, ship, name, where, pointed):
        """Rooms, re-derived from the raw state: the game's own blacked-out flag decides."""
        dark = {room["id"] for room in raw_ship["rooms"] if room.get("blacked_out") is not False}
        if raw_ship.get("drawn") != "interior":
            self.hidden(ship["rooms"], f"unknown {name}.rooms", where)
            people = "boarders" if name == "player" else "crew"
            self.hidden(ship[people], f"unknown {name}.{people}", where)
            return {r["id"] for r in raw_ship["rooms"]}
        self.shown(ship["rooms"], f"known {name}.rooms", where)
        # a ship without an oxygen system (an automated scout) has no level, and its floors are drawn empty; in a
        # state recorded before the drawn level was read (`drawn_oxygen`) such a room's air is unknown
        stored = {room["id"]: room for room in raw_ship["rooms"]}
        for room in ship["rooms"] or ():
            self.expect(room["visible"] == (room["id"] not in dark), f"unknown {name}.room visible", where)
            raw_room = stored[room["id"]]
            self.expect(room["system"] == raw_room.get("system"), f"known {name}.room system", where)
            level = raw_room["drawn_oxygen"] if "drawn_oxygen" in raw_room else raw_room.get("oxygen")
            if room["id"] not in dark and level is not None:
                low, high = OXYGEN_RAW
                self.expect(low < level <= high, f"range raw {name}.room oxygen", where, f"{level}")
                self.expect(room["oxygen"] == drawn_air(level), f"known {name}.room oxygen", where, f"{room['oxygen']}")
            for key in ("oxygen", "fires", "breaches"):
                if room["id"] in dark:
                    self.hidden(room[key], f"unknown {name}.room {key}", where)
                elif key == "oxygen" and level is None:
                    self.expect(room[key] is None, f"known {name}.room oxygen without an oxygen system", where)
                else:
                    self.shown(room[key], f"known {name}.room {key}", where)
        self.strangers(raw_ship, ship["boarders" if name == "player" else "crew"], dark, name, where, pointed)
        return dark

    def strangers(self, raw_ship, given, dark, name, where, pointed):
        """Crew not ours in the rooms seen into: where each picture is drawn, and the health its tooltip writes
        (none where the pointer cannot be put on the picture: `pointed`, pointer_reaches)."""
        want = [
            (
                m["room"],
                nearest_pixel(m["x"]),
                nearest_pixel(m["y"]),
                str(m["species"]),
                *(told_health(m) if pointed else (None, None)),
            )
            for m in raw_ship["crew"]
            if m["owner"] != 0 and not m["dead"] and m["room"] not in dark
        ]
        got = [(m["room"], m["x"], m["y"], str(m["species"]), m["health"], m["max_health"]) for m in given or ()]
        self.expect(sorted(got, key=repr) == sorted(want, key=repr), f"drawn {name}.crew not ours", where, f"{got}")

    def crew_drawn(self, raw, obs, where):
        """Each of ours as its picture and its box show it."""
        ours = list(shown_crew(raw))
        self.expect(len(ours) == len(obs["player"]["crew"]), "known player.crew", where)
        for (side, raw_member, box), member in zip(ours, obs["player"]["crew"], strict=False):
            self.expect(member["box"] == box, "known player.crew box", where)
            for field in ("name", "species", "drone", "mind_controlled", "controllable"):
                self.expect(member[field] == raw_member[field], f"known player.crew {field}", where)
            stands = raw[("player", "enemy")[side]]
            floor = stands.get("drawn") == "interior"
            for field in ("room", "repairing", "fighting", "manning"):
                if floor:
                    self.expect(member[field] == raw_member[field], f"known player.crew {field}", where)
                else:
                    self.hidden(member[field], f"unknown player.crew {field}", where)
            # its picture on a floor that is drawn; its health in the tooltip's numbers where the picture stands
            # in a room seen into and the pointer can be put on it, and as the bar of its box where it has one
            for field in ("x", "y"):
                if floor:
                    self.expect(member[field] == nearest_pixel(raw_member[field]), f"known player.crew {field}", where)
                else:
                    self.hidden(member[field], f"unknown player.crew {field}", where)
            lit = floor and any(r["id"] == raw_member["room"] and r["blacked_out"] is False for r in stands["rooms"])
            told = told_health(raw_member) if lit and self.pointer_reaches(raw) else (None, None)
            self.expect((member["health"], member["max_health"]) == told, "drawn player.crew health", where)
            bar = None if box is None else drawn_health(raw_member)
            self.expect(member["health_bar"] == bar, "drawn player.crew health_bar", where)
            if member["ability"]:
                self.expect(
                    member["ability"] == drawn_ability(raw_member["ability"]), "drawn player.crew ability", where
                )
            self.expect(member["ship"] == raw_member.get("on_ship"), "known player.crew ship", where)
            self.expect(member["ship"] in (None, -1, 0, 1), "range player.crew ship", where, f"{member['ship']}")

    def present(self, raw, obs, where):
        """None in the observation only where the raw state has nothing either."""
        for key in ("enemy", "event"):
            self.expect((obs[key] is None) == (raw.get(key) is None), f"known {key}", where, f"raw {key} present")
        self.expect(obs["windows"] == seen_windows(raw), "known windows", where, f"{obs['windows']}")
        self.store_screen(raw, obs, where)
        self.equipment_screen(raw, obs, where)
        for side in ("player", "enemy"):
            if obs[side] is not None:
                shields = raw[side].get("shields")
                self.expect(
                    (obs[side]["shields"] is None) == (not isinstance(shields, dict)), f"known {side}.shields", where
                )
        self.crew_drawn(raw, obs, where)
        # what the inputs left selected: known exactly when the raw state says (a record made before
        # it was read has none of it); a place in the crew list counts from 1 and is one of the boxes
        inputs = raw.get("input") if isinstance(raw.get("input"), dict) else {}
        listed = "crew_boxes" in inputs and "selected_crew" in inputs
        read = isinstance(raw.get("crew_screen"), dict)  # crew observations, mask version 18
        for member in obs["player"]["crew"]:
            self.expect(listed or member["box"] is None, "known player.crew box", where)
            self.expect((member["selected"] is None) != listed, "known player.crew selected", where)
            if member["box"] is None:  # the ability's charge is on the crew box alone
                self.expect(member["ability"] is None, "unknown player.crew ability without a box", where)
            else:
                self.expect(1 <= member["box"] <= len(inputs["crew_boxes"]), "range player.crew box", where)
                self.expect((member["ability"] is not None) is read, "known player.crew ability", where)
        # the boxes of the crew list whose member is not among the crew above: waiting for the clone bay, or alive
        # and on neither ship
        for name in ("crew_waiting", "crew_between"):
            self.expect((obs["player"][name] is not None) is read, f"known player.{name}", where)
        if read:
            boxes = dict(enumerate(inputs["crew_boxes"], 1))
            others = [n for n, box in boxes.items() if box and n not in [m["box"] for m in obs["player"]["crew"]]]
            others = [n for n in others if boxes[n].get("away") != "dead"]  # (lua/crew.lua)
            between = [n for n in others if boxes[n].get("away") == "between_ships"]
            for name, want in (("crew_waiting", [n for n in others if n not in between]), ("crew_between", between)):
                self.expect([m["box"] for m in obs["player"][name] or ()] == want, f"range player.{name}", where)
                for member in obs["player"][name] or ():
                    held = boxes[member["box"]]
                    if held.get("ship") in (0, 1):  # still on a ship's list in the loop of its death
                        held = next(m for m in raw[("player", "enemy")[held["ship"]]]["crew"] if m["id"] == held["id"])
                    if "health_bar" in member:
                        self.expect(
                            member["health_bar"] == drawn_health(held), f"drawn player.{name} health_bar", where
                        )
                    if member["ability"]:
                        self.expect(
                            member["ability"] == drawn_ability(held["ability"]), f"drawn player.{name} ability", where
                        )
        for name, raw_name in (("crew_count", "counted"), ("crew_full", "full"), ("crew_over_full", "over_full")):
            want = raw["crew_screen"][raw_name] if read else None
            self.expect(obs["player"][name] == want, f"known player.{name}", where)
        # what is on the crew screen and the distress button: situation() states again when they are known
        self.expect((obs["crew_screen"] is not None) is read, "known crew_screen", where)
        if not read:
            self.expect(obs["map"]["distress_signal"] is None, "known map.distress_signal", where)
        self.expect(obs["crew_message"] == raw.get("crew_message"), "known crew_message", where)
        for name in ("weapons", "drones"):  # the bonus bars are drawn in the box, powered or not
            for item, stored in zip(obs["player"][name], raw["player"].get(name) or [], strict=True):
                bonus = stored.get("bonus_power")
                self.expect(item["bonus_power"] == bonus, f"as read player.{name} bonus_power", where)
        self.bars(raw, obs, where)
        armed = inputs.get("armed_slot")
        for weapon in obs["player"]["weapons"]:
            self.expect((weapon["armed"] is None) == (armed is None), "known player.weapon armed", where)
        self.expect(
            armed is None or armed == -1 or sum(bool(w["armed"]) for w in obs["player"]["weapons"]) == 1,
            "range player.weapon armed",
            where,
        )
        # the upgrade screen (a record made before it was read has none of it)
        self.expect(
            (obs["upgrades_allowed"] is None) == (not isinstance(raw.get("upgrade_button"), dict)),
            "known upgrades_allowed",
            where,
        )
        # read with the screen, a price is absent from the raw state where none is shown
        screen = isinstance(raw.get("upgrade_button"), dict)
        if screen:
            # the ship button takes a click only when it is active, no window or star map (sector
            # choice included) is open, and the ship is not jumping (CommandGui::LButtonDown)
            world = raw["map"]
            usable = (
                raw["upgrade_button"]["active"] is True
                and not raw["windows"]
                and not world.get("open")
                and not world.get("choosing_sector")
                and raw["jumping"] is False
            )
            self.expect(obs["upgrades_allowed"] is usable, "upgrades_allowed as the click path decides", where)
        self.situation(raw, obs, where)
        for system, stored in zip(obs["player"]["systems"], raw["player"]["systems"], strict=True):
            self.expect((system["max_level"] is None) == ("max_level" not in stored), "known system max_level", where)
            if not screen:
                self.expect(system["upgrade_cost"] is None, "known system upgrade_cost", where)
            elif system["max_level"] is not None:
                # None only where the screen sells no next level: at the ship's limit for the system
                # (a price list shorter than the limit would also stop it; met nowhere so far)
                at_limit = system["capacity"] >= system["max_level"]
                self.expect(
                    (system["upgrade_cost"] is None) == at_limit,
                    "known system upgrade_cost",
                    where,
                    f"{system['name']} {system['capacity']}/{system['max_level']}: {system['upgrade_cost']}",
                )
        reactor = obs["player"]["reactor"]
        if screen:
            self.expect(
                (reactor["upgrade_cost"] is None) == (reactor["installed"] >= REACTOR_LIMIT),
                "known reactor upgrade_cost",
                where,
                f"{reactor['installed']}: {reactor['upgrade_cost']}",
            )
        else:
            self.expect(reactor["upgrade_cost"] is None, "known reactor upgrade_cost", where)
        if obs["event"] and raw.get("event"):
            options = raw["event"].get("options") or []
            self.expect(len(obs["event"]["options"]) == len(options), "known event.options", where)
            for seen, option in zip(obs["event"]["options"], options, strict=False):
                rewards = option.get("rewards")
                self.expect((seen["rewards"] is None) == (not isinstance(rewards, dict)), "known event.rewards", where)

    def crew_screen(self, raw, obs, where, on_map):
        """What the crew screen shows, and that its rows are given while it is the window clicked, or comes
        by one input: its key, taken as the ship button takes a click (no window or star map open, not
        jumping, the button lit); or its tab, the ship screens open on another one and not locked. Returns
        whether they are. A row's member is held against the raw row's own ship and place: that the raw row
        names the member whose box it is, this does not tell (the collector reads both off one pointer)."""
        screen = raw["crew_screen"]
        # open, and locked with it, as the screen shows them: not of the screens open behind another window
        opened = {"crew", "ship"} <= set(seen_windows(raw))
        known = crew_rows_shown(raw, on_map)
        seen = obs["crew_screen"]
        self.expect((seen["rows"] is not None) is known, "known crew_screen rows", where)
        self.expect(seen["open"] is opened, "known crew_screen open", where)
        self.expect(seen["locked"] is (opened and screen["locked"] is True), "known crew_screen locked", where)
        boxes = [row for row in screen["rows"] if row]
        held = [(row["name"], row["species"]) for row in boxes]
        given = seen["rows"] or []
        self.expect(not known or [(row["name"], row["species"]) for row in given] == held, "crew_screen rows", where)
        self.expect([row["row"] for row in given] == list(range(len(given))), "range crew_screen row", where)
        own = {member["id"]: (member["name"], member["species"]) for member in obs["player"]["crew"]}
        for row in given:
            same = row["crew"] is None or own.get(row["crew"]) == (row["name"], row["species"])
            self.expect(same, "range crew_screen crew", where)
        alive = [(side, member["id"]) for side, member, _ in shown_crew(raw)]
        links = [alive.index(at) if at in alive else None for at in ((row["ship"], row["id"]) for row in boxes)]
        self.expect(not known or [row["crew"] for row in given] == links, "crew_screen links", where)
        return known

    def situation(self, raw, obs, where):
        """`can` against its second writing (situation), and the equipment screen's boxes against when a
        player can have it before them (screen): those drawn, each as the state has it, and of the weapons'
        and the drones' slots those of a system the ship has."""
        expected = situation(raw)
        self.expect((obs["can"] is None) == (expected is None), "known can", where)
        if expected is None or obs["can"] is None:
            return
        inputs, world = raw["input"], raw["map"]
        if isinstance(raw.get("crew_screen"), dict):
            choosing = world.get("choosing_sector") is True
            self.crew_screen(raw, obs, where, world.get("open") is True or choosing)
            drawn = world.get("open") is True and inputs["clicks"] == "map" and raw["jumping"] is False
            drawn = drawn and raw["player"]["fuel"] < 1 and not choosing
            self.expect((obs["map"]["distress_signal"] is not None) is drawn, "known map.distress_signal", where)
        self.expect(set(obs["can"]) == set(expected), "can speaks for what the state tells", where)
        for name, value in expected.items():
            self.expect(obs["can"][name] is value, f"can {name} as the input path decides", where)
        boxes = raw.get("equipment")
        if not isinstance(boxes, dict) or not screen(raw):
            self.expect(obs["equipment"] is None, "known equipment", where)
            return
        self.expect(obs["equipment"] is not None, "known equipment", where)
        drawn = [box for box in boxes["boxes"] if box["drawn"]]
        systems = {system["id"] for system in raw["player"]["systems"]}
        for kind, system in (("weapon", 3), ("drone", 4)):
            slots = {box["drawn"] for box in boxes["boxes"] if box["kind"] == kind}
            self.expect(slots <= {system in systems}, f"equipment {kind} boxes of a system the ship has", where)
        given = [{**box, "drawn": True} for box in obs["equipment"] or []]
        self.expect(given == [{"holds": None, "name": None, **box} for box in drawn], "equipment boxes", where)

    @staticmethod
    def doors_work(raw):
        """ShipManager::DoorsFunction, as the bar shows it, and the ship not behind a waiting star map."""
        bar = [system for system in raw["player"]["systems"] if system["id"] == 8]
        works = bool(bar) and bar[0]["functioning"] is True and bar[0]["ion_locks"] == 0 and bar[0]["hack"] < 2
        return works and not raw["map"].get("waiting")

    @staticmethod
    def doors_read(raw):
        """Whether the state holds what a door request asks (read from mask version 12)."""
        return "armed" in raw["input"] and "door_buttons" in raw

    @staticmethod
    def over_ship(raw):
        """-> (the windows and the star map over the ship, whether Escape takes them all away). Escape passes no
        game time; what it does not take away (an event's dialog, the end of the run, a star map that waits, the
        crew screen held open at nine crew) leaves only when time has passed or a choice is made."""
        over = set(raw["windows"]) | ({"map"} if raw["map"].get("open") or raw["map"].get("waiting") else set())
        front = set(seen_windows(raw))
        # At nine crew the ship's tab closes on Escape and the following paused pictures reopen it
        # (CommandGui::OnLoop 0x4ff013). A question, store, map or options takes Escape before that tab.
        reopens = (
            raw.get("crew_screen", {}).get("over_full")
            and "ship" in front
            and not front.intersection({"leave_crew", "store", "options"})
            and not raw["map"].get("open")
        )
        keys = raw["input"].get("keys") if "armed" in raw.get("input", {}) else "nowhere"
        escape = (
            not reopens
            and not raw["map"].get("waiting")
            and raw.get("gameover") is False
            and keys not in ("write_error", "gameover", "input", "menu")
            and not keys.startswith("nowhere")
            and (
                over <= {"leave_crew", "store", "map", "options", "ship", "menu"}
                or (
                    over <= {"leave_crew", "store", "map", "options", "ship", "menu", "upgrades", "crew", "equipment"}
                    and ("ship" in over or "store" in over)
                )
            )
        )
        return over, escape

    @classmethod
    def pointer_reaches(cls, raw):
        """Whether the pointer can be put on a crew member's picture without game time passing, for the tooltip
        that writes its health: the game moves no pointer while the ship jumps (CommandGui::OnLoop 0x4fee5e) and
        puts it off the screen under the leave-crew question, the star map and every focus window
        (CommandGui::MouseMove 0x4fe590-0x4fe5f7); Escape takes some of these away (over_ship), but leaves no
        ship at nine crew: the game holds the crew screen open then, behind the window or as soon as it is gone."""
        if raw["jumping"] is not False or raw["gameover"] is not False:
            return False
        over, escape = cls.over_ship(raw)
        return not over or (bool(escape) and not raw.get("crew_screen", {}).get("over_full"))

    def doors(self, raw, obs, where, side="player"):
        """A door as drawn (read from mask version 12), re-derived from the raw state: its picture of
        five frames, its sprite's row of five, its tint of three; its setting where a click on it is
        taken. Under a window: none of these, but under one that Escape takes away what the paused loop
        of the game leaves alone; in flight and of a ship destroyed, nothing of its picture."""
        over, escape = self.over_ship(raw)
        clicks = (
            obs["can"] is not None
            and self.doors_work(raw)
            and raw["input"]["clicks"] == "ship"
            and raw["input"].get("armed") is False
        )
        for name in ("doors", "airlocks"):
            stored_list, seen_list = raw[side].get(name), obs[side][name]
            inside = raw[side].get("drawn") == "interior"
            if side == "enemy" and (not inside or stored_list is None or any("frame" not in d for d in stored_list)):
                self.expect(seen_list is None, "enemy doors withheld", where)
                continue
            if stored_list is None and name == "airlocks":
                self.expect(seen_list is None, "doors given", where)
                continue
            if seen_list is None:
                self.fail("doors given", where, f"{name} withheld")
                continue
            lasting = inside and (not over or escape)  # what only a loop of the ship's changes
            passing = inside and not over  # what a paused loop changes too
            locks = passing or (lasting and name == "doors")  # a paused loop runs an airlock's lockdown
            for seen, stored in zip(seen_list, stored_list or [], strict=True):
                if "frame" not in stored:
                    self.expect(seen["drawn"] is None, "door drawn", where)
                    continue  # recorded before mask version 12
                pictures = ("closed", "between", "between", "between", "open")
                picture = pictures[stored["frame"]] if stored["frames"] == len(pictures) else "another animation"
                picture = picture if passing else None
                self.expect(seen["drawn"] == picture, "door drawn", where, f"{stored} as {seen['drawn']}")
                held = stored["locked_down"] or stored["forced_open"] or stored["hacked"] != 0
                setting = stored["open"] if clicks and not held else None
                if side == "player":
                    self.expect(seen["setting"] is setting, "door setting", where, f"{stored} as {seen['setting']}")
                hacked = stored["hacked"] >= 1 if lasting else None
                self.expect(seen["hacked"] is hacked, "door hacked", where, f"{stored} as {seen['hacked']}")
                self.expect(seen["hit"] is (stored["hit"] if passing else None), "door hit", where)
                locked = stored["locked_down"] if locks else None
                self.expect(seen["locked_down"] is locked, "door locked down", where, f"{stored}")
                flash = not passing or stored["hit"]  # it may be flashing
                same_picture = stored["hacked"] >= 1 or (flash and stored["level"] < 2)
                level = stored["level"] if lasting and not same_picture else None
                self.expect(seen["level"] == level, "door level", where, f"{stored} as {seen['level']}")

    def equipment_screen(self, raw, obs, where):
        boxes = raw.get("equipment")
        if not isinstance(boxes, dict) or not screen(raw):
            self.expect(obs["equipment"] is None, "known equipment", where)
            return
        self.expect(obs["equipment"] is not None, "known equipment", where)
        drawn = [box for box in boxes["boxes"] if box["drawn"]]
        given = [{**box, "drawn": True} for box in obs["equipment"] or []]
        self.expect(given == [{"holds": None, "name": None, **box} for box in drawn], "equipment boxes", where)

    @staticmethod
    def store_situation(raw, keys, clicks):
        """The store's actions as its input path decides (read from the binary): closed, the STORE
        button takes a click when it is drawn and clicks reach the ship; open, a purchase needs keys and
        clicks to reach the store, and opening what is open cannot be done. A sale needs the equipment screen's
        tab as well (screen)."""
        shop = raw["shop"]
        if not shop["here"]:
            return dict.fromkeys(STORE_ACTIONS, False)
        if "store" not in raw["windows"]:
            opens = clicks == "ship" and shop["button"]["active"] is True
            return {**dict.fromkeys(STORE_ACTIONS, opens), "sell": opens and screen(raw)}
        there = keys == "store" and clicks == "store"
        return {"store_open": False, "buy": there, "sell": there and screen(raw)}

    def store_button(self, raw, given, where):
        """The STORE button the bot is given against what the game draws (RenderStatic, 0x4fdc5e: the button while it
        is active, below any window): told but where the state says nothing of it, the run has ended, or what
        takes the click is a window no picture was taken with."""
        shop, inputs = raw.get("shop"), raw.get("input")
        if not isinstance(shop, dict) or not isinstance(inputs, dict):
            return self.expect(given is None, "unknown store_button", where, "recorded before it was read")
        front = inputs["clicks"]
        unseen = front in ("options", "input", "gameover", "write_error") or front.startswith("window+")
        drawn = None if unseen or raw["gameover"] else shop["button"]["active"]
        return self.expect(given is drawn, "known store_button", where, f"{given}, {drawn} in front of it {front}")

    def store_screen(self, raw, obs, where):
        """The store the bot is given against what the game draws of it, stated apart from the mask and
        from where input goes: Store::OnRender draws the boxes of one page (its page flag) and the
        five after them (0x576486-0x576504), TabbedWindow::OnRender the tab shown (0x5864f0), a box
        with none left draws neither name nor price (StoreBox::OnRender 0x56d91a), and a window in
        front of the store (the event dialog, the star map, a menu) hides what it can show next.
        Nothing is given while anything stands in front, the ship jumps, or the store is closed with
        its button not drawn. Else what is given is what the pages, each shown in turn, draw; no more and no
        less. The tooltip of a drone system's box names its free drone."""
        given, shop = obs["shop"], raw.get("shop")
        self.store_button(raw, obs["store_button"], where)
        if not isinstance(shop, dict):
            self.expect(given is None, "unknown shop", where, "a state recorded before the store was read")
            return
        world = raw["map"]
        in_front = [w for w in raw["windows"] if w not in ("store", "equipment")]
        free = not (in_front or world["open"] or world["choosing_sector"] or raw["jumping"] or raw.get("event"))
        seen = shop["here"] and free and ("store" in raw["windows"] or shop["button"]["active"])
        self.expect((given is not None) == seen, "unknown shop", where, f"in front {in_front}")
        if given is None or not shop["here"]:
            return
        drawn = {}
        for page in range(1, shop["pages"] + 1):  # what each page of the buy tab draws
            for box in shop["boxes"]:
                if box["kind"] != "empty" and box.get("page") in (None, page):
                    left = box["left"] > 0 if "left" in box else True
                    named = {key: box.get(key) for key in ("name", "system", "price", "free")}
                    drawn[box["id"]] = {**(named if left else dict.fromkeys(named)), "page": box.get("page")}
        keys = ("name", "system", "price", "free", "page")
        shown = {item["id"]: {key: item[key] for key in keys} for item in given["items"]}
        self.expect(shown == drawn, "known shop.items", where)
        is_open = "store" in raw["windows"]
        now = ({0: "buy", 1: "sell"}[shop["tab"]], shop["page"]) if is_open else (None, None)
        self.expect((given["open"], given["tab"], given["page"]) == (is_open, *now), "known shop.tab", where)
        sold = None
        if screen(raw):
            held = [box["id"] for box in raw["equipment"]["boxes"] if box["drawn"] and "name" in box]
            sold = [{"box": number, "price": shop["sell"][number]["price"]} for number in held]
        self.expect(given["sell"] == sold, "known shop.sell", where)

    def bars(self, raw, obs, where):
        """The bars of our ship and of the enemy's weapons, and the places of what flies: as DRAWN counts them."""
        player, stored = obs["player"], raw["player"]
        want = drawn_ftl(stored["ftl_charge"], stored["ftl_charge_max"])
        self.expect((player["ftl_charge"], player["ftl_charge_max"]) == (want, 74), "drawn player.ftl_charge", where)
        if player["shields"]:
            read = "charge_time" in stored["shields"]  # else: recorded before the bar could be told
            want = drawn_shield(stored["shields"]) if read else None
            self.expect(player["shields"]["charge"] == want, "drawn player.shields charge", where)
        for weapon, held in zip(player["weapons"], stored["weapons"], strict=True):
            want = drawn_weapon(held, stored["weapons"]) if "cooldown_modifier" in held else (None, None)
            self.expect((weapon["charge"], weapon["max_charge"]) == want, "drawn player.weapon charge", where)
        for drone, held in zip(player["drones"], stored.get("drones") or [], strict=True):
            want = None if held.get("destroyed_timer") is None else drawn_drone(held["destroyed_timer"])
            self.expect(drone["destroyed_timer"] == want, "drawn player.drone destroyed_timer", where)
            rebuilding = None
            if raw.get("input", {}).get("clicks") == "ship" and want is not None:
                rebuilding = held["destroyed_timer"] > 0
            self.expect(drone["rebuilding"] is rebuilding, "drawn player.drone rebuilding", where)
        lit = {room["id"] for room in stored["rooms"] if room.get("blacked_out") is False}
        for system, held in zip(player["systems"], stored["systems"], strict=True):
            want = drawn_system(held) if stored.get("drawn") == "interior" and held["room"] in lit else (None, None)
            got = (system["repair_progress"], system["damage_progress"])
            self.expect(got == want, "drawn player.system bars", where, f"{got}")
        if obs["enemy"]:
            for weapon, held in zip(obs["enemy"]["weapons"], raw["enemy"]["weapons"], strict=True):
                read = "drawn_level" in held and "jump_animation" in raw["enemy"]
                want = drawn_enemy_weapon(raw["enemy"], held) if read else (None, None, None)
                got = (weapon["powered"], weapon["charge"], weapon["max_charge"])
                self.expect(got == want, "drawn enemy.weapon bar", where, f"{got}")
        flying = [drawn_point(shot["position"]) for shot in raw["space"]["projectiles"] if not shot.get("dead")]
        self.expect([shot["position"] for shot in obs["projectiles"]] == flying, "drawn projectiles", where)

    def unknown(self, raw, obs, where):
        self.present(raw, obs, where)
        deployed = [d for d in raw["space"]["drones"] if d["deployed"]]
        shown = (
            [
                {**{key: d[key] for key in ("owner", "name", "space")}, "position": drawn_point(d["position"])}
                for d in deployed
                if d.get("in_view") is True
            ]
            if "special" in raw and raw.get("input", {}).get("keys") == "ship" and "leave_crew" not in raw["windows"]
            else None
        )
        self.expect(obs["space_drones"] == shown, "unknown space_drones", where)
        if obs["hacking"] and obs["hacking"]["drone"] is not None:
            seen = obs["hacking"]["drone"]
            self.expect(
                any(
                    d["owner"] == 0
                    and d["name"] == "DRONE_HACKING"
                    and d["space"] == seen["space"]
                    and d["position"] == seen["position"]
                    for d in shown or []
                ),
                "unknown hacking.drone",
                where,
            )
        player, enemy = obs["player"], obs["enemy"]
        dark = self.interior(raw["player"], player, "player", where, self.pointer_reaches(raw))
        for system in player["systems"]:
            for key in ("on_fire", "breached", "occupied", "repair_progress", "damage_progress"):
                if system["room"] in dark:
                    self.hidden(system[key], f"unknown player.system {key}", where)
                else:
                    self.shown(system[key], f"known player.system {key}", where)
        self.expect(all(m["room"] not in dark for m in player["boarders"] or ()), "unknown player.boarders", where)
        strangers = sum(1 for m in raw["player"]["crew"] if m["owner"] != 0 and not m["dead"] and m["room"] not in dark)
        self.expect(len(player["boarders"] or ()) == strangers, "known player.boarders", where)
        self.expect(
            player["boarders_complete"] == (None if player["rooms"] is None else not dark),
            "unknown player.boarders_complete",
            where,
        )
        # ShipManager::DoSensorsProvide(1..4), in the raw state's order
        own, inside, power, charge = raw["player"]["sensors"]
        self.expect(
            obs["sensors"]
            == {"own_interior": own, "enemy_interior": inside, "enemy_power": power, "enemy_weapon_charge": charge},
            "unknown sensors",
            where,
        )
        if enemy:
            dark = self.interior(raw["enemy"], enemy, "enemy", where, self.pointer_reaches(raw))
            self.expect(all(m["room"] not in dark for m in enemy["crew"] or ()), "unknown enemy.crew", where)
            self.expect(
                enemy["crew_complete"] == (None if enemy["rooms"] is None else not dark),
                "unknown enemy.crew_complete",
                where,
            )
            for system in enemy["systems"]:
                for key in ("power", "capacity"):
                    (self.shown if power else self.hidden)(system[key], f"unknown enemy.system {key}", where)
            for weapon in enemy["weapons"]:  # nothing of a weapon's charge without the sensors or a hack (bars)
                if not charge and all(w["hack"] < 1 for w in raw["enemy"]["weapons"]):
                    for key in ("powered", "charge", "max_charge"):
                        self.hidden(weapon[key], f"unknown enemy.weapon {key}", where)
            shown_drones = sum(1 for d in raw["enemy"].get("drones") or [] if d.get("deployed") and not d.get("dead"))
            self.expect(len(enemy["drones"]) == shown_drones, "unknown enemy.drones", where)
        world = raw["map"]
        opened = world["open"] and not raw["jumping"] and (raw.get("input") or {}).get("clicks") == "map"
        choosing = opened and world["choosing_sector"]
        beacons = opened and not choosing
        chart = obs["map"]
        self.expect(chart["open"] == opened and chart["choosing_sector"] == choosing, "known map screen", where)
        self.expect(
            chart["current_sector"] == (world.get("current_sector") if choosing else None),
            "known map.current_sector",
            where,
        )
        self.expect(
            chart["secret_sector"] is (world["secret_sector"] if opened else None), "known map.secret_sector", where
        )
        for field, shown in (("locations", beacons), ("fleet", beacons), ("sectors", choosing)):
            (self.shown if shown else self.hidden)(chart[field], f"known map.{field}", where)
        for place, seen in zip(world["locations"] if beacons else (), obs["map"]["locations"] or (), strict=True):
            labelled = place.get("known") is True or world.get("revealed") is True or place["visited"] > 0
            for key in ("store", "distress", "quest"):
                (self.shown if labelled else self.hidden)(seen[key], f"unknown map.{key}", where)
        if not choosing:
            return
        current = world.get("current_sector")  # absent in a secret sector
        near = {*world["sectors"][current]["links"], current} if current is not None else set()
        for sector, seen in zip(world["sectors"], obs["map"]["sectors"], strict=True):
            readable = sector["id"] in near or sector["visited"]
            (self.shown if readable else self.hidden)(seen["type"], "unknown map.sector type", where)

    def raw_picture(self, picture, rooms, where):
        drawn = picture.get("drawn")
        marks = picture.get("destinations")
        valid = drawn in ("none", "interior", "hull", "jump", "explosion") and (
            isinstance(marks, list) if drawn == "interior" else marks is False
        )
        if not valid:
            self.fail("drawn word and destinations disagree", where)
            return False
        previous = None
        for mark in marks or ():
            if (
                not isinstance(mark, dict)
                or set(mark) != {"room", "x", "y"}
                or any(type(v) is not int for v in mark.values())
            ):
                self.fail("malformed raw destination", where)
                return False
            tile = (mark["room"], mark["y"], mark["x"])
            if previous is not None and tile < previous:
                self.fail("raw destinations out of tile order", where)
                return False
            previous = tile
            room = next((r for r in rooms if r["id"] == mark["room"]), None)
            if room is None:
                self.fail("unknown destination room", where)
                return False
            dx, dy = mark["x"] - room["x"], mark["y"] - room["y"]
            if not (0 <= dx < room["w"] and 0 <= dy < room["h"] and dx % 35 == dy % 35 == 17):
                self.fail("destination is not the centre of a tile in its room", where)
                return False
        return True

    def crew_display(self, raw, where):
        for side in ("player", "enemy"):
            ship = raw.get(side)
            if not ship:
                continue
            self.raw_picture(ship, ship["rooms"], where)
            if side == "enemy" and ship["destroyed"]:
                self.expect(ship.get("drawn") != "interior", "destroyed enemy interior", where)
            for c in ship["crew"]:
                self.expect("stun" in c, "missing crew stun", where)
                if "stun" in c:
                    self.expect(c["stun"] is False or c["stun"] in ("stunned", "none"), "unknown raw crew stun", where)
                if c.get("stun") in ("stunned", "none") and c["mind_controlled"] and c["on_ship"] in (0, 1):
                    aboard = raw.get(("player", "enemy")[c["on_ship"]])
                    room = next((r for r in (aboard or {}).get("rooms", ()) if r["id"] == c["room"]), None)
                    self.expect(not room or not room["blacked_out"], "mind-controlled stun in dark room", where)

    def drawn_marks(self, ship, shown, where):
        marks = ship.get("destinations")
        if marks is False:
            self.expect(shown is None, "masked marks on an undrawn ship", where)
        elif isinstance(marks, list) and all(
            isinstance(m, dict) and all(type(m.get(k)) is int for k in ("room", "x", "y")) for m in marks
        ):
            counts = collections.Counter((m["room"], m["y"], m["x"]) for m in marks)
            tiles = [{"room": r, "x": x, "y": y, "count": n} for (r, y, x), n in sorted(counts.items())]
            self.expect(shown == tiles, "masked marks disagree with drawn images", where)

    def order_answers(self, row, where):
        """Replay the public comparison from the bridge's readings. A decision starts with an
        independent observation. When another request may have redrawn the ship, count the
        missing anchor until a clicked order supplies the next parked picture of that ship."""
        actions = row.get("actions", [])
        if not any(isinstance(a, dict) and a.get("type") == "move" for a in actions):
            return
        raw = row["raw"]
        obs = mask(raw)
        anchors = {s: obs[s]["destinations"] for s in ("player", "enemy") if obs[s]}
        lost = []
        results = row.get("results", ())
        for i, action in enumerate(actions):
            kind = action.get("type") if isinstance(action, dict) else None
            if i >= len(results) or not isinstance(results[i], dict):
                if "freeze" not in row:
                    self.fail("missing request answer", where)
                return
            answer = results[i]
            if kind != "move":
                # System and slot power-on keys and the all-doors keys run no loop. A no-op drag or Escape
                # and any refusal before input also preserve the last drawn picture.
                if (
                    kind in ("power", "all_doors")
                    or (kind in ("weapon_power", "drone_power") and action.get("on") is True)
                    or (kind in ("reorder_weapon", "reorder_drone") and action.get("slot") == action.get("to"))
                    or (
                        answer.get("ok") is False
                        and not any(e["request"] == i and "turned" in e for e in row.get("evidence", ()))
                    )
                    or (kind == "close_windows" and answer.get("result") == 0)
                ):
                    continue
                anchors.clear()
                lost.append(str(kind))
                continue
            evidence = [e for e in row.get("evidence", ()) if e["request"] == i]
            watches = [e for e in evidence if "crew_slot" in e or "order_picture" in e]
            clicked = answer.get("ok") is True or answer.get("refused") == "order"
            if not self.check_click(watches, clicked, where):
                continue
            pic = watches[0]["order_picture"]
            crew = next((c for c in obs["player"]["crew"] if c["id"] == action.get("crew")), None)
            side = pic.get("ship")
            if (
                not crew
                or crew.get("ship") not in (0, 1)
                or side != ("player", "enemy")[crew["ship"]]
                or not raw.get(side)
            ):
                self.fail("order picture on wrong ship", where)
                continue
            if not all(
                isinstance(pic.get(k), dict)
                and set(pic[k]) == {"drawn", "destinations"}
                and self.raw_picture(pic[k], raw[side]["rooms"], where)
                for k in (("start", "before", "after") if "start" in pic else ("before", "after"))
            ):
                self.fail("incomplete order picture", where)
                continue
            before, after = (
                mask({**raw, side: {**raw[side], **pic[k]}})[side]["destinations"] for k in ("before", "after")
            )
            self.drawn_marks(pic["before"], before, where)
            self.drawn_marks(pic["after"], after, where)
            self.expect(before is not None, "order clicked without an interior", where)
            if side in anchors:
                start = destinations(pic.get("start", pic["before"]))
                self.expect(start == anchors[side], "order before differs from anchored picture", where)
            else:
                self.unanchored["order after " + ", ".join(lost)] += 1
            wanted = (
                {"ok": True, "result": True}
                if before != after
                else {"ok": False, "error": "refused", "refused": "order"}
            )
            self.expect(
                answer == wanted
                and answer.get("ok") is wanted["ok"]
                and (not wanted["ok"] or answer.get("result") is True),
                "order answer differs from parked marks",
                where,
            )
            anchors = {side: after}
            lost = ["order on " + side]

    def check_click(self, watches, clicked, where):
        if not clicked and not watches:
            return False
        valid = (
            clicked
            and len(watches) == 1
            and isinstance(watches[0].get("order_picture"), dict)
            and isinstance(watches[0].get("crew_slot"), dict)
        )
        self.expect(valid, "clicked order and its evidence disagree", where)
        return valid

    def decision(self, raw, where, heard=None):
        if raw.get("errors"):
            self.fail("collector error", where, f"{raw['errors']}")
            return
        try:
            obs = mask(raw, heard)
        except ObservationError as error:
            self.fail(self.refused, where, str(error))
            return
        before = len(self.problems)
        self.shape(obs, OBSERVATION, "obs", where)
        if len(self.problems) > before:
            return  # the other checks assume the shape
        if self.current:
            for side in ("player", "enemy"):
                if ship := raw.get(side):
                    self.drawn_marks(ship, obs[side]["destinations"], where)
        warning = raw["space"].get("warnings")
        expected = None
        if warning is not None and raw.get("input", {}).get("keys") == "ship" and "leave_crew" not in seen_windows(raw):
            expected = {key: warning.get(key) for key in ("sun", "pulsar", "pds", "surge", "ftl")}
            self.expect(expected["ftl"] in (None, "none", "charging", "delayed", "imminent"), "drawn FTL text", where)
        self.expect(obs["warnings"] == expected, "drawn warnings", where)
        self.ranges(raw, obs, where)
        self.doors(raw, obs, where)
        if obs["enemy"]:
            self.doors(raw, obs, where, "enemy")
        self.unknown(raw, obs, where)
        self.expect(obs["time"] == round(raw["sim_time"], 2), "time", where)


def recorded_under(path):
    """The mask version a run's "seen" digests were taken under (its summary line, runner.play),
    or None for a run recorded before the summary carried it."""
    return (kinds.ends(path)[1] or {}).get("mask_version")


def check_run(path, unanchored=None):
    """-> (decisions checked, problems, given). given counts every decision once, under whether what
    the bot was given was checked: CHECKED, or why it was not (a reason from the functions below)."""
    version = recorded_under(path)
    check, given, last_time = Check(version == VERSION), collections.Counter(), -1.0
    if version != VERSION:  # what the state lacks may be what its own mask did not ask for
        check.refused = f"{other_mask(version)}: {check.refused}"
    for row in kinds.rows(path, kinds.KINDS):
        if "raw" not in row:
            continue
        where = f"decision {row['n']}"
        before = sum(p["count"] for p in check.problems.values())
        if check.current:
            check.crew_display(row["raw"], where)
        check.decision(row["raw"], where, row.get("heard"))
        if check.current and before == sum(p["count"] for p in check.problems.values()):
            check.order_answers(row, where)
        given[given_to_the_bot(check, row, version, where)] += 1
        check.expect(row["raw"]["sim_time"] >= last_time, "time goes backwards", where)
        last_time = row["raw"]["sim_time"]
    if unanchored is not None:
        unanchored.update(check.unanchored)
    return given.total(), check.problems, given


CHECKED = "checked"
NO_DIGEST = "the decision has no digest"
MISSING = "given: no digest of what the bot was given"
REFUSED = "the mask refuses the raw state (a finding of its own)"


def other_mask(version):
    """The digest of mask(raw) here is that of another mask than the run's."""
    return f"recorded under mask version {'unrecorded' if version is None else version} (this is {VERSION})"


def given_to_the_bot(check, row, version, where):
    """Holds the decision's digest against mask(raw). -> CHECKED, or why it could not be held."""
    if version != VERSION:
        return other_mask(version)
    if row.get("seen") is None:
        check.fail(MISSING, where)
        return NO_DIGEST
    try:
        # with the count of the loop that asked, where the line has one ("asking": runner.record_turn)
        expected = digest(mask(row["raw"], row.get("heard"), row.get("asking")))
    except ObservationError:
        return REFUSED  # counted by Check.decision
    check.expect(row["seen"] == expected, "given: the bot was not given mask(raw)", where)
    return CHECKED


def main():
    bad = 0
    for name in sys.argv[1:]:
        total = 0
        paths = sorted((RUNS / name).glob("*.jsonl.gz"), key=by_seed)
        given, of = collections.Counter(), []
        unanchored = collections.Counter()
        for path in paths:
            decisions, problems, run_given = check_run(path, unanchored)
            given += run_given
            of.append(kinds.of_record(path))
            total += decisions
            for kind, entry in problems.items():
                bad += entry["count"]
                print(
                    f"{name} seed {path.name.split('.')[0]}: {kind}: {entry['count']} times, first at {entry['first']}"
                )
        for reason, count in sorted(unanchored.items()):
            print(f"{name}: before picture has no independent anchor: {reason}: {count}")
        for reason, count in sorted(given.items()):
            if reason != CHECKED:
                print(f"{name}: given not checked on {count} decisions: {reason}")
        print(
            f"== {name}: {len(paths)} runs (by kind: {kinds.count(of) or 'none'}), {total} decisions checked, given "
            f"checked on {given[CHECKED]} of them"
        )
    print("observation contract holds" if not bad else f"observation contract VIOLATED ({bad} findings)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
