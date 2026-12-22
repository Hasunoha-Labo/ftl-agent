"""Reduce the raw state to what a human player could see on screen.

The rules are written out in env/OBSERVATION.md (Japanese). Anything hidden becomes None
("unknown"), never 0 or an empty list. Agents get only the result of mask(); the raw state
is for logs, analysis and the environment's own checks.

This is an allow-list: every value in the result is named here and copied by value, so a
field added to the raw dump stays hidden until someone decides it is visible. Nothing in
the result shares a list or dict with raw.

Room visibility uses the game's own flag: a room the game draws blacked out (`blacked_out`)
is one the player cannot see into. That covers sensors being off, damaged, or jammed by a
nebula, vision from the player's own crew, and sensor upgrades, without re-deriving the rules.
A room counts as visible only when that flag is exactly False.

A raw state whose collector reported errors, or that lacks a section the rules depend on, is
refused with ObservationError: guessing would turn "unknown" into a made-up zero.
"""

import functools
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, field

VERSION = 24  # 4: the upgrade screen (level limits, prices, whether it can be opened); 5: upgrades_allowed
# is false while a window or the star map is open or the ship jumps, not only in danger; 6: `can`, for
# each action whether the situation lets a player make it now; 7: what the inputs left selected (each
# own crew member's place in the crew list and whether selected, each weapon whether armed), and
# `can` from where each mouse button goes and from the game's own count of our crew aboard; 8: `can`
# for the star map's three from its buttons (no jump without fuel or during the sector choice,
# nothing while a wait runs), `close` counting the star map; 9: map.secret_sector (the secret sector
# is not one of `sectors`, so current_sector is None there); 10: `close` by the game's own order of
# what Escape closes (an event dialog over an open store does not keep the store open; the map by its
# own `open` alone, the menu's controls screen by the keys it takes: neither shows itself at a
# decision, so the number stayed); 11: a crew member's `ship` is the ship it stands on, -1 for none (it
# was the ship whose list holds it: the same in every state recorded so far); 12: the airlocks, the
# doors system's two buttons, `can` for working one door and all doors, and of a door what a player has
# of it: `drawn`, the picture of the frame the game draws; `setting`, what a click turns over, while the
# pointer could be put on it; `hacked`, `hit` and `level` as drawn; 13: of the doors under a window
# only what the screen gives back as it was (doors_hidden; 12 gave all of it, and none under a star map that waits);
# 14: no door's picture in flight and of a destroyed ship, whose interior the game does not draw (interior_drawn).
# 15: the last drawing, read by the frame, decides whether a door has a picture.
# (Since 11: `id` is a handle for our crew aboard the enemy ship too, after those in our own list, where it was
# None; no state recorded so far has such a member, so the number stayed.)
# 16: the gear as it is drawn:
# each weapon's charge levels and bonus power, each drone's bonus power, each system's bars it can take now
# (max_power), the backup battery's bars, the weapon and drone slots, the autofire button, the equipment
# screen's boxes while a player has it or can have it (else None), and `can` for the weapon and drone power,
# holding fire, a bomb at our own ship, changing weapons or drones over and moving things on the equipment
# screen.
# 17: anonymous destination marks, visible stun and order gates on each ship.
# 18: the store button, its visible stock and prices, and store operations.
# Also in 18: crew screen, crew capacity and missing crew, crew abilities, stations, and distress signal.
# 20: special system boxes, their targets, the jump warning and space drones inside a ship view (19 was this
# number in the lane the special systems were made in, before the store and crew were in main: no run that is
# kept as a reference was recorded under it).
# 21: `sounds`, `loops`, `music`, last in the order (12 and 13 in the lane the sounds were made in, before the frame was
# in main; 13 gave equal sounds of one moment as one entry, and the loops as they sound and not as the game holds them).
# 22: crew_screen.open and .locked of the windows the bot is given (shown_windows): 18 to 21 gave them of the game's
# own list, true of screens open behind another window, which no picture shows (ten crew at the dialog of the run's
# start: 1,794 of the 1,800 decisions of runs c1-r2ten-a; in none of the 14,151 of the 34 reference runs). And the
# last burst of a ship breaking up is of the class `explosion` like the bursts before it: 21 gave it a class of its
# own, `ship_bursts`, told by the call that asks for it (the owner, 2026-12-02).
# 23: `can` for opening the star map and for letting game time pass (`advance`: 0.25 s and more; `advance_frame`),
# map.open and map.choosing_sector; and what the loop that asks counts, which is no part of the game: `limits` (what
# is left of the requests of this pause, of the game time at this beacon and in this run), `aim_pending` (a beam's
# first pick), `can` for the two picks that send the game nothing (`aim_first`, `aim_cancel`), and every word of
# `can` and `upgrades_allowed` false where the count leaves a request out (kept).
# 24: only the open map page and drawn ship interiors expose their contents; the sector choice opens in its own step.
# Also in 24 (no run is kept under the number as it was before): every bar is the pixels the game draws and every
# number one a tooltip writes, nothing finer (the owner, 2026-11-30: bars are pixels, numbers are numbers). The jump
# button's bar, the shields' recharge, each weapon box's charge bar and its height, an enemy weapon's charge bar
# (none without its bar), crew health as the tooltip's whole numbers (none where the pointer cannot be put on the
# picture: pointed_at) and as the crew box's bar (`health_bar`), the
# ability's bar, a room's air as its floor is drawn, a system's repair and sabotage bars, a drone's rebuilding bar,
# and the places of crew, shots and drones as pixels. A system's `damage` is gone: the game never writes the
# number it was (ShipSystem::fDamage). See "what a number of the game's is on the screen" below.
# A room's stored oxygen level undershoots zero while a fire burns in it, and the game gives the undershoot no
# floor: every loop each fire of the room takes 0.06 times the speed factor from the level (ShipManager::
# UpdateEnvironment 0x4bf13e-0x4bf166), by an addition and nothing else (OxygenSystem::ModifyRoomOxygen 0x6443d0),
# for as long as the fire lives, and a fire without air dies only by a timer (Fire::UpdateDeathTimer 0x4998c0). An
# open airlock or a breach takes nothing from a room at or below zero (OxygenSystem::ComputeAirLoss 0x64446b). Seen:
# -7.74 the lowest of 1,289 recorded runs (H1, G5 and v2-fast-s1-200), -10.15 in a room with four fires of a ship
# the coverage aid kept alive (lim-far, seed 431), where the floor of -10 that stood here before version 23 made a
# fault of a level the game had made. The floor of such a room is drawn a shade or two past that of an empty one
# and striped like it (_oxygen): an undershoot is given as empty. The highest seen was exactly 100: a level above
# it, or one that is no finite number, is not one the game produces as far as we know, and the reading is refused,
# not pulled into range (a reading of 1000 is a fault, not a full room).
OXYGEN_FULL = 100


class ObservationError(Exception):
    """The raw state is incomplete or malformed; no observation can be derived safely."""


def _need(source, key, kind=None):
    if not isinstance(source, dict) or key not in source or source[key] is None:
        raise ObservationError(f"raw state lacks {key!r}")
    value = source[key]
    if kind is not None and not isinstance(value, kind):
        raise ObservationError(f"raw {key!r} has type {type(value).__name__}")
    return value


def _pick(source, keys):
    """Named scalar fields only; a missing one is None. Containers never pass through."""
    out = {}
    for key in keys:
        value = source.get(key)
        if isinstance(value, (dict, list)):
            raise ObservationError(f"raw {key!r} is a container where a scalar was expected")
        out[key] = value
    return out


# ---- what a number of the game's is on the screen ----
#
# The game holds charges, health and places as single-precision numbers and draws them as bars and pictures. A
# player reads the bar, to the pixel, and a number where a tooltip writes one: nothing finer is given. Two ways
# the game draws a length, both read from the executable (FTL.amd64 1.6.13; the address by each use below):
#   - it cuts the length to a whole number itself and draws that many pixels (an image cut to a width, a
#     rectangle of whole sides): the number given is the game's own, by the game's own arithmetic (_f32: every
#     step in single precision, as the processor's instructions round it);
#   - it hands the renderer a rectangle or a picture whose side or place is no whole number (CSurface::GL_DrawRect
#     0x5a5c40, GL_Translate 0x5a53f0, GL_Scale): the renderer colours the pixels whose centre is inside, so a
#     length drawn from a pixel's edge covers ceil(length - 0.5) pixels (_covered), and a picture put at a place
#     starts at the pixel ceil(place - 0.5) (_pixel). A length that ends exactly on a pixel's centre is a tie the
#     renderer's own rule decides; here it is the pixel not covered.
# A reading the arithmetic cannot take (a division by zero, no finite number) is a failed reading, not a bar.


def _f32(value):
    """A number as the game's single-precision arithmetic holds it. The sum, difference, product or quotient of
    two such, taken in double precision and rounded here, is the single-precision result exactly."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ObservationError(f"{value!r} is no finite number")
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError as error:
        raise ObservationError(f"{value!r} is no single-precision number") from error


def _part(value, whole):
    """value / whole as the game divides them (divss)."""
    value, whole = _f32(value), _f32(whole)
    if whole == 0:
        raise ObservationError(f"a bar of {value!r} in {whole!r} is no part")
    return _f32(value / whole)


def _covered(length, most):
    """The whole pixels a bar of `length`, no whole number, covers of the `most` it can."""
    return min(most, max(0, math.ceil(length - 0.5)))


def _pixel(place):
    """The pixel a picture handed to the renderer at `place` starts at."""
    return math.ceil(_f32(place) - 0.5)


def _point(value):
    """A place in space as its picture is drawn: the game moves the picture by the place less half its size, a
    whole number (Projectile: LaserBlast::OnRenderSpecific 0x446074 and its kin; SpaceDrone::OnRender 0x4624c1)."""
    return {"x": _pixel(value["x"]), "y": _pixel(value["y"])} if isinstance(value, dict) else None


SHIP_ALWAYS = ("hull", "max_hull", "cloaked", "destroyed", "hostile", "jumping", "name")
OWN_ONLY = ("fuel", "missiles", "drone_parts", "scrap", "ftl_charge", "ftl_charge_max", "evasion", "oxygen")
# the weapon and drone boxes at the bottom of the screen show the empty slots too
OWN_SLOTS = ("weapon_slots", "drone_slots")
ROOM_SHAPE = ("id", "x", "y", "w", "h", "system")
ROOM_INSIDE = ("oxygen", "fires", "breaches")

# the player's own systems: the power bar at the bottom of the screen shows these at all times
SYSTEM_BAR = (
    "id",
    "name",
    "room",
    "power",
    "capacity",
    "effective_power",
    "max_power",
    "bonus_power",
    "battery_power",
    "health",
    "max_health",
    "ion_locks",
    "hack",
    "manned",
    "functioning",
    "subsystem",
    "power_cap",
    "power_loss",
    # the upgrade screen, which the player can read whenever it opens: the system's level limit on
    # this ship and the price of its next level (None: the screen sells no next level)
    "max_level",
    "upgrade_cost",
)
# drawn inside the room, so only when the room can be seen into
SYSTEM_IN_ROOM = ("on_fire", "breached", "occupied", "repair_progress", "damage_progress")

OWN_WEAPON = (
    "slot",
    "name",
    "type",
    "power",
    "charge",
    "max_charge",
    "powered",
    "autofire",
    "targets",
    "target_ship",
    "charge_level",
    "boost_level",
    "hack",
    "charge_levels",
    "bonus_power",
    "shots",
    "missiles",
    "damage",
    "shield_piercing",
    "ion",
    "system_damage",
    "crew_damage",
    "fire_chance",
    "breach_chance",
    "stun",
    "length",
)
# the bonus bars are drawn in the box powered or not (ArmamentBox::RenderBox 0x4dbdf0, before it asks
# whether the item is powered, 0x4dbe83; GetBonusPower: WeaponBox 0x592a00, DroneBox 0x512580)
OWN_DRONE = ("slot", "name", "type", "power", "powered", "bonus_power", "deployed", "dead", "destroyed_timer")
OWN_DOOR = ("place", "id", "room1", "room2", "x", "y", "vertical")
# drawn as they are: the crystals of a lockdown (Ship::LockdownRoom starts them with the door's flag),
# the red flash of a door being hit (Door::GetColor)
DOOR_SEEN = ("locked_down", "hit")
OWN_SHIELDS = ("layers", "max_layers", "charge", "super", "super_max")
# The bars, in pixels, by the function that draws each (the arithmetic is by each use):
FTL_BAR = 74  # the jump button's charge (FTLButton::OnRender 0x524217)
SHIELD_BAR = 92  # the shields' recharge under the bubbles (ShipStatus::RenderShields 0x55f5c1)
WEAPON_BOX = 33  # the most a weapon box's charge bar is high (WeaponBox::UpdateCooldownBox 0x58ff33, 0x59032e)
WEAPON_PICTURE = 31  # the charge bar by an enemy weapon's picture (WeaponAnimation::RenderChargeBar 0x47f040)
SYSTEM_BOX = 16  # a system's repair and sabotage bars, across one power box (SystemBox::OnRender 0x577a37)
DRONE_BOX = 39  # a drone box's rebuilding bar (DroneBox::RenderBox 0x512478)
CREW_BOX = (86, 27)  # a crew box's width and height (CrewBox::CrewBox 0x507d3d, 0x507d44)
HEALTH_BAR = CREW_BOX[0] - 37  # its health bar (CrewBox::OnRender 0x50b644)
ABILITY_BAR = CREW_BOX[1] - 6  # its ability bar (0x50ba36)
OXYGEN_SHADES = 25  # the shades of red a room's floor takes on the way to empty (Room::OnRenderFloor 0x49fe70)
ENEMY_SHIELDS = ("layers", "max_layers", "super", "super_max")  # not the recharge timer
REACTOR = ("used", "installed", "max", "available", "battery", "battery_max", "upgrade_cost")
OWN_CREW = (
    "name",
    "species",
    "room",
    "x",
    "y",
    "health",
    "max_health",
    "controllable",
    "mind_controlled",
    "repairing",
    "fighting",
    "manning",
    "drone",
)
# someone else's crew member seen in a visible room: appearance, place and the health its tooltip writes
OTHER_CREW = ("species", "room", "x", "y", "health", "max_health", "mind_controlled", "fighting", "drone")
WARNING_FIELDS = ("sun", "pulsar", "pds", "surge", "ftl")
HAZARDS = ("nebula", "storm", "sun_level", "pulsar_level", "pds", "asteroids")
REWARDS = ("scrap", "fuel", "missiles", "drones", "crew", "hull", "weapon", "drone", "augment")


def _oxygen(room):
    """How a room's floor is drawn for its air, one whole number: 0 an empty room, OXYGEN_SHADES + 1 a full one.
    The floor is a shade of red, one of OXYGEN_SHADES + 1: the level short of 100, times a quarter, cut to a whole
    number (Room::OnRenderFloor 0x49fe70); and stripes lie over a room at 5 or less (Room::OnRenderO2Low 0x49ff30).
    The stripes split one shade in two, and nothing else of the level is drawn in the room: 27 pictures, here in
    their order. The level is the one the floor was last drawn from (`drawn_oxygen`, Room::lastO2: 0 on a ship with
    no oxygen system, whose rooms the game draws empty); in a state recorded before that was read, the stored
    level, and None where there is none. An undershoot is drawn two shades past empty at the most seen (the game
    cuts the shade nowhere) and is given as empty (see OXYGEN_FULL)."""
    # a reading that failed is refused in either of the two
    for level in [room[name] for name in ("oxygen", "drawn_oxygen") if room.get(name) is not None]:
        if not isinstance(level, (int, float)) or isinstance(level, bool):
            raise ObservationError(f"room oxygen {level!r} is not a number")
        if not math.isfinite(level) or level > OXYGEN_FULL:
            raise ObservationError(f"room oxygen {level!r} is no level up to {OXYGEN_FULL}")
    level = room["drawn_oxygen"] if "drawn_oxygen" in room else room.get("oxygen")
    if level is None:
        return None
    level = max(0, _f32(level))
    shade = int(_f32(_f32(OXYGEN_FULL - level) * 0.25))
    return OXYGEN_SHADES - shade + (0 if level <= 5 else 1)


def _rooms(ship):
    """-> (rooms, ids of rooms the player can see into)."""
    if ship.get("drawn") != "interior":
        return None, set()
    rooms, seen = [], set()
    for room in _need(ship, "rooms", list):
        item = _pick(room, ROOM_SHAPE)
        item["visible"] = room.get("blacked_out") is False
        inside = _pick(room, ROOM_INSIDE)
        for key in ROOM_INSIDE:
            item[key] = inside[key] if item["visible"] else None
        if item["visible"]:
            seen.add(room["id"])
            item["oxygen"] = _oxygen(room)
        rooms.append(item)
    return rooms, seen


def destinations(ship):
    """Green images actually drawn by OnRenderPath. The tile order is room, then row, then column.
    No image identifies its walker. Each pass over the same tile adds to the brightness."""
    if ship.get("drawn") != "interior" or "destinations" not in ship or ship["destinations"] is False:
        return None  # an older record, or no interior in this picture
    counts = {}
    for mark in _need(ship, "destinations", list):
        tile = tuple(_need(mark, field, int) for field in ("room", "y", "x"))
        if any(type(value) is not int for value in tile):
            raise ObservationError(f"destination is not an integer tile: {mark!r}")
        counts[tile] = counts.get(tile, 0) + 1
    return [{"room": r, "x": x, "y": y, "count": count} for (r, y, x), count in sorted(counts.items())]


def _stun(member):
    if "stun" not in member or member["stun"] is False:
        return None
    if member["stun"] not in ("none", "stunned"):
        raise ObservationError(f"unreadable crew stun: {member['stun']!r}")
    return member["stun"]


def _health(member, pointed):
    """The health of one alive as the tooltip of its picture writes it: (now, the most), each cut to a whole
    number, the first no less than 1 (CrewMember::GetTooltip 0x4887a0). The tooltip is of any picture under the
    pointer in a room that is seen into, ours, theirs or a drone's (ShipManager::GetTooltip 0x4bb340): (None,
    None) where the pointer cannot be put on the picture (not `pointed`: pointed_at, and of ours the room). The
    bar the game draws over a hurt or selected one (CrewMember::OnRenderHealth 0x4844f0) is not given."""
    if not pointed:
        return None, None
    return max(1, int(_f32(member["health"]))), int(_f32(member["max_health"]))


def _health_bar(member):
    """The health bar of a crew box, the pixels lit of its HEALTH_BAR: the part of the most times the bar, cut to
    a whole number, and one pixel for any health at all (CrewBox::OnRender 0x50b635-0x50b648)."""
    health = _f32(member["health"])
    bar = int(_f32(_part(health, member["max_health"]) * HEALTH_BAR))
    return 1 if health > 0 and bar <= 0 else min(HEALTH_BAR, max(0, bar))


def _stands(member):
    """Where a crew member's picture is drawn on its ship: the game moves the picture by its place less 17, as
    the place is (CrewAnimation::OnRender 0x480510-0x48052d)."""
    return _pixel(member["x"]), _pixel(member["y"])


def _others(ship, seen, pointed):
    """Crew that are not the player's, in rooms of this ship the player can see into. No ids:
    the engine's index would reveal how many unseen crew sit before this one in its list. `pointed`: whether
    the pointer can be put on their pictures (pointed_at); their health is given by the tooltip alone."""
    rows = []
    for c in _need(ship, "crew", list):
        if not c["dead"] and c["owner"] != 0 and c["room"] in seen:
            row = dict(_pick(c, OTHER_CREW), stun=_stun(c))
            row["x"], row["y"] = _stands(c)
            row["health"], row["max_health"] = _health(c, pointed)
            rows.append(row)
    return sorted(rows, key=lambda c: (c["room"], c["x"], c["y"], str(c["species"])))


def _ability(member, known, box):
    """The activated ability of one of ours as its crew box (the box's place, None without one) shows it,
    the power button and its charge bar: {"ready", "charge", "need"}; False for a member with none (its
    species says so); None without a box, and in a state recorded before it was read (not `known`). The
    charge is the bar's pixels and the need the bar's whole height (ABILITY_BAR): the part charged times the
    height, cut to a whole number (CrewBox::OnRender 0x50ba26-0x50ba3a), as the member's health beside it is
    the pixels of its width (_health_bar)."""
    if not known or box is None:
        return None
    if member.get("ability") is None:
        return False
    ability = _need(member, "ability", dict)
    charge = int(_f32(_part(ability["charge"], ability["need"]) * ABILITY_BAR))
    return {"ready": ability["ready"], "charge": min(ABILITY_BAR, max(0, charge)), "need": ABILITY_BAR}


def _waiting_crew(raw_player, raw_enemy, where, known):
    """Those on the crew list on the screen who are not among the crew above, being dead and waiting for the
    clone bay (its box still drawn with the name, the face and the ability's bar). No handle is theirs: the
    crew key and the lockdown key are taken for them by the game, in the room they died in, which is not on
    the screen (one killed on the running game: shown, selected, its room locked down). None in a state
    recorded before they were read."""
    if not known:
        return None
    lists = {0: _need(raw_player, "crew", list), 1: (raw_enemy or {}).get("crew") or []}
    out = []
    for place, box in enumerate(_need(where, "crew_boxes", list), 1):
        if not box:
            continue
        if box["ship"] in lists:  # still on the ship's list in the loop of its death
            held = next((m for m in lists[box["ship"]] if m["id"] == box["id"] and m["dead"]), None)
        else:
            held = box if _need(box, "away", str) == "clone_bay" else None
        if held:
            out.append({"box": place, **_pick(held, ("name", "species")), "ability": _ability(held, known, place)})
    return out


def _crew_between(where, known):
    """Those of ours alive and on neither ship in this loop (called back by our own teleporter, gone from the
    one, not yet taken on by the other: lua/crew.lua), as their box shows them: the name, the face, the bars
    of their health and of their ability, and whether it is drawn selected. No place is given, for none is
    drawn, and no health in numbers, for there is no picture to point at: each ship draws the crew on its own
    list (ShipManager::OnRender 0x4c2690). No handle is theirs: an
    order of the member selected then has no effect (a right click asks that it is on the ship pointed at,
    CrewControl::RButton 0x50c4d3, as does the return to the stations, ShipManager::RestoreCrewPositions
    0x4bedd4), but for the lockdown of a Crystal, which is of the room and the ship it has left, where a loop
    later it is of the room it stands in (CrystalAlien::ActivatePower 0x4881ad: CrewMember::ship, set by
    ShipManager::AddCrewMember 0x4bcb19): for the unit of the teleporter. A save of the stations then clears
    the member's (ShipManager::SaveCrewPositions 0x4b75fd). None in a state recorded before they were read."""
    if not known:
        return None
    boxes = [(place, box) for place, box in enumerate(_need(where, "crew_boxes", list), 1) if box]
    selected = [(one["ship"], one["id"]) for one in where["selected_crew"]]
    return [
        {
            "box": place,
            **_pick(box, ("name", "species")),
            "health_bar": _health_bar(box),
            "selected": (box["ship"], box["id"]) in selected,
            "ability": _ability(box, known, place),
        }
        for place, box in boxes
        if box["ship"] not in (0, 1) and _need(box, "away", str) == "between_ships"
    ]


# Crew handles are dense across the two ship lists. The raw row is kept only to resolve a visible handle.
CREW_LISTS = (".player.crew", ".enemy.crew")


def _crew_boxes(where):
    if isinstance(where, dict) and "crew_boxes" in where and "selected_crew" in where:
        return {(b["ship"], b["id"]): n for n, b in enumerate(where["crew_boxes"], 1) if b and "id" in b}
    return None  # the HUD was not recorded


def _crew_given(player, enemy, boxes):
    """Living bodies that have a HUD portrait or are on a drawn floor, in handle order.
    A manifest row alone identifies neither a body nor the ship it is on. Records predating the
    portrait list retain ordinary crew; crew drones have no portrait in any version."""
    for side, (rows, ship) in enumerate(zip(CREW_LISTS, (player, enemy), strict=True)):
        for place, member in enumerate(_need(ship, "crew", list) if ship else ()):
            if _need(member, "owner", int) != 0 or _need(member, "dead", bool):
                continue
            key = (side, member["id"])
            box = boxes.get(key) if boxes is not None else None
            interior = ship.get("drawn") == "interior"
            if interior or box is not None or (boxes is None and not member.get("drone")):
                yield Row(f"{rows}[{place}]"), member, key, box, interior


def _own_crew(raw):
    """Pair each visible member's raw row with the entry shared by the mask and the action handles."""
    where = raw.get("input")
    boxes = _crew_boxes(where)
    chosen = {(c["ship"], c["id"]) for c in where["selected_crew"]} if boxes is not None else set()
    crew = []
    ships = (_need(raw, "player", dict), raw.get("enemy"))
    lit = [{r["id"] for r in (ship or {}).get("rooms") or () if r.get("blacked_out") is False} for ship in ships]
    given = _crew_given(*ships, boxes)
    reached = pointed_at(raw)
    for handle, (row, member, key, box, interior) in enumerate(given):
        item = _pick(member, OWN_CREW)
        item["stun"] = _stun(member)
        item["skills"] = [int(v) for v in member.get("skills") or []]
        item["id"], item["ship"] = handle, _stands_on(member)
        if interior:
            item["x"], item["y"] = _stands(member)
        else:
            item.update(dict.fromkeys(("room", "x", "y", "repairing", "fighting", "manning")))
        # in numbers where its picture can be pointed at (_health), as a bar where it has a box (_health_bar)
        pointed = reached and interior and member["room"] in lit[key[0]]
        item["health"], item["max_health"] = _health(member, pointed)
        item["health_bar"] = None if box is None else _health_bar(member)
        item["box"] = box
        item["selected"] = key in chosen if boxes is not None else None
        item["ability"] = _ability(member, "crew_screen" in raw, box)
        crew.append((row, item))
    return crew


# ---- what of a raw value is shown, and while what ----


@functools.lru_cache(maxsize=4096)
def _tokens(path):
    return [name or int(index) for name, index in re.findall(r"([a-z_]+)|(\d+)", path)]


def at(raw, path):
    """The value at a path of the state as the frame writes it; an index may itself be a path
    ("[.map.current_sector]"). None where there is nothing. (lua/frame.lua, at_path)"""
    inner = "[." in path and re.search(r"\[(\.[^\]]+)\]", path)
    if inner:
        place = at(raw, inner[1])
        if type(place) is not int or place < 0:
            return None
        path = path.replace(inner[0], f"[{place}]")
    for token in _tokens(path):
        if isinstance(token, int):
            raw = raw[token] if isinstance(raw, list) and 0 <= token < len(raw) else None
        else:
            raw = raw.get(token) if isinstance(raw, dict) else None
    return raw


def as_shown(value, form):
    """What is said of a value and not the value: ">n" (a number above n), "some" (there is anything there),
    "none" (there is no value there), "true", "false", "=n" (the number n), "has n" (a list with the number n).
    (lua/frame.lua, as_shown)"""
    number = type(value) in (int, float)
    if form == "some":
        return bool(value)
    if form in ("true", "false"):
        return value is (form == "true")
    if form == "none":
        return value is None
    if form.startswith(">"):
        return number and value > int(form[1:])
    if form.startswith("="):
        return number and value == int(form[1:])
    assert form.startswith("has "), form
    return isinstance(value, list) and int(form[4:]) in [one for one in value if not isinstance(one, bool)]


def all_of(*conditions):
    return ("all", conditions)


def any_of(*conditions):
    return ("any", conditions)


def none_of(*conditions):
    return ("not", any_of(*conditions))


def condition(one, row):
    """A condition of a table (Table.unshown) for the thing whose raw row is `row`, as the game's side is told
    it: {"path", "as"}, {"all": [...]}, {"any": [...]} or {"not": one}. A condition is a path and a form ("{row}":
    the thing's row, "{place}": its place in the list), or all_of, any_of, none_of such."""
    what, rest = one
    if what in ("all", "any"):
        return {what: [condition(inner, row) for inner in rest]}
    if what == "not":
        return {"not": condition(rest, row)}
    return {"path": what.format(row=row), "as": rest.format(place=row.place)}


def holds(raw, told):
    """Whether a condition (condition()) holds in a state. (lua/frame.lua, holds)"""
    if "not" in told:
        return not holds(raw, told["not"])
    if "path" in told:
        return as_shown(at(raw, told["path"]), told["as"])
    return (all if "all" in told else any)(holds(raw, one) for one in told.get("all", told.get("any")))


def _shown(raw, one, row):
    return holds(raw, condition(one, row))


# A beacon's labels are on the screen while one of these holds, a sector's name while one of those: it was
# visited, it is the one the ship is in, or it can be picked next.
LABELLED = any_of(("{row}.known", "true"), (".map.revealed", "true"), ("{row}.visited", ">0"))
NAMED = any_of(
    ("{row}.visited", "true"),
    (".map.current_sector", "={place}"),
    (".map.sectors[.map.current_sector].links", "has {place}"),
)


# ---- what a handle stands for ----


class Row(str):
    """The path of a raw row, as the frame writes it: an entry of a list of the state."""

    @property
    def rows(self):
        return self[: self.rindex("[")]

    @property
    def place(self):
        return int(self[self.rindex("[") + 1 : -1])


@dataclass(frozen=True)
class Table:
    """The things of one kind the bot is given, each by a handle: an entry of the observation. A handle
    stands for what the bot was shown under it, and for nothing else.

    container: what the handle is a number in (lua/main.lua, B.containers says which one that is now);
    rows: where in the raw state the things are, a list of it or more than one;
    entries: a state -> each thing's raw row and its entry, in the order of the handles, the entry as the
    observation gives it but for what is not its own; a state may lack the rows;
    handle: the field of the entry that is the handle (crew: the place among those given);
    what: the fields of the entry that say which thing it is. They are held as the entry gives them, and
    nothing else of the raw state is: what the bot was given at the decision, what the observation would
    give now, and the raw state before every input of the script (held) must show the same. So a
    value the entry does not give never decides what comes of a request. stands: the rest of the entry,
    how the thing stands at the moment, which a request of the same decision may change or a loop move,
    with why it is not held.
    shown_as: the fields the entry gives a raw value's projection of (as_shown). unshown: the fields that
    are None where the entry does not show them (for every other field None says that the thing has none),
    each with the condition that holds while it does (condition).
    inside: a field of the entry that is fields itself, each held like one.
    always: raw fields no entry is given without (what makes a row an entry), and their values.
    raw: the fields the raw row has under another name.
    look: the things move among the places of the list (a member ahead of one is taken off it), and these
    fields of the entry are what one is found again by (Shown.found).
    together: a handle is a place in the order of them all (a key is counted by it): every entry of the
    decision is held with the one named."""

    container: str
    rows: str | tuple
    handle: str
    what: tuple
    stands: dict
    entries: object
    shown_as: dict = field(default_factory=dict)
    unshown: dict = field(default_factory=dict)
    inside: dict = field(default_factory=dict)
    always: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    look: tuple = ()
    together: bool = False

    @property
    def lists(self):
        return (self.rows,) if isinstance(self.rows, str) else self.rows


def _listed(rows, entries):
    return [(Row(f"{rows}[{place}]"), entry) for place, entry in enumerate(entries)]


def _options(raw):
    event = _event(raw.get("event"))
    return _listed(".event.options", event["options"] if event else [])


def _store_items(raw):
    store = shop(raw)
    return [(Row(f".shop.boxes[{item['id']}]"), item) for item in (store["items"] if store else [])]


def _given_crew(raw):
    given = _own_crew(raw)
    for _, entry in given:
        del entry["selected"]  # what the request before left
    return given


def _rooms_of(ship):
    return lambda raw: _listed(f".{ship}.rooms", (_rooms(raw[ship])[0] or ()) if raw.get(ship) else ())


def _own_weapons(weapons):
    """Our weapons as their boxes show them. `charge` and `max_charge` are the charge bar in the box: the pixels
    covered, and how high the bar is. The height is the weapon's time in the longest of the ship's weapons'
    (WeaponSystem::GetMaxCooldown 0x653650, written to every box by WeaponControl::OnRender 0x596664), times
    WEAPON_BOX and the weapon's own factor, cut to a whole number and no less than 1 (WeaponBox::UpdateCooldownBox
    0x58ff24-0x58ff46); the bar is that rectangle scaled by the part charged (WeaponBox::RenderBox 0x590cd0). The
    time in seconds is written nowhere but in the weapon's description, of its kind and not of this one
    (WeaponBlueprint::GetDescription 0x5e98b0, `charge_time`): the name tells it. Whether it is charged the box
    says by its colour and its charge icons: `charge_level` against `charge_levels`. Both None in a state recorded
    before the factor was read."""
    longest = max([_f32(-100.0), *(_f32(w["max_charge"]) for w in weapons)])
    rows = []
    for weapon in weapons:
        row = _pick(weapon, OWN_WEAPON)
        row["charge"] = row["max_charge"] = None
        if "cooldown_modifier" in weapon:
            height = _f32(_part(weapon["max_charge"], longest) * WEAPON_BOX) * _f32(weapon["cooldown_modifier"])
            row["max_charge"] = max(1, int(_f32(height)))
            part = _part(weapon["charge"], weapon["max_charge"])
            row["charge"] = _covered(_f32(part * row["max_charge"]), row["max_charge"])
        rows.append(row)
    return rows


def _own_drones(drones, *, panel=True):
    """Our drones as their boxes show them. `destroyed_timer` is the bar of the rebuilding, the pixels of its
    DRONE_BOX: the timer in ten seconds times the bar, cut to a whole number (DroneBox::RenderBox 0x512473-
    0x51249d, Drone::GetRebuildProgress 0x4411c0), which is nothing in the last quarter of a second. That it is
    still rebuilding then the box's colour tells (DroneBox::StatusColor 0x511a07), also recorded as rebuilding."""
    rows = []
    for drone in drones:
        row = _pick(drone, OWN_DRONE)
        row["rebuilding"] = row["destroyed_timer"] > 0 if panel and row["destroyed_timer"] is not None else None
        if row["destroyed_timer"] is not None:  # (None: not in the state)
            timer = _f32(row["destroyed_timer"])
            row["destroyed_timer"] = min(DRONE_BOX, int(_f32(_part(timer, 10) * DRONE_BOX))) if timer > 0 else 0
        rows.append(row)
    return rows


def _of_ours(name, fields, entry=None):
    """The rows of a list of our ship's, each as the observation gives it (`entry`: of the list; else the fields)."""
    return lambda raw: _listed(
        f".player.{name}",
        (entry or (lambda rows: [_pick(row, fields) for row in rows]))(_need(_need(raw, "player", dict), name, list)),
    )


def _boxes(raw):
    return [(Row(f".equipment.boxes[{entry['id']}]"), entry) for entry in _equipment(raw) or []]


def _own_doors(name):  # none in a state recorded before they were read
    return lambda raw: _listed(
        f".player.{name}", [_pick(row, OWN_DOOR) for row in _need(raw, "player", dict).get(name) or []]
    )


def _of_the_map(name):
    return lambda raw: _listed(f".map.{name}", _chart(raw, name) or ())


ROOM_STANDS = {
    "visible": "sight into the room, which a power key on the sensors or a crew member's step gives and takes",
    "oxygen": "a level",
    "fires": "what burns in it now",
    "breaches": "what is open in it now",
}
STORE_ITEM = ("name", "system", "price", "free")  # (shape.py holds which kind of box has which)
DOOR_STANDS = {
    "drawn": "its picture, which its animation moves",
    "setting": "what a click turns over, and whether the pointer could be put on it",
    **dict.fromkeys(("locked_down", "hacked", "hit", "level"), "its state in the fight"),
}
TABLES = {
    "option": Table(
        "dialog",
        ".event.options",
        "index",
        ("index", "text", "enabled", "kind", "rewards"),
        stands={},
        entries=_options,
        inside={"rewards": REWARDS},
    ),
    "system": Table(
        "player",
        ".player.systems",
        "id",
        ("id", "name", "room", "subsystem", "max_level"),
        stands={
            **dict.fromkeys(("power", "effective_power", "bonus_power", "battery_power"), "what a power key moves"),
            "max_power": "the bars it can take now, which damage, ion and an event take and give",
            **dict.fromkeys(("capacity", "upgrade_cost", "max_health"), "what a level bought changes"),
            **dict.fromkeys(("health", "ion_locks", "hack", "manned", "functioning"), "its state in the fight"),
            **dict.fromkeys(("power_cap", "power_loss"), "what an event or the enemy takes from it"),
            **dict.fromkeys(SYSTEM_IN_ROOM, "what is done in its room now"),
        },
        entries=_of_ours("systems", SYSTEM_BAR),
    ),
    "weapon": Table(
        "gear",
        ".player.weapons",
        "slot",
        (
            *("slot", "name", "type", "power", "shots", "missiles", "damage", "shield_piercing", "ion"),
            *("system_damage", "crew_damage", "fire_chance", "breach_chance", "stun", "length"),
            "charge_levels",
        ),
        stands={
            "bonus_power": "what a crew member that gives power gives it, standing in the room",
            **dict.fromkeys(("powered", "armed"), "what a power key and the weapon's own key change"),
            **dict.fromkeys(("autofire", "targets", "target_ship"), "what a shot aimed leaves"),
            **dict.fromkeys(("charge", "max_charge", "charge_level", "boost_level"), "its charge"),
            "hack": "its state in the fight",
        },
        entries=_of_ours("weapons", OWN_WEAPON, _own_weapons),
        # A weapon's key is its place in the list (WeaponControl::KeyDown), and its place is all the bot
        # names. Two alike are told apart by nothing the screen shows, and change places without a trace
        # (WeaponControl::SwapArmaments 0x592cf4): the container is the rows with which thing is in each
        # place (main.lua, "gear"), and a place of rows that were others names nothing.
        together=True,
    ),
    "drone": Table(
        "gear",
        ".player.drones",
        "slot",
        ("slot", "name", "type", "power"),
        stands={
            "bonus_power": "what a crew member that gives power gives it, standing in the room",
            "powered": "what a power key and the drone's own key change",
            **dict.fromkeys(
                ("deployed", "dead", "destroyed_timer", "rebuilding"), "whether it is out, and its rebuilding"
            ),
        },
        entries=_of_ours("drones", OWN_DRONE, _own_drones),
        together=True,  # a drone's key is its place in the list, as a weapon's is
    ),
    "box": Table(
        "gear",
        ".equipment.boxes",
        "id",
        # an empty box is one too: what it holds is none
        ("id", "kind", "slot", "holds", "name"),
        stands={},
        entries=_boxes,
        always={"drawn": True},
    ),
    "crew": Table(
        "crew",
        CREW_LISTS,
        "id",
        ("name", "species", "drone", "ship"),
        stands={
            "id": "the place among those given: the member is found by its look, wherever it is listed now",
            "room": "the room id on the ship it stands on, also used by that ship's destination marks",
            **dict.fromkeys(
                ("x", "y"), "position on that ship; destination coordinates are tile centres in these units"
            ),
            "stun": "whether its box or bar shows stun",
            **dict.fromkeys(("health", "max_health", "health_bar", "skills"), "what time and its work change"),
            **dict.fromkeys(("controllable", "mind_controlled", "ability"), "asked by the request itself"),
            **dict.fromkeys(("repairing", "fighting", "manning"), "what it does now"),
            **dict.fromkeys(("box", "selected"), "where its box is and whether the last order left it selected"),
        },
        entries=_given_crew,
        always={"owner": 0, "dead": False},  # _crew_given
        raw={"ship": "on_ship"},
        look=("name", "species", "drone"),
    ),
    "crew_row": Table(
        "crew",
        ".crew_screen.rows",
        "row",
        ("name", "species"),
        stands={
            "row": "the place among those given: the member is found by its look, on whatever row it is now",
            "crew": "its handle among ours, which another's leaving moves",
        },
        entries=lambda raw: crew_rows(raw) if "crew_screen" in raw else [],
        look=("name", "species"),
    ),
    "player_room": Table(
        "player",
        ".player.rooms",
        "id",
        ("id", "x", "y", "w", "h", "system"),
        stands=ROOM_STANDS,
        entries=_rooms_of("player"),
    ),
    "enemy_room": Table(
        "enemy",
        ".enemy.rooms",
        "id",
        ("id", "x", "y", "w", "h", "system"),
        stands=ROOM_STANDS,
        entries=_rooms_of("enemy"),
    ),
    "door": Table("player", ".player.doors", "place", OWN_DOOR, stands=DOOR_STANDS, entries=_own_doors("doors")),
    "airlock": Table(
        "player", ".player.airlocks", "place", OWN_DOOR, stands=DOOR_STANDS, entries=_own_doors("airlocks")
    ),
    "beacon": Table(
        "map",
        ".map.locations",
        "id",
        (
            *("id", "x", "y", "links", "visited", "exit", "nebula", "fleet", "boss"),
            *("store", "distress", "quest"),
        ),
        stands={},
        entries=_of_the_map("locations"),
        shown_as={"visited": ">0", "store": "some", "distress": "some", "quest": "some"},
        unshown=dict.fromkeys(("store", "distress", "quest"), LABELLED),
    ),
    "store_item": Table(
        "store",
        ".shop.boxes",
        "id",
        ("id", "kind", "page", "name", "system", "price", "free"),
        stands={
            "left": "what a purchase takes",
            "available": "asked by the request itself (stock, and room for it)",
        },
        entries=_store_items,
        unshown=dict.fromkeys(STORE_ITEM, ("{row}.on_sale", "true")),  # a sold-out box shows none of them
    ),
    "sector": Table(
        "map",
        ".map.sectors",
        "id",
        ("id", "level", "kind", "links", "type"),
        stands={"visited": "what opening and closing the sector choice marks (0x614daf)"},
        entries=_of_the_map("sectors"),
        unshown={"type": NAMED},
    ),
}
# Every kind of handle a request's field may be: the table it is a handle of, or for a number of the ship
# another thing of the request stands in, that thing's kind and the table by that ship.
HANDLES = {
    **{kind: kind for kind in ("option", "system", "weapon", "drone", "box", "crew", "crew_row")},
    **{kind: kind for kind in ("player_room", "enemy_room", "beacon", "sector")},
    "door": "door",
    "airlock": "airlock",
    "room": ("crew", {"player": "player_room", "enemy": "enemy_room"}),
    "item": "store_item",
}


@dataclass(frozen=True)
class Thing:
    """What a handle stands for: its raw row, what it is (Table.what), and its whole entry
    as the bot was given it (but for what is not its own: `armed`, `selected`)."""

    row: Row
    what: dict
    entry: dict


STANDS = {0: "player", 1: "enemy"}  # a crew member's `ship` -> the ship; ON_NO_SHIP: it stands on none
ON_NO_SHIP = -1


def _rows(raw, table):
    """The entries of a table as the bot is given them: [(handle, the raw row, entry)]."""
    spec = TABLES[table]
    return [(entry[spec.handle], row, entry) for row, entry in spec.entries(raw)]


class Shown:
    """What the handles of a state stand for (of the decision's: what the bot was given). Holds the state
    `raw`, which nobody changes, and what the collector told beside it (FTLEnv.aside)."""

    def __init__(self, raw, aside):
        self.raw = raw
        self.containers = _need(aside, "containers", dict)
        for table in TABLES.values():
            _need(self.containers, table.container, (str, bool))

    def thing(self, table, handle):
        """What `handle` stands for; None: the bot is given no such thing."""
        found = [row for row in _rows(self.raw, table) if row[0] == handle]
        if not found:
            return None
        if len(found) > 1:
            raise ObservationError(f"two entries of the kind {table} are {handle}")
        _, row, entry = found[0]
        return self._thing(table, row, entry)

    def things(self, table):
        """What every handle of a table stands for, in their order."""
        return [self._thing(table, row, entry) for _, row, entry in _rows(self.raw, table)]

    def _thing(self, table, row, entry):
        return Thing(row, {name: entry[name] for name in TABLES[table].what}, entry)

    def found(self, table, handle, was, given):
        """The thing of a table whose things move that a `handle` of an earlier state stands for (`was`: what it
        stood for there, `given`: what every handle did), found by what was shown and by nothing else. ->
        (the thing, None), or (None, "gone": nothing given now looks so, or "alike": more than one does or did,
        and the entry under the handle is not the one given, to the field)."""

        def alike(things):
            return [one for one in things if all(one.what[name] == was.what[name] for name in TABLES[table].look)]

        now = alike(self.things(table))
        if not now:
            return None, "gone"
        if len(now) == len(alike(given)) == 1:
            return now[0], None
        same = self.thing(table, handle)
        return (same, None) if same is not None and same.entry == was.entry else (None, "alike")


def held(table, thing):
    """What a raw state must show for `thing` to be the one it is, from its entry alone (lua/frame.lua,
    not_as_told): [{"path", "want": a value, or fields and their values, "lacks": fields not there, "as":
    fields of `want` that are a projection of the raw value (Table.shown_as), "while": fields of `want` that
    are shown only while a condition holds, with that (Table.unshown), else not there}]. What the entry
    did not show is not held."""
    spec, row = TABLES[table], thing.row
    what = {name: value for name, value in thing.what.items() if value is not None or name not in spec.unshown}
    nested = {name: what.pop(name) for name in spec.inside if what.get(name) is not None}
    named = {spec.raw.get(name, name): value for name, value in what.items()}
    item = _holding(row, {**named, **spec.always})
    projected = {name: form for name, form in spec.shown_as.items() if name in what}
    if projected:
        item["as"] = projected
    conditions = {}
    for name, one in spec.unshown.items():
        if name in what:
            conditions.setdefault(one, []).append(name)
    if conditions:
        item["while"] = [{"fields": names, "holds": condition(one, row)} for one, names in conditions.items()]
    return [item, *(_holding(f"{row}.{name}", inner) for name, inner in nested.items())]


def _holding(path, fields):
    there = {name: value for name, value in fields.items() if value is not None}
    return {"path": path, "want": there, "lacks": [name for name in fields if name not in there]}


def handles(raw, aside):
    """What the handles the bot is given with a state stand for (Shown). `aside`: what the collector told
    beside the state `raw` (FTLEnv.aside). A request names its target by these and by nothing else
    (frame.resolve), and the frame carries what they stood for to the input: the place, what is in it, or
    the container may be another one by the time the request runs (frame.Request.locate)."""
    return Shown(raw, aside)


def _stands_on(member):
    """The ship a crew member of ours stands on (STANDS), ON_NO_SHIP for none: what the game writes for one
    killed and not yet off the list (RemoveCrewmember), and for a living one in transit (CheckForTeleport
    0x48380c). None in a state recorded before the game was asked. What the bot is shown of it and what a
    request of it is decided by are this one value."""
    where = member.get("on_ship")
    if where is not None and where != ON_NO_SHIP and where not in STANDS:
        raise ObservationError(f"a crew member is on a ship {where!r}")
    return where


# What a window over the ship hides of a door. For whoever gives another value under a window: a paused loop is no
# standstill; what of the value it moves, and who else writes it, is read in the binary first. Here it
# moves the picture of each door and its red flash (Door::PauseLoop 0x498ec0, CompleteShip::PauseLoop
# 0x41f9c0 on) and, running the airlocks' whole loop (Ship::PauseLoop 0x4a2770 -> Door::OnLoop 0x499180),
# their lockdown, and a hacked airlock's level (0x49931b: a value the mask gives of no hacked door). The
# hacking, every other level and an inner door's lockdown move only in a loop of the ship's
# (Ship::SetHackLevel, which goes over the airlocks too, 0x4a2a9b; Ship::SetBlastDoors; Door::OnLoop; from
# ShipManager::OnLoop 0x4c9600) and with a crystal's lockdown (Ship::LockdownRoom 0x4ab0e3: by a crew member's power or
# by a weapon's damage, inner doors only). Who would lock an airlock down was not found: that it moves in a paused
# loop is known from a state set by hand alone. Between an input and
# the next decision the ship's loop runs in one paused loop only: in the one that carries out an answered choice or
# makes an arrival (WorldManager::PauseLoop 0x638976, 0x638997 -> CheckStatusEffects 0x630303, 0x630339). It is the
# loop that puts the dialog up or takes one away, so no value is given under a dialog as it stood before; and the
# window that is left then, if it is not another dialog (one choice after another), Escape takes away.
MOVED = {"doors": ("drawn", "hit"), "airlocks": ("drawn", "hit", "locked_down")}
PICTURE = ("drawn", "hit", "locked_down", "hacked")  # what its picture alone shows (the level: _own_door)
TABS = {"upgrades", "crew", "equipment"}  # of the ship screens and the store: alone, the game put them up


def interior_drawn(raw, side):
    """Whether the last picture drew the floor. The last jump picture can clear bJumping before the
    next interior is drawn. A door can still take a click where the ship is drawn exploding.
    Records from before the drawing was collected provide no evidence of a floor."""
    return _need(raw, side, dict).get("drawn") == "interior"


def over_the_ship(raw):
    """What stands over the ship, of the windows and the star map: None, nothing; "leaves", windows that Escape
    takes away, each press in a paused loop that passes no game time; "stays", any other (an event dialog, the end
    of the run, a star map that waits, the crew screen the game holds open over a full crew, one not known here):
    the ship is not to be had until game time has passed or a choice is made. One answer for what is given of the
    doors under a window (doors_hidden) and for the tooltip of a crew member's picture (pointed_at)."""
    world = _need(raw, "map", dict)
    # (what the arrival opened is over nothing while the ship jumps in: shown_windows)
    flags = shown_windows(raw) if raw.get("jumping") else raw["windows"]
    over = {*flags, *(("map",) if world.get("open") or world.get("waiting") else ())}
    if not over:
        return None
    tabs = TABS if over & {"ship", "store"} else set()
    leaves = over <= {*ESCAPE_ORDER, *tabs} and not world.get("waiting")
    # (a state recorded before mask version 12 does not say where a key goes: no Escape is known to close anything)
    leaves = leaves and "armed" in (raw.get("input") or {}) and escape_closes(raw)[1] is None
    return "leaves" if leaves else "stays"


def doors_hidden(raw, side="player"):
    """Of each list of doors the values the screen does not show now: all that their pictures show where
    none is drawn (interior_drawn); else none of them hidden with nothing over the ship. Under windows that
    Escape takes away, those that the paused loops until then move (MOVED);
    under any other (an event dialog, the end of the run, a star map that waits, one not known here), all
    of them: the loop that put it up may have moved them, and the ship is not to be had (over_the_ship). Which
    door a window leaves in sight is not asked: what it does not cover it dims."""
    if not interior_drawn(raw, side):
        return dict.fromkeys(MOVED, PICTURE)
    over = over_the_ship(raw)
    if over is None:
        return dict.fromkeys(MOVED, ())
    return MOVED if over == "leaves" else dict.fromkeys(MOVED, PICTURE)


def pointed_at(raw):
    """Whether the pointer can be put on a picture of either ship's floor, now or after inputs that pass no game
    time: what the tooltip of a crew member's picture is given by (_health). The tooltip is asked for only after
    the pointer was moved over the ship (CrewControl::OnLoop 0x50ca6f, its bUpdatedMouse, written by
    CrewControl::MouseMove 0x50e967 alone, from CommandGui::MouseMove 0x4fe638). CommandGui::OnLoop moves no
    pointer while the ship jumps (0x4fee5e-0x4fee78), and CommandGui::MouseMove puts it nowhere, at (-1, -1), under
    the leave-crew question, the star map and any of its focus windows (0x4fe590-0x4fe5f7). So: not while the ship
    jumps, not once the run has ended, and under a window only where Escape takes it away (over_the_ship) and
    leaves the ship: over a full crew the game holds the crew screen open (OVER_FULL), behind the window in front
    or from the loop after it is gone, so there no window leaves the ship to the pointer. Under any such the health
    of a member can have changed in the loops before the window came up, and no input that passes no game time
    shows the number: it is not given."""
    if raw.get("jumping") or raw.get("gameover"):
        return False
    over = over_the_ship(raw)
    if over is None:
        return True
    return over == "leaves" and not (raw.get("crew_screen") or {}).get("over_full")


def drawn_door(door):
    """The picture of a door, by the frame the game draws of it (Door::OnRender draws Animation::
    currentFrame of Door::doorAnim): "closed", the first; "open", the last (the two frames the game's
    own loops rest at, Door::StartAnimIfNecessary 0x498e00); "between", any other, as of a door opening or
    closing, and of one being forced open, which every loop sets to its fourth (0x498f5c). Nothing drawn
    tells a door set open from one held open by crew walking through. None: unknown, in a state recorded
    before mask version 12."""
    frame, frames = door.get("frame"), door.get("frames")
    if frame is None:
        return None
    if frame == 0:
        return "closed"
    return "open" if frame == frames - 1 else "between"


# Why a door request is refused where the pointer put on the door would select none, by what the bot is given of
# the door, in this order: its picture tells a lockdown and a hack, where it is drawn. "unselected" is the remainder
# and names no cause: the pointer selects nothing and nothing drawn says why (a door being forced open; any door
# not selected whose picture is not drawn). The game's own order is another one and is not shown: Door::ContainsPoint
# asks for a door forced open (0x498a42) and locked down (0x498a4b), CrewControl::MouseMove for one locked
# down (0x50f514) and hacked (0x50f523).
UNSELECTED = {
    "locked_down": "the pointer selects no door that is locked_down",
    "hacked": "the pointer selects no door that is hacked",
    "unselected": "the pointer put on it selects no door",
}


def selected(door):
    """Whether the pointer put on a door, as the raw state has it, selects it. One answer for the setting
    given (door_setting) and for the conditions of the click (operations.ClickDoor)."""
    return all(door.get(name) in (False, 0) for name in ("locked_down", "forced_open", "hacked"))


def unselected(door):
    """Which of UNSELECTED a request is refused for, or None, of a door as the bot is given it where a click
    on one is taken: the setting is then given of every door the pointer selects (door_setting)."""
    if door["setting"] is not None:
        return None
    return next((name for name in ("locked_down", "hacked") if door[name]), "unselected")


def door_setting(door, workable):
    """A door's setting (Door::bOpen, what a click turns over), or None: what the pointer put on the door
    tells, and only that. The cursor over the selected door shows opening for one whose setting is closed
    and closing for one set open, held open by crew or not (CrewControl::OnLoop 0x50cbaf-0x50cbe1,
    0x50ccf0-0x50ccfa -> MouseControl::SetDoor), and the cursor is drawn with no part of the ship (MouseControl::
    OnRender 0x53c690, from CApp::OnRender 0x41ca2c): the interior drawn or not. `workable`: a click on a
    door is taken now, the crew selected put down first (refusal "door")."""
    return door["open"] if workable and selected(door) else None


def doors_given(raw):
    """What the bot is given of each door and airlock, in its place."""
    workable = refusal(raw, "door") is None
    return {name: _doors(raw, name, workable) for name in MOVED}


def doors_seen(raw):
    """What is seen of each door and airlock, in its place: {"setting", "drawn"}. A door request answers
    with the same."""
    return {
        name: [{"setting": door["setting"], "drawn": door["drawn"]} for door in doors]
        for name, doors in doors_given(raw).items()
    }


def _own_door(door, workable, hidden):
    """What the screen shows of a door, `hidden` its values not shown. The sprite's row is the doors system's
    level on the door (the tables at 0x774890, 0x7748b8; 0 and 1 share a row, told apart by a tint that the
    hit flash replaces: Door::GetColor 0x4994f0), except while the door is hacked: one row for every hack."""
    out = _pick(door, OWN_DOOR + DOOR_SEEN)
    out["drawn"] = drawn_door(door)
    if workable is not None:
        out["setting"] = door_setting(door, workable)
    hacked, level = door.get("hacked"), door.get("level")
    out["hacked"] = None if hacked is None else hacked > 0
    out.update(dict.fromkeys(hidden))
    shown = out["hacked"] is False and not (level in (0, 1) and out["hit"] is not False)
    out["level"] = level if shown else None
    return out


def _doors(raw, name, workable):
    """The entries of "doors" or "airlocks" (a list of the player's ship) as the bot is given them; None:
    in a state recorded before they were read."""
    rows = _need(raw, "player", dict).get(name)
    if rows is None:
        return None
    hidden = doors_hidden(raw)[name]
    return [_own_door(door, workable, hidden) for door in rows]


def _ftl_bar(ship):
    """The jump button's charge bar, the pixels lit of its FTL_BAR: all of them once the drive is charged (the
    charge no less than its full: FTLButton::OnRender 0x5239ae), before that the part charged times the bar,
    rounded down (floorf, 0x52420f-0x524224), which is short of all of them."""
    charge, full = (_f32(_need(ship, name, (int, float))) for name in ("ftl_charge", "ftl_charge_max"))
    return FTL_BAR if charge >= full else max(0, math.floor(_f32(_part(charge, full) * FTL_BAR)))


def _shield_bar(shields):
    """The bar of the shields' recharge under the bubbles, the pixels covered of its SHIELD_BAR: the charge's part
    of the time a layer takes, times the bar, a rectangle of that width (ShipStatus::RenderShields 0x55f4f8-
    0x55f5d2). None while a super shield stands, when the game draws its bar in the place (0x55f372), and in a
    state recorded before the time was read."""
    if "charge_time" not in shields or _need(shields, "super", int) > 0:
        return None
    part = _part(shields["charge"], shields["charge_time"])
    return _covered(_f32(part * SHIELD_BAR), SHIELD_BAR) if part > 0 else 0


def _system_bars(system):
    """The two bars drawn across a power box of a system's: the repair's from the right, a rectangle that starts
    at the part not yet done times SYSTEM_BOX (ShipSystem::RenderPowerBoxes 0x64b3d0-0x64b426), and the sabotage's
    from the left, the part done times the box cut to a whole number (0x64a9fb-0x64aa12); each the hundredth of
    the game's count (0x64a651, 0x64a66f) and drawn only above nothing (0x64a8e4, 0x64a901)."""
    repair, sabotage = (
        _part(_need(system, name, (int, float)), 100) for name in ("repair_progress", "damage_progress")
    )
    return {
        "repair_progress": SYSTEM_BOX - _covered(_f32(_f32(1 - repair) * SYSTEM_BOX), SYSTEM_BOX) if repair > 0 else 0,
        "damage_progress": min(SYSTEM_BOX, int(_f32(SYSTEM_BOX * sabotage))) if sabotage > 0 else 0,
    }


def _own_ship(raw):
    raw_ship, raw_enemy, where = _need(raw, "player", dict), raw.get("enemy"), raw.get("input")
    ship = _pick(raw_ship, SHIP_ALWAYS + OWN_ONLY + OWN_SLOTS)
    ship["ftl_charge"], ship["ftl_charge_max"] = _ftl_bar(raw_ship), FTL_BAR
    screen = raw.get("crew_screen")
    ship["shields"] = _pick(raw_ship["shields"], OWN_SHIELDS) if isinstance(raw_ship.get("shields"), dict) else None
    if ship["shields"] is not None:
        ship["shields"]["charge"] = _shield_bar(raw_ship["shields"])
    ship["reactor"] = _pick(_need(raw_ship, "reactor", dict), REACTOR)
    ship["destinations"] = destinations(raw_ship)
    ship["rooms"], seen = _rooms(raw_ship)
    systems = []
    for s in _need(raw_ship, "systems", list):
        item = _pick(s, SYSTEM_BAR)
        inside = {**_pick(s, SYSTEM_IN_ROOM), **_system_bars(s)}
        for key in SYSTEM_IN_ROOM:
            item[key] = inside[key] if s.get("room") in seen else None
        systems.append(item)
    ship["systems"] = systems
    armed = where.get("armed_slot") if isinstance(where, dict) else None
    ship["weapons"] = [
        dict(w, armed=None if armed is None else w["slot"] == armed)
        for w in _own_weapons(_need(raw_ship, "weapons", list))
    ]
    ship["drones"] = _own_drones(raw_ship.get("drones") or [], panel=bool(where and where.get("clicks") == "ship"))
    # the weapons' autofire button, lit or not; drawn with three weapon slots or more (WeaponControl::
    # OnRender 0x5965cd), None without it and in a state recorded before it was read
    drawn = isinstance(where, dict) and (raw_ship.get("weapon_slots") or 0) > 2
    ship["autofire_button"] = where.get("autofire") if drawn else None
    # the airlocks (between a room and space) are unknown in a state recorded before they were read
    why = blocked(raw)
    workable = why is not None and why["door"] is None
    ship["doors"], ship["airlocks"] = (_doors(raw, name, workable) for name in MOVED)
    ship["crew"] = [entry for _, entry in _own_crew(raw)]
    ship["crew_waiting"] = _waiting_crew(raw_ship, raw_enemy, where, screen is not None)
    ship["crew_between"] = _crew_between(where, screen is not None)
    # the crew screen's count of our crew and the ship's limit (eight; more opens the screen, held open until
    # one is dismissed); None in a state recorded before they were read. All three are the game's own count
    # (CrewMemberFactory), which it makes anew at the end of every loop of the world (0x636f6e) and nowhere on the
    # way of an event that takes a member (KillCrew in WorldManager::ModifyResources 0x62ff98, as its dialog is
    # made): after such an event they are one more than the roster until the next loop. Seen in 220 of 310,578
    # recorded decisions; a count below the roster in none of them, no path found, not proved impossible.
    # The game asks the same count for what it shows: the crew screen's delete button, off at one (CrewEquipBox::
    # OnRender 0x519dab); the store's crew, off and "full" (CrewStoreBox::CanHold 0x568782, MouseMove 0x56f685), and
    # the warning at an event's option (CreateChoiceBox 0x631e07); the crew screen opened by itself (0x4ff013). The
    # number itself is drawn nowhere: what shows how many there are is the boxes, which are of the list.
    for name, raw_name in (("crew_count", "counted"), ("crew_full", "full"), ("crew_over_full", "over_full")):
        ship[name] = None if screen is None else screen[raw_name]
    # the warning light says that someone is aboard, not how many or where
    ship["intruder_alert"] = _need(raw_ship, "intruders", int) > 0
    ship["boarders"] = _others(raw_ship, seen, pointed_at(raw)) if ship["rooms"] is not None else None
    ship["boarders_complete"] = None if ship["rooms"] is None else len(seen) == len(ship["rooms"])
    return ship


def _condition(system):
    if system["health"] >= system["max_health"]:
        return "ok"
    return "destroyed" if system["health"] <= 0 else "damaged"


def _enemy_weapon(weapon, bars):
    """An enemy weapon and the charge bar by its picture: `charge` the pixels lit of `max_charge`, WEAPON_PICTURE,
    the part charged times the bar rounded up (ceilf, WeaponAnimation::RenderChargeBar 0x47f040), nothing at no
    charge. The bar is drawn by a powered weapon while the sensors show the charge or the weapon is hacked
    (0x47f183-0x47f1a7: the picture's own bPowered, bShowCharge, set from the sensors before every drawing,
    CombatControl::RenderTarget 0x4f505a, and iHackLevel), and by none while `bars` is false: the ship destroyed,
    or in the animation of its jump (ShipManager::RenderChargeBars 0x4c1bf4, 0x4c1c20). `powered`: true by the
    bar, false where the sensors would show a bar and there is none, else None. All None in a state recorded
    before the picture was read."""
    out = {"slot": weapon["slot"], "name": weapon["name"], "type": weapon["type"]}
    out.update(powered=None, charge=None, max_charge=None)
    if not bars or "drawn_level" not in weapon:
        return out  # no bar by any weapon
    if weapon["drawn_powered"] and (weapon["drawn_show_charge"] or weapon["drawn_hack"] > 0):
        level = _f32(weapon["drawn_level"])
        lit = min(WEAPON_PICTURE, math.ceil(_f32(level * WEAPON_PICTURE))) if level > 0 else 0
        out.update(powered=True, charge=lit, max_charge=WEAPON_PICTURE)
    elif weapon["drawn_show_charge"]:
        out["powered"] = False
    return out


def _enemy_ship(raw, raw_ship, see_power, pointed):
    """The enemy ship as the screen shows it. see_power: the sensors show its power; pointed: the pointer can be
    put on the pictures of its crew (pointed_at)."""
    ship = _pick(raw_ship, (*SHIP_ALWAYS, "automated"))
    ship["shields"] = _pick(raw_ship["shields"], ENEMY_SHIELDS) if isinstance(raw_ship.get("shields"), dict) else None
    ship["systems"] = [
        {
            "id": s["id"],
            "name": s["name"],
            "room": s["room"],
            "condition": _condition(s),
            "ioned": s["ion_locks"] > 0,
            "hacked": s["hack"] > 0,
            "power": s["power"] if see_power else None,
            "capacity": s["capacity"] if see_power else None,
        }
        for s in _need(raw_ship, "systems", list)
    ]
    bars = raw_ship.get("jump_animation") is False and raw_ship.get("destroyed") is False
    ship["weapons"] = [_enemy_weapon(w, bars) for w in _need(raw_ship, "weapons", list)]
    # a drone is seen once it is out; what sits undeployed in the drone bay is not
    ship["drones"] = [
        {"name": d["name"], "type": d["type"]}
        for d in raw_ship.get("drones") or []
        if d.get("deployed") and not d.get("dead")
    ]
    hidden = doors_hidden(raw, "enemy")
    for name in MOVED:
        rows = raw_ship.get(name)
        ship[name] = (
            [_own_door(door, None, hidden[name]) for door in rows]
            if interior_drawn(raw, "enemy") and rows is not None and all("frame" in door for door in rows)
            else None
        )
    ship["destinations"] = destinations(raw_ship)
    ship["rooms"], seen = _rooms(raw_ship)
    ship["crew"] = _others(raw_ship, seen, pointed) if ship["rooms"] is not None else None
    # how many more are aboard is unknown unless every room is visible
    ship["crew_complete"] = None if ship["rooms"] is None else len(seen) == len(ship["rooms"])
    return ship


def map_drawn(raw):
    """The front focus window is drawn only after the jump animation."""
    return (
        _need(raw["map"], "open", bool)
        and not _need(raw, "jumping", bool)
        and (raw.get("input") or {}).get("clicks") == "map"
    )


def _chart(raw, name):
    world = raw["map"]
    if not map_drawn(raw) or world["choosing_sector"] != (name == "sectors"):
        return None
    return _locations(raw, world) if name == "locations" else _sectors(raw, world)


def _locations(raw, world):
    locations = []
    for number, place in enumerate(_need(world, "locations", list)):
        labelled = _shown(raw, LABELLED, Row(f".map.locations[{number}]"))
        item = {
            "id": place["id"],
            "x": place["x"],
            "y": place["y"],
            "links": [int(i) for i in place["links"]],
            "visited": as_shown(place["visited"], ">0"),
            "exit": place["exit"],
            "nebula": place["nebula"],
            "fleet": place["fleet"],
            "boss": place["boss"],
        }
        for key in ("store", "distress", "quest"):
            item[key] = as_shown(place.get(key), "some") if labelled else None
        locations.append(item)
    return locations


def _sectors(raw, world):
    return [
        {
            "id": s["id"],
            "level": s["level"],
            "kind": s["kind"],
            "links": [int(i) for i in s["links"]],
            "visited": s["visited"],
            # the name is readable for the sectors one can pick next; earlier ones were read on the way
            "type": s["type"] if _shown(raw, NAMED, Row(f".map.sectors[{number}]")) else None,
        }
        for number, s in enumerate(_need(world, "sectors", list))
    ]


def _map(raw):
    world = _need(raw, "map", dict)
    opened = map_drawn(raw)
    choosing = opened and _need(world, "choosing_sector", bool)
    beacons = opened and not choosing
    zone = (world.get("danger_zone") or {}) if beacons else {}
    return {
        "sector": world["sector"],
        "here": world.get("here") if beacons else None,
        "locations": _chart(raw, "locations"),
        "sectors": _chart(raw, "sectors"),
        "current_sector": world.get("current_sector") if choosing else None,
        # the Crystal sector: not one of `sectors` (current_sector None), and its next-sector button
        # picks the next sector itself (StarMap::StartSecretSector, MouseClick)
        "secret_sector": _need(world, "secret_sector", bool) if opened else None,
        # the star map standing open, and the choice of the next sector on it
        "open": opened,
        "choosing_sector": choosing,
        # the distress signal, as its button on the open star map says (signal_shown); None while the button is
        # not on the screen, and in a state recorded before it was read
        "distress_signal": world["distress_signal"] if signal_shown(raw) else None,
        "fleet": {"x": zone.get("x"), "y": zone.get("y"), "radius": world.get("danger_radius")} if beacons else None,
    }


def signal_shown(raw):
    """Whether the distress button, whose text is the signal's state, is drawn on the star map now. The open map
    draws it whenever the ship has no fuel (StarMap::OnRender 0x629cd2, StarMap::outOfFuel set from the fuel in
    every loop of the open map, 0x61c32e), during a wait too, and never on the sector choice (0x627b64: that draws
    the sectors and nothing else); the map is drawn only as the first of the open windows, and no window is while
    the ship jumps (CommandGui::RenderStatic 0x4fdeca-0x4fdf22). Not on a closed map: its key would show it, but
    StarMap::Open draws from the generator (0x614e82, 0x614ebf), so the game moves on the way. Whether the button
    can be pressed is refusal "distress_signal"'s to say. False for a state recorded before any of it was read."""
    world, where = _need(raw, "map", dict), raw.get("input")
    if "distress_signal" not in world or not isinstance(where, dict):
        return False
    if not _need(world, "open", bool) or _need(world, "choosing_sector", bool):
        return False
    if _need(raw["player"], "fuel", int) >= 1:
        return False
    return where["clicks"] == "map" and not _need(raw, "jumping", bool)


def crew_way(raw):
    """How the crew screen is on the screen now, or comes onto it by one input that the game takes now and that
    lets no game time pass:
      "open"   it is open, with the ship screens around it, and they are the window drawn and clicked. (When
               the game opens it, too many crew, they are not yet open for one loop, or for as long as a
               store's window is open, CommandGui::OnLoop 0x4fec64.)
      "tab"    the ship screens are open on another tab: a click on its tab. The click reaches them
               (input.clicks); the button takes it (TabbedWindow::MouseClick 0x585ef0: active, the pointer on it, not
               the tab shown), active as TabbedWindow::OnLoop sets it (0x58694e-0x586970): not while the
               screens are locked (bWindowLock), nor in the tutorial (bBlockClose and bTutorialMode, which the tutorial
               alone sets: 0x474623-0x47717c, 0x476cdc; a state with it is no decision's, "impossible");
      "key"    its key (CommandGui::KeyDown 0x4fd637-0x4fd69d). The key reaches the ship's handlers (input.keys);
               the crew screen is not open (0x4fd66a); dangerLocation is not set (0x4fd677) and the tutorial allows
               upgrades (0x4fd684): the two that light the ship button. An open window or star map takes the key
               ahead of it. All of that is upgrade_block, and before the key the script holds the game's own
               reading of each against it (readings.lua, crew_gate).
    None otherwise.

    What the way does besides. The key opens the ship screens on their first tab, the upgrades'
    (TabbedWindow::Open 0x585fa0), and the next loop turns them to the crew's (TabbedWindow::OnLoop 0x586930); a click
    turns from the tab shown, whose window SetTab (0x585be0) closes. The equipment's Close does nothing but that
    (Equipment::Close 0x51bd30 is FocusWindow's). The upgrade tab so closes (Upgrades::Close 0x5897c0: it applies
    what is pending and adds game event 13), and the game then writes its save: the same bytes when nothing is pending.
    "Without the game moving" rests on that, and so on no decision being taken with a purchase pending: that state
    is among the impossible ones (lua/observe.lua, upgrade_pending), a fault at every decision and
    request before anything is asked of it (frame.decidable), as the one request that makes it ends with it applied.
    Shown by playing the same runs with the key and an Escape at every decision that allows it, and with
    idle loops in their place (runs c1-u-key and c1-u-key_loops, seeds 302 to 309): 1,798 decisions, the fight records
    and the bytes of the save equal. (The star map is no such way: signal_shown.)"""
    where, windows = _need(raw, "input", dict), raw["windows"]
    front = where["clicks"] == "ship_screens" and not _need(raw, "jumping", bool)
    if "crew" in windows:
        return "open" if "ship" in windows and front else None
    if "ship" in windows:
        return "tab" if front and not _need(raw["crew_screen"], "locked", bool) else None
    return "key" if where["keys"] == "ship" and upgrade_block(raw) is None else None


def crew_rows(raw):
    """What the boxes of the crew screen hold, in their order (its empty ones are no entry), and where in the
    raw state: [(Row, entry)]. `row`: the handle, the place among those given. `crew`: the member's handle among
    ours (player.crew), None if only the manifest shows them or they wait for the clone bay. Read off the
    open screen or, closed, what opening it would put there; none while it can be seen by no input (crew_way),
    whether or not a dismissal can be made."""
    if crew_way(raw) is None:
        return []
    ours = _crew_given(_need(raw, "player", dict), raw.get("enemy"), _crew_boxes(raw.get("input")))
    own = {key: handle for handle, (_, _, key, _, _) in enumerate(ours)}
    held = [(place, box) for place, box in enumerate(_need(raw["crew_screen"], "rows", list)) if box]
    return [
        (
            Row(f".crew_screen.rows[{place}]"),
            {"row": number, **_pick(box, ("name", "species")), "crew": own.get((box["ship"], box["id"]))},
        )
        for number, (place, box) in enumerate(held)
    ]


def crew_screen(raw):
    """The crew screen as the player sees it: {"open", "locked", "rows"}, or None in a state recorded before
    it was read. "open": the screen shows it with the ship screens around it, both among the windows the bot is
    given (shown_windows): a statement of what is drawn, as that list is, so False and not None where the game
    has them open behind another window. It opens them there one and two loops after it counts too many crew,
    and no picture shows them (ten crew at the dialog of the run's start, seed 301: the pictures of those loops
    are the control's but for the crew list). None there would be given either with every window in front, which
    says less of the screen than a player has, or behind a window alone, which tells what is behind it.
    "locked": the done button off (more crew than it has room for), where the screen is shown; else False.
    rows: crew_rows; None while they cannot be seen."""
    if "crew_screen" not in raw:
        return None
    opened = {"crew", "ship"} <= set(shown_windows(raw))
    rows = [row for _, row in crew_rows(raw)] if crew_way(raw) else None
    return {"open": opened, "locked": opened and _need(raw["crew_screen"], "locked", bool), "rows": rows}


# Why the equipment screen is not to be had, by the game's word for the way there (lua/observe.lua,
# equipment_way), None where it is.
EQUIPMENT_WAY = {
    "shown": None,
    "tab": None,
    "key": None,
    "locked": "the window's tabs take no click",
    "question": "a question is open on the tab shown",
    "danger": "the equipment screen does not open in danger",
}


def equipment_block(raw):
    """Why a player does not have the equipment screen before them now and cannot bring it there by an
    input the game takes at this moment, or None when they do or can. The game's own conditions: the bot is
    given the screen's boxes while this is None, and a request on one of them asks the same.

    Where a click goes to the ship screens or to the store, the equipment is a tab of that window: the
    tab shown, or one whose button takes the click, and no question is open on the tab shown. Else it is
    opened with its key (CommandGui::KeyDown 0x4fd38c): keys go to the ship, no danger; and the pointer then
    goes to the screen, which it does not while the leave-crew question is open (a click goes to that).

    While the ship jumps neither holds, whatever window is open (the store, which the game opens on arriving):
    the game draws no window (shown_windows) and hands the pointer to none, so no tab's button takes it
    (CommandGui::OnLoop asks ShipManager::GetIsJumping at 0x4fee5e and returns before its MouseMove, 0x4ff040,
    the one caller there is beside the dialog's; seen on the game: lim-far, seed 433)."""
    where, way = _need(raw, "input", dict), _need(_need(raw, "equipment", dict), "way", str)
    if way not in EQUIPMENT_WAY:
        raise ObservationError(f"no way to the equipment screen is called {way!r}")
    if _need(raw, "jumping", bool):
        return f"input goes to {JUMPING}"  # by whichever way: which it would be is what the arrival opened
    if way in ("shown", "tab") and where["clicks"] not in ("ship_screens", "store"):
        return f"input goes to {where['clicks']}"
    if way in ("key", "danger") and (where["keys"] != "ship" or where["clicks"] != "ship"):
        return f"input goes to {where['keys'] if where['keys'] != 'ship' else where['clicks']}"
    return EQUIPMENT_WAY[way]


BOX = ("id", "kind", "slot", "holds", "name")


def _equipment(raw):
    """The boxes of the equipment screen, while a player has it or can have it (equipment_block; else None,
    as in a state recorded before it was read): the boxes the game draws (`drawn`: the slots of a system
    the ship has, the augment slots, the cargo, and while something is over capacity the box for it). Of each:
    `kind` (weapon, drone, augment, cargo, over_capacity, over_augment), its number among its kind (`slot`),
    and what it holds (`holds`: weapon, drone or augment; `name`), both None for an empty box. `id` is the
    handle."""
    if not isinstance(raw.get("equipment"), dict) or equipment_block(raw):
        return None
    return [_pick(box, BOX) for box in _need(raw["equipment"], "boxes", list) if _need(box, "drawn", bool)]


def _event(event):
    if event is None:
        return None
    options = []
    for o in _need(event, "options", list):
        item = _pick(o, ("index", "text", "enabled", "kind"))
        item["rewards"] = _pick(o["rewards"], REWARDS) if isinstance(o.get("rewards"), dict) else None
        options.append(item)
    return {"text": event.get("text"), "options": options}


def shop(raw):
    """The store at this beacon as its screen shows it, given only while a player can see it (store_hidden);
    else None, as in a state recorded before it was read. Both pages: what is not on the screen at once is
    brought there by opening the store and by its page keys. Every box but the empty ones, by its place in
    the store's list (`id`, the handle for buying): its kind (the heading of its section), its page (None:
    always shown), what it is, its price and what is left; `free`, the drone that comes with a drone
    system, which the box's tooltip names (0x56946f); of a sold-out box the screen draws neither name nor
    price (StoreBox::OnRender 0x56d91a). `available`: the game lights its button (stock left, and the ship
    can take it: a free slot or cargo box, fewer than three augmentations, room for the crew member or the
    system; for a repair, a damaged hull). Whether the scrap reaches the price is the player's to see.
    `tab` and `page`: what is shown now, None while the store is closed. `sell`: what the sell tab pays for each
    of the ship's boxes that holds something, by the box's number (the observation's `equipment`), None while
    the player cannot bring that tab up (equipment_block)."""
    store = raw.get("shop")
    if not isinstance(store, dict) or store_hidden(raw) is not None:
        return None
    is_open, items = "store" in shown_windows(raw), []
    for box in _need(store, "boxes", list):
        if box["kind"] == "empty":
            continue
        drawn = _need(box, "on_sale", bool)
        item = {"id": box["id"], "kind": box["kind"], "page": box.get("page")}
        item.update(_pick(box, STORE_ITEM) if drawn else dict.fromkeys(STORE_ITEM))
        item["left"] = box.get("left")
        item["available"] = _need(box, "lit", bool)
        items.append(item)
    tab, page = _need(store, "tab", int), _need(store, "page", int)
    return {
        "open": is_open,
        "tab": ("sell" if tab == 1 else "buy") if is_open else None,
        "page": page if is_open else None,
        "pages": _need(store, "pages", int),
        "items": items,
        "sell": _sale_prices(raw, store),
    }


def _sale_prices(raw, store):
    boxes = _equipment(raw)
    if boxes is None or "sell" not in store:
        return None
    prices = {row["id"]: row.get("price") for row in _need(store, "sell", list)}
    return [{"box": box["id"], "price": prices[box["id"]]} for box in boxes if box["holds"] is not None]


# The focus windows by where the game says a click goes (lua/frame.lua, click_goes: the first open one of
# CommandGui::focusWindows), each with what is open within it, by the names of raw["windows"]
WITHIN = {
    "choice": ("choice",),
    "menu": ("menu",),
    "options": ("options",),
    "input": ("input",),
    "gameover": ("gameover",),
    "ship_screens": ("ship", "upgrades", "crew", "equipment"),
    "store": ("store", "equipment"),
}
APART = ("leave_crew", "write_error")  # drawn over whatever is in front (0x4fdf25, 0x4fdf3f)
ARRIVING = ("choice", "store")  # in front while the ship jumps: opened by the arrival, drawn once the ship is in
JUMPING = "nowhere: the ship is jumping"  # where keys and right clicks go then (lua/frame.lua)


class Goes:
    """Where input goes (the state's "input"), for whoever decides or words a reason by it. The pointer goes to the
    first focus window that is open (lua/frame.lua, click_goes), drawn or not: while the ship jumps in, to what the
    arrival opened, which is not on the screen yet (shown_windows). No answer and no reason follows a window that is
    not drawn, so there the pointer goes where the keys go: nowhere, the ship is jumping."""

    def __init__(self, raw):
        self.raw, self.where = raw, _need(raw, "input", dict)

    def __getitem__(self, kind):
        to = self.where[kind]
        return JUMPING if kind == "clicks" and to in ARRIVING and self.raw.get("jumping") else to


def pointer(raw):
    """Where a click goes, by what is drawn (Goes)."""
    return Goes(raw)["clicks"]


def shown_windows(raw):
    """The windows of a state that the screen shows, of those the game has open. CommandGui::RenderStatic draws
    one of its focus windows, the first that is open (0x4fdeca-0x4fdf22): the one a click goes to. A window open
    behind it is not drawn, and is named to no one: neither in the observation nor in a reason.

    Of the windows open together, the records hold two pairs (413,979 states of this store): the store with its sell
    tab, both drawn, and the store behind a dialog, which the game opens itself on arriving (CommandGui::SetStore
    0x62f0dc, from WorldManager::CreateLocation) and which a picture shows nothing of. Made on the game by a tool (no
    request makes it: operations.CloseWindows), the star map in front of the store shows nothing of the store either,
    and the leave-crew question over the store shows both, of which the question alone is named. Any other pair is not
    seen: there what is not known to be drawn is not named. While the ship jumps no focus window is drawn at all
    (0x4fded8). The two the game opens itself on arriving stand open then, their flags up from the frame of the
    arrival, the ship still jumping in: the beacon's dialog, without its text yet, and the store, behind the dialog
    or alone where the dialog does not come again. Neither is on the screen until the ship is in (the film of
    lim-far, seed 433: the first arrival's dialog, and the store open alone at the end), and neither is named
    until then: a flag that is up and not drawn changes nothing of what is given (ARRIVING)."""
    front = (raw.get("input") or {}).get("clicks")
    if front is None:
        return list(raw["windows"])  # recorded before where input goes was read
    if front in ARRIVING and raw.get("jumping"):
        return [window for window in raw["windows"] if window in APART]
    shown = (*WITHIN.get(front, ()), *APART)
    return [window for window in raw["windows"] if window in shown]


# Where the pictures show the STORE button, or the place it would have, by where a click goes: with nothing open,
# under the event dialog, the open store (both tabs), the star map (the sector choice too), the ship screens, the
# menu and the leave-crew question, dimmed under most; and while the ship jumps. Of the options, the text input, the
# write-error dialog and the end of the run there is no picture.
BUTTON_SEEN = ("ship", "choice", "store", "map", "ship_screens", "menu", "leave_crew", JUMPING)


def store_button(raw):
    """Whether the screen shows the STORE button now, None where that is not known. CommandGui::RenderStatic
    draws the button while it is active and not at all while it is not (0x4fdc5e), below whatever window is in
    front; CommandGui::OnLoop makes it active where the beacon has a store and there is no danger (0x4feac3).
    Not known: in a state recorded before it was read, and where no picture shows it (BUTTON_SEEN).

    Under the arrival's dialog the button tells that there is a store here, and that is what the screen tells.
    That the store's own window stands open behind that dialog the screen does not tell (shown_windows)."""
    store = raw.get("shop")
    front = pointer(raw) if "clicks" in (raw.get("input") or {}) else None
    if not isinstance(store, dict) or front not in BUTTON_SEEN or raw["gameover"]:
        return None
    return _need(_need(store, "button", dict), "active", bool)


def store_hidden(raw):
    """Why a player can see nothing of the store at this beacon now, or None when they can: its screen is in front,
    or the STORE button takes a click now: CommandGui::LButtonDown hands a click to the first open window, drops
    it while the ship jumps, and only then gives it to the button, which takes it while it is shown. The answer
    is the same for any two states that show the same: where no button is shown, whether there is no store or
    danger is not told."""
    keys, clicks = _need(raw, "input", dict)["keys"], pointer(raw)
    if "store" in shown_windows(raw):
        return None if keys == clicks == "store" else f"input goes to {keys if keys != 'store' else clicks}"
    button = store_button(raw)
    if button is False:
        return "no STORE button is shown"
    if clicks != "ship":
        return f"clicks go to {clicks}"
    return None if button else "whether a STORE button is shown is not known"


MEDBAY, CLONEBAY, ARTILLERY, MAIN_SYSTEMS = 5, 13, 11, 7


def store_asks(raw, system):
    """What the game asks before it sells a system, or None (SystemStoreBox::Activate 0x5691d0, once the scrap
    reaches the price): a medbay with a clonebay aboard, a clonebay with a medbay; else, for a system that is
    none of piloting, sensors, doors and battery, with seven main systems aboard (ShipManager::GetSystemCount
    0x4b8120 counts those that need power), the last slot, when the Advanced Edition is on
    (Settings::GetDlcEnabled 0x5c4020) or the ship has artillery. From what the bot is shown alone: its
    systems, and the edition."""
    aboard = {one["id"]: one for one in _need(_need(raw, "player", dict), "systems", list)}
    if system == MEDBAY and CLONEBAY in aboard:
        return "confirm_buy_medbay"
    if system == CLONEBAY and MEDBAY in aboard:
        return "confirm_buy_clonebay"
    if system in SUBSYSTEMS:
        return None
    main = sum(takes_bars(one) for one in aboard.values())
    last = main == MAIN_SYSTEMS and (_need(raw, "advanced_edition", bool) or ARTILLERY in aboard)
    return "confirm_buy_last_system" if last else None


SUBSYSTEMS = (6, 7, 8, 12)  # piloting, sensors, doors, battery: a system not aboard has no flag to read


def upgrade_block(raw):
    """Why the ship button cannot be used now, or None when it can. The game's own click path
    (CommandGui::LButtonDown) hands a click to an open window first (the event dialog, the store,
    the ship screens, the menus, the star map), drops it while the ship jumps, and opens the ship
    screens only when the button is active, which CommandGui::OnLoop allows outside danger (an
    enemy ship, asteroids, a sun, a pulsar, defence guns aimed at the player, intruders, crew turned
    by mind control). The sector choice counts with the star map. FTLEnv.upgrade refuses for exactly
    this, before anything is pressed, and holds it against the game's own reading of the same
    conditions."""
    windows = shown_windows(raw)
    if windows:
        return f"a window is open: {', '.join(map(str, windows))}"
    world = _need(raw, "map", dict)
    if world.get("open") or world.get("choosing_sector"):
        return "the star map is open"
    if _need(raw, "jumping", bool):
        return "the ship is jumping"
    if not _need(raw, "upgrade_button", dict)["active"]:
        return "the ship button is greyed out (danger)"
    return None


@dataclass(frozen=True)
class Route:
    """A way a request brings a window onto the screen or takes it off, declared once: the situation
    rules of which the request must have asked one (the route's precondition) and what going this
    way may disturb besides the window (read from the binary)."""

    rules: tuple
    disturbs: str


# Every route an operation may take (frame.py, `opens=`: a script names its route, and the frame
# holds the request to the route's precondition). What the bot is told can be brought onto the
# screen is the same rule: upgrades_allowed is upgrade_block, the star map's entries of `can` are
# refusal's. No operation and no mask states a route's conditions or effects by itself.
ROUTES = {
    "ship_screens": Route(
        ("upgrade",),
        "Opening them changes nothing the collector reads. Their Close (Escape, ACCEPT, a change of tab: "
        "TabbedWindow::Close) applies what is pending on the upgrade screen (Upgrades::Close 0x5897c0) and adds "
        "game event 13 (0x5899e2); the loop that reads the event saves the run (WorldManager::OnLoop 0x636e63, "
        "PauseLoop 0x6389a6 -> PrepareAutoSave 0x635a80), and SaveGame first completes a pending arrival and "
        "confirms upgrades (CheckForNewLocation(true), ConfirmUpgrades: 0x635a78-0x635a8c). A jump sets the ship "
        "jumping with the pending location (JumpLeave 0x4b8b64) and upgrade_block refuses then; the end of a WAIT "
        "sets one with no jump (CommandGui::OnLoop 0x4ff115), where no decision is taken (frame.decidable).",
    ),
    "crew_screen": Route(
        ("dismiss",),
        "The ship screens opened on the crew screen, or turned to it: TabbedWindow::OnLoop 0x586930 opens them on "
        "their first tab and turns to it (SetTab 0x585be0), so the upgrade tab closes on the way, as ship_screens' "
        "Close does, and the save with it; nothing waits on it (no decision is taken with a purchase not yet "
        "applied). Their Close as ship_screens' too.",
    ),
    "equipment_screen": Route(
        ("equip",),
        "Its key opens the ship screens by way of their first tab, and Escape or a click on a tab closes what is "
        "shown: the upgrade screen's Close and the store's add game event 13 (Upgrades::Close 0x5897c0, Store::Close "
        "0x572460), with the save of ship_screens, and the upgrade screen is rebuilt when it is shown again "
        "(Upgrades::Open). A purchase question of the store, which Store::Close would drop, and a dismissal question "
        "refuse (equipment_block).",
    ),
    "top_window": Route(
        ("close",),
        "Escape closes one window by its own Close, in the game's order (escape_closes): the ship screens' as above; "
        "the store's drops a purchase waiting for its confirmation and, from its buy tab, adds game event 13 with the "
        "same save (Store::Close). Not while the ship jumps: Escape then goes nowhere (refusal, close).",
    ),
    "crew_warning": Route(
        ("open_leave_crew", "leave_crew"),
        "The jump key opens the warning. No closes it. Yes closes it and opens the star map (0x4fe2f7).",
    ),
    "star_map": Route(
        ("jump", "next_sector", "wait", "closed_star_map"),
        "StarMap::Open draws from the generator (0x614e82) and lays out the map's buttons; the game closes the map "
        "itself when it takes a beacon, a sector or the end of a wait.",
    ),
    "store": Route(
        ("store_open", "buy", "sell"),
        "The STORE button opens the store on its first tab, the page left as it was (TabbedWindow::Open 0x585fa0); "
        "SetTab calls the Close of the tab left, and the buy tab's adds game event 13 with the save of the ship "
        "screens above (Store::Close 0x572460).",
    ),
    "store_tab": Route(
        ("buy", "sell"),
        "A tab's button calls the Close of the tab left and the Open of the one shown (TabbedWindow::SetTab "
        "0x585be0): the buy tab's Close adds game event 13 with the save above (Store::Close 0x572460); the sell "
        "tab's (the equipment screen, 0x51bd30) does nothing, and its Open (0x51bc90) ends its own selection and "
        "shows in its boxes what the ship has.",
    ),
    "sector_choice": Route(
        ("open_sector_map",),
        "The next-sector button opens the sector choice on the open star map; nothing else changes until a sector's "
        "key is taken.",
    ),
}


# the actions `can` speaks for; the upgrade's is `upgrades_allowed`
def standing(windows, event, gameover, jumping):
    """Why game time does not pass where these stand, or None: the bridge's own reasons to end a step
    (lua/main.lua, interruption), all of them on the screen. The frame holds the two against each other at
    every boundary. (A dialog that is still opening, "choice" with no event, stands in no way; a window whose
    flag is up while the ship jumps cannot be used yet.)"""
    if event:
        return "event"
    if gameover:
        return "gameover"
    if "choice" in windows or not windows or jumping:
        return None
    return f"window:{min(windows)}"


def time_stands(raw):
    """Why game time would not pass now, or None: what would end a step at once (standing), and the star
    map open with no WAIT running (a focus window like any other: CommandGui::OnLoop 0x4fecc5 keeps the
    game paused under it, but it is none of the windows that end a step). The rule of every advance
    (ftlenv/advance.py) and of `can.advance`."""
    why = standing(raw["windows"], raw.get("event") is not None, raw["gameover"], raw["jumping"])
    if why:
        return f"game time does not pass: {why}"
    world = raw["map"]
    if (world["open"] or world["choosing_sector"]) and not world["waiting"]:
        return "game time does not pass: the star map is open"
    return None


def closed_star_map(raw):
    """open_map's own situation: the map closed, and what the jump key asks (the drive charged,
    engines and piloting working, the JUMP button active, which in a fight needs fuel; no crew of
    ours on the enemy ship: the game would ask to leave them instead; the key going to the ship)."""
    if raw["map"]["open"] or raw["map"]["choosing_sector"]:
        return "the star map is open already"
    return opening_refusal(raw)


BASE_ACTIONS = (
    *("power_up", "power_down", "aim", "move", "move_aboard", "choose", "jump", "next_sector", "wait", "close"),
    *("door", "open_all", "close_all"),
)
# the gear's: unknown (None in `can`) in a state recorded before mask version 16
GEAR = (
    *("weapon_power_on", "weapon_power_off", "drone_power_on", "drone_power_off", "hold_fire", "aim_self"),
    *("reorder_weapon", "reorder_drone", "equip"),
)
CREW_ACTIONS = ("dismiss", "lockdown", "distress_signal", "save_stations", "return_stations")
ACTIONS = BASE_ACTIONS + CREW_ACTIONS
STORE_ACTIONS = ("store_open", "buy", "sell")
# opening the star map, and game time: the three advances of 0.25 s and more, and the one frame (mask version 23)
TIME_ACTIONS = ("open_map", "advance", "advance_frame")

# Where the inputs an action makes must go for the game to take it, by the kind of input it really
# uses: its keys, the left button (also what decides the thing under the pointer), the right button; one place,
# or the several it may go to.
# refusal asks for these and no others, and the frame holds each operation's script to its entry
# here (frame.py, Request.check): a rule may not ask more of the situation than the inputs need,
# nor less. The star map's three, the closing Escape, the upgrade and the dismissal have rules of their own below.
TELEPORT = ("teleport_send_arm", "teleport_return_arm", "teleport_target")

HACKING = ("hacking_arm", "hacking_target", "hacking_pulse")
MIND = ("mind_arm", "mind_disarm", "mind_target", "mind_target_self")
AIMED_SYSTEMS = {"teleporter": TELEPORT, "hacking": HACKING, "mind": MIND}

USES = {
    "open_leave_crew": {"keys": "ship"},
    "leave_crew": {"clicks": "leave_crew"},
    "mind_arm": {"keys": "ship"},
    "mind_disarm": {"clicks": "ship", "rclicks": "disarm"},
    "mind_target": {"clicks": "ship"},
    "mind_target_self": {"clicks": "ship"},
    "hacking_arm": {"keys": "ship"},
    "hacking_pulse": {"keys": "ship"},
    "hacking_target": {"clicks": "ship"},
    "teleport_send_arm": {"keys": "ship"},
    "teleport_return_arm": {"keys": "ship"},
    "teleport_target": {"clicks": "ship"},
    "cloak": {"keys": "ship"},
    "battery": {"keys": "ship"},
    "power_up": {"keys": "ship"},
    "power_down": {"keys": "ship"},
    "aim": {"keys": "ship", "clicks": "ship"},
    "move_aboard": {"keys": "ship", "clicks": "ship", "rclicks": "ship"},
    "move": {"keys": "ship", "clicks": "ship", "rclicks": "ship"},
    "choose": {"keys": "choice"},
    "lockdown": {"keys": "ship"},
    "save_stations": {"keys": "ship"},
    "return_stations": {"keys": "ship"},
    "weapon_power_on": {"keys": "ship"},
    "drone_power_on": {"keys": "ship"},
    # a right click disarms an armed weapon on its way to the boxes: CombatControl::MouseRClick hands it on
    "weapon_power_off": {"clicks": "ship", "rclicks": ("ship", "disarm")},
    "drone_power_off": {"clicks": "ship", "rclicks": ("ship", "disarm")},
    "hold_fire": {"keys": "ship", "clicks": "ship", "rclicks": ("ship", "disarm")},
    "aim_self": {"keys": "ship", "clicks": "ship"},
    "reorder_weapon": {"clicks": "ship"},
    "reorder_drone": {"clicks": "ship"},
    "door": {"clicks": "ship"},  # the pointer on the door and the left button; so the click on nothing before it
    "open_all": {"keys": "ship"},
    "close_all": {"keys": "ship"},
}
DOORS = 8  # the doors system's id


def places(uses, kind):
    """Where an action may need a kind of input to go: the one place of its entry, or any of several."""
    return (uses[kind],) if isinstance(uses[kind], str) else tuple(uses[kind])


def misrouted(where, uses):
    """Why an input of `uses` (kind -> where the action needs it to go, or the places it may go to) would not get
    there now (`where`: the state's "input" by what is drawn, Goes), or None."""
    first = [kind for kind in ("keys", "clicks") if kind in uses]
    for kind in first:
        if where[kind] not in places(uses, kind):
            return f"keys go to {where[kind]}" if first == ["keys"] else f"input goes to {where[kind]}"
    if "rclicks" in uses and where["rclicks"] not in places(uses, "rclicks"):
        return f"right clicks go to {where['rclicks']}"
    return None


def takes_bars(system):
    """Whether a system (an entry of a ship's "systems") takes power bars at all, by the game's own
    flag (ShipSystem::bNeedsPower: `subsystem` is its absence). What the power action refuses a
    system for, and what the bot is shown as `subsystem`."""
    return not system["subsystem"]


UNWORKABLE = (
    "the ship has no doors system",
    "the doors system is not working",
    "the doors system is locked by ion",
    "the doors system is hacked",
)


def doors_block(raw):
    """Why the doors system works no door now (one of UNWORKABLE), or None: ShipManager::DoorsFunction
    (0x4ba9d0, read from the binary), which both ways of working doors ask (CrewControl::LButtonUp 0x50e172 for one
    door, ShipManager::ManipulateAllDoors 0x4b8d30 for all): the system present, ShipSystem::Functioning,
    and not ShipSystem::GetLocked (iLockCount -1 or above 0: ion; iHackEffect above 1: hacked). Every part
    is on the system bar (`functioning`, `ion_locks`, `hack`)."""
    found = [s for s in _need(_need(raw, "player", dict), "systems", list) if s["id"] == DOORS]
    if not found:
        return UNWORKABLE[0]
    doors = found[0]
    if not doors["functioning"]:
        return UNWORKABLE[1]
    if doors["ion_locks"] == -1 or doors["ion_locks"] > 0:
        return UNWORKABLE[2]
    return UNWORKABLE[3] if doors["hack"] > 1 else None


def door_refusal(raw, name, where):
    """refusal() for the door actions."""
    if _need(raw, "map", dict).get("waiting"):
        return "the star map is waiting: the ship cannot be had"
    why = doors_block(raw) or misrouted(Goes(raw), USES[name])
    if why:
        return why
    if name == "door":
        # The pointer selects no door while anything is armed (CrewControl::MouseMove 0x50ea12,
        # CombatControl::WeaponsArmed: a weapon, the teleporter, mind control, hacking). Nor while a
        # crew member is selected (0x50ea2b), but those a left click where nothing is puts down.
        return "something is armed: the pointer selects no door" if _need(where, "armed", bool) else None
    # the key of the doors system's button (DoorBox::KeyDown 0x578380 asks its own button only)
    button = "open" if name == "open_all" else "close"
    lit = _need(raw, "door_buttons", (dict, bool))
    return None if lit and lit[button] else f"the doors system's {button} button is off"


def aimed_refusal(raw, name, system):
    box = raw["special"][system]
    way = misrouted(Goes(raw), USES[name])
    if way or not box:
        return way or f"no {system} box"
    if system == "hacking" and box["launched"] != (name == "hacking_pulse"):
        return "the hacking button is for the pulse" if box["launched"] else "the hacking button is for launch"
    if name in ("mind_target", "mind_target_self"):
        side = "player" if name.endswith("_self") else "enemy"
        if not box["armed"]:
            return "mind control is not armed"
        return None if mind_rooms(raw, side) else f"no {side} room can be selected"
    if name == "mind_disarm" and not box["armed"]:
        return "mind control is not armed"
    if name.endswith("_target"):
        if not box["armed"]:
            return f"the {system} is not armed"
        enemy = raw.get("enemy")
        if not ship_view(raw, "enemy") or enemy["drawn"] != "interior" or enemy["destroyed"] or rooms_withheld(enemy):
            return "no enemy room can be selected"
    return None


def rooms_withheld(ship):
    """Whether the pointer selects no room of the other ship for its cloak. The game asks the cloak's own switch
    and then for crew of ours aboard, in the loop of the input (CombatControl::UpdateTarget 0x4f3c3e: ShipManager::
    IsCloaked, which is CloakingSystem::bTurnedOn, 0x4b6a41; 0x4f3e60: bContainsPlayerCrew; else the selected room
    is -1), and a crew order to the other ship takes the room found there. The switch is not on the screen as such.
    Two things are, and either says it:
    - the picture. ShipManager::OnRender asks the same two of a hostile ship and draws its floor or not (0x4c2567,
      0x4c220d): a hostile ship drawn without its floor is one whose rooms cannot be selected, from the very frame
      the switch goes on;
    - the ship's own flag (`cloaked`, Ship::bCloaked), which the picture's fade goes by. It is set from the switch
      at the start of the ship's next loop (ShipManager::OnLoop 0x4c81bf), one frame late either way: in the frame
      the cloak comes on it is still down (seen on the game: an aim let through and no room selected,
      sup-crash-far-a seed 804; the state once more in cand-far-simple2 seed 434), and in the frame the cloak goes off
      it is still up, the floor drawn again (6 of 93,048 recorded decisions): there the refusal stands for that
      frame, as it always did.
    A ship that is not hostile is drawn without its floor whatever its cloak (0x4c2202): of it the flag alone is
    asked."""
    if ship["cloaked"] and not ship["player_crew_aboard"]:
        return True
    return bool(ship["hostile"]) and ship.get("drawn") == "hull"


def weapon_aim_refusal(raw):
    enemy = raw.get("enemy")
    if not enemy or not enemy["hostile"] or enemy["destroyed"]:
        return "no hostile enemy ship"
    if enemy.get("drawn") != "interior" or rooms_withheld(enemy):
        return "no enemy room can be selected"
    return misrouted(Goes(raw), USES["aim"])


def warning_refusal(raw, name):
    if name == "open_leave_crew":
        if "leave_crew" in raw["windows"]:
            return "the leave-crew dialog is open"
        if raw["map"]["open"] or raw["map"]["choosing_sector"]:
            return "the star map is open"
        why = opening_refusal(raw)
        return None if why == "crew of ours is on the enemy ship" else why or "no crew of ours is on the enemy ship"
    why = misrouted(Goes(raw), USES[name])
    if why:
        return why
    buttons = _need(raw["special"], "leave_crew", (dict, bool))
    if buttons is False:
        return "no leave-crew dialog"
    return None if any(buttons.values()) else "the dialog buttons are off"


# the weapons' and the drones' requests whose inputs an armed system's cursor takes or puts down
UNDER_A_CURSOR = (
    *("aim", "aim_self", "hold_fire", "reorder_weapon", "reorder_drone"),
    *("weapon_power_on", "drone_power_on", "weapon_power_off", "drone_power_off"),
)


def special_refusal(raw, name, where):
    """The special systems' part of refusal -> (whether it decides the request `name`, why it is refused or None):
    the requests of the systems themselves and of the leave-crew question, and those of the weapons and the drones
    while a system's cursor is armed."""
    special = raw.get("special", {})
    armed = next((box for box in AIMED_SYSTEMS if special.get(box) and special[box]["armed"]), None)
    for system, requests in AIMED_SYSTEMS.items():
        if name in requests:
            if where["keys"] == "ship" and armed and armed != system:
                return True, f"the {armed} is armed"
            return True, aimed_refusal(raw, name, system)
    if where["keys"] == "ship" and armed and name in UNDER_A_CURSOR:
        return True, f"the {armed} is armed"
    if name in ("cloak", "battery"):
        return True, misrouted(Goes(raw), USES[name]) or (None if raw["special"][name] else f"no {name} box")
    if name in ("open_leave_crew", "leave_crew"):
        return True, warning_refusal(raw, name)
    return False, None


ORDER_SHIP = {"move": "player", "move_aboard": "enemy"}


def refusal(raw, name):
    """Why the action `name` (one of ACTIONS) would be refused for the situation now, or None when
    the situation lets a player make it. Only the situation counts here; what the action names (the
    system, weapon, room, crew member, beacon, sector, option) is checked against the observation's
    own lists. FTLEnv refuses with reason "situation" for exactly this, before any input, and holds
    what the game then does against it: a refused input after a None here is an environment fault.

    The parts, all things the screen shows: where a key, a left and a right mouse button go now (the
    game's own order, lua/frame.lua key_goes, click_goes and rclick_goes: an open window first,
    nothing while the ship jumps; a right click disarms an armed weapon instead of reaching the
    crew); the enemy ship, hostile and not destroyed, and whether it is cloaked with none of our
    crew aboard as the game counts it (bContainsPlayerCrew; then the game selects none of its
    rooms); the event dialog; for the star map, what the JUMP key asks (the drive charged, engines
    and piloting working, which the button's tooltips say, and the button active, which in a fight
    needs fuel) and crew of ours on the enemy ship as the jump key counts them (CountPlayerCrew,
    which leaves drones out: the game would ask to leave them instead); for the doors, the doors system
    (doors_block), its button, and for one door nothing armed. Reads only the sections the
    action needs: input and windows always; the enemy for aim; the event for choose; map, event,
    player and enemy for the star map's three; player and map for the doors."""
    where = _need(raw, "input", dict)
    keys, clicks = where["keys"], pointer(raw)
    decided, why = special_refusal(raw, name, where)
    if decided:
        return why
    if name in TIME_ACTIONS:
        return closed_star_map(raw) if name == "open_map" else time_stands(raw)
    if name == "equip":  # its keys or its clicks, by where the screen is
        return equipment_block(raw)
    if name == "aim_self" and raw["player"].get("drawn") != "interior":
        return "the ship interior is not shown"
    if name in (*GEAR, "power_up", "power_down", "lockdown", "save_stations", "return_stations"):
        return misrouted(Goes(raw), USES[name])
    if name in ORDER_SHIP:
        target = raw.get(ORDER_SHIP[name]) or {}
        return (
            misrouted(Goes(raw), USES[name])
            if target.get("drawn") == "interior" and isinstance(target.get("destinations"), list)
            else "the ship interior is not shown"
        )
    if name == "dismiss":
        return _dismissal(raw, keys, clicks)
    if name == "distress_signal":
        return _distress(raw, clicks)
    if name == "aim":
        return weapon_aim_refusal(raw)
    if name == "choose":
        if not raw.get("event"):
            return "no event dialog is shown"
        return misrouted(Goes(raw), USES[name])
    if name == "store_open":
        return "the store is open already" if "store" in shown_windows(raw) else store_hidden(raw)
    if name == "buy":
        return store_hidden(raw)
    if name == "sell":
        return store_hidden(raw) or equipment_block(raw)
    if name in ("door", "open_all", "close_all"):
        return door_refusal(raw, name, where)
    if name == "close":
        others = [window for window in shown_windows(raw) if window != "choice"]
        world = _need(raw, "map", dict)
        if not others and not _need(world, "open", bool):
            return None  # nothing to close: the request is done as it stands
        if "gameover" in others:
            return None  # nor with the run ended
        return escape_closes(raw)[1]
    return travel_refusal(raw, name, keys, clicks)


def travel_refusal(raw, name, keys, clicks):
    world = _need(raw, "map", dict)
    if not map_drawn(raw):
        return "the star map is not shown"
    travel = _travel(raw, world, keys, clicks)
    if travel:
        return travel
    choosing = _need(world, "choosing_sector", bool)
    buttons = map_buttons(raw)
    if name == "jump":
        if choosing:
            return "the sector choice is open: no beacon takes a click"
        # StarMap::GetNewLocation takes the beacon only with fuel (outOfFuel: fuel below 1)
        return None if _need(raw["player"], "fuel", int) >= 1 else "no fuel: the star map takes no jump"
    if name in ("next_sector", "open_sector_map"):
        if choosing:
            return None if name == "next_sector" else "the sector choice is already open"
        if world["secret_sector"] != (name == "next_sector"):
            return "the sector choice is not available for this request"
        return None if buttons["next_sector"] else "the next-sector button is off"
    if name == "wait":
        if choosing:
            return "the sector choice is open"
        return None if buttons["wait"] else "the WAIT button is off (fuel left)"
    raise ValueError(f"no action {name!r}")


# What Escape closes, in the order the game asks (CommandGui::KeyDown's Escape branch, 0x4fd550): the
# leave-crew dialog, the store (0x4fd6b0-0x4fd6d7), the star map, the options, the ship screens, the
# menu; with none of them open it opens the menu (0x4fd74a). No event dialog is asked about: one open
# over the store keeps the key from nothing (ChoiceBox::KeyDown, which is handed the key after that,
# does nothing with it). There alone no request gives what the game would take: the Escape would close a store
# the screen does not show (shown_windows), and a request to close what is shown, the dialog, has nothing to
# close, with a store behind it as without one.
ESCAPE_ORDER = ("leave_crew", "store", "map", "options", "ship", "menu")


# (told from the windows and player.crew_over_full, which the bot is given)
OVER_FULL = (
    "the game holds the crew screen open while it counts more crew than the ship takes: "
    "Escape closes it and the game opens it again"
)


def escape_closes(raw):
    """What an Escape given now would close of what is shown (an entry of ESCAPE_ORDER, None for nothing), and why a
    player cannot close it (None: it closes). What takes the key ahead of that branch (the write-error
    dialog, the menu's controls, the game-over screen, the ship jumping, the text input) is said by
    where keys go; the run lost, the branch does nothing (CommandGui::gameover, its first question)."""
    keys, world = _need(raw, "input", dict)["keys"], _need(raw, "map", dict)
    if keys in ("write_error", "gameover", "input", "menu") or keys.startswith("nowhere"):
        return None, f"Escape goes to {keys}"
    if _need(raw, "gameover", bool):
        return None, "the run is lost: Escape does nothing"
    # the map by bOpen alone, as CommandGui asks it (0x4fd712); the sector choice never stands without it
    # (StarMap::Close clears both, 0x614df3 and 0x614df7)
    open_now = {*shown_windows(raw), *(("map",) if _need(world, "open", bool) else ())}
    top = next((window for window in ESCAPE_ORDER if window in open_now), None)
    if top is None:
        return None, "Escape would open the menu"
    if top == "ship" and (raw.get("crew_screen") or {}).get("over_full"):
        # The game takes this Escape and undoes it by itself: CommandGui::KeyDown closes the ship screens
        # (0x4fd95e, TabbedWindow::Close), CommandGui::OnLoop opens the crew screen again (0x4ff013-0x4ff02c, as
        # long as IsCrewOverFull), and the loop after that the ship screens around it. Seen with a ninth member
        # come by an event (rv-crew-full/304-escape.json: both windows closed at tick 816, the crew
        # screen open at 817, both at 818, no member changed). Two loops on nothing is left of it: the same runs with
        # that Escape and with idle loops in its place differ in the first loop alone, in the windows and where inputs
        # go (runs c1-u-escape and c1-u-escape_loops, seeds 301 to 306: 908 decisions, the fight records and the bytes
        # of the save at each loop equal). So no close is offered: what it closes is open again at the next decision.
        # (The game's count may stand above its list, player.crew_count: nine counted and eight listed, the last box
        # empty, refuses all the same, as what opens the screen again is the count. Made by hand only: of the events'
        # texts 99 give a member and 35 take one, and none that takes is reached from one that gives by its options;
        # lists of events and events loaded by name were not followed.)
        return top, OVER_FULL
    if top == "map" and _need(world, "waiting", bool):  # StarMap::Close returns at once (0x614d70)
        return top, "the star map is waiting: its close button is off"
    return top, None


def map_buttons(raw):
    """Only buttons currently on the beacon map can be pressed."""
    if not map_drawn(raw) or raw["map"]["choosing_sector"]:
        return {"next_sector": False, "wait": False}
    shown = _need(raw["map"], "buttons", dict)
    return {name: shown[name]["active"] for name in ("next_sector", "wait")}


def _distress(raw, clicks):
    """Why the distress button on the open star map cannot be pressed."""
    world = _need(raw, "map", dict)
    if not _need(world, "open", bool):
        return "the star map is closed"
    if _need(world, "choosing_sector", bool):
        return "the sector choice is open"
    if clicks != "map":
        return f"clicks go to {clicks}"
    if not _need(world, "buttons", dict)["distress"]["active"]:
        return "the distress button is off"
    # StarMap::OnLoop relights the button, but MouseMove skips it while WAIT runs.
    if _need(world, "waiting", bool):
        return "the star map is waiting: the distress button cannot be pointed at"
    return None


def _dismissal(raw, keys, clicks):
    """refusal for a dismissal: the crew screen on the screen, or brought onto it by one input (crew_way), and
    more than one of our crew, as its delete buttons ask (CrewEquipBox::MouseClick 0x517da0: the count of
    CrewMemberFactory::GetCrewCount(false)). That count may stand one above the roster (player.crew_count): the
    game then takes its last member too, and ends the run."""
    if _need(_need(raw, "crew_screen", dict), "counted", int) <= 1:
        return "one crew member left: the crew screen deletes none"
    if crew_way(raw):
        return None
    if "crew" in raw["windows"] and "ship" not in raw["windows"]:
        return "the crew screen is opening"
    if "ship" in raw["windows"]:
        return f"clicks go to {clicks}" if clicks != "ship_screens" else "the ship screens are locked"
    return f"keys go to {keys}" if keys != "ship" else upgrade_block(raw)


def opening_refusal(raw):
    """Why the star map cannot be had now to press on it (open already, or opened by the jump key),
    or None. The map's own buttons are not asked here (refusal does that per action)."""
    return _travel(raw, _need(raw, "map", dict), _need(raw, "input", dict)["keys"], pointer(raw))


def _travel(raw, world, keys, clicks):
    """The star map's part of refusal: whether the map can be had now to press on it."""
    if raw.get("event"):
        return "an event dialog is open"
    if _need(world, "waiting", bool):
        return "the star map is waiting (its buttons are off until the wait is over)"
    if _need(world, "open", bool) or _need(world, "choosing_sector", bool):
        return None if clicks == "map" and keys == "map" else f"input goes to {clicks if clicks != 'map' else keys}"
    if keys != "ship":
        return f"keys go to {keys}"
    player, jump_key = _need(raw, "player", dict), _need(raw, "jump_key", dict)
    if player["ftl_charge"] < player["ftl_charge_max"]:
        return "the FTL drive is charging"
    if not jump_key["engines"]:
        return "the engines are not working"
    if not jump_key["pilot"]:
        return "piloting is not working"
    if not _need(raw, "ftl_button", dict)["active"]:
        return "the JUMP button is off (in a fight without fuel)"
    if raw.get("enemy") and raw["enemy"]["player_crew_count"] > 0:
        return "crew of ours is on the enemy ship"
    return None


def blocked(raw):
    """refusal for every action of ACTIONS (a full raw state), or None (unknown) for a state
    recorded before the game was asked where input goes."""
    if not isinstance(raw.get("input"), dict) or not isinstance(raw.get("jump_key"), dict):
        return None
    if "rclicks" not in raw["input"] or (raw.get("enemy") and "player_crew_count" not in raw["enemy"]):
        return None  # recorded before mask version 7
    if "enemy_ship" not in _need(raw, "map", dict):
        return None  # recorded before mask version 8
    if "armed" not in raw["input"] or "door_buttons" not in raw:
        return None  # recorded before mask version 12
    names = (*BASE_ACTIONS, "open_sector_map")
    if isinstance(raw.get("equipment"), dict):  # mask version 16
        names += GEAR
    if "crew_screen" in raw:
        names += CREW_ACTIONS
    if isinstance(raw.get("shop"), dict):
        names += STORE_ACTIONS
    names += TIME_ACTIONS
    names += tuple(name for name in ("cloak", "battery") if name in raw.get("special", {}))
    if "leave_crew" in raw.get("special", {}):
        names += ("open_leave_crew", "leave_crew")
    for system, requests in AIMED_SYSTEMS.items():
        if system in raw.get("special", {}):
            names += requests
    return {
        name: refusal(raw, name)
        for name in names
        if name not in ("move", "move_aboard") or "destinations" in raw["player"]
    }


def ship_view(raw, side):
    """The room view on the ship screen. The jump warning leaves keys routed to the ship but covers rooms."""
    ship = raw.get(side)
    return bool(ship and ship["drawn"] != "none" and raw["input"]["clicks"] == "ship")


def target_picture(raw, side):
    if ship_view(raw, side):
        return True
    warning = raw["special"].get("leave_crew")
    return bool(
        side == "enemy" and warning and warning.get("enemy_clear") and raw.get(side) and raw[side]["drawn"] != "none"
    )


def mind_rooms(raw, side):
    """Rooms the cursor highlights. Contents of dark rooms play no part."""
    mind = raw["special"]["mind"]
    ship = raw.get(side)
    if not ship_view(raw, side) or ship["drawn"] != "interior":
        return None
    if side == "enemy" and (mind["shield"] or ship["destroyed"] or rooms_withheld(ship)):
        return []
    return [r["id"] for r in ship["rooms"] if mind["dark"] or not r["blacked_out"]]


def mind_box(raw):
    box = raw["special"]["mind"]
    marker = box["room"] >= 0 and target_picture(raw, "player" if box["ship"] == 0 else "enemy")
    return {
        **_pick(box, ("armed", "lit", "fill")),
        "room": box["room"] if marker else None,
        "ship": box["ship"] if marker else None,
        "player_rooms": mind_rooms(raw, "player") if box["armed"] else None,
        "enemy_rooms": mind_rooms(raw, "enemy") if box["armed"] else None,
    }


def space_drones(raw, covered):
    drones = _need(raw["space"], "drones", list)
    if "special" not in raw:  # before version 20, even an empty roster lacks a visibility reading
        return None
    if covered:
        return None
    return [
        {"position": _point(d["position"]), "owner": d["owner"], "space": d["space"], "name": d["name"]}
        for d in drones
        if d["deployed"] and _need(d, "in_view", bool)
    ]


def hacking_box(raw, drones):
    box = raw["special"]["hacking"]
    drone = next((d for d in drones or () if d["owner"] == 0 and d["name"] == "DRONE_HACKING"), None)
    return {
        **_pick(box, ("armed", "launched", "pulse", "lit", "fill")),
        "room": box["room"] if box["room"] >= 0 and target_picture(raw, "enemy") else None,
        "drone": {"space": drone["space"], "position": _point(drone["position"]), "attached": box["drone"]["attached"]}
        if drone and box["drone"]
        else None,
    }


def _door_buttons(buttons):
    if buttons is None:
        return None
    if buttons is False:
        return {"open": False, "close": False}
    return {"open": _need(buttons, "open", bool), "close": _need(buttons, "close", bool)}


# ---- what is heard ----
# The other input of the mask is what the bridge recorded of the sounds (sounds.py); what passes is a class and a time.
# Two names are one class if they play the same sample, or if the game picks between them by a draw at one call; the
# classes are the closure of both (tests/test_sounds.py). A drawn variant is the output of the generator that decides
# hits (random32, the state `rng` records, in every run but one loaded from a save): a sequence of them would be a
# view into it that a listener has no use of.
# What the tests hold: the same samples, and the lists of the blueprints, to the game's files. The sets the code draws
# from by itself are a table in the test, read from the executable by hand at the addresses it gives: no test reads
# them there again.
# Not mirrored: whether a device opened, and whether one of the 100 channels was free (a sound asked for while all are
# taken is not played; which are taken hangs on real time; at most 26 were sounding together in 48 runs by the samples'
# lengths and simulated time).


# A sound played once: what a listener hears -> the names that play it. Where a class has several names, the comment
# says why: "sample" (the same file), "drawn" (one call draws between them).
SOUND_CLASSES = {
    # the panel. Sounds of a player's own inputs stay in, name by name: none passes the test for leaving out, which
    # is that the request's own answer tells what the sound tells. The present loop hands the bot no answer at all,
    # and the one-request loop's is done or the word of why not: "done" is said alike of a power request that sounded
    # the rise once, twice, and once with the refusal's sound (level asked for above what could be had), and a
    # refusal is said alike with the refusal's sound and without.
    "panel_up": ("powerUpSystem", "acceptUpgrades", "autofireOn"),  # sample
    "panel_down": ("powerDownSystem", "downgradeSystem", "undoUpgrades", "autofireOff"),  # sample
    "panel_refusal": ("powerUpFail",),
    "upgrade_bought": ("upgradeSystem",),
    "trade": ("buy", "sell"),  # sample
    "hull_repaired": ("repairShip",),
    # bells and warnings
    "victory_call": ("victory",),
    "jump_ready": ("jumpReady",),
    "weapon_ready": ("weaponReady",),
    "alarm": ("warning",),
    "hazard_warning": ("environWarning",),
    "flagship_warning": ("surgeWarning",),
    "crew_health_warning": ("lowCrewHealth",),
    "skill_gained": ("levelup",),
    # crew
    "death_man": ("death1", "death2"),  # drawn
    "death_woman": ("femaleDeath1", "femaleDeath2", "femaleDeath3"),  # drawn
    "death_rock": ("rockDeath",),
    "death_mantis": ("mantisDeath",),
    "death_crystal": ("crystalDeath",),
    "death_engi": ("engiDeath",),
    "death_zoltan": ("energyDeath",),
    "death_lanius": ("shrikeDeath",),
    "shot_crew": ("crewLaser1", "crewLaser2", "crewLaser3"),  # drawn
    "spit": ("mantisSpit1", "mantisSpit2", "mantisSpit3"),  # drawn
    "rock_throw": ("rockThrow1", "rockThrow2", "rockThrow3"),  # drawn
    "rock_stomp": ("rockStomp1", "rockStomp2"),  # drawn
    "rock_thud": ("rockThud1", "rockThud2", "rockThud3"),  # drawn
    "rock_hit_1": ("rockHit1",),  # asked by nothing in the game's code, as the next five
    "rock_hit_2": ("rockHit2",),
    "rock_hit_3": ("rockHit3",),
    "mantis_splat_1": ("mantisSplat1",),
    "mantis_splat_2": ("mantisSplat2",),
    "mantis_splat_3": ("mantisSplat3",),
    "lockdown": ("lockdown1", "lockdown2"),  # drawn
    "clone_arrives": ("cloneArrive",),
    "mind_control": ("mindControl",),
    "mind_control_ends": ("mindControlEnd",),
    "teleporting": ("teleport",),
    # the ships
    "door": ("doorOpen", "doorClose"),  # sample
    "shields_up": ("shieldsUp",),
    "shields_down": ("shieldsDown",),
    "engines_on": ("enginesOn",),  # asked by nothing
    "engines_off": ("enginesOff",),
    "jump_leave": ("jumpLeave",),
    "jump_arrive": ("jumpArrive",),
    "air_rush": ("airLoss", "breach"),  # sample (breach: asked by nothing)
    "hull_crack": ("hullBreach",),
    "cloaking": ("cloak",),
    "uncloaking": ("decloak",),
    "battery_starts": ("batteryStart",),
    "battery_stops": ("batteryStop",),
    "hack_lands": ("hackLand",),
    "hack_starts": ("hackStart",),
    "drone_launch": ("droneLaunch",),
    "boarder_drone_charges": ("ionBoarderCharge",),
    "shield_drone_charges": ("shieldDroneCharge",),
    "shield_drone_acts": ("shieldDroneActivate",),
    # shots
    "laser_light": ("lightLaser1", "lightLaser2", "lightLaser3"),  # drawn
    "laser_heavy": ("heavyLaser1", "heavyLaser2", "heavyLaser3"),  # drawn
    "ion_shot": ("ionShoot1", "ionShoot2", "ionShoot3"),  # drawn
    "missile": ("smallMissile1", "smallMissile2"),  # sample, drawn
    "flak_shot": ("flak",),
    "beam_a": ("beam1", "beam1_2"),  # drawn
    "beam_b": ("beam2",),
    "beam_c": ("beam3",),  # asked by nothing
    "bomb_teleport": ("bombTeleport",),
    "battery_shot_light": ("fleetFireLight",),
    "battery_shot_heavy": ("fleetFireHeavy",),
    # what they hit
    # drawn: an asteroid's hit draws between the three (42d15a), so the weapons' hits, some with the first and some
    # with the other two (one sample), are not told apart
    "hull_hit": ("hitHull1", "hitHull2", "hitHull3"),
    "shield_hit": ("hitShield1", "hitShield2", "hitShield3"),  # drawn
    "ion_hull_hit": ("ionHit1", "ionHit2", "ionHit3"),  # drawn
    "ion_shield_hit": ("ionShields1", "ionShields2", "ionShields3"),  # drawn
    "flak_hit": ("flakImpact1", "flakImpact2", "flakImpact3", "flakImpact4"),  # drawn
    "heal_bomb": ("healBomb",),
    "fire_bomb": ("fireBomb",),
    "crystal_hit": ("crystalExplosion",),
    "crystal_hit_small": ("crystalExplosion_small",),
    "shot_misses": ("miss",),
    # explosion1 and 2 are one sample, 3, 4 and the last two another; a ship's breaking up draws between 1 to 4 for
    # its bursts, and its last burst (ExplosionAnimation::Update 0x4a837f), not drawn and played far louder, is
    # explosion1: an explosion like every other (the owner, 2026-12-02: one sample, one class; the call that asks
    # and the volume are not given). Mask version 21 gave it a class of its own, told by the call.
    "explosion": ("explosion1", "explosion2", "explosion3", "explosion4", "smallExplosion", "eventDamage"),
    "system_explosion": ("sysExplosion",),
    # outside
    "lightning": ("lightning1", "lightning2", "lightning3", "lightning4"),  # drawn
    "solar_flare": ("solarFlare",),
    "pulsar_pulse": ("pulsar",),
}

# A loop: what a listener hears -> its name. A loop is full at an amount of its own (the files' `count`) and quieter
# below: the amount is not given.
# Given as it sounds, and the game mutes every loop but the distress call (NOT_MUTED) while it is paused, for whatever
# the pause is (the player's, a window's, the map's): SoundControl::OnLoop, the first of every CApp::OnLoop, hands
# PauseLoops (5d1100, 5d0630) what CommandGui::IsPaused says, by which the loop then runs PauseLoop or the simulation.
# So `loops` at a paused decision is what was sounding when the loops were muted. A start or a stop while they are muted
# is not given then; when they sound again (5d0970), what differs from what last sounded is given, as a start or a stop
# at that frame: a loop that ended while muted is off the list its channels are let sound from (5d4c5f), and stays
# silent. A start and a stop both inside one mute are never given. Not given either, though it can be heard: a loop
# started while the loops are muted sounds for at most one loop of the application, since PlaySoundMix starts its
# channel at once (5d4c9d, 667d00) and the next OnLoop(true) mutes it. That says less than is heard, never more.
SOUND_LOOPS = {
    "burning": "fire",
    "air_leak": "airLeak",
    "repairing": "repair",
    "extinguishing": "extinguish",
    "nebula_wind": "nebula",
    "crew_healing": "healing",
    "melee": "brawling",
    "distress_call": "distress",
    "clone_bay_broken": "cloneBroken",
    "hacking": "hackLoop",
    "lanius_repair": "shrikeRepair",
}
# The game starts and stops this one over and over, within a frame, while it plays on (two systems ask for it in turn):
# it has no starts and stops, and is held if it sounded at any time since the observation before.
FLICKERS = "hackLoop"

# The music, as what it is set to: the battle version of a track, the other one, or no track at all (from the
# flagship's end in its last stage to the run's end: BossShip::OnLoop, 41a371; a surge stops none). Not given: which
# track, and the fade from one to the other. The word changes at the game's request: a new list's track starts two
# seconds after it (the timer 5d045c sets), and the flagship's end fades the one that plays for 100 ms (41a360).
#
# A track can have one version, which then plays whatever is asked (StartCombat, 5cf86e): of the 18 tracks of the
# game's data `title` and `laststand` have no combat file. `title` is the menu's; `laststand`, alone in the last
# sector's list, is the only one a run can meet: the word is "quiet" there throughout. The game's own table of tracks
# stays empty where no device opened, so the bridge reads them from the text the game hands ParseSoundFile, which
# AddMusicTrack is fed from too. A list that mixes the two kinds, or names a track not read, is a failed reading.
#
# Else the battle version plays while any of four holds (WorldManager::CheckMusic, each loop but an arrival's, in which
# the music is still the one before): a hostile ship, for as long as the game holds it hostile, which outlasts its
# destruction (62f41c asks that first); a sun, a pulsar, asteroids or a battery (none
# of these where the battery fires at the enemy alone); an intruder aboard; an enemy under mind control aboard. The
# count of intruders can be true of one the screen does not show, so the music tells a player of a boarder in a room
# without sensors, and so it tells the bot. That is what a player hears, and it stays in (the owner, 2026-12-01: the
# sounds the game plays are put into the observation): it is no leak.
MUSIC = ("combat", "quiet", "none")

# Not given, and why.
SOUNDS_LEFT_OUT = {
    "achievement": "hangs on the profile (which achievements it has), not on the run",
    "unlock": "hangs on the profile (which ships it has), not on the run",
    "hoverBeep": "our own pointer coming to rest on a button",
}

CLASS_OF = {name: label for label, names in SOUND_CLASSES.items() for name in names}
CLASS_OF |= {name: label for label, name in SOUND_LOOPS.items()}


# What the game does to all of the loops that can be muted (PauseLoops; the kinds of sounds.KINDS): muted, let sound.
MUTES = ("loops muted", "loops sound")
NOT_MUTED = "distress"  # ParseSoundFile, 5d326f; the game never asks for it but to end it (614ddb, 61c36e)


def times_of_loops(records, last=None):
    """{loop of the application: its frame} of the records; last: the loop and frame of the one before them (None: none
    was). ValueError: a loop has two, or comes after a later one (the bridge gives a loop its frame where it begins, and
    counts them)."""
    times = {}
    for frame, loop, *_ in records:
        before, of = last or (loop, frame)
        if loop < before:
            raise ValueError(f"loop {loop} after loop {before}")
        if loop == before and frame != of:
            raise ValueError(f"loop {loop} is of frame {of} and of frame {frame}")
        last = loop, frame
        times[loop] = frame
    return times


class Loops:
    """The loops as the record's sounds leave them: which the game has playing, which sounded when they last could,
    whether they are muted (None: the run's first loop of the application has not said it yet), and which changed
    before that was said."""

    def __init__(self, state=None):
        """state: of another (`state`), as a record keeps it. ValueError: it is none."""
        state = state or {"held": [], "sounding": [], "muted": None, "unsure": []}
        self.playing, self.sounding, self.unsure = (set(state[key]) for key in ("held", "sounding", "unsure"))
        self.muted = state["muted"]
        self.ever = set(self.sounding)  # at any time since
        if strange := (self.playing | self.sounding | self.unsure) - set(SOUND_LOOPS.values()):
            raise ValueError(f"no loops: {sorted(strange)}")
        if not any(self.muted is known for known in (True, False, None)):
            raise ValueError(f"loops that do not fit: {state!r}")
        if self.muted is False and (self.unsure or self.sounding != self.playing):
            raise ValueError(f"loops that do not fit: {state!r}")

    def state(self):
        sets = {"held": self.playing, "sounding": self.sounding, "unsure": self.unsure}
        return {key: sorted(names) for key, names in sets.items()} | {"muted": self.muted}

    def take(self, kind, name):
        """One of the record's sounds -> [(name, what)], what is heard of it. ValueError: it does not fit."""
        if kind in MUTES:
            return self._mute(kind == MUTES[0])
        if name not in CLASS_OF and name not in SOUNDS_LEFT_OUT:
            raise ValueError(f"no class: {name!r}")
        if kind.startswith("loop") != (name in SOUND_LOOPS.values()):
            raise ValueError(f"{name!r}: {kind}")
        if not kind.startswith("loop"):
            return [(name, "played")]
        what = kind.removeprefix("loop ")
        if (what == "starts") == (name in self.playing):
            raise ValueError(f"{name} {what} and was {'' if name in self.playing else 'not '}playing")
        self.playing ^= {name}
        if self.muted is None and name != NOT_MUTED:
            self.unsure.add(name)
            return []
        if self.muted and name != NOT_MUTED:
            return []
        self.sounding ^= {name}
        self.ever |= self.sounding
        return [(name, what)]

    def _mute(self, muted):
        if muted == self.muted:
            raise ValueError(f"the loops are {'muted' if muted else 'let sound'} and were")
        self.muted = muted
        if muted:
            return []
        changed = sorted(self.playing ^ self.sounding)
        self.sounding, self.unsure = set(self.playing), set()
        self.ever |= self.sounding
        return [(name, "starts" if name in self.playing else "stops") for name in changed]

    def entries(self, records):
        """The record's sounds -> {(loop, class, what)}, what is heard of them."""
        found = set()
        for _frame, loop, _origin, _branch, kind, name, _site, _volume in records:
            for sounded, what in self.take(kind, name):
                if sounded not in SOUNDS_LEFT_OUT and sounded != FLICKERS:
                    found.add((loop, CLASS_OF[sounded], what))
        return found

    def flags(self):
        """Of each loop whether it sounds; while they are muted, whether it did when they were. None: not known."""
        flags = {}
        for label, name in SOUND_LOOPS.items():
            flags[label] = name in (self.ever if name == FLICKERS else self.sounding)
            if name in self.unsure and not flags[label]:
                flags[label] = None
        return flags


def _heard(heard):
    """What was heard since the observation before -> (`sounds`, `loops`, `music`): the sounds, each its class, its
    simulated frame (the fight record's, events.py) and what it did (played once, starts, stops); of each loop whether
    it sounds (Loops.flags); the music (None: not known yet). None of all: recorded without the sounds.

    A loop of the application is one moment, and what `sounds` holds of it follows from the set of (class, what) asked
    for in it and from nothing else: not from how often, in what order or in which part of the loop (its simulation, a
    player's input, its picture). Equal sounds of one moment are one onset to a listener, louder, and the loudness is
    not given; and there is no order in a moment. So each is given once, those of a loop in the order of their classes'
    words and then of what they did, and all with the loop's frame: the one it simulates, or the last one completed
    where it simulates none, which is the number the fight record gives what happens in it. Several entries of one
    class and frame are of several loops of the game's pause, in which the frame stands still.

    An observation falls within a loop: after its simulation and its picture, in the bridge's place before the next
    loop, where the inputs are given; those are of the loop before, which ends at the frame they stand at (vbridge.cpp,
    app_loop). Of the loop it fell in, the next one is given what it was not given (`told`), and nothing of a call equal
    to one given. That is a decision: what is given is what one mix of the audio would carry, and under our timing an
    input falls in the same loop as the sound before it, so one mix carries it once. It is a function of what the bot
    was given at the decision and of the set asked for after it; no count and no hidden value is in it. The cost: where
    a person's presses fall in separate loops they hear two, and the bot is given one (16 times in the lockstep sets of
    2026-12-01, all of inputs of the one-request bots; none in the standard and cheat sets). A signal "my own input made
    a sound" would be a matter of what the observation holds, not a reason to let this list depend on where the driver
    cut the time."""
    if heard is None:
        return None, None, None
    try:
        music = heard["music"]
        if music is not None and music not in MUSIC:
            raise ValueError(f"no word for the music: {music!r}")
        return *_given(heard, heard["told"], heard["sounds"]), music
    except (ValueError, KeyError, TypeError) as error:
        raise ObservationError(f"sounds: {error}") from error


def _given(state, told, records):
    loops, times = Loops(state), times_of_loops(records)
    heard = loops.entries(records) - {tuple(one) for one in told}
    return [{"class": label, "what": what, "frame": times[loop]} for loop, label, what in sorted(heard)], loops.flags()


# ---- what the loop that asks counts (ftlenv/runner.py, Asking): the runner's own, no part of the game ----

# What stays at the limit of a pause's requests where game time cannot pass: what answers or closes what is open
# (LEARNING.md, the limit's detail), and a dismissal under the crew screen the game holds open over a full crew,
# which Escape does not close (OVER_FULL): the one answer to it.
AT_THE_LIMIT = ("choose", "close", "leave_crew", "jump", "next_sector", "open_sector_map", "wait")
PICKS = ("aim_first", "aim_cancel")  # the two picks of a beam's aim that send the game nothing
COUNTED = ("requests", "beacon", "run")  # what is left of each: requests of this pause, frames of game time
LIMIT, PENDING = "pause_limit", "aim_pending"  # the runner's two words for a request its count leaves out


def counted_out(asking, name, passes, over_full):
    """Why the count of the loop that asks leaves the request `name` (a word of `can`; "upgrade" for
    upgrades_allowed) out now, or None. passes: whether game time can pass (`can.advance` before the count);
    over_full: whether the game holds the crew screen open over a full crew.
    PENDING while a beam's first pick stands and the request is neither its completion (an aim) nor the cancel.
    LIMIT where no request of this pause is left, but for letting game time pass (0.25 s and more: the one frame
    is a request like any other) and, where it cannot pass, AT_THE_LIMIT; and LIMIT for a first pick with one
    request left, which could not be completed."""
    if asking is None:
        return None
    if asking["aim"] is not None:
        return None if name in ("aim", "aim_cancel") else PENDING
    left = asking["requests"]
    if left is None or left > (1 if name == "aim_first" else 0) or name == "advance":
        return None
    stays = name in AT_THE_LIMIT or (name == "dismiss" and over_full)
    return None if stays and not passes else LIMIT


def left_out(raw, asking, name):
    """counted_out, of a state: one rule for what the bot is told (mask) and for what the runner refuses before
    the frame is asked (runner.Asking)."""
    over_full = bool((raw.get("crew_screen") or {}).get("over_full"))
    return counted_out(asking, name, time_stands(raw) is None, over_full)


def _counted(raw, asking, can):
    """`can` as the bot is given it: the situation's words (None: not known), each false where the loop's count
    leaves the request out, and the two picks' own: a first pick where an aim can be made, a cancel where one
    stands. Both None where the loop holds no picks (asking None)."""
    if can is None:
        return None
    if asking is None:
        return {**can, **dict.fromkeys(PICKS)}
    passes, over_full = can["advance"], bool((raw.get("crew_screen") or {}).get("over_full"))
    counted = {name: said and counted_out(asking, name, passes, over_full) is None for name, said in can.items()}
    first = bool(can["aim"]) and counted_out(asking, "aim_first", passes, over_full) is None
    return {**counted, "aim_first": first, "aim_cancel": asking["aim"] is not None}


def mask(raw, heard=None, asking=None):
    """raw, what was heard (sounds.Hearing.heard; None: a state recorded without it) and what the loop that asks
    counts (runner.Asking.told; None: it counts nothing) -> what a player could see and hear, and that count (a
    new structure; none is modified or shared)."""
    if raw.get("errors"):
        raise ObservationError("collector errors: " + "; ".join(map(str, raw["errors"])))
    if not raw.get("started") or "player" not in raw:
        return {"version": VERSION, "started": False}
    player = _need(raw, "player", dict)
    sensors = _need(player, "sensors", list)
    if len(sensors) != 4 or not all(isinstance(v, bool) for v in sensors):
        raise ObservationError(f"sensor capabilities malformed: {sensors!r}")
    # ShipManager::DoSensorsProvide(1..4): effective sensor power > 0, > 1, > 3, > 2.
    # 1 own interior, 2 enemy interior, 3 enemy power use (needs manned level 3), 4 enemy weapon charge
    capability = {
        "own_interior": sensors[0],
        "enemy_interior": sensors[1],
        "enemy_power": sensors[2],
        "enemy_weapon_charge": sensors[3],
    }
    enemy = raw.get("enemy")
    space = _need(raw, "space", dict)
    projectiles = []
    for p in _need(space, "projectiles", list):
        if p.get("dead"):
            continue
        # where it is and what it looks like; not where the engine has decided it will land
        projectiles.append(
            {"position": _point(p["position"]), "owner": p["owner"], "space": p["space"], "type": p["type"]}
        )
    windows = shown_windows(raw)  # the leave-crew question is drawn over whatever is in front (APART)
    covered = raw.get("input", {}).get("keys") != "ship" or "leave_crew" in windows
    drones = space_drones(raw, covered)
    played, loops, music = _heard(heard)
    return {
        "version": VERSION,
        "started": True,
        "time": round(raw["sim_time"] if "sim_time" in raw else raw["sim_frames"] / 60, 2),  # game seconds
        "gameover": raw["gameover"],
        "victory": raw["victory"],
        "windows": [str(window) for window in windows],
        "difficulty": raw.get("difficulty"),
        # the ship button can be pressed now (upgrade_block): not in danger, no window or star map
        # open, not jumping
        "upgrades_allowed": (upgrade_block(raw) is None and counted_out(asking, "upgrade", True, False) is None)
        if isinstance(raw.get("upgrade_button"), dict)
        else None,
        # the doors system's open-all and close-all buttons, lit or not as last drawn (both off: no doors
        # system); None in a state recorded before they were read
        **{
            name: _pick(raw["special"][name], ("lit", "on", "fill"))
            if raw.get("special", {}).get(name) and raw["input"]["keys"] == "ship"
            else None
            for name in ("cloak", "battery")
        },
        "mind": mind_box(raw) if raw.get("special", {}).get("mind") and raw["input"]["keys"] == "ship" else None,
        "hacking": hacking_box(raw, drones)
        if raw.get("special", {}).get("hacking") and raw["input"]["keys"] == "ship"
        else None,
        "teleporter": _pick(raw["special"]["teleporter"], ("armed", "send", "recall", "cooldown"))
        | {
            "room": raw["special"]["teleporter"]["room"]
            if raw["special"]["teleporter"]["room"] >= 0 and target_picture(raw, "enemy")
            else None,
            "mode": raw["special"]["teleporter"]["mode"]
            if raw["special"]["teleporter"]["room"] >= 0 and target_picture(raw, "enemy")
            else None,
        }
        if raw.get("special", {}).get("teleporter") and raw["input"]["keys"] == "ship"
        else None,
        "leave_crew": _pick(raw["special"]["leave_crew"], ("yes", "no"))
        if raw.get("special", {}).get("leave_crew") and raw["input"]["clicks"] == "leave_crew"
        else None,
        "door_buttons": _door_buttons(raw.get("door_buttons")),
        # for each action of ACTIONS, whether the situation lets a player make it now (blocked)
        "can": _counted(
            raw,
            asking,
            None
            if (why := blocked(raw)) is None
            else {
                name: why[name] is None if name in why else None
                for name in (
                    *ACTIONS,
                    *GEAR,
                    *STORE_ACTIONS,
                    "cloak",
                    "battery",
                    *TELEPORT,
                    *HACKING,
                    *MIND,
                    "leave_crew",
                    "open_leave_crew",
                    *TIME_ACTIONS,
                    "open_sector_map",
                )
            },
        ),
        "crew_screen": crew_screen(raw),
        # the message by the crew list while it is drawn (the stations' keys answer with one): None when there
        # is none, and in a state recorded before it was read
        "crew_message": raw.get("crew_message"),
        "sensors": capability,
        "player": _own_ship(raw),
        "enemy": _enemy_ship(raw, enemy, capability["enemy_power"], pointed_at(raw)) if enemy else None,
        "hazards": _pick(space, HAZARDS),
        "warnings": _pick(space["warnings"], WARNING_FIELDS) if "warnings" in space and not covered else None,
        "projectiles": projectiles,
        "space_drones": drones,
        "map": _map(raw),
        "event": _event(raw.get("event")),
        "equipment": _equipment(raw),
        "shop": shop(raw),
        "store_button": store_button(raw),
        # the player sets it, and sees it set, in the hangar before the run; the same for the whole run
        "advanced_edition": raw.get("advanced_edition"),
        "sounds": played,
        "loops": loops,
        "music": music,
        # the runner's own count, not the game's: what is left of the requests of this pause and of the frames of
        # game time at this beacon and in this run (None: the loop that asks has no such limit, or counts nothing),
        # and the first pick of a beam's aim that stands (the weapon's slot and the first room)
        "limits": None if asking is None else {name: asking[name] for name in COUNTED},
        "aim_pending": None
        if asking is None or asking["aim"] is None
        else {"slot": asking["aim"][0], "room": asking["aim"][1]},
    }


def digest(observation):
    """A short fingerprint of an observation. The runner records it at every decision ("seen"), so
    that the behaviour gate notices a change in what the bot is given even when the raw state and
    the actions stay the same."""
    text = json.dumps(observation, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]
