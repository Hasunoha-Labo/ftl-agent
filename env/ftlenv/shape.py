"""The form of a state as the bridge gives it: the fields the environment's own code reads, their types,
every place in a list within that list, and every number that says which thing one is said of one thing
alone (what a handle names is never looked up by anything two things can share). Asked once, where a
reply's state is received (frame.parts and frame.unlike: FTLEnv._take, and the states a decline is proved
by); that the state is of what was asked for (asked); and the form of the answer to a script, what each of
its steps must have answered included (answer_fault: frame.py, Request.script).

A state that is not of this form is a failed reading, whoever would have read the field; and nothing
that reads a state later has to ask again. What may be left out is marked so: the collector leaves a
field out where there is nothing to say (lua/observe.lua), and never writes a null for it. A null is a
number the collector could not write (lua/json.lua: not a number, or without end), so no field is one.

This says what a state may look like, not what is in it: a value that the game cannot have and that has
the right form passes here, and is held where it matters (visible.py, frame.py).
"""

import itertools
import re

BOOL, INT, NUMBER, TEXT = "true or false", "a whole number", "a number", "text"
DRAWN = "a way our ship is drawn"
STUN = "a drawn stun state or false"
DESTINATIONS = "a list of destination images or false"
MARK = "text or false"  # which thing it is, false for none
FITS = {
    BOOL: lambda value: value is True or value is False,
    INT: lambda value: type(value) is int,
    NUMBER: lambda value: type(value) in (int, float),
    TEXT: lambda value: isinstance(value, str),
    DRAWN: lambda value: value in ("interior", "hull", "jump", "explosion", "none"),
    STUN: lambda value: value is False or value in ("none", "stunned"),
    DESTINATIONS: lambda value: value is False or isinstance(value, list),
    MARK: lambda value: value is False or isinstance(value, str),
}


def _of(kind, names):
    return dict.fromkeys(names.split(), kind)


# The sections a state can be asked for (lua/observe.lua), each with the fields it brings.
SECTIONS = {
    "player": ("player", "upgrade_button", "equipment"),
    "enemy": ("enemy",),
    "space": ("space",),
    "map": ("map", "ftl_button"),
    "event": ("event",),
    "shop": ("shop",),
}


# A form: a kind above; {field: form}, a field ending in "?" being one that may be left out; [form], a
# list. Fields besides those named are the collector's own business.
POINT = {"x": NUMBER, "y": NUMBER}
SYSTEM = {
    **_of(INT, "id room power capacity effective_power bonus_power battery_power health max_health ion_locks hack"),
    **_of(INT, "manned power_cap power_loss max_power max_level upgrade_cost? upgrade_pending?"),
    **_of(NUMBER, "repair_progress damage_progress"),
    **_of(BOOL, "on_fire breached occupied functioning subsystem"),
    "name": TEXT,
}
ROOM = {
    **_of(INT, "id fires breaches system?"),
    **_of(NUMBER, "x y w h oxygen? drawn_oxygen"),
    "blacked_out": BOOL,
}
ABILITY = {"ready": BOOL, "charge": NUMBER, "need": NUMBER}
CREW = {
    **_of(INT, "id number owner on_ship room attacked_door?"),
    **_of(NUMBER, "x y health max_health"),
    **_of(BOOL, "dead controllable drone mind_controlled repairing fighting manning"),
    **_of(TEXT, "name species"),
    "stun": STUN,
    "skills": [INT],
    "ability?": ABILITY,
}
WEAPON = {
    **_of(INT, "slot power targets target_ship charge_level boost_level hack shots missiles damage shield_piercing"),
    **_of(INT, "ion system_damage crew_damage fire_chance breach_chance stun length"),
    **_of(INT, "last_targets charge_levels bonus_power"),
    **_of(NUMBER, "charge max_charge cooldown_modifier"),
    **_of(BOOL, "powered autofire fire_when_ready"),
    # its picture's own word of what the bar by it is drawn from (visible._enemy_weapon)
    **_of(BOOL, "drawn_powered drawn_show_charge"),
    "drawn_level": NUMBER,
    "drawn_hack": INT,
    **_of(TEXT, "name type"),
}
DRONE = {
    **_of(INT, "slot type power bonus_power"),
    **_of(BOOL, "powered deployed dead"),
    "destroyed_timer": NUMBER,
    "name": TEXT,
}
DOOR = {
    **_of(INT, "place id room1 room2 level hacked frame frames"),
    **_of(NUMBER, "x y"),
    **_of(BOOL, "open forced_open locked_down fake_open hit vertical"),
}
OWN_DOOR = {  # with its picture
    **DOOR,
    "anim": {**_of(NUMBER, "at ends"), **_of(BOOL, "running reverse done")},
}
SHIP = {
    **_of(INT, "hull max_hull fuel missiles drone_parts scrap intruders player_crew_count"),
    **_of(INT, "weapon_slots drone_slots"),
    **_of(NUMBER, "ftl_charge ftl_charge_max evasion oxygen"),
    **_of(BOOL, "jumping jump_animation destroyed hostile automated cloaked player_crew_aboard"),
    "name": TEXT,
    "systems": [SYSTEM],
    "rooms": [ROOM],
    "crew": [CREW],
    "destinations": DESTINATIONS,
    "drawn": DRAWN,
    "weapons": [WEAPON],
    "drones": [DRONE],
    "doors": [DOOR],
    "airlocks": [DOOR],
    "shields?": {**_of(INT, "layers max_layers super super_max"), **_of(NUMBER, "charge charge_time")},
    "sensors": [BOOL],
}
PLAYER = {
    **SHIP,
    "doors": [OWN_DOOR],
    "airlocks": [OWN_DOOR],
    "reactor": _of(INT, "used installed max available battery battery_max upgrade_cost? upgrade_pending?"),
    "power_marks": {
        "boxes": [{"system": INT, "key_pressed": NUMBER, "warning": BOOL}],
        "failed_powerup": BOOL,
        **_of(INT, "weapons_battery? drones_battery?"),
    },
}
BUTTON = {"active": BOOL}
EQUIPMENT = {
    "way": TEXT,
    "boxes": [{**_of(INT, "id slot"), **_of(TEXT, "kind holds? name?"), "drawn": BOOL}],
}
LOCATION = {
    **_of(INT, "id visited environment?"),
    **_of(NUMBER, "x y"),
    **_of(BOOL, "known exit nebula fleet boss store? distress?"),
    **_of(TEXT, "quest? event_name?"),
    "links": [INT],
}
MAP = {
    **_of(INT, "sector here? hover? current_sector? current_sector_level?"),
    **_of(BOOL, "choosing_sector waiting distress_signal open revealed boss_level enemy_ship secret_sector"),
    "danger_zone": POINT,
    "danger_radius": NUMBER,
    "locations": [LOCATION],
    "sectors": [{**_of(INT, "id level kind"), "visited": BOOL, "type": TEXT, "links": [INT]}],
    "buttons?": {"next_sector": BUTTON, "wait": BUTTON, "distress": BUTTON},
    "ftl_button": BUTTON,
}
EVENT = {
    "text": TEXT,
    "options": [
        {
            **_of(INT, "index kind"),
            "text": TEXT,
            "enabled": BOOL,
            "rewards": {
                **_of(INT, "scrap fuel missiles drones crew hull"),
                **_of(TEXT, "weapon? drone? augment?"),
            },
        }
    ],
}
SHOP = {
    "here": BOOL,
    "button": BUTTON,
    **_of(INT, "tab? page? pages?"),  # where there is a store
    "boxes": [
        {
            **_of(INT, "id price page? left? system?"),
            **_of(BOOL, "on_sale lit"),
            **_of(TEXT, "kind name? free?"),
        }
    ],
    "sell?": [_of(INT, "id price?")],  # where there is a store, too
}
SPACE = {
    "warnings?": {**_of(BOOL, "sun? pulsar? pds? surge?"), "ftl?": TEXT},
    **_of(BOOL, "nebula storm sun_level pulsar_level pds asteroids"),
    "projectiles": [{"position": POINT, **_of(INT, "owner space type"), "dead": BOOL}],
    "drones": [{"position": POINT, **_of(INT, "owner space"), "name": TEXT, "deployed": BOOL, "in_view": BOOL}],
}
STORE_NAMED = ("weapon", "drone", "augment", "crew", "system")  # a box with a name, on one of the pages
STORE_COUNTED = ("fuel", "missiles", "drone_parts")
STORE_REPAIRS = ("repair", "repair_all")
STORE_KINDS = (*STORE_NAMED, *STORE_COUNTED, *STORE_REPAIRS, "empty")
STORE_FIELDS = {  # a field of a box -> the kinds that have it
    "name": STORE_NAMED,
    "page": (*STORE_NAMED, "empty"),
    "system": ("system",),
    "left": (*STORE_NAMED, *STORE_COUNTED, "empty"),
}
DRONE_SYSTEM = 4  # a drone system comes with a drone
MEMBER = {"ship": INT, "id": INT}
# One of ours in neither ship's crew list: `ship` is NOWHERE, and `away` says which of these it is (lua/crew.lua).
# "dead" is in no state a decision is taken on: a dismissal's click makes it (CrewMember::Kill 0x483677) and the next
# loop lists the boxes anew without it (CrewControl::OnLoop 0x50ca6a); only the states between two inputs have it.
AWAY = ("clone_bay", "between_ships", "dead")
LOST = {**MEMBER, "away": TEXT}
# the same in its crew box, with what the box shows
LOST_BOX = {**LOST, **_of(TEXT, "name species"), **_of(NUMBER, "health max_health"), "ability?": ABILITY}
ROW = {**MEMBER, "name": TEXT, "species": TEXT}  # of the crew screen
LOST_ROW = {**LOST, "name": TEXT, "species": TEXT}
PLAYED = {  # a state with a run under way, whatever sections it was asked for
    "sim_time": NUMBER,
    **_of(INT, "tick ship_updates sim_frames difficulty last_arrival?"),
    **_of(BOOL, "gameover victory jumping advanced_edition"),
    "gameover_text?": TEXT,
    "windows": [TEXT],
    "input": {
        **_of(TEXT, "keys clicks rclicks"),
        "armed_slot": INT,
        "autofire": BOOL,
        "armed": BOOL,
        "selected_crew": [{**MEMBER, "away?": TEXT}],
    },
    "special": {},
    "crew_message?": TEXT,
    "crew_screen": {**_of(BOOL, "locked full over_full"), **_of(INT, "counted listed")},  # and rows (_places)
    "jump_key": _of(BOOL, "engines pilot"),
    "player?": PLAYER,
    "enemy?": SHIP,
    "space?": SPACE,
    "map?": MAP,
    "ftl_button?": BUTTON,
    "upgrade_button?": BUTTON,
    "equipment?": EQUIPMENT,
    "event?": EVENT,
    "shop?": SHOP,
}
EVERY = tuple(name for name in PLAYED if not name.endswith("?"))  # what each of them has
# in every state not asked for in part
WHOLE = ("player", "space", "map", "ftl_button", "upgrade_button", "equipment", "shop")
# Lists in which a thing's own number is its place.
NUMBERED = {
    "rooms": "id",
    "crew": "id",
    "weapons": "slot",
    "drones": "slot",
    "doors": "place",
    "airlocks": "place",
    "locations": "id",
    "sectors": "id",
    "options": "index",
    "boxes": "id",
    "sell": "id",
}
ASIDE = {
    **_of(BOOL, "arrival dialog?"),
    "impossible": [TEXT],
    "weapons?": [INT],
}
CONTAINERS = {
    **_of(TEXT, "dialog player gear crew map"),
    **_of(MARK, "enemy store"),
}


def _unlike(value, form, path):
    """Where a value is not of a form, or None."""
    if isinstance(form, str):
        return None if FITS[form](value) else f"{path} is {value!r:.40}, not {form}"
    if isinstance(form, list):
        if not isinstance(value, list):
            return f"{path} is {value!r:.40}, not a list"
        return next(filter(None, (_unlike(item, form[0], f"{path}[{n}]") for n, item in enumerate(value))), None)
    if not isinstance(value, dict):
        return f"{path} is {value!r:.40}, not an object"
    for name, inner in form.items():
        field = name.removesuffix("?")
        if field not in value:
            if field == name:
                return f"{path}.{field} is missing"
            continue
        found = _unlike(value[field], inner, f"{path}.{field}")
        if found:
            return found
    return None


def _outside(value, count, path, least=0):
    """Whether a place is not one of a list of `count` (`least` -1: or none, written -1)."""
    return None if least <= value < count else f"{path} is {value}, of a list of {count}"


def _twice(numbers, path):
    """Whether a number that says which thing one is says it of two."""
    double = sorted({number for number in numbers if numbers.count(number) > 1})
    return f"{path} names two things {double[0]}" if double else None


def _numbers(owner, path):
    """Where a thing's own number is not its place in its list."""
    for name, field in NUMBERED.items():
        for place, item in enumerate(owner.get(name, ())):
            if item[field] != place:
                yield f"{path}.{name}[{place}].{field} is {item[field]}, not its place"


def _special_boxes(boxes):
    if boxes.get("leave_crew") is not False:
        yield _unlike(boxes.get("leave_crew"), _of(BOOL, "yes no"), ".special.leave_crew")
    if boxes.get("mind") is not False:
        yield _unlike(
            boxes.get("mind"), {**_of(INT, "armed room ship fill"), **_of(BOOL, "lit dark shield")}, ".special.mind"
        )
    hack = boxes.get("hacking")
    if hack is not False:
        yield _unlike(hack, {**_of(INT, "armed room fill"), **_of(BOOL, "launched lit pulse")}, ".special.hacking")
        if isinstance(hack, dict) and hack.get("drone") is not False:
            yield _unlike(
                hack.get("drone"), {"space": INT, "attached": BOOL, "position": POINT}, ".special.hacking.drone"
            )
    if boxes.get("teleporter") is not False:
        yield _unlike(
            boxes.get("teleporter"),
            {**_of(BOOL, "send recall"), **_of(INT, "armed room mode cooldown")},
            ".special.teleporter",
        )
    for name in ("cloak", "battery"):
        if boxes.get(name) is not False:
            yield _unlike(boxes.get(name), {"lit": BOOL, "on": BOOL, "fill": INT}, f".special.{name}")


NOWHERE = -1  # the `ship` of one of ours in neither ship's crew list


def _lost(member):
    return isinstance(member, dict) and member.get("ship") == NOWHERE


def _crew_places(raw, crews):
    rows = raw["crew_screen"].get("rows")
    if not isinstance(rows, list):
        yield f".crew_screen.rows is {rows!r:.40}, not a list"
        return
    for place, row in enumerate(rows):
        if row is not False:  # an empty row
            yield _unlike(row, LOST_ROW if _lost(row) else ROW, f".crew_screen.rows[{place}]")
    if "player" in raw and not raw.get("partial"):  # every list the members are of is in the state
        where = raw["input"]
        boxes = where.get("crew_boxes")
        if not isinstance(boxes, list):
            yield f".input.crew_boxes is {boxes!r:.40}, not a list"
            return
        named = {
            ".input.crew_boxes": (boxes, LOST_BOX),
            ".input.selected_crew": (where["selected_crew"], LOST),
            ".crew_screen.rows": (rows, LOST_ROW),
        }
        for name, (members, lost) in named.items():
            for place, member in enumerate(members):
                path = f"{name}[{place}]"
                if member is False and name != ".input.selected_crew":  # a box with no one, an empty row
                    continue
                if _lost(member):
                    yield _unlike(member, lost, path) or (
                        (member["away"] not in AWAY and f"{path}.away is {member['away']!r}, none of {AWAY}")
                        or (member["id"] < 0 and f"{path}.id is negative")
                    )
                    continue
                yield _unlike(member, MEMBER, path) or (
                    _outside(member["ship"], 2, f"{path}.ship")
                    or _outside(member["id"], crews[member["ship"]], path)
                    or ("away" in member and f"{path}.away is {member['away']!r} of one in a ship's list")
                )
        yield _outside(where["armed_slot"], len(raw["player"]["weapons"]), ".input.armed_slot", least=-1)


def _shop(shop):
    """Where a store is not said to be there, and what is in it, in one way."""
    yield from _numbers(shop, ".shop")
    for name in ("tab", "page", "pages", "sell"):
        if (name in shop) != shop["here"]:
            yield f".shop.{name} is {'missing' if shop['here'] else 'told'}, and here is {shop['here']}"
    if not shop["here"] and shop["boxes"]:
        yield ".shop has boxes, and there is none here"
    if not shop["here"] and shop["button"]["active"]:  # (CommandGui::OnLoop 0x4feac3: no store, no button)
        yield ".shop.button is active, and there is no store here"
    for place, box in enumerate(shop["boxes"]):
        kind, at = box["kind"], f".shop.boxes[{place}]"
        if kind not in STORE_KINDS:
            yield f"{at}.kind is {kind!r}"
            continue
        for name, kinds in STORE_FIELDS.items():
            if (name in box) != (kind in kinds):
                yield f"{at}.{name} is {'missing' if kind in kinds else 'told'}, of a {kind}"
        drones = box.get("system") == DRONE_SYSTEM
        if ("free" in box) != drones:
            yield f"{at}.free is {'missing' if drones else 'told'}"
        if box["on_sale"] != (kind != "empty" and box.get("left", 1) > 0):
            yield f"{at}.on_sale is {box['on_sale']}"
        if box["lit"] and not box["on_sale"]:
            yield f"{at}.lit is true of what is not on sale"


def _destination_tiles(ship, name):
    for index, mark in enumerate(ship["destinations"] or ()):
        path = f".{name}.destinations[{index}]"
        fault = _unlike(mark, _of(INT, "room x y"), path)
        if fault:
            yield fault
            continue
        room = mark["room"]
        if fault := _outside(room, len(ship["rooms"]), f"{path}.room"):
            yield fault
            continue
        bounds = ship["rooms"][room]
        dx, dy = mark["x"] - bounds["x"], mark["y"] - bounds["y"]
        if not (0 <= dx < bounds["w"] and 0 <= dy < bounds["h"] and dx % 35 == dy % 35 == 17):
            yield f"{path} is not the centre of a tile of room {room}"


def order_picture_fault(picture, rooms):
    """The interior picture from the state immediately before the crew click."""
    if (
        not isinstance(picture, dict)
        or picture.get("drawn") != "interior"
        or not isinstance(picture.get("destinations"), list)
    ):
        return "the crew click carries no interior destination picture"
    return next(_destination_tiles({**picture, "rooms": rooms}, "order_picture"), None)


def _places(raw):
    """Where a place in a list is outside that list (of the lists the state holds)."""
    crews, ships = {}, {0: "player", 1: "enemy"}
    for number, name in ships.items():
        ship = raw.get(name)
        if ship is None:
            crews[number] = 0
            continue
        crews[number] = len(ship["crew"])
        if (ship["drawn"] == "interior") != isinstance(ship["destinations"], list):
            yield f".{name}.destinations disagrees with how its interior was drawn"
        yield from _destination_tiles(ship, name)
        yield from _numbers(ship, f".{name}")
        for place, system in enumerate(ship["systems"]):
            yield _outside(system["room"], len(ship["rooms"]), f".{name}.systems[{place}].room")
        if number == 0:  # handles are given of ours alone (the flagship has several artillery systems)
            yield _twice([system["id"] for system in ship["systems"]], ".player.systems")
        yield _twice([member["number"] for member in ship["crew"]], f".{name}.crew")
        for place, member in enumerate(ship["crew"]):
            # -1: on no ship. A member killed and not yet taken off the list (CrewMemberFactory's loop, the
            # recorded states of e4-fixture-remove) and, living, one in transit (CheckForTeleport 0x48380c).
            yield _outside(member["on_ship"], 2, f".{name}.crew[{place}].on_ship", least=-1)
        if len(ship["sensors"]) != 4:  # ShipManager::DoSensorsProvide(1..4)
            yield f".{name}.sensors has {len(ship['sensors'])} entries, not 4"
    yield from _crew_places(raw, crews)
    if "equipment" in raw:
        yield from _numbers(raw["equipment"], ".equipment")
        for place, box in enumerate(raw["equipment"]["boxes"]):
            if ("holds" in box) != ("name" in box):
                yield f".equipment.boxes[{place}] has one of holds and name"
    yield from _special_boxes(raw["special"])
    if raw.get("door_buttons") is not False:  # a ship with no doors system has none
        yield _unlike(raw.get("door_buttons"), _of(BOOL, "open close"), ".door_buttons")
    if "event" in raw:
        yield from _numbers(raw["event"], ".event")
    if "shop" in raw:
        yield from _shop(raw["shop"])
        # (its key opens it where there is one, CommandGui::KeyDown 0x4fd87b; an arrival with one, SetStore 0x62f0dc)
        if not raw["shop"]["here"] and "store" in raw["windows"]:
            yield ".windows has a store open, and .shop says that there is no store here"
    if "map" in raw:
        world = raw["map"]
        yield from _numbers(world, ".map")
        for name, inside in (("here", "locations"), ("hover", "locations"), ("current_sector", "sectors")):
            if name in world:
                yield _outside(world[name], len(world[inside]), f".map.{name}")
        for inside in ("locations", "sectors"):
            for place, item in enumerate(world[inside]):
                for link in item["links"]:
                    yield _outside(link, len(world[inside]), f".map.{inside}[{place}].links")


def _beside(raw, aside):
    """Where what was told beside a state is not of its form."""
    yield _unlike(aside, {**ASIDE, "containers": CONTAINERS}, ".aside")
    enemy = aside["containers"]["enemy"]
    for name, there in (("enemy", enemy is not False), ("event", aside.get("dialog", "event" in raw))):
        if name in raw and not there:
            yield f".{name} is in the state, and beside it is told that there is none"
        if name not in raw and there and not raw.get("partial"):
            yield f".{name} is missing, and beside the state is told that there is one"
    if "player" in raw:
        told, count = aside.get("weapons"), len(raw["player"]["weapons"])
        if told is None or len(told) != count:
            yield f".aside.weapons is {told!r:.40} beside {count} in the state"
        else:
            yield _twice(told, ".aside.weapons")


def fault(raw, aside):
    """What is not of the form of a state the bridge gives (`aside`: what it told beside it), or None."""
    if not FITS[BOOL](raw.get("started")):
        return ".started is no word on whether a run is under way"
    if not raw["started"]:
        return None  # the game at its menu: nothing else is read
    if "errors" in raw:  # (the collector writes it only to say what it could not read)
        return f".errors is {raw['errors']!r:.80}"
    if "partial" in raw and raw["partial"] is not True:
        return f".partial is {raw['partial']!r:.40}, not true"
    found = _unlike(raw, PLAYED, "")
    if found is None and not raw.get("partial"):
        found = next((f".{name} is missing" for name in WHOLE if name not in raw), None)
    if found is None and "player" in raw:
        found = next((f".{name} is missing" for name in ("upgrade_button", "equipment") if name not in raw), None)
    if found is None:
        found = next(filter(None, _places(raw)), None)
    if found is None:
        found = next(filter(None, _beside(raw, aside)), None)
    return found


def asked(raw, aside, sections, playing):
    """How a state of the right form is not the one asked for, or None. sections: None for the whole state,
    which is then one; else those asked for, and a state read in part is of them and no others (a script's
    answer may be the whole state it had at hand). playing: a run is under way."""
    if not raw["started"]:
        return ".started is false in a run" if playing else None
    if not raw.get("partial"):
        return None
    if sections is None:
        return ".partial: the whole state was asked for"
    aside_tells = {"enemy": aside["containers"]["enemy"] is not False, "event": aside.get("dialog", "event" in raw)}
    for section, names in SECTIONS.items():
        there = section in sections and aside_tells.get(section, True)
        for name in names:
            if (name in raw) != there:
                return f".{name} is {'missing' if there else 'in the state'}, of a state of {', '.join(sections)}"
    return None


READING = {"step": INT}
TURNED = [{"step": INT, "paths": [TEXT]}]
ANSWER = {
    **_of(INT, "steps loops states ended?"),
    "readings": [READING],
    "turned?": TURNED,
    "stop?": {"step": INT, "why": TEXT},
    "declined?": {"step": INT, "before": {}, "after?": {}, "turned": TURNED},
}
ENDS = ("stop", "declined", "ended")
GIVEN = ("key", "click", "press", "release", "point", "park")  # every step that gives the game anything


def shows(value, want):
    """Whether a reading shows `want`, as the game's side asks it (lua/frame.lua, shows)."""
    if isinstance(want, dict):
        return isinstance(value, dict) and all(name in value and shows(value[name], want[name]) for name in want)
    if isinstance(want, list):
        return isinstance(value, list) and len(value) == len(want) and all(map(shows, value, want))
    return isinstance(value, bool) == isinstance(want, bool) and value == want


def turned_over(path, turns):
    """Whether one of `turns` names the place (lua/frame.lua, turned_over; "[*]": any place of a list)."""
    return any(re.fullmatch(re.escape(turn).replace(r"\[\*\]", r"\[\d+\]"), path) for turn in turns)


def reads(step):
    """Whether a step that was completed has answered a reading."""
    return step["do"] in ("read", "point") or "watch" in step


def away(steps):
    """Whether the pointer is on a thing after these steps."""
    return next((step["do"] == "point" for step in reversed(steps) if step["do"] in ("point", "park")), False)


def answer_fault(answer, steps):
    """What is not of the form of the bridge's answer to a script of `steps` (lua/frame.lua, M.advance), or
    None. What ended the script is one thing; every step it speaks of is one of the script that can have
    said so; every step completed that reads has answered once, in order, and what it was to show."""
    found = _unlike(answer, ANSWER, "answer")
    if found:
        return found
    count = len(steps)
    if not 0 <= answer["steps"] <= count:
        return f"answer.steps is {answer['steps']}, of a script of {count}"
    if answer["loops"] < 0 or answer["states"] < 0:
        return f"answer.loops is {answer['loops']}, answer.states {answer['states']}"
    ends = [name for name in ENDS if name in answer]
    if len(ends) > 1:
        return f"answer says it ended in more than one way: {', '.join(ends)}"
    spoken = [("readings", item["step"]) for item in answer["readings"]]
    spoken += [(name, answer[name]["step"]) for name in ("stop", "declined") if name in answer]
    spoken += [("declined.turned", item["step"]) for item in answer.get("declined", {}).get("turned", ())]
    spoken += [("ended", answer["ended"])] if "ended" in answer else []
    found = next(
        (f"answer.{name}: no step {step} in a script of {count}" for name, step in spoken if not 1 <= step <= count),
        None,
    )
    if not ends and steps and steps[-1].get("picture"):
        given = [i for i, step in enumerate(steps, 1) if step["do"] in GIVEN]
        turned = answer.get("turned", [])
        if [item["step"] for item in turned] != given:
            return f"answer.turned: missing or unexpected input, expected steps {given}"
        for item in turned:
            if any(not turned_over(path, steps[item["step"] - 1]["turns"]) for path in item["paths"]):
                return f"answer.turned: step {item['step']} turned over an undeclared field"
    return found or next(filter(None, _as_run(answer, steps)), None)


def _as_run(answer, steps):
    """Where an answer is not one a script of `steps` can have had."""
    done, told = answer["steps"], [item["step"] for item in answer["readings"]]
    if "stop" in answer:  # a fault, whatever else it says: what it says of its steps is of the steps run
        last = answer["stop"]["step"]
        if done != last - 1:
            yield f"answer.steps is {done}, and the script stopped at step {last}"
        if any(a >= b for a, b in itertools.pairwise(told)):
            yield f"answer.readings are of the steps {told}: not each once, in order"
        if any(step > last or not reads(steps[step - 1]) for step in told):
            yield f"answer.readings are of the steps {told}: not each one that reads, up to the stop"
        return
    last = done
    if "declined" in answer:
        last = answer["declined"]["step"]
        if "watch" not in steps[last - 1]:
            yield f"answer.declined: the step {last} watches nothing"
            return
        if done != last - 1:
            yield f"answer.steps is {done}, and step {last} was declined"
        yield from _turned(answer["declined"], steps)
    elif "ended" in answer:
        if answer["ended"] != done or not steps[done - 1].get("ends"):
            yield f"answer.ended: the script cannot have ended at step {answer['ended']}, with {done} completed"
    elif done != len(steps):
        yield f"answer.steps is {done} of {len(steps)}, and nothing says what ended the script"
    expected = [number for number, step in enumerate(steps[:last], 1) if reads(step)]
    if told != expected:
        yield f"answer.readings are of the steps {told}, not of {expected}"
        return
    for item in answer["readings"]:
        number, step = item["step"], steps[item["step"] - 1]
        if "value" not in item:
            yield f"answer.readings: step {number} read nothing"
            return
        value = item["value"]
        if "want" in step and not shows(value, step["want"]):
            yield f"answer.readings: step {number} does not show what it was to show"
        if step.get("ends") and (value is True) != (answer.get("ended") == number):
            yield f"answer.readings: step {number} read {value!r:.40}, and the script ended elsewhere"
        if "watch" in step:
            if not isinstance(value, dict) or set(value) != {"before", "after"}:
                yield f"answer.readings: step {number} does not say what it watched before and after"
                return
            same = shows(value["before"], value["after"]) and shows(value["after"], value["before"])
            stands = "asked" in step and shows(value["after"], step["asked"])
            if (same and not stands) != ("declined" in answer and number == last):
                what = "shows what was asked for in" if stands else "left" if same else "moved"
                yield f"answer.readings: step {number} {what} what it watched"


def _turned(declined, steps):
    """Where what a declined script says its inputs turned over is not what they can have."""
    at = declined["step"]
    on = away(steps[: at - 1])
    given = [number for number, step in enumerate(steps[:at], 1) if step["do"] in GIVEN]
    if on:  # the pointer went back by the script's own parking
        given.append(next((n for n, step in enumerate(steps, 1) if n > at and step["do"] == "park"), 0))
    if (on or "shown" in steps[at - 1]) != ("after" in declined):
        yield f"answer.declined: the state after the input is {'told' if 'after' in declined else 'missing'}"
    if [item["step"] for item in declined["turned"]] != given:
        yield f"answer.declined.turned is of {[item['step'] for item in declined['turned']]}, not of {given}"
        return
    for item in declined["turned"]:
        for path in item["paths"]:
            step = steps[item["step"] - 1]
            if not turned_over(path, step.get("marks", step["turns"]) if item["step"] == at else step["turns"]):
                yield f"answer.declined.turned: step {item['step']} turns no {path} over"
