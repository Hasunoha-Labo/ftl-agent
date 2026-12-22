"""The requests that can be asked now: from the observation a bot is given, and from nothing else.

listed(observation) -> [Candidate(act, request)]. `request` is a request as the frame executes it (frame.make), its
targets named by the observation's own handles. `act` is the name the learning side numbers it by (learn/layout.py,
`acts`): the request's type, or where one type goes two ways (power, weapon_power, drone_power, all_doors, move)
the word `can` has for each way.

Nothing but the observation can reach the list. This module imports nothing: no state, no environment, no rule of
the frame's is in reach of it (tests/test_candidates.py holds the file to that), and what it is handed must be an
observation, with the mask's own entries and no other (observed): a raw state, which has other entries, is refused.
What it needs of the game's rules is written out below from the observation's fields, and each is held against the
frame's own rule by a test.

Which requests: those the situation lets a player make (`can`, `upgrades_allowed`) of the things the observation
lists, less what the frame would refuse before any input for what the request names (a sold-out item, an empty box,
a weapon without power, an aim for a weapon part-way through its volley). A request the game may decline after its
input stays (an order to a full room, a power key with no bar free). Left out beside those, all told from fields the
observation gives:

- what is done as it stands, with no input: a close with nothing open, a weapon or drone asked into the state it is
  in, every door asked into the setting they all have, a thing put where it is, mind control armed again;
- a bar the system does not have (down at none, up at its capacity), and what the scrap does not reach (an item of
  the store, an upgrade): the game's answer is on the screen before the input.

The forms a request takes here:

- power: one bar a request, `level` the bars it has (power, bonus and battery: operations.Power.bars) one up or down;
- aim, aim_self: autofire on and off are two candidates; a beam's is every pair of two rooms, and where the loop
  that asks holds a first pick (`can.aim_first` not None; owner, 2026-12-01: a beam's aim is two picks) it is two
  requests: `aim_first` with the weapon and its first room, which sends the game nothing and which the loop holds
  (runner.Asking; the observation's `aim_pending`), then the aim itself with the second room. While a first pick
  stands, the list is its completions and `aim_cancel`;
- reorder_weapon, reorder_drone: each pair of places once (a swap is the same both ways);
- door, airlock: the toggle (no `open`);
- buy: `confirm` true where the game will ask (asks), and no `confirm` where it will not;
- jump, next_sector, wait: `arrive` false (the one-at-a-time loop lets game time pass by an advance alone);
- leave_crew: both answers, each while its button is on.

The order is the canonical one: ORDER's, and within an act the order of the observation's own lists. Same
observation, same list.

What the loop that asks counts (the observation's `limits`: the requests left of this pause, the game time left
at this beacon and in this run) is in no rule here: where the count leaves a request out, the mask gives its word of
`can` as false (visible.left_out), and the list follows `can` as everywhere else. So at the limit of a pause the list
is what the plan leaves: letting game time pass, or, where it cannot pass, what answers or closes what is open.
"""

from typing import NamedTuple

VERSION = 24  # the mask's (visible.VERSION): another version's observation is not read
# every entry of an observation (visible.mask): what is handed in has these and no other
ENTRIES = frozenset(
    (
        *("version", "started", "time", "gameover", "victory", "windows", "difficulty", "upgrades_allowed"),
        *("cloak", "battery", "mind", "hacking", "teleporter", "leave_crew", "door_buttons", "can"),
        *(
            "crew_screen",
            "crew_message",
            "sensors",
            "player",
            "enemy",
            "hazards",
            "warnings",
            "projectiles",
            "space_drones",
        ),
        *("map", "event", "equipment", "shop", "store_button", "advanced_edition", "sounds", "loops", "music"),
        *("limits", "aim_pending"),
    )
)
NOT_STARTED = frozenset(("version", "started"))

# The acts in their order: the learning side's numbering (learn/layout.py, schema), written out.
ORDER = (
    *("power_up", "power_down", "aim", "move", "move_aboard", "choose", "jump", "next_sector", "wait", "close"),
    *("door", "open_all", "close_all"),
    *("dismiss", "lockdown", "distress_signal", "save_stations", "return_stations"),
    *("weapon_power_on", "weapon_power_off", "drone_power_on", "drone_power_off", "hold_fire", "aim_self"),
    *("reorder_weapon", "reorder_drone", "equip"),
    *("store_open", "buy", "sell"),
    *("airlock", "upgrade", "upgrade_reactor", "open_map"),
    *("advance_frame", "advance_short", "advance_medium", "advance_event"),
    *("cloak", "battery"),
    *("teleport_send_arm", "teleport_return_arm", "teleport_target"),
    *("hacking_arm", "hacking_target", "hacking_pulse"),
    *("mind_arm", "mind_disarm", "mind_target", "mind_target_self"),
    *("open_leave_crew", "leave_crew"),
    *("aim_first", "aim_cancel"),
    "open_sector_map",
)
PICKS = ("aim_first", "aim_cancel")  # the runner's own: they send the game nothing, and are no operation of the frame
# an act whose request is of another type than its name
TYPES = {
    "power_up": "power",
    "power_down": "power",
    "move_aboard": "move",
    "close": "close_windows",
    "open_all": "all_doors",
    "close_all": "all_doors",
    "weapon_power_on": "weapon_power",
    "weapon_power_off": "weapon_power",
    "drone_power_on": "drone_power",
    "drone_power_off": "drone_power",
}
# Every operation of the frame is enumerated, or is named here with the reason it is not
# (tests/test_candidates.py: a new operation that is in neither fails).
NOT_ENUMERATED = {}
ADVANCES = ("advance_frame", "advance_short", "advance_medium", "advance_event")  # game time and nothing else

CREW_KEYS = 8  # the crew keys reach the first eight boxes (operations.CREW_KEYS)
WEAPONS, DRONES = 3, 4  # the systems of the weapons and of the drones
MEDBAY, CLONEBAY, ARTILLERY, MAIN_SYSTEMS = 5, 13, 11, 7  # (visible.store_asks)
SUBSYSTEMS = (6, 7, 8, 12)
CARGO = ("cargo", "over_capacity")
ARMAMENT = ("weapon", "drone")
ON_PLAYER, ON_ENEMY = 0, 1  # a crew member's `ship`


class NotAnObservation(TypeError):
    """What was handed in is not what the mask gives a bot."""


class Candidate(NamedTuple):
    act: str  # an entry of ORDER
    request: dict  # as the frame executes it


def observed(observation):
    """Whether the run has started, of what is an observation; anything else is refused: a raw state, a part of
    one, an observation with an entry more or less, or of another version of the mask."""
    if not isinstance(observation, dict):
        raise NotAnObservation(f"an observation is a dict, not a {type(observation).__name__}")
    if observation.get("version") != VERSION:
        raise NotAnObservation(f"an observation of the mask's version {VERSION}, not {observation.get('version')!r}")
    entries = frozenset(observation)
    if entries == NOT_STARTED and observation["started"] is False:
        return False
    if entries != ENTRIES or observation["started"] is not True:
        odd = sorted(str(name) for name in entries ^ ENTRIES)
        raise NotAnObservation(f"not the entries of an observation: {odd}")
    return True


# ---- what the observation says, in the frame's words ----


def bars(system):
    """The bars a system has, as the game counts them."""
    return system["power"] + system["bonus_power"] + system["battery_power"]


def locked(system):
    """Whether a right click takes no power of what the system powers (ion, or hacked)."""
    return system["ion_locks"] == -1 or system["ion_locks"] > 0 or system["hack"] > 1


def takes(source, target):
    """Whether a box takes what another holds (operations.takes)."""
    thing, there, kind = source["holds"], target["holds"], target["kind"]
    if kind in CARGO:
        return source["kind"] in CARGO or (thing in ARMAMENT and there in (None, thing))
    if kind in ("augment", "over_augment") and thing == "augment":
        return there is None or "over_augment" in (source["kind"], kind)
    return thing == kind


def asks(observation, system):
    """Whether the game asks before it sells this system, once the scrap reaches its price (visible.store_asks)."""
    aboard = {one["id"]: one for one in observation["player"]["systems"]}
    if (system == MEDBAY and CLONEBAY in aboard) or (system == CLONEBAY and MEDBAY in aboard):
        return True
    if system in SUBSYSTEMS:
        return False
    if sum(not one["subsystem"] for one in aboard.values()) != MAIN_SYSTEMS:
        return False
    if ARTILLERY in aboard:
        return True
    edition = observation["advanced_edition"]
    if not isinstance(edition, bool):
        raise NotAnObservation("the observation does not say whether the Advanced Edition is on")
    return edition


def rooms(ship):
    return [room["id"] for room in ship["rooms"] or ()] if ship else []


def system_of(player, number):
    return next((system for system in player["systems"] if system["id"] == number), None)


def armed_weapons(player):
    """The weapons whose key arms them: with power, and not hacked."""
    return [weapon for weapon in player["weapons"] if weapon["powered"] and not weapon["hack"] > 1]


def in_volley(weapon):
    """Whether the weapon is part-way through a volley, when the game takes no aim for it: it holds targets, and
    fewer than a volley takes (its shots; of one that charges in levels its charge level, 1 at least)."""
    takes = weapon["shots"] if weapon["charge_levels"] <= 1 else max(1, weapon["charge_level"])
    return 0 < weapon["targets"] < takes


def aimed_weapons(player):
    """The weapons that take an aim: those whose key arms them, less one part-way through its volley."""
    return [weapon for weapon in armed_weapons(player) if not in_volley(weapon)]


# ---- the requests of each act, in the order of the observation's lists ----


def _power_up(o):
    for system in o["player"]["systems"]:
        if not system["subsystem"] and bars(system) < system["capacity"]:
            yield {"type": "power", "system": system["id"], "level": bars(system) + 1}


def _power_down(o):
    for system in o["player"]["systems"]:
        if not system["subsystem"] and bars(system) > 0:
            yield {"type": "power", "system": system["id"], "level": bars(system) - 1}


def _aim(o):
    """Every aim; where the loop holds first picks, no beam's until one stands, and then that one's alone."""
    enemy = o["enemy"]
    if not enemy or not enemy["hostile"] or enemy["destroyed"]:
        return
    there = rooms(enemy)
    held, picks = o["aim_pending"], o["can"]["aim_first"] is not None
    for weapon in aimed_weapons(o["player"]):
        slot, beam = weapon["slot"], weapon["type"] == "BEAM"
        if held is not None and not (beam and slot == held["slot"]):
            continue
        if beam and picks and held is None:
            continue
        for room in there if held is None else [room for room in there if room == held["room"]]:
            for to_room in [other for other in there if other != room] if beam else [None]:
                second = {} if to_room is None else {"to_room": to_room}
                for autofire in (False, True):
                    yield {"type": "aim", "slot": slot, "room": room, "autofire": autofire, **second}


def _aim_first(o):
    """A beam's first room, where a second one is there to complete it."""
    enemy = o["enemy"]
    if not enemy or not enemy["hostile"] or enemy["destroyed"] or len(rooms(enemy)) < 2:
        return
    for weapon in aimed_weapons(o["player"]):
        if weapon["type"] == "BEAM":
            for room in rooms(enemy):
                yield {"type": "aim_first", "slot": weapon["slot"], "room": room}


def _move_on(ship, name):
    def requests(o):
        there = rooms(o[name])
        for member in o["player"]["crew"]:
            box = member["box"]
            if member["ship"] == ship and member["controllable"] and box is not None and box <= CREW_KEYS:
                for room in there:
                    yield {"type": "move", "crew": member["id"], "room": room}

    return requests


def _choose(o):
    for option in (o["event"] or {}).get("options") or ():
        if option["enabled"]:
            yield {"type": "choose", "choice": option["index"]}


def _jump(o):
    world = o["map"]
    here = next((place for place in world["locations"] or () if place["id"] == world["here"]), None)
    for beacon in here["links"] if here else ():
        yield {"type": "jump", "beacon": beacon, "arrive": False}


def _next_sector(o):
    world = o["map"]
    if world["secret_sector"]:
        yield {"type": "next_sector", "arrive": False}
        return
    current = next((sector for sector in world["sectors"] or () if sector["id"] == world["current_sector"]), None)
    for sector in (current["links"] if current else ())[:2]:  # the game has keys for two
        yield {"type": "next_sector", "sector": sector, "arrive": False}


def _wait(_o):
    yield {"type": "wait", "arrive": False}


def _close(o):
    others = [window for window in o["windows"] if window != "choice"]
    if "gameover" not in others and (others or o["map"]["open"]):
        yield {"type": "close_windows"}


def _doors(kind, rows):
    def requests(o):
        for door in o["player"][rows]:
            if door["setting"] is not None:
                yield {"type": kind, kind: door["place"]}

    return requests


def _all_doors(to):
    def requests(o):
        player = o["player"]
        if not all(door["setting"] is to for door in (*player["doors"], *player["airlocks"])):
            yield {"type": "all_doors", "open": to}

    return requests


def _dismiss(o):
    for row in (o["crew_screen"] or {}).get("rows") or ():
        yield {"type": "dismiss", "row": row["row"]}


def _lockdown(o):
    for member in o["player"]["crew"]:
        box, ability = member["box"], member["ability"]
        if member["mind_controlled"] or box is None or box > CREW_KEYS:
            continue
        if isinstance(ability, dict) and ability["ready"]:
            yield {"type": "lockdown", "crew": member["id"]}


def _plain(kind):
    def requests(_o):
        yield {"type": kind}

    return requests


def _slot_power(of, system, on):
    def requests(o):
        player = o["player"]
        if not on and locked(system_of(player, system) or {"ion_locks": -1}):
            return
        for item in player[f"{of}s"]:
            if item["powered"] is not on:
                yield {"type": f"{of}_power", "slot": item["slot"], "on": on}

    return requests


def _hold_fire(o):
    for weapon in armed_weapons(o["player"]):
        yield {"type": "hold_fire", "slot": weapon["slot"]}


def _aim_self(o):
    player = o["player"]
    for weapon in aimed_weapons(player):
        if weapon["type"] == "BOMB":
            for room in rooms(player):
                for autofire in (False, True):
                    yield {"type": "aim_self", "slot": weapon["slot"], "room": room, "autofire": autofire}


def _reorder(of):
    def requests(o):
        slots = [item["slot"] for item in o["player"][f"{of}s"]]
        for place, slot in enumerate(slots):
            for to in slots[place + 1 :]:
                yield {"type": f"reorder_{of}", "slot": slot, "to": to}

    return requests


def _equip(o):
    boxes = o["equipment"] or ()
    for source in boxes:
        if source["holds"] is None:
            continue
        for target in boxes:
            if target["id"] != source["id"] and takes(source, target):
                yield {"type": "equip", "source": source["id"], "target": target["id"]}


def _buy(o):
    scrap = o["player"]["scrap"]
    for item in (o["shop"] or {}).get("items") or ():
        left, price = item["left"], item["price"]
        if (left is not None and left < 1) or not item["available"] or price is None or price > scrap:
            continue
        confirm = {"confirm": True} if item["kind"] == "system" and asks(o, item["system"]) else {}
        yield {"type": "buy", "item": item["id"], **confirm}


def _sell(o):
    for held in (o["shop"] or {}).get("sell") or ():
        if held["price"] is not None:
            yield {"type": "sell", "box": held["box"]}


def _upgrade(o):
    player = o["player"]
    for system in player["systems"]:
        price = system["upgrade_cost"]
        if price is not None and price <= player["scrap"]:
            yield {"type": "upgrade", "system": system["id"]}


def _upgrade_reactor(o):
    price = o["player"]["reactor"]["upgrade_cost"]
    if price is not None and price <= o["player"]["scrap"]:
        yield {"type": "upgrade_reactor"}


def _mind_arm(o):
    if not (o["mind"] or {}).get("armed"):
        yield {"type": "mind_arm"}


def _mind_target(kind, rows):
    def requests(o):
        for room in (o["mind"] or {}).get(rows) or ():
            yield {"type": kind, "room": room}

    return requests


def _enemy_room(kind):
    def requests(o):
        for room in rooms(o["enemy"]):
            yield {"type": kind, "room": room}

    return requests


def _leave_crew(o):
    buttons = o["leave_crew"] or {}
    for leave, button in ((True, "yes"), (False, "no")):
        if buttons.get(button):
            yield {"type": "leave_crew", "leave": leave}


def _said(name):
    return lambda o: o["can"][name] is True


# act -> (whether the situation lets a player make it, its requests)
RULES = {
    **{name: (_said(name), None) for name in ORDER},
    "power_up": (_said("power_up"), _power_up),
    "power_down": (_said("power_down"), _power_down),
    "aim": (_said("aim"), _aim),
    "move": (_said("move"), _move_on(ON_PLAYER, "player")),
    "move_aboard": (_said("move_aboard"), _move_on(ON_ENEMY, "enemy")),
    "choose": (_said("choose"), _choose),
    "jump": (_said("jump"), _jump),
    "next_sector": (_said("next_sector"), _next_sector),
    "wait": (_said("wait"), _wait),
    "close": (_said("close"), _close),
    "door": (_said("door"), _doors("door", "doors")),
    "airlock": (_said("door"), _doors("airlock", "airlocks")),
    "open_all": (_said("open_all"), _all_doors(True)),
    "close_all": (_said("close_all"), _all_doors(False)),
    "dismiss": (_said("dismiss"), _dismiss),
    "lockdown": (_said("lockdown"), _lockdown),
    "weapon_power_on": (_said("weapon_power_on"), _slot_power("weapon", WEAPONS, True)),
    "weapon_power_off": (_said("weapon_power_off"), _slot_power("weapon", WEAPONS, False)),
    "drone_power_on": (_said("drone_power_on"), _slot_power("drone", DRONES, True)),
    "drone_power_off": (_said("drone_power_off"), _slot_power("drone", DRONES, False)),
    "hold_fire": (_said("hold_fire"), _hold_fire),
    "aim_self": (_said("aim_self"), _aim_self),
    "reorder_weapon": (_said("reorder_weapon"), _reorder("weapon")),
    "reorder_drone": (_said("reorder_drone"), _reorder("drone")),
    "equip": (_said("equip"), _equip),
    "buy": (_said("buy"), _buy),
    "sell": (_said("sell"), _sell),
    "upgrade": (lambda o: o["upgrades_allowed"] is True, _upgrade),
    "upgrade_reactor": (lambda o: o["upgrades_allowed"] is True, _upgrade_reactor),
    "advance_frame": (_said("advance_frame"), None),
    **{name: (_said("advance"), None) for name in ADVANCES if name != "advance_frame"},
    "aim_first": (_said("aim_first"), _aim_first),
    "teleport_target": (_said("teleport_target"), _enemy_room("teleport_target")),
    "hacking_target": (_said("hacking_target"), _enemy_room("hacking_target")),
    "mind_arm": (_said("mind_arm"), _mind_arm),
    "mind_target": (_said("mind_target"), _mind_target("mind_target", "enemy_rooms")),
    "mind_target_self": (_said("mind_target_self"), _mind_target("mind_target_self", "player_rooms")),
    "leave_crew": (_said("leave_crew"), _leave_crew),
}
RULES = {name: (allowed, requests or _plain(TYPES.get(name, name))) for name, (allowed, requests) in RULES.items()}


def listed(observation):
    """Every request that can be asked now, in the canonical order: [Candidate]. None before the run has started.
    An observation that does not say what the situation lets a player do (`can` None: recorded before the mask
    gave it) is refused, as anything is that is no observation."""
    if not observed(observation):
        return []
    if not isinstance(observation["can"], dict):
        raise NotAnObservation("the observation does not say what can be asked now (can)")
    found = []
    for act in ORDER:
        allowed, requests = RULES[act]
        if allowed(observation):
            found.extend(Candidate(act, request) for request in requests(observation))
    return found


def candidates(observation):
    """listed, the requests alone: what a bot is handed to pick from."""
    return [candidate.request for candidate in listed(observation)]
