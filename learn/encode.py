"""Reference writer for one visible decision. No collector or execution context is accepted."""

from collections import Counter
from copy import copy, deepcopy
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from functools import cache

import numpy as np
from ftlenv import advance, frame, operations, shape, visible  # noqa: F401 - register request declarations

from learn import layout
from learn.priors import ENUMS, FrozenBundle

VERSION = 24
GLOBAL = layout.GLOBAL
GATES = (
    *visible.ACTIONS,
    *visible.TIME_ACTIONS,
    *visible.PICKS,
    *visible.GEAR,
    *visible.STORE_ACTIONS,
    "cloak",
    "battery",
    *visible.TELEPORT,
    *visible.HACKING,
    *visible.MIND,
    "leave_crew",
    "open_leave_crew",
    "open_sector_map",
)
WINDOWS = tuple(dict.fromkeys((*visible.APART, *(w for group in visible.WITHIN.values() for w in group))))
ACTS = (
    *(act for act in layout.schema().acts if act != "open_sector_map"),
    "aim_autofire",
    "aim_self_autofire",
    "beam_end",
    "beam_end_autofire",
    "buy_confirm",
    "leave_crew_yes",
    "leave_crew_no",
    "buy_decline",
    "door_open",
    "door_close",
    "airlock_open",
    "airlock_close",
    "open_sector_map",
)


class EncodeFault(ValueError):
    def __init__(self, path, message, version=VERSION):
        self.path, self.version = path, version
        super().__init__(f"v{version} {path}: {message}")


def keys(obj, expected, path):
    if not isinstance(obj, dict):
        raise EncodeFault(path, "expected an object")
    if obj.keys() != set(expected):
        raise EncodeFault(path, f"unexpected or missing keys {set(obj) ^ set(expected)}")


def number(value, path):
    if type(value) not in (float, int) or abs(value) > float(np.finfo(np.float32).max):
        raise EncodeFault(path, "expected a finite float32 number")
    stored = np.float32(value)
    if not np.isfinite(stored) or (type(value) is int and int(stored) != value):
        raise EncodeFault(path, "not representable in float32")
    return value


def integer(value, path):
    if type(value) is not int:
        raise EncodeFault(path, "expected integer")
    return number(value, path)


def boolean(value, path):
    if type(value) is not bool:
        raise EncodeFault(path, "expected boolean")
    return int(value)


def enum(value, choices, path):
    if not isinstance(value, str) or value not in choices:
        raise EncodeFault(path, f"unknown enum value {value!r}")
    return choices.index(value)


def sequence(value, path):
    if not isinstance(value, list):
        raise EncodeFault(path, "expected list")
    return value


def write_record(builder, kind, values, name=0, owner=-1):
    # A difference or sum of valid inputs may itself exceed the layout.
    for key, value in zip(builder.schema.fields[builder.schema.kind(kind)], values, strict=True):
        if value is not None and value is not ... and type(value) is not bool:
            number(value, f"{kind}.{key}")
    return builder.record(kind, values, name, owner)


def fields(names, codec="number"):
    return dict.fromkeys(names.split() if isinstance(names, str) else names, codec)


# Each public key has one codec. Dictionaries are nullable inline objects, tuples are enums,
# @kind and *kind are child objects and child lists. #namespace selects a static identity.
POINT = fields("x y")
ABILITY = {"ready": "bool", **fields("charge need")}
BOX_TYPES = ("weapon", "drone", "augment", "cargo", "over_capacity", "over_augment")
SHIP = {
    **fields(visible.SHIP_ALWAYS),
    **fields("cloaked destroyed hostile jumping", "bool"),
    "destinations": "*destination",
}
SPECIAL = ("cloak", "battery", "mind", "hacking", "teleporter", "leave_crew")
HEAD = {
    **fields("version time difficulty"),
    **fields("started gameover victory upgrades_allowed store_button advanced_edition", "bool"),
    "windows": "windows",
    "crew_message": "bytes",
    "limits": fields(visible.COUNTED, "int"),
    "aim_pending": "@pending_beam",
    "can": fields(GATES, "bool"),
    "door_buttons": fields("open close", "bool"),
    "sensors": fields("own_interior enemy_interior enemy_power enemy_weapon_charge", "bool"),
    "hazards": fields(visible.HAZARDS, "bool"),
    **{k: "@" + k + "_panel" for k in SPECIAL},
    "player": "@player_ship",
    "enemy": "@enemy_ship",
    "event": "@dialog",
    "map": "@map",
    "crew_screen": "@crew_screen",
    "shop": "@shop",
    "equipment": "equipment",
    "space_drones": "*space_drone",
    "projectiles": "*projectile",
    "sounds": "sounds",
    "loops": "loops",
    "music": visible.MUSIC,
}
FORMS = {
    GLOBAL: HEAD,
    **{k: fields((*t.what, *t.stands)) for k, t in visible.TABLES.items()},
    "player_ship": {
        **SHIP,
        **fields((*visible.OWN_ONLY, *visible.OWN_SLOTS)),
        "name": "#player_ship",
        **fields("autofire_button crew_full crew_over_full intruder_alert boarders_complete", "bool"),
        "crew_count": "int",
        "shields": fields(visible.OWN_SHIELDS),
        "reactor": fields(visible.REACTOR),
        "rooms": "*player_room",
        "systems": "*system",
        "weapons": "*weapon",
        "drones": "*drone",
        "doors": "*door",
        "airlocks": "*airlock",
        "crew": "*crew",
        "crew_waiting": "*crew_waiting",
        "crew_between": "*crew_between",
        "boarders": "*anon_crew",
    },
    "enemy_ship": {
        **SHIP,
        "name": "#enemy_ship",
        "automated": "bool",
        "crew_complete": "bool",
        "shields": fields(visible.ENEMY_SHIELDS),
        "rooms": "*enemy_room",
        "systems": "*enemy_system",
        "weapons": "*enemy_weapon",
        "drones": "*enemy_drone",
        "crew": "*anon_crew",
    },
    "pending_beam": fields("slot room", "int"),
    "dialog": {"text": "#event_text", "options": "*option"},
    "map": {
        **fields("sector here current_sector"),
        **fields("secret_sector distress_signal open choosing_sector", "bool"),
        "fleet": fields("x y radius"),
        "locations": "*beacon",
        "sectors": "*sector",
    },
    "shop": {
        "open": "bool",
        "tab": ("buy", "sell"),
        **fields("page pages"),
        "items": "*store_item",
        "sell": "*sell_offer",
    },
    "equipment": {"boxes": "*box"},
    "crew_screen": {"open": "bool", "locked": "bool", "rows": "*crew_row"},
    **{k + "_panel": {"lit": "bool", "on": "bool", "fill": "int"} for k in ("cloak", "battery")},
    "mind_panel": {
        **fields("armed fill room ship", "int"),
        "lit": "bool",
        "player_rooms": "mind_rooms",
        "enemy_rooms": "mind_rooms",
    },
    "hacking_panel": {
        **fields("armed fill room", "int"),
        **fields("launched pulse lit", "bool"),
        "drone": {"space": "int", "position": POINT, "attached": "bool"},
    },
    "teleporter_panel": {**fields("armed cooldown room mode", "int"), **fields("send recall", "bool")},
    "leave_crew_panel": fields("yes no", "bool"),
    "projectile": {"position": POINT, **fields("owner space type", "int")},
    "space_drone": {"position": POINT, **fields("owner space", "int"), "name": "#drone"},
    "enemy_system": {
        **fields("id room power capacity"),
        "name": "#system",
        "condition": ("ok", "damaged", "destroyed"),
        **fields("ioned hacked", "bool"),
    },
    "enemy_weapon": {
        **fields("slot charge max_charge"),
        "name": "#weapon",
        "powered": "bool",
        "type": ENUMS["weapon", "type"],
    },
    "enemy_drone": {"name": "#drone", "type": "int"},
    "anon_crew": {
        **fields(visible.OTHER_CREW),
        "stun": ("none", "stunned"),
        "species": "#crew_race",
        **fields("mind_controlled fighting drone", "bool"),
    },
    "crew_waiting": {"box": "int", "name": "bytes", "species": "#crew_race", "ability": ABILITY},
    "destination": fields("room x y count", "int"),
    "sell_offer": fields("box price", "int"),
}
FORMS["crew_between"] = {**FORMS["crew_waiting"], **fields("health_bar"), "selected": "bool"}
FORMS["option"].update(
    text="#choice_text",
    enabled="bool",
    rewards={**fields(visible.REWARDS), **dict.fromkeys(("weapon", "drone", "augment"), "secondary")},
)
FORMS["crew"].update(
    name="bytes",
    species="#crew_race",
    skills="skills",
    ability=ABILITY,
    stun=("none", "stunned"),
    **fields("controllable mind_controlled repairing fighting manning drone selected", "bool"),
)
FORMS["crew_row"].update(name="bytes", species="#crew_race")
FORMS["weapon"].update(name="#weapon", type=ENUMS["weapon", "type"], **fields("powered armed autofire", "bool"))
FORMS["drone"].update(name="#drone", **fields("powered deployed dead rebuilding", "bool"))
FORMS["system"].update(name="#system", **fields("subsystem functioning on_fire breached occupied", "bool"))
FORMS["box"].update(kind=BOX_TYPES, holds=BOX_TYPES[:3], name="#held")
FORMS["store_item"].update(kind=shape.STORE_KINDS, name="#stock", free="secondary", available="bool")
FORMS["sector"].update(type="#sector", links="links", visited="bool")
FORMS["beacon"].update(links="links", **fields("visited exit nebula fleet boss store distress quest", "bool"))
for room in ("player_room", "enemy_room"):
    FORMS[room]["visible"] = "bool"
for door in ("door", "airlock"):
    FORMS[door].update(drawn=("closed", "open", "between"), **fields("setting vertical locked_down hacked hit", "bool"))

HISTORY_FIELDS = ("fight_elapsed_cs", "cloak_started_age_cs", "cloak_ended_age_cs", "pause_orders")
TEXT_FLAGS = {
    "#event_text": {
        "tip": "has_tip",
        "quest": "quest_added",
        "distraction": "distraction_buoys",
        "unlock": "ship_unlocked",
    },
    "#choice_text": {"crew_full": "crew_full_warning"},
}
EXTRA = {
    "dialog": tuple(TEXT_FLAGS["#event_text"].values()),
    "option": tuple(TEXT_FLAGS["#choice_text"].values()),
    GLOBAL: ("sounds_known", "loops_known", *HISTORY_FIELDS),
    "player_ship": ("missing_hull",),
    "enemy_ship": ("missing_hull",),
    "player_room": ("side", "burning"),
    "enemy_room": ("side", "burning"),
    "store_item": ("affordable",),
    "map": ("beacons_remembered", "sectors_remembered", "map_age_cs", "sector_map_age_cs"),
    "beacon": ("remembered",),
    "sector": ("remembered",),
}
PROPERTY = {
    "link": "ordinal target",
    "mind_room": "side ordinal room",
    "window": "ordinal kind",
    "skill": "ordinal level",
    "text_byte": "field_role byte_offset byte",
    "sound_event": "what count first_frame last_frame",
    "loop_state": "active",
    "history_order": "ordinal act_id first_handle second_handle",
    "room_memory": "side room count age_cs",
    "tactical_summary": "ready_laser_shots enemy_shield_margin",
    "identity": "role",
}


def flat(form, prefix=""):
    for key, codec in form.items():
        yield prefix + key
        if isinstance(codec, dict):
            yield from flat(codec, prefix + key + ".")


# Form fields, derived columns and property rows already have assigned model slots.
# Extend both tables together so earlier rows and columns keep their indices.
COLUMNS = {kind: (*flat(form), *EXTRA.get(kind, ())) for kind, form in FORMS.items()}
COLUMNS.update({kind: tuple(names.split()) for kind, names in PROPERTY.items()})
for kind, additions in {
    GLOBAL: {
        "warnings": {**fields("sun pulsar pds surge", "bool"), "ftl": ("none", "charging", "delayed", "imminent")}
    },
    "enemy_ship": {"doors": "*enemy_door", "airlocks": "*enemy_airlock"},
    **{"enemy_" + door: {k: v for k, v in FORMS[door].items() if k != "setting"} for door in ("door", "airlock")},
}.items():
    FORMS.setdefault(kind, {}).update(additions)
    COLUMNS[kind] = (*COLUMNS.get(kind, ()), *flat(additions))


@cache
def _schema(bundle, hidden, names):
    kinds, rows = tuple(COLUMNS), tuple(COLUMNS.values())
    return layout.Schema(kinds, rows, ACTS, max(map(len, rows)), 8, names, hidden, bundle)


def schema(bundle=None, *, hidden=8, names=None):
    if isinstance(bundle, FrozenBundle):
        if names is not None and names != bundle.capacity:
            raise EncodeFault("schema.names", "bundle capacity mismatch")
        return _schema(bundle.bundle_id, hidden, bundle.capacity)
    return _schema(bundle, hidden, 4096 if names is None else names)


@dataclass(frozen=True)
class Chart:
    sector: int
    seen_cs: int
    fields: dict


def remembered_chart(previous, world, table):
    if table == "locations" and previous and (world["sector"] is None or world["sector"] != previous.sector):
        return None
    return previous


def last_chart(previous, world, cs, table):
    beacon_page = table == "locations"
    if world["open"] is True and world["choosing_sector"] is (not beacon_page) and world[table] is not None:
        names = (
            ("locations", "here", "fleet", "secret_sector") if table == "locations" else ("sectors", "current_sector")
        )
        return Chart(world["sector"], cs, deepcopy({key: world[key] for key in names}))
    return remembered_chart(previous, world, table)


@dataclass(frozen=True)
class History:
    track_orders: bool = True
    cs: int | None = None
    encounter: tuple = ()
    fight_start: int | None = None
    prev_cloaked: bool | None = None
    cloak_started_cs: int | None = None
    cloak_ended_cs: int | None = None
    memory: tuple = ()
    orders: tuple = ()
    beacons: Chart | None = None
    sectors: Chart | None = None


def initial_history(*, track_orders=True):
    return History(track_orders=track_orders)


def fighting(obs):
    enemy = obs["enemy"]
    return bool(enemy and enemy["hostile"] is True and enemy["destroyed"] is False)


def room_memory(previous, obs, cs):
    memory = dict(previous)
    for side, ship in enumerate((obs["player"], obs["enemy"])):
        if ship is None:
            continue
        people = ship["crew" if side else "boarders"]
        if people is None:
            continue
        for room in ship["rooms"] or ():
            if room["visible"] is True:
                counts = Counter(p["species"] for p in people if p["room"] == room["id"])
                memory[side, room["id"]] = (cs, tuple(counts.items()))
    return tuple(memory.items())


def clock_cs(value):
    with localcontext() as context:
        context.prec = 48  # accommodates every finite float32 exponent in centiseconds
        return int(Decimal(str(number(value, "time"))).quantize(Decimal("0.01")) * 100)


def step_history(prev_history, masked_obs, chosen_action=None):
    """Fold the new observation. chosen_action is the previous (act name, first handle, second handle)."""
    obs, p = masked_obs, prev_history
    _version(obs)
    if obs["started"] is False:
        keys(obs, ("version", "started"), "observation")
        return p
    keys(obs, HEAD, "observation")
    if obs["map"] is None or obs["player"] is None or obs["time"] is None:
        raise EncodeFault("observation", "active observation requires player, map and clock")
    cs = clock_cs(obs["time"])
    if p.cs is not None and cs < p.cs:
        raise EncodeFault("time", "backwards clock")
    if chosen_action is not None and (not isinstance(chosen_action, (tuple, list)) or len(chosen_action) != 3):
        raise EncodeFault("chosen_action", "expected (act, first_handle, second_handle)")
    beacon = (obs["map"]["sector"], obs["map"]["here"])
    live = fighting(obs) and not obs["player"]["jumping"]
    ship_names = obs["player"]["name"], obs["enemy"]["name"] if live else None
    previous = p.encounter[0] if p.encounter else None
    same = bool(
        live
        and previous
        and ship_names == p.encounter[1:]
        and previous[0] == beacon[0]
        and (None in (previous[1], beacon[1]) or previous == beacon)
        and not (chosen_action and chosen_action[0] in ("jump", "next_sector"))
    )
    if same and beacon[1] is None:
        beacon = previous
    encounter = (beacon, *ship_names) if live else ()
    onset = p.fight_start if same else cs if live else None
    cloaked = obs["enemy"]["cloaked"] if live else None
    cloak_started_cs = p.cloak_started_cs if same else None
    cloak_ended_cs = p.cloak_ended_cs if same else None
    if same and p.prev_cloaked is False and cloaked is True:
        cloak_started_cs = cs
    if same and p.prev_cloaked is True and cloaked is False:
        cloak_ended_cs = cs
    memory = room_memory(p.memory if same else (), obs, cs) if live else ()
    orders = p.orders
    if p.track_orders and chosen_action is not None:
        act, first, second = chosen_action
        if act not in ACTS:
            raise EncodeFault("chosen_action", "unknown action")
        for handle in (first, second):
            integer(handle, "chosen_action.handle")
        if act in ("advance_short", "advance_medium", "advance_event") and p.cs is not None and cs > p.cs:
            orders = ()
        else:
            orders = (*orders, (len(orders), ACTS.index(act), first, second))
    world = obs["map"]
    keys(world, FORMS["map"], "map")
    return History(
        p.track_orders,
        cs,
        encounter,
        onset,
        cloaked,
        cloak_started_cs,
        cloak_ended_cs,
        memory,
        orders,
        last_chart(p.beacons, world, cs, "locations"),
        last_chart(p.sectors, world, cs, "sectors"),
    )


def history_values(h):
    def age(t):
        return None if t is None else h.cs - t

    return {
        "fight_elapsed_cs": age(h.fight_start),
        "cloak_started_age_cs": age(h.cloak_started_cs),
        "cloak_ended_age_cs": age(h.cloak_ended_cs),
        "pause_orders": len(h.orders) if h.track_orders else None,
    }


def volley(weapons):
    if weapons is None:
        return None
    total = 0
    for w in weapons:
        if w["powered"] is False or w["type"] not in ("LASER", None):
            continue
        # charged by the charges its box shows it holds, not by its bar, whose last pixel is lit before
        if None in (w["type"], w["powered"], w["charge_level"], w["charge_levels"], w["shots"]):
            return None
        if w["charge_levels"] > 1:
            total += w["charge_level"] * w["shots"]
        elif w["charge_level"] >= w["charge_levels"]:
            total += w["shots"]
    return total


@dataclass
class FrameIndex:
    aim_pending: tuple[int, int] | None = None
    rows: dict = field(default_factory=dict)
    sides: dict = field(default_factory=dict)
    power: dict = field(default_factory=dict)
    sellable: set = field(default_factory=set)

    def resolve(self, table, handle):
        integer(handle, table)
        try:
            return self.rows[table, handle]
        except KeyError as error:
            raise EncodeFault(table, f"unknown handle {handle}") from error


@dataclass(frozen=True)
class EncodedObservation:
    builder: layout.Builder
    index: FrameIndex
    history: History


@dataclass(frozen=True)
class NonDecision:
    reason: str
    version: int
    history: History


@dataclass(frozen=True)
class EncodedFrame:
    frame: layout.Frame
    offers: tuple
    index: FrameIndex
    history: History


class Writer:
    def __init__(self, bundle, spec, history, cs):
        self.history = history
        self.cs = cs
        self.remembered = {}
        self.bundle = bundle
        self.builder = layout.Builder(spec)
        self.index = FrameIndex()
        self.pending = []
        self.properties = []
        self.ships = {}
        self.scrap = None

    def identity(self, ns, value, path):
        if not isinstance(value, str):
            raise EncodeFault(path, "expected a vocabulary string")
        try:
            return self.bundle.lookup(ns, value)
        except KeyError as error:
            raise EncodeFault(path, f"unlisted {ns} label {value!r}") from error

    def add(self, kind, obj, owner, path, side=None):
        values = {}
        name = [0]
        row = len(self.builder.records)
        if kind == "map":
            keys(obj, FORMS[kind], path)
            obj = dict(obj)
            for child, table, previous, flag, age in (
                ("beacon", "locations", self.history.beacons, "beacons_remembered", "map_age_cs"),
                ("sector", "sectors", self.history.sectors, "sectors_remembered", "sector_map_age_cs"),
            ):
                chart = remembered_chart(previous, obj, table)
                remembered = chart is not None and obj[table] is None
                self.remembered[child] = remembered
                values[flag] = int(remembered)
                values[age] = self.cs - chart.seen_cs if remembered else (0 if obj[table] is not None else None)
                if remembered:
                    obj.update({key: value for key, value in chart.fields.items() if obj[key] is None})
        if kind in ("beacon", "sector"):
            values["remembered"] = int(self.remembered[kind])
        self.consume(FORMS[kind], obj, values, name, row, path, side)
        if kind in ("player_ship", "enemy_ship"):
            self.ships[side] = row
            a, b = obj["max_hull"], obj["hull"]
            values["missing_hull"] = None if None in (a, b) else a - b
        if kind == "player_ship":
            self.scrap = obj["scrap"]
        if kind in ("player_room", "enemy_room"):
            values.update(side=side, burning=None if obj["fires"] is None else obj["fires"] > 0)
        if kind == "store_item":
            price = obj["price"]
            values["affordable"] = None if None in (self.scrap, price) else self.scrap >= price
            if obj["page"] is None and obj["kind"] not in shape.STORE_NAMED:
                values["page"] = ...
        if kind == "sell_offer" and obj["price"] is not None:
            self.index.sellable.add(integer(obj["box"], path + ".box"))
        if kind == "system":
            powers = [obj[k] for k in ("power", "bonus_power", "battery_power")]
            self.index.power[obj["id"]] = None if None in powers else sum(powers)
        if kind == "crew":
            side = obj["ship"]
            self.index.sides[obj["id"]] = side
        if kind in ("crew", "anon_crew", "enemy_system", "system", "destination"):
            table = "enemy_room" if side == 1 else "player_room"
            if side in (0, 1):
                owner = self.index.rows.get((table, obj["room"]), self.ships.get(side, owner))
        if kind in visible.TABLES and not self.remembered.get(kind):
            handle = visible.TABLES[kind].handle
            key = (kind, integer(obj[handle], path + "." + handle))
            if key[1] < 0:
                raise EncodeFault(path, "negative table handle")
            if key in self.index.rows:
                raise EncodeFault(path, "duplicate table handle")
            self.index.rows[key] = row
        if kind == "pending_beam":
            slot, room = obj["slot"], obj["room"]
            owner = self.index.resolve("weapon", slot)
            self.index.resolve("enemy_room", room)
            self.index.aim_pending = (slot, room)
        if kind == GLOBAL:
            if obj["aim_pending"] is None and obj["limits"] is not None:
                values["aim_pending"] = 0
            values.update(
                sounds_known=None if obj["sounds"] is None else 1, loops_known=None if obj["loops"] is None else 1
            )
        spec = self.builder.schema
        write_record(self.builder, kind, [values.get(k, ...) for k in spec.fields[spec.kind(kind)]], name[0], owner)

    def consume(self, form, obj, values, name, row, path, side, prefix=""):
        keys(obj, form, path)
        for key, codec in form.items():
            dest, where = prefix + key, path + "." + key
            val = obj[key]
            if codec == "skills" and (not isinstance(val, list) or len(val) != 6):
                raise EncodeFault(where, "expected six skills")
            if isinstance(codec, dict):
                if val is None or (key == "ability" and val is False):
                    values[dest] = None if val is None else 0
                    values.update({dest + "." + k: None if val is None else ... for k in flat(codec)})
                else:
                    values[dest] = 1
                    self.consume(codec, val, values, name, row, where, side, dest + ".")
            elif isinstance(codec, str) and codec in TEXT_FLAGS:
                flags = TEXT_FLAGS[codec]
                if val is None:
                    values[dest] = None
                    values.update(dict.fromkeys(flags.values()))
                else:
                    try:
                        name[0], tags = self.bundle.resolve_text(codec[1:], val)
                    except (ValueError, KeyError) as error:
                        raise EncodeFault(where, "invalid or unlisted display text") from error
                    values[dest] = 1
                    values.update({field: int(tag in tags) for tag, field in flags.items()})
            elif val is None:
                if codec == "#held" and obj["holds"] is None:
                    values[dest] = ...
                elif codec == "#stock" and obj["kind"] in ("fuel", "missiles", "drone_parts"):
                    item_key = "drones" if obj["kind"] == "drone_parts" else obj["kind"]
                    name[0] = self.identity("item", item_key, where)
                    values[dest] = 1
                elif codec == "#stock" and obj["kind"] not in shape.STORE_NAMED:
                    values[dest] = ...
                else:
                    values[dest] = None
            elif isinstance(codec, tuple):
                values[dest] = enum(val, codec, where)
            elif codec.startswith("#"):
                namespace = codec[1:]
                if namespace == "held":
                    namespace = obj["holds"]
                if namespace == "stock":
                    namespace = "crew_race" if obj["kind"] == "crew" else obj["kind"]
                name[0] = self.identity(namespace, val, where)
                values[dest] = 1
            elif codec == "secondary":
                role = ("weapon", "drone", "augment", "free").index(key)
                identity = self.identity("drone" if key == "free" else key, val, where)
                self.properties.append(("identity", [role], identity, row))
                values[dest] = 1
            elif codec in ("int", "number", "bool"):
                values[dest] = {"int": integer, "number": number, "bool": boolean}[codec](val, where)
                if prefix == "limits." and val < 0:
                    raise EncodeFault(where, "negative limit")
            else:
                values[dest] = self.children(key, codec, val, row, where, side)

    def children(self, key, codec, val, row, path, side):
        if codec.startswith(("@", "*")) or codec == "equipment":
            if codec == "equipment":
                kind, items = "equipment", [{"boxes": sequence(val, path)}]
            else:
                kind = codec[1:]
                items = sequence(val, path) if codec.startswith("*") else [val]
            for i, item in enumerate(items):
                self.pending.append((kind, item, row, f"{path}[{i}]", {"player": 0, "enemy": 1}.get(key, side)))
            return len(val) if codec == "equipment" else len(items)
        if codec == "bytes":
            if not isinstance(val, str):
                raise EncodeFault(path, "expected text")
            try:
                data = val.encode()
            except UnicodeError as error:
                raise EncodeFault(path, "invalid UTF-8") from error
            for i, b in enumerate(data):
                self.properties.append(("text_byte", [int(key == "crew_message"), i, b / 255], 0, row))
            return len(data)
        if codec == "loops":
            keys(val, visible.SOUND_LOOPS, path)
            for label in sorted(val):
                active = val[label]
                self.properties.append(
                    (
                        "loop_state",
                        [None if active is None else boolean(active, path)],
                        self.identity("sound", label, path),
                        row,
                    )
                )
        elif codec == "sounds":
            groups = {}
            for event in sequence(val, path):
                keys(event, ("class", "what", "frame"), path)
                label = event["class"]
                if not isinstance(label, str) or (
                    label not in visible.SOUND_CLASSES and label not in visible.SOUND_LOOPS
                ):
                    raise EncodeFault(path, "unknown sound")
                what = enum(event["what"], ("played", "starts", "stops"), path)
                frame = integer(event["frame"], path)
                if frame < 0:
                    raise EncodeFault(path, "negative frame")
                count, first, last = groups.get((label, what), (0, frame, frame))
                groups[label, what] = (count + 1, min(first, frame), max(last, frame))
            for (label, what), (count, first, last) in sorted(groups.items()):
                self.properties.append(
                    (
                        "sound_event",
                        [what, count, first, last],
                        self.identity("sound", label, path),
                        row,
                    )
                )
        else:
            for i, item in enumerate(sequence(val, path)):
                if codec == "windows":
                    kind, vector = "window", [i, enum(item, WINDOWS, path)]
                elif codec == "mind_rooms":
                    kind, vector = "mind_room", [int(key == "enemy_rooms"), i, integer(item, path)]
                else:
                    kind, vector = {"skills": "skill", "links": "link"}[codec], [i, integer(item, path)]
                self.properties.append((kind, vector, 0, row))
        return len(val)

    def observation(self, obs):
        self.add(GLOBAL, obs, -1, "observation")

        # Emit containers, then the rooms and weapons referenced by crew and pending aims.
        def phase(entry):
            kind = entry[0]
            if kind in ("player_room", "enemy_room", "weapon"):
                return 1
            return 0 if entry[2] == 0 and kind not in ("projectile", "space_drone", "pending_beam") else 2

        while self.pending:
            batch, self.pending = self.pending, []
            first_phase = min(map(phase, batch))
            for entry in batch:
                if phase(entry) == first_phase:
                    self.add(*entry)
                else:
                    self.pending.append(entry)
        for entry in self.properties:
            write_record(self.builder, *entry)


def _version(obs):
    if (
        not isinstance(obs, dict)
        or type(obs.get("version")) is not int
        or obs["version"] != VERSION
        or VERSION != visible.VERSION
    ):
        raise EncodeFault("version", "unsupported observation", obs.get("version") if isinstance(obs, dict) else None)
    boolean(obs.get("started"), "started")


def situation(obs):
    windows = obs["windows"] or ()
    if obs["victory"] or obs["gameover"]:
        return 7
    if any(w in windows for w in visible.APART):
        return 6
    if obs["leave_crew"] is not None:
        return 6
    if "choice" in windows or obs["event"] is not None:
        return 2
    if obs["shop"] and obs["shop"]["open"]:
        return 3
    if "ship" in windows or (obs["crew_screen"] and obs["crew_screen"]["open"]):
        return 5
    if obs["map"]["open"] is True or obs["map"]["choosing_sector"] is True:
        return 4
    return 6 if windows else int(fighting(obs))


def encode_observation(masked, bundle, *, history=None, schema=None, chosen_action=None):
    _version(masked)
    history = initial_history() if history is None else history
    if not masked["started"]:
        keys(masked, ("version", "started"), "observation")
        return NonDecision("not_started", VERSION, history)
    spec = _schema(bundle.bundle_id, 8 if schema is None else schema.hidden, bundle.capacity)
    if schema is not None and schema != spec:
        raise EncodeFault("schema", "incompatible bundle or layout")
    keys(masked, HEAD, "observation")
    if masked["map"] is None or masked["player"] is None or masked["time"] is None:
        raise EncodeFault("observation", "active observation requires player, map and clock")
    writer = Writer(bundle, spec, history, clock_cs(masked["time"]))
    writer.observation(masked)
    h = step_history(history, masked, chosen_action)
    if masked["victory"] or masked["gameover"]:
        return NonDecision("victory" if masked["victory"] else "gameover", VERSION, h)
    builder = writer.builder
    builder.situation = situation(masked)
    _, _, _, values, states = builder.records[0]
    for key, value in history_values(h).items():
        slot = spec.fields[0].index(key)
        states[slot] = layout.UNKNOWN if value is None else layout.KNOWN
        if value is not None:
            values[slot] = number(value, key)
    for order in h.orders:
        write_record(builder, "history_order", order, owner=0)
    for (side, room), (seen, counts) in h.memory:
        owner = writer.index.rows.get(("enemy_room" if side else "player_room", room), 0)
        for species, count in counts or ((None, 0),):
            write_record(
                builder,
                "room_memory",
                [side, room, count, h.cs - seen],
                0 if species is None else writer.identity("crew_race", species, "history"),
                owner,
            )
    shots = volley(masked["player"]["weapons"])
    shields = (masked["enemy"] or {}).get("shields")
    layers = None if shields is None else shields["layers"]
    write_record(
        builder, "tactical_summary", [shots, max(0, layers - shots) if None not in (shots, layers) else None], owner=0
    )
    return EncodedObservation(builder, writer.index, h)


# The environment declares the handle namespaces. Only the public declaration is used here.


PICK_HANDLES = {"aim_first": {"slot": "weapon", "room": "enemy_room"}, "aim_cancel": {}}


def variant(kind, args, index):
    if kind in ("jump", "next_sector", "wait") and args.pop("arrive", False) is not False:
        raise EncodeFault("offer.arrive", "must be false")
    if kind == "move":
        side = index.sides.get(integer(args.get("crew"), "offer.crew"))
        if side not in (0, 1):
            raise EncodeFault("offer.crew", "crew not standing on a ship")
        return "move_aboard" if side else "move"
    if kind == "power":
        now = index.power.get(integer(args.get("system"), "offer.system"))
        target = integer(args.pop("level", None), "offer.level")
        if now is None or abs(target - now) != 1 or target < 0:
            raise EncodeFault("offer.level", "expected a known, unit-step target")
        return "power_up" if target > now else "power_down"
    if kind in ("aim", "aim_self"):
        if kind == "aim" and (to_room := args.pop("to_room", None)) is not None:
            if index.aim_pending is None:
                raise EncodeFault("offer.to_room", "use the two-stage beam view")
            if (args.get("slot"), args.get("room")) != index.aim_pending:
                raise EncodeFault("offer", "beam completion does not match aim_pending")
            if to_room == args["room"]:
                raise EncodeFault("offer.to_room", "beam target must differ from first room")
            index.resolve("enemy_room", args["room"])
            args["room"] = to_room
            kind = "beam_end"
        return kind + ("_autofire" if boolean(args.pop("autofire", True), "offer.autofire") else "")
    if kind == "buy":
        confirm = args.pop("confirm", None)
        return kind if confirm is None else "buy_confirm" if boolean(confirm, "offer.confirm") else "buy_decline"
    if kind in ("weapon_power", "drone_power"):
        return kind + ("_on" if boolean(args.pop("on", None), "offer.on") else "_off")
    if kind == "all_doors":
        return "open_all" if boolean(args.pop("open", None), "offer.open") else "close_all"
    if kind in ("door", "airlock"):
        setting = args.pop("open", None)
        return kind if setting is None else kind + ("_open" if boolean(setting, "offer.open") else "_close")
    if kind == "leave_crew":
        return kind + ("_yes" if boolean(args.pop("leave", None), "offer.leave") else "_no")
    if kind == "sell" and integer(args.get("box"), "offer.box") not in index.sellable:
        raise EncodeFault("offer.box", "no visible sale price")
    return "close" if kind == "close_windows" else kind


def _candidate(index, offer, *, public):
    if not isinstance(offer, dict):
        raise EncodeFault("offer", "expected a request dictionary")
    args = dict(offer)
    kind = args.pop("kind", None) if "kind" in args else args.pop("type", None)
    if not isinstance(kind, str) or (kind not in frame.OPERATIONS and kind not in PICK_HANDLES):
        raise EncodeFault("offer.kind", "unknown request")
    act = variant(kind, args, index)
    handles = PICK_HANDLES[kind] if kind in PICK_HANDLES else frame.OPERATIONS[kind].names
    refs = []
    for key, namespace in handles.items():
        if kind == "aim" and key == "to_room":
            continue
        if kind == "next_sector" and args.get(key) is None:
            args.pop(key, None)
            continue
        if isinstance(namespace, tuple):
            table = "enemy_room" if act == "move_aboard" else "player_room"
        else:
            table = visible.HANDLES[namespace]
        handle = args.pop(key, None)
        row = index.resolve(table, handle)
        refs.append(handle if public else row)
    keys(args, (), "offer")
    return (act, *refs, *([-1] * (2 - len(refs))))


def candidate(index, offer):
    return _candidate(index, offer, public=False)


def chosen_triple(index, offer) -> tuple[str, int, int]:
    return _candidate(index, offer, public=True)


def write_candidates(encoded, offers, *, airlock_settings=None):
    """Encode the visible candidates in order, retaining their original request dictionaries."""
    offers = tuple(offers)
    if not offers:
        raise EncodeFault("offers", "decision has no candidates")
    builder = copy(encoded.builder)
    builder.candidates = []
    seen = set()
    for offer in offers:
        triple = candidate(encoded.index, offer)
        # Label direct toggles only here. The original request and chosen_triple history stay generic.
        if airlock_settings is not None and triple[0] == "airlock":
            opened = boolean(airlock_settings[offer["airlock"]], "airlock.setting")
            triple = ("airlock_close" if opened else "airlock_open", *triple[1:])
        if triple in seen:
            raise EncodeFault("offers", "duplicate candidate triple")
        seen.add(triple)
        builder.candidate(*triple)
    return EncodedFrame(builder.frame(), offers, encoded.index, encoded.history)


def encode_decision(
    masked, offers, bundle, *, history=None, schema=None, chosen_action=None, directional_airlocks=False
):
    encoded = encode_observation(masked, bundle, history=history, schema=schema, chosen_action=chosen_action)
    if isinstance(encoded, NonDecision):
        return encoded
    settings = None
    if directional_airlocks and masked["player"]["airlocks"] is not None:
        settings = {door["place"]: door["setting"] for door in masked["player"]["airlocks"]}
    return write_candidates(encoded, offers, airlock_settings=settings)
