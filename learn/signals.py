"""What the offline selection tests read from a recorded run. Three kinds of numbers, kept apart:

- visible: a summary of the masked observation. It is computed from the result of the mask and from
  what a player remembers (how many jumps so far, how long the fight has lasted), never from the raw
  state.
- hidden: bundles of values the mask withholds, read from the raw state. Each bundle is one switch in
  the design of the value estimate (LEARNING.md 2a). Only what is fixed before the action is here.
- targets: what happened in the rest of the run, the stand-in for "how good was this position".

Samples are taken at two kinds of moments: `map`, a decision that jumps to a beacon (the state before
the jump), and `fight`, the first decision of a fight and one every FIGHT_STEP frames after.

The visible summary is hand-made and smaller than the observation. A hidden value that tests as
informative is informative beyond this summary, which is weaker than beyond everything on screen."""

import math

FIGHT_STEP = 600  # frames between two samples of one fight (ten game seconds)
TRAVEL = ("jump", "next_sector")
UNKNOWN = -1.0  # a visible value the screen does not show now; the summary's stand-in, not a reading
BETWEEN_SECTORS = "between sectors"
MAIN_SYSTEMS = ("shields", "engines", "weapons")


class BetweenSectors(ValueError):
    """A real state between sectors (no current beacon `here`): never replaced by a location or a zero."""


ENEMY_SYSTEMS = (
    "shields",
    "engines",
    "weapons",
    "oxygen",
    "medbay",
    "clonebay",
    "drones",
    "teleporter",
    "cloaking",
    "hacking",
    "mind",
    "doors",
)
WEAPON_TYPES = ("LASER", "BURST", "MISSILES", "BEAM", "BOMB")
HAZARDS = ("nebula", "storm", "sun_level", "pulsar_level", "pds", "asteroids")
BEACON_KINDS = ("fight", "neutral_ship", "store", "hazard", "boarders", "empty", "distress", "quest", "unlisted")
MAP_BUNDLES = ("map_next", "map_sector")
ENEMY_BUNDLES = ("enemy_crew", "enemy_power", "enemy_charge", "enemy_stock", "enemy_rooms")
TARGETS = ("jumps_to_go", "hull_change")


def _number(value):
    return UNKNOWN if value is None else float(value)


def _own(player):
    systems = player["systems"]
    weapons = player["weapons"]
    charges = [w["charge"] / w["max_charge"] for w in weapons if w["max_charge"]]
    shields = player["shields"] or {}
    row = {
        "hull": player["hull"],
        "max_hull": player["max_hull"],
        "scrap": player["scrap"],
        "fuel": player["fuel"],
        "missiles": player["missiles"],
        "drone_parts": player["drone_parts"],
        "evasion": player["evasion"],
        "oxygen": player["oxygen"],
        "shield_layers": shields.get("layers", 0),
        "shield_max": shields.get("max_layers", 0),
        "reactor": player["reactor"]["installed"],
        "systems": len(systems),
        "capacity": sum(s["capacity"] for s in systems),
        "systems_damaged": sum(s["health"] < s["max_health"] for s in systems),
        "weapons": len(weapons),
        "weapons_powered": sum(bool(w["powered"]) for w in weapons),
        "weapon_charge": sum(charges) / len(charges) if charges else 0.0,
        "crew": len(player["crew"]),
        # the tooltips' numbers; unknown while one of them cannot be pointed at
        "crew_health": UNKNOWN
        if any(c["health"] is None for c in player["crew"])
        else sum(c["health"] for c in player["crew"]),
        "boarders_seen": UNKNOWN if player["boarders"] is None else len(player["boarders"]),
        "intruder_alert": player["intruder_alert"],
    }
    for name in MAIN_SYSTEMS:
        row["capacity_" + name] = sum(s["capacity"] for s in systems if s["name"] == name)
    return row


def _map(world):
    places = {p["id"]: p for p in world["locations"] or ()}
    between = world.get("here") is None
    here = None if between else places.get(world["here"])
    current = world["current_sector"]
    sector = world["sectors"][current] if current is not None else None
    zone = world["fleet"]
    base = {
        "sector": world["sector"],
        "sector_level": sector["level"] if sector else UNKNOWN,
        "sector_kind": sector["kind"] if sector else UNKNOWN,
        "between_sectors": UNKNOWN if world["locations"] is None else between,
        "beacons_ahead": UNKNOWN if world["locations"] is None else sum(not p["visited"] for p in places.values()),
        "beacons_visited": UNKNOWN if world["locations"] is None else sum(bool(p["visited"]) for p in places.values()),
    }
    if here is None:
        return base | dict.fromkeys(
            (
                "links",
                "links_ahead",
                "links_store",
                "links_distress",
                "links_quest",
                "links_unlabelled",
                "links_nebula",
                "links_exit",
                "links_fleet",
                "here_exit",
                "here_nebula",
                "fleet_gap",
            ),
            UNKNOWN,
        )
    links = [places[i] for i in here["links"] if i in places]
    ahead = [p for p in links if not p["visited"]]
    gap = UNKNOWN
    if None not in (zone["x"], zone["y"], zone["radius"]):
        gap = math.hypot(here["x"] - zone["x"], here["y"] - zone["y"]) - zone["radius"]
    return base | {
        "links": len(links),
        "links_ahead": len(ahead),
        "links_store": sum(p["store"] is True for p in ahead),
        "links_distress": sum(p["distress"] is True for p in ahead),
        "links_quest": sum(p["quest"] is True for p in ahead),
        "links_unlabelled": sum(p["store"] is None for p in ahead),
        "links_nebula": sum(bool(p["nebula"]) for p in ahead),
        "links_exit": sum(bool(p["exit"]) for p in ahead),
        "links_fleet": sum(bool(p["fleet"]) for p in ahead),
        "here_exit": bool(here["exit"]),
        "here_nebula": bool(here["nebula"]),
        "fleet_gap": gap,
    }


def _enemy(enemy, shots):
    row = dict.fromkeys(
        (
            "enemy_hull",
            "enemy_max_hull",
            "enemy_shield_layers",
            "enemy_shield_max",
            "enemy_cloaked",
            "enemy_automated",
            "enemy_systems",
            "enemy_damaged",
            "enemy_destroyed",
            "enemy_ioned",
            "enemy_weapons",
            "enemy_drones_out",
            "enemy_crew_seen",
            "enemy_crew_complete",
            "enemy_power_seen",
            "enemy_charge_seen",
            "shots_own",
            "shots_enemy",
            *("enemy_has_" + name for name in ENEMY_SYSTEMS),
            *("enemy_weapon_" + kind for kind in WEAPON_TYPES),
        ),
        0.0,
    )
    row["enemy_present"] = enemy is not None
    if enemy is None:
        return row
    systems, weapons, shields = enemy["systems"], enemy["weapons"], enemy["shields"] or {}
    powers = [s["power"] for s in systems]
    charges = [w["charge"] / w["max_charge"] for w in weapons if w["charge"] is not None and w["max_charge"]]
    row.update(
        enemy_hull=enemy["hull"],
        enemy_max_hull=enemy["max_hull"],
        enemy_shield_layers=shields.get("layers", 0),
        enemy_shield_max=shields.get("max_layers", 0),
        enemy_cloaked=enemy["cloaked"],
        enemy_automated=enemy["automated"],
        enemy_systems=len(systems),
        enemy_damaged=sum(s["condition"] == "damaged" for s in systems),
        enemy_destroyed=sum(s["condition"] == "destroyed" for s in systems),
        enemy_ioned=sum(bool(s["ioned"]) for s in systems),
        enemy_weapons=len(weapons),
        enemy_drones_out=len(enemy["drones"]),
        enemy_crew_seen=UNKNOWN if enemy["crew"] is None else len(enemy["crew"]),
        enemy_crew_complete=_number(enemy["crew_complete"]),
        # shown only with better sensors than the Kestrel starts with; unknown otherwise
        enemy_power_seen=UNKNOWN if None in powers else sum(powers),
        enemy_charge_seen=sum(charges) / len(charges) if charges else UNKNOWN,
        shots_own=sum(p["owner"] == 0 for p in shots),
        shots_enemy=sum(p["owner"] == 1 for p in shots),
    )
    for name in ENEMY_SYSTEMS:
        row["enemy_has_" + name] = any(s["name"] == name for s in systems)
    for kind in WEAPON_TYPES:
        row["enemy_weapon_" + kind] = sum(w["type"] == kind for w in weapons)
    return row


def visible_row(observation, jumps, fight_frames):
    """The visible summary of one observation -> {name: number}. `jumps` and `fight_frames` are what
    the player remembers: jumps made so far in the run, and frames since this fight began (0 outside)."""
    enemy = observation["enemy"]
    fighting = enemy is not None and enemy["hostile"] and not enemy["destroyed"]
    row = {"jumps": jumps, "time": observation["time"], "fight_frames": fight_frames}
    row.update(_own(observation["player"]))
    row.update(_map(observation["map"]))
    row.update(_enemy(enemy if fighting else None, observation["projectiles"]))
    for name in HAZARDS:
        row["hazard_" + name] = observation["hazards"][name]
    return {name: _number(value) for name, value in row.items()}


def beacon_table(events):
    """The extracted event table (data/events.json, its `events`) -> {event name: what a beacon with
    that event holds on arrival}, read from the event's own effects (not from its choices)."""
    table = {}
    for name, event in events.items():
        effects = event["effects"]
        ships = [e for e in effects if e["kind"] == "ship"]
        table[name] = {
            "fight": any(e.get("hostile") is True for e in ships),
            "neutral_ship": bool(ships) and not any(e.get("hostile") is True for e in ships),
            "store": any(e["kind"] == "store" for e in effects),
            "boarders": any(e["kind"] == "boarders" for e in effects),
            "empty": not effects and not event["choices"],
        }
    return table


def _count_beacons(places, table):
    counts = dict.fromkeys(BEACON_KINDS, 0)
    for place in places:
        kind = table.get(place["event_name"])
        if kind is None:  # an event the table does not list: counted, never guessed
            counts["unlisted"] += 1
        else:
            for name in ("fight", "neutral_ship", "boarders", "empty"):
                counts[name] += kind[name]
        counts["store"] += bool(place["store"]) or bool(kind and kind["store"])
        counts["hazard"] += place["environment"] != 0
        counts["distress"] += bool(place["distress"])
        counts["quest"] += bool(place["quest"])
    return {name: float(value) for name, value in counts.items()}


def hidden_map(raw, table):
    """What the unvisited beacons hold: those one jump away (`map_next`) and all of the sector's
    (`map_sector`). The game fixes these on arrival in the sector (research/G1). A state between
    sectors has no current beacon (`here`) and raises BetweenSectors rather than defaulting to zero."""
    world = raw["map"]
    if world.get("here") is None:
        raise BetweenSectors("between sectors: state.map has no 'here'")
    places = {p["id"]: p for p in world["locations"]}
    here = places.get(world["here"])
    if here is None:
        raise BetweenSectors(f"between sectors: unknown beacon {world['here']!r}")
    ahead = [p for p in places.values() if p["visited"] == 0]
    near = [places[i] for i in here["links"] if i in places and places[i]["visited"] == 0]
    return {"map_next": _count_beacons(near, table), "map_sector": _count_beacons(ahead, table)}


def _power(systems, name):
    return sum(s["power"] for s in systems if s["name"] == name)


def hidden_enemy(raw):
    """What the enemy ship holds that a Kestrel's first sensors do not show: its crew, its power, its
    weapon charge, its stock, the state of its rooms."""
    enemy = raw["enemy"]
    systems, weapons, rooms = enemy["systems"], enemy["weapons"], enemy["rooms"]
    room_of = {s["name"]: s["room"] for s in systems}
    crew = [c for c in enemy["crew"] if not c["dead"] and c["owner"] != 0 and not c["drone"]]
    live = [w for w in weapons if w["powered"] and w["max_charge"]]
    waits = [w["max_charge"] - w["charge"] for w in live]
    fractions = [w["charge"] / w["max_charge"] for w in live]
    # a ship without an oxygen system (an automated scout) has no level in its rooms
    air = [r["oxygen"] for r in rooms if r.get("oxygen") is not None]
    bundles = {
        "enemy_crew": {
            "count": len(crew),
            "health": sum(c["health"] for c in crew),
            "manning": sum(bool(c["manning"]) for c in crew),
            "fighting": sum(bool(c["fighting"]) for c in crew),
            "repairing": sum(bool(c["repairing"]) for c in crew),
            **{"in_" + name: sum(c["room"] == room_of.get(name) for c in crew) for name in MAIN_SYSTEMS},
        },
        "enemy_power": {
            "total": sum(s["power"] for s in systems),
            "evasion": enemy["evasion"],
            **{name: _power(systems, name) for name in MAIN_SYSTEMS},
        },
        "enemy_charge": {
            "powered": len(live),
            "soonest": min(waits) if waits else UNKNOWN,
            "fullest": max(fractions) if fractions else 0.0,
            "mean": sum(fractions) / len(fractions) if fractions else 0.0,
            # a ship without a shield system has no recharge at all
            "shield_recharge": (enemy.get("shields") or {}).get("charge", UNKNOWN),
        },
        "enemy_stock": {
            "missiles": enemy["missiles"],
            "drone_parts": enemy["drone_parts"],
            "drones_held": sum(not d.get("deployed") for d in enemy.get("drones") or []),
        },
        "enemy_rooms": {
            "fires": sum(r["fires"] for r in rooms),
            "breaches": sum(r["breaches"] for r in rooms),
            "oxygen_low": min(air) if air else UNKNOWN,
            "oxygen_mean": sum(air) / len(air) if air else UNKNOWN,
            "systems_on_fire": sum(bool(s["on_fire"]) for s in systems),
        },
    }
    return {bundle: {name: float(value) for name, value in row.items()} for bundle, row in bundles.items()}


def _travelled(decision):
    return any(
        action["type"] in TRAVEL and result.get("ok") is True
        for action, result in zip(decision["actions"], decision["results"], strict=False)
    )


def _jumped(decision):
    return any(
        action["type"] == "jump" and result.get("ok") is True
        for action, result in zip(decision["actions"], decision["results"], strict=False)
    )


def episode_samples(decisions, outcome, table, mask, refused, *, skipped=None):
    """One run's samples -> list of {"kind", "decision", "visible", "hidden", "targets"}.

    `decisions`: the record's decision lines in order. `outcome`: "defeat" or "victory". `mask`: the
    observation mask; `refused`: the exception it raises on a raw state it will not read. A sample
    whose raw state the mask refuses is dropped and counted in the returned number (a failed reading
    is a fault, never replaced by a default). A `map` sample between sectors (no `here`) is skipped
    without being a fault and counted under `skipped[BETWEEN_SECTORS]` when `skipped` is provided.

    Targets, for a sample at decision t:
    - jumps_to_go: jumps made after t (to a beacon or to the next sector) before the run ends.
    - hull_change: hull at the end of this step minus hull at t, where the step ends at the next jump
      for a `map` sample and when the fight is over for a `fight` sample. A run lost before that counts
      as hull 0 (also when the crew died with hull left): losing the run loses the ship."""
    hulls, travels, fights, picked = [], [], [], []
    jumps, fight, key, begun, last, faults = 0, 0, None, 0, None, 0
    for index, decision in enumerate(decisions):
        raw = decision["raw"]
        enemy = raw.get("enemy")
        now = (raw["map"].get("here"), enemy["name"]) if enemy and enemy["hostile"] and not enemy["destroyed"] else None
        if now is not None and now != key:
            fight, begun, last = fight + 1, decision["frame"], None
        key = now
        hulls.append(raw["player"]["hull"])
        fights.append(fight if now is not None else 0)
        travels.append(_travelled(decision))
        kinds = []
        if _jumped(decision):
            kinds.append("map")
        if now is not None and (last is None or decision["frame"] - last >= FIGHT_STEP):
            kinds.append("fight")
            last = decision["frame"]
        if kinds:
            try:
                row = visible_row(mask(raw), jumps, decision["frame"] - begun if now is not None else 0)
            except refused:
                faults += len(kinds)
                kinds = []
        for kind in kinds:
            if kind == "map":
                try:
                    hidden = hidden_map(raw, table)
                except BetweenSectors:
                    if skipped is not None:
                        skipped[BETWEEN_SECTORS] = skipped.get(BETWEEN_SECTORS, 0) + 1
                    continue
            else:
                hidden = hidden_enemy(raw)
            picked.append({"kind": kind, "decision": index, "visible": row, "hidden": hidden})
        jumps += travels[-1]
    end = 0 if outcome == "defeat" else (hulls[-1] if hulls else 0)
    for sample in picked:
        at = sample["decision"]
        later = range(at + 1, len(hulls))
        if sample["kind"] == "map":
            stop = next((u for u in later if travels[u]), None)
        else:
            stop = next((u for u in later if fights[u] != fights[at]), None)
        sample["targets"] = {
            "jumps_to_go": float(sum(travels[at + 1 :])),
            "hull_change": float((end if stop is None else hulls[stop]) - hulls[at]),
        }
    return picked, faults
