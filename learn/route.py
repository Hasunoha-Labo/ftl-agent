"""Distance to the nearest visible exit and fleet-gated exploration routing, derived on CPU."""

import math
from collections import defaultdict, deque

import numpy as np

from learn.layout import KNOWN

FLEET_STEP_PX = 64.0
EXPLORE_MARGIN_THRESHOLD = 2
EXPLORE_FORWARD_PROGRESS_SCALE = 0.25
STORE_SCRAP_MIN = 30
STORE_HULL_MAX = 22


def _route(frame, schema, *, include_exit=False):
    """Return (progress by beacon record, at_exit). Link targets and 'here' are handles, not row indices."""

    def rows(kind):
        return np.flatnonzero(frame.kinds == schema.kind(kind))

    def value(row, name):
        slot = schema.fields[frame.kinds[row]].index(name)
        return frame.values[row, slot] if frame.states[row, slot] == KNOWN else None

    maps = rows("map")
    if len(maps) != 1:
        return {}, False
    world = maps[0]
    sector = value(world, "sector")
    if (
        sector is None
        or not 0 <= sector < 7
        or value(world, "open") != 1
        or value(world, "choosing_sector") != 0
        or value(world, "beacons_remembered") != 0
        or value(world, "locations") is None
    ):
        return {}, False

    beacons = {
        value(row, "id"): row for row in rows("beacon") if frame.owners[row] == world and value(row, "remembered") == 0
    }
    beacons.pop(None, None)
    here = beacons.get(value(world, "here"))
    current = set(beacons.values())
    distance = {row: 0 for row in current if value(row, "exit") == 1}
    if here is None or not distance:
        return {}, False
    at_exit = here in distance
    if at_exit and not include_exit:
        return {}, True

    # Breadth first from every exit, traversing only the reverse of each visible directed link.
    previous = defaultdict(list)
    for link in rows("link"):
        source = frame.owners[link]
        target = beacons.get(value(link, "target"))
        if source in current and target is not None and value(source, "links") is not None:
            previous[target].append(source)
    queue = deque(distance)
    while queue:
        target = queue.popleft()
        for source in previous[target]:
            if source not in distance:
                distance[source] = distance[target] + 1
                queue.append(source)
    if here not in distance:
        return {}, False
    return {row: distance[here] - steps for row, steps in distance.items()}, at_exit


def _progress(frame, schema, *, include_exit=False):
    """Return progress by beacon record. Link targets and 'here' are handles, not row indices."""
    return _route(frame, schema, include_exit=include_exit)[0]


def jump_progress(frames, schema, candidates):
    """Zero contribution for padding, other actions, and jumps of indeterminate progress."""
    out = np.zeros((len(frames), candidates), dtype=np.float32)
    if "link" in schema.kinds and "jump" in schema.acts:
        jump = schema.act("jump")
        for i, frame in enumerate(frames):
            jumps = np.flatnonzero(frame.acts == jump)
            if len(jumps):
                progress = _progress(frame, schema)
                for j in jumps:
                    out[i, j] = progress.get(frame.first[j], 0)
    return out


def exit_routing(frames, schema, candidates):
    """Exit-aware jump progress [B, C] and visible at-exit flag [B] for sectors 1..7."""
    progress_out = np.zeros((len(frames), candidates), dtype=np.float32)
    at_exit_out = np.zeros((len(frames),), dtype=np.float32)
    if {"map", "beacon", "link"}.issubset(schema.kinds):
        jump = schema.act("jump") if "jump" in schema.acts else None
        for i, frame in enumerate(frames):
            progress, at_exit = _route(frame, schema, include_exit=True)
            if at_exit:
                at_exit_out[i] = 1.0
            if jump is not None and progress:
                for j in np.flatnonzero(frame.acts == jump):
                    progress_out[i, j] = progress.get(frame.first[j], 0)
    return progress_out, at_exit_out


def _finite(val):
    return val is not None and math.isfinite(float(val))


def _nonneg_int(val):
    return val is not None and float(val).is_integer() and val >= 0


def _dx_remaining(row, value, fx, fy, radius):
    bx, by = value(row, "x"), value(row, "y")
    if not (_finite(bx) and _finite(by)):
        return None
    dy = abs(float(by) - fy)
    if dy >= radius:
        return float("inf")
    return float(bx) - (fx + math.sqrt(radius * radius - dy * dy))


def _safe_jumps(dx):
    if dx is None:
        return None
    if math.isinf(dx):
        return float("inf") if dx > 0.0 else -1
    return math.ceil(dx / FLEET_STEP_PX) - 1 if dx > 0.0 else -1


def _undirected_hops(rows, beacons, current, exit_row, here, frame, value):
    adj = defaultdict(set)
    outgoing_here = set()
    for link in rows("link"):
        src = frame.owners[link]
        dst = beacons.get(value(link, "target"))
        if src in current and dst is not None and value(src, "links") is not None:
            adj[src].add(dst)
            adj[dst].add(src)
            if src == here:
                outgoing_here.add(dst)
    hops = {exit_row: 0}
    queue = deque([exit_row])
    while queue:
        node = queue.popleft()
        for nb in adj[node]:
            if nb not in hops:
                hops[nb] = hops[node] + 1
                queue.append(nb)
    return hops, outgoing_here


def _fleet_gated_route(frame, schema):
    """Return (rush_progress_by_beacon, rush_at_exit, explore_beacons, explore_store_beacons)."""
    base_progress, base_at_exit = _route(frame, schema, include_exit=True)
    if not base_progress and not base_at_exit:
        return {}, False, set(), set()

    def rows(kind):
        return np.flatnonzero(frame.kinds == schema.kind(kind))

    def value(row, name):
        slot = schema.fields[frame.kinds[row]].index(name)
        return frame.values[row, slot] if frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship") if "player_ship" in schema.kinds else ()
    if len(ships) != 1:
        return base_progress, base_at_exit, set(), set()
    ship = ships[0]
    fuel = value(ship, "fuel")
    world = rows("map")[0]
    fx, fy, radius = value(world, "fleet.x"), value(world, "fleet.y"), value(world, "fleet.radius")
    if not (_nonneg_int(fuel) and _finite(fx) and _finite(fy) and _finite(radius) and float(radius) > 0.0):
        return base_progress, base_at_exit, set(), set()
    fx, fy, radius = float(fx), float(fy), float(radius)

    beacons = {
        value(row, "id"): row for row in rows("beacon") if frame.owners[row] == world and value(row, "remembered") == 0
    }
    beacons.pop(None, None)
    current = set(beacons.values())
    here = beacons.get(value(world, "here"))
    exits = [row for row in current if value(row, "exit") == 1]
    if here is None or len(exits) != 1:
        return base_progress, base_at_exit, set(), set()
    exit_row = exits[0]
    fjte = _safe_jumps(_dx_remaining(exit_row, value, fx, fy, radius))
    if fjte is None:
        return base_progress, base_at_exit, set(), set()

    hops, outgoing_here = _undirected_hops(rows, beacons, current, exit_row, here, frame, value)
    if here not in hops:
        return base_progress, base_at_exit, set(), set()

    def safe_unvisited(nb):
        if nb not in current or nb not in hops or value(nb, "visited") != 0 or value(nb, "fleet") != 0:
            return False
        dx_nb = _dx_remaining(nb, value, fx, fy, radius)
        return dx_nb is not None and dx_nb > FLEET_STEP_PX and (fjte - 1 - hops[nb]) >= 1

    hops_here = hops[here]
    m_here = fjte - hops_here
    at_exit = here == exit_row
    any_safe_unvisited = any(safe_unvisited(nb) for nb in outgoing_here)
    explore_mode = (
        m_here > EXPLORE_MARGIN_THRESHOLD
        and int(fuel) > hops_here + 1
        and ((not at_exit) or (int(fuel) > 2 and any_safe_unvisited))
    )
    explore_targets = {nb for nb in current if safe_unvisited(nb)}
    if not explore_mode or not explore_targets:
        return base_progress, base_at_exit, set(), set()

    scrap, hull = value(ship, "scrap"), value(ship, "hull")
    wants_store = (scrap is not None and scrap >= STORE_SCRAP_MIN) or (hull is not None and hull <= STORE_HULL_MAX)
    store_targets = {nb for nb in explore_targets if wants_store and value(nb, "store") == 1}
    return {}, False, explore_targets, store_targets


def fleet_gated_routing(frames, schema, candidates):
    """Fleet-gated exit progress [B, C], at-exit flag [B], and explore routing signals [B, C, 2]."""
    progress_out = np.zeros((len(frames), candidates), dtype=np.float32)
    at_exit_out = np.zeros((len(frames),), dtype=np.float32)
    explore_out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    if {"map", "beacon", "link"}.issubset(schema.kinds):
        jump = schema.act("jump") if "jump" in schema.acts else None
        for i, frame in enumerate(frames):
            progress, at_exit, explore_targets, store_targets = _fleet_gated_route(frame, schema)
            if at_exit:
                at_exit_out[i] = 1.0
            if jump is not None and (progress or explore_targets):
                for j in np.flatnonzero(frame.acts == jump):
                    target = frame.first[j]
                    if progress:
                        progress_out[i, j] = progress.get(target, 0)
                    if target in explore_targets:
                        explore_out[i, j, 0] = 1.0
                    if target in store_targets:
                        explore_out[i, j, 1] = 1.0
    return progress_out, at_exit_out, explore_out


def _fleet_safe_route(frame, schema):
    """Return (base_progress, base_at_exit, explore_targets, store_targets, fleet_avoid_targets)."""
    base_progress, base_at_exit = _route(frame, schema, include_exit=True)
    if not base_progress and not base_at_exit:
        return {}, False, set(), set(), set()

    def rows(kind):
        return np.flatnonzero(frame.kinds == schema.kind(kind))

    def value(row, name):
        slot = schema.fields[frame.kinds[row]].index(name)
        return frame.values[row, slot] if frame.states[row, slot] == KNOWN else None

    world = rows("map")[0]
    beacons = {
        value(row, "id"): row for row in rows("beacon") if frame.owners[row] == world and value(row, "remembered") == 0
    }
    beacons.pop(None, None)
    current = set(beacons.values())
    here = beacons.get(value(world, "here"))
    if here is None:
        return base_progress, base_at_exit, set(), set(), set()

    outgoing_here = set()
    if value(here, "links") is not None:
        for link in rows("link"):
            if frame.owners[link] == here:
                dst = beacons.get(value(link, "target"))
                if dst is not None and dst != here:
                    outgoing_here.add(dst)

    fleet_targets = {nb for nb in outgoing_here if value(nb, "fleet") == 1}
    has_non_fleet = any(value(nb, "fleet") == 0 for nb in outgoing_here)
    fleet_avoid_targets = fleet_targets if (fleet_targets and has_non_fleet) else set()

    ships = rows("player_ship") if "player_ship" in schema.kinds else ()
    if len(ships) != 1:
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets
    ship = ships[0]
    fuel = value(ship, "fuel")
    fx, fy, radius = value(world, "fleet.x"), value(world, "fleet.y"), value(world, "fleet.radius")
    if not (_nonneg_int(fuel) and _finite(fx) and _finite(fy) and _finite(radius) and float(radius) > 0.0):
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets
    fx, fy, radius = float(fx), float(fy), float(radius)

    exits = [row for row in current if value(row, "exit") == 1]
    if len(exits) != 1:
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets
    exit_row = exits[0]
    fjte = _safe_jumps(_dx_remaining(exit_row, value, fx, fy, radius))
    if fjte is None:
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets

    hops, _ = _undirected_hops(rows, beacons, current, exit_row, here, frame, value)
    if here not in hops:
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets

    def safe_unvisited(nb):
        if nb not in current or nb not in hops or value(nb, "visited") != 0 or value(nb, "fleet") != 0:
            return False
        dx_nb = _dx_remaining(nb, value, fx, fy, radius)
        return dx_nb is not None and dx_nb > FLEET_STEP_PX and (fjte - 1 - hops[nb]) >= 1

    hops_here = hops[here]
    m_here = fjte - hops_here
    at_exit = here == exit_row
    explore_targets = {
        nb for nb in outgoing_here if safe_unvisited(nb) and nb in base_progress and base_progress[nb] >= 0
    }
    if at_exit or m_here <= EXPLORE_MARGIN_THRESHOLD or int(fuel) <= hops_here + 1 or not explore_targets:
        return base_progress, base_at_exit, set(), set(), fleet_avoid_targets

    scrap, hull = value(ship, "scrap"), value(ship, "hull")
    wants_store = (scrap is not None and scrap >= STORE_SCRAP_MIN) or (hull is not None and hull <= STORE_HULL_MAX)
    store_targets = {nb for nb in explore_targets if wants_store and value(nb, "store") == 1}
    return base_progress, base_at_exit, explore_targets, store_targets, fleet_avoid_targets


def fleet_safe_routing(frames, schema, candidates):
    """Fleet-safe exit progress [B, C], at-exit [B], explore [B, C, 2], and fleet-avoid [B, C] signals."""
    progress_out = np.zeros((len(frames), candidates), dtype=np.float32)
    at_exit_out = np.zeros((len(frames),), dtype=np.float32)
    explore_out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    fleet_avoid_out = np.zeros((len(frames), candidates), dtype=np.float32)
    if {"map", "beacon", "link"}.issubset(schema.kinds):
        jump = schema.act("jump") if "jump" in schema.acts else None
        for i, frame in enumerate(frames):
            progress, at_exit, explore_targets, store_targets, fleet_avoid_targets = _fleet_safe_route(frame, schema)
            if at_exit:
                at_exit_out[i] = 1.0
            if jump is not None and (progress or explore_targets or fleet_avoid_targets):
                for j in np.flatnonzero(frame.acts == jump):
                    target = frame.first[j]
                    if progress:
                        progress_out[i, j] = progress.get(target, 0)
                    if target in explore_targets:
                        explore_out[i, j, 0] = 1.0
                    if target in store_targets:
                        explore_out[i, j, 1] = 1.0
                    if target in fleet_avoid_targets:
                        fleet_avoid_out[i, j] = 1.0
    return progress_out, at_exit_out, explore_out, fleet_avoid_out


def survival_economy_routing(frames, schema, candidates):
    """Balanced v16 routing: scales positive jump progress to +0.25 in Explore mode, full {+1,0,-1} in Rush mode."""
    progress_out = np.zeros((len(frames), candidates), dtype=np.float32)
    at_exit_out = np.zeros((len(frames),), dtype=np.float32)
    explore_out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    fleet_avoid_out = np.zeros((len(frames), candidates), dtype=np.float32)
    if {"map", "beacon", "link"}.issubset(schema.kinds):
        jump = schema.act("jump") if "jump" in schema.acts else None
        for i, frame in enumerate(frames):
            progress, at_exit, explore_targets, store_targets, fleet_avoid_targets = _fleet_safe_route(frame, schema)
            if at_exit:
                at_exit_out[i] = 1.0
            explore_active = bool(explore_targets)
            if jump is not None and (progress or explore_targets or fleet_avoid_targets):
                for j in np.flatnonzero(frame.acts == jump):
                    target = frame.first[j]
                    if progress:
                        raw_p = progress.get(target, 0)
                        if explore_active and raw_p > 0:
                            progress_out[i, j] = EXPLORE_FORWARD_PROGRESS_SCALE * raw_p
                        else:
                            progress_out[i, j] = raw_p
                    if target in explore_targets:
                        explore_out[i, j, 0] = 1.0
                    if target in store_targets:
                        explore_out[i, j, 1] = 1.0
                    if target in fleet_avoid_targets:
                        fleet_avoid_out[i, j] = 1.0
    return progress_out, at_exit_out, explore_out, fleet_avoid_out
