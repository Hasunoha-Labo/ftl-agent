"""Visible crew orders: system repairs, oxygen response, helm protection, medbay healing, and v14 tactical signals."""

import math
from collections import defaultdict, deque

import numpy as np
from ftlenv import shape, visible

from learn.layout import GLOBAL, KNOWN

SHIELDS, ENGINES, OXYGEN, WEAPONS, DRONES, MEDBAY, PILOT, DOORS, CLONEBAY, HACKING = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    13,
    15,
)  # Visible player system IDs.
DRONE_PARTS_STORE_KIND = shape.STORE_KINDS.index("drone_parts")
REPAIR_STORE_KINDS = frozenset((shape.STORE_KINDS.index("repair"), shape.STORE_KINDS.index("repair_all")))
FUEL_STORE_KIND = shape.STORE_KINDS.index("fuel")
MISSILES_STORE_KIND = shape.STORE_KINDS.index("missiles")
WEAPON_STORE_KIND = shape.STORE_KINDS.index("weapon")
SYSTEM_STORE_KIND = shape.STORE_KINDS.index("system")
ION_STORM_SHED_SYSTEMS = (MEDBAY, SHIELDS, DRONES, WEAPONS)
HEALTH_BAR = visible.HEALTH_BAR
OXYGEN_LOW_STRIPE = 2  # Visible oxygen <= 2 corresponds to <= 5% red-striped floor (visible._oxygen).
TILE_PIXELS = 35
PRE_JUMP_BEACON_LIMIT_MIN = 3600  # 60 seconds at 60 FPS.
LOOT_WAIT_MIN_HULL = 5
LOOT_WAIT_MIN_OXYGEN = 35.0
LOOT_WAIT_MIN_CREW_HB = 11  # strictly > 10
LOOT_WAIT_MIN_REQUESTS = 11  # strictly > 10
LOOT_WAIT_MIN_BEACON = PRE_JUMP_BEACON_LIMIT_MIN + 1  # strictly > 3600
_LOOT_WAIT_KINDS = frozenset(
    (
        GLOBAL,
        "player_ship",
        "enemy_ship",
        "player_room",
        "system",
        "crew",
        "projectile",
        "dialog",
        "option",
        "map",
        "beacon",
    )
)


def _integer(n, minimum):
    return n is not None and float(n).is_integer() and n >= minimum


def _is_bool(n):
    return n is not None and (n == 0 or n == 1)


def _unique_system(systems, system_id, value):
    found = [s for s in systems if value(s, "id") == system_id]
    return found[0] if len(found) == 1 else None


def _broken_oxygen(systems, value):
    life = _unique_system(systems, OXYGEN, value)
    if life is not None and value(life, "health") == 0 and _integer(value(life, "room"), 0):
        return life
    return None


def _damaged_rooms(systems, own_room, value):
    damaged = set()
    for system in systems:
        room = own_room(system)
        health, maximum = value(system, "health"), value(system, "max_health")
        if room is not None and _integer(health, 0) and _integer(maximum, 1) and health < maximum:
            damaged.add(room)
    return damaged


def _pilot(systems, crew, value):
    helm = _unique_system(systems, PILOT, value)
    if helm is None or not _integer(value(helm, "manned"), 1):
        return None
    room = value(helm, "room")
    if not _integer(room, 0):
        return None
    seated = [c for c in crew if value(c, "drone") == 0 and value(c, "room") == room]
    if any(value(c, "manning") is None for c in seated):
        return None
    pilots = [c for c in seated if value(c, "manning") == 1]
    return pilots[0] if len(pilots) == 1 else None


def _known_noncombat(ship, enemies, value):
    """Conservative visible noncombat check: returns False while jumping != 0 or when combat flags are unknown."""
    if value(ship, "jumping") != 0 or value(ship, "intruder_alert") != 0:
        return False
    if len(enemies) == 0:
        return True
    if len(enemies) != 1:
        return False
    hostile = value(enemies[0], "hostile")
    destroyed = value(enemies[0], "destroyed")
    return _is_bool(hostile) and _is_bool(destroyed) and (hostile == 0 or destroyed == 1)


def _room_not_visibly_hazardous(room, sys_row, value):
    oxygen = value(room, "oxygen")
    return (
        value(sys_row, "on_fire") != 1
        and value(sys_row, "breached") != 1
        and value(room, "burning") != 1
        and not _integer(value(room, "breaches"), 1)
        and (oxygen is None or oxygen > OXYGEN_LOW_STRIPE)
    )


def _room_visibly_safe(room, sys_row, value):
    oxygen = value(room, "oxygen")
    return (
        value(sys_row, "on_fire") == 0
        and value(sys_row, "breached") == 0
        and value(room, "burning") == 0
        and value(room, "breaches") == 0
        and oxygen is not None
        and oxygen > OXYGEN_LOW_STRIPE
    )


def _room_tiles(room, value):
    w, h = value(room, "w"), value(room, "h")
    if not (_integer(w, TILE_PIXELS) and _integer(h, TILE_PIXELS)):
        return None
    wi, hi = int(w), int(h)
    if wi % TILE_PIXELS != 0 or hi % TILE_PIXELS != 0:
        return None
    return (wi // TILE_PIXELS) * (hi // TILE_PIXELS)


def _needs_heal_bar(hb, hb_ok, known_noncombat):
    return hb_ok and (hb <= 24 or (known_noncombat and hb <= 39))


def _still_healing_bar(hb, hb_ok, known_noncombat):
    return hb_ok and (hb <= 34 or (known_noncombat and hb <= 44))


def _scan_roster(ship, crew, marks, own_room, value, counts_ok):
    occupied = set()
    human_occupied = set()
    human_count_by_room = {}
    senders = {}
    complete = counts_ok
    count = 0
    for member in crew:
        room = own_room(member)
        drone = value(member, "drone")
        if value(member, "ship") != 0 or room is None or not _is_bool(drone):
            complete = False
            continue
        occupied.add(room)
        if drone == 0:
            count += 1
            human_occupied.add(room)
            human_count_by_room[room] = human_count_by_room.get(room, 0) + 1
            if value(member, "controllable") == 1:
                senders[member] = room

    if value(ship, "crew_count") != count or value(ship, "destinations") != len(marks):
        complete = False
    inbound = set()
    inbound_counts = {}
    counts_complete = True
    for mark in marks:
        room = own_room(mark)
        if room is None:
            complete = False
        inbound.add(room)
        mark_count = value(mark, "count")
        if not _integer(mark_count, 1):
            counts_complete = False
        elif room is not None:
            inbound_counts[room] = inbound_counts.get(room, 0) + int(mark_count)
    return occupied, human_occupied, human_count_by_room, senders, inbound, inbound_counts, complete, counts_complete


def _survival_signals(
    frame,
    ship,
    rooms,
    crew,
    systems,
    enemies,
    moves,
    recalls,
    saves,
    own_room,
    value,
    oxygen,
    damaged,
    roster,
    survival,
):
    occupied, human_occupied, human_count_by_room, senders, inbound, inbound_counts, complete, counts_complete = roster
    known_noncombat = _known_noncombat(ship, enemies, value)

    helm_sys = _unique_system(systems, PILOT, value)
    helm_room = own_room(helm_sys) if helm_sys is not None and _integer(value(helm_sys, "health"), 1) else None
    helm = helm_sys if helm_room is not None else None

    med_sys = _unique_system(systems, MEDBAY, value)
    med_ok = (
        med_sys is not None
        and _integer(value(med_sys, "health"), 1)
        and _integer(value(med_sys, "power"), 1)
        and value(med_sys, "functioning") == 1
        and value(med_sys, "hack") == 0
    )
    med_room = own_room(med_sys) if med_ok else None
    med = med_sys if med_room is not None else None

    med_stay_ok = med is not None and _room_visibly_safe(med_room, med, value)
    med_enter_base = med is not None and _room_not_visibly_hazardous(med_room, med, value)
    med_tiles = _room_tiles(med_room, value) if med is not None else None
    med_has_space = (
        complete
        and counts_complete
        and med_tiles is not None
        and human_count_by_room.get(med_room, 0) + inbound_counts.get(med_room, 0) < med_tiles
    )
    med_enter_ok = med_enter_base and med_has_space
    med_inbound = inbound_counts.get(med_room, 0) if med_room is not None else 0
    med_room_usable = med is not None and med_tiles is not None and human_count_by_room.get(med_room, 0) < med_tiles
    med_active = (
        med_enter_base and med_room_usable and (med_has_space or (complete and counts_complete and med_room in inbound))
    )

    sender_info = {}
    retreat_members = set()
    retreat_exempt_members = set()
    staff_members = set()
    for member, source in senders.items():
        hb = value(member, "health_bar")
        hb_ok = _integer(hb, 1)
        not_repairing = value(member, "repairing") == 0
        not_fighting = value(member, "fighting") == 0
        needs = _needs_heal_bar(hb, hb_ok, known_noncombat)
        healing = _still_healing_bar(hb, hb_ok, known_noncombat)
        can_retreat_health = needs and (not_repairing or (hb_ok and hb <= 15))
        if source != med_room and can_retreat_health:
            if med_enter_ok:
                retreat_members.add(member)
            if med_active:
                retreat_exempt_members.add(member)
        if (
            source != helm_room
            and not_repairing
            and not_fighting
            and not (med_stay_ok and source == med_room and healing)
            and not (med_active and needs)
        ):
            staff_members.add(member)
        sender_info[member] = (source, healing)

    if len(saves) and helm is not None and value(helm, "manned") == 0:
        survival[saves, 2] = 1

    if len(recalls) and (
        (
            med_stay_ok
            and any(
                value(c, "drone") == 0
                and value(c, "ship") == 0
                and value(c, "mind_controlled") == 0
                and own_room(c) == med_room
                and _still_healing_bar(value(c, "health_bar"), _integer(value(c, "health_bar"), 1), known_noncombat)
                for c in crew
            )
        )
        or (complete and counts_complete and med_enter_base and med_room in inbound and bool(retreat_exempt_members))
    ):
        survival[recalls, 5] = 1

    if not len(moves):
        return

    broken_o2_pending = oxygen is not None and oxygen not in occupied
    damaged_inbound = sum(inbound_counts.get(r, 0) for r in damaged) if counts_complete else 0
    can_staff_helm = (
        complete
        and counts_complete
        and helm is not None
        and value(helm, "manned") == 0
        and helm_room not in human_occupied
        and helm_room not in inbound
        and _room_not_visibly_hazardous(helm_room, helm, value)
        and not (broken_o2_pending and oxygen in inbound)
        and len(staff_members) > damaged_inbound + int(broken_o2_pending)
    )
    can_abandon_helm = (
        complete
        and helm is not None
        and human_count_by_room.get(helm_room, 0) == 1
        and _room_visibly_safe(helm_room, helm, value)
        and value(ship, "intruder_alert") == 0
    )
    can_dispatch_medbay = med_enter_ok and med_inbound < len(retreat_members)

    for index in moves:
        member, target = frame.first[index], frame.second[index]
        if member not in senders or target not in rooms:
            continue
        source, healing = sender_info[member]
        if can_staff_helm and target == helm_room and member in staff_members:
            survival[index, 0] = 1
        if (
            can_abandon_helm
            and source == helm_room
            and target != helm_room
            and target not in damaged
            and value(target, "burning") != 1
            and not (target == med_room and member in retreat_exempt_members)
        ):
            survival[index, 1] = 1
        if can_dispatch_medbay and target == med_room and member in retreat_members:
            survival[index, 3] = 1
        if med_stay_ok and source == med_room and target != med_room and healing and target != oxygen:
            survival[index, 4] = 1


def _signals(frame, kind_ids, slot_maps, moves, recalls, saves, out, response, survival):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    crew, systems = rows("crew"), rows("system")

    def own_room(row):
        room = frame.owners[row]
        handle = value(row, "room")
        return room if room in rooms and handle is not None and handle == value(room, "id") else None

    life = _broken_oxygen(systems, value)
    oxygen = own_room(life) if life is not None else None
    # A repair in progress is visible even if other crew or orders are unknown.
    if life is not None and any(
        value(c, "drone") == 0
        and value(c, "ship") == 0
        and value(c, "room") == value(life, "room")
        and value(c, "repairing") == 1
        for c in crew
    ):
        response[recalls, 1] = 1

    counts_ok = all(
        value(ship, key) == len(items) for key, items in (("rooms", rooms), ("crew", crew), ("systems", systems))
    )
    damaged = _damaged_rooms(systems, own_room, value)
    # A mark belongs to its room, falling back to its ship if the room is missing.
    marks = [r for r in rows("destination") if frame.owners[r] in rooms or frame.owners[r] == ship]
    roster = _scan_roster(ship, crew, marks, own_room, value, counts_ok)
    occupied, _, _, senders, inbound, _, complete, counts_complete = roster

    if counts_ok and (damaged or oxygen is not None):
        # Only an unambiguous roster and visible orders can establish an empty destination.
        # A departure from a known repair can be seen independently of either condition.
        targets = damaged - occupied - inbound if complete else set()
        for index in moves:
            member, target = frame.first[index], frame.second[index]
            if member in senders and target in rooms:
                source = senders[member]
                out[index, 0] = target in targets
                out[index, 1] = source != target and source in damaged and value(member, "repairing") == 1

        if complete and oxygen is not None and oxygen not in occupied:
            if oxygen in inbound:
                if counts_complete:
                    response[recalls, 1] = 1
            elif _integer(value(life, "max_health"), 1):
                dispatch = [i for i in moves if out[i, 0] and frame.second[i] == oxygen]
                response[dispatch, 0] = 1
                if len(dispatch) >= 2:
                    pilot = _pilot(systems, crew, value)
                    for i in dispatch:
                        response[i, 2] = frame.first[i] == pilot

    _survival_signals(
        frame,
        ship,
        rooms,
        crew,
        systems,
        rows("enemy_ship"),
        moves,
        recalls,
        saves,
        own_room,
        value,
        oxygen,
        damaged,
        roster,
        survival,
    )


def all_crew_signals(frames, schema, candidates):
    """Visible repair, oxygen, and crew survival markers in candidate order."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    response = np.zeros((len(frames), candidates, 3), dtype=np.float32)
    survival = np.zeros((len(frames), candidates, 6), dtype=np.float32)
    if "destination" in schema.kinds and "move" in schema.acts:
        move = schema.act("move")
        recall = schema.act("return_stations") if "return_stations" in schema.acts else None
        save = schema.act("save_stations") if "save_stations" in schema.acts else None
        slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
        kind_ids = {
            name: schema.kind(name)
            for name in ("player_ship", "enemy_ship", "player_room", "crew", "system", "destination")
            if name in schema.kinds
        }
        empty = np.empty(0, dtype=np.intp)
        for i, frame in enumerate(frames):
            moves = np.flatnonzero(frame.acts == move)
            recalls = np.flatnonzero(frame.acts == recall) if recall is not None else empty
            saves = np.flatnonzero(frame.acts == save) if save is not None else empty
            if len(moves) or len(recalls) or len(saves):
                _signals(frame, kind_ids, slot_maps, moves, recalls, saves, out[i], response[i], survival[i])
    return out, response, survival


def crew_signals(frames, schema, candidates):
    """Visible repair markers and oxygen markers (dispatch, recall, pilot) in candidate order."""
    repair, oxygen, _ = all_crew_signals(frames, schema, candidates)
    return repair, oxygen


def crew_survival_signals(frames, schema, candidates):
    """Six visible crew survival markers (helm protection and medbay healing) in candidate order."""
    return all_crew_signals(frames, schema, candidates)[2]


def repair_signals(frames, schema, candidates):
    """Two independent markers per own-ship move. Both can apply to the same order."""
    return all_crew_signals(frames, schema, candidates)[0]


def _spare_power_available(ship, value):
    """Storm- and battery-safe spare power check matching ftlenv.bars.Bars._take."""
    r_max = value(ship, "reactor.max")
    r_used = value(ship, "reactor.used")
    b_max = value(ship, "reactor.battery_max")
    b_used = value(ship, "reactor.battery")
    return (
        _integer(r_max, 0)
        and _integer(r_used, 0)
        and _integer(b_max, 0)
        and _integer(b_used, 0)
        and (r_max - r_used) + (b_max - b_used) >= 1
        and (r_max > r_used or b_max > b_used)
    )


def _ship_clean_for_airlocks(frame, ship, rooms, systems, crew, anon_crew, value):
    """True only when every player room is visible and free of fire, boarders, and mind-controlled own crew."""
    if not (
        len(rooms) >= 1
        and value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "crew") == len(crew)
        and value(ship, "intruder_alert") == 0
        and value(ship, "boarders") == 0
        and value(ship, "boarders_complete") == 1
    ):
        return False
    if any(frame.owners[r] == ship or frame.owners[r] in rooms for r in anon_crew):
        return False
    for member in crew:
        drone = value(member, "drone")
        on_ship = value(member, "ship")
        if not _is_bool(drone) or on_ship is None:
            return False
        if drone == 0 and on_ship == 0 and value(member, "mind_controlled") != 0:
            return False
    if not all(value(r, "visible") == 1 and value(r, "fires") == 0 and value(r, "burning") == 0 for r in rooms):
        return False
    return all(value(s, "on_fire") == 0 for s in systems)


def _doors_will_vent(ship, doors, airlocks, value):
    """True when pressing open_all will vent through an already-open airlock or trigger a 2nd-press airlock open."""
    if value(ship, "doors") != len(doors) or value(ship, "airlocks") != len(airlocks) or not airlocks:
        return False
    for a in airlocks:
        drawn = value(a, "drawn")
        if not (
            _is_bool(value(a, "hacked"))
            and _is_bool(value(a, "locked_down"))
            and _integer(drawn, 0)
            and drawn in (0, 1, 2)
        ):
            return False
    if any(value(a, "setting") == 1 or value(a, "drawn") in (1, 2) for a in airlocks):
        return True
    for d in doors:
        hacked = value(d, "hacked")
        if not (_is_bool(hacked) and _is_bool(value(d, "locked_down"))):
            return False
        if hacked == 1:
            continue  # Ship::ManipulateAllDoors (0x4a4c8c) skips iHacked > 0
        if value(d, "setting") != 1:
            return False  # Unhacked closed, locked_down (setting=None), or forced_open (setting=None)
    return any(
        value(a, "setting") == 0
        or ((value(a, "hacked") == 1 or value(a, "locked_down") == 1) and value(a, "drawn") == 0)
        for a in airlocks
    )


def _atmosphere_frame_signals(frame, kind_ids, slot_maps, power_ups, power_downs, airlock_opens, open_alls, out):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    systems = rows("system")

    if len(power_ups) or len(power_downs):
        o2 = _unique_system(systems, OXYGEN, value)
        if (
            o2 is not None
            and _integer(value(o2, "health"), 1)
            and value(o2, "ion_locks") == 0
            and value(o2, "hack") == 0
        ):
            if (
                len(power_ups)
                and value(o2, "power") == 0
                and value(o2, "battery_power") == 0
                and value(o2, "bonus_power") == 0
                and value(o2, "effective_power") == 0
                and _integer(value(o2, "max_power"), 1)
                and _integer(value(o2, "capacity"), 1)
                and _integer(value(o2, "power_cap"), 1)
                and _spare_power_available(ship, value)
            ):
                for index in power_ups:
                    if frame.first[index] == o2:
                        out[index, 0] = 1
            if (
                len(power_downs)
                and value(o2, "effective_power") == 1
                and value(o2, "bonus_power") == 0
                and _integer(value(o2, "power"), 0)
                and _integer(value(o2, "battery_power"), 0)
                and (value(o2, "power") + value(o2, "battery_power")) == 1
            ):
                for index in power_downs:
                    if frame.first[index] == o2:
                        out[index, 1] = 1

    if len(airlock_opens) or len(open_alls):
        rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
        if _ship_clean_for_airlocks(frame, ship, rooms, systems, rows("crew"), rows("anon_crew"), value):
            if len(airlock_opens):
                out[airlock_opens, 2] = 1
            if len(open_alls):
                doors = [r for r in rows("door") if frame.owners[r] == ship]
                airlocks = [r for r in rows("airlock") if frame.owners[r] == ship]
                if _doors_will_vent(ship, doors, airlocks, value):
                    out[open_alls, 2] = 1


def atmosphere_safety_signals(frames, schema, candidates):
    """Three visible atmosphere safety markers (repower_o2, depower_o2, gratuitous_airlock_open)."""
    out = np.zeros((len(frames), candidates, 3), dtype=np.float32)
    act_ids = {
        name: schema.act(name) for name in ("power_up", "power_down", "airlock_open", "open_all") if name in schema.acts
    }
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in ("player_ship", "player_room", "system", "crew", "anon_crew", "door", "airlock")
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    p_up = act_ids.get("power_up")
    p_down = act_ids.get("power_down")
    a_open = act_ids.get("airlock_open")
    o_all = act_ids.get("open_all")
    for i, frame in enumerate(frames):
        power_ups = np.flatnonzero(frame.acts == p_up) if p_up is not None else empty
        power_downs = np.flatnonzero(frame.acts == p_down) if p_down is not None else empty
        airlock_opens = np.flatnonzero(frame.acts == a_open) if a_open is not None else empty
        open_alls = np.flatnonzero(frame.acts == o_all) if o_all is not None else empty
        if len(power_ups) or len(power_downs) or len(airlock_opens) or len(open_alls):
            _atmosphere_frame_signals(
                frame, kind_ids, slot_maps, power_ups, power_downs, airlock_opens, open_alls, out[i]
            )
    return out


def _ship_visibly_clean_for_dark_airlocks(frame, ship, rooms, systems, crew, anon_crew, value):
    """True when no fire, boarder, or mind-controlled own crew is visible; allows dark rooms."""
    if not (
        len(rooms) >= 1
        and value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "crew") == len(crew)
        and value(ship, "intruder_alert") == 0
        and value(ship, "boarders") == 0
    ):
        return False
    if any(frame.owners[r] == ship or frame.owners[r] in rooms for r in anon_crew):
        return False
    for member in crew:
        drone = value(member, "drone")
        on_ship = value(member, "ship")
        if not _is_bool(drone) or on_ship is None:
            return False
        if drone == 0 and on_ship == 0 and value(member, "mind_controlled") != 0:
            return False
    for room in rooms:
        vis = value(room, "visible")
        if not _is_bool(vis):
            return False
        fires, burning = value(room, "fires"), value(room, "burning")
        if vis == 1:
            if fires != 0 or burning != 0:
                return False
        elif fires not in (None, 0) or burning not in (None, 0):
            return False
    return all(value(s, "on_fire") in (None, 0) for s in systems)


def _dark_airlock_frame_signals(frame, kind_ids, slot_maps, airlock_opens, open_alls, out):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    if not _ship_visibly_clean_for_dark_airlocks(
        frame, ship, rooms, rows("system"), rows("crew"), rows("anon_crew"), value
    ):
        return
    if len(airlock_opens):
        out[airlock_opens] = 1
    if len(open_alls):
        doors = [r for r in rows("door") if frame.owners[r] == ship]
        airlocks = [r for r in rows("airlock") if frame.owners[r] == ship]
        if _doors_will_vent(ship, doors, airlocks, value):
            out[open_alls] = 1


def dark_clean_airlock_signals(frames, schema, candidates):
    """Visibly-clean airlock_open and venting open_all marker [B, C] allowing dark rooms."""
    out = np.zeros((len(frames), candidates), dtype=np.float32)
    act_ids = {name: schema.act(name) for name in ("airlock_open", "open_all") if name in schema.acts}
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in ("player_ship", "player_room", "system", "crew", "anon_crew", "door", "airlock")
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    a_open = act_ids.get("airlock_open")
    o_all = act_ids.get("open_all")
    for i, frame in enumerate(frames):
        airlock_opens = np.flatnonzero(frame.acts == a_open) if a_open is not None else empty
        open_alls = np.flatnonzero(frame.acts == o_all) if o_all is not None else empty
        if len(airlock_opens) or len(open_alls):
            _dark_airlock_frame_signals(frame, kind_ids, slot_maps, airlock_opens, open_alls, out[i])
    return out


def o2_broken_flags(frames, schema):
    """Visible broken-oxygen flag [B]: 1.0 iff single player_ship has oxygen system with KNOWN health == 0."""
    out = np.zeros((len(frames),), dtype=np.float32)
    if "player_ship" not in schema.kinds or "system" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    ps_kind = schema.kind("player_ship")
    sys_kind = schema.kind("system")
    for i, frame in enumerate(frames):
        if int(np.count_nonzero(frame.kinds == ps_kind)) != 1:
            continue
        systems = np.flatnonzero(frame.kinds == sys_kind)
        if not len(systems):
            continue

        def value(row, field, f=frame):
            slot = slot_maps[f.kinds[row]].get(field)
            return f.values[row, slot] if slot is not None and f.states[row, slot] == KNOWN else None

        life = _unique_system(systems, OXYGEN, value)
        if life is not None and value(life, "health") == 0:
            out[i] = 1.0
    return out


def _storm_free_spare_power(frame, ship, global_kind, value):
    """Visible spare power (reactor + battery) iff storm is KNOWN 0 and reactor is unthrottled."""
    if global_kind is None:
        return None
    globals_ = np.flatnonzero(frame.kinds == global_kind)
    if len(globals_) != 1 or value(globals_[0], "hazards.storm") != 0:
        return None
    r_max = value(ship, "reactor.max")
    r_used = value(ship, "reactor.used")
    b_max = value(ship, "reactor.battery_max")
    b_used = value(ship, "reactor.battery")
    r_inst = value(ship, "reactor.installed")
    if not (
        _integer(r_max, 0)
        and _integer(r_used, 0)
        and _integer(b_max, 0)
        and _integer(b_used, 0)
        and _integer(r_inst, 0)
        and r_max == r_inst
    ):
        return None
    spare = int(r_max - r_used) + int(b_max - b_used)
    if spare < 1 or not (r_max > r_used or b_max > b_used):
        return None
    return spare


def _armament_power_info(ship, sys_row, items, ship_count_field, value):
    """Return (max_unpowered_need, free_sys_bars, unpowered_needs_by_row) or None if incomplete/unknown."""
    if value(ship, ship_count_field) != len(items):
        return None
    if not items:
        return 0, 0, {}
    if sys_row is None:
        return None
    sys_eff = value(sys_row, "effective_power")
    sys_pow = value(sys_row, "power")
    sys_bat = value(sys_row, "battery_power")
    if not (_integer(sys_eff, 0) and _integer(sys_pow, 0) and _integer(sys_bat, 0)):
        return None
    sum_powered_total = 0
    sum_powered_need = 0
    max_unpowered = 0
    unpowered_needs = {}
    for row in items:
        item_p = value(row, "power")
        item_bp = value(row, "bonus_power")
        powered = value(row, "powered")
        if not (_integer(item_p, 0) and _integer(item_bp, 0) and _is_bool(powered)):
            return None
        need = max(0, int(item_p) - int(item_bp))
        if powered == 1:
            sum_powered_total += int(item_p)
            sum_powered_need += need
        else:
            max_unpowered = max(max_unpowered, need)
            unpowered_needs[row] = need
    free_bars = max(0, int(sys_pow) + int(sys_bat) - sum_powered_need)
    free_eff = max(0, int(sys_eff) - sum_powered_total)
    return max_unpowered, min(free_bars, free_eff), unpowered_needs


def _weapon_missiles_ready(ship, weapon_row, value):
    w_mis = value(weapon_row, "missiles")
    if not _integer(w_mis, 0):
        return False
    return w_mis == 0 or _integer(value(ship, "missiles"), 1)


def _weapons_room_ok(ship, wep_row, wep_info, value):
    """True when no missile-eligible unpowered weapon that fits in max_power is blocked by weapons-system capacity."""
    _, free_wep, unpowered_needs = wep_info
    if not unpowered_needs:
        return True
    if wep_row is None:
        return False
    wep_mp = value(wep_row, "max_power")
    wep_eff = value(wep_row, "effective_power")
    if not (_integer(wep_mp, 0) and _integer(wep_eff, 0)):
        return False
    wep_room_cap = int(wep_mp) - int(wep_eff) + free_wep
    ship_mis = value(ship, "missiles")
    for row, need in unpowered_needs.items():
        if need <= wep_room_cap or need > int(wep_mp):
            continue
        w_mis = value(row, "missiles")
        if not _integer(w_mis, 0):
            return False
        if w_mis > 0:
            if _integer(ship_mis, 0) and int(ship_mis) == 0:
                continue
            if not _integer(ship_mis, 1):
                return False
        return False
    return True


def _can_repower_shields(sh_row, spare, value):
    if sh_row is None or value(sh_row, "ion_locks") != 0 or value(sh_row, "hack") != 0:
        return False
    fields = (
        value(sh_row, "health"),
        value(sh_row, "max_power"),
        value(sh_row, "capacity"),
        value(sh_row, "power_cap"),
        value(sh_row, "power"),
        value(sh_row, "bonus_power"),
        value(sh_row, "battery_power"),
    )
    if not all(_integer(v, 0) for v in fields):
        return False
    sh_h, sh_mp, sh_cap, sh_pc, sh_p, sh_bp, sh_bat = (int(v) for v in fields)
    sh_cur = sh_p + sh_bp + sh_bat
    sh_lim = min(2, sh_h, sh_mp, sh_cap, sh_pc)
    return sh_lim >= 2 and sh_cur < sh_lim and spare >= sh_lim - sh_cur


def _spare_power_frame_signals(frame, kind_ids, slot_maps, power_ups, power_downs, wep_ons, wep_offs, out):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    systems = rows("system")
    if value(ship, "systems") != len(systems):
        return
    spare = _storm_free_spare_power(frame, ship, kind_ids.get(GLOBAL), value)
    if spare is None:
        return

    non_combat = _known_noncombat(ship, rows("enemy_ship"), value)
    sh_row = _unique_system(systems, SHIELDS, value)
    wep_row = _unique_system(systems, WEAPONS, value)
    dr_row = _unique_system(systems, DRONES, value)
    weapons = [r for r in rows("weapon") if frame.owners[r] == ship]
    drones = [r for r in rows("drone") if frame.owners[r] == ship]
    wep_info = _armament_power_info(ship, wep_row, weapons, "weapons", value)
    dr_info = _armament_power_info(ship, dr_row, drones, "drones", value)

    no_swap_needed = (
        wep_info is not None
        and dr_info is not None
        and wep_info[0] <= spare + wep_info[1]
        and dr_info[0] <= spare + dr_info[1]
    )
    if no_swap_needed:
        wep_room_ok = _weapons_room_ok(ship, wep_row, wep_info, value)
        depower_targets = {r for r in (sh_row, wep_row if wep_room_ok else None) if r is not None}
        for index in power_downs:
            if frame.first[index] in depower_targets:
                out[index, 0] = 1
        if non_combat and wep_room_ok and len(wep_offs):
            weapons_set = set(weapons)
            for index in wep_offs:
                target = frame.first[index]
                if target in weapons_set and value(target, "powered") == 1:
                    out[index, 0] = 1

    if not non_combat:
        return
    if len(power_ups) and _can_repower_shields(sh_row, spare, value):
        for index in power_ups:
            if frame.first[index] == sh_row:
                out[index, 1] = 1
    if len(wep_ons) and wep_row is not None and wep_info is not None:
        wep_h = value(wep_row, "health")
        wep_mp = value(wep_row, "max_power")
        wep_eff = value(wep_row, "effective_power")
        if (
            value(wep_row, "ion_locks") == 0
            and value(wep_row, "hack") == 0
            and _integer(wep_h, 1)
            and _integer(wep_mp, 1)
            and _integer(wep_eff, 0)
            and wep_eff < 2
        ):
            _, free_wep, unpowered_needs = wep_info
            wep_room_cap = int(wep_mp) - int(wep_eff) + free_wep
            for index in wep_ons:
                target = frame.first[index]
                need = unpowered_needs.get(target)
                if (
                    need is not None
                    and need <= spare + free_wep
                    and need <= wep_room_cap
                    and _weapon_missiles_ready(ship, target, value)
                ):
                    out[index, 1] = 1


def spare_power_signals(frames, schema, candidates):
    """Two visible spare-power markers [B, C, 2]: (unnecessary_depower, non-combat repower_combat_core)."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    act_ids = {
        name: schema.act(name)
        for name in ("power_up", "power_down", "weapon_power_on", "weapon_power_off")
        if name in schema.acts
    }
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (GLOBAL, "player_ship", "enemy_ship", "system", "weapon", "drone")
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    p_up = act_ids.get("power_up")
    p_down = act_ids.get("power_down")
    w_on = act_ids.get("weapon_power_on")
    w_off = act_ids.get("weapon_power_off")
    for i, frame in enumerate(frames):
        power_ups = np.flatnonzero(frame.acts == p_up) if p_up is not None else empty
        power_downs = np.flatnonzero(frame.acts == p_down) if p_down is not None else empty
        wep_ons = np.flatnonzero(frame.acts == w_on) if w_on is not None else empty
        wep_offs = np.flatnonzero(frame.acts == w_off) if w_off is not None else empty
        if len(power_ups) or len(power_downs) or len(wep_ons) or len(wep_offs):
            _spare_power_frame_signals(frame, kind_ids, slot_maps, power_ups, power_downs, wep_ons, wep_offs, out[i])
    return out


def _waste_guard_frame_signals(frame, kind_ids, slot_maps, buys, dismisses, out):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]

    store_item_kind = kind_ids.get("store_item")
    if len(buys) and store_item_kind is not None:
        systems = rows("system")
        sys_ids = [value(s, "id") for s in systems]
        no_drone_consumer = (
            value(ship, "systems") == len(systems)
            and all(_integer(sid, 0) for sid in sys_ids)
            and not ({DRONES, HACKING} & {int(sid) for sid in sys_ids})
        )
        if no_drone_consumer:
            n_rows = len(frame.kinds)
            for index in buys:
                target = frame.first[index]
                if (
                    0 <= target < n_rows
                    and frame.kinds[target] == store_item_kind
                    and value(target, "kind") == DRONE_PARTS_STORE_KIND
                ):
                    out[index, 0] = 1

    if len(dismisses) and value(ship, "crew_over_full") == 0:
        out[dismisses, 1] = 1


def waste_guard_signals(frames, schema, candidates):
    """Two visible waste-guard markers [B, C, 2]: (buy_useless_drone_parts, dismiss_not_over_full)."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    act_ids = {name: schema.act(name) for name in ("buy", "dismiss") if name in schema.acts}
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {name: schema.kind(name) for name in ("player_ship", "system", "store_item") if name in schema.kinds}
    empty = np.empty(0, dtype=np.intp)
    buy_id = act_ids.get("buy")
    dismiss_id = act_ids.get("dismiss")
    for i, frame in enumerate(frames):
        buys = np.flatnonzero(frame.acts == buy_id) if buy_id is not None else empty
        dismisses = np.flatnonzero(frame.acts == dismiss_id) if dismiss_id is not None else empty
        if len(buys) or len(dismisses):
            _waste_guard_frame_signals(frame, kind_ids, slot_maps, buys, dismisses, out[i])
    return out


# ---- v14 tactical routing & safety signals (strictly visible-only, v12/v13 left untouched above) ----


def _frame_accessors(frame, kind_ids, slot_maps):
    empty = np.empty(0, dtype=np.intp)

    def rows(kind):
        kind_id = kind_ids.get(kind)
        return np.flatnonzero(frame.kinds == kind_id) if kind_id is not None else empty

    def value(row, field):
        slot = slot_maps[frame.kinds[row]].get(field)
        return frame.values[row, slot] if slot is not None and frame.states[row, slot] == KNOWN else None

    return rows, value


def _own_room_lookup(frame, rooms, value):
    def own_room(row):
        room = frame.owners[row]
        handle = value(row, "room")
        return room if room in rooms and handle is not None and handle == value(room, "id") else None

    return own_room


def _known_combat(ship, enemies, value):
    if value(ship, "jumping") != 0:
        return False
    intruder = value(ship, "intruder_alert")
    if not _is_bool(intruder):
        return False
    if intruder == 1:
        return True
    if len(enemies) != 1:
        return False
    hostile = value(enemies[0], "hostile")
    destroyed = value(enemies[0], "destroyed")
    return _is_bool(hostile) and _is_bool(destroyed) and hostile == 1 and destroyed == 0


def _spare_reactor_bars(ship, value):
    """Storm- and battery-safe total spare bars (reactor + battery), or None if unknown."""
    r_max = value(ship, "reactor.max")
    r_used = value(ship, "reactor.used")
    b_max = value(ship, "reactor.battery_max")
    b_used = value(ship, "reactor.battery")
    if not (_integer(r_max, 0) and _integer(r_used, 0) and _integer(b_max, 0) and _integer(b_used, 0)):
        return None
    if not (r_max > r_used or b_max > b_used):
        return 0
    return max(0, int(r_max - r_used) + int(b_max - b_used))


def _vent_blocked_rooms(ship, systems, crew, marks, own_room, value):
    """Return blocked player rooms {own_crew_rooms | destination_rooms | pilot_room}, or None if incomplete."""
    blocked = set()
    human_total = 0
    for member in crew:
        drone = value(member, "drone")
        on_ship = value(member, "ship")
        if not _is_bool(drone) or on_ship not in (0, 1):
            return None
        if drone == 0:
            human_total += 1
            if on_ship == 0:
                room = own_room(member)
                if room is None:
                    return None
                blocked.add(room)
    if value(ship, "crew_count") != human_total:
        return None
    for mark in marks:
        room = own_room(mark)
        if room is None:
            return None
        blocked.add(room)
    pilot_sys = _unique_system(systems, PILOT, value)
    if pilot_sys is not None:
        pilot_room = own_room(pilot_sys)
        if pilot_room is None:
            return None
        blocked.add(pilot_room)
    return blocked


def _vent_graph(room_by_id, doors, airlocks, value):
    adj = defaultdict(list)
    for d in doors:
        if value(d, "hacked") != 0 or value(d, "locked_down") != 0:
            continue
        setting, drawn = value(d, "setting"), value(d, "drawn")
        if not (setting in (0, 1) or (setting is None and drawn == 1)):
            continue
        r1_id, r2_id = value(d, "room1"), value(d, "room2")
        if not (_integer(r1_id, 0) and _integer(r2_id, 0)):
            continue
        r1, r2 = room_by_id.get(int(r1_id)), room_by_id.get(int(r2_id))
        if r1 is not None and r2 is not None and r1 != r2:
            adj[r1].append((r2, d))
            adj[r2].append((r1, d))

    airlocks_by_room = defaultdict(list)
    for a in airlocks:
        if value(a, "hacked") != 0 or value(a, "locked_down") != 0:
            continue
        setting, drawn = value(a, "setting"), value(a, "drawn")
        if not (setting in (0, 1) or (setting is None and drawn == 1)):
            continue
        r1_id, r2_id = value(a, "room1"), value(a, "room2")
        if _integer(r1_id, 0) and r2_id == -1:
            r_air = room_by_id.get(int(r1_id))
        elif _integer(r2_id, 0) and r1_id == -1:
            r_air = room_by_id.get(int(r2_id))
        else:
            r_air = None
        if r_air is not None:
            airlocks_by_room[r_air].append(a)
    return adj, airlocks_by_room


def _shortest_vent_paths(start, blocked, adj, airlocks_by_room, value):
    """Return (airlock_rows, door_rows) over the union of all minimum-hop crew-free paths from start to airlocks."""
    dist = {start: 0}
    parents = defaultdict(list)
    queue = deque([start])
    best_dist = None
    while queue:
        u = queue.popleft()
        if best_dist is not None and dist[u] > best_dist:
            break
        if u in airlocks_by_room:
            best_dist = dist[u]
            continue
        for v, door_row in adj[u]:
            if v in blocked:
                continue
            if v not in dist:
                dist[v] = dist[u] + 1
                parents[v].append((u, door_row))
                queue.append(v)
            elif dist[v] == dist[u] + 1:
                parents[v].append((u, door_row))
    if best_dist is None:
        return None
    targets = [u for u, d_u in dist.items() if d_u == best_dist and u in airlocks_by_room]
    airlock_rows = {a for t in targets for a in airlocks_by_room[t] if value(a, "setting") == 0}
    door_rows = set()
    stack = list(targets)
    visited = set(targets)
    while stack:
        cur = stack.pop()
        for prev, door_row in parents[cur]:
            if value(door_row, "setting") == 0:
                door_rows.add(door_row)
            if prev not in visited:
                visited.add(prev)
                stack.append(prev)
    return airlock_rows, door_rows


def _expand_blocked_across_open_doors(blocked, room_by_id, doors, value):
    """Expand blocked rooms across any interior door that is currently open or uncontrollably non-closed."""
    open_adj = defaultdict(list)
    for d in doors:
        setting = value(d, "setting")
        drawn = value(d, "drawn")
        if not (setting == 1 or (setting is None and drawn != 0)):
            continue
        r1_id, r2_id = value(d, "room1"), value(d, "room2")
        if not (_integer(r1_id, 0) and _integer(r2_id, 0)):
            return None
        r1, r2 = room_by_id.get(int(r1_id)), room_by_id.get(int(r2_id))
        if r1 is None or r2 is None:
            return None
        if r1 != r2:
            open_adj[r1].append(r2)
            open_adj[r2].append(r1)
    expanded = set(blocked)
    queue = deque(expanded)
    while queue:
        u = queue.popleft()
        for v in open_adj[u]:
            if v not in expanded:
                expanded.add(v)
                queue.append(v)
    return expanded


def _safe_vent_analysis(ship, rooms, systems, crew, marks, doors, airlocks, own_room, value):
    """Return (safe_ventable_rooms, vent_airlock_rows, vent_door_rows) for visibly burning crew-free rooms."""
    empty = (set(), set(), set())
    if not (
        len(rooms) >= 1
        and len(airlocks) >= 1
        and value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "crew") == len(crew)
        and value(ship, "destinations") == len(marks)
        and value(ship, "doors") == len(doors)
        and value(ship, "airlocks") == len(airlocks)
    ):
        return empty
    doors_sys = _unique_system(systems, DOORS, value)
    if (
        doors_sys is None
        or value(doors_sys, "functioning") != 1
        or value(doors_sys, "ion_locks") != 0
        or not _integer(value(doors_sys, "hack"), 0)
        or value(doors_sys, "hack") > 1
    ):
        return empty
    o2_sys = _unique_system(systems, OXYGEN, value)
    if o2_sys is None or not _integer(value(o2_sys, "health"), 1) or not _integer(value(o2_sys, "effective_power"), 1):
        return empty
    ship_o2 = value(ship, "oxygen")
    if ship_o2 is None or ship_o2 < 40:
        return empty
    room_by_id = {int(value(r, "id")): r for r in rooms if _integer(value(r, "id"), 0)}
    if len(room_by_id) != len(rooms):
        return empty
    blocked = _vent_blocked_rooms(ship, systems, crew, marks, own_room, value)
    if blocked is None:
        return empty
    blocked = _expand_blocked_across_open_doors(blocked, room_by_id, doors, value)
    if blocked is None:
        return empty
    adj, airlocks_by_room = _vent_graph(room_by_id, doors, airlocks, value)
    if not airlocks_by_room:
        return empty
    ventable, vent_airlocks, vent_doors = set(), set(), set()
    for room in rooms:
        if room in blocked or value(room, "visible") != 1 or not _integer(value(room, "fires"), 1):
            continue
        found = _shortest_vent_paths(room, blocked, adj, airlocks_by_room, value)
        if found is not None:
            ventable.add(room)
            vent_airlocks.update(found[0])
            vent_doors.update(found[1])
    return ventable, vent_airlocks, vent_doors


def _room_vis_stats(room, value):
    vis = value(room, "visible")
    if vis != 1:
        return vis, None, None, None
    fires = value(room, "fires")
    o2 = value(room, "oxygen")
    breaches = value(room, "breaches")
    return (
        vis,
        int(fires) if _integer(fires, 0) else None,
        int(o2) if _integer(o2, 0) else None,
        int(breaches) if _integer(breaches, 0) else None,
    )


def _dispatch_hazard(member, target_room, safe_ventable, value):
    """Return (suppress_unconditional, dark_low_hp) for a repair/O2 move candidate."""
    vis, vis_fires, vis_o2, vis_breaches = _room_vis_stats(target_room, value)
    hb = value(member, "health_bar")
    hb_ok = _integer(hb, 0)
    if vis_fires is not None:
        if vis_fires >= 2:
            return True, False
        if vis_fires >= 1 and (
            (hb_ok and hb <= 29)
            or (vis_o2 is not None and vis_o2 <= OXYGEN_LOW_STRIPE)
            or (target_room in safe_ventable)
        ):
            return True, False
    if ((vis_o2 is not None and vis_o2 <= OXYGEN_LOW_STRIPE) or (vis_breaches is not None and vis_breaches >= 1)) and (
        hb_ok and hb <= 24
    ):
        return True, False
    return False, (vis == 0 and hb_ok and hb <= 17)


def _room_has_leave_exemption(room, boarder_rooms, value):
    _, vis_fires, vis_o2, _ = _room_vis_stats(room, value)
    return (
        (vis_fires is not None and vis_fires >= 1)
        or (vis_o2 is not None and vis_o2 <= OXYGEN_LOW_STRIPE)
        or (room in boarder_rooms)
    )


def _tactical_crew_frame(frame, kind_ids, slot_maps, moves, recalls, tac_rep, tac_ox, dark_low, o2_broken_arr, row_idx):
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    crew, systems = rows("crew"), rows("system")
    own_room = _own_room_lookup(frame, rooms, value)
    boarder_rooms = {frame.owners[r] for r in rows("anon_crew") if frame.owners[r] in rooms}
    life = _broken_oxygen(systems, value)
    oxygen = own_room(life) if life is not None else None

    o2_exempt = False
    if life is not None:
        o2_room_id = value(life, "room")
        low_hp_in_o2 = any(
            value(c, "drone") == 0
            and value(c, "ship") == 0
            and value(c, "room") == o2_room_id
            and _integer(value(c, "health_bar"), 0)
            and value(c, "health_bar") <= 24
            for c in crew
        )
        o2_exempt = low_hp_in_o2 or (oxygen is not None and _room_has_leave_exemption(oxygen, boarder_rooms, value))
        if not o2_exempt:
            o2_broken_arr[row_idx] = 1.0
            if any(
                value(c, "drone") == 0
                and value(c, "ship") == 0
                and value(c, "room") == o2_room_id
                and value(c, "repairing") == 1
                for c in crew
            ):
                tac_ox[recalls, 1] = 1.0

    counts_ok = all(
        value(ship, key) == len(items) for key, items in (("rooms", rooms), ("crew", crew), ("systems", systems))
    )
    damaged = _damaged_rooms(systems, own_room, value)
    if not (counts_ok and (damaged or oxygen is not None)):
        return
    marks = [r for r in rows("destination") if frame.owners[r] in rooms or frame.owners[r] == ship]
    occupied, _, _, senders, inbound, _, complete, counts_complete = _scan_roster(
        ship, crew, marks, own_room, value, counts_ok
    )
    doors = [r for r in rows("door") if frame.owners[r] == ship]
    airlocks = [r for r in rows("airlock") if frame.owners[r] == ship]
    safe_ventable, _, _ = _safe_vent_analysis(ship, rooms, systems, crew, marks, doors, airlocks, own_room, value)

    targets = damaged - occupied - inbound if complete else set()
    raw_dispatch = set()
    for index in moves:
        member, target = frame.first[index], frame.second[index]
        if member not in senders or target not in rooms:
            continue
        source = senders[member]
        if target in targets:
            suppress, dark_flag = _dispatch_hazard(member, target, safe_ventable, value)
            if not suppress:
                tac_rep[index, 0] = 1.0
                raw_dispatch.add(index)
                if dark_flag:
                    dark_low[index] = 1.0
        if source != target and source in damaged and value(member, "repairing") == 1:
            hb = value(member, "health_bar")
            low_hp = _integer(hb, 0) and hb <= 24
            if not (low_hp or _room_has_leave_exemption(source, boarder_rooms, value)):
                tac_rep[index, 1] = 1.0

    if complete and oxygen is not None and oxygen not in occupied:
        if oxygen in inbound:
            if counts_complete and not o2_exempt:
                tac_ox[recalls, 1] = 1.0
        elif _integer(value(life, "max_health"), 1):
            dispatch = [i for i in moves if i in raw_dispatch and frame.second[i] == oxygen]
            if dispatch:
                tac_ox[dispatch, 0] = 1.0
                tac_rep[dispatch, 0] = 0.0  # De-duplicate O2 dispatch so boost is +log(8), not +2*log(8).
                if len(dispatch) >= 2:
                    pilot = _pilot(systems, crew, value)
                    for i in dispatch:
                        tac_ox[i, 2] = 1.0 if frame.first[i] == pilot else 0.0


def tactical_crew_signals(frames, schema, candidates):
    """Fire-safe & O2-safe v14 repair/oxygen signals: (repair [B,C,2], oxygen [B,C,3], dark_low [B,C], o2_brk [B])."""
    n = len(frames)
    tac_rep = np.zeros((n, candidates, 2), dtype=np.float32)
    tac_ox = np.zeros((n, candidates, 3), dtype=np.float32)
    dark_low = np.zeros((n, candidates), dtype=np.float32)
    o2_brk = np.zeros((n,), dtype=np.float32)
    if "player_ship" not in schema.kinds or "system" not in schema.kinds:
        return tac_rep, tac_ox, dark_low, o2_brk
    move = schema.act("move") if "move" in schema.acts else None
    recall = schema.act("return_stations") if "return_stations" in schema.acts else None
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (
            "player_ship",
            "player_room",
            "crew",
            "system",
            "destination",
            "door",
            "airlock",
            "anon_crew",
        )
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    for i, frame in enumerate(frames):
        moves = np.flatnonzero(frame.acts == move) if move is not None else empty
        recalls = np.flatnonzero(frame.acts == recall) if recall is not None else empty
        _tactical_crew_frame(frame, kind_ids, slot_maps, moves, recalls, tac_rep[i], tac_ox[i], dark_low[i], o2_brk, i)
    return tac_rep, tac_ox, dark_low, o2_brk


def _ship_clean_for_close_airlocks(frame, ship, rooms, systems, anon_crew, value):
    if not (
        len(rooms) >= 1
        and value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "intruder_alert") == 0
        and value(ship, "boarders") == 0
    ):
        return False
    if any(frame.owners[r] == ship or frame.owners[r] in rooms for r in anon_crew):
        return False
    for room in rooms:
        vis = value(room, "visible")
        if not _is_bool(vis):
            return False
        fires, burning = value(room, "fires"), value(room, "burning")
        if vis == 1:
            if fires != 0 or burning != 0:
                return False
        elif fires not in (None, 0) or burning not in (None, 0):
            return False
    return all(value(s, "on_fire") in (None, 0) for s in systems)


def _fire_vent_frame(frame, kind_ids, slot_maps, air_opens, doors_acts, air_closes, close_alls, out):
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    systems, crew = rows("system"), rows("crew")
    doors = [r for r in rows("door") if frame.owners[r] == ship]
    airlocks = [r for r in rows("airlock") if frame.owners[r] == ship]
    own_room = _own_room_lookup(frame, rooms, value)

    if len(air_opens) or len(doors_acts):
        marks = [r for r in rows("destination") if frame.owners[r] in rooms or frame.owners[r] == ship]
        _, vent_airlocks, vent_doors = _safe_vent_analysis(
            ship, rooms, systems, crew, marks, doors, airlocks, own_room, value
        )
        for idx in air_opens:
            if frame.first[idx] in vent_airlocks:
                out[idx, 0] = 1.0
        for idx in doors_acts:
            if frame.first[idx] in vent_doors:
                out[idx, 0] = 1.0

    if (len(air_closes) or len(close_alls)) and value(ship, "airlocks") == len(airlocks):
        open_airlocks = {a for a in airlocks if value(a, "setting") == 1}
        if open_airlocks and _ship_clean_for_close_airlocks(frame, ship, rooms, systems, rows("anon_crew"), value):
            for idx in air_closes:
                if frame.first[idx] in open_airlocks:
                    out[idx, 1] = 1.0
            if len(close_alls):
                out[close_alls, 1] = 1.0


def fire_vent_signals(frames, schema, candidates):
    """Two visible fire-vent markers [B, C, 2]: (vent_fire, close_clean_airlock_pre_loop_gate)."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    act_ids = {
        name: schema.act(name) for name in ("airlock_open", "door", "airlock_close", "close_all") if name in schema.acts
    }
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (
            "player_ship",
            "player_room",
            "system",
            "crew",
            "destination",
            "door",
            "airlock",
            "anon_crew",
        )
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    a_open = act_ids.get("airlock_open")
    d_act = act_ids.get("door")
    a_close = act_ids.get("airlock_close")
    c_all = act_ids.get("close_all")
    for i, frame in enumerate(frames):
        air_opens = np.flatnonzero(frame.acts == a_open) if a_open is not None else empty
        doors_acts = np.flatnonzero(frame.acts == d_act) if d_act is not None else empty
        air_closes = np.flatnonzero(frame.acts == a_close) if a_close is not None else empty
        close_alls = np.flatnonzero(frame.acts == c_all) if c_all is not None else empty
        if len(air_opens) or len(doors_acts) or len(air_closes) or len(close_alls):
            _fire_vent_frame(frame, kind_ids, slot_maps, air_opens, doors_acts, air_closes, close_alls, out[i])
    return out


def _core_system_can_accept_power(systems, value):
    for sys_id in (SHIELDS, ENGINES, WEAPONS):
        sys_row = _unique_system(systems, sys_id, value)
        if sys_row is None or value(sys_row, "ion_locks") != 0 or value(sys_row, "hack") != 0:
            continue
        health = value(sys_row, "health")
        eff = value(sys_row, "effective_power")
        if not (_integer(health, 1) and _integer(eff, 0)):
            continue
        limit = int(health)
        for cap_field in ("max_power", "power_cap"):
            cap = value(sys_row, cap_field)
            if _integer(cap, 0):
                limit = min(limit, int(cap))
        if int(eff) < limit:
            return True
    return False


def _medbay_wants_power_up(ship, enemies, crew, med, med_room, inbound, own_room, value):
    med_fires = value(med_room, "fires")
    med_o2 = value(med_room, "oxygen")
    med_safe = (
        med_fires in (0, None)
        and value(med_room, "burning") != 1
        and value(med, "on_fire") != 1
        and (med_o2 is None or med_o2 > OXYGEN_LOW_STRIPE)
    )
    if not (
        med_safe
        and value(med, "effective_power") == 0
        and _integer(value(med, "max_power"), 1)
        and _integer(value(med, "capacity"), 1)
        and _integer(value(med, "power_cap"), 1)
        and _spare_power_available(ship, value)
    ):
        return False
    known_nc = _known_noncombat(ship, enemies, value)
    injured_in_med = False
    injured_anywhere = False
    for c in crew:
        if value(c, "drone") != 0 or value(c, "ship") != 0 or value(c, "controllable") != 1:
            continue
        hb = value(c, "health_bar")
        hb_ok = _integer(hb, 1)
        if own_room(c) == med_room and _still_healing_bar(hb, hb_ok, known_nc):
            injured_in_med = True
        if _needs_heal_bar(hb, hb_ok, known_nc):
            injured_anywhere = True
    return injured_in_med or (med_room in inbound and injured_anywhere)


def _medbay_wants_power_down(ship, enemies, systems, crew, marks, med, med_room, inbound, own_room, value):
    if not _known_combat(ship, enemies, value):
        return False
    med_p, med_bat = value(med, "power"), value(med, "battery_power")
    if not (_integer(med_p, 0) and _integer(med_bat, 0) and int(med_p) + int(med_bat) >= 1):
        return False
    if value(ship, "destinations") != len(marks) or any(own_room(m) is None for m in marks) or med_room in inbound:
        return False
    human_total = 0
    for c in crew:
        drone, on_ship = value(c, "drone"), value(c, "ship")
        if not _is_bool(drone) or on_ship not in (0, 1):
            return False
        if drone != 0:
            continue
        human_total += 1
        if on_ship != 0:
            continue
        ctrl = value(c, "controllable")
        if not _is_bool(ctrl):
            return False
        if ctrl == 1:
            c_room = own_room(c)
            hb = value(c, "health_bar")
            if c_room is None or c_room == med_room or not _integer(hb, 1) or hb <= 44:
                return False
    return value(ship, "crew_count") == human_total and _core_system_can_accept_power(systems, value)


def _medbay_power_frame(frame, kind_ids, slot_maps, power_ups, power_downs, out):
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    systems, crew, enemies = rows("system"), rows("crew"), rows("enemy_ship")
    if not (
        value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "crew") == len(crew)
    ):
        return
    med = _unique_system(systems, MEDBAY, value)
    if med is None or value(med, "ion_locks") != 0 or value(med, "hack") != 0 or not _integer(value(med, "health"), 1):
        return
    own_room = _own_room_lookup(frame, rooms, value)
    med_room = own_room(med)
    if med_room is None:
        return
    marks = [r for r in rows("destination") if frame.owners[r] in rooms or frame.owners[r] == ship]
    inbound = {own_room(m) for m in marks if own_room(m) is not None}

    if len(power_ups) and _medbay_wants_power_up(ship, enemies, crew, med, med_room, inbound, own_room, value):
        for idx in power_ups:
            if frame.first[idx] == med:
                out[idx, 0] = 1.0
    if len(power_downs) and _medbay_wants_power_down(
        ship, enemies, systems, crew, marks, med, med_room, inbound, own_room, value
    ):
        for idx in power_downs:
            if frame.first[idx] == med:
                out[idx, 1] = 1.0


def medbay_power_signals(frames, schema, candidates):
    """Two visible medbay-power markers [B, C, 2]: (medbay_power_up, combat_medbay_power_down)."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    act_ids = {name: schema.act(name) for name in ("power_up", "power_down") if name in schema.acts}
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in ("player_ship", "enemy_ship", "player_room", "system", "crew", "destination")
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    p_up = act_ids.get("power_up")
    p_down = act_ids.get("power_down")
    for i, frame in enumerate(frames):
        power_ups = np.flatnonzero(frame.acts == p_up) if p_up is not None else empty
        power_downs = np.flatnonzero(frame.acts == p_down) if p_down is not None else empty
        if len(power_ups) or len(power_downs):
            _medbay_power_frame(frame, kind_ids, slot_maps, power_ups, power_downs, out[i])
    return out


def _full_hold_escape_valve(frame, ship, systems, rows, value):
    """True when any full-hold escape valve (valves 1, 3, 4, 5) disables pre_jump_readiness."""
    globals_ = rows(GLOBAL)
    if len(globals_) == 1:
        g = globals_[0]
        # Valve 1: active damage hazard.
        if any(
            value(g, f) == 1 for f in ("hazards.sun_level", "hazards.pulsar_level", "hazards.asteroids", "hazards.pds")
        ):
            return True
        # Valve 4: low beacon timer (< 60s remaining when known).
        beacon_left = value(g, "limits.beacon")
        if beacon_left is not None and beacon_left < PRE_JUMP_BEACON_LIMIT_MIN:
            return True
    # Valve 3: Rebel fleet on current beacon (when map is open).
    maps = rows("map")
    if len(maps) == 1:
        world = maps[0]
        if (
            value(world, "open") == 1
            and value(world, "choosing_sector") == 0
            and value(world, "beacons_remembered") == 0
        ):
            here_id = value(world, "here")
            if here_id is not None:
                for b in rows("beacon"):
                    if frame.owners[b] == world and value(b, "remembered") == 0 and value(b, "id") == here_id:
                        if value(b, "fleet") == 1:
                            return True
                        break
    # Valve 5: critical broken O2 (player.oxygen < 35 and o2.health == 0).
    ship_o2 = value(ship, "oxygen")
    o2_sys = _unique_system(systems, OXYGEN, value)
    return ship_o2 is not None and ship_o2 < 35 and o2_sys is not None and value(o2_sys, "health") == 0


def _room_airless_breached_or_burning(room, sys_row, value):
    if value(sys_row, "on_fire") == 1 or value(sys_row, "breached") == 1:
        return True
    if room is None:
        return False
    if value(room, "burning") == 1:
        return True
    _, vis_fires, vis_o2, vis_breaches = _room_vis_stats(room, value)
    return (
        (vis_fires is not None and vis_fires >= 1)
        or (vis_breaches is not None and vis_breaches >= 1)
        or (vis_o2 is not None and vis_o2 <= OXYGEN_LOW_STRIPE)
    )


def _core_power_deficit(frame, ship, systems, rows, value, spare):
    """Deficit (e) with valves 2 (storm) and 8 (missile stock)."""
    if spare is None or spare < 1:
        return False
    globals_ = rows(GLOBAL)
    if len(globals_) != 1 or value(globals_[0], "hazards.storm") != 0:
        return False
    sh = _unique_system(systems, SHIELDS, value)
    if sh is not None and value(sh, "ion_locks") == 0 and value(sh, "hack") == 0:
        sh_h, sh_eff, sh_mp = value(sh, "health"), value(sh, "effective_power"), value(sh, "max_power")
        sh_cap, sh_pc = value(sh, "capacity"), value(sh, "power_cap")
        if (
            _integer(sh_h, 2)
            and _integer(sh_eff, 0)
            and _integer(sh_mp, 0)
            and _integer(sh_cap, 0)
            and _integer(sh_pc, 0)
        ):
            sh_lim = min(2, int(sh_h), int(sh_mp), int(sh_cap), int(sh_pc))
            if sh_lim >= 2 and int(sh_eff) < sh_lim and spare >= (sh_lim - int(sh_eff)):
                return True
    wep = _unique_system(systems, WEAPONS, value)
    if wep is None or value(wep, "ion_locks") != 0 or value(wep, "hack") != 0:
        return False
    wep_h, wep_eff, wep_mp = value(wep, "health"), value(wep, "effective_power"), value(wep, "max_power")
    wep_cap_f, wep_pc = value(wep, "capacity"), value(wep, "power_cap")
    if not (
        _integer(wep_h, 1)
        and _integer(wep_eff, 0)
        and _integer(wep_mp, 1)
        and _integer(wep_cap_f, 1)
        and _integer(wep_pc, 1)
    ):
        return False
    wep_cap = min(int(wep_h), int(wep_mp), int(wep_cap_f), int(wep_pc))
    weapons = [r for r in rows("weapon") if frame.owners[r] == ship]
    wep_info = _armament_power_info(ship, wep, weapons, "weapons", value)
    free_wep = wep_info[1] if wep_info is not None else 0
    wep_room_cap = wep_cap - int(wep_eff) + free_wep
    for w in weapons:
        if value(w, "powered") != 0:
            continue
        w_pow = value(w, "power")
        if not _integer(w_pow, 0):
            continue
        w_bp = value(w, "bonus_power")
        need = max(0, int(w_pow) - (int(w_bp) if _integer(w_bp, 0) else 0))
        if need <= spare + free_wep and need <= wep_room_cap and _weapon_missiles_ready(ship, w, value):
            return True
    return False


def _pre_jump_hold_for_frame(frame, kind_ids, slot_maps):
    """Return (base_hold, burning_loop_eligible) booleans for one frame."""
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return False, False
    ship = ships[0]
    enemies = rows("enemy_ship")
    if not _known_noncombat(ship, enemies, value):
        return False, False
    systems = rows("system")
    if _full_hold_escape_valve(frame, ship, systems, rows, value):
        return False, False

    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    crew = rows("crew")
    own_room = _own_room_lookup(frame, rooms, value)
    own_humans = [c for c in crew if value(c, "drone") == 0 and value(c, "ship") == 0]
    ship_cc = value(ship, "crew_count")
    crew_count = int(ship_cc) if _integer(ship_cc, 0) else len(own_humans)

    med = _unique_system(systems, MEDBAY, value)
    med_broken_or_absent = (
        med is None or not _integer(value(med, "health"), 1) or value(med, "ion_locks") != 0 or value(med, "hack") != 0
    )
    hbs = [int(value(c, "health_bar")) for c in own_humans if _integer(value(c, "health_bar"), 0)]
    min_hb = min(hbs) if hbs else 0
    # Valve 6: 1-crew hazard guard.
    one_crew_hazard = crew_count <= 1 and (med_broken_or_absent or min_hb <= 29)
    burn_eligible = not one_crew_hazard

    # (a) Any damaged system (exempt airless/breached/burning rooms under Valve 6).
    if crew_count >= 1:
        for s in systems:
            h, mh = value(s, "health"), value(s, "max_health")
            if _integer(h, 0) and _integer(mh, 1) and h < mh:
                if one_crew_hazard and _room_airless_breached_or_burning(own_room(s), s, value):
                    continue
                return True, burn_eligible

    # (b) Visible fire and (c) visible breach (exempt under Valve 6).
    if not one_crew_hazard:
        for r in rooms:
            _, vis_fires, _, vis_breaches = _room_vis_stats(r, value)
            if (vis_fires is not None and vis_fires >= 1) or (vis_breaches is not None and vis_breaches >= 1):
                return True, burn_eligible

    spare = _spare_reactor_bars(ship, value)
    # (d) Injured controllable non-drone crew (hb <= 36) + intact, safe, usable Medbay (with Valve 7).
    if (
        med is not None
        and value(med, "ion_locks") == 0
        and value(med, "hack") == 0
        and _integer(value(med, "health"), 1)
        and not _room_airless_breached_or_burning(own_room(med), med, value)
    ):
        med_eff = value(med, "effective_power")
        med_usable = _integer(med_eff, 1) or (
            spare is not None
            and spare >= 1
            and _integer(value(med, "max_power"), 1)
            and _integer(value(med, "capacity"), 1)
            and _integer(value(med, "power_cap"), 1)
        )
        if med_usable and any(
            value(c, "controllable") == 1 and _integer(value(c, "health_bar"), 1) and value(c, "health_bar") <= 36
            for c in own_humans
        ):
            return True, burn_eligible

    # (e) Unpowered core combat systems with spare_reactor >= 1 (Valves 2 & 8).
    if _core_power_deficit(frame, ship, systems, rows, value, spare):
        return True, burn_eligible

    return False, burn_eligible


def pre_jump_readiness_hold_flags(frames, schema):
    """Per-frame visible pre-jump readiness flags [B, 2]: (base_hold, burning_loop_eligible)."""
    out = np.zeros((len(frames), 2), dtype=np.float32)
    if "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (
            GLOBAL,
            "player_ship",
            "enemy_ship",
            "player_room",
            "system",
            "crew",
            "weapon",
            "map",
            "beacon",
        )
        if name in schema.kinds
    }
    for i, frame in enumerate(frames):
        base_hold, burn_eligible = _pre_jump_hold_for_frame(frame, kind_ids, slot_maps)
        if base_hold:
            out[i, 0] = 1.0
        if burn_eligible:
            out[i, 1] = 1.0
    return out


def is_frame_unready(frame, schema, *, burning_sound_id=None) -> bool:
    """True when a visible frame has an active pre-jump readiness deficit (including burning loop if ID given)."""
    flags = pre_jump_readiness_hold_flags([frame], schema)[0]
    if flags[0] > 0.0:
        return True
    if flags[1] > 0.0 and burning_sound_id is not None and "loop_state" in schema.kinds:
        ls_kind = schema.kind("loop_state")
        if "active" in schema.fields[ls_kind]:
            active_slot = schema.fields[ls_kind].index("active")
            for row in np.flatnonzero(frame.kinds == ls_kind):
                if (
                    int(frame.names[row]) == burning_sound_id
                    and frame.states[row, active_slot] == KNOWN
                    and frame.values[row, active_slot] == 1.0
                ):
                    return True
    return False


# ---- v16 survival-economy signals (strictly visible-only, v13/v14/v15 functions left untouched above) ----


def _o2_room_ventable(ship, rooms, oxygen, systems, crew, marks, doors, airlocks, own_room, value):
    """True when the burning broken O2 room has a crew-free vent path to an airlock (v16-only, no o2.health>=1)."""
    if oxygen is None or oxygen not in rooms:
        return False
    if not (
        len(rooms) >= 1
        and len(airlocks) >= 1
        and value(ship, "rooms") == len(rooms)
        and value(ship, "systems") == len(systems)
        and value(ship, "crew") == len(crew)
        and value(ship, "destinations") == len(marks)
        and value(ship, "doors") == len(doors)
        and value(ship, "airlocks") == len(airlocks)
    ):
        return False
    doors_sys = _unique_system(systems, DOORS, value)
    if (
        doors_sys is None
        or value(doors_sys, "functioning") != 1
        or value(doors_sys, "ion_locks") != 0
        or not _integer(value(doors_sys, "hack"), 0)
        or value(doors_sys, "hack") > 1
    ):
        return False
    if value(oxygen, "visible") != 1 or not _integer(value(oxygen, "fires"), 1):
        return False
    room_by_id = {int(value(r, "id")): r for r in rooms if _integer(value(r, "id"), 0)}
    if len(room_by_id) != len(rooms):
        return False
    blocked = _vent_blocked_rooms(ship, systems, crew, marks, own_room, value)
    if blocked is None:
        return False
    blocked = _expand_blocked_across_open_doors(blocked, room_by_id, doors, value)
    if blocked is None or oxygen in blocked:
        return False
    adj, airlocks_by_room = _vent_graph(room_by_id, doors, airlocks, value)
    if not airlocks_by_room:
        return False
    return _shortest_vent_paths(oxygen, blocked, adj, airlocks_by_room, value) is not None


def _o2_dispatch_hazard(member, target_room, o2_ventable, ship_o2, value):
    """Return (suppress_unconditional, dark_low_hp) for a move into the broken O2 room (fail-closed on unknown HP)."""
    vis, vis_fires, _vis_o2, _vis_breaches = _room_vis_stats(target_room, value)
    hb = value(member, "health_bar")
    if not _integer(hb, 0):
        return True, False
    if hb <= 10:
        return True, False
    if vis_fires is not None:
        if vis_fires >= 2:
            return True, False
        if vis_fires == 1 and (hb <= 24 or (ship_o2 is not None and ship_o2 >= 50 and o2_ventable)):
            return True, False
    return False, (vis == 0 and hb <= 17)


def _o2_room_has_leave_exemption(room, boarder_rooms, value):
    _, vis_fires, _vis_o2, _ = _room_vis_stats(room, value)
    return (vis_fires is not None and vis_fires >= 2) or (room in boarder_rooms)


def _fill_o2_critic_feats(ship, systems, crew, value, out_row):
    """Populate purely visible [o2_down, o2_unocc_down, medbay_down] features, fail-closed 0.0 when missing."""
    o2_sys = _unique_system(systems, OXYGEN, value)
    if o2_sys is not None and value(o2_sys, "health") == 0:
        out_row[0] = 1.0
        o2_room_id = value(o2_sys, "room")
        if _integer(o2_room_id, 0) and value(ship, "crew") == len(crew):
            roster_valid = True
            occupied_by_human = False
            for member in crew:
                drone = value(member, "drone")
                on_ship = value(member, "ship")
                if not _is_bool(drone) or on_ship is None:
                    roster_valid = False
                    break
                if drone == 0 and on_ship == 0:
                    c_room = value(member, "room")
                    if not _integer(c_room, 0):
                        roster_valid = False
                        break
                    if c_room == o2_room_id:
                        occupied_by_human = True
            if roster_valid and not occupied_by_human:
                out_row[1] = 1.0
    med_sys = _unique_system(systems, MEDBAY, value)
    if med_sys is not None and value(med_sys, "health") == 0:
        out_row[2] = 1.0


def _survival_economy_crew_frame(
    frame, kind_ids, slot_maps, moves, recalls, rep, ox, dark_low, o2_broken_arr, o2_feats_row, row_idx
):
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    rooms = {r for r in rows("player_room") if frame.owners[r] == ship}
    crew, systems = rows("crew"), rows("system")
    _fill_o2_critic_feats(ship, systems, crew, value, o2_feats_row)

    own_room = _own_room_lookup(frame, rooms, value)
    boarder_rooms = {frame.owners[r] for r in rows("anon_crew") if frame.owners[r] in rooms}
    life = _broken_oxygen(systems, value)
    oxygen = own_room(life) if life is not None else None

    o2_exempt = False
    if life is not None:
        o2_room_id = value(life, "room")
        crit_hp_in_o2 = any(
            value(c, "drone") == 0
            and value(c, "ship") == 0
            and value(c, "room") == o2_room_id
            and (not _integer(value(c, "health_bar"), 0) or value(c, "health_bar") <= 17)
            for c in crew
        )
        o2_exempt = crit_hp_in_o2 or (oxygen is not None and _o2_room_has_leave_exemption(oxygen, boarder_rooms, value))
        if not o2_exempt:
            o2_broken_arr[row_idx] = 1.0
            if any(
                value(c, "drone") == 0
                and value(c, "ship") == 0
                and value(c, "room") == o2_room_id
                and value(c, "repairing") == 1
                for c in crew
            ):
                ox[recalls, 1] = 1.0

    counts_ok = all(
        value(ship, key) == len(items) for key, items in (("rooms", rooms), ("crew", crew), ("systems", systems))
    )
    damaged = _damaged_rooms(systems, own_room, value)
    if not (counts_ok and (damaged or oxygen is not None)):
        return
    marks = [r for r in rows("destination") if frame.owners[r] in rooms or frame.owners[r] == ship]
    occupied, _, _, senders, inbound, _, complete, counts_complete = _scan_roster(
        ship, crew, marks, own_room, value, counts_ok
    )
    doors = [r for r in rows("door") if frame.owners[r] == ship]
    airlocks = [r for r in rows("airlock") if frame.owners[r] == ship]
    safe_ventable, _, _ = _safe_vent_analysis(ship, rooms, systems, crew, marks, doors, airlocks, own_room, value)
    o2_ventable = (
        _o2_room_ventable(ship, rooms, oxygen, systems, crew, marks, doors, airlocks, own_room, value)
        if oxygen is not None
        else False
    )
    ship_o2 = value(ship, "oxygen")

    targets = damaged - occupied - inbound if complete else set()
    raw_dispatch = set()
    for index in moves:
        member, target = frame.first[index], frame.second[index]
        if member not in senders or target not in rooms:
            continue
        source = senders[member]
        if target in targets:
            if oxygen is not None and target == oxygen:
                suppress, dark_flag = _o2_dispatch_hazard(member, target, o2_ventable, ship_o2, value)
            else:
                suppress, dark_flag = _dispatch_hazard(member, target, safe_ventable, value)
            if not suppress:
                rep[index, 0] = 1.0
                raw_dispatch.add(index)
                if dark_flag:
                    dark_low[index] = 1.0
        if source != target and source in damaged and value(member, "repairing") == 1:
            hb = value(member, "health_bar")
            if oxygen is not None and source == oxygen:
                exempt = (not _integer(hb, 0) or hb <= 17) or _o2_room_has_leave_exemption(source, boarder_rooms, value)
            else:
                exempt = (_integer(hb, 0) and hb <= 24) or _room_has_leave_exemption(source, boarder_rooms, value)
            if not exempt:
                rep[index, 1] = 1.0

    if complete and oxygen is not None and oxygen not in occupied:
        if oxygen in inbound:
            if counts_complete and not o2_exempt:
                ox[recalls, 1] = 1.0
        elif _integer(value(life, "max_health"), 1):
            dispatch = [i for i in moves if i in raw_dispatch and frame.second[i] == oxygen]
            if dispatch:
                ox[dispatch, 0] = 1.0
                # Keep rep[dispatch, 0] == 1.0 alongside ox[dispatch, 0] == 1.0 (+2*log(8) dual boost).
                if len(dispatch) >= 2:
                    pilot = _pilot(systems, crew, value)
                    for i in dispatch:
                        ox[i, 2] = 1.0 if frame.first[i] == pilot else 0.0


def survival_economy_crew_signals(frames, schema, candidates):
    """v16 O2-revived repair/oxygen signals: (rep [B,C,2], ox [B,C,3], dark_low [B,C], o2_brk [B], o2_feats [B,3])."""
    n = len(frames)
    rep = np.zeros((n, candidates, 2), dtype=np.float32)
    ox = np.zeros((n, candidates, 3), dtype=np.float32)
    dark_low = np.zeros((n, candidates), dtype=np.float32)
    o2_brk = np.zeros((n,), dtype=np.float32)
    o2_feats = np.zeros((n, 3), dtype=np.float32)
    if "player_ship" not in schema.kinds or "system" not in schema.kinds:
        return rep, ox, dark_low, o2_brk, o2_feats
    move = schema.act("move") if "move" in schema.acts else None
    recall = schema.act("return_stations") if "return_stations" in schema.acts else None
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (
            "player_ship",
            "player_room",
            "crew",
            "system",
            "destination",
            "door",
            "airlock",
            "anon_crew",
        )
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    for i, frame in enumerate(frames):
        moves = np.flatnonzero(frame.acts == move) if move is not None else empty
        recalls = np.flatnonzero(frame.acts == recall) if recall is not None else empty
        _survival_economy_crew_frame(
            frame, kind_ids, slot_maps, moves, recalls, rep[i], ox[i], dark_low[i], o2_brk, o2_feats[i], i
        )
    return rep, ox, dark_low, o2_brk, o2_feats


def _economy_guidance_buy(frame, ship, weapons, store_item_kind, buys, hull_ok, hull, fuel_ok, fuel, value, out):
    if not len(buys) or store_item_kind is None:
        return
    missiles = value(ship, "missiles")
    missiles_ok = _integer(missiles, 0)
    has_missile_weapon = any(_integer(value(w, "missiles"), 1) for w in weapons)
    weapons_open_slot = value(ship, "weapons") == len(weapons) and len(weapons) < 4
    n_rows = len(frame.kinds)
    for idx in buys:
        target = frame.first[idx]
        if not (0 <= target < n_rows and frame.kinds[target] == store_item_kind):
            continue
        item_kind = value(target, "kind")
        if not _integer(item_kind, 0):
            continue
        ik = int(item_kind)
        needed = (
            (ik in REPAIR_STORE_KINDS and hull_ok and hull <= 22)
            or (ik == FUEL_STORE_KIND and fuel_ok and fuel <= 5)
            or (ik == MISSILES_STORE_KIND and missiles_ok and missiles <= 4 and has_missile_weapon)
            or (ik == WEAPON_STORE_KIND and weapons_open_slot)
            or ik == SYSTEM_STORE_KIND
        )
        if needed:
            out[idx, 4] = 1.0


def _economy_guidance_frame(frame, kind_ids, slot_maps, upgrades, upgrade_reactors, store_opens, buys, out):
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    systems = rows("system")
    weapons = [r for r in rows("weapon") if frame.owners[r] == ship]

    sh_row = _unique_system(systems, SHIELDS, value)
    sh_cap = value(sh_row, "capacity") if sh_row is not None else None
    wep_row = _unique_system(systems, WEAPONS, value)
    wep_cap = value(wep_row, "capacity") if wep_row is not None else None

    if len(upgrades):
        complete_shield = sh_row is not None and _integer(sh_cap, 0) and int(sh_cap) in (3, 5, 7)
        suppress_empty_wep = (
            wep_row is not None
            and value(ship, "weapons") == len(weapons)
            and _integer(wep_cap, 1)
            and all(_integer(value(w, "power"), 0) for w in weapons)
            and sum(int(value(w, "power")) for w in weapons) <= int(wep_cap)
        )
        for idx in upgrades:
            target = frame.first[idx]
            if complete_shield and target == sh_row:
                out[idx, 0] = 1.0
            if suppress_empty_wep and target == wep_row:
                out[idx, 1] = 1.0

    if len(upgrade_reactors):
        r_inst = value(ship, "reactor.installed")
        if _integer(sh_cap, 4) and _integer(r_inst, 0) and int(r_inst) < 10:
            out[upgrade_reactors, 2] = 1.0

    hull, scrap, fuel = value(ship, "hull"), value(ship, "scrap"), value(ship, "fuel")
    hull_ok, scrap_ok, fuel_ok = _integer(hull, 0), _integer(scrap, 0), _integer(fuel, 0)
    if (
        len(store_opens)
        and scrap_ok
        and ((hull_ok and hull <= 20 and scrap >= 12) or scrap >= 55 or (fuel_ok and fuel <= 4 and scrap >= 6))
    ):
        out[store_opens, 3] = 1.0

    _economy_guidance_buy(
        frame, ship, weapons, kind_ids.get("store_item"), buys, hull_ok, hull, fuel_ok, fuel, value, out
    )


def economy_guidance_signals(frames, schema, candidates):
    """Five visible economy-guidance markers [B, C, 5]: shield_bubble, empty_wep, reactor, store_open, buy_needed."""
    out = np.zeros((len(frames), candidates, 5), dtype=np.float32)
    act_ids = {
        name: schema.act(name)
        for name in ("upgrade", "upgrade_reactor", "store_open", "buy", "buy_confirm")
        if name in schema.acts
    }
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name) for name in ("player_ship", "system", "weapon", "store_item") if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    up_id = act_ids.get("upgrade")
    ur_id = act_ids.get("upgrade_reactor")
    so_id = act_ids.get("store_open")
    buy_id = act_ids.get("buy")
    buy_confirm_id = act_ids.get("buy_confirm")
    for i, frame in enumerate(frames):
        upgrades = np.flatnonzero(frame.acts == up_id) if up_id is not None else empty
        upgrade_reactors = np.flatnonzero(frame.acts == ur_id) if ur_id is not None else empty
        store_opens = np.flatnonzero(frame.acts == so_id) if so_id is not None else empty
        if buy_id is not None and buy_confirm_id is not None:
            buys = np.flatnonzero((frame.acts == buy_id) | (frame.acts == buy_confirm_id))
        elif buy_id is not None:
            buys = np.flatnonzero(frame.acts == buy_id)
        elif buy_confirm_id is not None:
            buys = np.flatnonzero(frame.acts == buy_confirm_id)
        else:
            buys = empty
        if len(upgrades) or len(upgrade_reactors) or len(store_opens) or len(buys):
            _economy_guidance_frame(frame, kind_ids, slot_maps, upgrades, upgrade_reactors, store_opens, buys, out[i])
    return out


def _drops_usable_bar(sys_row, drop_bars, b_max, b_used, value):
    """True when dropping drop_bars via PowerManager::DecreasePower frees at least one usable reactor/battery bar."""
    sys_pow = value(sys_row, "power")
    sys_bat = value(sys_row, "battery_power")
    if not (_integer(sys_pow, 0) and _integer(sys_bat, 0)):
        return False
    sys_pow_i, sys_bat_i = int(sys_pow), int(sys_bat)
    if drop_bars < 1 or sys_pow_i + sys_bat_i < 1:
        return False
    if b_max >= 1 and b_used >= 1 and sys_bat_i >= 1:
        return True
    return sys_pow_i >= 1 and drop_bars > sys_bat_i


def _system_power_down_drops(sys_id, sys_row, ship, rows, frame, value):
    """Bars dropped by power_down on sys_id, matching env/ftlenv/bars.py (Shields 1-2, Weapons/Drones _last_off)."""
    sys_pow = value(sys_row, "power")
    sys_bat = value(sys_row, "battery_power")
    if not (_integer(sys_pow, 0) and _integer(sys_bat, 0)):
        return 0
    avail = int(sys_pow) + int(sys_bat)
    if avail < 1:
        return 0
    if sys_id == SHIELDS:
        sys_eff = value(sys_row, "effective_power")
        if not _integer(sys_eff, 0) or int(sys_eff) < avail:
            return 0
        return 2 if ((int(sys_eff) - 1) % 2 == 1 and (avail - 1) % 2 == 1) else 1
    if sys_id in (WEAPONS, DRONES):
        kind_name, count_field = ("weapon", "weapons") if sys_id == WEAPONS else ("drone", "drones")
        items = [r for r in rows(kind_name) if frame.owners[r] == ship]
        if value(ship, count_field) != len(items):
            return 0
        by_slot = {}
        for item in items:
            slot = value(item, "slot")
            powered = value(item, "powered")
            i_pow = value(item, "power")
            i_bp = value(item, "bonus_power")
            if not (_integer(slot, 0) and _is_bool(powered) and _integer(i_pow, 0) and _integer(i_bp, 0)):
                return 0
            slot_i = int(slot)
            if slot_i in by_slot:
                return 0
            by_slot[slot_i] = (powered == 1, int(i_pow) - int(i_bp))
        left, dropped = 1, 0
        for slot_i in sorted(by_slot, reverse=True):
            is_on, need = by_slot[slot_i]
            if is_on:
                left -= need
                take = min(avail, max(0, need))
                avail -= take
                dropped += take
            if left <= 0:
                break
        return dropped
    return 1


def _ion_storm_engine_recovery_frame(frame, kind_ids, slot_maps, power_ups, power_downs, wep_offs, out):
    """Non-combat FTL-engine power recovery (even inside Ion Storms), battery-aware and never touching oxygen."""
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    ships = rows("player_ship")
    if len(ships) != 1:
        return
    ship = ships[0]
    systems = rows("system")
    if value(ship, "systems") != len(systems):
        return
    if not _known_noncombat(ship, rows("enemy_ship"), value):
        return
    eng = _unique_system(systems, ENGINES, value)
    if (
        eng is None
        or not _integer(value(eng, "health"), 1)
        or value(eng, "ion_locks") != 0
        or value(eng, "hack") != 0
        or value(eng, "effective_power") != 0
        or not _integer(value(eng, "capacity"), 1)
        or not _integer(value(eng, "max_power"), 1)
        or not _integer(value(eng, "power_cap"), 1)
    ):
        return
    r_max = value(ship, "reactor.max")
    r_used = value(ship, "reactor.used")
    b_max = value(ship, "reactor.battery_max")
    b_used = value(ship, "reactor.battery")
    if not (
        _integer(r_max, 0)
        and _integer(r_used, 0)
        and _integer(b_max, 0)
        and _integer(b_used, 0)
        and int(r_max) >= int(r_used)
        and int(b_max) >= int(b_used)
    ):
        return
    r_max_i, r_used_i, b_max_i, b_used_i = int(r_max), int(r_used), int(b_max), int(b_used)
    cur_spare = (r_max_i - r_used_i) + (b_max_i - b_used_i)
    if cur_spare >= 1:
        for index in power_ups:
            if frame.first[index] == eng:
                out[index, 1] = 1.0
    elif r_max_i + b_max_i >= 1:
        out[:, 0] = 0.0
        shed_targets = set()
        for sys_id in ION_STORM_SHED_SYSTEMS:
            sys_row = _unique_system(systems, sys_id, value)
            if sys_row is None or value(sys_row, "ion_locks") != 0 or value(sys_row, "hack") != 0:
                continue
            drop_bars = _system_power_down_drops(sys_id, sys_row, ship, rows, frame, value)
            if _drops_usable_bar(sys_row, drop_bars, b_max_i, b_used_i, value):
                shed_targets.add(sys_row)
        for index in power_downs:
            if frame.first[index] in shed_targets:
                out[index, 1] = 1.0
        if len(wep_offs):
            wep_row = _unique_system(systems, WEAPONS, value)
            if wep_row is not None and value(wep_row, "ion_locks") == 0 and value(wep_row, "hack") == 0:
                weapons = {r for r in rows("weapon") if frame.owners[r] == ship}
                for index in wep_offs:
                    target = frame.first[index]
                    if target not in weapons or value(target, "powered") != 1:
                        continue
                    w_pow = value(target, "power")
                    w_bp = value(target, "bonus_power")
                    if not (_integer(w_pow, 1) and _integer(w_bp, 0)):
                        continue
                    w_need = int(w_pow) - int(w_bp)
                    if _drops_usable_bar(wep_row, w_need, b_max_i, b_used_i, value):
                        out[index, 1] = 1.0


def survival_economy_spare_power_signals(frames, schema, candidates):
    """v16 spare-power markers [B, C, 2]: v13 spare_power plus storm-safe non-combat FTL engine power recovery."""
    out = np.zeros((len(frames), candidates, 2), dtype=np.float32)
    act_ids = {
        name: schema.act(name)
        for name in ("power_up", "power_down", "weapon_power_on", "weapon_power_off")
        if name in schema.acts
    }
    if not act_ids or "player_ship" not in schema.kinds:
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {
        name: schema.kind(name)
        for name in (GLOBAL, "player_ship", "enemy_ship", "system", "weapon", "drone")
        if name in schema.kinds
    }
    empty = np.empty(0, dtype=np.intp)
    p_up = act_ids.get("power_up")
    p_down = act_ids.get("power_down")
    w_on = act_ids.get("weapon_power_on")
    w_off = act_ids.get("weapon_power_off")
    for i, frame in enumerate(frames):
        power_ups = np.flatnonzero(frame.acts == p_up) if p_up is not None else empty
        power_downs = np.flatnonzero(frame.acts == p_down) if p_down is not None else empty
        wep_ons = np.flatnonzero(frame.acts == w_on) if w_on is not None else empty
        wep_offs = np.flatnonzero(frame.acts == w_off) if w_off is not None else empty
        if len(power_ups) or len(power_downs) or len(wep_ons) or len(wep_offs):
            _spare_power_frame_signals(frame, kind_ids, slot_maps, power_ups, power_downs, wep_ons, wep_offs, out[i])
            _ion_storm_engine_recovery_frame(frame, kind_ids, slot_maps, power_ups, power_downs, wep_offs, out[i])
    return out


# ---- v17 loot-wait flags (strictly visible-only, fail-closed; v12..v16 functions left untouched above) ----


def _loot_wait_crew_ok(ship, crew, value):
    """True when player_ship.crew is complete and every own controllable non-drone crew has health_bar > 10."""
    if value(ship, "crew") != len(crew):
        return False
    own_count = 0
    for member in crew:
        c_ship = value(member, "ship")
        c_ctrl = value(member, "controllable")
        c_drone = value(member, "drone")
        if not (_integer(c_ship, -1) and c_ship <= 1 and _is_bool(c_ctrl) and _is_bool(c_drone)):
            return False
        if c_ship == 0 and c_ctrl == 1 and c_drone == 0:
            own_count += 1
            if not _integer(value(member, "health_bar"), LOOT_WAIT_MIN_CREW_HB):
                return False
    return own_count >= 1


def _loot_wait_rooms_and_o2_ok(frame, ship, rows, value):
    """True when player rooms have no visible fires and unique O2 system is intact and powered."""
    rooms = [r for r in rows("player_room") if frame.owners[r] == ship]
    if value(ship, "rooms") != len(rooms):
        return False
    room_set = set(rooms)
    for room in rooms:
        vis = value(room, "visible")
        if not _is_bool(vis):
            return False
        if vis == 1 and value(room, "fires") != 0:
            return False
    systems = [s for s in rows("system") if frame.owners[s] == ship or frame.owners[s] in room_set]
    if value(ship, "systems") != len(systems):
        return False
    o2_sys = _unique_system(systems, OXYGEN, value)
    if o2_sys is None:
        return False
    return _integer(value(o2_sys, "health"), 1) and _integer(value(o2_sys, "effective_power"), 1)


def _loot_wait_map_open(frame, rows, value):
    """Return map.open bool when map/fleet contract passes, or None on fail-closed rejection."""
    maps = rows("map")
    if len(maps) != 1:
        return None
    world = maps[0]
    map_open = value(world, "open")
    choosing_sector = value(world, "choosing_sector")
    if not (_is_bool(map_open) and _is_bool(choosing_sector)):
        return None
    if map_open == 0:
        return False
    if choosing_sector == 1:
        return True
    if value(world, "beacons_remembered") != 0:
        return None
    here_id = value(world, "here")
    if not _integer(here_id, 0):
        return None
    beacons = [b for b in rows("beacon") if frame.owners[b] == world]
    if value(world, "locations") != len(beacons):
        return None
    current = []
    for b in beacons:
        if value(b, "remembered") != 0:
            return None
        bid = value(b, "id")
        if not _integer(bid, 0):
            return None
        if bid == here_id:
            current.append(b)
    if len(current) != 1 or value(current[0], "fleet") != 0:
        return None
    return True


def _loot_wait_for_frame(frame, kind_ids, slot_maps):
    """Return (open_map_hold, departure_jump_hold) visible-only fail-closed booleans for one frame."""
    rows, value = _frame_accessors(frame, kind_ids, slot_maps)
    globals_ = rows(GLOBAL)
    ships = rows("player_ship")
    enemies = rows("enemy_ship")
    if len(globals_) != 1 or len(ships) != 1 or len(enemies) != 1:
        return False, False
    g, ship, enemy = globals_[0], ships[0], enemies[0]
    if value(enemy, "destroyed") != 1 or value(enemy, "hostile") != 1:
        return False, False
    if value(ship, "jumping") != 0 or value(ship, "intruder_alert") != 0:
        return False, False
    if any(
        value(g, field) != 0
        for field in ("hazards.sun_level", "hazards.asteroids", "hazards.pulsar_level", "hazards.pds")
    ):
        return False, False
    ship_o2 = value(ship, "oxygen")
    if not (
        _integer(value(ship, "hull"), LOOT_WAIT_MIN_HULL)
        and ship_o2 is not None
        and math.isfinite(float(ship_o2))
        and float(ship_o2) >= LOOT_WAIT_MIN_OXYGEN
    ):
        return False, False
    if not _loot_wait_rooms_and_o2_ok(frame, ship, rows, value):
        return False, False
    if not _loot_wait_crew_ok(ship, rows("crew"), value):
        return False, False
    projectiles = rows("projectile")
    if value(g, "projectiles") != len(projectiles) or any(value(p, "owner") != 0 for p in projectiles):
        return False, False
    if len(rows("option")) != 0 or value(g, "can.choose") != 0:
        return False, False
    if any(value(d, "options") != 0 for d in rows("dialog")):
        return False, False
    if not (
        _integer(value(g, "limits.requests"), LOOT_WAIT_MIN_REQUESTS)
        and _integer(value(g, "limits.beacon"), LOOT_WAIT_MIN_BEACON)
    ):
        return False, False
    map_open = _loot_wait_map_open(frame, rows, value)
    if map_open is None:
        return False, False
    return True, map_open


def loot_wait_frame_flags(frames, schema):
    """Per-frame visible v17 loot-wait flags [B, 2]: (open_map_hold, departure_jump_hold), fail-closed."""
    out = np.zeros((len(frames), 2), dtype=np.float32)
    if not _LOOT_WAIT_KINDS.issubset(schema.kinds):
        return out
    slot_maps = [{name: idx for idx, name in enumerate(fields)} for fields in schema.fields]
    kind_ids = {name: schema.kind(name) for name in _LOOT_WAIT_KINDS}
    for i, frame in enumerate(frames):
        open_hold, dep_hold = _loot_wait_for_frame(frame, kind_ids, slot_maps)
        if open_hold:
            out[i, 0] = 1.0
        if dep_hold:
            out[i, 1] = 1.0
    return out
