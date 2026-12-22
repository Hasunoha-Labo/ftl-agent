"""The result of each fight, written by the run itself into its record, never to the bot.

A fight is read from the run's own lines only: the fight record (ftlenv/events.py) and the decision
lines the runner writes (their raw state, never the bot's observation). Fights.add takes every line
as it is written and gives back the result lines of the fights that closed; scripts/fightcheck.py
gives it the lines of a recorded run again and compares. Everything in a result line comes from
those lines.

Where a fight begins and ends, from the game's own state as the record has it:
  begins  the first "status" record in which the player's enemy (a ship by its number, from the
          "ship" record of WorldManager::CreateShip) is hostile and not destroyed, the player's
          ship not destroyed: on arrival at a hostile ship, or when an event choice turns a ship
          hostile. A new ship at the next beacon has a new number, so it is a new fight, whatever
          its class; each stage of the flagship is a ship of its own (CreateShip at each stage)
  ends    at the first of these, in the record's order:
          dead_crew       the game made the enemy's dead-crew outcome event (not the flagship's
                          boss_automated: it fights on)
          gotaway         the game made its got-away outcome event (it had jumped away)
          destroyed       the enemy's destroyed flag, with its hull at 0
          removed         the destroyed flag with hull left; dead_crew or gotaway when the game's
                          outcome event that follows says so (the end is still the flag's record)
          surrendered     hostility cleared, and an event of a surrender outcome of this fight
                          then made peace (kept the ship at the beacon, not hostile): it was accepted
          hostility_ended hostility cleared otherwise
          enemy_gone      the player's enemy became another ship, or none (its hull then unknown;
                          another hostile ship begins a fight of its own at the same record)
          jumped_away     the player's ship began a jump (the "jump" record of ShipManager::
                          JumpLeave, the counters before it takes the fuel)
          ship_lost       the player's ship destroyed
          run_ended       the run ended with the fight open (the summary line says how)
  closes  when the player's ship arrives from its next jump (or, after the player's loss, never
          before the run's end), at the next fight's start, or at the run's end: what happens
          between the end and the close (shots still in space, damage, the reward) is the line's
          "after_end". The result line is written then, after the line it closed under
          ("closed": the closing record's place; None at the run's end)
The reward is what the fight's own outcome events gave the player: the "resources" records
(WorldManager::ModifyResources) of those events and of the events their choices lead to, which the
bridge ties to the outcome's number, applied before the fight closed. Other events at the beacon
(a store, a choice that starts the next fight) are not its reward. Items are those the events asked to
give, less those sent to the full-cargo event (full_cargo); crew, the change in the living crew. A fight
that closes without any has no reward (the line says why).

Hull at start and end: the counters the boundary records carry (that moment). Systems and crew:
the state records the bridge writes right after each boundary record (none in a fight that ended by
the next ship, for the old enemy). Its decisions (their numbers are given; None where no decision
line falls inside the fight), by their place in the record: the first written after the start record
and the last written before the end record.
A shot's fate is the first hit, else the last answer the record gives it, else how it was freed:
flew_out (past the bounds of space, met by nothing), not_reached (a beam that ended before it was
checked against the ship it was aimed at), cleared (the game cleared space: a jump, the run's end), or
in_space (not freed before its fight closed). unknown: freed, and nothing in the record says why (none
on the game so far; scripts/fightcheck.py reports one). A shot whose fate comes after its own fight
closed is told by the fight under way then ("earlier_shots": the fight it was made in, its side and kind, the fate).
What each ship did ("actions": player, enemy) counts the records of its controls between start and end, by
"what/by": an action and who took it (cloak and battery as _on and _off; what is done again frame after frame, an order,
a door, a request or an act, counts once, and how many times more under "again_"), a
weapon or drone switched, deployed or dead, a change of a system's bars ("power"), and the enemy AI's own mark
(surrendered, escaping, stalemate; "_ended" when it is taken back), each of these with where the bridge found it
("loop", "ai": inside either ship's loop or the enemy's AI; "elsewhere").
Under the coverage aid (vanilla/lua/boost.lua writes the counters too) what was spent is unknown.
"""

from collections import Counter, defaultdict

from . import events as E

SIDES = {0: "player", 1: "enemy"}
COUNTERS = ("missiles", "drone_parts", "fuel")
FATES = (
    "hit",
    "stopped",
    "missed",
    "no_room",
    "met_shot",
    "met_drone",
    "flew_out",
    "not_reached",
    "cleared",
    "in_space",
    "unknown",
)
# the kinds whose shield answer Projectile::CollisionCheck acts on (0x446f90); beams, bombs and defense
# shots have their own CollisionCheck, whose verdict the "verdict" records carry
PROJECTILE_RULE = {"laser", "missile", "asteroid"}


def flags(value):
    return {name for index, name in enumerate(E.FIGHT_STATE) if value >> index & 1}


def side(number):
    return SIDES.get(number, "none")


def fate_of(event, projectile):
    """The fate one record settles for its shot, or None: from its call site and answer only."""
    kind = event["kind"]
    if kind == "shield":
        if event["answer"] == 3:
            return "missed"  # the evasion roll at the bubble said miss
        if event["answer"] == 2 and projectile in PROJECTILE_RULE:
            stopped = event["layers_met"] > event["piercing"] or event["super_met"] > 0
            return "stopped" if stopped else None
        return None
    if kind == "area":
        if event["room"] is None:
            return "no_room"
        return "hit" if event["hit"] else "missed"
    if kind == "system" and event["site"] == E.SYSTEM_HIT:
        return "hit"
    if kind in ("hull", "system") and event["site"] in E.BEAM_SITES:
        return "hit"  # a beam has no DamageArea answer: its damage is its hit
    if kind == "beam":
        return "hit"  # through the shields and into a room
    if kind == "verdict":
        return verdict_fate(projectile, E.verdicts(projectile, event["after"]))
    if kind == "drone_hit":
        return "met_drone" if event["answer"] == 1 else None  # dodged: it flies on
    if kind == "down":
        return "met_shot"  # it met another projectile in space: both end
    return None


def verdict_fate(projectile, held):
    """What a beam's, a bomb's or a defense battery's shot's own verdict settles, or None: a beam through
    the shields is settled by the rooms it enters, a bomb or shot that goes off by the ship's answer."""
    if projectile == "beam":
        return "stopped" if "checked" in held and "pierced" not in held else None
    if "missed" in held:
        return "missed"
    return "stopped" if "super_shield" in held else None


def end_fate(event, projectile, fate, held):
    """The fate of a shot as it is freed: the one it has, or how it was freed. held: the last verdict it
    held (a beam's among them: let through after it was stopped, and into no room)."""
    if projectile == "beam" and fate in (None, "stopped") and "pierced" in held and "checked" in held:
        return "no_room"
    if fate is not None:
        return fate
    if event["by"] == "cleared":
        return "cleared"
    if projectile == "beam" and "checked" not in held:
        return "not_reached"
    return "flew_out" if "dead" in E.flags(event["flags"]) else "unknown"


def cause_of(event, shots):
    """What a hull or system record was caused by, as a key: "projectile/side/source" for a shot
    (e.g. "laser/enemy/weapon"), "explosion" for a system's explosion, "ion_at_bubble", else the
    game's call site that wrote it ("site:0x4c5e5c"; events.SITES names them)."""
    if event["kind"] == "hull" and event["site"] == E.EXPLOSION:
        return "explosion"
    shot = shots.get(event.get("shot"))
    if shot:
        return f"{shot['projectile']}/{shot['side']}/{shot['source']}"
    if event["kind"] == "system" and event["site"] == E.ION_AT_BUBBLE:
        return "ion_at_bubble"
    return f"site:{event['site']:#x}"


def kept(counts):
    """A tally as the result line keeps it: health in hundredths (the record's sums are exact), no zero."""
    return {key: round(value, 2) if isinstance(value, float) else value for key, value in counts.items() if value}


def crew_cause(record, shots):
    """What a crew record's change was caused by, as a key: the shot's "projectile/side/source" while a
    projectile of the record was being updated, else the cause's name (events.CREW_CAUSES), else the
    address ("site:0x...", a cause the code has no name for: scripts/fightcheck.py reports it)."""
    shot = shots.get(record["projectile"])
    if shot:
        return f"{shot['projectile']}/{shot['side']}/{shot['source']}"
    return E.CREW_CAUSES.get(record["cause"]) or f"site:{record['cause']:#x}"


# a kind that tells of a place on a ship: its parts of the result line, what began and what ended
HAZARDS = {"fire_tile": ("fires", "fires_out"), "breach": ("breaches", "breaches_out")}


def hazard_cause(record, shots):
    """What a tile began burning or a section was breached from, as a key: the shot's
    "projectile/side/source" while a projectile was being updated, else where the bridge saw it ("loop":
    in the ship's own update, its fires spreading among them; "hit": a hit with no projectile, the
    sun's; "reply": outside both, an event's among them)."""
    shot = shots.get(record["shot"])
    if shot:
        return f"{shot['projectile']}/{shot['side']}/{shot['source']}"
    return record["seen"]


# the records the bridge writes the state of both ships after (system_state, crew_state)
STATE_AFTER = {"status", "outcome", "jump", "final"}


def ship_state(state, owner):
    """Systems and crew of one ship, from the state records after a boundary record: its systems,
    and its own crew members (in either ship's list) that are alive, not drones."""
    crew = [c for c in state["crew"] if c["owner"] == owner]
    alive = [c for c in crew if not c["drone"] and not c["dead"] and c["health"] > 0]
    return {
        "systems": dict(state["systems"].get(owner, {})),
        "crew": len(alive),
        "crew_health": round(sum(c["health"] for c in alive), 1),
    }


# why a result line's end says what it says ("note")
NOTES = (
    "no_reward_before_close",  # the fight closed (our jump, the next fight) before the game gave anything
    "no_reward_before_run_end",  # the run ended before the game gave anything
    "run_ended",  # the run ended with the fight under way: its end is the run's last state ("run": how)
    "no_final_state",  # the run ended with the fight under way, and its last state was not read (a fault)
)


def unit_change(record):
    """What a unit record says happened, in one word: a weapon on or off; a drone out (deployed), in, or dead."""
    old, new, kind = record["before"], record["after"], record["list"]
    if kind == "weapon":
        if (old ^ new) & 2:
            return "weapon_on" if new & 2 else "weapon_off"
        return "weapon_listed"  # put into its slot, or taken out of it
    for bit, name in ((8, "dead"), (16, "arrived")):
        if new & bit and not old & bit:
            return f"{kind}_{name}"
    if (old ^ new) & 4:
        return f"{kind}_out" if new & 4 else f"{kind}_in"
    return f"{kind}_on" if (new & 2) > (old & 2) else f"{kind}_off" if (old & 2) > (new & 2) else f"{kind}_listed"


def ordered(record):
    """What a record of where the crew is sent or of a door did, as did: an order by its task ("order" without one;
    "_not_moved": the game did not move the member), a task by what it became, a door opened or closed ("_again": it
    was already)."""
    kind = record["kind"]
    if kind == "order":
        what = f"order_{record['task']}" if record["task"] else "order"
        return {f"{what}{'' if record['goes'] else '_not_moved'}/{record['by']}": 1}
    if kind == "task":
        return {f"task_{record['task']}/{record['by']}": 1}
    again = "_again" if record["open"] == record["open_before"] else ""
    return {f"door_{'opened' if record['open'] else 'closed'}{again}/{record['by']}": 1}


def again(record):
    """The key a record is counted under where the game did again what it says (events.Cycles)."""
    return f"again_{record['what'] if record['kind'] == 'act' else record['kind']}/{record['by']}"


def whose(record):
    """The ship a record of "actions" counts for: whose crew an order or a task is to, else the ship it is of."""
    return record["owner"] if record["kind"] in ("order", "task", "repeats") else record["ship"]


# the acts whose before and after are 0 and 1: the record says which way
BOTH_WAYS = ("cloak", "battery")


def did(record):
    """What a record of a ship's controls says it did, as the keys it is counted under ("what/by")."""
    kind = record["kind"]
    if kind == "act":
        what = record["what"]
        if what in BOTH_WAYS:
            what += "_on" if record["after"] else "_off"
        return [f"{what}/{record['by']}"]
    if kind in E.ORDER_KINDS:
        return ordered(record)
    if kind == "request":
        what = "send" if record["after"] > 0 else "recall" if record["after"] < 0 else "ended"
        return [f"request_{what}/{record['by']}"]
    where = record["where"]
    if kind == "unit":
        return [f"{unit_change(record)}/{where}"]
    if kind == "power":
        return [f"power/{where}"]
    if kind == "intent":
        new = record["after"] & ~record["before"]
        began = [f"{name}/{where}" for i, name in enumerate(E.INTENT_FLAGS) if new >> i & 1]
        ended = record["before"] & ~record["after"]
        return began + [f"{name}_ended/{where}" for i, name in enumerate(E.INTENT_FLAGS) if ended >> i & 1]
    return []


class Fight:
    def __init__(self, number, enemy, stage, start):
        self.number, self.enemy, self.stage = number, enemy, stage
        self.start = start  # the record that began it
        self.end = self.how = None
        self.outcomes = []  # [what, frame] of the game's outcome events for this enemy
        self.numbers = set()  # their numbers (the resources records of their events carry them)
        self.surrenders = set()  # the numbers of its surrender outcomes
        self.peace = False  # an event of one of them made peace
        self.first = self.last = None  # decision lines inside it
        self.after_end = []  # records after the end, before the close
        self.during = []  # records between start and end
        self.max_hull = {}
        self.shots = []  # the shots made while it was under way
        self.earlier = Counter()  # (fight, side, projectile, fate) of earlier fights' shots settled here
        self.closed = False

    def given(self):
        """The resources records that are this fight's reward: those of the events of its own outcome
        events (the outcome number the bridge tied them to), applied before it closed."""
        return [
            record
            for record in self.during + self.after_end
            if record["kind"] == "resources" and record["outcome"] is not None and record["outcome"] in self.numbers
        ]

    def has_reward(self):
        keys = ("scrap", "fuel", "missiles", "drone_parts", "items", "crew_added")
        return any(any(record[key] for key in keys) for record in self.given())

    def result(self, shots, note=None, aided=False):
        start, end = self.start, self.end
        out = {
            "fight": self.number,
            "enemy": self.enemy,
            "stage": self.stage,
            "sector": None,
            "beacon": None,
            "against": None,
            # seq: the boundary record's place in the run's fight record (from 0), which orders
            # records of one frame (several paused loops share a frame number)
            "start": {"frame": start["frame"], "seq": start["seq"], "decision": None},
            "end": {
                "frame": end["frame"] if end else None,
                "seq": end["seq"] if end else None,
                "decision": None,
                "how": self.how,
            },
        }
        first, last = self.first, self.last
        if first:
            star_map = first["raw"].get("map") or {}
            out.update(sector=star_map.get("sector"), beacon=star_map.get("here"))
            out["against"] = (first["raw"].get("enemy") or {}).get("name")
            out["start"]["decision"] = first["n"]
        if last:
            out["end"]["decision"] = last["n"]
        out["outcomes"] = self.outcomes
        if note:
            out["end"]["note"] = note
        ships = {}
        for owner, key in SIDES.items():
            hull = "hull" if key == "player" else "enemy_hull"
            # the old enemy's state at an end by the next ship is unknown (the records are the next one's)
            gone = self.how == "enemy_gone" and key == "enemy"
            ships[key] = {
                "start": {"hull": start[hull], **(ship_state(start["state"], owner) if "state" in start else {})},
                "end": {
                    "hull": end[hull] if end else None,
                    **(ship_state(end["state"], owner) if end and "state" in end and not gone else {}),
                },
            }
        out["ships"] = ships
        out.update(self.tallies(shots))
        # under the coverage aid the counters are written by the aid too: what was spent is unknown
        spent = {key: start[key] - end[key] for key in COUNTERS} if end and not aided else None
        # what the counters lost between the boundaries, less what events gave inside them
        if spent is not None:
            for record in self.during:
                if record["kind"] == "resources":
                    for key in COUNTERS:
                        spent[key] += record[key]
        reward, given = Counter(), self.given()
        for record in given:
            for key in ("scrap", "fuel", "missiles", "drone_parts"):
                reward[key] += record[key]
            reward["crew"] += record["crew_added"]  # the change in the living crew, not what was asked
            full = {E.OVERFLOW_ITEMS[what] for what in record["full"]}
            for index, item in enumerate(E.ITEMS):
                if record["items"] >> index & 1:  # asked for: stored, or sent to the full-cargo event
                    reward["full_cargo" if item in full else item] += 1
        out["spent"] = spent
        keys = ("scrap", "fuel", "missiles", "drone_parts", *E.ITEMS, "full_cargo", "crew")
        out["reward"] = {key: reward[key] for key in keys}
        out["reward_records"] = len(given)
        return out

    def kept(self, key, hull):
        top = self.max_hull.get(key)
        hull = max(hull, 0)
        return min(hull, top) if top is not None else hull

    def tallies(self, shots):
        fired = defaultdict(Counter)
        crew_lasers = Counter()
        for shot in self.shots:
            if shot["maker"] == "crew":  # drawn only: built on the stack and kept by the crew's animation
                crew_lasers[shot["side"]] += 1
                continue
            key = (shot["side"], shot["source"], shot["slot"], shot["name"], shot["projectile"])
            if shot["maker"] in E.LAUNCHED and not shot["fired"]:  # made, never let go into space
                fired[key]["unlaunched"] += 1
                continue
            fate = shot["fate"] or "in_space"
            fired[key]["fired"] += 1
            fired[key][fate if not shot["fate_after_end"] else f"{fate}_after_end"] += 1
        # crew: the health its own crew lost, by cause; crew_healed, what it gained; deaths, the members
        # whose health reached 0; drones, the health its drones lost (not crew); fires, the tiles that
        # began burning, by cause; fires_out, the tiles that stopped, by where the bridge saw it; breaches and
        # breaches_out, the same of the sections of its hull; intruders and intruders_out, the members that
        # became intruders aboard it and stopped, by how (events.HOWS, "/drone" for a drone)
        parts = (
            "hull",
            "repair",
            "systems",
            "ion",
            "crew",
            "crew_healed",
            "deaths",
            "drones",
            "intruders",
            "intruders_out",
            *(p for pair in HAZARDS.values() for p in pair),
        )
        acts = {key: Counter() for key in SIDES.values()}  # what each ship did, by whom (did)
        cycles = E.Cycles()  # all a repeats record counts is of the fight it is in (a fight's start and end end it)
        for record in self.during:
            if record["kind"] not in (*E.CONTROL_KINDS, *E.ORDER_KINDS) or whose(record) not in SIDES:
                continue
            repeated = cycles.add(record)
            acts[SIDES[whose(record)]].update(
                map(again, repeated) if record["kind"] == "repeats" else did(record),
            )
        damage = {key: {part: Counter() for part in parts} for key in SIDES.values()}
        late = {key: {part: Counter() for part in parts} for key in SIDES.values()}
        for records, into in ((self.during, damage), (self.after_end, late)):
            for record in records:
                if record["kind"] == "hull" and record["ship"] in SIDES:
                    key = SIDES[record["ship"]]
                    # the game keeps the hull within 0..max only in Ship::OnLoop (Ship::ProjectileStrike
                    # writes it unchecked, 0x4a2bf2): each side is taken as the game will keep it
                    change = self.kept(key, record["before"]) - self.kept(key, record["after"])
                    if change > 0:
                        into[key]["hull"][cause_of(record, shots)] += change
                    elif change < 0:
                        into[key]["repair"][cause_of(record, shots)] -= change
                elif record["kind"] == "system" and record["ship"] in SIDES and record["system"] is not None:
                    key = SIDES[record["ship"]]
                    change = record["health_before"] - record["health_after"]
                    if change > 0:
                        into[key]["systems"][cause_of(record, shots)] += change
                    locked = record["ion_after"] - record["ion_before"]
                    if locked > 0:  # ion: the system's locks, not its health
                        into[key]["ion"][cause_of(record, shots)] += locked
                elif record["kind"] == "crew":
                    key, cause, change = (
                        "enemy" if record["enemy_crew"] else "player",
                        crew_cause(record, shots),
                        record["change"],
                    )
                    if record["drone"]:
                        into[key]["drones"][cause] -= min(change, 0)
                        continue
                    into[key]["crew" if change < 0 else "crew_healed"][cause] += abs(change)
                    into[key]["deaths"][cause] += record["died"]
                elif record["kind"] == "intruder" and record["ship"] in SIDES:
                    part = "intruders" if record["started"] else "intruders_out"
                    into[SIDES[record["ship"]]][part][record["how"] + ("/drone" if record["drone"] else "")] += 1
                elif record["kind"] in HAZARDS and record["ship"] in SIDES:
                    key, (began, ended) = SIDES[record["ship"]], HAZARDS[record["kind"]]
                    if record["started"]:
                        into[key][began][hazard_cause(record, shots)] += 1
                    else:
                        into[key][ended][record["seen"]] += 1
        return {
            "earlier_shots": [
                {"fight": number, "side": s, "projectile": kind, "fate": fate, "count": count}
                for (number, s, kind, fate), count in sorted(self.earlier.items())
            ],
            "fired": [
                {"side": s, "source": src, "slot": slot, "name": name, "projectile": kind, "fired": 0, **dict(counts)}
                for (s, src, slot, name, kind), counts in sorted(fired.items(), key=lambda item: str(item[0]))
            ],
            "crew_lasers": dict(crew_lasers),
            "actions": {key: dict(sorted(counts.items())) for key, counts in acts.items()},
            "damage": {key: {part: kept(counts) for part, counts in parts.items()} for key, parts in damage.items()},
            "after_end": {key: {part: kept(counts) for part, counts in parts.items()} for key, parts in late.items()},
        }


class Fights:
    """The fights of one run, from its lines in the order they are written. add(line) -> the result
    lines ({"fight": ...}) of the fights that this line closed. finish(summary) closes the last."""

    def __init__(self, aided=False):
        self.aided = aided  # under the coverage aid (vanilla/lua/boost.lua writes the counters itself)
        self.state = None  # the state records after the last boundary record
        self.number = 0
        self.open = None  # the fight under way, or ended and waiting for its reward
        self.shots = {}
        self.raw = None  # the last decision line's state
        self.final = None  # the "final" record, once the run has ended
        self.hostile = 0  # the enemy the last status record showed in a fight's state (0: none)
        self.seq = 0  # the next record's place in the run's fight record

    def add(self, line):
        if "raw" in line:
            return self.decision(line)
        if "events" in line:
            closed = []
            for event in line["events"]:
                record = E.named(event)
                record["seq"], self.seq = self.seq, self.seq + 1
                closed.extend(self.event(record))
            return closed
        return []

    def decision(self, row):
        self.raw = row["raw"]
        fight = self.open
        if fight:
            for key in SIDES.values():
                top = (row["raw"].get(key) or {}).get("max_hull")
                if top is not None:
                    fight.max_hull.setdefault(key, top)
            # by place in the record, not by frame (paused loops share a frame): the decision's state
            # is after every record written before it (self.seq of them)
            if fight.end is None or self.seq <= fight.end["seq"]:
                if fight.first is None:
                    fight.first = row
                fight.last = row
        return []

    def close(self, note=None, at=None):
        """at: the place of the record that closed it (None: the run's end)."""
        fight, self.open = self.open, None
        fight.closed = True
        return [{"fight": fight.result(self.shots, note, self.aided) | {"closed": at}}]

    def event(self, record):
        kind = record["kind"]
        closed = []
        if kind in ("make", "fire") or record.get("shot") is not None:
            self.shot(record)
        if kind == "down" and record["by"] is not None:  # the asking shot ends with the target
            self.shot(dict(record, shot=record["by"]))
        fight = self.open
        if fight and fight.end is not None:  # ended: what follows is after its end, until it closes
            arrived = kind == "arrive" and record["ship"] == 0  # our jump away from it has ended
            # a fight's state anew: not the same hostile enemy as at the last status record (our jump
            # flag, set after the jump record that ended it, changes the state, not the fight)
            starts = kind == "status" and self.begins(record) and record["enemy"] != self.hostile
            if arrived or starts:
                closed += self.close(None if fight.has_reward() else NOTES[0], record["seq"])
            else:
                fight.after_end.append(record)
        fight = self.open
        if kind == "final":
            self.final = record
            if fight is not None and fight.end is None:
                fight.during.append(record)
        elif kind == "status":
            if fight is None and self.begins(record):
                self.begin(record)
            elif fight is not None and fight.end is None:
                fight.during.append(record)
                how = self.ends(fight, record)
                if how == "enemy_gone":  # the record is of the next ship: the old one's hull now is unknown
                    fight.end, fight.how = dict(record, enemy_hull=None), how
                    if self.begins(record):  # and it is a fight of its own, from this record on
                        closed += self.close(None if fight.has_reward() else NOTES[0], record["seq"])
                        self.begin(record)
                elif how:
                    fight.end, fight.how = record, how
            self.hostile = record["enemy"] if self.begins(record) else 0
        elif fight is not None and fight.end is None:
            fight.during.append(record)
            if kind == "jump" and record["ship"] == 0:
                fight.end, fight.how = record, "jumped_away"
            if kind == "outcome" and record["enemy"] == fight.enemy:
                if record["what"] in ("surrender", "stalemate_surrender"):
                    fight.surrenders.add(record["number"])
                if record["what"] in ("dead_crew", "gotaway"):
                    fight.end, fight.how = record, record["what"]
        if fight is not None:
            self.tell(fight, record)
        self.ship_states(record)
        return closed

    @staticmethod
    def tell(fight, record):
        """What an outcome or resources record tells a fight, under way or ended: its outcome events, and
        why it ended when the game says so only after the record that ended it."""
        kind = record["kind"]
        if kind == "outcome" and record["enemy"] == fight.enemy:
            fight.outcomes.append([record["what"], record["frame"]])
            fight.numbers.add(record["number"])
            # the game sets the destroyed flag first, then makes the outcome event that says why
            if fight.how == "removed" and record["what"] in ("dead_crew", "gotaway"):
                fight.how = record["what"]
        # the accepted surrender: an event of its surrender outcome keeps the ship at the beacon, not hostile.
        # The game clears the hostility from the chosen event (WorldManager::PauseLoop, 0x638976), then opens
        # that event's window, whose resources follow (CreateChoiceBox)
        peace = kind == "resources" and record["ship_present"] and not record["ship_hostile"]
        if peace and record["outcome"] in fight.surrenders:
            fight.peace = True
            if fight.how == "hostility_ended":
                fight.how = "surrendered"

    def ship_states(self, record):
        kind = record["kind"]
        if kind in STATE_AFTER:  # the state of both ships the bridge writes right after it
            self.state = record["state"] = {"systems": defaultdict(dict), "crew": []}
        elif kind == "system_state" and self.state is not None:
            self.state["systems"][record["ship"]][record["system"]] = [record["health"], record["max_health"]]
        elif kind == "crew_state" and self.state is not None:
            self.state["crew"].append(record)

    def begin(self, record):
        self.number += 1
        self.open = Fight(self.number, record["enemy"], record["stage"], record)

    def begins(self, record):
        state = flags(record["flags"])
        return record["enemy"] > 0 and "enemy_hostile" in state and not state & {"enemy_destroyed", "destroyed"}

    def ends(self, fight, record):
        state = flags(record["flags"])
        if "destroyed" in state:
            return "ship_lost"
        if record["enemy"] != fight.enemy:
            return "enemy_gone"
        if "enemy_destroyed" in state:
            return "destroyed" if record["enemy_hull"] <= 0 else "removed"
        if "enemy_hostile" not in state:
            return "surrendered" if fight.peace else "hostility_ended"  # or later, when one makes peace
        return None

    def shot(self, record):
        number = record.get("shot")
        if record["kind"] == "make":
            fight = self.open if self.open and self.open.end is None else None
            self.shots[number] = shot = {
                "side": side(record["ship"]),
                "maker": record["maker"],
                "projectile": record["projectile"],
                "source": record["maker"],
                "slot": None,
                "name": None,
                "fired": False,
                "fight": fight,
                "fate": None,
                "fate_after_end": False,
                "held": [],  # its last verdict (events.VERDICTS)
            }
            if fight:
                fight.shots.append(shot)
            return
        shot = self.shots.get(number)
        if shot is None:
            return
        if record["kind"] == "fire":
            shot["fired"] = True
            if record["by"] in ("weapon", "artillery"):
                shot["source"], shot["slot"] = record["by"], record["slot"]
            if record["by"] == "weapon" and self.raw:
                key = SIDES.get(record["ship"])
                weapons = (self.raw.get(key) or {}).get("weapons") or [] if key else []
                shot["name"] = next((w["name"] for w in weapons if w["slot"] == record["slot"]), None)
            return
        if record["kind"] == "verdict":
            shot["held"] = E.verdicts(shot["projectile"], record["after"])
        if record["kind"] == "end":
            if record["by"] == "weapon":  # never let go
                return
            fate = end_fate(record, shot["projectile"], shot["fate"], shot["held"])
            if fate == shot["fate"]:
                return
        else:
            fate = fate_of(record, shot["projectile"])
        if fate is not None and shot["fate"] != "hit":  # a hit stands: a beam goes on through other rooms
            fight = shot["fight"]
            if fight and fight.closed:  # its line is written: the fight under way now tells it, once
                if self.open and self.open is not fight and not shot.get("told"):
                    self.open.earlier[(fight.number, shot["side"], shot["projectile"], fate)] += 1
                    shot["told"] = True
                return
            shot["fate"] = fate
            shot["fate_after_end"] = bool(fight and fight.end is not None)

    def finish(self, summary):
        """The run ended: the fight still open closes with it, at the "final" record (the state the
        bridge wrote when the run ended), or with no end if the run has none (an environment fault)."""
        fight = self.open
        if fight is None:
            return []
        if fight.end is None:
            fight.how = "run_ended"
            fight.end = self.final
            closed = self.close(NOTES[2] if self.final else NOTES[3])
            closed[0]["fight"]["end"]["run"] = summary.get("ended_as") or summary.get("outcome")
            return closed
        return self.close(None if fight.has_reward() else NOTES[1])
