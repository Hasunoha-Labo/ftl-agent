"""Check the fight result lines of recorded runs (reads only).

just fightcheck [FOLDER_OR_FILE ...]   (default: every run under env/runs)

For each run file: its result lines ({"fight": ...}) are computed again from its own event and
decision lines (ftlenv/fightlog.py) and must be the same, line for line and in the same place (right
after the line that closed the fight; the last fight's before the summary line). Each result line
must also hold, from its own numbers:
  - every weapon's fates add up to what it released into space (shots made and never released are
    counted apart, as unlaunched)
  - each ship's hull at the end is its hull at the start less the damage plus the repairs counted
  - the fights are numbered from 1 and follow each other: none starts before the last one ended
Each event line must stand after the decision it names, and the decisions be numbered in turn; each record between two
decisions is of a frame from the first's to the second's, one after the last of none before it.
Then counts made again here from the run's own lines, without ftlenv/fightlog.py:
  - fights from the decisions: at every decision whose state shows a hostile enemy ship, neither
    destroyed, a result line is under way
  - shots from the fire records: each fight's released shots per side are the shots made inside it
    that a fire record follows, or that are in space as they are made (a drone's); its unlaunched
    shots, the others
  - what became of each shot: for each fight, the released shots of each side and kind by fate, as the
    records up to the fight's close say it, and none whose end the record cannot say ("unknown")
  - each shot made (a crew laser apart: drawn by its crew's animation) is closed by exactly one record: its end, its
    drop ("dropped") or, at the run's end, "alive", in a place it was found
  - the shots in space: at every decision, the state's projectiles by kind are the shots let into space
    (or made there) and not yet freed ("end"), exactly
  - a drone a shot destroyed goes dead in the unit records, by its own number, within a second
  - the state against the records of the ships' controls, between each two decisions: each system's bars (its own,
    the battery's, a Zoltan's), how far it is hacked, each weapon powered or not, each drone powered, deployed or
    dead, the ship cloaked or not, the crew held by mind control; each record begins where the one before ended
  - the acts against their effects, both ways: the switch records, a pulse and the hack it deepens, a hack and the
    system its drone was sent to, the crew of a teleport or mind control among the intruders, the surge's drones, the
    barrage's shots; the teleport a ship's AI asks for against the teleport; a surrender or an escape against the AI's
    own mark; no act through a call without a name
  - each start of cloaking, hacking and mind control has exactly one end: an act, by name, or its ship's own end
  - the power, switch, hacked, unit, intent and request records of one item follow each other without a gap, a weapon
    or drone replaced by two records
  - each fight's "actions": the records inside it
  - where the crew is sent: each "move" of ours the game took is an order record of the player; each member's order
    and task records without a gap; no member is in another room unsent; an order of the AI sets the task it is for
  - the doors: each door's records without a gap, the state's doors between each two decisions by their records
    exactly, and none changed unseen; each repeats record fits the records it repeats (events.Cycles), and stands in
    the same fight
  - a beam in a room and the hull and system it strikes there; where a shot was bound as it ended and where it was let
    go to; what an act of one outcome alone finds and leaves
  - the super shield: its records without a gap, and the state's at each decision
  - each shot's life, in the record's order: made once, let go at most once, closed once and nothing after (lives)
  - each stored fight's places (start, end, close) are records of their kind and frame (misplaced); a fight that fails
    this is held against nothing else by its places
  - hull from the boundary records: each fight's hull at its start and end are the boundary records'
    (found by their place in the record), and the hull records between them add up to the change
  - what each fight spent: its missiles are the missiles and bombs the player's weapons made inside it;
    no drone parts or fuel below zero
  - the state against the record, between each two decisions: each ship's hull moves by its hull
    records (each kept within 0, as the game keeps it), the player's missiles by the missiles and
    bombs its weapons made and what events gave, and each crew member's health by its crew records,
    by lifetime number, even after a member leaves the list (crew_evidence counts the endpoints that
    overlapping sums, a missing roster or the coverage aid leave without an independent reading)
  - each ship's living intruders, between each two decisions, by its intruder records, exactly
  - each room's burning tiles and hull breaches, between each two decisions, by their records, exactly (where the
    ship is the same one at both)
A record that does not hold together is a difference, said with the check and the line: a kind the format does not
know is refused where the line is read (unreadable), and whatever stops a check is caught in one place (guarded), which
each step of a run goes through and the run as a whole too. So no check stops at one, and no run at another.
Places nothing independent in a run shows, by how the record is made, are counted at the end with the reason
(no_second_source: the records; unheld_fields: single fields; crew_rooms: the crew; super_shields: the super shield):
the other checks may still find one, or not. What is held to more or less than the game's order has it is counted there
too, a sentence each (held_loosely).
The hull, missile and crew counts are not made under the coverage aid (vanilla/lua/boost.lua writes them
itself): such runs are counted apart.
A run file is "earlier" (another format: counted, not read), "later" (a format this code does not
know), "incomplete" (cut short: no summary line), "unreadable" (not whole gzip or JSON), or "disagrees" (its
first line and its summary say two kinds of run: ftlenv/kinds.py). A run that ended by an environment fault is
checked and counted apart, and how many of those checked are of which kind is said: a replay or a branch checked
is no run of play more. Exit status 1 on any difference and on any later, incomplete, unreadable or disagreeing
file.
"""

import itertools
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ftlenv import events, kinds
from ftlenv.fightlog import Fights
from ftlenv.game import FROZE, selection_froze

RUNS = Path(__file__).resolve().parents[1] / "runs"
FAILING = ("differs", "later", "incomplete", "unreadable", "disagrees")
NAMES = {
    "ok": "checked",
    "differs": "differ",
    "earlier": "recorded in an earlier format (play the seed again)",
    "later": "in a later format than this code reads",
    "incomplete": "cut short (no summary line)",
    "unreadable": "cannot be read whole",
    "disagrees": "say two kinds of run",
}
FLOAT = struct.Struct("<f")
SPENDS_MISSILES = {("missile", "weapon"), ("bomb", "weapon")}  # a player's shot that costs a missile


def lines_of(path):
    return list(kinds.rows(path, kinds.KINDS))  # a record's own arithmetic is checked whatever kind of run it is


def own_numbers(result, aided):
    """What a result line must hold from its own numbers: a list of problems. Under the coverage aid
    (vanilla/lua/boost.lua writes both hulls itself) the hulls are not checked."""
    problems = []
    for row in result["fired"]:
        named = ("side", "source", "slot", "name", "projectile", "fired", "unlaunched")
        fates = sum(count for key, count in row.items() if key not in named)
        if fates != row["fired"]:
            problems.append(
                f"{row['side']} {row['source']} {row['name'] or row['projectile']}: fates {fates}, fired {row['fired']}"
            )
    for key, ship in result["ships"].items() if not aided else ():
        start, end = ship["start"]["hull"], ship["end"]["hull"]
        if start is None or end is None:
            continue
        damage = result["damage"][key]
        expected = start - sum(damage["hull"].values()) + sum(damage["repair"].values())
        if expected != max(end, 0):
            problems.append(f"{key} hull: {start} at the start, {end} at the end, {expected} from the damage counted")
    return problems


def misread(event):
    """Whether an event is of no kind this format knows, or not as many values as its kind has."""
    known = isinstance(event, list) and event and isinstance(event[0], str) and event[0] in events.FIELDS
    return not known or len(event) != len(events.FIELDS[event[0]]) + 1


def stream_of(rows):
    """-> (records, decisions): every record of the run's fight record as a dict with its place
    ("seq", from 0), and every decision line with the number of records written before it ("at"); both with the line of
    the file they are in ("line"). ValueError: a record that is misread."""
    records, decisions = [], []
    for index, row in enumerate(rows):
        if "events" in row:
            for event in row["events"]:
                if misread(event):
                    raise ValueError(f"a record of no such kind or length: {str(event)[:80]}")
                records.append(events.named(event) | {"seq": len(records), "line": index + 1})
        elif "raw" in row:
            decisions.append(row | {"at": len(records), "line": index + 1})
    return records, decisions


def place_of(error):
    """Where in the file an exception came: the line in hand, and the record, of the innermost function that has one."""
    line, record, at = None, None, error.__traceback__
    while at:
        held = at.tb_frame.f_locals
        lines = [value["line"] for value in held.values() if isinstance(value, dict) and "line" in value]
        if isinstance(held.get("rows"), list) and isinstance(held.get("index"), int):
            lines.append(held["index"] + 1)
        line = lines[-1] if lines else line
        mine = [value for value in (held.get("r"), held.get("record")) if isinstance(value, dict) and "frame" in value]
        if mine:
            record = mine[0]
            line = record.get("line", line)
        at = at.tb_next
    places = ([f"line {line}"] if line else []) + ([f"frame {record['frame']}, {record.get('kind')}"] if record else [])
    return f" at {', '.join(places)}" if places else ""


def guarded(problems, test, *args):
    """What `test` gives of a run. None where its lines stop it, whatever way: that is one of its problems, with the
    place."""
    try:
        return test(*args)
    except Exception as error:  # noqa: BLE001 - a run may be broken in any way: each is said, and the next check goes on
        said = f"{test.__name__}: the record does not hold together{place_of(error)} ({type(error).__name__}: {error})"
        problems.append(said)
        return None


def unreadable(rows):
    """The event lines that hold a record of no known kind or not as many values as its kind has."""
    problems = []
    for index, row in enumerate(rows):
        problems += [
            f"line {index + 1}: a record of no such kind or length: {str(event)[:80]}"
            for event in row.get("events", ())
            if misread(event)
        ]
    return problems


def unrolled(records):
    """The records with, after each repeats record, those it stands for ("again": True), each with its own frame.
    -> (records, problems)"""
    cycles, out, problems = events.Cycles(), [], []
    for r in records:
        out.append(r)
        try:
            out += [line | {"again": True, "seq": r["seq"], "line": r.get("line")} for line in cycles.add(r)]
        except ValueError as error:
            problems.append(str(error))
    return out, problems[:3]


BOUNDARIES = ("status", "outcome", "jump", "final")  # the records a fight starts or ends at
CLOSINGS = ("arrive", "status")


def misplaced(fight, records):
    """What is wrong with the places of a stored fight in its record: None, or a problem. Its start is a status record
    and its end a boundary record, of the frames it says; it closes at the arrival or the next fight's start."""
    places = [("start", fight["start"], ("status",))]
    if fight["end"]["seq"] is not None:
        places.append(("end", fight["end"], BOUNDARIES))
    if fight["closed"] is not None:
        places.append(("close", {"seq": fight["closed"]}, CLOSINGS))
    for what, place, allowed in places:
        seq = place["seq"]
        if not isinstance(seq, int) or not 0 <= seq < len(records):
            return f"fight {fight['fight']}: its {what} is at {seq}, outside the {len(records)} records"
        found = records[seq]
        if found["kind"] not in allowed or place.get("frame", found["frame"]) != found["frame"]:
            return (
                f"fight {fight['fight']}: its {what} (record {seq}, frame {place.get('frame')}) is a {found['kind']} "
                f"record of frame {found['frame']}"
            )
    order = [place["seq"] for _, place, _ in places]
    return None if order == sorted(order) else f"fight {fight['fight']}: its places are out of order: {order}"


def well_placed(results, records):
    """-> (the stored fights whose places in the record are right, the problems of the others)"""
    astray = [misplaced(fight, records) for fight in results]
    right = [fight for fight, problem in zip(results, astray, strict=True) if not problem]
    return right, [problem for problem in astray if problem]


def placement(rows):
    """Every event line where the runner writes it: after the decision it names (-1: before the first),
    and the decisions numbered 0, 1, 2... in turn. A line out of its place is a broken record."""
    problems, last = [], -1
    for index, row in enumerate(rows):
        if "raw" in row:
            if row.get("n") != last + 1:
                problems.append(f"line {index + 1}: decision {row.get('n')} after decision {last}")
            last = row.get("n")
        elif "events" in row and row.get("after") != last:
            problems.append(f"line {index + 1}: record after decision {row.get('after')} found after decision {last}")
    return problems[:3]


def recount_frames(records, decisions):
    """Every record between two decisions is of a frame from the first's to the second's; one after the last decision of
    no frame before it.

    The decision's frame is the last one completed (main.lua: sim_frames), and what happens while the game stands still
    (the bot's inputs, a dialog) is of that frame; while a step runs, of the frame it simulates (mark_frame). The count
    begins at 0 with the run and goes on across a jump, and no generator set anew touches it. A "crew" record sums
    changes and is of the last one's frame, so that it may stand after a later one of another kind; but every reply
    writes the sums (crew_flush), ahead of the state it carries: none is of a frame before the decision's. The frames a
    "repeats" record says besides its own (first, last) are of what it repeats, and may be earlier."""
    problems = []
    for before, after in itertools.zip_longest(decisions, decisions[1:]):
        least, most = (line and line["raw"]["sim_frames"] for line in (before, after))
        for r in records[before["at"] : after and after["at"]]:
            if r["frame"] < least or (after and r["frame"] > most):
                until = f", before decision {after['n']} of frame {most}" if after else ""
                places = f"after decision {before['n']} of frame {least}{until}"
                problems.append(f"frame {r['frame']}: {r['kind']} record {places}")
    return problems[:3]


def inside(seq, fight):
    """The record at `seq` is between the fight's start and end records."""
    end = fight["end"]["seq"]
    return fight["start"]["seq"] < seq and (end is None or seq < end)


def recount_fights(results, decisions):
    """At every decision whose state shows a hostile enemy ship, neither ship destroyed, a fight is
    under way: its start record came before the decision, its end record (if any) not."""
    problems = []
    for row in decisions:
        raw = row["raw"]
        enemy, player = raw.get("enemy") or {}, raw.get("player") or {}
        if not enemy.get("hostile") or enemy.get("destroyed") or player.get("destroyed"):
            continue
        at = row["at"]
        if not any(f["start"]["seq"] < at and (f["end"]["seq"] is None or f["end"]["seq"] >= at) for f in results):
            problems.append(f"decision {row['n']}: a hostile {enemy.get('name')} and no fight under way")
    return problems[:3]


def recount_shots(results, records):
    """Each fight's released shots per side are the fire records of the shots made inside it; its
    unlaunched shots, those made there by a launcher that no fire record follows."""
    made, fired = {}, set()
    for record in records:
        if record["kind"] == "make" and record["maker"] != "crew":
            made[record["shot"]] = record
        elif record["kind"] == "fire":
            fired.add(record["shot"])
    problems = []
    for fight in results:
        released, unlaunched = Counter(), Counter()
        for shot, record in made.items():
            if inside(record["seq"], fight):
                side = {0: "player", 1: "enemy"}.get(record["ship"], "none")
                if shot in fired or record["maker"] not in events.LAUNCHED:  # the others are in space at once
                    released[side] += 1
                else:
                    unlaunched[side] += 1
        line_released, line_unlaunched = Counter(), Counter()
        for row in fight["fired"]:
            line_released[row["side"]] += row["fired"]
            line_unlaunched[row["side"]] += row.get("unlaunched", 0)
        if +line_released != +released or +line_unlaunched != +unlaunched:
            problems.append(
                f"fight {fight['fight']}: released {dict(line_released)} and unlaunched {dict(line_unlaunched)}, "
                f"the fire records give {dict(released)} and {dict(unlaunched)}"
            )
    return problems


def fate_again(records, projectile):
    """A shot's fate from its own records (those up to its fight's close), without ftlenv/fightlog.py."""
    fate, checked, through = None, False, False
    for r in records:
        new = None
        if r["kind"] == "verdict":
            held = events.verdicts(projectile, r["after"])
            checked, through = "checked" in held, "pierced" in held
            if projectile == "beam":
                new = "stopped" if checked and not through else None
            else:
                new = "missed" if "missed" in held else "stopped" if "super_shield" in held else None
        elif r["kind"] == "shield" and r["answer"] == 3:
            new = "missed"
        elif r["kind"] == "shield" and r["answer"] == 2 and projectile in ("laser", "missile", "asteroid"):
            new = "stopped" if r["super_met"] > 0 or r["layers_met"] > r["piercing"] else None
        elif r["kind"] == "area":
            new = "no_room" if r["room"] is None else "hit" if r["hit"] else "missed"
        elif (
            r["kind"] == "beam"
            or (r["kind"] == "system" and r["site"] == events.SYSTEM_HIT)
            or (r["kind"] in ("hull", "system") and r["site"] in events.BEAM_SITES)
        ):
            new = "hit"
        elif r["kind"] == "down":
            new = "met_shot"
        elif r["kind"] == "drone_hit" and r["answer"] == 1:
            new = "met_drone"
        elif r["kind"] == "end":
            if projectile == "beam" and checked and through and fate in (None, "stopped"):
                new = "no_room"
            elif fate is None and r["by"] == "cleared":
                new = "cleared"
            elif fate is None and projectile == "beam" and not checked:
                new = "not_reached"
            elif fate is None:
                new = "flew_out" if "dead" in events.flags(r["flags"]) else "unknown"
        if new is not None and fate != "hit":
            fate = new
    return fate or "in_space"


def recount_fates(results, records):
    """Each fight's released shots by side, kind and fate are what their own records say up to its close."""
    of, made, fired = defaultdict(list), {}, set()
    for record in records:
        if record["kind"] == "make":
            made[record["shot"]] = record
        elif record["kind"] == "fire":
            fired.add(record["shot"])
        if record.get("shot") is not None:
            of[record["shot"]].append(record)
        if record["kind"] == "down" and record["by"] is not None:
            of[record["by"]].append(record)
    problems = []
    for fight in results:
        closed = len(records) if fight["closed"] is None else fight["closed"]
        again, line = Counter(), Counter()
        for shot, record in made.items():
            if record["maker"] == "crew" or not inside(record["seq"], fight):
                continue
            if shot not in fired and record["maker"] in events.LAUNCHED:
                continue
            kind = record["projectile"]
            fate = fate_again([r for r in of[shot] if r["seq"] < closed], kind)
            again[{0: "player", 1: "enemy"}.get(record["ship"], "none"), kind, fate] += 1
        for row in fight["fired"]:
            for key, count in row.items():
                if key not in ("side", "source", "slot", "name", "projectile", "fired", "unlaunched"):
                    line[row["side"], row["projectile"], key.removesuffix("_after_end")] += count
        if +line != +again:
            problems.append(
                f"fight {fight['fight']}: fates {dict(line - again)}, the records give {dict(again - line)}"
            )
        if any(fate == "unknown" for _, _, fate in line):
            problems.append(f"fight {fight['fight']}: a shot freed for no reason the record says")
    return problems


def recount_space(records, decisions):
    """At every decision: the state's projectiles, by kind, are the shots the record let into space (a
    launched shot's fire, any other's make; not a crew laser, which is only drawn) and has not freed."""
    problems, live, made, at = [], {}, {}, 0
    for row in decisions:
        for r in records[at : row["at"]]:
            if r["kind"] == "make" and r["maker"] != "crew":
                made[r["shot"]] = r["projectile"]
                if r["maker"] not in events.LAUNCHED:
                    live[r["shot"]] = r["projectile"]
            elif r["kind"] == "fire":
                live[r["shot"]] = made.get(r["shot"], "shot never made")
            elif r["kind"] == "end":
                live.pop(r["shot"], None)
        at = row["at"]
        seen = Counter(events.TYPES[p["type"]] for p in (row["raw"].get("space") or {}).get("projectiles") or [])
        if +seen != Counter(live.values()):
            problems.append(
                f"decision {row['n']}: in space {dict(seen)}, the records give {dict(Counter(live.values()))}"
            )
    return problems[:3]


CLOSERS = ("end", "dropped", "alive")


def account(records):
    """How the shots a run made are closed: counts by "make", "crew laser", and each closing record's kind ("end",
    "dropped", "alive"), and the shots closed not exactly once, with how often."""
    counts, closed = Counter(), Counter()
    for r in records:
        if r["kind"] == "make":
            counts["make"] += 1
            if r["maker"] == "crew":
                counts["crew laser"] += 1
            else:
                closed[r["shot"]] += 0
        elif r["kind"] in CLOSERS:
            counts[r["kind"]] += 1
            closed[r["shot"]] += 1
    return counts, {shot: times for shot, times in closed.items() if times != 1}


WAITING = ("asteroid_queue", "battery_queue", "weapon", "artillery", "queue")  # where a shot is before it is let go


def life_problem(r, maker, fired):
    """What a record of a shot says that its life so far does not allow: None, or what. maker: its make's, fired:
    whether a fire record of it came before."""
    kind, launched = r["kind"], maker in events.LAUNCHED
    if maker == "crew" and kind in ("fire", *CLOSERS):
        return "a crew laser, which is drawn only"
    if kind == "fire":
        return "let go twice" if fired else None if launched else "let go, and it was in space as it was made"
    if kind == "dropped":
        return None if launched and not fired else "dropped before it was let go, and it was let go"
    if kind == "alive":
        space = fired or not launched
        fits = r["found"] == "space" if space else r["found"] in WAITING
        return None if fits or r["found"] == "nowhere" else f"{r['found']}, and {'let go' if space else 'never let go'}"
    if kind == "end" and r["by"] == "weapon":
        return "never let go, and it was" if fired else None
    if launched and not fired:
        if (kind == "end" and r["by"] != "space") or (kind == "verdict" and maker == "defense"):
            return None  # ended with the space its queue was of; decided as it is made
        return "before it was let go"
    return None


def lives(records):
    """Each shot's life, in the record's order: one make, at most one release, one end, drop or alive record, and
    nothing after it; a crew laser only its make. Nothing is told of a shot never made."""
    problems, made, fired, closed = [], {}, set(), {}
    for r in records:
        kind = r["kind"]
        for shot in {r.get("shot"), r["by"] if kind == "down" else None, r["projectile"] if kind == "crew" else None}:
            if shot is None:
                continue
            problem = None
            if kind == "make":
                problem = "made twice" if shot in made else None
                made.setdefault(shot, r["maker"])
            elif shot not in made:
                problem = "never made"
            elif shot in closed:
                problem = f"after its {closed[shot]} record"
            else:
                problem = life_problem(r, made[shot], shot in fired)
            if problem:
                problems.append(f"frame {r['frame']}: a {kind} record of shot {shot}: {problem}")
            if kind == "fire":
                fired.add(shot)
            elif kind in CLOSERS:
                closed.setdefault(shot, kind)
    return problems[:3]


def recount_verdicts(records):
    """What became of a shot that keeps its own verdict is in its verdicts too, by the time it is freed: a beam that met
    the shields or entered a room was checked against that ship, and one that entered a room went through; a bomb was
    missed, stopped or went off; a defense battery's shot that asked a ship (area) had come to its target."""
    problems, of = [], defaultdict(list)
    for r in records:
        if r["kind"] == "make" and r["projectile"] in events.VERDICTS:
            of[r["shot"]] = [r]
        elif r.get("shot") in of:
            of[r["shot"]].append(r)
            freed = r["kind"] == "end" and (r["by"] == "space" or r["projectile"] == "defense shot")
            problem = verdict_problem(of[r["shot"]]) if freed else None
            if problem:
                problems.append(f"frame {r['frame']}: shot {r['shot']} {problem}")
    return problems[:3]


def verdict_problem(records):
    """What the records of one shot, from its make to its end, say that its verdicts do not: None, or a problem."""
    kind = records[0]["projectile"]
    held = [set(events.verdicts(kind, r["after"])) for r in records if r["kind"] == "verdict"]
    kinds = {r["kind"] for r in records if r["kind"] != "shield" or r["answer"] == 2}
    if kind == "beam" and "beam" in kinds and not any({"checked", "pierced"} <= h for h in held):
        return "a beam in a room, and no verdict that it went through"
    if kind == "beam" and "shield" in kinds and not any("checked" in h for h in held):
        return "a beam met the shields, and no verdict of it"
    if kind == "bomb" and not held:
        return "a bomb freed with no verdict"
    if kind == "defense shot" and "area" in kinds and not any("passed" in h for h in held):
        return "a battery's shot came to its target, and no verdict of it"
    return None


def recount_account(records, faulted):
    """Every shot made is closed exactly once (account), one alive at the run's end where the game still has it. A run
    an environment fault ended may have no "final" record, with which the bridge writes those alive: none is missed
    there, but none may be closed twice."""
    _, wrong = account(records)
    whole = any(r["kind"] == "final" for r in records)
    problems = [] if whole or faulted else ["no final record"]
    for shot, times in wrong.items():
        if times or whole:
            problems.append(f"shot {shot} closed {times} times")
    for r in records:
        if r["kind"] == "alive" and r["found"] == "nowhere":
            problems.append(f"shot {r['shot']} alive at the run's end and nowhere")
    return problems[:3]


def recount_beams(records):
    """A beam that entered a room struck it at once: the next hull and system records of that shot, of the same frame,
    are its own (ShipManager::DamageBeam's, 0x4c5e5c and 0x4c5e16), the hull's of the beam's damage and the system's in
    that room; but where armor or a system's casing took it (resist), or the ship's end. Each such hull or system
    record has its beam record. The room it was in is the one entered before, where there was one."""
    problems, entered, of = [], {}, defaultdict(list)
    for r in records:
        if r["kind"] in ("beam", "resist") or (r["kind"] in ("hull", "system") and r["site"] in events.BEAM_SITES):
            of[r["shot"], r["frame"]].append(r)
        if r["kind"] == "beam":
            before = entered.get(r["shot"])
            if before is not None and r["from"] not in (None, before):
                problems.append(f"frame {r['frame']}: a beam comes from room {r['from']}, it was in {before}")
            entered[r["shot"]] = r["room"]
    for (shot, frame), found in of.items():
        beams, hulls, systems, resisted = (of_kind(found, kind) for kind in ("beam", "hull", "system", "resist"))
        if resisted and (beams or not hulls + systems):
            continue  # what armor or a casing took is in no hull or system record
        if [r["room"] for r in beams] != [r["room"] for r in systems]:
            problems.append(f"frame {frame}: beam {shot} in rooms {[r['room'] for r in beams]}, not the systems struck")
        if [r["damage"] for r in beams] != [r["amount"] for r in hulls]:
            problems.append(f"frame {frame}: beam {shot} of damage {[r['damage'] for r in beams]}, not the hull's")
    return problems[:3]


def recount_ends(records):
    """Where a shot was bound as it ended is where it was let go to, or, never let go, where it was made for; one
    dropped for the lack of a ship ("no_ship") too, and it is none of the ships there were then."""
    problems, bound = [], {}
    for r in records:
        if r["kind"] in ("make", "fire"):
            bound[r["shot"]] = r["space"]
        elif r["kind"] in ("end", "dropped"):
            lost = r["kind"] == "dropped" and r["how"] != "no_ship"
            if r["destination"] != (None if lost else bound.get(r["shot"])):
                problems.append(
                    f"frame {r['frame']}: shot {r['shot']} bound for {r['destination']} as it ended, "
                    f"{bound.get(r['shot'])} before"
                )
            if r["kind"] == "dropped" and (r["ships"] is None) != lost:
                problems.append(f"frame {r['frame']}: shot {r['shot']} {r['how']} of {r['ships']} ships")
            elif r["kind"] == "dropped" and not lost and r["destination"] < r["ships"]:
                problems.append(f"frame {r['frame']}: shot {r['shot']} lost, its ship {r['destination']} was there")
    return problems[:3]


def recount_drone_hits(records):
    """A drone a shot destroyed (drone_hit) goes dead in its own ship's unit records, by its own number, within a
    second (60 frames), and only then: its burst lasts less. Not checked where its ship was gone or the record
    ended before that, nor a drone no unit record has shown (not in either ship's lists)."""
    problems = []
    for r in records:
        if r["kind"] != "drone_hit" or not r["destroyed"]:
            continue
        mine = [x for x in records if x["kind"] == "unit" and x["number"] == r["number"]]
        later = [x for x in records[r["seq"] :] if x["frame"] <= r["frame"] + 60]
        whole = records[-1]["frame"] > r["frame"] + 60 and not any(x["kind"] in ENDERS for x in later)
        if not mine or not whole:
            continue
        if not any(x in later and x["after"] & 8 and not x["before"] & 8 for x in mine):
            problems.append(
                f"frame {r['frame']}: the {r['drone']} drone {r['number']} a shot destroyed never goes dead"
            )
    return problems[:3]


CHAINS = {  # the fields of a system in the state, by the record that follows them
    "power": (("power", "power"), ("battery", "battery_power"), ("bonus", "bonus_power")),
    "hacked": (("", "hack"),),
}
UNITS = {"weapon": ("weapons", ("powered",)), "drone": ("drones", ("powered", "deployed", "dead"))}


def follow(changes, old, new, what):
    """A value's records between two decisions: each begins where the one before ended, the first where the first
    state stands, and the last ends at the second's. -> a problem, or None"""
    at = old
    for before, after in changes:
        if before != at:
            return f"{what} {at}, a record says {before} to {after}"
        at = after
    return None if at == new else f"{what} {old} to {new}, the records end at {at}"


def same_ships(records, decisions):
    """Each two decisions and each ship that is the same one at both: (later, side, owner, its two states, the
    records of its controls between)."""
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        for key, owner in (("player", 0), ("enemy", 1)):
            old, new = before["raw"].get(key), after["raw"].get(key)
            if not old or not new or old.get("name") != new.get("name"):
                continue
            if owner and any(r["kind"] == "ship" for r in between):
                continue
            mine = [r for r in between if r["kind"] in events.CONTROL_KINDS and r["ship"] == owner]
            old, new = (
                state
                | {"at_frame": line["raw"]["sim_frames"], "at": line["at"]}
                | {"held": controlled(line["raw"]), "dying": held_and_dying(line["raw"])}
                for state, line in ((old, before), (new, after))
            )
            yield after, key, owner, old, new, mine


def system_problems(old, new, mine):
    """A ship's systems: power, battery and bonus power, and how far each is hacked."""
    out = []
    for kind, fields in CHAINS.items():
        for place, system in enumerate(new["systems"]):
            if place >= len(old["systems"]) or old["systems"][place]["id"] != system["id"]:
                continue  # bought since: nothing to begin from
            rows = [r for r in mine if r["kind"] == kind and r["place"] == place]
            for prefix, field in fields:
                keys = (f"{prefix}_before", f"{prefix}_after") if prefix else ("before", "after")
                changes = [(r[keys[0]], r[keys[1]]) for r in rows]
                was = old["systems"][place][field]
                out.append(follow(changes, was, system[field], f"{system['name']} {field}"))
    return out


def unit_problems(old, new, mine):
    """A ship's weapons (powered) and drones (powered, deployed, dead), slot by slot."""
    out = []
    for kind, (field, names) in UNITS.items():
        rows = [r for r in mine if r["kind"] == "unit" and r["list"] == kind]
        for slot in range(max(len(old.get(field) or ()), len(new.get(field) or ()))):
            was, now = (
                1 | sum(2 << i for i, name in enumerate(names) if units[slot][name]) if slot < len(units) else 0
                for units in (old.get(field) or (), new.get(field) or ())
            )
            changes = [(r["before"], r["after"]) for r in rows if r["slot"] == slot]
            out.append(follow(changes, was, now, f"{kind} {slot} state"))
            other = was and now and old[field][slot].get("name") != new[field][slot].get("name")
            if other and not {after for _, after in changes} & {0}:
                out.append(f"{kind} {slot} is another, and no record of it")
    return out


def cloaked_at(state, records, owner):
    """Whether a ship's cloak is on at a decision. The game copies the switch onto the ship in ShipManager::OnLoop
    (0x4c81bf), ahead of its systems and of the enemy's AI: a switch of the decision's own frame is not on it yet."""
    fresh = [
        r
        for r in itertools.takewhile(lambda r: r["frame"] == state["at_frame"], reversed(records[: state["at"]]))
        if r["kind"] == "switch" and r["system"] == "cloaking" and r["ship"] == owner
    ]
    return fresh[0]["after"] if fresh else int(state["cloaked"])


def switch_problems(old, new, mine, records, owner):
    """Cloaking: the ship is cloaked or not as its switch says; with no record between, it is as it was. A destroyed
    ship no longer copies its switch."""
    cloaks = [(r["before"], r["after"]) for r in mine if r["kind"] == "switch" and r["system"] == "cloaking"]
    if new["destroyed"]:
        return []
    return [follow(cloaks, *(cloaked_at(state, records, owner) for state in (old, new)), "cloaked")]


def held_at(state, records):
    """How many members are held at a decision: those under control, and those the system lets go in its next loop:
    killed or put out of the game as the decision was made (an event, the coverage aid), or found dying, where the state
    shows that very member (the act's "about" is its number) with the mark, its health gone and not dead yet: killed by
    a blow of the decision's own frame. One alive in the state that dies in the next frame is under control already.
    The decision's own frame is over: its ships have been run (WorldManager::OnLoop, of CApp::OnLoop 0x41bed9, not while
    the game is paused), and the system's next loop is the next frame's. A release found dying that stands after the
    decision and says the decision's frame, or an earlier one, is none."""
    after = itertools.takewhile(lambda r: r["frame"] <= state["at_frame"] + 1, records[state["at"] :])
    lost = [r for r in after if r["kind"] == "act" and r["what"] == "mind_lost"]
    gone = ("out_of_game", "dead")
    later = [r for r in lost if r["frame"] > state["at_frame"]]
    dying = sum(r["by"] == "dying" and r["about"] in state["dying"] for r in later)
    return state["held"] + sum(r["by"] in gone for r in lost) + dying


def mind_problems(old, new, records):
    """Mind control: the crew under it, of both ships (a hacked mind control takes its own ship's), are as many more or
    fewer as both ships' switches say."""
    between = records[old["at"] : new["at"]]
    more = sum(r["after"] - r["before"] for r in between if r["kind"] == "switch" and r["system"] == "mind")
    was, now = held_at(old, records), held_at(new, records)
    return [] if was + more == now else [f"members held by mind control {was} to {now}, the records say {more:+d}"]


def controlled(raw):
    """How many living members are under mind control, whosever and aboard either ship (one that is dying keeps its mark
    until it is gone, and the system has let it go)."""
    crews = [c for key in ("player", "enemy") for c in (raw.get(key) or {}).get("crew") or []]
    living = [c for c in crews if not c["dead"] and c["health"] > 0]
    return sum(bool(c.get("mind_controlled")) for c in living)


def held_and_dying(raw):
    """The members a state shows with mind control's mark, their health gone, not dead yet: by their number."""
    crews = [c for key in ("player", "enemy") for c in (raw.get(key) or {}).get("crew") or []]
    dying = [c for c in crews if not c["dead"] and c["health"] <= 0]
    return {c["number"] for c in dying if c.get("mind_controlled")}


def recount_releases(records, decisions):
    """A member let go as dying is let go after the blow that killed it: after that "crew" record in the stream, and in
    its frame at the earliest, or in the next.

    MindSystem::OnLoop drops one whose CrewAnimation::status (+0x60) is 3 (0x643ba2). CrewAnimation::OnUpdate alone sets
    it (0x486300), where CrewMember::OnLoop found the health at 0 (0x48755d, called 0x487585): the member's own turn
    (ShipManager::UpdateCrewmembers 0x4c6836). A frame runs the player's ship (WorldManager::OnLoop 0x636c0f), then the
    enemy's (0x636ce4); each runs its systems (0x4c896b) before its crew (0x4c8d8b). So the same frame is possible where
    the enemy's system holds one aboard the player's ship, killed in or before its own turn (977 and 973 have it); any
    other's system has been run by then, and the next frame's is the first.

    The fatal row identifies the member at its write even when the roster shifts. A release without a fatal
    row in the interval has no independent timestamp for the blow (NO_BLOW)."""
    problems = []
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        old = members_of(before["raw"])
        for r in between:
            if r["kind"] != "act" or (r["what"], r["by"]) != ("mind_lost", "dying"):
                continue
            number = r["about"]
            if number in old and old[number]["health"] <= 0:
                continue
            blows = [x for x in between if x["kind"] == "crew" and x["died"] and x["member"] == number]
            if blows and not any(
                x["seq"] < r["seq"] and x["frame"] + int((x["ship"], r["ship"]) != (0, 1)) <= r["frame"] for x in blows
            ):
                problems.append(f"frame {r['frame']}: crew {number} let go as dying before the blow that killed it")
    return problems


# What is held to more, or to less, than the game's own order has it: each with how often there was one.
NO_ROOM = (
    "a living member in no room: taken for one on its way between the ships, also where a restart had put it into a "
    "room a decision before"
)
SECOND = (
    "a member at the second decision after a restart, no order of it since: in another room it is taken for one no "
    "order of which is known"
)
OTHERS = (
    "a release found dying, not of the player's crew aboard its own ship by the enemy's system: the game may let go of "
    "it two frames after the blow, which is refused where a decision stands between"
)
ANSWERED = (
    "a release of one dying at a decision that answers an event: the answer runs both ships once more in the "
    "decision's own frame (WorldManager::CheckStatusEffects 0x630303), and a release of that frame is refused"
)


NO_BLOW = "a release of a dying member with no fatal row for that lifetime in the interval"
FULL = (
    "a member cloned where the clone bay's room may have been full, as many of its side there as it has places: the "
    "game puts it into another (Ship::GetAvailableRoom 0x482e07), and that is refused"
)
AGAIN = "a member cloned that is not alive at the decision after, its side having lost one since or its ship gone"

EVENT = (
    "a member an event cloned: the game puts it into its clone bay's room (WorldManager::ModifyResources 0x63016c), "
    "and any is let pass"
)


def bay_full(before, after, back):
    """Whether the room a clone bay put somebody into had no place left for it, by those of its side there at either
    decision."""
    out = False
    for ship, room, _ in back.values():
        at = [line["raw"].get(("player", "enemy")[ship]) or {} for line in (before, after)]
        places = max(r["w"] * r["h"] // 35**2 for s in at for r in s.get("rooms") or [] if r["id"] == room)
        there = {
            number
            for line in (before, after)
            for number, c in members_of(line["raw"]).items()
            if (c["owner"], c["on_ship"], c["room"]) == (ship, ship, room) and lives_on(c)
        }
        out |= len(there - set(back)) + len(back) > places
    return out


def held_loosely(records, decisions):
    """How often each of them was there to be met: {NO_ROOM, SECOND, OTHERS, ANSWERED, FULL, AGAIN, EVENT: how many}."""
    count, put = Counter(), set()
    earlier = {after["n"]: before for before, after in itertools.pairwise(decisions)}
    count[EVENT] = sum(cause_is(r, "event_clone") for r in records)
    for after, _, _, back, missing in revivals(records, decisions):
        count[AGAIN] += missing
        count[FULL] += len(back) if bay_full(earlier[after["n"]], after, back) else 0
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        old, new = members_of(before["raw"]), members_of(after["raw"])
        sent = {r["member"] for r in between if r["kind"] == "order" and r["goes"]}
        again = restarted_rooms(before, after, between)
        count[NO_ROOM] += sum(c["room"] == -1 and not c["dead"] for c in new.values())
        count[SECOND] += len(put & set(new) - sent - set(again))
        put = {number for number, (_, _, on) in again.items() if not on}
        deaths = {r["member"] for r in between if r["kind"] == "crew" and r["died"]}
        answers = any(a.get("type") == "choose" for a in before.get("actions") or [])
        for r in between:
            if r["kind"] == "act" and (r["what"], r["by"]) == ("mind_lost", "dying"):
                member = old.get(r["about"]) or new.get(r["about"]) or {}
                count[NO_BLOW] += r["about"] not in deaths and (r["about"] not in old or lives_on(old[r["about"]]))
                count[OTHERS] += (member.get("list"), r["ship"]) != (0, 1)
                count[ANSWERED] += answers and r["about"] in held_and_dying(before["raw"])
    return count


def recount_controls(records, decisions):
    """Between each two decisions, for each ship that is the same at both: its systems' bars and hacks, its weapons
    and drones, its cloak and the crew it holds by mind control move by their records exactly, step by step."""
    problems = []
    for after, key, owner, old, new, mine in same_ships(records, decisions):
        for problem in (
            system_problems(old, new, mine)
            + unit_problems(old, new, mine)
            + switch_problems(old, new, mine, records, owner)
            + (mind_problems(old, new, records) if owner else [])
        ):
            if problem:
                problems.append(f"decision {after['n']}: {key} {problem}")
    return problems[:3] + recount_releases(records, decisions)[:3]


ENDERS = ("ship", "jump", "status", "final", "outcome")  # a fight's state changed
SWITCHED = {  # the act that switches a system: the system, and what it stands at after (None: as the act says)
    "cloak": ("cloaking", None),
    "battery": ("battery", None),
    "pulse": ("hacking", 3),
    "stop_hack": ("hacking", 0),
    "mind_start": ("mind", None),
    "mind_release": ("mind", None),
    "mind_lost": ("mind", None),
}
ORDERED = {  # the switch records only an act makes: (system, after), or the way a count moves
    ("cloaking", 0),
    ("cloaking", 1),
    ("battery", 0),
    ("battery", 1),
    ("hacking", 0),
    ("hacking", 3),
    ("mind", "more"),
    ("mind", "fewer"),
}


def switched(act):
    system, after = SWITCHED[act["what"]]
    return act["ship"], system, act["after"] if after is None else after


def recount_switches(records, last):
    """Each act that switches a system is followed by the system's switch record to what the act left it at, in the
    act's own frame or the next; where several acts switched one system in one frame, the last of them (none, where
    it left the system as the first found it). Each switch an act alone makes has its act."""
    problems, done, found = [], {}, {}
    switches = [r for r in records if r["kind"] == "switch"]
    for r in records:
        if r["kind"] == "act" and r["what"] in SWITCHED:
            key = r["ship"], SWITCHED[r["what"]][0], r["frame"]
            found.setdefault(key, r["before"])
            done[key] = r
    left = {(r["ship"], r["system"], r["after"], r["frame"]) for r in switches}
    for (*key, frame), act in done.items():
        if key[1] == "mind" and found[*key, frame] == act["after"]:
            continue
        if frame < last and not {(*switched(act), frame), (*switched(act), frame + 1)} & left:
            problems.append(f"frame {frame}: the act {act['what']} ({act['by']}) and no switch record of it")
    for r in switches:
        way = r["after"] if r["system"] != "mind" else "more" if r["after"] > r["before"] else "fewer"
        key = (r["ship"], r["system"])
        if (r["system"], way) in ORDERED and not ({(*key, r["frame"]), (*key, r["frame"] - 1)} & done.keys()):
            problems.append(f"frame {r['frame']}: {r['system']} {r['before']} to {r['after']} and no act did it")
    return problems


def recount_hacks(records, last):
    """A hack is ordered (act) and its drone sent to that system (the hacking switch 0 to 1) in the ship's next loop, at
    the latest the next frame; an order with no drone in that time waits for power: its hacking system has none by then.
    Each drone sent is the last order's, given since the one before. An order says which
    order waited before it."""
    problems, waiting, powered, fresh = [], {}, {}, []
    sent = {(r["ship"], r["frame"]) for r in of_kind(records, "switch") if is_sent(r)}
    for r in records:
        if r["kind"] == "ship":  # a new enemy: what the one before ordered is gone with it
            waiting.pop(1, None)
            powered.pop(1, None)
        if r["kind"] == "power" and r["system"] == "hacking":
            powered[r["ship"]] = r["power_after"] + r["battery_after"] + r["bonus_after"]
            for ship, frame in [order for order in fresh if order == (r["ship"], r["frame"])]:
                fresh.remove((ship, frame))  # its bars changed after the order, in the same frame
                fresh += [(ship, frame)] if powered[ship] else []
        if r["kind"] == "act" and r["what"] == "hack":
            if r["before"] != waiting.get(r["ship"]):
                problems.append(
                    f"frame {r['frame']}: a hack ordered where one of {r['before']} waited, and the order before is of "
                    f"{waiting.get(r['ship'])}"
                )
            waiting[r["ship"]] = r["about"]
            if powered.get(r["ship"]) != 0:
                fresh.append((r["ship"], r["frame"]))
        if r["kind"] == "switch" and is_sent(r):
            ordered = waiting.pop(r["ship"], None)
            if ordered != r["target"]:
                problems.append(f"frame {r['frame']}: a hacking drone sent to {r['target']}, the order is of {ordered}")
    for ship, frame in fresh:
        if frame < last and not {(ship, frame), (ship, frame + 1)} & sent:
            problems.append(f"frame {frame}: a hack ordered of a powered system and no drone sent")
    return problems


def is_sent(record):
    return record["system"] == "hacking" and (record["before"], record["after"]) == (0, 1)


STARTS = {"cloaking": "cloak", "hacking": "hack", "mind": "mind control"}


def spans(records):
    """Each start of cloaking, hacking (its drone sent) and mind control (one for each member held) and its one end, in
    the order they come: an act, the run's last record, or, of a cloak alone, the record of the next enemy (the game
    ends a hack and a mind control as their ship goes, and not its cloak).
    -> (counts of starts and of ends by name, problems)"""
    problems, counts, on = [], Counter(), Counter()
    for r in records:
        if r["kind"] == "ship":  # the enemy before it is gone, and what it had on with it
            counts["cloaking", "its ship gone"] += on.pop((1, "cloaking"), 0)
            for system in ("hacking", "mind"):
                if on.pop((1, system), 0):
                    problems.append(f"frame {r['frame']}: the ship gone had {STARTS[system]} on, and no act ended it")
        change = span_change(r)
        if change is None:
            continue
        system, before, after = change
        key = r["ship"], system
        if on[key] != before:
            problems.append(f"frame {r['frame']}: {STARTS[system]} {before} to {after}, {on[key]} was on")
        on[key] = after
        if after > before:
            counts[system, "start"] += after - before
        else:
            counts[system, r["by"]] += before - after
    for (_, system), left in on.items():
        counts[system, "on at the run's end"] += left
    return +counts, problems


def span_change(r):
    """The system a record starts or ends, and how many were on before and after it; None: no such record."""
    if r["kind"] == "switch" and is_sent(r):
        return "hacking", 0, 1
    if r["kind"] != "act":
        return None
    if r["what"] == "cloak":
        return "cloaking", r["before"], r["after"]
    if r["what"] == "stop_hack":
        return "hacking", r["before"], r["after"]
    if r["what"] in ("mind_start", "mind_release", "mind_lost"):
        return "mind", r["before"], r["after"]
    return None


def surge_drone_on(r):
    """Whether a record is a drone of the flagship's surge sent out: out (4) and not dead (8) from now on (between two
    surges it stays out, dead)."""
    return r["kind"] == "unit" and r["list"] == "surge_drone" and r["before"] & 12 != 4 == r["after"] & 12


def followed(act):
    """What the game must show within a second (60 frames) of an act, as (kind, test of a record, how many)."""
    what, ship = act["what"], act["ship"]
    if what in ("send", "return"):  # the crew are in the other ship's list when the teleport's animation ends
        way, aboard = ("boarded", True) if what == "send" else ("returned", False)
        return "intruder", lambda r: r["ship"] != ship and (r["how"], r["started"]) == (way, aboard), act["after"]
    if what == "mind_start":
        return "intruder", lambda r: r["how"] == "mind_control", 1  # on either ship (a hacked one: its own crew)
    if what == "mind_order":
        return "act", lambda r: r["ship"] == ship and r["what"] == "mind_start", 1
    if what == "surge_drones":
        return "unit", lambda r: r["ship"] == ship and surge_drone_on(r), 1
    if what == "barrage":
        return "make", lambda r: r["ship"] == ship and r["maker"] == "barrage" and r["frame"] == act["frame"], 1
    if what == "pulse":
        return "hacked", lambda r: r["ship"] != ship and r["system"] == act["about"] and r["after"] > r["before"], 1
    return None, None, 0


OUTCOMES_OF = {  # what an act of one outcome alone finds and leaves
    "hack": lambda r: r["after"] == 1,
    "pulse": lambda r: (r["before"], r["after"]) == (0, -1),  # the hacking system, locked until it is over
    "stop_hack": lambda r: (r["before"], r["after"]) == (1, 0),
    "cloak": lambda r: {r["before"], r["after"]} == {0, 1},
    "battery": lambda r: {r["before"], r["after"]} == {0, 1},
    "barrage": lambda r: (r["before"], r["after"]) == (0, 0),  # these two say that it was, not how many
    "surge_drones": lambda r: (r["before"], r["after"]) == (0, 0),
    "mind_order": lambda r: r["after"] > 0,
    "mind_start": lambda r: r["after"] > r["before"],
    "mind_release": lambda r: r["after"] < r["before"],
    "mind_lost": lambda r: r["after"] == r["before"] - 1,
}


def recount_mind_orders(records):
    """An order to mind control waits while its system cannot obey (locked by ions, its ship destroyed), and the AI
    draws its targets anew in each frame. -> (the orders that wait, problems): such an order finds (`before`) the one
    that waited, as that one left it (`after`)."""
    waiting, problems, last = set(), [], {}
    for r in of_kind(records, "act"):
        if r["what"] != "mind_order":
            continue
        previous = last.get(r["ship"])
        if r["before"] and (previous is None or previous["after"] != r["before"]):
            problems.append(f"frame {r['frame']}: a mind order finds {r['before']} waiting, and no order left them")
        if r["before"]:
            waiting.add(r["seq"])
            if previous:
                waiting.add(previous["seq"])
        last[r["ship"]] = r
    return waiting, problems


def recount_acts(records, full):
    """Every act came through a call that has a name (events.ACT_SITES), and shows its effect: the switch records
    (recount_switches), the crew a teleport sent or brought back and the member under mind control in the intruder
    records, the surge's drones in the unit records, the barrage's shots, the hack a pulse deepens. A surrender or an
    escape the game makes an event of (outcome) is the AI's own mark, set in the same frame (intent). Effects that come
    later than the act are not checked where a fight's state changed, or the record ended, before them. The other way:
    recount_effects."""
    if not records:
        return []
    last = records[-1]["frame"]
    problems = recount_switches(records, last) + recount_hacks(records, last) + spans(records)[1]
    waiting, unplaced = recount_mind_orders(records)
    problems += unplaced
    for r in records:
        if r["kind"] == "outcome" and r["what"] in ("surrender", "escape"):
            bit = 1 if r["what"] == "surrender" else 2
            if not any(
                x["frame"] == r["frame"] and x["after"] & ~x["before"] & bit for x in of_kind(records, "intent")
            ):
                problems.append(f"frame {r['frame']}: {r['what']} and no intent record of it")
        if r["kind"] != "act":
            continue
        if r["by"].startswith("0x"):
            problems.append(f"frame {r['frame']}: the act {r['what']} came through {r['by']} (events.ACT_SITES)")
        if r["what"] in OUTCOMES_OF and not OUTCOMES_OF[r["what"]](r):
            problems.append(f"frame {r['frame']}: the act {r['what']} from {r['before']} to {r['after']}")
        kind, test, count = followed(r)
        window = []
        if count:
            start = r["seq"] + 1
            if r["what"] == "barrage":  # its shots are made in the call
                start = next((i for i in range(r["seq"], -1, -1) if records[i]["frame"] < r["frame"]), 0)
            window = list(itertools.takewhile(lambda x, end=r["frame"] + 60: x["frame"] <= end, records[start:]))
        if not count or last <= r["frame"] + 60 or any(x["kind"] in ENDERS for x in window):
            continue
        if r["seq"] in waiting:
            continue
        found = sum(x["kind"] == kind and test(x) for x in window)
        if found < count:
            problems.append(f"frame {r['frame']}: the act {r['what']} of {count} and {found} {kind} records of it")
    problems += recount_effects(records) + recount_requests(records, full) + recount_control_orders(records)
    return problems[:3]


def cause_of_effect(r):
    """What must have come before an effect, within how many frames: (the ships that may act, the acts); None: no
    effect."""
    own, other = ((r["ship"],), (1 - r["ship"],)) if r.get("ship") in (0, 1) else ((), ())
    if r["kind"] == "intruder" and r["started"] and r["how"] == "mind_control":
        return (0, 1), ("mind_start",), 1
    if r["kind"] == "intruder" and not r["started"] and r["how"] == "control_ended":
        return (0, 1), ("mind_release", "mind_lost"), 1
    if r["kind"] == "intruder" and r["how"] == "returned" and not r["drone"]:
        return other, ("return",), 60
    if surge_drone_on(r):
        return own, ("surge_drones",), 1
    if r["kind"] == "make" and r["maker"] == "barrage":
        return own, ("barrage",), 0
    if r["kind"] == "hacked" and (r["before"], r["after"]) == (1, 2):
        return other, ("pulse",), 1
    if r["kind"] == "act" and r["what"] == "mind_start":
        return own, ("mind_order",), 1
    return None


def recount_effects(records):
    """What an act alone brings about has its act, in the frames before it (cause_of_effect)."""
    problems, frames = [], defaultdict(list)
    for r in of_kind(records, "act"):
        frames[r["ship"], r["what"]].append(r["frame"])
    for r in records:
        cause = cause_of_effect(r)
        if cause is None:
            continue
        ships, acts, within = cause
        if not any(0 <= r["frame"] - f <= within for key in itertools.product(ships, acts) for f in frames[key]):
            what = r.get("how") or r.get("what") or r.get("list") or r["kind"]
            problems.append(f"frame {r['frame']}: {r['kind']} {what} and no act {' or '.join(acts)} before it")
    return problems


def recount_control_orders(records):
    """A member that comes under mind control, or out of it, is sent to a place of its room by the game (an order by
    "mind_control"), in that frame or the next to it; and only then, but for one that came under it and out of it in
    one frame: two orders, and no change."""
    problems = []
    by_it = [r for r in of_kind(records, "order") if r["by"] == "mind_control"]
    orders = Counter((r["ship"], r["place"], r["frame"]) for r in by_it)
    changed = [r for r in of_kind(records, "intruder") if r["how"] in ("mind_control", "control_ended")]
    changes = {(r["ship"], r["place"], r["frame"]) for r in changed}
    once = {key for key, times in orders.items() if times % 2}
    for mine, others, what in (
        (once, changes, "an order by mind control and no change of it"),
        (changes, orders.keys(), "mind control changed and no order by it"),
    ):
        for ship, place, frame in sorted(mine, key=str):
            if not {(ship, place, frame + step) for step in (-1, 0, 1)} & others:
                problems.append(f"frame {frame}: crew {place} of ship {ship}: {what}")
    return problems


def on_its_way(records, act):
    """The frames in which the crew of a teleport is on its way: after the act, to the frame of its arrival (the
    intruder record of the first of it), at most a second (some of it died, or its ship did)."""
    way = "boarded" if act["what"] == "send" else "returned"
    last = act["frame"] + 60
    for r in itertools.takewhile(lambda x: x["frame"] <= act["frame"] + 60, records[act["seq"] + 1 :]):
        if r["kind"] == "intruder" and r["how"] == way and not r["drone"] and r["ship"] != act["ship"]:
            last = r["frame"]
            break
    return set(range(act["frame"] + 1, last + 1))


def frames_of_jumps(records):
    """The frames in which a ship is jumping: from the one its jump begins in to that of its arrival, of a new enemy or
    of the event that says the enemy got away."""
    frames, since = set(), None
    for r in records:
        if r["kind"] == "jump":
            since = r["frame"]
        elif since is not None and (r["kind"] in ("arrive", "ship", "final") or r.get("what") == "gotaway"):
            frames |= set(range(since, r["frame"] + 1))
            since = None
    return frames | set(range(since or 0, records[-1]["frame"] + 1 if since is not None else 0))


def recount_requests(records, full):
    """The teleport a ship's AI asked for, when its ship takes it (request, "taken"), is a teleport of the same frame,
    sending where it asked for some to be sent and calling back where it was -1; and each teleport the AI's ship makes
    was asked for. While crew of a teleport is on its way (from the act of one that took some until it arrives, at most
    a second) the game refuses another (CompleteShip::InitiateTeleport, 0x420c02, 0x420c1f), and while either ship jumps
    (0x420c41, 0x420c57)."""
    problems, jumping = [], frames_of_jumps(records)
    by_ai = [r for r in of_kind(full, "act") if r["what"] in events.TELEPORTS and r["by"] == "ai"]
    taken = [r for r in of_kind(records, "request") if r["by"] == "taken"]
    for ship in (0, 1):
        away = set().union(*(on_its_way(records, r) for r in by_ai if r["ship"] == ship and r["after"]))
        for what, sign in (("send", 1), ("return", -1)):
            asked = {r["frame"] for r in taken if r["ship"] == ship and r["before"] * sign > 0}
            made = {r["frame"] for r in by_ai if (r["ship"], r["what"]) == (ship, what)}
            for frame in sorted(asked - made - away - jumping):
                problems.append(f"frame {frame}: a teleport asked for ({what}) was taken and no act of it")
            for frame in sorted(made - asked):
                problems.append(f"frame {frame}: a teleport ({what}) nobody asked for")
    return problems


def members_of(raw):
    """A state's crew, of both lists, by number: {number: member, with the list it is in ("list", its ship)}."""
    return {
        c["number"]: c | {"list": ship}
        for ship, key in enumerate(("player", "enemy"))
        for c in (raw.get(key) or {}).get("crew") or []
    }


def recount_orders(records, full, decisions, aided):
    """Where the crew is sent: each order of ours (a "move" the game took) is the player's order record of that member
    to that room, right after its decision; each member's order records follow each other (the room it was bound for is
    the one the record before sent it to); no member walks into another room unsent (recount_rooms); the AI's tasks
    (recount_tasks); a restart's record is of a room of its ship, and the member is bound for that room; a member
    cloned is bound for its clone bay's room (revivals)."""
    problems, bound, anew, again, latest, cloned = [], {}, set(), {}, {}, {}
    restored = set()
    for i, decision in enumerate(decisions):
        asked = zip(decision.get("actions") or [], decision.get("results") or [], strict=False)
        if any(action["type"] == "return_stations" and answer["ok"] for action, answer in asked):
            end = decisions[i + 1]["at"] if i + 1 < len(decisions) else len(records)
            restored.update(
                r["seq"] for r in records[decision["at"] : end] if r["kind"] == "order" and r["by"] == "stations"
            )
    for _, row, wrong, back, _ in revivals(records, decisions):
        problems += wrong
        if back:
            cloned[row["seq"]] = cloned.get(row["seq"], {}) | back
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        again |= restarts(before, after, between)
        problems += restart_problems(before, after, between)
        # The observation numbers our living crew across both rosters, home ship first.
        given = (
            member["number"]
            for ship in ("player", "enemy")
            for member in (before["raw"].get(ship) or {}).get("crew") or []
            if member["owner"] == 0 and not member["dead"]
        )
        crew = dict(enumerate(given))
        asked = zip(before.get("actions") or [], before.get("results") or [], strict=False)
        asked = [(a, r["ok"]) for a, r in asked if not r.get("malformed") and a["type"] == "move"]
        moves = [((crew.get(a["crew"]), a["room"]), taken) for a, taken in asked]
        for told, taken in moves:
            if taken and not any(ordered_by_player(r, told) for r in between):
                problems.append(f"decision {before['n']}: crew {told[0]} sent to {told[1]} and no order record of it")
        for r in between:
            if r["kind"] == "order" and r["by"] == "player" and (r["member"], r["room"]) not in dict(moves):
                problems.append(
                    f"decision {before['n']}: the player's crew {r['place']} sent to {r['room']}, by no move"
                )
    for r in records:
        if placed_anew(r):
            anew.add((r["ship"], r["place"]))
        if r["seq"] in again and latest.get(again[r["seq"]]) != r["frame"]:
            bound[again[r["seq"]]] = r["ship"], r["room"]
        bound |= {number: (ship, room) for number, (ship, room, _) in cloned.get(r["seq"], {}).items()}
        if r["kind"] not in ("order", "task") or not r["member"]:
            continue
        if r["kind"] == "order" and r["ship"] not in (None, r["aboard"]):
            problems.append(
                f"frame {r['frame']}: crew {r['place']} in the list of ship {r['ship']} aboard {r['aboard']}"
            )
        if r["kind"] == "order" and (r["ship"], r["place"]) in anew:
            anew.discard((r["ship"], r["place"]))
            bound.pop(r["member"], None)
        if r["kind"] == "task":
            if r["ship"] is not None and bound.get(r["member"], (r["ship"],))[0] != r["ship"]:
                bound.pop(r["member"], None)  # (None: in neither list yet, on its way between them)
            continue
        ship, room = bound.get(r["member"], (r["aboard"], r["bound"]))
        if ship != r["aboard"]:  # it came aboard the other ship, and has its place there without an order
            room = r["bound"]
        if r["by"] == "stations":
            # RestoreCrewPositions empties the slots of our crew aboard before it calls RestorePosition
            # or MoveToRoom (0x4bedf7, 0x4beef0, 0x4bef6e). Each order therefore has no prior bound.
            if (
                r["seq"] not in restored
                or events.ORDER_SITES.get(r["site"]) != "stations"
                or (r["owner"], r["aboard"], r["ship"]) != (0, 0, 0)
            ):
                problems.append(f"frame {r['frame']}: station order without a return of our crew aboard")
            room = None
        # mind control takes the member out of its place first (CrewMember::SetMindControl)
        if room != r["bound"] and (r["by"], r["bound"]) != ("mind_control", None):
            problems.append(f"frame {r['frame']}: an order of a member bound for {r['bound']}, sent to {room} before")
        bound[r["member"]] = r["aboard"], r["room"] if r["goes"] else r["bound"]
        latest[r["member"]] = r["frame"]
    return problems[:3] + recount_rooms(records, decisions, aided)[:3] + recount_tasks(records, full)[:3]


def placed_anew(record):
    """A drone deployed or a member cloned: it is put into a room without an order."""
    again = ("drone_deployed", "clone", "event_clone")
    return record["kind"] == "crew" and events.CREW_CAUSES.get(record["cause"]) in again


def revived(record, owner):
    """A member of that side its clone bay brought back of itself (an event's is another cause: revivals)."""
    return cause_is(record, "clone") and record["enemy_crew"] == bool(owner)


def cause_is(record, name):
    return record["kind"] == "crew" and events.CREW_CAUSES.get(record["cause"]) == name


def killed(record, owner):
    mine = record["kind"] == "crew" and record["died"] and not record["drone"]
    return mine and record["enemy_crew"] == bool(owner)


def lives_on(member):
    return not member["dead"] and member["health"] > 0


def clone_bay(before, after, owner):
    """The room of a ship's clone bay; None: it has none."""
    for line in (after, before):
        for system in (line["raw"].get(("player", "enemy")[owner]) or {}).get("systems") or []:
            if system["name"] == "clonebay":
                return system["room"]
    return None


def revivals(records, decisions):
    """The members their ship's clone bay put into a room, for each two decisions and each side that has a "clone"
    record between them, or a dead member back alive without one: (the later decision; the first of those records, or
    None; the problems; {the member's number: (its ship, the room, whether an order sent it on by that decision)}; how
    many of the records are not followed).

    What the game does: WorldManager::OnLoop, after both ships' loops, takes the room of the ship's system 13
    (GetSystemRoom: 0x636f36 the player's, 0x63759b the enemy's), has CloneSystem::CloneReady (0x63e2b0) call
    CrewMember::Clone on the member it has kept (+0x248: the same object, and so the same number), and adds it to that
    ship's list (CompleteShip::AddCrewMember 0x636f58, 0x6375c4), where SetRoom (0x4bcb20) puts it into that room. Kept
    are those dead and of its own side, whichever ship they died aboard (CrewMemberFactory::GetCloneReadyList
    0x491f90). As Clone is called it is in no list. The record keeps its lifetime number. Its return is checked against
    the states and the count: as many of that side that were dead, and dead or absent at the decision before, are alive
    at the decision after as there are such records. The next frame's
    loop is the first that orders it.

    A full room (Room::Full 0x49f450) gives another (Ship::GetAvailableRoom 0x482e07: one it has a door to, or the
    nearest): that is refused here, and counted where it may be so (FULL). One killed again, or whose ship is left,
    before the decision after is not followed (AGAIN): a death of that side after the record stands for it. One an event
    brings back (WorldManager::ModifyResources 0x630156, the player's) the game puts into the same room (0x63016c,
    0x6301ac), and its record may name its place: it is held to no room here, and counted (EVENT)."""
    seen = {}  # number: (the member as last shown, and where the records after that begin)
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        old, new = members_of(before["raw"]), members_of(after["raw"])
        seen |= {number: (c, before["at"]) for number, c in old.items()}
        came = {number: c for number, c in new.items() if number in seen and lives_on(c) and not c.get("drone")}
        came = {number: c for number, c in came.items() if number not in old or not lives_on(old[number])}
        for owner in (0, 1):
            found = [r for r in between if revived(r, owner)]
            mine = {number for number, c in came.items() if c["owner"] == owner}
            back = {number for number in mine if not lives_on(seen[number][0])}
            if not found and not back:
                continue
            if len(back) < len(found):  # killed and gone between two decisions
                back |= {
                    number
                    for number in mine
                    if any(
                        killed(r, owner) and r["frame"] < found[0]["frame"]
                        for r in records[seen[number][1] : after["at"]]
                    )
                }
            by_event = sum(cause_is(r, "event_clone") for r in between) if owner == 0 else 0
            again = sum(killed(r, owner) and r["frame"] > found[0]["frame"] for r in between) if found else 0
            left = owner == 1 and enemy_replaced(before, after, between)
            missing = len(found) - len(back)
            wrong, room = [], clone_bay(before, after, owner)
            if any(r["ship"] is not None or r["place"] is not None for r in found):
                wrong.append("a member cloned while in a ship's list")
            if not -by_event <= missing <= (len(found) if left else again):
                wrong.append(f"{len(found)} of ship {owner}'s crew cloned, {len(back)} of its dead back alive")
            elif found and not by_event and not again and not left and {r["member"] for r in found} != back:
                wrong.append(f"ship {owner}'s clone records name different members from those back alive")
            elif back and room is None and not by_event:
                wrong.append(f"crew of ship {owner} cloned without a clone bay")
            early = [r for r in between if r["kind"] in ("order", "task") and r["member"] in back - set(old)]
            if found and any(r["frame"] <= found[0]["frame"] or r["seq"] < found[0]["seq"] for r in early):
                wrong.append(f"crew of ship {owner} sent before it was cloned")
            out = {}
            for number in back if not wrong and not by_event else ():
                orders = [r for r in between if r["kind"] == "order" and r["goes"] and r["member"] == number]
                out[number] = owner, room, any(r["frame"] > found[0]["frame"] for r in orders)
            wrong = [f"decision {after['n']}: {what}" for what in wrong]
            yield after, (found or [None])[0], wrong, out, max(0, missing)


def enemy_replaced(before, after, between):
    """Whether the enemy's ship is not the same one at both decisions (as same_ships has it)."""
    old, new = before["raw"].get("enemy"), after["raw"].get("enemy")
    return not old or not new or old.get("name") != new.get("name") or any(r["kind"] == "ship" for r in between)


# How far past its room's edge a member may be found, in pixels (a tile has 35): its room is that of the place it had
# as its turn began (CrewMember::OnLoop 0x4871cb), and it has gone on since. By 2.0 at most in 608,943 places read.
PAST = 8


def in_its_room(raw, member):
    """Whether a member aboard a ship is, as the state has its place, in the room it says."""
    ship = raw[("player", "enemy")[member["on_ship"]]]
    room = next((r for r in ship["rooms"] if r["id"] == member["room"]), None)
    return room is not None and all(
        room[at] - PAST <= member[at] <= room[at] + room[size] + PAST for at, size in (("x", "w"), ("y", "h"))
    )


def boarded_since(member, ship, frame, between):
    """Whether a member of that ship is aboard the other, and a record says that one of its side came there since."""
    there = member["on_ship"]
    return there != ship and any(
        r["kind"] == "intruder"
        and (r["how"], r["ship"], r["owner"], r["drone"]) == ("boarded", there, ship, False)
        and r["frame"] > frame
        for r in between
    )


def restarts(before, after, between):
    """The members put into a room anew between two decisions by the intruder records that say so ("restarted"), with or
    without a health that changed by it: {the record's "seq": the member's number}. The "crew" record of placed_anew is
    of a change alone, and a boarding drone not deployed yet has its whole health.

    No call writes that record: the bridge finds one in a ship's list that was dead and is alive, and an intruder there
    (vbridge.cpp, crew_list_scan). What sets bDead back in a fight: CrewMember::Restart (0x483300; three calls, in no
    vtable: CrewDrone::SetDeployed 0x435341, of BoarderDrone, BattleDrone and RepairDrone; IonDrone::SetDeployed
    0x435a41; CrewMember::Clone 0x483a81, for WorldManager::ModifyResources and CloneSystem::CloneReady), SetDeployed
    itself (0x435327, 0x435a1c: not deployed is dead, as the constructor leaves it, 0x4361fe; of a boarding drone as its
    pod is there: BoarderPodDrone::OnLoop 0x4679e4), and CrewMember::OnLoop from its animation (0x487a2e). A drone
    aboard its own ship is no intruder and has no such record.

    Whose it is: the member in that place of that ship's list, of that owner, a drone or not as the record says, in the
    state before or after. Where the list moved in between and these are two, the one that was dead; else nobody.

    Where it is then: Restart writes no room (+0x9c). The pod, run before the ships (SpaceManager::OnLoop 0x471d62,
    WorldManager::OnLoop 0x636c04), tells the drone the room it lands in (+0x788, 0x4679c6); the drone's turn of the
    same frame puts it there, as it has no place yet (CrewDrone::OnLoop 0x435115: SetRoom writes the room 0x482ef9, the
    place and the position), and CrewMember::OnLoop writes the room its position is in at each turn (0x4871cb). The scan
    is after that ship's loop: the record has the room of that turn, and no state after it shows none, for the position
    leaves the ship's rooms by a teleport alone, and a drone has none (CrewDrone::CanTeleport 0x43bc60)."""
    found = [r for r in between if r["kind"] == "intruder" and r["how"] == "restarted"]
    if not found:
        return {}
    old, new = members_of(before["raw"]), members_of(after["raw"])
    out = {}
    for r in found:
        here = (r["ship"], r["place"], r["owner"], r["drone"])
        named = {
            number
            for crew in (old, new)
            for number, c in crew.items()
            if (c["list"], c["id"], c["owner"], bool(c.get("drone"))) == here
        }
        if len(named) > 1:
            named = {number for number in named if number in old and old[number]["dead"]}
        if len(named) == 1:
            out[r["seq"]] = named.pop()
    return out


def restart_problems(before, after, between):
    """A restart's record names a room of its ship."""
    out = []
    for r in between:
        if r["kind"] != "intruder" or r["how"] != "restarted":
            continue
        ships = [line["raw"].get(("player", "enemy")[r["ship"]]) or {} for line in (before, after)]
        rooms = [len(ship["rooms"]) for ship in ships if "rooms" in ship]
        if rooms and not 0 <= r["room"] < max(rooms):
            out.append(f"frame {r['frame']}: crew {r['place']} of ship {r['ship']} restarted in room {r['room']}")
    return out


def restarted_rooms(before, after, between):
    """Where each member put anew by a restart is put, as the last of its records says: {number: (the ship, the room,
    whether an order sent it on by the decision after)}. An order of the restart's own frame may be of the turn it was
    put there in (a drone to be kept still is moved to its place, CrewDrone::OnLoop 0x435191)."""
    out = {}
    by_seq = {r["seq"]: r for r in between}
    for seq, number in restarts(before, after, between).items():
        r = by_seq[seq]
        orders = [x for x in between if x["kind"] == "order" and x["goes"] and x["member"] == number]
        out[number] = r["ship"], r["room"], any(x["seq"] > seq or x["frame"] == r["frame"] for x in orders)
    return out


def restarted_elsewhere(member, ship, room, sent):
    """Whether a state has a member elsewhere than where a restart put it since the state before: a problem, or None.
    One sent on is on its way to another room (the path is not compared), but in one."""
    here = member["on_ship"], member["room"]
    if here == (ship, room) or (sent and here[0] == ship and here[1] != -1):
        return None
    return f"in room {here[1]}, put into room {room} of ship {ship} anew"


def ordered_by_player(record, told):
    """Whether a record is the player's order of that member to that room, taken."""
    mine = record["kind"] == "order" and record["by"] == "player" and record["goes"]
    return mine and (record["member"], record["room"]) == told


def recount_rooms(records, decisions, aided):
    """A member, followed by its number through both lists, is in another room than at the decision before, aboard the
    same ship, only where an order the game took sent it there: one in between, or one before that it had not come to
    the end of; and where it has come to rest (stands) it is in the room of the last order it was given there. Where no
    order of it is known it belongs where it has stood at its goal at two decisions in a row (room -1: it is in none, on
    its way between the ships). One still arriving by a teleport (ARRIVING) has not come to rest, and stands where it
    arrived. An intruder attacking its blocking door stands at that door until it can pass. Counts: crew_rooms."""
    return [problem for _, problem in crew_rooms(records, decisions, aided) if problem]


HELD = "where it belongs"
WALKING = "walking under an order, or come there as this one state shows it (the path is not compared)"
ANEW = "put into a room anew (a drone deployed, a member cloned)"
AIDED = "the player's, under the coverage aid"
UNSEEN = "not in the state before, no order of it there"
BOARDED = "came aboard another ship, no order of it there"
BETWEEN = "in no room, on its way between the ships"
UNKNOWN = "no order of it known, nor a rest"
BLOCKED = (
    "a member at its attack goal by the same sealed door at both decisions, ordered elsewhere; "
    "no individual blows against that door are recorded between them"
)
WRECK = "not where it was sent, its ship destroyed: nobody moves there"


# How many updates of its ship one that came aboard by a teleport stands where it arrived, from the first state it is
# aboard in. Its CrewAnimation::status (+0x60) is 6 until the arrival's animation, half a second, has run
# (StartTeleportArrive 0x485af1; CheckForTeleport 0x4837da turns the leaving's back; CrewAnimation::OnUpdate 0x48652e
# ends it), and while it is, CrewMember::UpdateMovement (0x486e6f) returns at once: it is at its goal (AtGoal), and the
# path of an order it was given meanwhile is not begun. The 16 teleports of m18-e-a read loop by loop: status 6 at 0 to
# 29 updates, and a path begun at the 31st; nothing of it passes in frames without an update (958, an event's dialog).
ARRIVING = 30


def came_aboard(before, after, between, ship):
    """Between which two counts of ship updates one came aboard a ship that was not found aboard at the decision before:
    the two decisions', or closer by the intruder records of such members. Those are of the frame it came in or, as the
    other ship's loop put it there, of the next."""
    old, new = before["raw"], after["raw"]
    least, most = old["ship_updates"], new["ship_updates"]
    ways = (("boarded", ship), ("returned", 1 - ship))
    found = [r for r in between if r["kind"] == "intruder" and (r["how"], r["ship"]) in ways and not r["drone"]]
    frames = [r["frame"] for r in found]
    if frames:  # an update takes a frame; a frame may be none (the game's own pause)
        least, most = (
            max(least, most - (new["sim_frames"] - min(frames) + 1)),
            min(most, least + max(frames) - old["sim_frames"]),
        )
    return least, most


def stands(a, b, before, after):
    """Whether a member has come to where it goes: alive at its goal and in the one place at two decisions between which
    its ship was run. At one alone it may be on its way: each turn of the path is a goal it passes."""
    if not (a.get("at_goal") and b.get("at_goal") and b["health"] > 0):
        return False
    same = all(a[key] == b[key] for key in ("room", "x", "y"))
    return same and after["raw"]["ship_updates"] > before["raw"]["ship_updates"]


def attacked_door_at_goal(member, raw, number, destination):
    """The door, if the member is at its attack goal at a door sealed to it (Door::IsSealed 0x498740,
    Door::SetBlastDoor 0x498600). GetNewGoal 0x485460 sets an integer goal 11 pixels normal to its center,
    on the member's side, and up to 8 pixels along it. A Crystal lockdown seals the door even to
    its own crew (IsSealed 0x498780). Check that case at the door into the room it was sent to."""
    side = member["on_ship"]
    if not member.get("fighting"):
        return None
    if member.get("attacked_door") != number:
        return None
    ship = raw[("player", "enemy")[side]]
    door = next((d for d in ship["doors"] if d["id"] == number), None)
    if not door or member["room"] not in (door["room1"], door["room2"]):
        return None
    if door["open"] or door["forced_open"] or door["hacked"]:
        return None
    if door["locked_down"]:
        if {member["room"], destination} != {door["room1"], door["room2"]}:
            return None
    elif not (
        member.get("intruder")
        and member.get("mind_controlled") is False
        and member["owner"] == 1 - side
        and door["level"] in (2, 3, 4)
    ):
        return None
    room = next((r for r in ship["rooms"] if r["id"] == member["room"]), None)
    if room is None or not all(room[k] <= member[k] < room[k] + room[w] for k, w in (("x", "w"), ("y", "h"))):
        return None
    dx, dy = member["x"] - door["x"], member["y"] - door["y"]
    normal, along = (dx, dy) if door["vertical"] else (dy, dx)
    return door if abs(normal) == 11 and abs(along) <= 8 and along == int(along) else None


def held_at_door(a, b, before, after, between, destination):
    number = b.get("attacked_door")
    if number is None:
        return False
    first = attacked_door_at_goal(a, before["raw"], number, destination)
    last = attacked_door_at_goal(b, after["raw"], number, destination)
    if not first or not last or first["locked_down"] != last["locked_down"]:
        return False
    return not any(
        r["kind"] == "door"
        and (r["ship"], r["airlock"], r["door"]) == (b["on_ship"], False, number)
        and (r["open_before"] or r["open"] or r["forced"] or (first["locked_down"] and not r["locked"]))
        for r in between
    )


def destroyed(raw, ship):
    """Whether a ship is destroyed: of its update (ShipManager::OnLoop 0x4c9604) there is the explosion alone."""
    return ((raw.get("player"), raw.get("enemy"))[ship] or {}).get("destroyed", False)


def crew_rooms(records, decisions, aided):
    """Each member at each decision but the first -> (HELD, or why its room is not held to anything there; a problem or
    None). Under the coverage aid the player's list is left out: the aid sends a member to the helm itself
    (vanilla/lua/boost.lua)."""
    bound = {}  # number: (its ship, the room it is to be in there), by its last order there or by where it rested
    came = {}  # number: when it came aboard (came_aboard), and whether by a teleport for certain (from the other ship)
    cloned = {}  # the later decision's number: {number: (its ship, the room, whether sent on, the record's frame)}
    for after, row, _, back, _ in revivals(records, decisions):
        put = {number: (*where, row["frame"]) for number, where in back.items()}
        cloned[after["n"]] = cloned.get(after["n"], {}) | put
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        old, new = members_of(before["raw"]), members_of(after["raw"])
        sent = {r["member"]: (r["aboard"], r["room"]) for r in between if r["kind"] == "order" and r["goes"]}
        places = {(c["list"], c["id"]): number for crew in (old, new) for number, c in crew.items()}
        anew = {places.get((r["ship"], r["place"])) for r in between if placed_anew(r)}
        restarted = restarted_rooms(before, after, between)
        anew |= set(restarted) | set(cloned.get(after["n"], {}))
        # no path to the place mind control takes it to: it is put there (CrewMember::SetMindControl 0x48586a)
        put = {r["member"] for r in between if r["kind"] == "order" and r["by"] == "mind_control" and not r["goes"]}
        updates = after["raw"]["ship_updates"]
        for number, b in new.items():
            a, here, problem = old.get(number), b["on_ship"], None
            told = sent.get(number, (None, None))
            known = bound.pop(number, None) or (None, None)
            aboard = a is not None and a["on_ship"] == here
            if not aboard:
                teleported = a is not None and not b.get("drone") and number not in anew
                came[number] = *came_aboard(before, after, between, here), teleported
            least, most, teleported = came.get(number, (-ARRIVING, -ARRIVING, False))
            if aboard and number not in sent and number not in anew:
                told = known
            if number in anew:
                why = ANEW
                if number in restarted:
                    problem = restarted_elsewhere(b, *restarted[number])
                elif number in cloned.get(after["n"], {}):
                    ship, room, on, frame = cloned[after["n"]][number]
                    if not (on and boarded_since(b, ship, frame, between)):
                        problem = restarted_elsewhere(b, ship, room, on)
                        if not problem and not in_its_room(after["raw"], b):
                            problem = f"in room {b['room']}, at ({b['x']}, {b['y']}) and so in another"
                        bound[number] = sent[number] if on else (ship, room)
            elif aided and not b["list"]:
                why = AIDED
            elif a is None and told[0] != here:
                why = UNSEEN
            elif not aboard and told[0] != here:
                why = BOARDED
            elif b["room"] == -1:
                why = BETWEEN
                bound[number] = told if told[0] == here else known
            elif told[0] != here:
                why = UNKNOWN
                if aboard and a["room"] == b["room"] and a.get("at_goal") and b.get("at_goal"):
                    bound[number] = here, b["room"]
            elif aboard and number not in sent and a["room"] == told[1]:
                why, bound[number] = HELD, told
                if b["room"] != told[1]:
                    problem = f"from room {a['room']} to {b['room']}, not sent"
            elif aboard and number not in sent and destroyed(after["raw"], here):
                why, bound[number] = WRECK, told
            elif aboard and number not in sent and updates > most + ARRIVING and stands(a, b, before, after):
                why, bound[number] = HELD, told
                if held_at_door(a, b, before, after, between, told[1]):
                    why = BLOCKED
                else:
                    problem = f"stands in room {b['room']}, sent to {told[1]}"
            elif aboard and teleported and updates <= least + ARRIVING:
                why, bound[number] = HELD, told
                if number not in put and any(a[key] != b[key] for key in ("room", "x", "y")):
                    problem = f"from room {a['room']} to {b['room']} or within it, arriving"
            else:
                why, bound[number] = WALKING, told
            yield why, problem and f"decision {after['n']}: crew {number} aboard ship {here} {problem}"


def recount_tasks(records, full):
    """Each member's task records follow each other, from idle as it comes; none was found changed by nothing the record
    knows; an order of the AI the game took is for the task its member then has: the task record of the same frame
    after it, in that room, or the task it had; and a task the AI gives has the AI's order to the member, to its room,
    of the same frame and call."""
    problems, at, told = [], {}, set()
    again = {(r["member"], r["by"], r["frame"], r["room"]) for r in of_kind(full, "order") if r.get("again")}
    for r in records:
        if r["kind"] == "order" and r["member"]:
            told.add((r["member"], r["by"], r["frame"], r["room"]))
        if r["kind"] == "task":
            before, after = (tuple(r[k] for k in keys) for keys in (TASK_BEFORE, TASK_AFTER))
            if r["member"] and at.get(r["member"], before if r["by"] == "unseen" else NO_TASK) != before:
                left = at.get(r["member"], NO_TASK)
                problems.append(f"frame {r['frame']}: a task {before} to {after}, the record before left {left}")
            ordered = r["by"] in ORDERING and r["site"] not in UNORDERED
            given = (r["member"], r["by"], r["frame"], r["room"]) in told | again
            if ordered and r["member"] and not given:
                problems.append(f"frame {r['frame']}: a task {after} by {r['by']} and no order of it")
            if r["by"] == "unseen":
                problems.append(f"frame {r['frame']}: a task {before} to {after} by nothing the record knows")
            at[r["member"]] = after
        if r["kind"] == "order" and r["goes"] and r["task"] and r["member"]:
            later = itertools.takewhile(lambda x, f=r["frame"]: x["frame"] == f, records[r["seq"] + 1 :])
            given = (x for x in later if x["kind"] == "task" and x["by"] != "cleared")
            mine = next((x for x in given if x["member"] == r["member"]), None)
            has = (mine["task"], mine["system"]) if mine else at.get(r["member"], (r["task"], r["task_system"]))[:2]
            if mine and mine["room"] not in (r["room"], None):
                problems.append(f"frame {r['frame']}: an order to room {r['room']} for a task in {mine['room']}")
            if has != (r["task"], r["task_system"]):
                problems.append(
                    f"frame {r['frame']}: an order for {r['task']} {r['task_system']}, and the task is {has}"
                )
    return problems


NO_TASK = ("idle", None, None)
ORDERING = ("ai_assign", "ai_heal", "ai_intruders", "ai_drones")  # gives an order, then the task it is for
UNORDERED = (0x5DE3B4,)  # CrewAI::UpdateIntruders: the task of a member that is there, for the room it is in


TASK_BEFORE, TASK_AFTER = ("task_before", "system_before", "room_before"), ("task", "system", "room")


def recount_doors(records, decisions):
    """Each door's records follow each other; between two decisions the ship's inner doors and airlocks
    are open or closed as their records end, and those without one as they were; and no door changed unseen."""
    problems, at = [], {}
    for r in records:
        if r["kind"] == "ship":
            at = {key: value for key, value in at.items() if key[0] != 1}
        if r["kind"] != "door":
            continue
        key = r["ship"], r["door"], r["airlock"]
        if at.get(key, r["open_before"]) != r["open_before"]:
            problems.append(
                f"frame {r['frame']}: door {r['door']} open {r['open_before']}, the record before left it not"
            )
        at[key] = r["open"]
        if r["by"] == "unseen":
            problems.append(f"frame {r['frame']}: door {r['door']} open {r['open']} by nothing the record knows")
    for after, key, owner, old, new, _ in same_ships(records, decisions):
        mine = defaultdict(list)
        for r in records[old["at"] : after["at"]]:
            if r["kind"] == "door" and r["ship"] == owner:
                mine[r["airlock"], r["door"]].append(r)
        for airlock, group, field in ((False, "doors", "id"), (True, "airlocks", "place")):
            earlier, later = ({d[field]: d for d in ship.get(group) or []} for ship in (old, new))
            name = "airlock" if airlock else "door"
            if earlier.keys() != later.keys():
                problems.append(f"decision {after['n']}: {key} {group} changed on the same ship")
            for number in earlier.keys() & later.keys():
                rows = mine.pop((airlock, number), [])
                a, b = earlier[number], later[number]
                if airlock:
                    rooms = tuple(None if a[k] == -1 else a[k] for k in ("room1", "room2"))
                    if any((r["room1"], r["room2"]) != rooms for r in rows):
                        problems.append(f"decision {after['n']}: {key} airlock {number} recorded in another room")
                problem = follow(
                    [(r["open_before"], r["open"]) for r in rows], a["open"], b["open"], f"{name} {number} open"
                )
                if problem:
                    problems.append(f"decision {after['n']}: {key} {problem}")
        for airlock, number in mine:
            name = "airlock" if airlock else "door"
            problems.append(f"decision {after['n']}: {key} {name} {number} absent from the plan")
    return problems[:3]


def recount_repeats(records):
    """Each repeats record stands in the same stretch, between two starts or ends of fights, as the records it
    repeats (that it fits them: unrolled)."""
    problems, stretch, where = [], 0, {}
    for r in records:
        if r["kind"] in BOUNDARIES:
            stretch += 1
        item = events.item_of(r)
        if item and r["kind"] == "repeats" and where.get(item) != stretch:
            problems.append(f"frame {r['frame']}: {r['of']} repeated across the start or end of a fight")
        if item:
            where[item] = stretch
    return problems[:3]


def recount_super(full, decisions):
    """Each ship's super shield and its upper limit, by the records that write them (the acts, and a shot's hit): each
    begins where the one before ended (below zero is none by then: Shields::OnLoop, 0x645953), to the end of the
    record, and the state at each decision is what they left. Not followed by records: a ship's jump sets it anew
    (Shields::Jump, 0x6456d8); a new enemy has none or the five of its own equipment (Shields::InstantCharge,
    0x646b3d), or what the flagship's stage gives it, whose record is the one just before the ship's; a pulsar's pulse
    takes of it (Shields::PulsarDamage, 0x647b19), so that there it may be less. How often that is: super_shields."""
    return super_shields(full, decisions)[0][:3]


NEW_SUPER = "a new enemy ship's, none or its own equipment's (its making is in no record)"
ANEW_SUPER = "a ship's after its jump or arrival, whatever the next record or state shows"
PULSAR_SUPER = "less than the records left, at a pulsar (its pulse is in no record)"


def super_shields(full, decisions):
    """-> (problems, how often a super shield or its limit is taken for what it is said to be, by why)"""
    problems, taken, at, index, pulsar = [], Counter(), {}, 0, False
    for row in decisions:
        before, pulsar = pulsar, bool((row["raw"].get("space") or {}).get("pulsar_level"))
        while index < len(full) and full[index]["seq"] < row["at"]:
            super_step(full[index], at, problems, taken, before or pulsar)
            index += 1
        for owner, key in ((0, "player"), (1, "enemy")):
            shields = (row["raw"].get(key) or {}).get("shields") or {}
            for part, field in (("now", "super"), ("limit", "super_max")):
                value = shields.get(field)
                if value is None:
                    at.pop((owner, part), None)
                    continue
                known = at.get((owner, part))
                new = known is None and owner and at.get("new") and value not in (0, OWN_SUPER)
                if new or not follows(value, known, part, before or pulsar, taken):
                    problems.append(f"decision {row['n']}: {key} super shield {part} {value}, the records left {known}")
                at[owner, part] = value
            if owner and shields:
                at.pop("new", None)
    for r in full[index:]:  # after the last state
        pulsar = pulsar or r["kind"] == "arrive"  # at a place no state has shown
        super_step(r, at, problems, taken, pulsar)
    return problems, taken


OWN_SUPER = 5  # what a ship's own equipment fills a super shield to


def follows(value, known, part, pulsar, taken):
    """Whether a super shield (or its limit) may be `value` where the records left `known` (None: nothing known)."""
    if known is None or value in (known, max(known, 0)):
        return True
    if pulsar and part == "now" and value < known:
        taken[PULSAR_SUPER] += 1
        return True
    return False


def super_step(r, at, problems, taken, pulsar):
    if r["kind"] == "ship":
        if at.get("stage") != r["seq"] - 1:
            at.pop((1, "now"), None)
            at.pop((1, "limit"), None)
            at["new"] = True
            taken[NEW_SUPER] += 1
    elif r["kind"] in ("jump", "arrive"):
        at.pop((r["ship"], "now"), None)
        taken[ANEW_SUPER] += 1
    changes = ()
    if r["kind"] == "act" and r["what"] in events.SUPER_SHIELD:
        changes = (("now", r["before"], r["after"]), ("limit", r["limit_before"], r["limit_after"]))
        if r["what"] == "super_shield":  # of the ship to come: the one before it is another
            at["stage"], changes = r["seq"], ()
            at[1, "now"], at[1, "limit"] = r["after"], r["limit_after"]
            if (r["before"], r["limit_before"]) != (0, 0):
                problems.append(f"frame {r['frame']}: a new ship's super shield {r['before']} of {r['limit_before']}")
    elif r["kind"] == "shield" and r["super_before"] is not None:
        changes = (("now", r["super_before"], r["super_after"]),)
    for part, before, after in changes:
        known = at.get((r["ship"], part))
        if not follows(before, known, part, pulsar, taken):
            problems.append(f"frame {r['frame']}: ship {r['ship']} super shield {part} {before}, {known} before")
        at[r["ship"], part] = after


def chain_of(record):
    """The item whose records follow each other that this one is of, where nothing but its neighbours always shows
    where it begins or ends (FIRST, LAST). None: another."""
    kind, ship = record["kind"], record.get("ship")
    if kind == "task":
        return (kind, None, record["member"]) if record["member"] else None
    if kind == "order":
        return (kind, ship, record["member"]) if record["member"] else None
    if kind in ("request", "intent"):
        return kind, ship
    if kind == "unit":
        return kind, ship, record["list"], record["slot"]
    if kind in ("power", "switch"):
        return kind, ship, record["system"]
    if kind == "verdict":
        return kind, None, record["shot"]
    if kind == "act" and record["what"] in ("mind_order", "hack"):
        return kind, ship, record["what"]
    return None


# why the first or last record of such an item is not always held against anything, by its kind
FIRST = {
    "order": "order: a member's first aboard a ship (where it stood before is in no record)",
    "request": "request: its ship's first (from where is in no record)",
    "intent": "intent: its ship's first (from where is in no record)",
    "power": "power: a system's first (no state came before it)",
    "unit": "unit: its place's first (checked only where a state shows it, or a surge's first drone)",
}
LAST = {
    "task": "task: a member's last (in no state: no later one says where it ended)",
    "order": "order: a member's last aboard a ship (checked only where a state shows the member in the room)",
    "request": "request: its ship's last (hidden: no later one says where it ended)",
    "intent": "intent: its ship's last (hidden; a surrender or an escape has its outcome)",
    "power": "power: a system's last (no state comes after it)",
    "unit": "unit: its place's last (checked only where a state shows it, or a drone's own hit)",
    "switch": "switch: its system's last, between two levels of a hack (its ship is gone before another)",
    "verdict": "verdict: a shot's last (checked only for what the shot's other records need)",
    "act": "act: an order to hack or to control a mind that its ship did not live to follow",
}


KINDS_ALONE = {  # kinds of which no record has another of the run, or a state, that must be there with it
    "area": "area: a shot's hit in a room as such (its fate and its damage are held; not that it is there, where it "
    "struck, whose it is or what was forced)",
    "jump": "jump: a ship's jump begun, and its hull, fuel and place then (held where a fight ends at it)",
    "miss": "miss: the MISS shown and where (the shot's dodge is held by its verdict)",
    "resist": "resist: damage resisted, as shown (it excuses a beam's missing damage; nothing says it must be there)",
    "state": "state: a shot's state changed on its way (its making and its end are held)",
    "system_state": "system_state: a system at a fight's start or end (its power is held to the power records there; "
    "nothing else of it)",
}
FIELDS_ALONE = {  # fields of the records of a kind (None: every one) that nothing else of the run says
    ("intent", None, "timer"): "intent.timer",
    ("act", "mind_order", "after"): "mind_order.after (how many a mind control was ordered of)",
    ("drone_hit", None, "damage"): "drone_hit.damage",
    ("order", None, "spot"): "order.spot",
    ("order", None, "anew"): "order.anew",
    ("order", None, "in_room"): "order.in_room",
}


ORDER_ALONE = "repeats: the order, within a frame, of what it counts among what else was done in it"


def unheld_fields(records):
    """-> how many records there are of each field nothing independent in a run shows (FIELDS_ALONE), and with an order
    within the frame that nothing does (ORDER_ALONE)."""
    count = Counter()
    for r in records:
        for (kind, what, field), name in FIELDS_ALONE.items():
            if r["kind"] == kind and what in (None, r.get("what")) and r[field] is not None:
                count[name] += 1
        if r["kind"] == "repeats":
            count[ORDER_ALONE] += 1
    return count


def no_second_source(records):
    """The records at a place that, by how the record is made, nothing independent of them in the run always shows: why,
    by their place in the record. Another check may still find such a record gone or altered, by what it says of others
    or by the fight it is counted in; how many it finds is measured, not told from here."""
    why, last = {}, {}
    for r in records:
        if r["kind"] == "ship":
            for key in [key for key in last if key[1] == 1]:
                why[last.pop(key)] = LAST[key[0]]
        if r["kind"] == "system_state":  # it shows where the bars stand
            last["power", r["ship"], r["system"]] = None
        if r["kind"] == "switch" and is_sent(r):
            last.pop(("act", r["ship"], "hack"), None)  # the order it follows
        reason, key = None, chain_of(r)
        if r["kind"] == "order" and not r["member"]:
            reason = "order: a member in neither crew list yet"
        elif r["kind"] == "order" and not r["goes"]:
            reason = "order: not taken, its room too (nothing moves)"
        elif r["kind"] == "order" and r["room"] == r["bound"] and not r["task"]:
            reason = "order: to the room it was bound for already, for no task"
        elif r["kind"] == "door" and r["open"] == r["open_before"]:
            reason = "door: an order that changed nothing"
        elif r["kind"] == "act" and r["what"] == "hack" and r["before"] == r["about"]:
            reason = "act: a hack ordered of the system whose order waited already"
        elif r["kind"] == "repeats":
            reason = "repeats: whether it was done again at all (that what it says fits its records is checked)"
        elif r["kind"] in KINDS_ALONE:
            reason = KINDS_ALONE[r["kind"]]
        elif key and key not in last:
            reason = FIRST.get(key[0])
        if key:
            last[key] = r["seq"]
        if reason:
            why[r["seq"]] = reason
        if r["kind"] == "switch" and min(r["before"], r["after"]) == 0:  # its act says where it began or ended
            last.pop(key, None)
    why = {seq: LAST[key[0]] for key, seq in last.items()} | why
    why.pop(None, None)
    return why


def recount_chains(full):
    """A ship's power, switch, hacked, unit, intent and request records of one item follow each other: each begins where
    the one before it ended, whatever lies between (a new enemy ship begins again). A drone in its place is the one
    the record before showed there, by its kind and number. A shot's verdicts follow each other too, from none (a
    beam's and a bomb's bits; what is left of a beam's damage); and a ship's bars stand, at each boundary record's state
    of its systems, where the records left them."""
    problems, at, drones = [], {}, {}
    for r in full:
        if r["kind"] == "verdict":
            key = "verdict", None, r["shot"]
            first = 2 if r["projectile"] == "beam" else 0  # a beam is made as one that goes through
            if at.get(key, first) != r["before"]:
                problems.append(
                    f"frame {r['frame']}: shot {r['shot']} verdict {r['before']}, {at.get(key, first)} before"
                )
            at[key] = r["after"]
            key = "damage", None, r["shot"]
            if at.get(key, 0) != r["damage_before"]:
                problems.append(
                    f"frame {r['frame']}: shot {r['shot']} damage {r['damage_before']}, {at.get(key, 0)} before"
                )
            at[key] = r["damage_after"]
        if r["kind"] == "system_state" and r["system"] != "artillery":  # the flagship has several of that name
            key = "bars", r["ship"], r["system"]
            if at.setdefault(key, r["power"]) != r["power"]:
                problems.append(f"frame {r['frame']}: {r['system']} power {r['power']}, the records left {at[key]}")
        if r["kind"] == "ship":
            at = {key: value for key, value in at.items() if key[1] != 1}
            drones = {key: value for key, value in drones.items() if key[0] != 1}
            continue
        if r["kind"] not in ("power", "switch", "hacked", "unit", "intent", "request"):
            continue
        if r["kind"] == "unit":
            place = r["ship"], r["list"], r["slot"]
            if r["before"] and drones.get(place, (r["drone"], r["number"])) != (r["drone"], r["number"]):
                problems.append(f"frame {r['frame']}: {r['list']} {r['slot']} is another than the record before left")
            drones[place] = r["drone"], r["number"]
        item = r["kind"], r["ship"], r.get("list"), r.get("place", r.get("slot"))
        if r["kind"] == "power":
            key = "bars", r["ship"], r["system"]
            if r["system"] != "artillery" and at.get(key, r["power_before"]) != r["power_before"]:
                problems.append(f"frame {r['frame']}: {r['system']} {r['power_before']}, {at[key]} at the state before")
            at[key] = r["power_after"]
            chained = [
                ((*item, what), r[f"{what}_before"], r[f"{what}_after"]) for what in ("power", "battery", "bonus")
            ]
        else:
            chained = [((*item, "state"), r["before"], r["after"])]
        if r["kind"] == "request":
            chained.append(((*item, "room"), r["room_before"], r["room_after"]))
        for key, before, after in chained:
            if at.get(key, before) != before:
                problems.append(
                    f"frame {r['frame']}: {r['kind']} {before} to {after}, the record before left {at[key]}"
                )
            at[key] = after
    return problems[:3]


def of_kind(records, kind):
    return [r for r in records if r["kind"] == kind]


def recount_actions(results, full):
    """Each fight's counts of what a ship did ("actions") are the records of its controls inside the fight, those done
    again among them: acts by what and by whom, power records, unit records by list, and one for each of the AI's marks
    that changed."""
    problems = []
    for fight in results:
        for key, owner in (("player", 0), ("enemy", 1)):
            counted, said = Counter(), Counter()
            for r in full:
                if not inside(r["seq"], fight) or r["kind"] == "repeats":
                    continue
                if r.get("again") and whose(r) == owner:
                    counted[f"again_{r['what'] if r['kind'] == 'act' else r['kind']}", r["by"]] += 1
                elif r["kind"] in events.ORDER_KINDS and whose(r) == owner:
                    counted[r["kind"], r["by"]] += 1
                elif r["kind"] in events.CONTROL_KINDS and r["ship"] == owner:
                    if r["kind"] == "act":
                        counted[r["what"], r["by"]] += 1
                    elif r["kind"] == "intent":
                        counted["intent", r["where"]] += (r["before"] ^ r["after"]).bit_count()
                    elif r["kind"] == "request":
                        counted["request", r["by"]] += 1
                    elif r["kind"] in ("power", "unit"):
                        counted[r.get("list", "power"), r["where"]] += 1
            for text, count in fight["actions"][key].items():
                what, by = text.rsplit("/", 1)
                said[action_class(what), by] += count
            if +counted != +said:
                problems.append(
                    f"fight {fight['fight']}: {key} actions: the line {dict(said - counted)} more, "
                    f"the records {dict(counted - said)} more"
                )
    return problems[:3]


def whose(record):
    return record["owner"] if record["kind"] in ("order", "task") else record["ship"]


def action_class(what):
    if what.startswith("again_"):
        return what
    if what.startswith(("order", "task_", "door_", "request_")):
        return what.partition("_")[0]
    for whole in (what, what.removesuffix("_on"), what.removesuffix("_off")):
        if whole in events.ACTS or whole == "power":
            return whole
    if what.removesuffix("_ended") in events.INTENT_FLAGS:
        return "intent"
    return max((name for name in events.UNIT_LISTS if what.startswith(name)), key=len)


def clamped(record):
    """A hull record's change, each side kept within 0 as the game keeps the hull."""
    return max(record["after"], 0) - max(record["before"], 0)


def recount_hulls(results, records):
    """Each fight's hulls at its start and end are its boundary records'; the hull records between
    them add up to the change."""
    problems = []
    for fight in results:
        start = records[fight["start"]["seq"]]
        end = records[fight["end"]["seq"]] if fight["end"]["seq"] is not None else None
        for key, owner, field in (("player", 0, "hull"), ("enemy", 1, "enemy_hull")):
            ship = fight["ships"][key]
            # the record that ended a fight by the next ship is that ship's: the old one's hull unknown
            gone = end and key == "enemy" and end["enemy"] != fight["enemy"]
            if ship["start"]["hull"] != start[field] or (end and ship["end"]["hull"] != (None if gone else end[field])):
                problems.append(f"fight {fight['fight']}: {key} hull is not its boundary records'")
            if end is None or ship["end"]["hull"] is None:
                continue
            change = sum(
                clamped(r) for r in records if r["kind"] == "hull" and r["ship"] == owner and inside(r["seq"], fight)
            )
            if max(start[field], 0) + change != max(end[field], 0):
                problems.append(
                    f"fight {fight['fight']}: {key} hull {start[field]} to {end[field]}, the hull records give {change}"
                )
    return problems


def recount_spent(results, records):
    """What each fight says it spent: the missiles are the missiles and bombs the player's weapons made
    inside it; the drone parts and the fuel are not below zero (a reward is no spending)."""
    problems = []
    for fight in results:
        spent = fight["spent"]
        if spent is None or fight["end"]["seq"] is None:
            continue
        made = sum(spends_missile(r) for r in records if inside(r["seq"], fight))
        if spent["missiles"] != made:
            problems.append(f"fight {fight['fight']}: {spent['missiles']} missiles spent, {made} made by the weapons")
        for key in ("drone_parts", "fuel"):
            if spent[key] < 0:
                problems.append(f"fight {fight['fight']}: {spent[key]} {key} spent")
    return problems


def spends_missile(r):
    return r["kind"] == "make" and r["ship"] == 0 and (r["projectile"], r["maker"]) in SPENDS_MISSILES


def recount_state(records, decisions):
    """Between each two decisions: each ship's hull moves by its hull records, the player's missiles
    by the missiles and bombs its weapons made and what events gave."""
    problems = []
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        a, b = before["raw"], after["raw"]
        new_ship = any(r["kind"] == "ship" for r in between)
        for key, owner in (("player", 0), ("enemy", 1)):
            old, new = a.get(key) or {}, b.get(key) or {}
            if old.get("hull") is None or new.get("hull") is None or old.get("name") != new.get("name"):
                continue
            if owner and new_ship:
                continue
            change = sum(clamped(r) for r in between if r["kind"] == "hull" and r["ship"] == owner)
            if max(old["hull"], 0) + change != new["hull"]:
                problems.append(f"decision {after['n']}: {key} hull {old['hull']} to {new['hull']}, records {change}")
        spent = sum(spends_missile(r) for r in between)
        given = sum(r["missiles"] for r in between if r["kind"] == "resources")
        old, new = (a.get("player") or {}).get("missiles"), (b.get("player") or {}).get("missiles")
        if old is not None and new is not None and old - spent + given != new:
            problems.append(f"decision {after['n']}: missiles {old} to {new}, records -{spent} +{given}")
    return problems[:3]


def f32(value):
    """A health the state wrote as a decimal, as the float the game holds."""
    return FLOAT.unpack(FLOAT.pack(value))[0]


OVERLAP = "a crew health endpoint inside overlapping sums: the individual writes are not recorded"
INTRODUCED = "a crew member first named between decisions: its initial health is not recorded"
GONE = "a listed living member disappeared without a recorded death"
FINAL_DEATH = "a fatal crew row after the last decision: no later roster"
AID_HEALTH = "crew health changed by the coverage aid after the recorded writes"


def check_health(rows, initial, loose):
    """One member's sums in one event line, written in first-write order, stamped at the last write.
    Clamps and setters contribute their actual delta. A projectile flushes the member's sums before and
    after its write. A new sum of the same cause also starts after the earlier one closed."""
    net = sum(r["change"] for r in rows)
    last_frame = max(r["frame"] for r in rows)
    ends = {r["health"] for r in rows if r["frame"] == last_frame}
    starts = {end - net for end in ends}
    problems = []
    if initial is None:
        loose[INTRODUCED] += 1
    else:
        starts &= initial
        if not starts:
            problems.append(
                f"crew {rows[0]['member']} at frame {last_frame}: change {net} from {initial} cannot give {ends}"
            )

    first, prior = [], {}
    earliest = -1
    for r in rows:
        key = r["cause"], r["projectile"]
        earliest = max(earliest, prior.get(key, -1), r["frame"] if r["calls"] == 1 else -1)
        if earliest > r["frame"]:
            problems.append(f"crew {r['member']}: writes out of frame order at {r['frame']}")
        first.append(earliest)
        prior[key] = r["frame"]
    for i, r in enumerate(rows):
        change = r["change"]
        for j, other in enumerate(rows):
            if i == j:
                continue
            separate = r["cause"] == other["cause"] or r["projectile"] is not None or other["projectile"] is not None
            if other["frame"] < r["frame"] or (j < i and (separate or other["calls"] == 1)):
                change += other["change"]
            elif first[j] > r["frame"] or (i < j and (separate or r["calls"] == 1)):
                continue
            else:
                loose[OVERLAP] += 1
                break
        else:
            starts.intersection_update([r["health"] - change])
            if not starts:
                problems.append(
                    f"crew {r['member']} at frame {r['frame']}: health {r['health']} disagrees with its changes"
                )
                break
    return {start + net for start in starts}, problems


def aid_wrote_health(member, after, records):
    """boost.lua fills members of the player list to maximum and sets enemy boarders to zero.
    Its lose fixture can also kill the member the enemy's mind system releases on its next loop."""
    if member["list"] == 0 and member["health"] == (0 if member["owner"] else member.get("max_health")):
        return True
    if not member["dead"] or member["health"] != 0:
        return False
    end = after["raw"]["sim_frames"] + 1
    later = itertools.takewhile(lambda r: r["frame"] <= end, itertools.islice(records, after["at"], None))
    return any(
        r["kind"] == "act"
        and r["what"] == "mind_lost"
        and r["by"] in ("dead", "out_of_game")
        and r["about"] == member["number"]
        and r["ship"] == 1
        for r in later
    )


def crew_evidence(records, decisions, aided):
    """Check every lifetime, including writes before the first and after the last decision. An order
    or task independently names a newly met member. An unlisted clone starts at its recorded death health."""
    problems, loose, dead = [], Counter(), {}
    boundaries = [{"raw": {}, "at": 0}, *decisions, {"raw": {}, "at": len(records)}]
    for before, after in itertools.pairwise(boundaries):
        old, new = members_of(before["raw"]), members_of(after["raw"])
        health = {n: {f32(c["health"])} for n, c in old.items()}
        known = set(old)
        for n, c in old.items():
            if lives_on(c):
                dead.pop(n, None)
            elif not c.get("drone"):
                dead[n] = (f32(c["health"]), c["owner"])
        between = records[before["at"] : after["at"]]
        fatal = set()
        for _, line in itertools.groupby(between, key=lambda r: r["line"]):
            groups = defaultdict(list)
            for r in line:
                n = r.get("member")
                if r["kind"] in ("order", "task"):
                    known.add(n)
                if r["kind"] != "crew":
                    continue
                if cause_is(r, "clone") or cause_is(r, "event_clone"):
                    if n in dead and dead[n][1] == int(r["enemy_crew"]):
                        known.add(n)
                        health.setdefault(n, {dead[n][0]})
                    dead.pop(n, None)
                if n not in known:
                    problems.append(f"crew {n} at frame {r['frame']}: no roster or earlier record identifies it")
                groups[n].append(r)
                # DirectModifyHealth clamps at zero (0x482496); Kill writes zero (0x4835fd).
                # crew_change flushes on the lethal write, so its sum ends at zero too.
                if r["health"] < 0:
                    problems.append(f"crew {n} at frame {r['frame']}: negative health {r['health']}")
                elif r["died"] != (r["health"] == 0):
                    problems.append(f"crew {n} at frame {r['frame']}: death disagrees with health {r['health']}")
                if r["died"]:
                    fatal.add(n)
                    if not r["drone"]:
                        dead[n] = (r["health"], int(r["enemy_crew"]))
                elif placed_anew(r):
                    fatal.discard(n)
            for n, rows in groups.items():
                health[n], wrong = check_health(rows, health.get(n), loose)
                problems.extend(wrong)
        if "n" not in after:
            loose[FINAL_DEATH] += len(fatal)
            continue
        for n in fatal & new.keys():
            if lives_on(new[n]):
                problems.append(f"decision {after['n']}: crew {n} still alive after a fatal row")
        loose[GONE] += sum(lives_on(old[n]) for n in old.keys() - new.keys() - fatal)
        for n in new.keys() & health.keys():
            if not health[n] or f32(new[n]["health"]) in health[n]:
                continue
            if aided and aid_wrote_health(new[n], after, records):
                loose[AID_HEALTH] += 1
            else:
                c = new[n]
                ship = ("player", "enemy")[c["list"]]
                start = f32(old[n]["health"]) if n in old else None
                net = next(iter(health[n])) - start if start is not None else None
                problems.append(
                    f"decision {after['n']}: {ship} crew {c['id']} health {start} to {c['health']}, records {net}"
                )
        if enemy_replaced(before, after, between):
            dead = {n: entry for n, entry in dead.items() if entry[1] == 0}
    return problems, loose


def recount_crew(records, decisions, aided=False):
    problems = [
        f"crew record at frame {r['frame']}: cause {r['cause']:#x} has no name (events.CREW_CAUSES)"
        for r in records
        if r["kind"] == "crew" and r["cause"] not in events.CREW_CAUSES
    ]
    for r in records:
        if r["kind"] == "crew" and (
            type(r["member"]) is not int or r["member"] < 1 or type(r["calls"]) is not int or r["calls"] < 1
        ):
            problems.append(f"crew record at frame {r['frame']}: member {r['member']}, calls {r['calls']}")
    if not problems:
        problems.extend(crew_evidence(records, decisions, aided)[0])
    return problems[:3]


def recount_hazards(records, decisions, kind, field):
    """Between each two decisions: each room's burning tiles (fire_tile, the raw state's "fires") or
    breached sections (breach, "breaches") move by what its records began and ended, exactly. A ship
    that is not the same one at both decisions (another layout, or the player arrived or a ship was made
    between them: the enemy's are followed anew) is not checked."""
    problems = []
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        net = Counter()
        for r in between:
            if r["kind"] == kind:
                net[r["ship"], r["room"]] += 1 if r["started"] else -1
        renewed = any(r["kind"] == "ship" or (r["kind"] == "arrive" and r["ship"] == 0) for r in between)
        for key, owner in (("player", 0), ("enemy", 1)):
            old, new = (d["raw"].get(key) for d in (before, after))
            if not old or not new or (owner == 1 and renewed) or layout(old) != layout(new):
                continue
            for a, b in zip(old.get("rooms") or [], new.get("rooms") or [], strict=True):
                if a[field] + net[owner, a["id"]] != b[field]:
                    problems.append(
                        f"decision {after['n']}: {key} room {a['id']} {field} {a[field]} to {b[field]}, "
                        f"records {net[owner, a['id']]:+d}"
                    )
    return problems[:3]


def recount_intruders(records, decisions):
    """Between each two decisions: the members of each ship's crew list that are intruders there and
    alive move by its intruder records, exactly (an enemy not the same at both is not checked)."""
    problems = []
    for before, after in itertools.pairwise(decisions):
        between = records[before["at"] : after["at"]]
        net = Counter()
        for r in between:
            if r["kind"] == "intruder":
                net[r["ship"]] += 1 if r["started"] else -1
        renewed = any(r["kind"] == "ship" or (r["kind"] == "arrive" and r["ship"] == 0) for r in between)
        for key, owner in (("player", 0), ("enemy", 1)):
            old, new = (d["raw"].get(key) for d in (before, after))
            if not old or not new or (owner == 1 and (renewed or layout(old) != layout(new))):
                continue
            a, b = (sum(bool(c.get("intruder")) and not c["dead"] for c in s.get("crew") or []) for s in (old, new))
            if a + net[owner] != b:
                problems.append(f"decision {after['n']}: {key} intruders {a} to {b}, records {net[owner]:+d}")
    return problems[:3]


def layout(ship):
    return ship.get("name"), [room["id"] for room in ship.get("rooms") or []]


def result_lines(rows, summary, results):
    """The run's result lines against what its own lines give (ftlenv/fightlog.py), each in its place, and against their
    own numbers; results: where they are kept."""
    fights, pending, finished, problems, last = Fights(aided=bool(summary.get("cheat"))), [], False, [], None
    for index, row in enumerate(rows):
        if "fight" in row:
            if not pending and not finished and all("fight" in r or "summary" in r for r in rows[index:]):
                pending, finished = fights.finish(summary), True
            stored = row["fight"]
            results.append(stored | {"line": index + 1})
            if not pending:
                problems.append(f"line {index + 1}: fight {stored['fight']} where none closed")
                continue
            expected = pending.pop(0)
            if expected != row:
                problems.append(f"line {index + 1}: fight {stored['fight']} is not what its lines give")
            problems += [f"fight {stored['fight']}: {p}" for p in own_numbers(stored, summary.get("cheat"))]
            if stored["fight"] != (last["fight"] + 1 if last else 1):
                problems.append(f"fight {stored['fight']} follows fight {last['fight'] if last else None}")
            elif last and last["end"]["seq"] is not None and stored["start"]["seq"] < last["end"]["seq"]:
                problems.append(f"fight {stored['fight']} starts before fight {last['fight']} ended")
            last = stored
            continue
        if pending:
            problems.append(f"line {index + 1}: {len(pending)} fights closed and not written")
            pending = []
        if "summary" not in row:
            pending = fights.add(row)
    if not finished:
        pending = fights.finish(summary)
    if pending:
        problems.append(f"{len(pending)} fights closed and not written")
    return problems


def check(path):
    """-> (state, problems): state "ok", "earlier", "later", "incomplete", "unreadable", "disagrees" or "differs";
    problems a list of lines."""
    try:
        rows = lines_of(path)
    except kinds.Disagrees as error:
        return "disagrees", [f"its first line and its summary say two kinds of run ({error})"]
    except (OSError, EOFError, ValueError) as error:
        return "unreadable", [f"cannot be read whole ({error})"]
    problems = []
    state = guarded(problems, events.format_of, rows)
    if rows:
        match rows[0], rows[-1]:
            case {"record": {"format": version}}, {"summary": dict() as footer} if (
                footer.get("record_format") != version
            ):
                return "differs", ["summary record_format differs from the record header"]
    if state not in (None, "current"):
        return state, []
    if state:
        guarded(problems, examine, rows, problems)
    return ("differs" if problems else "ok"), problems


def freeze_crew(rows, n, members):
    """Match the factory's ship-zero members in either ship list to the final boundary's crew slots."""
    batch = [event for row in rows if row.get("after") == n for event in row.get("events", ())]
    starts = [i for i, event in enumerate(batch) if event[0] == "final"]
    if len(starts) != 1:
        return ["game freeze: missing or repeated final fight state"]
    crew = []
    for event in batch[starts[0] + 1 :]:
        if event[0] == "crew_state":
            c = events.named(event)
            if c["owner"] == 0:
                bits = events.FLOAT_BITS.unpack(events.FLOAT.pack(c["health"]))[0]
                if type(c["animation"]) is not int or type(c["clone_ready"]) is not bool:
                    return ["game freeze: malformed final crew selection fields"]
                crew.append((c["ship"], c["place"], c["animation"], c["clone_ready"], c["dead"], c["drone"], bits))
    held = [
        (m["ship"], m["place"], m["animation"], m["clone_ready"], m["dead"], m["drone"], m["health_bits"])
        for m in members
        if m["ship"] >= 0
    ]
    if sorted(held) != sorted(crew):
        return ["game freeze: the factory members disagree with the final crew state"]
    return []


def freeze_fault(summary, kind):
    """Faults after loss confirmation, before the summary is serialized."""
    failure, detail = summary.get("failure"), summary.get("detail", "")
    if failure == "ReadingFailed":
        # where_it_ended or the last record_events/hold_resets in play.
        if detail.startswith(("after the last decision: ", "the last state has no whole map: ")):
            return True
        # unrolled: a branch promised a write and ended before making it.
        return (
            kind.name in kinds.BRANCHES
            and "reached" not in summary
            and detail == "the record's first line says that a branch's number is written, and none was"
        )
    # unsaid, including the consistency checks in misrolled.
    if failure == "WrittenUnsaid":
        return (
            detail.startswith(
                ("the game was written to (", "the game was given code (op eval)", "a branch's number was written")
            )
            or "writes of a branch are named, " in detail
        )
    if failure == "ReplayDiffers" and "reached" not in summary:
        # Course.close and Course.ended remove reached when they find a difference.
        count = summary["decisions"]
        if kind.name in (kinds.REPLAY, *kinds.NULLS):
            return detail.startswith(
                (
                    f"decision {count}: the run ended (defeat), the record's after ",
                    "after the last decision: the summary: ",
                )
            ) or (
                detail.startswith("after the last decision: ") and detail.endswith(" lines of the record were not met")
            )
        if kind.name in kinds.BRANCHES:
            goal = kind.mark["at"]
            return count <= goal and detail == f"decision {count}: the run ended (defeat) before decision {goal}"
    if failure == "harness_error":
        # fights.finish or the last record_events in play; log.close runs after serialization.
        return detail.startswith(("closing the last fight: Traceback", "after the last decision: "))
    return False


def freeze_record(rows, summary):
    """Only the last request or its following step can be interrupted. A fault can supersede a loss."""
    decisions = [r for r in rows if "raw" in r]
    last = decisions[-1] if decisions else None
    witnesses = [r for r in rows if "freeze" in r]
    reason, outcome = summary.get("loss_reason"), summary.get("outcome")
    for r in decisions:
        left = len(r.get("actions", ())) - len(r.get("results", ()))
        # perform and one_request write a decision only after all answers, or with a freeze witness.
        if left and "freeze" not in r:
            return ["game freeze: incomplete answers on a decision without a witness"]
    if not witnesses and FROZE not in (reason, outcome, summary.get("ending")):
        return []
    if len(witnesses) != 1:
        return ["game freeze: expected one decision with native evidence"]
    row = witnesses[0]
    if row is not last or not selection_froze(row["freeze"]):
        return ["game freeze: missing selector evidence at the last decision"]
    n, count = row["n"], len(row["results"])
    actions = row["actions"]
    if count > len(actions) or (count == len(actions) and not row["frames"]):
        return ["game freeze: no unanswered request or step"]
    during = {"request": count, "action": actions[count]} if count < len(actions) else {"step": row["frames"]}
    if row["step"] is not None or row["freeze"].get("during") != during:
        return ["game freeze: interrupted request or step disagrees"]
    if "record_fault" in summary:
        return ["game freeze: record_fault is set after the summary is written"]
    kind = kinds.of(rows[0], summary)
    if "ending" in summary:
        return ["game freeze: the game showed no closing screen"]
    if outcome == "env_failure" and reason is None and n == summary.get("decisions") and "ended_as" not in summary:
        # The decision line precedes its event batch. A failed reading has no final snapshot.
        if summary.get("failure") == "ReadingFailed" and summary.get("detail", "").startswith("fight record: "):
            if any("events" in line and line.get("after") == n for line in rows):
                return ["game freeze: a failed event reading cannot have written its batch"]
            return []
        # record_turn writes the decision before its fight reader and boundaries have finished.
        # Held.write also writes first; Course.line can differ only while following the parent.
        following = kind.name in (kinds.REPLAY, *kinds.NULLS) or (kind.name in kinds.BRANCHES and n < kind.mark["at"])
        interrupted_write = summary.get("failure") == "harness_error" and summary.get("detail", "").startswith(
            "Traceback"
        )
        replay_line = (
            following
            and "reached" not in summary
            and summary.get("failure") == "ReplayDiffers"
            and (summary.get("detail", "").startswith((f"decision {n}: line ", f"decision {n}: a line ")))
        )
        if interrupted_write or replay_line:
            if any(event[0] == "final" for line in rows if line.get("after") == n for event in line.get("events", ())):
                return freeze_crew(rows, n, row["freeze"]["members"])
            return []
    if n + 1 != summary.get("decisions") or reason != FROZE:
        return ["game freeze: counted decisions or reason disagrees"]
    if outcome == "env_failure":
        if summary.get("ended_as") != "defeat" or not freeze_fault(summary, kind):
            return ["game freeze: the fault did not follow a confirmed loss"]
    elif outcome != "defeat" or "failure" in summary or "ended_as" in summary:
        return ["game freeze: outcome disagrees with the native evidence"]
    return freeze_crew(rows, n, row["freeze"]["members"])


def examine(rows, problems):
    """Every check of a run's lines; problems: where what each finds is put."""
    summary = rows[-1]["summary"]
    problems += freeze_record(rows, summary)
    problems += unreadable(rows)[:3]
    if problems:
        return
    results = []
    problems += guarded(problems, result_lines, rows, summary, results) or []
    problems += guarded(problems, placement, rows) or []
    read = guarded(problems, stream_of, rows)
    if not read:
        return
    records, decisions = read
    full, unfit = guarded(problems, unrolled, records) or (records, [])
    results, astray = guarded(problems, well_placed, results, records) or ([], [])
    problems += unfit + astray
    aided, faulted = bool(summary.get("cheat")), summary["outcome"] == "env_failure"
    tests = [
        (recount_frames, records, decisions),
        (recount_crew, records, decisions, aided),
        (recount_fights, results, decisions),
        (recount_shots, results, records),
        (recount_fates, results, records),
        (recount_space, records, decisions),
        (lives, records),
        (recount_account, records, faulted),
        (recount_verdicts, records),
        (recount_beams, records),
        (recount_ends, records),
        (recount_drone_hits, records),
        (recount_controls, records, decisions),
        (recount_acts, records, full),
        (recount_chains, full),
        (recount_super, full, decisions),
        (recount_actions, results, full),
        (recount_orders, records, full, decisions, aided),
        (recount_doors, records, decisions),
        (recount_repeats, records),
        (recount_hazards, records, decisions, "fire_tile", "fires"),
        (recount_hazards, records, decisions, "breach", "breaches"),
        (recount_intruders, records, decisions),
    ]
    if not aided:
        tests += [
            (recount_hulls, results, records),
            (recount_spent, results, records),
            (recount_state, records, decisions),
        ]
    for test, *args in tests:
        problems += guarded(problems, test, *args) or []


class Totals:
    """What is counted over all runs, for the end."""

    def __init__(self):
        self.runs, self.shots, self.spanned = Counter(), Counter(), Counter()
        # each named, however often there was one
        self.left = Counter(dict.fromkeys(KINDS_ALONE.values(), 0))
        self.fields = Counter(dict.fromkeys((*FIELDS_ALONE.values(), ORDER_ALONE), 0))
        self.crew = Counter(dict.fromkeys((HELD, WALKING, ANEW, AIDED, UNSEEN, BOARDED, BETWEEN, UNKNOWN, WRECK), 0))
        self.supers = Counter(dict.fromkeys((NEW_SUPER, ANEW_SUPER, PULSAR_SUPER), 0))
        self.loose = Counter(
            dict.fromkeys(
                (
                    NO_ROOM,
                    BLOCKED,
                    SECOND,
                    OTHERS,
                    ANSWERED,
                    NO_BLOW,
                    FULL,
                    AGAIN,
                    EVENT,
                    OVERLAP,
                    INTRODUCED,
                    GONE,
                    FINAL_DEATH,
                    AID_HEALTH,
                ),
                0,
            )
        )

    def add(self, path):
        """A run's part; nothing more than what it is where its records cannot be read."""
        rows = lines_of(path)
        summary = rows[-1]["summary"]
        self.runs["fights"] += sum("fight" in row for row in rows)
        self.runs["aided"] += bool(summary.get("cheat"))
        self.runs["faulted"] += summary["outcome"] == "env_failure"
        if unreadable(rows):
            return
        records, decisions = stream_of(rows)
        why, (ends, _), (made, wrong) = no_second_source(records), spans(records), account(records)
        self.left.update(why.values())
        self.fields.update(unheld_fields(records))
        rooms = Counter(how for how, _ in crew_rooms(records, decisions, bool(summary.get("cheat"))))
        self.loose[BLOCKED] += rooms[BLOCKED]
        self.crew.update(rooms)
        self.supers.update(super_shields(unrolled(records)[0], decisions)[1])
        self.loose.update(held_loosely(records, decisions))
        self.loose.update(crew_evidence(records, decisions, bool(summary.get("cheat")))[1])
        self.spanned.update(ends)
        self.shots.update(made)
        self.shots["closed twice or never"] += len(wrong)

    def lines(self):
        shots = self.shots
        yield (
            f"shots: {shots['make']} made = {shots['end']} ended + {shots['dropped']} dropped + {shots['alive']} alive "
            f"at the run's end + {shots['crew laser']} crew lasers + {shots['closed twice or never']} not accounted for"
        )
        for system, name in STARTS.items():
            ends = (f"{n} {by}" for (of, by), n in sorted(self.spanned.items()) if of == system and by != "start")
            yield f"{name}: {self.spanned[system, 'start']} starts; ends: {', '.join(ends) or 'none'}"
        for why, count in sorted(self.left.items()):
            yield f"{count} records at a place with no independent second source: {why}"
        for name, count in sorted(self.fields.items()):
            yield f"{count} records with a part no independent second source shows: {name}"
        yield f"{sum(self.crew.values())} times a member at a decision, its room held: {self.crew[HELD]}; not held:"
        for why, count in sorted(self.crew.items()):
            if why != HELD:
                yield f"{count} times a member's room no independent second source shows: {why}"
        for why, count in sorted(self.supers.items()):
            yield f"{count} times a super shield no independent second source shows: {why}"
        for why, count in sorted(self.loose.items()):
            yield f"{count} times not held as the game's own order has it: {why}"


def main():
    targets = [Path(a) for a in sys.argv[1:]] or [RUNS]
    files = sorted(
        p
        for t in targets
        for p in ([t] if t.is_file() else t.rglob("*.jsonl.gz"))
        if not (p.parent.name == "checks" and (p.parent.parent / "manifest.json").is_file())
    )
    counts, checked, totals = Counter(), [], Totals()
    for path in files:
        state, problems = check(path)
        if state in ("ok", "differs"):
            checked.append(kinds.of_record(path))
            guarded(problems, totals.add, path)
        state = "differs" if problems and state == "ok" else state
        counts[state] += 1
        if state in ("later", "incomplete"):
            print(f"{path}: {NAMES[state]}")
        for problem in problems:
            print(f"{path}: {problem}")
    runs = totals.runs
    print(
        f"{len(files)} runs: {counts['ok']} checked ({runs['fights']} fights; {runs['aided']} under the coverage aid, "
        f"hulls and missiles not counted again; {runs['faulted']} ended by an environment fault; by kind of run: "
        f"{kinds.count(checked) or 'none'}), "
        + ", ".join(f"{counts[state]} {NAMES[state]}" for state in (*FAILING, "earlier"))
    )
    for line in totals.lines():
        print(line)
    return 1 if any(counts[state] for state in FAILING) else 0


if __name__ == "__main__":
    sys.exit(main())
