"""Replays and branches (scripts/replay.py) held against their parents' records, and against each other.
Reads records only, starts no game. On the Mac:

    just branchcheck same RUN           every record of RUN against its parent's, line for line
    just branchcheck twice RUN OTHER    the same branches played twice, line for line
    just branchcheck differs RUN        where each branch of RUN parts from its parent, and where its
                                        random stream is the parent's again (parting.py)

Before anything is compared each record is held to what it says it is (checked): the current format, whole, a
replay or a branch on its first line and in its summary alike, every wall clock's number a number where it
stands, the mark that of this file and of the parent it names as that stands today (seed, the digests of what
is replayed and of the whole parent, the number planned and the key of a branch that mixes), the position
reached, and of a branch that mixes every reset (ftlenv/resets.py). What fails there is REFUSED, and counted with
those that differ.

"Line for line": every line of the two records, in order, with the order of the keys, the wall clock's
numbers aside (gate.EXCLUDED; of the summary's "reached" the wall seconds, its own and those on its curve) and
the path a picture was saved at (that one was is compared). Against the parent (`same`) also without what
says that it is a replay or a branch: "fixture" on the first line and in the summary, and the summary's
"reached" and "resets". Exit code 1 when one differs, is refused, is missing, or ended in an environment fault.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlenv import events, kinds, resets
from ftlenv.game import result_name
from gate import TAKEN, differences, is_clock, line_kind, misplaced
from parting import MASK, NEAR, A, apart, parted, steps, without_rng
from replay import Parent, Refused, difference, digest, held, number, unmarked

__all__ = ["MASK", "NEAR", "A", "apart", "first_difference", "same", "steps", "unclocked", "unmarked"]
ENV = Path(__file__).resolve().parents[1]


class NotHeld(Exception):
    """A record that is not what it says it is, or says it wrongly. Nothing is compared with it."""


def unclocked(row):
    """A line with TAKEN for the wall seconds of how a position was reached (the summary's "reached":
    Course.told), where they are numbers. Everything else of the line stays, what is beside them too."""
    summary = row.get("summary")
    reached = summary.get("reached") if isinstance(summary, dict) else None
    wall = reached.get("wall") if isinstance(reached, dict) else None
    if not isinstance(wall, dict):
        return row
    kept = {**wall}
    if is_clock(kept.get("seconds")):
        kept["seconds"] = TAKEN
    if isinstance(kept.get("curve"), list):
        kept["curve"] = [
            [*entry[:2], TAKEN] if isinstance(entry, list) and len(entry) == 3 and is_clock(entry[2]) else entry
            for entry in kept["curve"]
        ]
    return {**row, "summary": {**summary, "reached": {**reached, "wall": kept}}}


def first_difference(rows, others, stripped=lambda row: row):
    """Where two records part, in words, or None."""
    for index, (row, other) in enumerate(zip(rows, others, strict=False)):
        found = difference(stripped(row), stripped(other))
        if found:
            return f"line {index + 1} {line_kind(row)}: {found}"
    return None if len(rows) == len(others) else f"{len(rows)} lines against {len(others)}"


def records(name):
    return sorted((ENV / "runs" / name).glob("*.jsonl.gz"), key=lambda path: int(path.name.split(".")[0]))


def whole(path):
    """-> (lines, summary, Kind) of a replay's or a branch's record. NotHeld: one that is not read whole."""
    try:
        rows = list(kinds.rows(path, take=(kinds.REPLAY, *kinds.BRANCHES)))
        kind = kinds.of_record(path)
    except (kinds.NotTaken, kinds.Disagrees, OSError, EOFError, ValueError) as error:
        raise NotHeld(str(error)) from error
    if not rows or not isinstance(rows[-1], dict) or not isinstance(rows[-1].get("summary"), dict):
        raise NotHeld("cut short (no summary line)")
    summary = rows[-1]["summary"]
    if events.format_of(rows) != "current" or summary.get("record_format") != events.FORMAT:
        raise NotHeld(f"the record is {events.format_of(rows)} (format {events.FORMAT} is read)")
    if [row["n"] for row in rows if "raw" in row] != list(range(summary["decisions"])):
        raise NotHeld(f"its decisions are not numbered 0 to {summary['decisions'] - 1}")
    for index, row in enumerate(rows):
        wrong = misplaced(row)
        if wrong:
            raise NotHeld(f"line {index + 1}: {wrong}")
    return rows, summary, kind


def way_of(summary):
    """The summary's "reached", held to be of the form Course.told gives it."""
    reached = summary.get("reached")
    if not isinstance(reached, dict) or set(reached) != {"n", "game_seconds", "wall"}:
        raise NotHeld(f"its summary does not say how the position was reached: {reached!r:.100}")
    wall = reached["wall"]
    if not isinstance(wall, dict) or set(wall) != {"seconds", "curve"} or not isinstance(wall["curve"], list):
        raise NotHeld(f"reached.wall is {wall!r:.100}")
    for clock in [wall["seconds"], *(entry[2] if len(entry) == 3 else None for entry in wall["curve"])]:
        if not is_clock(clock):
            raise NotHeld(f"reached.wall has {clock!r:.60}, not a number of seconds")
    return reached


def read(path):
    """checked, where a record that has not the fields it is read by is not held either."""
    try:
        return checked(path)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        raise NotHeld(f"not the record of a run ({error!r})") from error


def checked(path):
    """-> (lines, summary, mark, the parent's lines) of a record and of the parent it names, both held to be
    what they say. A run that ended in an environment fault is said to be one, whatever is behind it."""
    rows, summary, kind = whole(path)
    mark = kind.mark
    if summary["outcome"] == "env_failure":
        raise NotHeld(f"environment fault: {summary.get('failure')}: {str(summary.get('detail'))[-300:]}")
    missing = {"parent", "seed", "salt", "at", "kind", "digest", "whole", "bot"} - set(mark)
    if missing:
        raise NotHeld(f"its mark has no {', '.join(sorted(missing))}")
    seed, at = mark["seed"], mark["at"]
    if not seed == summary["seed"] == int(path.name.split(".")[0]):
        raise NotHeld(f"the file is {path.name}, its mark says seed {seed}, its summary {summary['seed']}")
    try:
        parent = Parent(ENV / mark["parent"] / f"{seed}.jsonl.gz")
    except Refused as error:
        raise NotHeld(f"its parent: {error}") from error
    last = len(parent.places)
    if not (at == last if kind.name == kinds.REPLAY else type(at) is int and 0 <= at < last):
        raise NotHeld(f"its mark names decision {at!r}, its parent has 0 to {last - 1}")
    if mark["whole"] != parent.whole() or mark["digest"] != digest(parent.before(at)):
        raise NotHeld("its parent's record is not the one its mark was made of")
    if kind.name != kinds.REPLAY:
        own = kind.name in kinds.NULLS
        planned = parent.decision(at)["raw"]["rng"] if own else number(seed, mark["salt"], at, mark["index"])
        if mark.get("number") != planned:
            raise NotHeld(f"its mark names {mark.get('number')!r}, planned is {planned!r}")
        key = None
        if kind.name in kinds.MIXING:
            key = resets.IDENTITY if own else resets.key_of(planned)
            wrong = resets.fault(summary, key)
            if wrong:
                raise NotHeld(wrong)
        if mark.get("mix") != key:
            raise NotHeld(f"its mark names the key {mark.get('mix')!r}, planned is {key!r}")
    n = way_of(summary)["n"]
    if n != (last - 1 if kind.name == kinds.REPLAY else at):
        raise NotHeld(f"it reached decision {n}, its mark names {at}")
    return rows, summary, mark, parent.rows


def same(args):
    bad = 0
    for path in records(args.run):
        seed = path.name.split(".")[0]
        try:
            rows, summary, mark, parent = read(path)
        except NotHeld as error:
            bad += 1
            print(f"{seed}: REFUSED: {error}")
            continue
        found = first_difference(rows, parent, unmarked)
        bad += found is not None
        told = "the parent line for line" if found is None else f"DIFFERS: {found}"
        print(f"{seed}: {mark['kind']} at {mark['at']} (reached {summary['reached']['n']}), {len(rows)} lines: {told}")
    return bad, len(records(args.run))


def twice(args):
    bad = 0
    names = [path.name for path in records(args.run)]
    if names != [path.name for path in records(args.other)]:
        raise SystemExit("branchcheck: the two runs do not hold the same seeds")
    for name in names:
        seed = name.split(".")[0]
        try:
            (a, _, mark, _), (b, *_) = (read(ENV / "runs" / run / name) for run in (args.run, args.other))
        except NotHeld as error:
            bad += 1
            print(f"{seed}: REFUSED: {error}")
            continue
        found = first_difference(a, b, unclocked)
        bad += found is not None
        told = "identical" if found is None else f"DIFFERS: {found}"
        print(f"{seed}: {mark['kind']} at {mark['at']}, number {mark.get('number')}: {told}")
    return bad, len(names)


def where(raw):
    """What the game shows at a decision, in a word."""
    enemy = raw.get("enemy")
    if raw["jumping"]:
        return "jumping"
    if raw.get("event"):
        return "dialog" + (", enemy" if enemy and enemy["hostile"] and not enemy["destroyed"] else "")
    if raw["map"].get("open"):
        return "map"
    if raw["windows"]:
        return f"window {raw['windows']}"
    return "fight" if enemy and enemy["hostile"] and not enemy["destroyed"] else "quiet"


def differs(args):
    bad, shown, fields_seen = 0, Counter(), Counter()
    for path in records(args.run):
        name = path.name.split(".")[0]
        try:
            rows, summary, mark, parent = read(path)
        except NotHeld as error:
            bad += 1
            print(f"{name}: REFUSED: {error}")
            continue
        n = mark["at"]
        if mark["kind"] == kinds.REPLAY:
            raise SystemExit(f"branchcheck: {path} is a replay: it has no position it parts at")
        mine, theirs = ({r["n"]: r for r in x if "raw" in r} for x in (rows, parent))
        found = parted(rows, parent, n, lambda row: held(unmarked(row)))
        first, stream = found["first"], found["stream"]
        shown["never" if found["never"] else "differs"] += 1
        at = where(theirs[n]["raw"])
        told = "never differs" if found["never"] else f"differs at {found['differed']}"
        print(f"{name}: {mark['kind']} at {n} ({at}): {told}; first different", end=" ")
        print(", ".join(f"{what.replace('_', ' ')} {i}" for what, i in first.items()))
        if first["state"] is not None:
            i = first["state"]
            places = differences(without_rng(mine[i]["raw"]), without_rng(theirs[i]["raw"]))
            fields_seen.update({place.split("[")[0] for place in places})
            seconds = mine[i]["raw"]["sim_time"] - mine[n]["raw"]["sim_time"]
            print(f"   {seconds:.1f} game s on; {len(places)} fields, e.g. {places[:4]}")
        if stream["first"] is None:
            print(f"   on the parent's stream at none of its {stream['later']} later decisions")
        else:
            print(
                f"   on the parent's stream at {stream['on_parents']} of its {stream['later']} later decisions, "
                f"first {stream['first']} ({where(mine[stream['first']]['raw'])}, {stream['draws']:+d} draws from "
                "a state the parent had at a decision)"
            )
        if found["again"] is not None:
            print(f"   the whole state is the parent's again at decision {found['again']}")
        elif found["judged"] and found["judged"]["not_judged"]:
            judged = found["judged"]
            print(
                f"   whether the whole state is the parent's again: not judged at {judged['not_judged']} of "
                f"{judged['pauses']} later pauses, at {judged['judged']} it is not"
            )
        ends = [
            f"{result_name(s)} sector {s.get('sector')} after {s['decisions']}"
            for s in (summary, parent[-1]["summary"])
        ]
        print(f"   ended {ends[0]}; the parent {ends[1]}")
    print(f"== {dict(shown)}; what the first difference is in: {fields_seen.most_common(12)}")
    return bad, len(records(args.run))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    for name, does in (("same", same), ("twice", twice), ("differs", differs)):
        command = sub.add_parser(name)
        command.add_argument("run")
        if does is twice:
            command.add_argument("other")
        command.set_defaults(does=does)
    args = parser.parse_args()
    bad, count = args.does(args)
    if not count:
        raise SystemExit(f"branchcheck: no record in {args.run}")
    print(f"branchcheck: {count} records, {bad} {'refused' if args.does is differs else 'differ or refused'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
