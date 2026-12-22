"""Where a branch parted from its parent, and whether it came back onto the parent's random stream. Arithmetic
over two records already read: opens no file. Census writes the answer into the branch's summary line
("parted"), so that whoever reads the folder counts a branch that never differed as no second sample.

The random stream. The game's generator is s -> s * A + 1 on 64 bits, one cycle through all of them, so any two
states are some number of steps apart, and the number can be worked out. Two states within NEAR steps of each
other are on one stretch of the stream: the game set its state from the same value in both runs since (a ship's
seed, a sector's seed, ...) and drew on from there. Two unrelated states are that near with a chance of about 1
in 10^12.
"""

from bisect import bisect_left
from itertools import zip_longest

A, MASK = 0x5851F42D4C957F2D, (1 << 64) - 1
NEAR = 10_000_000


def steps(start, end):
    """How many draws lead from one state of the generator to another (0 to 2^64-1)."""
    factor, plus, bit, count = A, 1, 1, 0
    while start != end:
        if (start & bit) != (end & bit):
            start = (start * factor + plus) & MASK
            count |= bit
        plus = ((factor + 1) * plus) & MASK
        factor = (factor * factor) & MASK
        bit = (bit << 1) & MASK
    return count


def apart(start, end):
    """The same, signed: behind is negative."""
    found = steps(start, end)
    return found - (1 << 64) if found >> 63 else found


def without_rng(raw):
    return {key: value for key, value in raw.items() if key != "rng"}


def nearest(places, place):
    """Of these places on the cycle (sorted), the one nearest to `place`, as draws from it (signed)."""
    index = bisect_left(places, place)
    around = [places[index % len(places)], places[index - 1]]
    found = [(place - other + (1 << 63)) % (1 << 64) - (1 << 63) for other in around]
    return min(found, key=abs)


def pauses(decisions):
    """{frame: the first decision's line of the pause there}: no frame passes between the requests of a pause. A
    line's own "frame" is the one after its decision, which is the one the next is taken at."""
    out, frame = {}, 0
    for n in sorted(decisions):
        out.setdefault(frame, decisions[n])
        frame = decisions[n]["frame"]
    return out


def came_back(mine, theirs, at, state):
    """parted's "again" and "judged" of the one-request loop. state: the first decision whose state differs."""
    if state is None:
        return None, {"pauses": 0, "judged": 0, "not_judged": 0}
    parents = {frame: row for frame, row in pauses(theirs).items() if row["n"] >= at}
    later = {frame: row for frame, row in pauses(mine).items() if row["n"] > state}
    both = [(row, parents[frame]) for frame, row in later.items() if frame in parents]
    held = [(row, other) for row, other in both if row["raw"]["tick"] == other["raw"]["tick"]]
    again = next((row["n"] for row, other in held if row["raw"] == other["raw"]), None)
    return again, {"pauses": len(later), "judged": len(held), "not_judged": len(later) - len(held)}


def parted(rows, parent, at, held):
    """rows, parent: the branch's record and its parent's, whole; at: the decision it parts at; held: a line
    as it is compared (replay.py). ->
    first     of the decisions from the position on, the first whose random state, state (without it), digest of
              what the bot was given, and requests differ from the parent's at that decision (None: none does)
    differed  the first decision of which something differs: its line, or a line after it (fight record, fight)
              before the next one's; for the summary alone the last decision. The random state aside, by itself
              it is nothing that came about. None: nothing does, to the summary
    never     differed is None: the branch is its parent's run over again, no second sample. None where it ended in
              an environment fault before anything differed: what it would have become nobody knows
    fault     None; of a branch that ended in an environment fault the last decision whose line it has (None: not
              one). It is compared up to that line: what closes a run that failed is in no parent
    stream    of the later decisions, at how many the random state is within NEAR draws of one the parent had at
              a decision from the position on, and the first of them with the draws it is away
    again     the first decision after the state differed at which the whole state is the parent's. None says only
              that it was not found: the state holds the loop counter (raw.tick), so a branch whose requests took
              another number of loops is never found to be back
    judged    of the one-request loop alone (None of the other): how many pauses begin after the state differed, at
              how many of them `again` could be judged ("judged"), and at how many it could not. A pause there holds
              any number of requests, so a decision's number names no moment of the two runs: pauses are held to each
              other by their first request, where both runs have one at the same frame after the same number of
              loops (raw.tick, which every input moves). "again" None says of the others nothing"""
    mine, theirs = ({row["n"]: row for row in some if "raw" in row} for some in (rows, parent))
    both = sorted(n for n in set(mine) & set(theirs) if n >= at)
    differs = {
        "random_state": lambda n: mine[n]["raw"]["rng"] != theirs[n]["raw"]["rng"],
        "state": lambda n: without_rng(mine[n]["raw"]) != without_rng(theirs[n]["raw"]),
        "given": lambda n: mine[n]["seen"] != theirs[n]["seen"],
        "asked": lambda n: mine[n]["actions"] != theirs[n]["actions"],
    }
    first = {what: next((n for n in both if test(n)), None) for what, test in differs.items()}
    end = next((i for i, row in enumerate(rows) if row.get("n") == at and "raw" in row), len(rows))
    begin = next(i for i, row in enumerate(parent) if row.get("n") == at and "raw" in row)
    failed = rows[-1].get("summary", {}).get("outcome") == "env_failure"
    last = max((i for i, row in enumerate(rows) if "raw" in row), default=0)
    ours, others = rows[end:], parent[begin:]
    if failed:
        ours = rows[end : last + 1]
        others = others[: len(ours)]

    def told(row):
        return repr(held({**row, "raw": without_rng(row["raw"])} if "raw" in row else row))

    differed, here = None, at
    for row, other in zip_longest(ours, others):
        if row is not None and "raw" in row:
            here = row["n"]
        if row is None or other is None or told(row) != told(other):
            differed = here
            break
    places = sorted({steps(0, int(row["raw"]["rng"], 16)) for n, row in theirs.items() if n >= at})
    near = []
    for n in sorted(mine):
        if n > at:
            draws = nearest(places, steps(0, int(mine[n]["raw"]["rng"], 16)))
            if abs(draws) < NEAR:
                near.append((n, draws))
    again = judged = None
    if parent[-1]["summary"].get("loop"):
        again, judged = came_back(mine, theirs, at, first["state"])
    elif first["state"] is not None:
        again = next((n for n in both if n > first["state"] and mine[n]["raw"] == theirs[n]["raw"]), None)
    stream = {
        "later": sum(1 for n in mine if n > at),
        "on_parents": len(near),
        "first": near[0][0] if near else None,
        "draws": near[0][1] if near else None,
    }
    never = None if failed and differed is None else differed is None
    fault = {"last": max(mine, default=None)} if failed else None
    return {
        "at": at,
        "first": first,
        "differed": differed,
        "never": never,
        "fault": fault,
        "again": again,
        "judged": judged,
        "stream": stream,
    }
