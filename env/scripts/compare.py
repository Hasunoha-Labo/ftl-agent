"""Paired comparison of two census folders on the seeds they share.
Usage: compare.py A B     Prints mean of (B - A) per metric with a 95% bootstrap interval."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import kinds
from ftlenv.game import result_name

RUNS = Path(__file__).resolve().parents[1] / "runs"
PLAYER = 0  # the number of the player's ship


def jumps_made(rows):
    """The jumps of a run that came to their end: a request done that waits for its flight is one; one asked
    with arrive false is done as the ship departs, and is one where the record has the arrival after it
    (fight record, "arrive", our ship)."""
    jumps, flying = 0, False
    for row in rows:
        for action, result in zip(row.get("actions", []), row.get("results", []), strict=False):
            if result["ok"] and action["type"] in ("jump", "next_sector"):
                flying = action.get("arrive", True) is False
                jumps += not flying
        for event in row.get("events", []):
            if flying and event[0] == "arrive" and event[2] == PLAYER:
                jumps, flying = jumps + 1, False
    return jumps


def load(name):
    out = {}
    for s, kind in kinds.summaries(RUNS / name) or sys.exit(f"compare: {name} has no summary of its runs"):
        if kind is None or kind.name != kinds.PLAY:
            continue  # no run of play, or its first line and its summary say two things
        s["jumps"] = jumps_made(kinds.rows(RUNS / name / f"{s['seed']}.jsonl.gz"))
        out[s["seed"]] = s
    return out


def interval(values, rounds=10000):
    rng = random.Random(0)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def compare(first, second):
    a, b = load(first), load(second)
    seeds = sorted(set(a) & set(b))
    print(f"{first} vs {second}: {len(seeds)} shared seeds")
    if not seeds:
        sys.exit("compare: nothing to compare (runs with a test fixture, branches and replays are not counted)")
    for name in (first, second):
        runs = [(a if name == first else b)[s] for s in seeds]
        outcomes = {}
        for r in runs:
            name_of_result = result_name(r)
            outcomes[name_of_result] = outcomes.get(name_of_result, 0) + 1
        print(f"  {name}: outcomes {outcomes}")
    for metric in ("sector", "jumps", "game_seconds", "scrap"):
        xa, xb = [a[s][metric] for s in seeds], [b[s][metric] for s in seeds]
        diff = [y - x for x, y in zip(xa, xb, strict=True)]
        low, high = interval(diff)
        print(
            f"  {metric:13s} mean A {sum(xa) / len(xa):8.2f}  mean B {sum(xb) / len(xb):8.2f}  "
            f"B-A {sum(diff) / len(diff):+7.2f}  95% [{low:+.2f}, {high:+.2f}]  "
            f"same value in {sum(d == 0 for d in diff)}/{len(diff)} seeds"
        )


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2])
