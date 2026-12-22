"""Summarise census folders.  Usage: report.py NAME [NAME ...]   (paths relative to env/runs)
Runs of play are counted and no others (ftlenv/kinds.py): a run a check wrote something into the game for,
a branch or a replay of a recorded run, and a run whose first line and summary say two things are said apart."""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlenv import kinds
from ftlenv.game import result_name
from runs import CALLED, TABLES, parted_line

RUNS = Path(__file__).resolve().parents[1] / "runs"


def rate(frames, wall):
    """Game time against wall time. Runs in which no frame passed have none."""
    return f"{frames / 60 / wall:.1f}x real time" if frames and wall else "no rate"


def report(name):
    told = kinds.summaries(RUNS / name)
    if told is None:
        sys.exit(f"report: {name} has no summary of its runs")
    for kind in (None, *kinds.KINDS):
        found = [(line, of) for line, of in told if (of.name if of else None) == kind and kind != kinds.PLAY]
        if found:
            called = CALLED[TABLES[kind] if kind else "disagree"].lower()
            first = found[0][1].mark if kind == kinds.FIXTURE else f"of {found[0][1].mark['parent']}" if kind else ""
            print(f"== {name}: {len(found)} runs {called}, not counted: {first}")
            if kind:
                print("   outcomes:", dict(collections.Counter(result_name(line) for line, _ in found)))
            parted = parted_line([line for line, _ in found]) if kind in kinds.BRANCHES else None
            if parted:
                print(f"   {parted}")
    rows = [line for line, of in told if of and of.name == kinds.PLAY]
    if not rows:
        return
    n = len(rows)
    outcomes = collections.Counter(result_name(r) for r in rows)
    ended = [r for r in rows if r["outcome"] in ("victory", "defeat")]
    frames = sum(r["frames"] for r in rows)
    step_wall, wall = sum(r["step_wall"] for r in rows), sum(r["wall"] for r in rows)
    cf, cw = sum(r["combat_frames"] for r in rows), sum(r["combat_wall"] for r in rows)
    print(f"== {name}: {n} runs, mode {rows[0]['mode']}, bot {rows[0]['bot']}")
    print("   outcomes:", dict(outcomes))
    print(
        f"   reached a game ending without environment failure: {len(ended)}/{n};"
        f" environment failures: {outcomes.get('env_failure', 0)}, stalled: {outcomes.get('stalled', 0)}"
    )
    for r in rows:
        if r["outcome"] in ("env_failure", "stalled"):
            print(
                f"     seed {r['seed']}: {r.get('failure', r['outcome'])} sector {r.get('sector')} at"
                f" {r.get('where')}: {str(r.get('detail'))[-160:]!r}"
            )
    sectors = collections.Counter(r.get("sector") for r in rows)
    print("   sector reached:", dict(sorted((k, v) for k, v in sectors.items() if k is not None)))
    if ended:
        print(
            f"   wins among finished runs: {outcomes['victory']}/{len(ended)} ({outcomes['victory'] / len(ended):.1%})"
        )

        def mean(key, rows=ended):
            return sum(r[key] for r in rows) / len(rows)

        print(
            f"   finished runs: mean sector {mean('sector'):.2f}, mean beacons in last sector {mean('beacons'):.1f},"
            f" mean game time {mean('game_seconds'):.0f} s, mean decisions {mean('decisions'):.0f}"
        )
    print(
        f"   game time {frames / 60:.0f} s; per instance: {rate(frames, step_wall)} while stepping,"
        f" {rate(frames, wall)} over whole runs (launch, menus, observation included),"
        f" {rate(cf, cw)} during combat ({cf / 60:.0f} game s of combat)"
    )


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        report(folder)
