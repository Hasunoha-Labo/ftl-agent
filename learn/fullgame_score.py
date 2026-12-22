"""Full-run scoring from every claimed seed, with boundary means over arrivals."""

from statistics import mean

from ftlenv import kinds
from ftlenv.game import result_name

from learn.fullgame_value import OUTCOMES, START_VALUE, natural


def is_fault(row):
    return isinstance(row, dict) and (
        "fault" in row
        or "failure" in row
        or row.get("type") == "fault"
        or row.get("event") == "fault"
        or row.get("status") == "fault"
        or row.get("faults", 0) != 0
        or row.get("outcome") == "env_failure"
    )


def require_play_summary(row):
    if kinds.of(None, row).name != kinds.PLAY:
        raise ValueError("full game must be a run of play")


def scorecard(rows, seeds):
    seeds = list(seeds)
    remaining = set(seeds)
    if not remaining or len(remaining) != len(seeds):
        raise ValueError("expected distinct counted seeds")
    arrivals = [[] for _ in range(8)]
    counts = dict.fromkeys(OUTCOMES, 0)
    cap_runs = cap_hits = 0
    for row in rows:
        require_play_summary(row)
        if "record_format" in row:
            natural(row["record_format"])
        seed = natural(row["seed"])
        if seed not in remaining:
            raise ValueError("duplicate or unclaimed seed in scorecard")
        remaining.remove(seed)
        if is_fault(row) or natural(row["faults"]) != 0:
            raise ValueError(f"fault in counted seed {seed}")
        reason = result_name(row)
        if reason not in counts or row["win"] is not (reason == "victory"):
            raise ValueError("invalid full-game outcome")
        counts[reason] += 1
        hits = natural(row["pause_hits"])
        if natural(row["decisions"]) == 0 or hits * 100 > row["decisions"]:
            raise ValueError("impossible pause-hit or decision count")
        cap_runs += int(hits > 0)
        cap_hits += hits
        boundaries = row["sectors"]
        if not 1 <= len(boundaries) <= 8 or (row["win"] and len(boundaries) != 8):
            raise ValueError("missing sector boundaries")
        previous_scrap = previous_beacons = 0
        for sector, boundary in enumerate(boundaries, 1):
            if (
                natural(boundary["sector"]) != sector
                or not 0 < natural(boundary["hull"]) <= 30
                or natural(boundary["ship_value"]) < 2 * boundary["hull"]
                or natural(boundary["scrap_collected"]) < previous_scrap
                or natural(boundary["beacons_visited"]) <= previous_beacons
            ):
                raise ValueError("invalid sector boundary")
            if sector == 1 and (
                boundary["ship_value"] != START_VALUE or boundary["hull"] != 30 or boundary["scrap_collected"] != 0
            ):
                raise ValueError("invalid Kestrel A arrival")
            previous_scrap, previous_beacons = boundary["scrap_collected"], boundary["beacons_visited"]
            arrivals[sector - 1].append(boundary)
    if remaining:
        raise ValueError("missing claimed runs in scorecard")
    total = len(seeds)
    sectors = [
        dict(
            sector=i,
            reached=len(group),
            arrival_rate=len(group) / total,
            **{
                key: mean(r[key] for r in group) if group else None
                for key in ("hull", "ship_value", "scrap_collected", "beacons_visited")
            },
        )
        for i, group in enumerate(arrivals, 1)
    ]
    return {
        "total_runs": total,
        "wins": counts["victory"],
        "win_rate": counts["victory"] / total,
        "faults": 0,
        "outcomes": {reason: {"count": n, "rate": n / total} for reason, n in counts.items()},
        "pause_hits": cap_hits,
        "pause_hit_runs": cap_runs,
        "pause_hit_rate": cap_runs / total,
        "sectors": sectors,
    }
