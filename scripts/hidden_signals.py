"""Which hidden values help predict how a recorded run went on? Reads run records; runs no game.

Usage: hidden_signals.py FOLDER [FOLDER ...] [--runs DIR] [--events FILE] [--json FILE]
       (folders are names under env/runs; a bot and seed met again in a later folder is left out)

For each bundle of hidden values (LEARNING.md 2a) and each target, two tests (learn/informative.py):
`residual`, whether the bundle is related to what the visible summary leaves unexplained, and
`prediction`, whether adding it predicts the target better on unseen seeds, next to the same for a
shuffled copy of the bundle (the control).

Fixed before any record was read, so that the reading cannot bend them:
- records: Hard, Advanced Edition, a bot that saw only the observation, a game that reached an ending
  (and, added 2026-12-01 after the first run, no fixture mark: the five folders of that run hold no marked record);
- samples, targets and bundles: as learn/signals.py defines them;
- the numbers below (folds, trees, permutations, resamples, the sample cap, the seed);
- the verdict (learn/informative.py, verdict): `seen` when the visible summary already predicts 80%
  of the bundle (it is then not hidden and the tests are not read); `control` when the shuffled copy
  passes too (the gain is then not believed); else `both`, `one` or `none` by how many of the two
  tests give p < 0.05 (and, added 2026-12-01 after the first run, `no verdict` when a number the
  verdict reads is not a finite number: it is a fault, counted and named below the table).
No correction is made for the number of bundles and targets tested: with a dozen rows, one `one` by
chance is expected. The records come from weak bots that lose every run, so the verdict speaks about
the first sectors of such runs and about nothing later."""

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "env")]

from ftlenv.visible import VERSION, ObservationError, mask  # noqa: E402 - after the path is set

from learn import informative, records, signals  # noqa: E402 - after the path is set

FOLDS = 5
TREES = 100
PERMUTATIONS = 500
RESAMPLES = 5000
CAP = 2000  # samples per test: the kernel matrices grow with its square
SEED = 0
BUNDLES = {"map": signals.MAP_BUNDLES, "fight": signals.ENEMY_BUNDLES}


def gather(chosen, table):
    """-> ({kind: list of (seed, sample)}, faults, mask versions, skipped counts)."""
    samples, faults, versions = collections.defaultdict(list), 0, collections.Counter()
    skipped = collections.Counter()
    for path, summary in chosen:
        versions[summary.get("mask_version")] += 1
        picked, refused = signals.episode_samples(
            records.decisions(path), summary["outcome"], table, mask, ObservationError, skipped=skipped
        )
        faults += refused
        for sample in picked:
            samples[sample["kind"]].append((summary["seed"], sample))
    return samples, faults, versions, skipped


def thin(rows, cap):
    """At most `cap` rows, evenly spaced, order kept."""
    if len(rows) <= cap:
        return rows
    return [rows[i] for i in np.linspace(0, len(rows) - 1, cap).round().astype(int)]


def matrix(dicts):
    names = sorted(dicts[0])
    return np.array([[row[name] for name in names] for row in dicts], dtype=float), names


def test_kind(rows, bundles):
    rows = thin(rows, CAP)
    groups = np.array([seed for seed, _ in rows])
    visible, _ = matrix([sample["visible"] for _, sample in rows])
    out = []
    for target in signals.TARGETS:
        values = np.array([sample["targets"][target] for _, sample in rows])
        for bundle in bundles:
            hidden, _ = matrix([sample["hidden"][bundle] for _, sample in rows])
            residual = informative.residual_test(
                visible, values, hidden, groups, folds=FOLDS, trees=TREES, permutations=PERMUTATIONS, seed=SEED
            )
            prediction = informative.prediction_test(
                visible, values, hidden, groups, folds=FOLDS, trees=TREES, resamples=RESAMPLES, seed=SEED
            )
            out.append(
                {
                    "target": target,
                    "bundle": bundle,
                    "samples": len(rows),
                    "residual": residual,
                    "prediction": prediction,
                    "verdict": informative.verdict(residual, prediction),
                }
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--runs", type=Path, default=ROOT / "env" / "runs")
    parser.add_argument("--events", type=Path, default=ROOT / "data" / "events.json")
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args()

    table = signals.beacon_table(json.loads(args.events.read_text())["events"])
    chosen, left_out = records.select(args.runs, args.folders)
    samples, faults, versions, skipped = gather(chosen, table)
    seeds = {summary["seed"] for _, summary in chosen}
    bots = collections.Counter(summary["bot"] for _, summary in chosen)
    print(f"records taken: {len(chosen)} runs on {len(seeds)} seeds; bots {dict(bots)}")
    print(f"left out: {dict(left_out)}")
    print(f"mask read with: version {VERSION}; the runs were played under: {dict(versions)}")
    print(f"samples whose raw state the mask refused (dropped, a fault): {faults}")
    print(f"samples skipped ({signals.BETWEEN_SECTORS}, not a fault): {skipped[signals.BETWEEN_SECTORS]}")
    unlisted = sum(s["hidden"]["map_sector"]["unlisted"] for _, s in samples["map"])
    print(f"beacons whose event the table does not list, over all map samples: {unlisted:.0f}")
    results = {}
    for kind, bundles in BUNDLES.items():
        rows = samples[kind]
        print(f"\n== {kind}: {len(rows)} samples on {len({seed for seed, _ in rows})} seeds")
        if len({seed for seed, _ in rows}) < 2 * FOLDS:
            print("   too few seeds to test")
            continue
        results[kind] = test_kind(rows, bundles)
        print("   target       bundle        explained  seen   residual p  reduction  p       control  p       verdict")
        for r in results[kind]:
            p = r["prediction"]
            print(
                f"   {r['target']:<12} {r['bundle']:<13} {p['explained']:>8.1%}  {r['residual']['predictable']:>5.0%}"
                f"  {r['residual']['p']:>10.3f}"
                f"  {p['reduction']:>8.1%}  {p['p']:<6.3f}  {p['control_reduction']:>6.1%}  {p['control_p']:<6.3f}"
                f"  {r['verdict']}"
            )
        ungiven = [r for r in results[kind] if r["verdict"] == informative.NO_VERDICT]
        print(f"   verdicts not given, a number read for them not being finite (a fault): {len(ungiven)}")
        for r in ungiven:
            names = ", ".join(informative.unread(r["residual"], r["prediction"]))
            print(f"      {r['target']} / {r['bundle']}: {names}")
    if args.json:
        fixed = {
            "folds": FOLDS,
            "trees": TREES,
            "permutations": PERMUTATIONS,
            "resamples": RESAMPLES,
            "cap": CAP,
            "alpha": informative.ALPHA,
            "seen": informative.SEEN,
            "seed": SEED,
        }
        taken = {"runs": len(chosen), "seeds": len(seeds), "bots": dict(bots), "left_out": dict(left_out)}
        args.json.write_text(json.dumps({"fixed": fixed, "records": taken, "results": results}, indent=1))


if __name__ == "__main__":
    main()
