"""Does a run started under chosen conditions depend on how the conditions were chosen, or on chance?

In container:  python3 /env/scripts/startcheck.py NAME --seed 7 --difficulty hard --advanced on [--cheat]

One seed is played three times on the main backend and the runs are compared at every decision
(raw state and actions, the comparison of the behaviour gate):
  buttons   difficulty and Advanced Edition picked in the hangar with the game's own buttons
  again     the same once more, in a fresh process: must be identical
  settings  the game finds the choice in its own settings file at start-up, which is where it
            keeps what a player picked last time, so no button is pressed: must be identical too
For each run the number of hangar buttons pressed is printed (the game process reports it).
The three recordings are kept in /env/runs/NAME/. Exit code 1 if anything differs.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/env")
sys.path.insert(0, "/env/scripts")
sys.path.insert(0, "/env/vanilla")
from census import DIFFICULTY
from ftlenv import env as E
from ftlenv import seeds
from ftlenv.bots.simple import SimpleBot
from ftlenv.game import result_name
from ftlenv.runner import play
from gate import SKIP, decisions, first_difference
from vgame import VanillaEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY), default="hard")
    parser.add_argument("--advanced", choices=("on", "off"), default="on")
    parser.add_argument("--cheat", action="store_true")
    parser.add_argument("--enemy-interval", type=float)
    parser.add_argument("--display", type=int, default=74)
    args = parser.parse_args()
    problem = seeds.refuse_unless_looking([args.seed])
    if problem:
        sys.exit(f"startcheck: {problem}")
    out = Path("/env/runs") / args.name
    if out.exists():
        sys.exit(f"run name {args.name!r} is taken")
    out.mkdir(parents=True)
    difficulty, advanced = DIFFICULTY[args.difficulty], args.advanced == "on"
    boost = {} if args.enemy_interval is None else {"enemy_interval": args.enemy_interval}
    asked = {"difficulty": difficulty, "advanced": advanced}
    ways = {
        "buttons": asked,
        "again": asked,
        "settings": {"settings": {"difficulty": difficulty, "dlcEnabled": int(advanced)}, **asked},
    }
    runs, failures = {}, []
    for way, options in ways.items():
        environment = VanillaEnv(f"{args.name}-{way}", args.display, mode=E.FAST, boost=boost, **options)
        try:
            path = out / f"{way}-{args.seed}.jsonl.gz"
            summary = play(environment, SimpleBot(), args.seed, log_path=path, cheat=args.cheat)
            runs[way] = decisions(path, SKIP)
            first = runs[way][0]["raw"]
            print(
                f"{way}: {environment.started['result']['hangar_presses']} buttons pressed;"
                f" {result_name(summary)}, {len(runs[way])} decisions, sector {summary.get('sector')};"
                f" first state: difficulty {first['difficulty']}, Advanced Edition {first['advanced_edition']},"
                f" scrap {first['player']['scrap']}"
            )
            if (first["difficulty"], first["advanced_edition"]) != (difficulty, advanced):
                failures.append(f"{way}: the run did not start under the conditions asked for")
            if summary["outcome"] == "env_failure":
                failures.append(f"{way}: environment fault {summary.get('failure')}: {summary.get('detail')}")
        finally:
            environment.close()
    for way in ("again", "settings"):
        difference = first_difference(runs["buttons"], runs[way])
        print(
            f"buttons against {way}:",
            "identical at every decision" if difference is None else f"DIFFERS at {difference}",
        )
        if difference:
            failures.append(f"buttons against {way}: {difference}")
    for failure in failures:
        print("FAIL", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
