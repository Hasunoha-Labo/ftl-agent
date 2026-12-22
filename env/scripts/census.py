"""Play many seeds in parallel and write one summary line per run.

In container:  python3 /env/scripts/census.py NAME --seeds 1-100 --workers 8 [--mode fast|watch|vanilla]
Results: /env/runs/NAME/summary.jsonl, one trajectory per seed, a screenshot for runs that broke.

Before anything starts or any folder is made, the seeds are held against the allocation
(ftlenv/seeds.py), counting the number each run really starts from: seed + salt. Outside the looking
seeds a run needs its criterion stated (--question, --decides, --direction, --stop) and a committed
code version; the criterion goes into the run's manifest at launch. A confirmation or milestone block
serves one claim: one criterion, under however many run names. A run resumes only under the code it
started with; one command at a time may use a display, and one a run name (ftlenv/game.py). The game files, the
bridge and its Lua are copied once at launch and every game of the census starts from that copy: an
edit or a rebuild during a census cannot reach it.

With --parent the runs are replays of recorded runs, or branches of them (scripts/replay.py): the start
conditions and the bot are the parent's.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path
from queue import Empty

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlenv import env as E
from ftlenv import kinds, seeds
from ftlenv.bots import BOTS, made
from ftlenv.bots import options as bot_options
from ftlenv.bots.simple import SimpleBot
from ftlenv.game import LaunchFailed, hold_display, hold_run, own_line, result_name
from ftlenv.runner import FRAMES_A_MINUTE, ONE_REQUEST_LIMITS, PLAY_LIMITS, frames_of, limits, play
from replay import Refused, plan
from vgame import BRIDGE, LUA, RUNTIME, VanillaEnv, freeze

ENV = Path(__file__).resolve().parents[1]  # /env in the container
MODES = {"fast": E.FAST, "watch": E.WATCH, "vanilla": E.VANILLA, "realclock": E.REALCLOCK}
RUNS = ENV / "runs"


def dead_start(summary):
    """Did the game process fail to come up at all (LaunchFailed: no display, no process, no
    connection)? Only then may the seed go back to the queue. Everything after the connection (the
    timing mode, the start, the settings, the first reading, the way back to the menu) is the run's
    own environment fault, counted like any other and never re-run."""
    return summary["outcome"] == "env_failure" and summary.get("failure") == LaunchFailed.__name__


def note_parting(followed, seed, path, summary):
    """What a branch's line in the folder's summary says of where it parted from its parent (parting.py),
    read from the two records after the run ended, in an environment fault or not: "parted". What keeps it from
    being read is said there."""
    try:
        found = followed.parted(seed, path)
    except Exception as error:  # noqa: BLE001 - the run is over and recorded; only what is said of it is at stake
        summary["parted_fault"] = repr(error)
        return
    if found is not None:
        summary["parted"] = found


def worker(index, name, mode, queue, results, options, salt, files, display):
    out = RUNS / name
    followed = options.pop("plan", None)  # the recorded runs these follow (replay.Plan)
    start = options.pop("start")
    bot = {name: options.pop(name) for name in ("bot", "bot_options") if name in options}
    # mode "vanilla" = the game's own clock, frame cap, drawing and sound: only the bridge is added
    environment = VanillaEnv(
        f"{name}-w{index}",
        display + index,
        mode=MODES[mode],
        mute=mode not in ("vanilla", "realclock"),
        rng_salt=salt,
        files=files,
        **start,
    )
    failed_starts = 0
    try:
        while True:
            seed = queue.get()
            if seed is None:
                break
            if followed:
                environment.fixture = followed.fixture(seed)
            summary = play(
                environment,
                made(bot),
                seed,
                log_path=out / f"{seed}.jsonl.gz",
                evidence=out / f"{seed}.png",
                **({"course": followed.course(seed)} if followed else {}),
                **options,
            )
            if followed:
                note_parting(followed, seed, out / f"{seed}.jsonl.gz", summary)
            summary["worker"] = index
            # A worker whose game cannot even start must not burn through the queue: give the
            # seed back and stop. (2026-11-29: one stale display lock failed 53 seeds in 28 s.)
            # The seed goes back through the parent (collect), which puts it in the queue ahead
            # of the end marks.
            failed_starts = failed_starts + 1 if dead_start(summary) else 0
            if failed_starts >= 3:
                results.put({"gave_back": seed, "worker": index})
                print(
                    f"worker {index} stops: the game failed to start 3 times in a row "
                    f"({summary.get('failure')}: {own_line(summary.get('detail'))[-200:]})",
                    file=sys.stderr,
                    flush=True,
                )
                break
            results.put(summary)
    finally:
        environment.close()


def collect(count, queue, results, workers, file, patience=30):
    """Write the summary lines of `count` seeds as the workers send them. A seed a worker gave back
    goes into the queue again for the others; the end marks go in once every seed has its line.
    With no worker left, the census stops saying how many seeds have none (a resume plays them)."""
    done, started = 0, time.monotonic()
    while done < count:
        try:
            summary = results.get(timeout=patience)
        except Empty:  # is anyone still working?
            if not any(process.is_alive() for process in workers):
                codes = [getattr(process, "exitcode", None) for process in workers]
                sys.exit(f"all workers stopped with {count - done} seeds left (exit codes {codes})")
            continue
        if "gave_back" in summary:
            queue.put(summary["gave_back"])
            continue
        done += 1
        file.write(json.dumps(summary) + "\n")
        file.flush()
        print(
            f"[{done}/{count} {time.monotonic() - started:6.0f}s] seed {summary['seed']} "
            f"{result_name(summary)} sector {summary.get('sector')} beacons {summary.get('beacons')} "
            f"{summary['game_seconds']:.0f} game s in {summary['wall']:.0f} s "
            f"{summary.get('failure', '')} {own_line(summary.get('detail', ''))[-150:]!r}",
            flush=True,
        )
    for _ in workers:
        queue.put(None)


def fingerprint(lua, bridge, env=ENV):
    """One hash over the code a run depends on, so that a result can be tied to a code state: the
    Python side, and the Lua and the bridge the games are started from (the census's own copy)."""
    roots = [env / "ftlenv", env / "scripts/census.py", lua, bridge, env / "vanilla/vgame.py"]
    digest = hashlib.sha256()
    for root in roots:
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for file in files:
            if "__pycache__" not in file.parts:
                digest.update(file.name.encode() + file.read_bytes())
    return digest.hexdigest()[:16]


def machine(cpuinfo=Path("/proc/cpuinfo")):
    """Where this plays: the machine's name, which the launching command tells (None when it does not: a
    container knows none), and its processor as this process sees it (None when it is not told)."""
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    cpu = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), None)
    return {"name": os.environ.get("FTL_MACHINE") or None, "cpu": cpu}


DIFFICULTY = {"easy": 0, "normal": 1, "hard": 2}


def start_options(args):
    """What the environment is told beyond the defaults."""
    options = {}
    if args.difficulty is not None:
        options["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced is not None:
        options["advanced"] = args.advanced == "on"
    boost = {"enemy_damage": args.enemy_damage, "enemy_interval": args.enemy_interval}
    boost |= {"breach_interval": args.breach_interval, "stop": args.enemy_stop}
    if any(value is not None for value in boost.values()):
        options["boost"] = {key: value for key, value in boost.items() if value is not None}
    return options


def criterion(args):
    """-> (the criterion stated for this run or None, a refusal message or None). Checked before any
    folder is made: a refused launch leaves nothing behind."""
    first, last = map(int, args.seeds.split("-"))
    if first > last:
        return None, f"--seeds {args.seeds}: empty range"
    numbers = range(first + args.salt, last + args.salt + 1)
    found = [seeds.kind(number) for number in numbers]
    if None in found:
        number = numbers[found.index(None)]
        return None, (
            f"seed {number - args.salt} starts from {number}, which is not allocated "
            "(looking 1-1000, scoring 10001-12000, confirmation 100001-200000, milestone 1000001-1010000, "
            "learning 10000001-1000000000)"
        )
    if len(set(found)) > 1:
        return None, f"--seeds {args.seeds} (salt {args.salt}) spans more than one kind or block: one run, one kind"
    kind, block = found[0]
    training = getattr(args, "training", None)  # (a tool with its own command line has no such flag)
    if (kind == "learning") != (training is not None) or (kind == "learning" and not training.strip()):
        return None, (
            "learning seeds are a training's: name it (--training NAME)"
            if kind == "learning"
            else f"--training goes with learning seeds; these are {kind}"
        )
    given = {key: getattr(args, key) for key in seeds.CRITERION if getattr(args, key) is not None}
    if kind == "learning":  # no claim of its own: what a training shows is measured on other seeds
        if given:
            return None, "learning seeds decide nothing: no --question, --decides, --direction or --stop"
        return {"kind": kind, "block": None, "training": training}, None
    if any(not value.strip() for value in given.values()):
        return None, "an empty --question, --decides or --stop states nothing"
    if given and len(given) < len(seeds.CRITERION):
        missing = ", ".join(f"--{key}" for key in seeds.CRITERION if key not in given)
        return None, f"the criterion is stated in full or not at all: {missing} missing"
    if not given:
        if kind != "looking":
            return None, f"{kind} seeds: state the criterion first (--question, --decides, --direction, --stop)"
        return None, None
    stated = {**given, "kind": kind, "block": list(block) if block else None}
    return stated, None


def refusal(args, stated, git, runs=RUNS):
    """Why this launch may not go ahead, or None."""
    if "/" in args.name or args.name.startswith("."):
        return f"run name {args.name!r}: one plain folder name (no '/', no leading '.')"
    if stated and stated["kind"] != "looking" and (git == "unknown" or git.endswith("-dirty")):
        return f"{stated['kind']} seeds need a committed code version (git {git!r}): commit, then use just census"
    if stated and stated["block"]:
        for manifest in sorted(runs.glob("*/manifest.json")):
            other = json.loads(manifest.read_text()).get("stated") or {}
            same_block = manifest.parent.name != args.name and other.get("block") == stated["block"]
            if same_block and any(other.get(key) != stated[key] for key in seeds.CRITERION):
                first, last = stated["block"]
                return (
                    f"{stated['kind']} block {first}-{last} serves another claim (run {manifest.parent.name}: {other})"
                )
    return None


def base_conditions(args):
    """What the runs are launched with. The options of the start are recorded only when asked for, so that
    names claimed before these options existed still resume."""
    return {
        "backend": "vanilla",
        "mode": args.mode,
        "salt": args.salt,
        "cheat": args.cheat,
        "max_game_hours": args.max_game_hours,
        "bot": args.bot,
        **start_options(args),
        **({"boundaries": True} if args.boundaries else {}),
        **({"sounds": True} if args.sounds else {}),
        **run_limits(args),
        **bot_options(args.bot, args.draw),
    }


LIMITS = ("max_decisions", "stall_limit", "pause_requests", "beacon_minutes")


def run_limits(args):
    """What a run of a one-request bot is told of its limits (the environment's guards, runner.ONE_REQUEST_LIMITS,
    and the learning plan's, runner.PLAY_LIMITS; its parent's own, follow, which may have neither of the plan's),
    with those the command line names in their place; nothing for a bot of the present loop."""
    if not getattr(BOTS[args.bot], "one_request", False):
        return {}
    return {"limits": {**(args.limits or {**ONE_REQUEST_LIMITS, **PLAY_LIMITS}), **limits_given(args)}}


def limits_given(args):
    return {name: getattr(args, name) for name in LIMITS if getattr(args, name) is not None}


def bot_refusal(args):
    """Why the bot cannot be given what the command line names for it, or None."""
    bot = BOTS[args.bot]
    if args.draw is not None and not getattr(bot, "draws", False):
        return f"--draw is for a bot that draws: {args.bot} draws nothing"
    flags = ", ".join("--" + name.replace("_", "-") for name in LIMITS)
    if limits_given(args) and not getattr(bot, "one_request", False):
        return f"{flags} are a one-request bot's: {args.bot} is none"
    return limit_refusal(args)


def limit_refusal(args):
    """Why a limit the run would be given can be no run's, in words that name the option, or None: a count that is not
    a whole number 1 or more; game time (--beacon-minutes, --max-game-hours) that is no finite number above 0 or comes
    to less than one frame, by the rule the loop makes its frames with (runner.frames_of): such a run would end at its
    first loop, or its worker die before the run is begun. The limits are those the command line names, and those
    taken from a parent's conditions (follow: args.limits, args.max_game_hours), which are asked the same once taken."""
    for name, value in {**(args.limits or {}), **limits_given(args)}.items():
        flag = "--" + name.replace("_", "-")
        if name == "beacon_minutes":
            try:
                frames_of(value, FRAMES_A_MINUTE, flag)
            except ValueError as error:
                return str(error)
        elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return f"{flag} must be 1 or more, not {value}"
    try:
        frames_of(args.max_game_hours, 60 * FRAMES_A_MINUTE, "--max-game-hours")
    except ValueError as error:
        return str(error)
    return None


# what a parent's manifest says of its runs and the command line may not say again
OF_PARENT = (
    "mode",
    "salt",
    "cheat",
    "max_game_hours",
    "bot",
    "difficulty",
    "advanced",
    "enemy_damage",
    "enemy_interval",
    "breach_interval",
    "enemy_stop",
    "boundaries",
    "sounds",
    "draw",
    *LIMITS,
)


def follow(args, code):
    """--parent: the plan of these replays or branches (replay.plan), or None. From a parent with a manifest
    the conditions are its own, and args takes them; the command line then gives none of them."""
    if args.parent is None:
        if args.at or args.branch is not None or args.null or args.replay or args.mix or args.then or args.other_code:
            raise Refused("--at, --branch, --null, --replay, --mix, --then and --other-code go with --parent")
        return None
    untouched = parser().parse_args(["x"])
    given = [name for name in OF_PARENT if getattr(args, name) != getattr(untouched, name)]
    made = plan(args, base_conditions(args), code)
    (mark, *_) = made.marks.values()
    if mark["conditions_from"] != "this launch":
        if given:
            raise Refused(f"--parent: {', '.join(given)} are the parent's own, not this command's")
        taken = mark["conditions"]
        boost = taken.get("boost", {})
        for name in ("mode", "salt", "cheat", "max_game_hours"):
            setattr(args, name, taken[name])
        args.bot = made.bot
        args.difficulty = {value: name for name, value in DIFFICULTY.items()}.get(taken.get("difficulty"))
        args.advanced = {True: "on", False: "off"}.get(taken.get("advanced"))
        args.enemy_damage, args.enemy_interval = boost.get("enemy_damage"), boost.get("enemy_interval")
        args.breach_interval, args.enemy_stop = boost.get("breach_interval"), boost.get("stop")
        args.boundaries, args.limits = taken.get("boundaries", False), taken.get("limits")
        args.sounds = taken.get("sounds", False)
        # the draw number follows the bot that plays on (made.then: the parent's own number where it is the parent's
        # bot or another that draws, none for one that draws nothing); the parent's stays in the parent's conditions
        args.draw = taken.get("bot_options", {}).get("draw") if getattr(BOTS[made.then], "draws", False) else None
        if start_options(args) != {name: taken[name] for name in ("difficulty", "advanced", "boost") if name in taken}:
            raise Refused(f"--parent: its start is not one census gives: {taken}")
    args.bot = made.then
    return made


def claim(out, args, stated, git, files, followed=None):
    """-> the conditions. A run name stands for one set of conditions and one stated criterion. Write them down at the
    first start; refuse to continue under the same name with different ones (2026-11-29: a reused
    name mixed 40 old runs of another backend and mode into a new measurement)."""
    conditions = base_conditions(args)
    if followed:
        conditions["parent"] = followed.conditions()
    manifest = out / "manifest.json"
    code = fingerprint(files / "lua", files / "game/vbridge.so")
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        if recorded["conditions"] != conditions:
            sys.exit(f"run name {args.name!r} is taken by other conditions: {recorded['conditions']} ({conditions})")
        if recorded.get("stated") != stated:
            sys.exit(f"run name {args.name!r} was launched with another criterion: {recorded.get('stated')}")
        if recorded["starts"][-1].get("code") != code:
            sys.exit(
                f"run name {args.name!r} ran under other code ({recorded['starts'][-1].get('code')}); choose a new name"
            )
        if recorded["starts"][-1].get("machine") != machine():
            sys.exit(
                f"run name {args.name!r} ran on another machine ({recorded['starts'][-1].get('machine')}, "
                f"this is {machine()}); choose a new name"
            )
    elif any(out.iterdir()):
        sys.exit(f"run name {args.name!r} holds files census did not write (no manifest); choose a new name")
    entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": args.workers,
        "code": code,
        "git": git,
        "machine": machine(),
    }
    history = json.loads(manifest.read_text())["starts"] if manifest.exists() else []
    record = {"name": args.name, "conditions": conditions, **({"stated": stated} if stated else {})}
    manifest.write_text(json.dumps({**record, "starts": [*history, entry]}, indent=1))
    return conditions
    return conditions


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="1-20")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", default="fast", choices=MODES)
    parser.add_argument("--max-game-hours", type=float, default=3.0)
    parser.add_argument("--display", type=int, default=100, help="X display of the first worker (in the container)")
    parser.add_argument("--salt", type=int, default=0, help="same maps, different random draws")
    parser.add_argument("--cheat", action="store_true", help="coverage aid: unkillable ship (vanilla/lua/boost.lua)")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY), help="picked in the hangar (default: untouched)")
    parser.add_argument("--advanced", choices=("on", "off"), help="Advanced Edition, picked in the hangar")
    parser.add_argument("--enemy-damage", type=int, help="with --cheat: hull points a hostile ship loses at a time")
    parser.add_argument("--enemy-interval", type=float, help="with --cheat: game seconds between those hits")
    parser.add_argument(
        "--boundaries", action="store_true", help="record every observation an advance of game time looked at"
    )
    parser.add_argument("--sounds", action="store_true", help="record the sounds the game would have played")
    parser.add_argument("--draw", type=int, help="of a bot that draws: which stream of draws (default 0)")
    parser.add_argument("--max-decisions", type=int, help="of a one-request bot: the decisions a run may take")
    parser.add_argument("--stall-limit", type=int, help="of a one-request bot: decisions in a row without progress")
    parser.add_argument(
        "--pause-requests",
        type=int,
        help="of a one-request bot: the requests of one pause (default 100; 1 leaves a bot of the list no beam aim at "
        "all: a first pick needs two requests left)",
    )
    parser.add_argument(
        "--beacon-minutes", type=float, help="of a one-request bot: game minutes at one beacon (default 15)"
    )
    parser.add_argument(
        "--breach-interval", type=float, help="with --cheat: game seconds between breaches of a hostile ship with doors"
    )
    parser.add_argument(
        "--enemy-stop",
        choices=("hack", "damage", "jump", "lose", "barrage"),
        help="with --cheat: ends a hostile ship's cloak, hack or mind control",
    )
    parser.add_argument("--question", help="the question this run answers (a claim: one question)")
    parser.add_argument("--decides", help="the number that decides it")
    parser.add_argument("--direction", choices=("higher", "lower", "toward-zero"), help="which way is better")
    parser.add_argument("--stop", help="how many runs, or when the census may stop early")
    parser.add_argument("--training", help="with learning seeds: the training these runs are collected for")
    parser.add_argument(
        "--bot", default=SimpleBot.name, choices=tuple(BOTS), help="who plays (default: the simple bot)"
    )
    parser.add_argument("--parent", help="replay or branch recorded runs: their folder under env/ (replay.py)")
    parser.add_argument(
        "--at",
        help="the decision a branch parts at: N for every seed, or SEED:N,SEED:N,... (the number of a decision line; "
        "in the one-request loop of one request)",
    )
    parser.add_argument("--branch", type=int, metavar="INDEX", help="branch number INDEX (0, 1, ...) of the position")
    parser.add_argument("--null", action="store_true", help="branch with the very number the parent had there")
    parser.add_argument("--mix", action="store_true", help="mix the branch's number into every later reset (replay.py)")
    parser.add_argument("--replay", action="store_true", help="replay to the last decision; nothing is written")
    parser.add_argument(
        "--then", choices=tuple(BOTS), help="who plays on from the position (default: the parent's bot)"
    )
    parser.add_argument("--other-code", help="why a parent recorded by other code is meant, in words")
    parser.set_defaults(limits=None)  # of a one-request run: its parent's (follow), else ONE_REQUEST_LIMITS
    return parser


def main():
    args = parser().parse_args()
    git = os.environ.get("FTL_GIT_COMMIT", "unknown")
    if bot_refusal(args):
        sys.exit(f"census {args.name}: {bot_refusal(args)}")
    try:
        # the code's hash is read only for a parent: a launch refused for its seeds needs no build to be refused
        followed = follow(args, fingerprint(LUA, BRIDGE) if args.parent is not None else None)
    except Refused as error:
        sys.exit(f"census {args.name}: {error}")
    if followed and limit_refusal(args):  # the parent's own limits, taken by follow, by the same rule
        sys.exit(f"census {args.name}: --parent: its conditions' {limit_refusal(args)}")
    stated, problem = criterion(args)
    problem = problem or refusal(args, stated, git)
    if problem:
        sys.exit(f"census {args.name}: {problem}")
    hold_run(args.name)  # before the folder is made or read: one command per run name
    for index in range(args.workers):  # held by this process and the workers it forks
        hold_display(args.display + index)
    first, last = map(int, args.seeds.split("-"))
    todo = list(range(first, last + 1))
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    files = freeze(RUNTIME / f"census-{args.name}-{os.getpid()}")
    try:
        if followed and fingerprint(files / "lua", files / "game/vbridge.so") != fingerprint(LUA, BRIDGE):
            sys.exit(f"census {args.name}: the code changed while it was copied")
        census(args, out, todo, stated, git, files, followed)
    finally:
        shutil.rmtree(files, ignore_errors=True)


def census(args, out, seeds_to_play, stated, git, files, followed=None):
    conditions = claim(out, args, stated, git, files, followed)
    if kinds.summary_file(out).exists():  # resume: skip seeds that already have a summary line
        done = {summary["seed"] for summary, _ in kinds.summaries(out)}
        seeds_to_play = [seed for seed in seeds_to_play if seed not in done]
    # fork: the workers run the Python this process loaded at launch, whatever is on disk by then
    context = multiprocessing.get_context("fork")
    queue, results = context.Queue(), context.Queue()
    for seed in seeds_to_play:
        queue.put(seed)
    workers = []
    for index in range(args.workers):
        process = context.Process(
            target=worker,
            args=(
                index,
                args.name,
                args.mode,
                queue,
                results,
                {
                    "max_game_hours": args.max_game_hours,
                    "cheat": args.cheat,
                    "start": start_options(args),
                    "bot": args.bot,
                    **bot_options(args.bot, args.draw),
                    "plan": followed,
                    "boundaries": args.boundaries,
                    "sounds": args.sounds,
                    **limits(BOTS[args.bot], conditions),
                },
                args.salt,
                files,
                args.display,
            ),
            daemon=True,
        )
        process.start()
        workers.append(process)
    with kinds.summary_file(out).open("a") as file:
        collect(len(seeds_to_play), queue, results, workers, file)
    for process in workers:
        process.join()
    failed = {index: process.exitcode for index, process in enumerate(workers) if process.exitcode}
    if failed:  # every seed has its line, but a worker did not end cleanly (its game's close, say)
        sys.exit(f"workers ended with exit codes {failed}")


if __name__ == "__main__":
    main()
