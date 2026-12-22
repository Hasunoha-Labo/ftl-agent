"""Judge live operation checks. The observer supplies the operation kind, its answer and any
disagreement with a second reading in 'unlike'. For an ActionError it calls refused with the two
states, the prior save digest and the exact marks its declined input could make in those states.
run writes the evidence, reports each seed and fails the command if any seed fails.
"""

import gzip
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from ftlenv import frame, kinds, seeds
from ftlenv.game import result_name
from gate import compared, differences, line_kind, line_order_difference, misplaced


def criterion(parser, *, question=None, decides=None, require_direction=False):
    """Drivers with a fixed question use it by default. An explicitly blank criterion is never one."""
    parser.add_argument("--twice", action="store_true", help="play each seed twice and compare every recorded line")
    parser.add_argument("--question", default=question, required=question is None)
    parser.add_argument("--decides", default=decides, required=decides is None)
    if require_direction:
        parser.add_argument("--direction", required=True)
    else:
        parser.add_argument("--direction", choices=("toward-zero", "lower", "higher"), default="toward-zero")
    parser.add_argument("--stop", default="all requested seeds" if question else None, required=question is None)


def looking(args):
    for field in seeds.CRITERION:
        if not getattr(args, field).strip():
            raise SystemExit(f"--{field} is blank")
    try:
        first, last = map(int, args.seeds.split("-"))
    except ValueError:
        raise SystemExit("--seeds needs an inclusive range of two numbers") from None
    if last < first:
        raise SystemExit("--seeds gives an empty range")
    numbers = range(first, last + 1)
    if why := seeds.refuse_unless_looking(numbers):
        raise SystemExit(why)
    return numbers


def state(environment):
    """Include the identity of each set of handles, received beside the raw observation: swapping
    two identical items can change the identity without changing what the visible slots hold."""
    raw = environment.observe()
    return {**raw, "aside": environment.aside}


def save_file(game):
    path = Path(game.saves) / "continue.sav"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def refused(check, error, before, after, saved, game, *, marks=(), paused=0):
    """Keep every changed field. tick counts application loops, sim_frames counts loops of game time.
    The application loop count is checked separately, including the paused loops of a crew order."""
    changed = differences(before, after)
    after_save = save_file(game)
    check.update(
        refused=error.reason,
        declined=error.turned is not None,
        error=str(error),
        changed=[p for p in changed if p != ".tick"],
        loops_run=after["tick"] - before["tick"],
        game_frames=after["sim_frames"] - before["sim_frames"],
        save_unchanged=after_save == saved,
    )
    if check["declined"]:
        check.update(marks=sorted(marks), paused_loops=paused)
        if check.get("store_opened"):
            check["saved_on_open"] = after_save is not None


def untouched(check):
    return not check["changed"] and check["loops_run"] == check["game_frames"] == 0 and check["save_unchanged"] is True


def problems(check):
    """Judge the observed stage independently of the word used for it. Operation-specific proofs of
    success and independent readings of the situation contribute their disagreements in 'unlike'."""
    yield from check.get("unlike", ())
    if "fault" in check:
        yield f"request fault: {check['fault']}"
    elif check.get("not_shown"):
        if not untouched(check):
            yield "not shown changed the game"
    elif "refused" in check:
        kind = check["operation"]
        op = frame.OPERATIONS[kind]
        word = check["refused"]
        if check["declined"]:
            if word != op.declined_as or op.declined_as is None:
                yield f"{kind} invalid decline word {word!r}"
            if check["game_frames"] or check["loops_run"] != check["paused_loops"]:
                yield f"{kind} declined after {check['game_frames']} game frames and {check['loops_run']} loops"
            # A buy from the closed store opens it before the purchase click. The game saves
            # on that opening; the store observer proves the intervening page and window state.
            saved_on_open = kind == "buy" and check.get("store_opened") is True
            if saved_on_open and not check.get("saved_on_open"):
                yield "opening the store did not leave a save"
            elif not check["save_unchanged"] and not saved_on_open:
                yield f"{kind} decline changed save"
            if outside := set(check["changed"]).difference(check["marks"]):
                yield f"{kind} decline changed {', '.join(sorted(outside))}"
        else:
            # Request.locate looks up crew members and roster rows by appearance.
            crew_gone = word == "gone" and any(name in ("crew", "crew_row") for name in op.names.values())
            if word not in (*op.refuses, "situation") and not crew_gone:
                yield f"{kind} invalid refusal word {word!r}"
            if not untouched(check):
                yield (
                    f"{kind} refusal changed the game: {check['loops_run']} loops, "
                    f"save unchanged {check['save_unchanged']}, changed {check['changed']}"
                )
    elif "result" not in check:
        yield "request without an answer"
    else:
        try:
            json.dumps(check["result"], allow_nan=False)
        except (TypeError, ValueError):
            yield f"{check['operation']} answer is not finite JSON: {check['result']!r}"


def finish_seed(out, seed, summary, checks, *, repeat=False):
    """Write the live evidence and print the reasons for its verdict. Return True only for a passing seed."""
    if not repeat:
        with kinds.summary_file(out).open("a") as file:
            file.write(json.dumps(summary) + "\n")
    label = f"{seed}-again" if repeat else seed
    failures = Counter()
    counts = Counter()
    with gzip.open(out / "checks" / f"{label}.jsonl.gz", "wt") as file:
        for check in checks:
            for problem in problems(check):
                failures[problem] += 1
            file.write(json.dumps(check) + "\n")
            if check.get("not_shown"):
                counts["not shown"] += 1
            elif "refused" in check:
                counts["declined" if check["declined"] else "refused"] += 1
            elif "result" in check:
                counts["done"] += 1
    if not any(not c.get("not_shown") for c in checks):
        failures["no request checked"] += 1
    if summary["outcome"] == "env_failure":
        failures[f"environment fault {summary.get('failure', '')}: {summary.get('detail', '')}"] += 1
    formulas = [known for c in checks for known in c.get("formula") or ()]
    coverage = f", formula determined for {sum(formulas)} of {len(formulas)} keys" if formulas else ""
    if counts["not shown"]:
        coverage += f", {counts['not shown']} not shown"
    issues = "; ".join(f"{n} x {why}" for why, n in failures.items())
    print(
        f"seed {label}: {result_name(summary)}, {len(checks)} requests, {counts['done']} done, "
        f"{counts['declined']} declined, {counts['refused']} refused{coverage}; {issues or 'all checks passed'}",
        flush=True,
    )
    return not failures


def twice(first, again, *, fixture=None):
    """Compare repeats of the kind the driver requested, with the gate's clock exclusions."""
    kind = kinds.PLAY if fixture is None else kinds.FIXTURE
    streams = (kinds.rows(path, (kind,)) for path in (first, again))
    complete = False
    for n, (a, b) in enumerate(zip_longest(*streams), 1):
        if a is None or b is None:
            return f"line {n}: one record ended"
        if n == 1 and any(differences(row.get("fixture"), fixture) for row in (a, b)):
            return "the record's fixture differs from the requested one"
        complete = "summary" in a and "summary" in b
        fault = misplaced(a) or misplaced(b)
        if fault:
            return f"line {n}: {fault}"
        left, right = (compared(line_kind(row)[0], row) for row in (a, b))
        fields = differences(left, right)
        if fields:
            return f"line {n}: {fields[:4]}"
        if why := line_order_difference(left, right):
            return f"line {n}: {why}"
    return None if complete else "missing final summary"


def run(environment, bot, numbers, out, max_decisions, play, *, compare_repeat=None):
    failed = []
    try:
        if compare_repeat:
            (out / "again").mkdir(exist_ok=True)
        for seed in numbers:
            first = out / f"{seed}.jsonl.gz"
            paths = [first]
            if compare_repeat:
                paths.append(out / "again" / first.name)
            passed = True
            first_checks = None
            for path in paths:
                environment.checks = []
                summary = play(environment, bot(), seed, log_path=path, max_decisions=max_decisions)
                if compare_repeat and path == first:
                    first_checks = environment.checks
                if not finish_seed(out, seed, summary, environment.checks, repeat=path != first):
                    passed = False
            if compare_repeat:
                try:
                    difference = compare_repeat(*paths)
                except (OSError, EOFError, ValueError) as error:
                    difference = f"unreadable repeat: {error}"
                if not difference and (changed := differences(first_checks, environment.checks)):
                    difference = f"operation checks at {changed[:5]}"
                print(f"seed {seed}: {'TWICE DIFFER: ' + difference if difference else 'twice identical'}", flush=True)
                with (out / "twice.jsonl").open("a") as file:
                    file.write(json.dumps({"seed": seed, "difference": difference}) + "\n")
                passed = passed and not difference
            if not passed:
                failed.append(seed)
    finally:
        environment.close()
    if failed:
        print(f"failed seeds: {failed}", flush=True)
        raise SystemExit(1)
