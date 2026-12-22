"""What the list of candidates (ftlenv/candidates.py) is on recorded runs. Reads only; runs no game.

just candidatecheck FOLDER [FOLDER ...] [--every K] [--workers N] [--out FILE] [--reask]

For every decision of every record of the folders: the observation the bot was given (the mask of the recorded
state, of what was heard and of what the loop that asked counted, held against the digest the runner wrote,
"seen"), the list made from it, and

- how many candidates it has, and of which acts;
- every candidate held against the frame's own rules before input (judge): the frame's request() run on the
  recorded state up to the point where it would send its first input. A candidate the frame refuses there, or
  whose handle it does not find, or that is no request, is a defect of the list;
- the two picks of a beam's aim that send the game nothing, held by the loop that asks (runner.Asking): a first
  pick against what completes it (the list of the same state with that pick standing: there must be completions,
  each let go by the frame), a cancel against a pick standing; and every candidate against the loop's own count
  (visible.left_out: none may be one the runner would refuse);
- the loop's count: the decisions with no request of the pause left, the pauses that came to that, the advances a
  limit of game time cut short, the decisions with a first pick standing;
- what the run's bot asked: whether its request was on the list, and how it ended (done, refused before input,
  declined by the game after it, not shown, no request). A request the bot was not handed and that the game
  carried out is one the list may lack: by its type;
- the first observation's digest, to count the runs that start alike;
- with --reask, the run's bot asked again here with each recorded observation and its list: it must answer with
  the recorded requests. Of a branch another bot plays on (scripts/replay.py, --then) the run's bot is that one, and
  it was asked from the branch's position alone: the decisions before are the parent's record given again, asked of
  no bot in that run, and are counted as such (BEFORE), not asked.

--every K: the candidates of every Kth decision alone are judged (all the rest is counted at every decision).
What is printed is counts; the states behind a count are in --out (a file of the game's: never committed).
"""

import argparse
import copy
import json
import multiprocessing
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import advance, candidates, frame, kinds, operations, runner, visible
from ftlenv.bots import BOTS, made

GOES, REFUSED, NOT_SHOWN, FAULT, MALFORMED = "goes", "refused", "not shown", "fault", "malformed"
EXAMPLES = 5  # the states kept of each kind of finding
BEFORE = "before the position: the parent's, asked of no bot here"  # --reask, of a branch another bot plays on


# the situations that are a function of their own and no word of `can` (frame.Request keeps a rule by its name)
OWN_RULES = {rule.__name__: rule for rule in (operations.closed_star_map, advance.time_stands)}


class NeedsGame(Exception):
    """The frame asked the game for a reading: nothing recorded answers it."""


class Recorded:
    """A recorded state in the place of the environment, for the frame's rules before input."""

    def __init__(self, raw, aside=None):
        self.raw = raw
        # What the collector told beside the state is in no record. A state that was recorded was decided on
        # (frame.decidable), and the containers are the same for the list and for the judge: one state.
        containers = {table.container: "recorded" for table in visible.TABLES.values()}
        self.aside = aside or {"impossible": [], "arrival": False, "containers": containers}

    def current(self, _sections=None):
        return self.raw

    def read(self, name, **_args):
        raise NeedsGame(name)


def judge(env, request, shown=None):
    """How the frame ends a request before its first input, in the state `env` holds: (GOES, how: "plan",
    "done", "passing", or "reading" where the frame asked the game for a reading after every rule it has),
    (REFUSED, the reason), (NOT_SHOWN, why), (FAULT, why) or (MALFORMED, why). What frame.Request.perform does
    up to the script, in its order (tests/test_candidates.py holds the two against each other)."""
    try:
        op = frame.make(copy.deepcopy(request))
    except frame.Malformed as error:
        return MALFORMED, str(error)
    asked = frame.Request(env, op)
    try:
        raw = env.current(None if op.sees is None else list(op.sees))
        frame.resolve(visible.handles(raw, env.aside) if shown is None else shown, op)
        frame.decidable(raw, env.aside, op.kind)
        asked.locate(raw)
        outcome = asked.decide(frame.seen(raw, op.sees, op.kind))
        if isinstance(outcome, frame.Plan):
            outcome.steps = [*asked.gates, *outcome.steps]
            asked.check(raw, outcome)
            return GOES, "plan"
        return GOES, "passing" if isinstance(outcome, frame.Passing) else "done"
    except NeedsGame:
        # Asked on the way out of a situation that refuses (its gate holds the game's own reading against the
        # refusal), or after every rule the request has (a reading its script is made from).
        rule = asked.rules[-1] if asked.rules else None
        if rule is not None and frame.situation(env.current(), OWN_RULES.get(rule, rule)):
            return REFUSED, "situation"
        return GOES, "reading"
    except frame.ActionError as error:
        return REFUSED, error.reason
    except frame.NotShown as error:
        return NOT_SHOWN, str(error)
    except Exception as error:  # noqa: BLE001 - whatever else ends it is the environment's fault, as play counts it
        return FAULT, f"{type(error).__name__}: {error}"


def act_of(request, observation):
    """The act a request is (candidates.ORDER), from the request and, for a move, the ship its member stands on."""
    kind = request.get("type")
    if kind == "power":
        system = next((one for one in observation["player"]["systems"] if one["id"] == request.get("system")), None)
        return None if system is None else "power_up" if request["level"] > candidates.bars(system) else "power_down"
    if kind in ("weapon_power", "drone_power"):
        return f"{kind}_{'on' if request.get('on') else 'off'}"
    if kind == "all_doors":
        return "open_all" if request.get("open") else "close_all"
    if kind == "move":
        member = next((one for one in observation["player"]["crew"] if one["id"] == request.get("crew")), None)
        return None if member is None else "move_aboard" if member["ship"] == candidates.ON_ENEMY else "move"
    return "close" if kind == "close_windows" else kind


def as_listed(request, observation):
    """A bot's request in the form the list has of it, where the two ask the same of the game: a travel's
    `arrive` (the loop's, not the game's), the autofire a request leaves out (on), a power request of one bar."""
    out = dict(request)
    if out.get("type") == "power" and act_of(out, observation) is not None:  # more bars than one: the first of them
        system = next(one for one in observation["player"]["systems"] if one["id"] == out["system"])
        now = candidates.bars(system)
        out["level"] = now + (out["level"] > now) - (out["level"] < now)
    if out.get("type") in ("jump", "next_sector", "wait"):
        out["arrive"] = False
    if out.get("type") in ("aim", "aim_self"):
        out.setdefault("autofire", True)
    if out.get("type") in ("door", "airlock") and out.get("open") is not None:
        rows = observation["player"]["doors" if out["type"] == "door" else "airlocks"]
        there = next((door for door in rows if door["place"] == out.get(out["type"])), None)
        if there is not None and there["setting"] is not None and there["setting"] is not out["open"]:
            del out["open"]  # asked into the other setting: the toggle
    if out.get("type") in ("reorder_weapon", "reorder_drone") and all(type(out.get(n)) is int for n in ("slot", "to")):
        out["slot"], out["to"] = sorted((out["slot"], out["to"]))
    return out


def ending(request, result):
    """How a recorded request ended, in the frame's words."""
    if result["ok"]:
        return "done"
    if result.get("malformed"):
        return MALFORMED
    if result["error"] == "not shown":
        return NOT_SHOWN
    operation = frame.OPERATIONS.get(request.get("type"))
    reason = result.get("refused")
    if operation is not None and operation.declined_as is not None and reason == operation.declined_as:
        return f"declined:{reason}"
    return f"refused:{reason}"


def where(raw, observation):
    """What tells one state from another where the list is empty."""
    world, goes = raw["map"], raw.get("input") or {}
    return {
        "raw_windows": list(raw["windows"]),
        "shown_windows": observation["windows"],
        "keys": goes.get("keys"),
        "clicks": goes.get("clicks"),
        "map": [name for name in ("open", "choosing_sector", "waiting") if world.get(name)],
        "jumping": raw["jumping"],
        "event": raw.get("event") is not None,
        "gameover": raw["gameover"],
        "limits": observation["limits"],
        "aim_pending": observation["aim_pending"],
    }


def judge_listed(env, line, request, shown):
    """judge, for a candidate of the list of a recorded decision: the frame's rules, and before them the count of
    the loop that asked (the line's "asking"), which the runner asks first. A pick that sends the game nothing is
    no request of the frame's: a first pick goes where the list of this state with the pick standing has aims that
    complete it and the frame lets each of them go; a cancel where a pick stands."""
    counted, kind = line.get("asking"), request["type"]
    if kind == "aim_cancel":
        return (GOES, "pick") if counted and counted["aim"] is not None else (REFUSED, runner.NO_PICK)
    if why := visible.left_out(line["raw"], counted, runner.word(kind)):
        return REFUSED, why
    if kind != "aim_first":
        return judge(env, request, shown)
    if counted is None:
        return FAULT, "a first pick where the loop holds none"
    standing = {**counted, "aim": [request["slot"], request["room"]]}
    after = candidates.candidates(visible.mask(line["raw"], line.get("heard"), standing))
    completions = [one for one in after if one["type"] == "aim"]
    if not completions or len(completions) + 1 != len(after) or after[-1] != {"type": "aim_cancel"}:
        return FAULT, f"with the pick standing the list is {len(completions)} aims of {len(after)} requests"
    for one in completions:
        how, word = judge(env, one, shown)
        if how != GOES or (one["slot"], one["room"]) != (request["slot"], request["room"]):
            return how if how != GOES else FAULT, f"its completion {one}: {word}"
    return GOES, "pick"


class Tally:
    """What one record adds up to. Counters keyed by text, and a few states of each finding."""

    def __init__(self):
        self.counts = Counter()
        self.sizes = Counter()  # candidates at a decision -> decisions
        self.acts = Counter()  # act -> candidates
        self.decisions_with = Counter()  # act -> decisions that had one
        self.judged = Counter()  # "act|ending|word" -> candidates
        self.words = Counter()  # "word|frame says|list says|where" -> decisions
        self.asked = Counter()  # "place|act|on the list|ending" -> requests
        self.examples = {}
        self.firsts = {}  # record -> the digest of its first observation
        self.reasked = Counter()
        self.runs = Counter()  # "outcome|sector" -> runs (their summaries)

    def example(self, kind, what):
        kept = self.examples.setdefault(kind, [])
        if len(kept) < EXAMPLES:
            kept.append(what)

    def merge(self, other):
        for name in ("counts", "sizes", "acts", "decisions_with", "judged", "words", "asked", "reasked", "runs"):
            getattr(self, name).update(getattr(other, name))
        for kind, kept in other.examples.items():
            for what in kept:
                self.example(kind, what)
        self.firsts.update(other.firsts)
        return self

    def told(self):
        return {
            name: dict(sorted(getattr(self, name).items(), key=lambda item: str(item[0])))
            for name in ("counts", "sizes", "acts", "decisions_with", "judged", "words", "asked", "reasked", "runs")
        } | {"examples": self.examples, "firsts": self.firsts}


def counted(tally, line, observation, before):
    """What the loop that asked counted at this decision (the line's "asking"; before: the decision's before it)."""
    told = line.get("asking")
    if told is None:
        return
    tally.counts["decisions with the loop's count"] += 1
    if told["requests"] == 0:
        tally.counts["decisions with no request of the pause left"] += 1
        if before is None or before["requests"] != 0:
            tally.counts["pauses that came to their last request"] += 1
    if observation["aim_pending"] is not None:
        tally.counts["decisions with a first pick standing"] += 1
    for request, result in zip(line["actions"], line["results"], strict=False):
        cut = result["ok"] and isinstance(result.get("result"), dict) and result["result"].get("stopped") == "limit"
        if cut and isinstance(request, dict):
            tally.counts["advances cut short by a limit of game time"] += 1


def asked_from(path):
    """The first decision the run's bot was asked at: of a branch another bot plays on (its mark: follows false), the
    position; of any other record, 0 (a replay's and a branch's own bot is asked from 0 and held to the record)."""
    mark = (json.loads(kinds.first_line(path)).get("fixture") or {}).get("branch")
    return 0 if mark is None or mark["follows"] else mark["at"]


def one_record(job):
    """-> the Tally of one record, as told()."""
    path, every, bot = Path(job["path"]), job["every"], None
    tally, last, before = Tally(), None, None
    name = f"{path.parent.name}/{path.name}"
    if job["bot"] is not None:
        bot, start = made(job["bot"]), asked_from(path)
    for line in kinds.rows(path, take=kinds.KINDS):
        if "summary" in line:
            ended = line["summary"]
            limit = f" ({ended.get('limit')})" if ended["outcome"] == "out_of_limit" else ""
            tally.runs[f"{ended['outcome']}{limit}|{ended.get('sector')}"] += 1
            if ended["outcome"] not in ("victory", "defeat", "out_of_limit"):
                why = f"{ended.get('failure')}: {str(ended.get('detail'))[:300]}"
                tally.example(f"run ended {ended['outcome']}", {"record": name, "why": why})
        if "raw" not in line or "actions" not in line:
            continue
        raw, at = line["raw"], {"record": name, "n": line["n"]}
        tally.counts["decisions"] += 1
        try:
            observation = visible.mask(raw, line.get("heard"), line.get("asking"))
        except visible.ObservationError as error:
            tally.counts["observation not made"] += 1
            tally.example("observation not made", {**at, "why": str(error)})
            continue
        if visible.digest(observation) != line.get("seen"):
            tally.counts["observation is not the recorded one (seen)"] += 1
            continue
        if line["n"] == 0:
            tally.firsts[name] = visible.digest(observation)
        if not isinstance(observation.get("can"), dict):
            tally.counts["observation without can"] += 1
            continue
        found = candidates.listed(observation)
        requests = [one.request for one in found]
        tally.sizes[len(found)] += 1
        if not found:
            tally.example("no candidate", {**at, **where(raw, observation)})
        for act in {one.act for one in found}:
            tally.decisions_with[act] += 1
        for one in found:
            tally.acts[one.act] += 1
        counted(tally, line, observation, before)
        before = line.get("asking")
        if line["n"] % every == 0:
            env = Recorded(raw)
            shown = visible.handles(raw, env.aside)
            for one in found:
                how, word = judge_listed(env, line, one.request, shown)
                key = word if how in (GOES, REFUSED) else ""
                tally.judged[f"{one.act}|{how}|{key}"] += 1
                if how != GOES:
                    tally.example(f"judged {how}: {one.act}", {**at, "request": one.request, "why": word})
        for place, (request, result) in enumerate(zip(line["actions"], line["results"], strict=False)):
            act = act_of(request, observation) if isinstance(request, dict) else None
            on_list = as_listed(request, observation) in requests if isinstance(request, dict) else False
            how = ending(request, result)
            tally.asked[f"{'first' if place == 0 else 'later'}|{act}|{'listed' if on_list else 'unlisted'}|{how}"] += 1
            if place == 0 and on_list != (how == "done" or how.startswith("declined")):
                kind = "asked first, listed and not carried out" if on_list else "asked first, carried out and unlisted"
                tally.example(f"{kind}: {act} {how}", {**at, "request": request, "result": result})
        if bot is not None and line["n"] < start:
            tally.reasked[BEFORE] += 1
        elif bot is not None:
            if getattr(bot, "one_request", False):
                again = [bot.ask(observation, last, *((requests,) if getattr(bot, "listed", False) else ()))]
                last = None  # (what a bot of this loop is told of its last request is not made here)
            else:
                again, _ = bot.decide(observation, *((requests,) if getattr(bot, "listed", False) else ()))
            tally.reasked["same" if again == line["actions"] else "other"] += 1
            if again != line["actions"]:
                tally.example("asked again, another answer", {**at, "recorded": line["actions"], "again": again})
    return tally.told()


def conditions_of(folder):
    manifest = folder / "manifest.json"
    return json.loads(manifest.read_text())["conditions"] if manifest.exists() else None


def jobs(folders, every, reask):
    for folder in folders:
        conditions = conditions_of(folder)
        if reask and (conditions is None or conditions.get("bot") not in BOTS):
            sys.exit(f"{folder}: --reask needs the folder's manifest and its bot")
        bot = {name: conditions[name] for name in ("bot", "bot_options") if name in conditions} if reask else None
        for path in sorted(folder.glob("*.jsonl.gz")):
            yield {"path": str(path), "every": every, "bot": bot}


def table(counter, split=1):
    rows = sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))
    return "\n".join(f"  {count:>9}  {'  '.join(str(key).split('|', split))}" for key, count in rows) or "  (none)"


def report(total):
    told = total.told()
    sizes = sorted((int(size), count) for size, count in total.sizes.items())
    decisions = sum(count for _, count in sizes)
    print(f"decisions {total.counts['decisions']}, with a list {decisions}")
    for name, count in sorted(total.counts.items()):
        if name != "decisions":
            print(f"  {name}: {count}")
    if sizes:
        spread, seen = [], 0
        marks = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
        for size, count in sizes:
            seen += count
            while marks and seen >= marks[0] * decisions and (marks[0] > 0 or seen):
                spread.append(f"{int(marks.pop(0) * 100)}%: {size}")
        mean = sum(size * count for size, count in sizes) / decisions
        print(f"candidates at a decision: mean {mean:.1f}; {', '.join(spread)}; none at {total.sizes.get(0, 0)}")
    asked, ends = Counter(), {}
    for key, count in total.asked.items():
        _, act, _, how = key.split("|", 3)
        asked[act] += count
        ends.setdefault(act, Counter())[how.split(":")[0]] += count
    print("by act (candidates, decisions that had one, times asked by the run's bot and how those ended):")
    for act in candidates.ORDER:
        how = ", ".join(f"{word} {count}" for word, count in sorted(ends.get(act, {}).items()))
        counts = (total.acts.get(act, 0), total.decisions_with.get(act, 0), asked.get(act, 0))
        print(f"  {counts[0]:>9}  {counts[1]:>7}  {counts[2]:>7}  {act}  {how}")
    never = [act for act in candidates.ORDER if not total.acts.get(act)]
    print(f"acts never a candidate: {', '.join(never) or 'none'}")
    unasked = [act for act in candidates.ORDER if total.acts.get(act) and not asked.get(act)]
    print(f"acts a candidate and never asked: {', '.join(unasked) or 'none'}")
    bad = Counter({key: count for key, count in total.judged.items() if key.split("|")[1] != GOES})
    print(
        f"judged against the frame before input: {sum(total.judged.values())} candidates, "
        f"{sum(bad.values())} not let go"
    )
    print(table(bad, 2))
    print("asked by the run's bot (place in its decision, act, on the list, ending):")
    print(table(total.asked, 3))
    if total.reasked:
        print(f"asked again: {dict(total.reasked)}")
    if total.runs:
        sectors = [int(key.split("|")[1]) for key in total.runs if key.split("|")[1].isdigit()]
        print(f"runs by how they ended and the sector they ended in (the furthest: {max(sectors, default=None)}):")
        print(table(total.runs, 1))
        for kind, kept in sorted(total.examples.items()):
            if kind.startswith("run ended"):
                for what in kept:
                    print(f"    {what['record']}: {what['why']}")
    firsts = Counter(total.firsts.values())
    print(f"first observations: {len(total.firsts)} runs, {len(firsts)} distinct")
    return told


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--every", type=int, default=1, help="judge the candidates of every Kth decision")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="where the counts and the kept states go, as JSON")
    parser.add_argument("--reask", action="store_true", help="ask each run's bot again and hold it to the record")
    args = parser.parse_args()
    todo = list(jobs(args.folders, args.every, args.reask))
    if not todo:
        sys.exit("no record in these folders")
    total = Tally()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for told in pool.imap_unordered(one_record, todo):
            part = Tally()
            for name in ("counts", "sizes", "acts", "decisions_with", "judged", "words", "asked", "reasked", "runs"):
                getattr(part, name).update(told[name])
            part.examples, part.firsts = told["examples"], told["firsts"]
            total.merge(part)
    told = report(total)
    if args.out:
        args.out.write_text(json.dumps(told, indent=1))


if __name__ == "__main__":
    main()
