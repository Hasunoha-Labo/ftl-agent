"""A run played again from its record, and a branch: a run that parts from a recorded one in its middle.
Used by census (--parent); the library is this file, the one write into the game is FTLEnv.roll.

    just census NAME --parent runs/PARENT --seeds 951-966 --replay
    just census NAME --parent runs/PARENT --seeds 951-966 --at 40 --branch 0        (or --at 951:40,952:12)
    just census NAME --parent runs/PARENT --seeds 951-966 --at 40 --null
    just census NAME --parent runs/PARENT --seeds 951-966 --at 40 --branch 0 --mix        (or --null --mix)

A position (--at N) is the number of a decision line. In the one-request loop (runner.one_request) that is one
request: N is before the N-th request of the run, counted from 0, and may stand inside a pause, with that pause's
earlier requests already carried out; an advance is one request and is not parted in its middle.

The game is started from the parent's seed, salt and start conditions and is given the recorded requests
of decisions 0..N-1, in order, each letting the recorded number of frames pass. Nothing is loaded and
nothing is skipped. Nothing follows the first point at which a difference can be known: before any input of
a decision every line due before it has been met, its state and the digest of what the bot is given are held
to the record, the answer to a request is held before the next is sent, the frames before they are let pass,
and the decision's line as soon as it is written. Whole lines, the order of the keys included (the wall
clock's numbers and the path of a picture aside: held). The first difference is the environment's fault
(ReplayDiffers: the decision and the field), and no input follows it.

At decision N the random state is replaced by a number, once (FTLEnv.roll), after the state, whether a
decision can be taken in it, and what the bot is given of it are held to the record; the observation after it
must be the same. The number is number(parent's seed, parent's salt, N, branch index), worked out here on
the host and written on the record's first line before the game starts; roll takes it, and the decision, from
that line as it stands on the file. A null branch (--null) writes back the number the parent had at N, and
must go on as the parent did. A replay (--replay) goes to the parent's last decision and writes nothing.
Both are held to the parent to its last line, the summary included.

The game sets its generator again and again from seeds it has stored (a ship's, a sector's map's, ...), and there a
branch comes back onto its parent's stream: the same ship is built, the same dice open the same fight. That is the
branch without --mix (kind "once": kept seeds). With --mix (kind "mixed") the same one write also makes every later
reset of the generator one of mixed(the seed the game passed, the branch's key) (ftlenv/resets.py); the key is made
from the branch's number, is on the first line ("mix"), and is written as the number is, from the file. The stored
seeds are not touched: of such a branch they no longer say what is built from them. Every reset after the position
is in the summary ("resets"), held there to that arithmetic. A null branch of that kind (--null --mix,
"mixed_null") mixes with the key that leaves every seed as it is, and must go on as the parent did.

The mark. A branch says so on its record's first line and in its summary as a fixture mark,
{"fixture": {"branch": {...}}} (a replay: {"replay": {...}}), and "kind" there says which: "replay",
"null", "once" (the parent's number replaced by another, one time), "mixed" or "mixed_null". It is a kind of
fixture because it is what the mark is for: a run something other than play was written into, which nothing may
count among the runs of play; a reader that knows fixtures and not branches leaves it out, where a mark of its
own would be counted by whoever was not told of it. It stands under a name of its own, which no test tool writes by.
Who reads a record learns what kind of run it is from ftlenv/kinds.py and nowhere else.

The bot. The parent's bot follows the replay: it is given the observation of each replayed decision, as it
was in the parent's run, and what it asks must be what the record says it asked; so at N it remembers what
a bot that played here would. Another bot (--then) starts at N and has seen nothing before it (not for a null
branch, which is the parent's own run). Neither is handed the record: the bot's only input is the observation.
This side holds no line of the parent's after N in a branch with a number of its own, and in a replay or a
null branch holds them to compare with, not to hand on.

The loop is the parent's: every request of either goes the one way through the course (runner.one_decision,
one_request), and so does the answer to a request that is no request of its loop. What a one-request bot is told of
its request before, its "last", it is told here too; a bot that starts at N has made none before it and is told None.
What the loop counts beside the game (runner.Asking: the requests of a pause, the clocks, a beam's first pick) is
counted as the parent's loop counted it up to N, and held there to the record's "asking" and "seen"; from the write
on it is counted for the bot that plays on, as a run of that bot would count it there: the requests and the clocks go
on, and whether the loop holds a pick is that bot's (a bot handed the list holds them). A pick that stands at N goes
on as the parent had it.

Refused before any game starts: a bot of the other loop to play on (--then); a parent whose code (its manifest's
fingerprint) is not the code running, or that has none (a golden run), unless --other-code says in words why it
is meant (the words go into the branch's record, and a parent without a manifest says there that its conditions
were not confirmed); a parent cut short, of another record format, that ended in an environment fault, or that is
itself marked (a fixture, a replay, a branch), or whose record contradicts the manifest it stands with (the seeds
launched, seed, mode, game-hour limit, the limits and the loop of its bot, the observations of its advances, bot,
difficulty, aid, random state); a mode other than fast; a position that is no decision of the parent's; a bot to play
on that holds no pick (--then) at a position where the parent's pick stands. Every
decision is a position, whatever the game shows then: a decision is only ever taken where the game stands still
between two requests (frame.decidable). The whole parent is pinned by its digest: changed in any line after the
launch it is refused where it is read again.

What a record does not hold, the manifest alone says, and the mark says so ("unconfirmed"): the coverage aid's
options (boost), which a replay would show the first difference of.
"""

import copy
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlenv import env as E
from ftlenv import events, frame, kinds, resets
from ftlenv.bots import BOTS
from ftlenv.game import GameError
from ftlenv.runner import limits, play
from gate import TAKEN, compared, differences, line_kind, misplaced
from parting import parted

ENV = Path(__file__).resolve().parents[1]
K = 0x9E3779B97F4A7C15  # what a run's number is multiplied with at its start (lua/main.lua)
# the conditions of a parent that say how its run was started and played (census.claim writes them)
CARRIED = (
    "mode",
    "salt",
    "cheat",
    "max_game_hours",
    "difficulty",
    "advanced",
    "boost",
    "boundaries",
    "sounds",
    "limits",
    "bot_options",
)
LIMIT = inspect.signature(play).parameters["max_decisions"].default  # decisions of a run whose launch says no limit
CURVE = 10  # of every so many replayed decisions the summary has the wall seconds


class Refused(Exception):
    """This parent, or this position of it, is not served. Said before any game starts."""


class ReplayDiffers(GameError):
    """What was played again is not what the record holds: the environment's fault."""


def number(seed, salt, at, index):
    """The random state a branch begins with, as the 16 hex digits of the game's 64 bits. Any value is
    one the generator can have: s -> s * 0x5851f42d4c957f2d + 1 goes through all of them in one cycle."""
    text = f"ftl branch {int(seed)} {int(salt)} {int(at)} {int(index)}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def held(row):
    """A line as it is held to another: without the wall clock's numbers (gate.EXCLUDED) and without the path
    a picture was saved at (whether one was, stays)."""
    row = compared(line_kind(row)[0], row)
    if "summary" in row and isinstance(row["summary"], dict) and isinstance(row["summary"].get("evidence"), str):
        row["summary"] = {**row["summary"], "evidence": TAKEN}
    return row


def unmarked(row):
    """A line without what says that the run is a replay or a branch."""
    if "record" in row:
        return {key: value for key, value in row.items() if key != "fixture"}
    if isinstance(row.get("summary"), dict):
        kept = {key: value for key, value in row["summary"].items() if key not in ("fixture", "reached", "resets")}
        return {**row, "summary": kept}
    return row


def told(row):
    """The text of a line as it is held. repr, not JSON: of what stands for a clock's number JSON has none."""
    return repr(held(row))


def digest(rows):
    """One hash over a run's lines as they are held (told), so that it is the run's and not the file's."""
    hashed = hashlib.sha256()
    for row in rows:
        hashed.update(told(row).encode() + b"\n")
    return hashed.hexdigest()


def difference(row, other):
    """Where a line parts from the one the record holds at its place, in words; None where it does not."""
    if line_kind(row) != line_kind(other):
        return f"a line {line_kind(row)} where the record has {line_kind(other)}"
    for whose, line in (("this run's", row), ("the record's", other)):
        wrong = misplaced(line)
        if wrong:
            return f"{whose} {wrong}"
    fields = differences(held(row), held(other))
    if fields:
        return f"{len(fields)} fields, e.g. {fields[:4]}"
    return None if told(row) == told(other) else "the order of the keys"


def timed(action):
    """Whether a recorded request is one of game time (frame.ASKED), looked up by its type as the frame knows it: a
    request of no type the frame has is none."""
    kind = action.get("type") if isinstance(action, dict) else None
    return getattr(frame.OPERATIONS.get(kind), "time", None) == frame.ASKED


def listed(bot):
    """Whether a bot of this name is handed the list, and the loop holds its beam's first pick (runner.Asking)."""
    return getattr(BOTS[bot], "listed", False)


def one_request(bot):
    """Whether a bot of this name plays the one-request loop."""
    return getattr(BOTS[bot], "one_request", False)


def of_one(row):
    """Whether a decision's line is one of that loop: one request, and nothing let pass beside it."""
    return len(row["actions"]) == 1 and row["frames"] == 0 and row["step"] is None


class Parent:
    """One recorded run, read whole: `rows` (every line), `places` (the index of each decision's line)."""

    def __init__(self, path):
        self.path = path
        try:
            self.rows = list(kinds.rows(path))
        except kinds.NotTaken as error:
            raise Refused(f"{path}: a run with a fixture mark is no parent ({error})") from error
        except kinds.Disagrees as error:
            raise Refused(f"{path}: {error}") from error
        except (OSError, EOFError, ValueError) as error:
            raise Refused(f"{path}: not a whole record ({error})") from error
        if not self.rows or not isinstance(self.rows[-1].get("summary"), dict):
            raise Refused(f"{path}: cut short (no summary line)")
        self.summary = self.rows[-1]["summary"]
        self.places = [index for index, row in enumerate(self.rows) if "raw" in row]
        found = events.format_of(self.rows)
        if found != "current" or self.summary.get("record_format") != events.FORMAT:
            raise Refused(f"{path}: the record is {found} (format {events.FORMAT} is read)")
        if self.summary["outcome"] == "env_failure":
            raise Refused(f"{path}: it ended in an environment fault ({self.summary.get('failure')})")
        if self.summary["mode"] != E.FAST:
            raise Refused(f"{path}: played in another mode ({self.summary['mode']})")
        if [self.rows[index]["n"] for index in self.places] != list(range(self.summary["decisions"])):
            raise Refused(f"{path}: its decisions are not numbered 0 to {self.summary['decisions'] - 1}")
        if not self.places:
            raise Refused(f"{path}: it holds no decision")

    def decision(self, n):
        return self.rows[self.places[n]]

    def before(self, at):
        """Every line of decisions 0..at-1 (all of them, and what follows the last, where `at` is their
        number): decisions, fight record and fights, without the first line and the summary."""
        return self.rows[1 : self.places[at] if at < len(self.places) else len(self.rows) - 1]

    def told_of(self):
        """The decisions after which the observations stand that an advance looked at (play, boundaries)."""
        told = {row["of"] for row in self.rows if "boundaries" in row}
        last = self.decision(len(self.places) - 1)
        if len(last["actions"]) == 1 and not last["results"] and timed(last["actions"][0]):
            told.discard(last["n"])  # completed chunks alone do not make an answered advance
        return told

    def passed(self):
        """The decisions with a request done that was game time and nothing else (ftlenv/advance.py). A request that
        is no operation of the frame (a pick the loop holds, runner.Asking; what the bot asked that is no request at
        all) let no game time pass."""
        rows = map(self.decision, range(len(self.places)))
        pairs = ((row["n"], *pair) for row in rows for pair in zip(row["actions"], row["results"], strict=False))
        return {n for n, action, result in pairs if result["ok"] and timed(action)}

    def whole(self):
        """The digest of the whole record, its first line and its summary among the lines."""
        return digest(self.rows)

    def holds(self, conditions, salt, bot, launched):
        """That the run was played as its launch says (what its own record tells of it). launched: the seeds
        its manifest's starts name, None for a run without a manifest."""
        first, last, hours = self.decision(0)["raw"], self.summary, conditions["max_game_hours"]
        one = one_request(bot)
        try:
            most = limits(BOTS[bot], conditions).get("max_decisions", LIMIT)
        except LookupError as error:
            raise Refused(f"{self.path}: {error}") from error
        past = last["game_seconds"] > hours * 3600 or last["decisions"] >= most
        # out of limit (mask version 23 on; before it a run past its game hours ended "decision_limit"): the run's
        # hours gone, or a beacon's minutes, which the run's limits must then say
        out = last["outcome"] == "out_of_limit" and last.get("limit")
        timed = "beacon_minutes" in conditions.get("limits", {}) if out == "beacon" else out == "run"
        if launched is not None and last["seed"] not in launched:
            raise Refused(f"{self.path}: seed {last['seed']} is not among those its manifest launched")
        for what, mine, said in (
            ("seed of the file", last["seed"], int(self.path.name.split(".")[0])),
            ("seed", first["seed"], last["seed"]),
            ("mode", "fast", conditions["mode"]),
            ("random state", int(first["rng"], 16), ((last["seed"] + salt) * K + 2) % (1 << 64)),
            ("cheat", last["cheat"], conditions["cheat"]),
            ("bot", last["bot"], bot),
            ("difficulty", first["difficulty"], conditions.get("difficulty", 0)),
            ("Advanced Edition", first["advanced_edition"], conditions.get("advanced", False)),
            # a decision is only taken inside the limit, and a run that stops at it has passed it
            ("game hours", max(self.rows[place]["raw"]["sim_time"] for place in self.places) <= hours * 3600, True),
            ("game-hour limit", last["outcome"] != "decision_limit" or past, True),
            ("out of limit", last["outcome"] != "out_of_limit" or timed, True),
            ("out of the run's hours", out != "run" or last["game_seconds"] >= hours * 3600, True),
            ("decision limit", last["decisions"] <= most, True),
            ("loop", last.get("loop"), "one request at a time" if one else None),
            ("decisions of one request", not one or all(of_one(self.rows[place]) for place in self.places), True),
            ("advances told", self.told_of(), self.passed() if conditions.get("boundaries", False) else set()),
        ):
            if mine != said:
                raise Refused(f"{self.path}: {what} {mine!r} in the record, {said!r} in how it was launched")


class Plan:
    """What a census of replays or branches does (census --parent): for each seed the mark its record
    begins with, made before any game starts."""

    def __init__(self, kind, folder, bot, then, marks):
        self.kind, self.folder, self.bot, self.then, self.marks = kind, folder, bot, then, marks

    def fixture(self, seed):
        return {self.kind: self.marks[seed]}

    def course(self, seed):
        """Read anew by whoever plays it: a record changed in any line since the launch is refused."""
        return Course(self.parent(seed), self.marks[seed])

    def parent(self, seed):
        parent = Parent(self.folder / f"{seed}.jsonl.gz")
        if parent.whole() != self.marks[seed]["whole"]:
            raise Refused(f"{parent.path}: changed since this census was launched")
        return parent

    def parted(self, seed, path):
        """Where the branch recorded at `path` parted from its parent (parting.parted); None for a replay."""
        mark = self.marks[seed]
        if mark["kind"] == kinds.REPLAY:
            return None
        branch = list(kinds.rows(path, take=kinds.BRANCHES))
        return parted(branch, self.parent(seed).rows, mark["at"], lambda row: held(unmarked(row)))

    def conditions(self):
        """For the manifest: with the code this file is, which census's fingerprint does not cover."""
        code = hashlib.sha256()
        for name in ("replay.py", "gate.py", "parting.py"):
            code.update((ENV / "scripts" / name).read_bytes())
        marks = {str(seed): mark for seed, mark in self.marks.items()}
        return {"kind": self.kind, "replay_code": code.hexdigest()[:16], "marks": marks}


def positions(text, seeds):
    """--at: one decision number for every seed, or SEED:N,... with every seed named. -> {seed: N}"""
    try:
        if ":" not in text:
            return {seed: int(text) for seed in seeds}
        found = {int(seed): int(at) for seed, at in (item.split(":") for item in text.split(","))}
    except ValueError:
        raise Refused(f"--at {text!r}: one decision number, or SEED:N,...") from None
    if set(found) != set(seeds):
        raise Refused(f"--at names {sorted(found)}, --seeds {min(seeds)}-{max(seeds)}")
    return found


def launched(folder):
    """-> (the conditions the folder's runs were launched with, their code, the seeds launched), three Nones
    without a manifest."""
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return None, None, None
    recorded = json.loads(manifest.read_text())
    codes = {start.get("code") for start in recorded["starts"]}
    if len(codes) != 1:
        raise Refused(f"{folder}: started under different code")
    if recorded["conditions"].get("backend") != "vanilla" or "parent" in recorded["conditions"]:
        raise Refused(f"{folder}: no runs of play of this backend")
    seeds = set()
    for start in recorded["starts"]:
        first, last = map(int, start["seeds"].split("-"))
        seeds.update(range(first, last + 1))
    return recorded["conditions"], codes.pop(), seeds


def plan(args, conditions, code):
    """What census is asked for, with every seed's parent read and held to its launch. args: census's
    (parent, seeds, at, branch, null, replay, mix, then, other_code). conditions: what census would launch
    with, for a parent that has no manifest to take them from. code: the running code's fingerprint."""
    if sum((args.branch is not None, args.null, args.replay)) != 1:
        raise Refused("--parent goes with one of --branch INDEX, --null and --replay")
    if args.branch is not None and args.branch < 0:
        raise Refused("--branch: an index from 0")
    if args.replay == (args.at is not None):
        raise Refused("--at N goes with --branch and --null; --replay goes to the last decision")
    if args.mix and args.replay:
        raise Refused("--mix goes with --branch and --null: a replay writes nothing")
    folder = (ENV / args.parent).resolve()
    if not folder.is_dir() or ENV not in folder.parents:
        raise Refused(f"--parent {args.parent}: no folder of runs under env/")
    recorded, parent_code, started = launched(folder)
    taken = conditions if recorded is None else recorded
    mark = {"parent": str(folder.relative_to(ENV)), "parent_code": parent_code}
    mark["conditions"] = {name: taken[name] for name in CARRIED if name in taken}
    mark["conditions_from"] = "this launch" if recorded is None else "the parent's manifest"
    mark["confirmed"] = recorded is not None  # without a manifest nobody wrote down how the parent was launched
    mark["unconfirmed"] = ["boost"] if taken.get("boost") else []  # what no record holds
    own, other = (kinds.MIXED_NULL, kinds.MIXED) if args.mix else (kinds.NULL, kinds.ONCE)
    mark["kind"] = kinds.REPLAY if args.replay else own if args.null else other
    if parent_code != code:
        if not (args.other_code or "").strip():
            raise Refused(
                f"{args.parent}: recorded by code {parent_code or 'not recorded'}, this is {code}; "
                "if that is meant, say why with --other-code"
            )
        mark["other_code"] = {"running": code, "why": args.other_code}
    elif args.other_code is not None:
        raise Refused("--other-code: the parent was recorded by this code")
    bot = taken["bot"]
    if bot not in BOTS:
        raise Refused(f"{args.parent}: played by {bot}, which this code has not")
    if args.then and (args.replay or args.null):
        raise Refused("--then: nobody plays on after a replay, and a null branch goes on with the parent's bot")
    if args.then and one_request(args.then) != one_request(bot):
        raise Refused(f"--then {args.then}: plays the other loop than {bot}, whose requests are replayed")
    first, last = map(int, args.seeds.split("-"))
    seeds = range(first, last + 1)
    at = positions(args.at, seeds) if args.at is not None else {}
    marks = {}
    for seed in seeds:
        path = folder / f"{seed}.jsonl.gz"
        try:
            parent = Parent(path)
            parent.holds(taken, taken["salt"], bot, started)
        except (KeyError, TypeError, AttributeError, IndexError) as error:
            raise Refused(f"{path}: not the record of a run ({error!r})") from error
        decisions = len(parent.places)
        n = at.get(seed, decisions)
        if not args.replay and not 0 <= n < decisions:
            raise Refused(f"{parent.path}: no decision {n} (it has 0 to {decisions - 1})")
        standing = None if args.replay else (parent.decision(n).get("asking") or {}).get("aim")
        if standing is not None and not listed(args.then or bot):
            raise Refused(
                f"{parent.path}: at decision {n} the parent's beam pick {standing} stands, and --then {args.then} "
                "holds no pick: it is not handed the list, so not this pick's completions or its cancel, and where the "
                "loop tells it no count (no pause or beacon limit) it is not even told the pick stands, and an aim of "
                "its own would end it on another target; take a decision where none stands"
            )
        marks[seed] = {**mark, "seed": seed, "salt": taken["salt"], "bot": bot, "at": n}
        marks[seed]["digest"] = digest(parent.before(n))
        marks[seed]["whole"] = parent.whole()
        marks[seed]["follows"] = (args.then or bot) == bot
        if not args.replay:
            marks[seed]["index"] = args.branch
            own = parent.decision(n)["raw"]["rng"]
            marks[seed]["number"] = own if args.null else number(seed, taken["salt"], n, args.branch)
            if args.mix:
                marks[seed]["mix"] = resets.IDENTITY if args.null else resets.key_of(marks[seed]["number"])
                if not args.null and marks[seed]["mix"] == resets.IDENTITY:
                    raise Refused(f"{parent.path}: this index gives the key that changes no seed; take another")
    return Plan(E.REPLAY if args.replay else E.BRANCH, folder, bot, args.then or bot, marks)


class Held:
    """The run's record: every line of it passes the course on its way (runner.play)."""

    def __init__(self, log, course):
        self.log, self.course = log, course

    def write(self, text):
        self.log.write(text)  # first: a line that differs is the evidence
        self.course.line(json.loads(text))

    def flush(self):
        self.log.flush()

    def close(self):
        self.log.close()


class Course:
    """One run's way along its parent's record (runner.play, where each method is called)."""

    def __init__(self, parent, mark):
        self.n, self.follows, self.goal = None, mark["follows"], mark["at"]
        # whether the loop holds a beam's first pick: the parent's bot's up to the write, the playing bot's from it
        self.picks = self.onward = listed(mark["bot"])
        self.unasked = False  # the decision's requests were the record's, and no bot was asked for them
        self.writes = mark["kind"] in kinds.BRANCHES  # the random state, at the position
        # held to the parent's last line; else only up to the position
        self.whole = mark["kind"] in (kinds.REPLAY, *kinds.NULLS)
        # the lines still to be met (the first line aside; with the summary where all of it is held)
        self.rows = parent.rows[1:] if self.whole else parent.before(self.goal)
        self.next = 0  # the first of them not met
        self.asked = {row["n"]: row for row in self.rows if "raw" in row}
        self.places = {row["n"]: index for index, row in enumerate(self.rows) if "raw" in row}
        if not self.whole:  # the state at the position itself is held too; nothing after it is kept
            row = parent.decision(self.goal)
            self.asked[self.goal] = {name: row[name] for name in ("n", "raw", "seen")}
            self.places[self.goal] = len(self.rows)
        self.outcome = parent.summary["outcome"]
        self.reached = self.failed = None
        self.marks = []  # (decision, game seconds, wall seconds) at every replayed decision

    @property
    def free(self):
        """No line of the parent's is held any more: a branch with a number of its own, past its position."""
        return bool(self.reached) and not self.whole

    def fault(self, what):
        self.failed = True
        raise ReplayDiffers(f"decision {self.n}: {what}")

    def holding(self, log):
        self.started, self.log = time.monotonic(), log
        return log and Held(log, self)

    def due(self, n):
        if self.free:
            return
        self.n = n
        if self.log is None:
            self.fault("a run that follows a record keeps one")
        if n not in self.places:
            self.fault("the record has no such decision")
        if self.next != self.places[n]:
            self.fault(f"{self.places[n] - self.next} lines of the record were not met")

    def at(self, raw, n):
        if self.free:
            return
        row = self.asked[n]
        fields = differences(raw, row["raw"])
        if fields or repr(raw) != repr(row["raw"]):
            self.fault(f"the state: {len(fields)} fields, e.g. {fields[:4]}" if fields else "the order of its keys")
        if self.reached is None:
            self.marks.append((n, raw["sim_time"], time.monotonic() - self.started))

    def listed(self, bot):
        """The loop counts as the parent's did up to the position (runner.Asking, held to the record's "asking" and
        "seen" there), and from the write on for the bot that plays (roll)."""
        self.onward = getattr(bot, "listed", False)
        return self.picks

    def roll(self, env, seen, onward):
        if self.free:
            return None
        if self.n == 0 and env.game.evals:
            self.fault("the game was given code before the run")
        row = self.asked[self.n]
        if seen != row["seen"]:
            self.fault(f"what the bot is given: {seen}, {row['seen']} in the record")
        if not self.writes or self.reached or self.n != self.goal:
            return None
        # what the bot that plays on is given of the state before the write, the loop counting for it from here
        self.rolled_at = onward(self.onward)
        rolled = env.roll()
        self.reached = self.told()
        if not self.whole:
            self.rows, self.asked, self.places = [], {}, {}
        return rolled

    def decide(self, ask, seen):
        if self.reached and self.n == self.goal and seen != self.rolled_at:
            self.fault("what the bot is given is not what the record's was: the roll shows")
        if self.free:
            self.n, self.unasked = None, False
            return ask()
        row = self.asked[self.n]
        self.unasked = not self.follows
        if self.unasked:
            return copy.deepcopy(row["actions"]), row["frames"]
        actions, frames = ask()
        asks = json.loads(json.dumps(actions))
        if repr(asks) != repr(row["actions"]):
            self.fault(f"the bot asks for {asks}, in the record for {row['actions']}")
        if self.reached:  # a null branch, past its position: the parent's bot plays, held to the record
            return actions, frames
        # the frames are those after the requests (runner.perform raises them, never lowers them)
        return copy.deepcopy(row["actions"]), row["frames"]

    def tell(self, last):
        return None if self.unasked else last

    def answered(self, results):
        if self.free or self.n is None:
            return
        told, row = results[-1], self.asked[self.n]
        index, theirs = len(results) - 1, row["results"]
        mine = json.loads(json.dumps(told))
        if index >= len(theirs):
            self.fault(f"answer {index}: the record has {len(theirs)}")
        fields = differences(mine, theirs[index], ".results")
        if fields or repr(mine) != repr(theirs[index]):
            self.fault(f"the answer to request {index}: {fields[:4] or 'the order of its keys'} ({mine!r:.200})")

    def stepping(self, results, frames):
        if self.free or self.n is None:
            return
        row = self.asked[self.n]
        if len(results) != len(row["results"]):
            self.fault(f".results: {len(results)} answers, {len(row['results'])} in the record")
        if frames != row["frames"]:
            self.fault(f".frames: {frames} frames, {row['frames']} in the record")

    def line(self, row):
        if self.free or self.failed or "summary" in row:
            return
        if self.next >= len(self.rows) or "summary" in self.rows[self.next]:
            self.fault(f"a line {line_kind(row)} after the record's last")
        found = difference(row, self.rows[self.next])
        if found:
            self.fault(f"line {line_kind(row)}: {found}")
        self.next += 1

    def told(self):
        """What the summary says of the way: the position's last replayed decision, the game time there, and
        the wall seconds since the run began (its game's launch included) there and on the way."""
        n, seconds, wall = self.marks[-1]
        return {"n": n, "game_seconds": seconds, "wall": {"seconds": wall, "curve": self.marks[::CURVE]}}

    def refuse(self, summary, what):
        """The run is not what the record says, found where it ends: the environment's fault, in the summary."""
        self.failed = True
        summary.pop("reached", None)
        summary["ended_as"] = summary["outcome"]
        summary["outcome"] = "env_failure"
        summary["failure"] = ReplayDiffers.__name__
        summary["detail"] = what

    def close(self, summary):
        if summary["outcome"] == "env_failure":
            self.failed = True  # the lines that close a run that failed are in no record
        elif not self.whole:
            if not self.reached:
                what = f"decision {len(self.marks)}: the run ended ({summary['outcome']}) before decision {self.goal}"
                self.refuse(summary, what)
        elif summary["outcome"] != self.outcome or summary["decisions"] != len(self.asked):
            self.refuse(
                summary,
                f"decision {summary['decisions']}: the run ended ({summary['outcome']}), "
                f"the record's after {len(self.asked)} decisions ({self.outcome})",
            )
        elif not self.reached and not self.writes:
            self.reached = self.told()
        if self.reached and not (self.failed and self.whole):
            summary["reached"] = dict(self.reached)

    def ended(self, summary):
        if not self.whole or self.failed or summary["outcome"] == "env_failure":
            return
        last = len(self.rows) - 1
        if self.next != last:
            self.refuse(summary, f"after the last decision: {last - self.next} lines of the record were not met")
            return
        row = unmarked({"summary": json.loads(json.dumps(summary))})
        found = difference(row, unmarked(self.rows[last]))
        if found:
            self.refuse(summary, f"after the last decision: the summary: {found}")
