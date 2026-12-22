"""Checks of the advance requests (ftlenv/advance.py).

On the running game, inside the container (just advancecheck):

  play NAME --seeds 901-908 [--bot one-request-event] [--difficulty hard] [--advanced on] [--display 140]
       [--fuel N] [--augment NAME]
       --question ... --decides ... --direction ... --stop ...

Four games of one seed in lockstep, each given the same requests of the one-at-a-time test bot
(one-request-event, or one-request-medium: the screen shakes for 12 frames after a hit, and a hit is
mostly a listed change, so the advances that go on over a boundary at which it shakes are medium ones;
through runner.play, recorded as census records it). At every advance of it the first game takes it; the
second takes as many advance_short as it took steps, with nothing between but readings of how long the
screen still shakes; the third lets the same number of frames pass in one step, read once; the fourth takes
them one advance_frame at a time, and shows at the frame of every boundary of the first what the first showed
there; every reply of it is held to its own frame (one_frame). After every request the whole raw state of the four
must be the same, the generator's state and the loop counter included, what the collector tells beside it and what
they sounded (FTLEnv.heard: the list is the same however the time was cut), and after every decision the fight
records (refold). In the second game each step
is also held to the rule: no step before the last may show a stop of the game's nor (of advance_event) a
listed change, by advance.py and by the second telling below. One line per advance that was held equal in
checks/SEED.jsonl.gz; a seed that failed (an environment fault, the check's own findings among them) makes
the command fail, and so does a check of no advance. If the leader freezes before answering, all three
followers must freeze on that same request. A follower freezing alone is a parting of the games.
Looking seeds only; the criterion is stated at launch, as census's. --fuel N: what the ships are given at
the start; --augment NAME: an augmentation given to our ship there by the game's own ShipObject::AddAugmentation
(0x4d8850). Test fixtures, which the runs say of themselves: with no fuel the bot waits (the game time of a WAIT), and
ENERGY_SHIELD is a super shield of ours.

From recorded runs, on the Mac, reads only (just advanceread). A folder (under env/runs) that is not there
or holds no run is refused, and what there was nothing to read of does not pass (runs of play are read and this
tool's own with --fuel, how many of each is printed, and a replay or a branch is refused); recount and stops refuse a
run with no advance, or with one whose boundaries were not recorded (--boundaries):

  recount FOLDER ...  every advance: the observations at its boundaries are whole (the first is what the bot
                      was given, the last what it was given next; each is so many frames on from the decision as it
                      should be, by its clock: STEP a step, the last the frames answered, which the run's and the
                      game's own counts of frames say too; no step and no advance is longer than it was asked for but
                      over the end of a wait or flight); and what its answer says,
                      told a
                      second time from them (recount and game_word, below: written apart from advance.py's):
                      the changes and what stopped it, and that no step before the last shows a stop of the
                      game's nor (of advance_event) a listed change. In a run whose record says the coverage
                      aid was on ("cheat"), the aid writes into the game between the last boundary and the next
                      decision: there the two are not held to each other, and how many were not is printed
  stops FOLDER ...    how many steps an advance_event ran, what stopped it and which entries, in fights and outside:
                      it reads what the answers say and checks nothing (its counts stand after a recount of the same
                      folders passed, and not without)
  cost FOLDER ...     the wall clock a game second took (runs of either loop)
  hidden FOLDER ...   values the mask does not pass, changed in recorded states: the stop and the answer
                      stay what they were; and each listed value changed: its entry fires
"""

import argparse
import collections
import copy
import gzip
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
from census import criterion, fingerprint, machine
from ftlenv import env as E
from ftlenv import frame, kinds, seeds
from ftlenv.advance import EVENT, LIST, MEDIUM, STEP, Step, changes, game_stop, stands, still_falling
from ftlenv.bots import BOTS
from ftlenv.bots.one_request import OneRequestEvent, OneRequestMedium
from ftlenv.events import FIELDS, named
from ftlenv.game import GameError, GameFrozen, hold_display, hold_run, own_line, result_name
from ftlenv.runner import ONE_REQUEST_LIMITS, limits, play
from ftlenv.shape import CONTAINERS
from ftlenv.sounds import Hearing
from ftlenv.visible import digest, mask
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"
DIFFICULTY = {"easy": 0, "normal": 1, "hard": 2}
NAMES = ("shorts", "one step", "frames")  # the games that follow
CLOCK = 0.306  # frames: what a time to a hundredth of a second may be off by (0.3), and the floats it is made of
CAPS = {"advance_frame": 1, "advance_short": STEP, "advance_medium": MEDIUM, "advance_event": EVENT}


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            place
            for key in sorted(set(a) | set(b))
            for place in (differences(a[key], b[key], f"{path}.{key}") if key in a and key in b else [f"{path}.{key}"])
        ]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if type(a) is type(b) and a == b else [path]


def fighting(raw):
    enemy = raw.get("enemy")
    return bool(enemy and enemy["hostile"] and not enemy["destroyed"])


# ---- on the running game ----


class Unequal(GameError):
    """The games of one seed are no longer in one state: the check's own finding."""


# an augmentation by its name; the name is a std::string of the game's own (0x72d5e0, its constructor from a text)
AUGMENT = """local text, at = %s, native_call(0x70fd80, 'l', 256) -- operator new
    for i = 1, #text + 1 do mem_write(at + 31 + i, 'u8', text:byte(i) or 0) end
    native_call(0x72d5e0, 'v', at, at + 32, at + 8)
    native_call(0x4d8850, 'v', _G.Game.addr(_G.Game.player(_G.Game.app().world)), at)"""


class Fuelled(VanillaEnv):
    """The environment, and what a test fixture gives our ship at the start of a run."""

    def __init__(self, *args, fuel=None, augment=None, **kwargs):
        super().__init__(*args, **kwargs)
        given = {"fuel": fuel, "augment": augment}
        self.fixture = {name: value for name, value in given.items() if value is not None} or None

    def reset(self, seed):
        raw = super().reset(seed)
        if self.fixture and "fuel" in self.fixture:
            self.write("fuel", f"local G=_G.Game; G.player(G.app().world).fuel_count = {self.fixture['fuel']}")
        if self.fixture and "augment" in self.fixture:
            self.write("augment", AUGMENT % json.dumps(self.fixture["augment"]))
        return self.observe() if self.fixture else raw


def summed(event):
    """Whether a record is a crew sum: a member's health changed by one cause, under no projectile."""
    return event[0] == "crew" and event[1 + FIELDS["crew"].index("projectile")] is None


def early(event):
    """Whether a record is of the two kinds the bridge finds between two loops: an AI's task the game itself
    cleared, and a boarder come aboard. Found at a reading, it is of the frame read at; found by a step that goes on
    over that edge, of the next one."""
    record = named(event)
    return (event[0], record.get("by")) == ("task", "cleared") or (event[0], record.get("how")) == (
        "intruder",
        "boarded",
    )


def health_parts(batch, start):
    """Check the health at each endpoint whose contributing writes are known. The bridge writes a member's sums
    in the order of their first writes. Their last writes can interleave across causes. A one-call row gives
    its first frame exactly, and a second sum of one cause starts after its predecessor was flushed.

    DirectModifyHealth (0x482460) clamps a change to zero and the maximum. Kill (0x4835e0) sets zero, Restart
    (0x483300, also used by Clone) sets maximum health, and SetHealthBoost (0x483470) changes health with the
    maximum. crew_change takes the actual difference after these calls, including any clamp or set. Constructors
    initialize a new lifetime. ImportShip writes health directly when loading a save, which the run refuses."""
    members = collections.defaultdict(list)
    for event in batch:
        if event[0] == "crew":
            row = named(event)
            members[row["member"]].append(row)
    for member, rows in members.items():
        earliest, last, spans = start, {}, []
        for row in rows:
            key = row["cause"], row["projectile"]
            earliest = max(earliest, last.get(key, start), row["frame"] if row["calls"] == 1 else start)
            if earliest > row["frame"]:
                yield f"member {member}: writes out of frame order: {row}"
            spans.append((earliest, row["frame"]))
            last[key] = row["frame"]
        initial = None
        for i, row in enumerate(rows):
            # Find the total change through this last write. A sum still open here has an unknown partial
            # change, so its presence makes this endpoint indeterminate.
            changes = [row["change"]]
            for j, other in enumerate(rows):
                if j == i:
                    continue
                first, end = spans[j]
                same = (row["cause"], row["projectile"]) == (other["cause"], other["projectile"])
                separate = same or row["projectile"] is not None or other["projectile"] is not None
                if end < row["frame"] or (j < i and (other["calls"] == 1 or separate)):
                    changes.append(other["change"])
                elif first > row["frame"] or (i < j and (row["calls"] == 1 or separate)):
                    continue
                else:
                    break
            else:
                implied = row["health"] - math.fsum(changes)
                if initial is not None and implied != initial:
                    yield f"member {member}: health {row['health']} disagrees with the recorded changes: {row}"
                initial = implied


def refold(coarse, fine, bounds):
    """What keeps two fight records of one play from being one, the second of a game that was read more often.
    Folded, and nothing else:
      a crew sum (summed) is written at each reading. One of the first record is as many of the second, of the same
      member, cause and flags, as make up its count of changes, one after another: their changes add up to its own
      exactly, one of them died where it did, and the last of them has its frame, place and health. Each identifies the
      member by the lifetime number held at the health write. Where the sums stand
      among the other records (where a reading was) is held only to this: after a sum comes no other record of an
      earlier frame. Its intermediate health is held by health_parts.
      Each part falls within the two readings (bounds), in time order within its sum.
      a record of the two kinds of `early` may be one frame earlier in the second."""
    rest = [[event for event in batch if not summed(event)] for batch in (coarse, fine)]
    wrong = [f"{len(rest[0])} records against {len(rest[1])}"] if len(rest[0]) != len(rest[1]) else []
    for one, two in zip(*rest, strict=False):
        moved = [two[0], two[1] + 1, *two[2:]] if early(two) else two
        if one not in (two, moved):
            wrong.append(f"{one} against {two}")
    for batch in (coarse, fine):
        start, end = bounds
        wrong.extend(f"outside frames {start} to {end}: {e}" for e in batch if summed(e) and not start <= e[1] <= end)
        wrong.extend(health_parts(batch, start))
        for sum_, after in itertools.combinations(batch, 2):
            if summed(sum_) and not summed(after) and after[1] < sum_[1]:
                wrong.append(f"{after} after {sum_}")
    left = [event for event in fine if summed(event)]
    change, calls, died = (1 + FIELDS["crew"].index(name) for name in ("change", "calls", "died"))
    identity = [1 + FIELDS["crew"].index(name) for name in ("member", "cause", "drone", "enemy_crew")]
    for total in filter(summed, coarse):
        parts = []
        for part in list(left):
            if sum(one[calls] for one in parts) >= total[calls]:
                break
            if all(total[i] == part[i] for i in identity):
                parts.append(part)
                left.remove(part)
        made = parts and list(parts[-1])
        if any(a[1] > b[1] for a, b in itertools.pairwise(parts)):
            wrong.append(f"parts out of frame order: {parts}")
        if made:
            made[change] = math.fsum(one[change] for one in parts)
            made[calls] = sum(one[calls] for one in parts)
            made[died] = any(one[died] for one in parts)
        if made != total:
            wrong.append(f"{total} against {parts}")
    return wrong + [f"nothing against {part}" for part in left]


def unlike(one, two):
    """What keeps two fight records of one play, read alike, from being one: nothing is folded."""
    return [f"{a} against {b}" for a, b in itertools.zip_longest(one, two) if a != b]


class Lockstep(Fuelled):
    """The first of four games; the others follow it request by request (the module text)."""

    def __init__(self, *args, followers=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.followers, self.checks = followers, []
        self.left = None, None  # what the second telling's last step left, and the frame it ended at

    def reset(self, seed):
        self.frozen_together = False
        self.record_start = 0
        raw = super().reset(seed)
        for other in self.followers:
            other.reset(seed)
        self.hold("the start")
        return raw

    def hold(self, what):
        """The whole state of the four, what the collector tells beside it (the pending arrival among it) and what they
        sounded included."""
        mine = self.current()
        for name, other in zip(NAMES, self.followers, strict=True):
            found = differences(mine, other.current()) + differences(self.aside, other.aside, ".aside")
            found += differences(self.heard(), other.heard(), "heard")
            if found:
                raise Unequal(f"{what}: {name} differs in {len(found)} places, e.g. {found[:6]}")

    def take_events(self):
        """The fight record since the last call. The second game was read as the first was: the same record. The
        third was read less often, the fourth more often: the same but for what that changes (refold)."""
        mine = super().take_events()
        shorts, step, frames = (other.take_events() for other in self.followers)
        if self.frozen_together:
            # All four took the original request. The final event can be past the last whole state.
            for name, batch in zip(NAMES, (shorts, step, frames), strict=True):
                if batch != mine:
                    raise Unequal(f"the fight record at the freeze: {name} differs")
            return mine
        bounds = self.record_start, self.frames
        self.record_start = self.frames
        for name, found in zip(
            NAMES,
            (
                unlike(mine, shorts),
                refold(step, mine, bounds),
                refold(mine, frames, bounds),
            ),
            strict=True,
        ):
            if found:
                raise Unequal(f"the fight record: {name} differs in {len(found)} places, e.g. {found[:6]}")
        return mine

    def final(self):
        super().final()
        for other in self.followers:
            other.final()

    def do(self, action, shown=None, evidence=None):
        long_advance = action.get("type") in ("advance_event", "advance_medium")
        if long_advance:
            start, self.boundaries = self.current(), []
        try:
            answer = super().do(action, shown, evidence)
        except GameFrozen:
            # With no answer there is no completed frame count for the three decompositions.
            # Each follower is still at the start of this request. Compare their actual outcomes.
            self.follow_request(action, frozen=True)
            self.frozen_together = True
            raise
        except (frame.ActionError, frame.NotShown, frame.Malformed):
            self.follow_request(action, frozen=False)
            self.hold(json.dumps(action))
            raise
        if not long_advance:
            self.follow_request(action, frozen=False)
            self.hold(json.dumps(action))
            return answer
        try:
            self.follow_advance(action, start, answer)
        except GameFrozen as error:
            raise Unequal(f"{action}: a follower froze after the leader answered") from error
        return answer

    def follow_request(self, action, *, frozen):
        for name, other in zip(NAMES, self.followers, strict=True):
            try:
                other.do(action)
            except GameFrozen as error:
                if not frozen:
                    raise Unequal(f"{action}: only a follower ({name}) froze") from error
                continue
            except (frame.ActionError, frame.NotShown, frame.Malformed):
                pass
            if frozen:
                raise Unequal(f"{action}: the leader froze and {name} answered")

    def follow_advance(self, action, start, answer):
        check = {
            "frame": self.frames - answer["frames"],
            "fight": fighting(start),
            "answer": answer,
            "steps": len(self.boundaries),
            "shake": [],
            "flying": len(start["space"]["projectiles"]),
        }
        self.shorts(check, stopping=action["type"] == "advance_event")
        self.followers[1].step(answer["frames"])
        self.frames_one_by_one(check)
        self.hold(f"{action['type']} at frame {check['frame']}: {answer}")
        self.checks.append(check)

    def given(self):
        super().given()
        for other in self.followers:
            other.given()

    def shorts(self, check, stopping):
        """The second game: as many short advances as the first took steps, each held to the rule."""
        other, answer = self.followers[0], check["answer"]
        other.boundaries, count = [], 0
        left, at = self.left
        left = left if at == check["frame"] else None
        for index in range(check["steps"]):
            before, kept = mask(other.current()), other.kept
            falling = still_falling(kept[1] if kept and kept[0] == other.frames else None, before)
            check["shake"].append(round(other.read("shake")["timer"], 4))
            count += other.do({"type": "advance_short"})["frames"]
            after = mask(other.current())
            seen = changes(Step(before, after, falling)) if stopping else ()
            game = game_stop(before, after)
            again, left = recount(before, after, left)
            if game_word(before, after) != game or (stopping and again != set(seen)):
                raise Unequal(f"step {index + 1}: {seen} {game}; {sorted(again)} {game_word(before, after)} retold")
            last = index == check["steps"] - 1
            if not last and (seen or game):
                raise Unequal(f"step {index + 1} of {check['steps']} shows {seen} {game}: the stop came later")
            why = game or ("listed" if seen else "cap")
            if last and (list(seen) != answer["changes"] or why != answer["stopped"]):
                raise Unequal(f"the last step shows {seen} {game}, the answer says {answer}")
        check["shake"].append(round(other.read("shake")["timer"], 4))
        if count != answer["frames"] or other.boundaries != self.boundaries:
            raise Unequal(f"{count} frames in shorts against {answer['frames']}, or other observations on the way")
        self.left = left, check["frame"] + count

    def frames_one_by_one(self, check):
        """The fourth game: a frame at a time, every reply held to its own frame (one_frame). (An arrival shows at its
        own frame there, and no stop of the game's but at the last frame.)"""
        other, left = self.followers[2], check["answer"]["frames"]
        other.boundaries, shown, requests = [], {}, 0
        start, raw = other.frames, other.current()
        before = mask(raw)
        while left > 0:
            answer = other.do({"type": "advance_frame"})
            left, requests = left - answer["frames"], requests + 1
            if len(other.boundaries) != requests:
                raise Unequal(f"{len(other.boundaries)} boundaries of {requests} frames")
            shown[other.frames - start] = other.boundaries[-1]
            was, raw = raw, other.current()
            passed = {name: raw[name] - was[name] for name in ("sim_frames", "tick")}
            wrong = one_frame(answer, before, other.boundaries[-1], passed, left)
            if wrong:
                raise Unequal(f"frame {requests}, {left} before the stop, answers {answer}: {wrong}")
            before = other.boundaries[-1]
        if left < 0:
            raise Unequal(f"{-left} frames too many, one at a time")
        ends = [*range(STEP, STEP * check["steps"], STEP), check["answer"]["frames"]]
        if [shown.get(at) for at in ends] != self.boundaries:
            raise Unequal(f"a frame at a time, another observation at one of the frames {ends}")
        check["one by one"] = requests


def one_frame(answer, before, after, passed, left):
    """What is wrong with one reply of the fourth game, None for nothing: held to the observations at its two ends, to
    what the clocks of the states there counted (passed) and to the frames of the advance still to come."""
    ran, word = answer["frames"], game_word(before, after)
    if set(passed.values()) != {ran}:
        return f"{passed} passed"
    if ran != 1 and not 1 <= ran <= 1 + extra_frames(before, after):
        return "more than a frame, and no arrival in it"
    if answer["changes"] or answer["stopped"] != (word or "cap"):
        return f"{word or 'cap'} is shown, and no change is told by a frame"
    return f"{word} is shown before the stop" if left > 0 and word not in (None, "arrival") else None


def tally(checks):
    """What the criterion counts: advances in fights held equal, those with the screen shaking at some
    boundary, those of more than one step, those begun with projectiles in flight, those stopped off the cap
    and the frames taken one at a time."""
    fights = [check for check in checks if check["fight"]]
    shaking = [check for check in checks if max(check["shake"], default=0) > 0]
    return {
        "advances": len(checks),
        "in fights": len(fights),
        "in fights, more than one step": sum(check["steps"] > 1 for check in fights),
        "in fights, projectiles in flight": sum(check["flying"] > 0 for check in fights),
        "in fights, stopped before the cap": sum(check["answer"]["stopped"] != "cap" for check in fights),
        "stopped by the game": sum(check["answer"]["stopped"] not in ("cap", "listed") for check in checks),
        "stopped by the game within a step": sum(check["answer"]["frames"] % STEP > 0 for check in checks),
        "frames one by one": sum(check["one by one"] for check in checks),
        "shaking": len(shaking),
        "shaking across a boundary inside": sum(
            check["steps"] > 1 and any(timer > 0 for timer in check["shake"][1:-1]) for check in shaking
        ),
    }


def on_the_game(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="901-901")
    parser.add_argument("--bot", choices=(OneRequestEvent.name, OneRequestMedium.name), default=OneRequestEvent.name)
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY), default="hard")
    parser.add_argument("--advanced", choices=("on", "off"), default="on")
    parser.add_argument("--display", type=int, default=140)
    parser.add_argument("--fuel", type=int)
    parser.add_argument("--augment")
    for name in seeds.CRITERION:
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    args.salt = 0
    stated, problem = criterion(args)
    first, last = map(int, args.seeds.split("-"))
    problem = problem or seeds.refuse_unless_looking(range(first, last + 1))
    if problem:
        sys.exit(f"advancecheck: {problem}")
    if "/" in args.name:
        sys.exit("advancecheck: a run name is one plain folder")
    hold_run(args.name)
    for index in range(4):
        hold_display(args.display + index)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"advancecheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)
    conditions = {
        "tool": "advancecheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "bot": args.bot,
        "limits": ONE_REQUEST_LIMITS,
        "difficulty": DIFFICULTY[args.difficulty],
        "advanced": args.advanced == "on",
        **({} if args.fuel is None else {"fuel": args.fuel}),
        **({} if args.augment is None else {"augment": args.augment}),
    }
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
        "machine": machine(),
    }
    record = {"name": args.name, "conditions": conditions, "stated": stated, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {"difficulty": conditions["difficulty"], "advanced": conditions["advanced"]}
    start |= {"fuel": args.fuel, "augment": args.augment}
    followers = [Fuelled(f"{args.name}-{n}", args.display + n, mode=E.FAST, **start) for n in (1, 2, 3)]
    game = Lockstep(args.name, args.display, mode=E.FAST, followers=followers, **start)
    every, failed = [], []
    try:
        for seed in range(first, last + 1):
            game.checks, game.left = [], (None, None)
            bot = BOTS[args.bot]()
            summary = play(game, bot, seed, log_path=out / f"{seed}.jsonl.gz", **limits(bot, conditions))
            with kinds.summary_file(out).open("a") as file:
                file.write(json.dumps(summary) + "\n")
            with gzip.open(out / "checks" / f"{seed}.jsonl.gz", "wt") as file:
                for check in game.checks:
                    file.write(json.dumps(check) + "\n")
            every += game.checks
            failed += [seed] if summary["outcome"] == "env_failure" or not game.checks else []
            detail = own_line(summary.get("detail", ""))[-400:]
            outcome = f"{result_name(summary)} {summary.get('failure', '')} {detail}"
            print(f"seed {seed}: {outcome}", tally(game.checks), flush=True)
        print("all:", tally(every), f"failed seeds: {failed}" if failed or not every else "no seed failed")
    finally:
        for one in (game, *followers):
            one.close()
    return 1 if failed or not every else 0


# ---- from recorded runs ----


# The kinds of run the readings take (ftlenv/kinds.py): those of play, and this tool's own with --fuel. Never a replay
# or a branch, which are another run's requests over again.
TAKES = (kinds.PLAY, kinds.FIXTURE)


def rows_of(path):
    return list(kinds.rows(path, take=TAKES))


def runs_of(folders):
    for folder in folders:
        paths = sorted((RUNS / folder).glob("*.jsonl.gz"))
        if not paths:
            sys.exit(f"advancecheck: {folder}: no run there ({RUNS / folder})")
        for path in paths:
            yield f"{folder}/{path.name.removesuffix('.jsonl.gz')}", rows_of(path)
        print(f"== {folder}: runs read: {kinds.count(map(kinds.of_record, paths))}")


def advances(rows):
    """Every advance of a run that let time pass: (decision line, answer, the observations at its
    boundaries, the decision's own first; None for a run recorded without them)."""
    looked = {row["of"]: row["boundaries"] for row in rows if "boundaries" in row}
    for row in rows:
        if "raw" not in row or not row["actions"] or not row["actions"][0]["type"].startswith("advance_"):
            continue  # (a run of the present loop has none)
        if "freeze" in row and not row["results"]:
            continue  # the last request had no answer
        if not row["results"][0]["ok"]:
            continue
        # (of the game alone, as the frame looks at it: the count of the loop that asked is held apart, not_whole)
        seen = [mask(row["raw"], row.get("heard")), *looked[row["n"]]] if row["n"] in looked else None
        yield row, row["results"][0]["result"], seen


def advances_looked_at(folders):
    """Every run with its advances, all of them with the observations at their boundaries: another run is
    none of those to read."""
    for name, rows in runs_of(folders):
        found = list(advances(rows))
        if not found:
            sys.exit(f"advancecheck: {name}: no advance in it")
        bare = [row["n"] for row, _, seen in found if seen is None]
        if bare:
            sys.exit(f"advancecheck: {name}: no boundaries recorded of {len(bare)} advances (decision {bare[0]} ...)")
        yield name, rows, found


def lost(x, y):
    return x is not None and y is not None and x > y


def by_kind(rows, *keys):
    return sorted("|".join(str(row[key]) for key in keys) for row in rows)


def new_kind(x, y):
    y = list(y)
    for one in x:
        if one in y:
            y.remove(one)
    return len(y) > 0


def not_ours(rows):
    return [row for row in rows if row["owner"] != 0]


def filled(v, w, value, top):
    return None not in (v[value], w[value]) and v[value] < v[top] and w[value] >= w[top]


def let_go(v, w, more):
    """Whether the bar of one of our weapons went round, or one of the charges it keeps left it, with a target set and
    the power on. The bar is pixels, of a height that is no count of seconds. Off by the second boundary: the bar
    runs out by itself, and empty it loses what it kept; what went is a shot's only where there are more shots of
    ours in space (more).
    A small commitment of a powered chain weapon followed by loss of power is reported as a firing if
    another own projectile appears, and is missed otherwise. The fallback attributes any increase of an own
    projectile type to the weapon."""
    if any(one[name] is None for one in (v, w) for name in ("charge", "max_charge")):
        return False
    levels, gone = w["charge_level"] - v["charge_level"], v["charge"] - w["charge"]
    if v["targets"] < 1 or levels > 0 or v["powered"] is not True:
        return False
    went = 2 * gone > v["max_charge"] or (levels < 0 and v["charge_levels"] > v["charge_level"])
    return went and (w["powered"] is True or more)


def recount(a, b, left=None):
    """The listed changes between two observations, told a second time: from the owner's list and the
    mask's values, in none of advance.py's words. left: what the step that ended at the first of them left
    (None: no step did). -> (names, what this one leaves: who is losing health, of whom, and who was before)"""
    pa, pb = a["player"], b["player"]
    crew, left = recount_crew(pa, pb, left, b["enemy"])
    out = recount_ship(a, b) | recount_rooms(pa, pb) | recount_panels(a, b) | crew
    if a["enemy"] and b["enemy"] and a["enemy"]["name"] == b["enemy"]["name"]:
        out |= recount_enemy(a, b)
    return out, left


def game_word(a, b):
    """The game's own stop at the second of two observations, None where it has none: told a second time, from
    what stands on the screen."""
    if b["event"] is not None:
        return "event"
    if b["gameover"]:
        return "gameover"
    flying = [o["player"]["jumping"] for o in (a, b)]
    screens = sorted(b["windows"])
    if screens and "choice" not in screens and not flying[1]:
        return "window:" + screens[0]

    return "arrival" if flying == [True, False] or wait_ended(a, b) else None


def extra_frames(before, after):
    """A wait ending may exhaust the bridge's allowance. A flight ending delays the decision by at most one.
    A dialog still opening has not by itself extended a step in the records."""
    if wait_ended(before, after):
        return E.STEP_OVER
    return int(before["player"]["jumping"] and not after["player"]["jumping"])


def wait_ended(a, b):
    """Whether a WAIT ran at the first of two observations and runs no more at the second."""

    def on_the_waiting_map(o):
        return set(o["windows"]) <= {"choice"} and o["can"] is not None and o["can"]["close"] is False

    return on_the_waiting_map(a) and not on_the_waiting_map(b)


def recount_ship(a, b):
    pa, pb = a["player"], b["player"]
    shots = [by_kind(not_ours(o["projectiles"]), "owner", "type") for o in (a, b)]
    out = {"projectile_appeared"} if new_kind(*shots) else set()
    out |= {"own_hull_lower"} if lost(pa["hull"], pb["hull"]) else set()
    if pa["shields"] and pb["shields"] and lost(pa["shields"]["layers"], pb["shields"]["layers"]):
        out.add("own_shield_lower")
    if pa["shields"] and pb["shields"] and lost(pa["shields"]["super"], pb["shields"]["super"]):
        out.add("own_super_shield_lower")
    for r, s in ((r, s) for s in pb["systems"] for r in pa["systems"] if r["id"] == s["id"]):
        out |= {"own_system_damaged"} if lost(r["health"], s["health"]) else set()
        out |= {"own_system_ioned"} if lost(s["ion_locks"], r["ion_locks"]) else set()
        out |= {"own_system_repaired"} if filled(r, s, "health", "max_health") else set()
    own = [by_kind([shot for shot in o["projectiles"] if shot["owner"] == 0], "type") for o in (a, b)]
    for v, w in ((v, w) for w in pb["weapons"] for v in pa["weapons"]):
        same = (v["slot"], v["name"]) == (w["slot"], w["name"])
        out |= {"own_weapon_charged"} if same and filled(v, w, "charge_level", "charge_levels") else set()
        out |= {"own_weapon_fired"} if same and let_go(v, w, new_kind(*own)) else set()
    out |= {"ftl_charged"} if filled(pa, pb, "ftl_charge", "ftl_charge_max") else set()
    return out | ({"intruders_gone"} if pa["intruder_alert"] and not pb["intruder_alert"] else set())


def recount_panels(a, b):
    out = set()
    if a["warnings"] and b["warnings"]:
        for k in ("sun", "pulsar", "pds"):
            if a["warnings"][k] is False and b["warnings"][k] is True:
                out.add(f"{k}_warning")
    if any(o["windows"] != [] or o["map"]["open"] is not False for o in (a, b)):
        return out
    for panel, label in (("cloak", "cloak"), ("battery", "battery"), ("hacking", "hacking"), ("mind", "mind_control")):
        old, new = a[panel], b[panel]
        if old is None or new is None:
            continue
        if (old["lit"], new["lit"]) == (False, True):
            out.add(f"own_{label}_usable")
        field = {"cloak": "on", "battery": "on", "hacking": "pulse", "mind": "fill"}[panel]
        if old[field] is not None and old[field] > 0 and new[field] == 0:
            out.add(f"own_{label}_ended")
    if (
        a["teleporter"]
        and b["teleporter"]
        and any(a["teleporter"][k] is False and b["teleporter"][k] is True for k in ("send", "recall"))
    ):
        out.add("own_teleporter_usable")
    drones = {(d["slot"], d["name"]): d for d in a["player"]["drones"]}
    for drone in b["player"]["drones"]:
        old = drones.get((drone["slot"], drone["name"]))
        if old is None:
            continue
        if old["rebuilding"] is True and drone["rebuilding"] is False:
            out.add("own_drones_usable")
        states = [tuple(row[k] for k in ("deployed", "powered", "dead")) for row in (old, drone)]
        if states[0] == (True, True, False) and None not in states[1] and states[0] != states[1]:
            out.add("own_drones_ended")
    return out


def recount_rooms(pa, pb):
    if pa["rooms"] is None or pb["rooms"] is None:
        return set()
    out, lit, was = set(), set(), {r["id"]: r for r in pa["rooms"]}
    for s in pb["rooms"]:
        r = was.get(s["id"])
        if r is None or r["fires"] is None or s["fires"] is None:
            continue
        lit.add(s["id"])
        for key, up, gone in (
            ("fires", "own_fire_higher", "own_fire_out"),
            ("breaches", "own_breach_higher", "own_breach_sealed"),
        ):
            out |= {up} if s[key] > r[key] else set()
            out |= {gone} if r[key] > 0 and s[key] == 0 else set()
    x, y = (by_kind([c for c in p["boarders"] if c["room"] in lit], "species") for p in (pa, pb))
    return out | ({"intruder_appeared"} if new_kind(x, y) else set())


def recount_crew(pa, pb, left, enemy):
    found = []
    for p in (pa, pb):
        roster = {}
        for c in p["crew"]:
            if not c["drone"]:
                name = f"{c['name']}|{c['species']}"
                while name in roster:
                    name += "'"
                roster[name] = (c["health"], c["health_bar"])  # the tooltip's number, the box's bar
        found.append(roster)
    ra, rb = found
    down = {
        who
        for who in rb
        if who in ra and any(None not in (was, now) and now < was for was, now in zip(ra[who], rb[who], strict=True))
    }
    floors = {0: pb["rooms"], 1: enemy["rooms"] if enemy else None}
    expected = [c for c in pa["crew"] if not c["drone"] and (c["box"] is not None or floors.get(c["ship"]) is not None)]
    remaining = [c for c in pb["crew"] if not c["drone"]]
    out = (
        {"own_crew_gone"}
        if new_kind(by_kind(remaining, "name", "species"), by_kind(expected, "name", "species"))
        else set()
    )
    # who lost some in the step before this one or in the one before that; of another crew by now: nobody
    same = bool(left) and left[1] == set(ra)
    gone_on = left[0] | left[2] if same else set()
    earlier = left[0] if same and set(ra) == set(rb) else set()
    return out | ({"own_crew_losing_health"} if down - gone_on else set()), (down, set(rb), earlier)


def recount_enemy(a, b):
    ea, eb = a["enemy"], b["enemy"]
    out = {"enemy_hull_lower"} if lost(ea["hull"], eb["hull"]) else set()
    if ea["shields"] and eb["shields"] and ea["shields"]["layers"] != eb["shields"]["layers"]:
        out.add("enemy_shield_changed")
    if ea["shields"] and eb["shields"] and ea["shields"]["super"] != eb["shields"]["super"]:
        out.add("enemy_super_shield_changed")
    for r, s in ((r, s) for s in eb["systems"] for r in ea["systems"] if r["id"] == s["id"]):
        for key, name in (
            ("condition", "enemy_system_condition"),
            ("ioned", "enemy_system_ioned"),
            ("hacked", "enemy_system_hacked"),
        ):
            out |= {name} if r[key] != s[key] and None not in (r[key], s[key]) else set()
    out |= {"enemy_cloak_changed"} if ea["cloaked"] != eb["cloaked"] else set()
    out |= {"enemy_jumping"} if eb["jumping"] and not ea["jumping"] else set()
    out |= {"enemy_destroyed"} if eb["destroyed"] and not ea["destroyed"] else set()
    aboard = [by_kind(e["drones"], "name", "type") for e in (ea, eb)]
    around = [by_kind(not_ours(o["space_drones"]), "owner", "name") for o in (a, b) if o["space_drones"] is not None]
    out |= {"enemy_drone_appeared"} if new_kind(*aboard) or (len(around) == 2 and new_kind(*around)) else set()
    for v, w in ((v, w) for w in eb["weapons"] for v in ea["weapons"]):
        same = (v["slot"], v["name"]) == (w["slot"], w["name"])
        out |= {"enemy_weapon_charged"} if same and filled(v, w, "charge", "max_charge") else set()
    return out


def torn(rows):
    """What is wrong with the observations recorded of a run's advances: lines of no advance."""
    advanced = {row["n"] for row, _, _ in advances(rows)}
    told = [row["of"] for row in rows if "boundaries" in row]
    lines = collections.Counter(told)
    return [
        f"boundaries of decision {n}: {k} lines, which is no advance or has one"
        for n, k in lines.items()
        if n not in advanced or k > 1
    ]


def given_next(last, then):
    """Whether an advance's last boundary is what the bot was given at the next decision: of the game, the very
    observation; and with it what the loop that asks counted there, where its line has one ("asking")."""
    plain = digest(mask(then["raw"], then.get("heard")))
    whole = digest(mask(then["raw"], then.get("heard"), then.get("asking")))
    return digest(last) == plain and whole == then["seen"]


def most_frames(row):
    """The frames an advance could let pass at most: its cap, or what the loop that asked had left of game time
    (runner.Asking.frames_left; at least one frame), which cuts it and is answered "limit"."""
    told = row.get("asking") or {}
    left = [max(1, told[name]) for name in ("beacon", "run") if told.get(name) is not None]
    return min([CAPS[row["actions"][0]["type"]], *left])


def not_whole(row, was, then, aided, answer, seen):
    """What is wrong with the observations of one advance: a boundary is missing or not of it, or the frames are not
    those answered. was: the frame the decision was taken at; then: the next decision's line (None: none; aided: the
    aid wrote into the game before it, and only its frames are held). The boundaries are held to one clock, the
    decision's own: a step's end is STEP frames on from the last, the last of them the frames answered, and `time` (to
    a hundredth of a second) tells one frame from the next. A step goes on beyond the frames it was asked for only over
    a pending arrival, by the allowance in extra_frames. It ends short only where the game interrupts it.
    A frame request has one boundary even when it crosses an arrival."""
    if len(seen) < 2:
        yield "no boundary in it"
        return
    if digest(mask(row["raw"], row.get("heard"), row.get("asking"))) != row["seen"]:
        yield "the first observation is not what the bot was given"
    if then is not None and not aided and not given_next(seen[-1], then):
        yield "the last boundary is not what the bot was given next"
    ran, steps = answer["frames"], len(seen) - 1
    if row["frame"] - was != ran:
        yield f"{row['frame'] - was} frames from decision to decision, {ran} answered"
    if then is not None and then["raw"]["sim_frames"] - row["raw"]["sim_frames"] != ran:
        yield f"{then['raw']['sim_frames'] - row['raw']['sim_frames']} frames counted in the game, {ran} answered"
    for index, after in enumerate(seen[1:], 1):
        on, at = 60 * (after["time"] - row["raw"]["sim_time"]), STEP * index if index < steps else ran
        if abs(on - at) > CLOCK:
            yield f"boundary {index} of {steps} is {on:.1f} frames on, not {at}"
    last = ran - STEP * (steps - 1)
    asked = min(STEP, CAPS[row["actions"][0]["type"]] - STEP * (steps - 1))
    most = asked + extra_frames(*seen[-2:])
    if asked < 1 or not 1 <= last <= most:
        yield f"the last step, {steps} of {steps}, is of {last} frames: {most} at most"
    elif last < asked and answer["stopped"] in ("cap", "listed", "arrival"):
        yield f"the last step, {steps} of {steps}, is of {last} frames: {asked} asked for, and nothing cut it short"


def retold(kind, answer, seen, left, most=None):
    """One advance told a second time, against its answer. -> (what is wrong, what its last step left). most: the
    frames it could let pass (most_frames; None: its cap)."""
    wrong, steps = [], list(itertools.pairwise(seen))
    for index, (before, after) in enumerate(steps):
        names, left = recount(before, after, left)
        names = names if kind == "advance_event" else set()
        word = game_word(before, after) or ("listed" if names else None)
        if index < len(steps) - 1:
            if word:
                wrong.append(f"step {index + 1} of {len(steps)} shows {word} {sorted(names)}: not stopped")
            continue
        if names != set(answer["changes"]):
            wrong.append(f"{sorted(names)} recounted, {answer['changes']} answered")
        ordered = [entry.name for entry in LIST if entry.name in answer["changes"]]
        if answer["changes"] != ordered:
            wrong.append(f"the changes are not in the list's order: {answer['changes']}")
        ran, most = answer["frames"], CAPS[kind] if most is None else most
        word = word or ("cap" if ran == CAPS[kind] else "limit" if ran == most else None)
        if word != answer["stopped"]:
            wrong.append(f"{word} retold, {answer['stopped']} answered")
    return wrong, left


def recount_runs(folders):
    count, apart = collections.Counter(), collections.Counter()
    problems = []
    for name, rows, found in advances_looked_at(folders):
        left, at = None, None  # what the last step left, and the frame it ended at
        problems += [f"{name}: {fault}" for fault in torn(rows)]
        lines = [row for row in rows if "raw" in row]
        after = dict(zip((row["n"] for row in lines), lines[1:], strict=False))
        started = dict(zip((row["n"] for row in lines), [0, *(row["frame"] for row in lines)], strict=False))
        for row in lines:
            start = started[row["n"]]
            if row["raw"]["sim_frames"] != start:
                problems.append(
                    f"{name} decision {row['n']}: recorded start {row['raw']['sim_frames']}, expected {start}"
                )
        footer = [row["summary"].get("frames") for row in rows if "summary" in row]
        if footer != [lines[-1]["frame"]]:
            problems.append(f"{name}: footer frames {footer}, last decision ended at {lines[-1]['frame']}")
        aided = any(row["summary"].get("cheat") is True for row in rows if "summary" in row)
        for row, answer, seen in found:
            kind = row["actions"][0]["type"]
            count[kind] += 1
            count["steps"] += len(seen) - 1
            if kind == "advance_event" and answer["stopped"] in ("cap", "listed"):
                count[{"cap": "came to the cap", "listed": "stopped by a listed change"}[answer["stopped"]]] += 1
            carried = left if row["frame"] - answer["frames"] == at else None
            wrong, left = retold(kind, answer, seen, carried, most_frames(row))
            at = row["frame"]
            then = after.get(row["n"])
            apart[name] += aided and then is not None
            wrong += not_whole(row, started[row["n"]], then, aided, answer, seen)
            problems += [f"{name} decision {row['n']}: {fault}" for fault in wrong]
    print(dict(count))
    for name, number in (+apart).items():
        print(
            f"{name}: {number} last boundaries not held to what the bot was given next: "
            "the coverage aid was on, and writes into the game between the two"
        )
    print(f"{len(problems)} problems")
    for problem in problems[:20]:
        print(" ", problem)
    return 1 if problems else 0


def quantiles(values):
    values = sorted(values)
    at = [values[min(len(values) - 1, int(q * len(values)))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
    return f"mean {sum(values) / len(values):.1f}, 10/25/50/75/90% {at}, most {values[-1]}"


def stops(folders):
    """A reader of what the answers say, and no check of them: its counts stand only where a recount of the same
    traces passed (which the output says)."""
    print("what the answers say, not checked here: the counts stand only after a recount of the same folders passed")
    for folder in folders:
        found = {True: [], False: []}  # in a fight or not: (answer, steps) of every advance_event
        for _, _, advanced in advances_looked_at([folder]):
            for row, answer, seen in advanced:
                if row["actions"][0]["type"] == "advance_event":
                    found[fighting(row["raw"])].append((answer, len(seen) - 1))
        if not any(found.values()):
            sys.exit(f"advancecheck: {folder}: no advance_event in it")
        print(f"== {folder}")
        for where, word in ((True, "in fights"), (False, "outside")):
            if found[where]:
                told(*zip(*found[where], strict=True), word)
    return 0


def per_game_second(wall, seconds):
    return f"{1000 * wall / seconds:.2f} ms of wall a game second" if seconds else "no game time, no rate"


def cost(folders):
    for folder in folders:
        told = kinds.summaries(RUNS / folder) or []
        read = [(line, kind) for line, kind in told if kind and kind.name in TAKES]
        others = [kind for _, kind in told if not (kind and kind.name in TAKES)]
        if not read:
            sys.exit(f"advancecheck: {folder}: no run's summary to read there ({kinds.count(others) or 'none'})")
        lines = [line for line, _ in read]
        print(f"== {folder}: runs read: {kinds.count(kind for _, kind in read)}")
        if others:
            print(f"== {folder}: not read: {kinds.count(others)}")
        fight, wall = (sum(line[key] for line in lines) for key in ("combat_frames", "combat_wall"))
        whole = sum(line["wall"] - line["launch_wall"] for line in lines)
        game = sum(line["game_seconds"] for line in lines)
        total = sum(line["decisions"] for line in lines)
        print(f"== {folder}: {len(lines)} runs, {total} decisions, {game:.0f} game s")
        print(f"   fights: {fight / 60:.0f} game s, {per_game_second(wall, fight / 60)}")
        print(f"   whole runs without the launch: {per_game_second(whole, game)}")
    return 0


def told(answers, steps, word):
    game = sum(answer["frames"] for answer in answers) / 60
    one = sum(number == 1 for number in steps) / len(steps)
    print(f"   advance_event {word}: {len(answers)} over {game:.0f} game s, {one:.0%} of one step")
    print(f"     steps: {quantiles(steps)}")
    print(f"     stopped: {dict(collections.Counter(answer['stopped'] for answer in answers).most_common())}")
    entries = collections.Counter(name for answer in answers for name in answer["changes"])
    alone = collections.Counter(answer["changes"][0] for answer in answers if len(answer["changes"]) == 1)
    for name, number in entries.most_common():
        print(f"     {name:26s} {number:6d}  alone {alone[name]:6d}")


# ---- values the mask does not pass ----


class Silent:
    sounds = ()


class Replay(E.FTLEnv):
    """The environment on two recorded states: what is now, and what the next step brings."""

    def __init__(self, now, then, interrupted=None):  # not FTLEnv.__init__: it would start a game process
        self.mode, self.frames, self.wall_in_steps = {"fixed": True}, 0, 0.0
        self.raw, self.aside, self.fresh = now, beside(now), True
        self.then, self.interrupted = then, interrupted
        self.game, self.hearing, self.sounded = Silent(), Hearing(), []

    def current(self, _sections=None):
        return self.raw

    def step(self, frames, **_):
        self.frames += frames
        self.raw, self.aside = self.then, beside(self.then)
        return {"frames": frames, "ship_updates": frames, "interrupted": self.interrupted}, self.raw


def beside(raw):
    containers = dict.fromkeys(CONTAINERS, "1")
    containers["store"] = "1" if (raw.get("shop") or {}).get("here") else False
    return {"impossible": [], "arrival": False, "containers": containers}


def asked(now, then):
    """What advance_event says of the two states after its first step: stopped or going on ("cap": it is
    given no more than one step here, what the second would look at being the same rule)."""
    operation = frame.make({"type": "advance_event"})
    operation.frames = STEP
    env = Replay(now, then, stands(mask(then)))  # the bridge's word, taken from the state for the stand-in
    return frame.Request(env, operation).perform()


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from leaves(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from leaves(item, (*path, index))
    else:
        yield path, value


def other(value, rng):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + rng.choice((-3, -1, 1, 2, 7))
    if isinstance(value, float):
        return value + rng.choice((-50.0, -0.5, 0.5, 60.0))
    return f"{value}?"


def put(state, path, value):
    for key in path[:-1]:
        state = state[key]
    state[path[-1]] = value


def hidden_pairs(folders, per_run):
    """Pairs of decisions' states one step apart: an advance that took one step between them."""
    for name, rows in runs_of(folders):
        line = [row for row in rows if "raw" in row]
        steps = {row["n"] for row, answer, _ in advances(rows) if answer["frames"] == STEP}
        found = [
            (f"{name} decision {row['n']}", row["raw"], then["raw"])
            for row, then in itertools.pairwise(line)
            if row["n"] in steps
        ]
        random.Random(name).shuffle(found)
        yield from found[:per_run]


# Where the mask gives them under another name (`can`, from where input goes): alone, in no state of the game's.
ON_THE_SCREEN = {("map", "open"), ("map", "choosing_sector")}


def hidden(folders, per_run=12, tries=400):
    count, problems = collections.Counter(), []
    places = collections.Counter()
    for where, now, then in hidden_pairs(folders, per_run):
        try:
            answer = asked(now, then)
        except (frame.ActionError, KeyError) as error:
            count[f"not asked: {type(error).__name__}"] += 1
            continue
        count["pairs"] += 1
        rng = random.Random(where)
        shown = mask(now), mask(then)
        for number, state in enumerate((now, then)):
            paths = [(path, value) for path, value in leaves(state) if path not in ON_THE_SCREEN]
            rng.shuffle(paths)
            for path, value in paths[:tries]:
                changed = copy.deepcopy(state)
                put(changed, path, other(value, rng))
                try:
                    if mask(changed) != shown[number]:
                        count["shown"] += 1
                        continue
                except Exception:  # noqa: BLE001 - the mask refuses the value: no state of the game's
                    count["refused by the mask"] += 1
                    continue
                pair = (changed, then) if number == 0 else (now, changed)
                try:
                    got = asked(*pair)
                except (frame.ActionError, GameError) as error:  # the map open, the flags asked of the raw state
                    count[f"not answered: {'.'.join(map(str, path))[:40]}"] += 1
                    problems.append(f"{where} {path}: {error}")
                    continue
                count["hidden values changed"] += 1
                places[".".join("*" if isinstance(key, int) else key for key in path)] += 1
                if got != answer:
                    problems.append(f"{where}: {path} changed and the answer went from {answer} to {got}")
        whole = unseen(then)
        if mask(whole) != shown[1]:
            problems.append(f"{where}: the values changed together are not all hidden")
        elif asked(now, whole) != answer:
            problems.append(f"{where}: hidden values changed together, another answer")
        else:
            count["changed together"] += 1
        problems += fires(where, now, count)
    if not count["pairs"]:
        sys.exit(f"advancecheck: {' '.join(folders)}: no advance of one step to change a value of")
    print(dict(count))
    print(f"{len(places)} different places, e.g. {[name for name, _ in places.most_common(12)]}")
    print(f"{len(problems)} problems")
    for problem in problems[:20]:
        print(" ", problem)
    return 1 if problems else 0


def unseen(raw):
    """A state with everything the player cannot see changed at once: what burns and leaks in dark rooms,
    the crew in them, the enemy's exact damage, its charges and power where the sensors do not show them,
    where shots will land, the generator."""
    raw = copy.deepcopy(raw)
    raw["rng"] = "ff" * 8
    raw["tick"] += 100
    for ship in (raw["player"], raw.get("enemy")):
        if not ship:
            continue
        dark = {room["id"] for room in ship["rooms"] if room["blacked_out"]}
        for room in ship["rooms"]:
            if room["id"] in dark:
                room["fires"], room["breaches"] = room["fires"] + 3, room["breaches"] + 2
        for member in ship["crew"]:
            if member["owner"] != 0 and member["room"] in dark:
                member["health"] -= 30
    enemy = raw.get("enemy")
    if enemy:
        _, _, power, charge = raw["player"]["sensors"]
        enemy["ftl_charge"] += 20
        enemy["crew"] = [member for member in enemy["crew"] if member["room"] not in dark or member["owner"] == 0]
        for system in enemy["systems"]:
            system["repair_progress"], system["damage_progress"] = 70.0, 30.0
            if not power:
                system["power"] += 1
        for weapon in enemy["weapons"]:
            if not charge:
                weapon["charge"] = weapon["max_charge"]
            if not weapon["drawn_show_charge"] and weapon["drawn_hack"] < 1:  # no bar by it
                weapon["drawn_level"], weapon["drawn_powered"] = 1.0, not weapon["drawn_powered"]
    for shot in raw["space"]["projectiles"]:
        shot["target"], shot["missed"] = {"x": 1, "y": 1}, not shot["missed"]
    return raw


def panel_cases(raw):
    """Create a single visible edge at a time, including systems absent from Kestrel A."""
    if raw.get("input", {}).get("keys") != "ship" or raw["windows"] or raw["map"]["open"]:
        return {}
    cases = {}
    for hazard in ("sun", "pulsar", "pds"):

        def hazard_value(s, value, key=hazard):
            s["space"].setdefault("warnings", {})[key] = value

        cases[hazard + "_warning"] = (lambda s, f=hazard_value: f(s, False), lambda s, f=hazard_value: f(s, True))
    boxes = {
        "cloak": {"on": False, "lit": False, "fill": 0},
        "battery": {"on": False, "lit": False, "fill": 0},
        "mind": {"armed": 0, "lit": False, "fill": 0, "dark": False, "shield": False, "room": -1, "ship": 1},
        "hacking": {"armed": 0, "lit": False, "fill": 0, "room": -1, "launched": False, "pulse": False, "drone": False},
        "teleporter": {"armed": 0, "send": False, "recall": False, "cooldown": 0, "room": -1, "mode": -1},
    }
    for panel, base in boxes.items():
        fields = ("send",) if panel == "teleporter" else ("lit", {"mind": "fill", "hacking": "pulse"}.get(panel, "on"))
        for i, key in enumerate(fields):
            first, last = (False, True) if i == 0 else (True, False)
            if key == "fill":
                first, last = 12, 0
            name = "mind_control" if panel == "mind" else panel
            label = "ended" if i else "usable"
            cases[f"own_{name}_{label}"] = (
                lambda s, p=panel, box=base, k=key, v=first: s["special"].update({p: box | {k: v}}),
                lambda s, p=panel, k=key, v=last: s["special"][p].update({k: v}),
            )
    unit = {
        "slot": 0,
        "name": "BOARDER",
        "type": 1,
        "power": 2,
        "powered": True,
        "deployed": True,
        "dead": False,
        "destroyed_timer": 0,
    }
    for label, key, start, end in (("usable", "destroyed_timer", 3.0, 0.0), ("ended", "dead", False, True)):
        cases["own_drones_" + label] = (
            lambda s, k=key, v=start: s["player"].update(drones=[unit | {k: v}]),
            lambda s, k=key, v=end: s["player"]["drones"][0].update({k: v}),
        )
    return cases


def fires(where, raw, count):
    """Each listed value changed in a copy of one state: the entry's name is in the answer."""
    problems = []

    def more(rows, like):
        return [*rows, copy.deepcopy(like)]

    def turn(state, field, value):
        state[field] = value

    shot = {"position": {"x": 1, "y": 1}, "target": {"x": 2, "y": 2}, "owner": 1, "space": 1, "destination": 0}
    shot = {**shot, "type": 1, "damage": 1, "ion": 0, "missed": False, "dead": False}
    drone = {
        "position": {"x": 1, "y": 1},
        "owner": 1,
        "space": 0,
        "name": "MADE_UP",
        "powered": True,
        "deployed": True,
        "in_view": True,
    }
    player, enemy = raw["player"], raw.get("enemy")
    lit = [index for index, room in enumerate(player["rooms"]) if room["blacked_out"] is False]
    intruder = {"id": 90, "name": "made up", "species": "made up", "owner": 1, "on_ship": 0, "x": 1, "y": 1}
    intruder |= {"health": 50, "max_health": 100, "dead": False, "drone": False, "mind_controlled": False}
    intruder |= {"fighting": False, "room": player["rooms"][lit[0]]["id"] if lit else 0}
    ours = next((i for i, c in enumerate(player["crew"]) if c["owner"] == 0 and not c["dead"] and not c["drone"]), None)
    # entry -> (what the first state is made to show, what the second); None: the state does not allow it
    cases = {
        "projectile_appeared": (
            None,
            lambda s: turn(s["space"], "projectiles", more(s["space"]["projectiles"], shot)),
        ),
        "own_hull_lower": (None, lambda s: turn(s["player"], "hull", s["player"]["hull"] - 1)),
        "own_shield_lower": player.get("shields")
        and (None, lambda s: turn(s["player"]["shields"], "layers", s["player"]["shields"]["layers"] - 1)),
        "own_super_shield_lower": player.get("shields")
        and (
            lambda s: turn(s["player"]["shields"], "super", 2),
            lambda s: turn(s["player"]["shields"], "super", 1),
        ),
        "own_system_damaged": (None, lambda s: turn(s["player"]["systems"][0], "health", -1)),
        "own_system_ioned": (None, lambda s: turn(s["player"]["systems"][0], "ion_locks", 99)),
        "own_system_repaired": (
            lambda s: turn(s["player"]["systems"][0], "health", s["player"]["systems"][0]["max_health"] - 1),
            lambda s: turn(s["player"]["systems"][0], "health", s["player"]["systems"][0]["max_health"]),
        ),
        "own_weapon_charged": player["weapons"]
        and (
            lambda s: s["player"]["weapons"][0].update(charge=0.0, charge_level=0),
            lambda s: s["player"]["weapons"][0].update(
                charge=s["player"]["weapons"][0]["max_charge"], charge_level=s["player"]["weapons"][0]["charge_levels"]
            ),
        ),
        "own_weapon_fired": player["weapons"]
        and (
            # (powered: a weapon without power lets nothing go, let_go)
            lambda s: s["player"]["weapons"][0].update(
                charge=12.0, max_charge=12.0, targets=1, charge_level=1, powered=True
            ),
            lambda s: s["player"]["weapons"][0].update(charge=0.2, charge_level=0),
        ),
        "ftl_charged": (
            lambda s: turn(s["player"], "ftl_charge", 0.0),
            lambda s: turn(s["player"], "ftl_charge", s["player"]["ftl_charge_max"]),
        ),
        "intruders_gone": (lambda s: turn(s["player"], "intruders", 1), lambda s: turn(s["player"], "intruders", 0)),
    }
    if ours is not None:
        cases["own_crew_losing_health"] = (
            None,
            lambda s: turn(s["player"]["crew"][ours], "health", s["player"]["crew"][ours]["health"] - 1),
        )
        cases["own_crew_gone"] = (None, lambda s: turn(s["player"]["crew"][ours], "dead", True))
    if lit:
        room = lit[0]
        for field, up, out in (
            ("fires", "own_fire_higher", "own_fire_out"),
            ("breaches", "own_breach_higher", "own_breach_sealed"),
        ):
            cases[up] = (None, lambda s, f=field: turn(s["player"]["rooms"][room], f, player["rooms"][room][f] + 1))
            cases[out] = (
                lambda s, f=field: turn(s["player"]["rooms"][room], f, 2),
                lambda s, f=field: turn(s["player"]["rooms"][room], f, 0),
            )
        cases["intruder_appeared"] = (
            None,
            lambda s: turn(s["player"], "crew", more(s["player"]["crew"], intruder)),
        )
    if enemy:
        cases |= {
            "enemy_hull_lower": (None, lambda s: turn(s["enemy"], "hull", s["enemy"]["hull"] - 1)),
            "enemy_cloak_changed": (None, lambda s: turn(s["enemy"], "cloaked", not s["enemy"]["cloaked"])),
            "enemy_jumping": (
                lambda s: turn(s["enemy"], "jumping", False),
                lambda s: turn(s["enemy"], "jumping", True),
            ),
            "enemy_destroyed": (
                lambda s: turn(s["enemy"], "destroyed", False),
                lambda s: turn(s["enemy"], "destroyed", True),
            ),
            "enemy_drone_appeared": (None, lambda s: turn(s["space"], "drones", more(s["space"]["drones"], drone))),
            "enemy_system_condition": (
                lambda s: turn(s["enemy"]["systems"][0], "health", 0),
                lambda s: turn(s["enemy"]["systems"][0], "health", s["enemy"]["systems"][0]["max_health"]),
            ),
            "enemy_system_ioned": (
                lambda s: turn(s["enemy"]["systems"][0], "ion_locks", 0),
                lambda s: turn(s["enemy"]["systems"][0], "ion_locks", 1),
            ),
            "enemy_system_hacked": (
                lambda s: turn(s["enemy"]["systems"][0], "hack", 0),
                lambda s: turn(s["enemy"]["systems"][0], "hack", 1),
            ),
        }
        if enemy.get("shields"):
            cases["enemy_shield_changed"] = (
                None,
                lambda s: turn(s["enemy"]["shields"], "layers", enemy["shields"]["layers"] + 1),
            )
            cases["enemy_super_shield_changed"] = (
                None,
                lambda s: turn(s["enemy"]["shields"], "super", enemy["shields"]["super"] + 1),
            )
        if enemy["weapons"]:

            def sensed(state, full):
                state["player"]["sensors"] = [True] * 4
                state["enemy"].update(jump_animation=False, destroyed=False)
                weapon = state["enemy"]["weapons"][0]
                weapon["charge"] = weapon["max_charge"] if full else 0.0
                weapon.update(drawn_powered=True, drawn_show_charge=True, drawn_hack=0)
                weapon["drawn_level"] = 1.0 if full else 0.0

            cases["enemy_weapon_charged"] = (lambda s: sensed(s, full=False), lambda s: sensed(s, full=True))
    panels = panel_cases(raw)
    cases.update(panels)
    assert set(cases) <= {entry.name for entry in LIST if entry.happened}
    for name, made in cases.items():
        if not made:
            continue
        before = copy.deepcopy(raw)
        if made[0]:
            made[0](before)
        after = copy.deepcopy(before)
        made[1](after)
        seen = asked(before, after)["changes"]
        a, b = mask(before), mask(after)
        if name in panels:
            hidden = []
            for state in (before, after):
                covered = copy.deepcopy(state)
                covered.update(windows=["options"])
                covered["input"].update(keys="options", clicks="options")
                hidden.append(mask(covered))
            for prior, later in ((a, hidden[1]), (hidden[0], b), tuple(hidden)):
                if name in changes(Step(prior, later)) or name in recount(prior, later)[0]:
                    problems.append(f"{where}: covering a panel allowed {name}")
        retold, _ = recount(a, b)
        if retold != {name}:
            problems.append(f"{where}: {name} changed and the independent recount names {retold}")
        count[f"fires: {name}"] += 1
        if seen != [name]:
            problems.append(f"{where}: {name} changed and the answer names {seen}")
    return problems


def main():
    what, *rest = sys.argv[1:] or [""]
    if what == "play":
        return on_the_game(rest)
    read = {"recount": recount_runs, "stops": stops, "cost": cost, "hidden": hidden}.get(what)
    if read is None or not rest:
        sys.exit(__doc__)
    return read(rest)


if __name__ == "__main__":
    sys.exit(main())
