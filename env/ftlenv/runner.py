"""Play one run with a bot, record it, and classify how it ended."""

import contextlib
import gzip
import json
import math
import time
import traceback
from typing import NamedTuple

from . import candidates, frame, kinds, resets
from .env import BRANCH, WATCH, FTLEnv
from .events import FORMAT
from .fightlog import Fights
from .frame import ActionError, ReadingFailed
from .game import FROZE, GameCrashed, GameError, GameFrozen, GameHung
from .visible import PENDING, digest, handles, left_out, mask
from .visible import VERSION as VISIBLE_VERSION

TRAVEL = {"jump", "next_sector", "wait"}
# Each, when it succeeds, has moved the game on. Opening or closing a window or the star map never
# has: a bot that opens and closes the map in turn has moved nothing, and stalls. A dismissal leaves one fewer
# of our crew, a lockdown spends the ability until it charges again.
PROGRESS = TRAVEL | {"choose", "dismiss", "lockdown"}
REFUSED_TRAVEL_WAIT = 120  # frames to let pass when the game refuses to travel
IDLE_LIMIT = 10 * 3600  # frames at one beacon without a fight before calling the bot stuck
# Game time may pass with nothing to show for it: when the ship arrives, the event dialog opens
# (its window open, no option laid out yet) while the ship is still jumping, and the ship is not
# updated for about 120 frames (seen on Hard, a1-ref-v2-hard 851). While the decisions let game
# time pass, decisions in a row without progress count as a stall only once that time adds up to
# this many frames; a decision that lets no time pass counts at once.
STALL_FRAMES = 600
# What play is told of a bot that asks one request at a time, a decision each: guards of the environment
# against a run that goes nowhere, far above what a pause or a run of the test bots takes. Neither is a
# rule of play: how many requests a pause may take, and what comes of one more, is the learning plan's.
# They are given to a run that is recorded for the first time, and the run's conditions say them ("limits");
# whatever plays it again takes them from there (limits).
ONE_REQUEST_LIMITS = {"max_decisions": 200000, "stall_limit": 200}
# The learning plan's own limits (owner, 2026-11-30 and 2026-12-01; LEARNING.md), provisional numbers: the requests
# of one pause, after which only letting game time pass can be asked (the run goes on), and the minutes of game time
# at one beacon, after which the run ends "out_of_limit" as it does at the hours of the whole run (max_game_hours).
# Conditions of a run like the two above: census gives them to a run of the one-at-a-time loop that is recorded for
# the first time, a run whose conditions do not say them has none (Asking).
PLAY_LIMITS = {"pause_requests": 100, "beacon_minutes": 15.0}
FRAMES_A_MINUTE = 3600  # of game time, under a fixed clock


def frames_of(amount, frames_a_unit, option="a limit of game time"):
    """A limit of game time given in minutes or hours -> its frames. Refused (ValueError, in words that name the
    option) where it is no finite number above 0, or comes to less than one frame: a run would end at its first
    loop, or the count could not be made (census asks this before launch, and the loop with the same rule)."""
    if isinstance(amount, bool) or not isinstance(amount, int | float) or not math.isfinite(amount) or amount <= 0:
        raise ValueError(f"{option} must be a finite number above 0, not {amount!r}")
    frames = round(amount * frames_a_unit)
    if frames < 1:
        raise ValueError(f"{option} of {amount!r} comes to less than one frame of game time")
    return frames


# the runner's words for a pick it does not take: nothing stands to cancel; a first pick the list does not have
NO_PICK, UNLISTED = "no_pick", "unlisted"
# why a first pick is not shown (the evidence's words; the bot is answered as the frame answers a handle that no
# longer stands): a request of the decision has reached the game since the observation the pick would be made from
SENT_SINCE = "a request of this decision has reached the game since the observation it was given"


def named(observation):
    """What a first pick names beside its slot and room, as the observation shows it: our weapons by name in their
    order, and the other ship by its name (None: none shown)."""
    enemy = observation.get("enemy")
    weapons = (observation.get("player") or {}).get("weapons")
    return [one["name"] for one in weapons] if weapons is not None else None, enemy["name"] if enemy else None


def limits(bot, conditions):
    """What play is to be told of a run played again under its recorded conditions: the limits they say. A
    run of the one-at-a-time loop that says none is no run to play again (another limit may end it
    elsewhere); a run of the present loop has none but play's own."""
    if getattr(bot, "one_request", False) and "limits" not in conditions:
        raise LookupError(f"{bot.name}: the run's conditions do not say its limits")
    return dict(conditions.get("limits", {}))


def word(kind):
    """The word of `can` the count's rule knows a request of this type by (visible.left_out): the three advances of
    0.25 s and more are one, an Escape is "close"; every other type by its own name (the rule names no other)."""
    return {"advance_short": "advance", "advance_medium": "advance", "advance_event": "advance"}.get(
        kind, "close" if kind == "close_windows" else kind
    )


class Asking:
    """What the loop that asks counts beside the game: the requests of this pause, the game time at this beacon and
    in this run, and the first pick of a beam's aim. No part of the game and nothing hidden: the bot's own requests
    and the clock it is shown. The bot is given it in the observation (told -> visible.mask), and a request the count
    leaves out is refused here, before the frame is asked and with no input (answer), by the rule the observation's
    `can` is made with (visible.left_out).

    pause: the requests of one pause (None: no limit). Every request the bot asks counts, whatever came of it, but
    one this class refuses itself; the count starts again where a request that ends the pause is done (an advance of
    0.25 s or more: advance.PassTime.ends_pause). beacon, run: frames of game time (None: no limit). picks: whether
    the loop holds a beam's first pick (a bot that is handed the list).

    A first pick names what the observation it is made from shows, and nothing else: it is taken only while nothing
    of the decision has reached the game (sent: in the loop of several requests a request before it may have moved
    the weapons or the ship; it is then not shown, as the frame answers a handle of an observation that no longer
    stands), and a pick that stands is let go where an observation shows our weapons in another order or another
    ship than the one it was made from (lost: the loop of several requests lets game time pass between decisions
    with a pick standing)."""

    def __init__(self, pause=None, beacon_minutes=None, game_hours=None, picks=False):
        self.pause, self.picks = pause, picks
        self.beacon = None if beacon_minutes is None else frames_of(beacon_minutes, FRAMES_A_MINUTE)
        self.run = None if game_hours is None else frames_of(game_hours, 60 * FRAMES_A_MINUTE)
        self.asked, self.aim, self.named = 0, None, None
        self.place, self.since, self.now = None, 0, 0
        self.raw, self.observation, self.sent = None, None, False

    @property
    def shown(self):
        """Whether the bot is told the count at all: a loop with neither limit of the plan's nor picks tells none."""
        return self.picks or self.pause is not None or self.beacon is not None

    def at(self, raw, frames):
        """A state the run stands in: the clock (the game's own count of its time, which the bot is shown) and the
        beacon, whose clock starts where the ship's place on the map changes."""
        self.now = round(raw["sim_time"] * 60) if "sim_time" in raw else frames
        sector = raw["map"]["sector"]
        departing = raw.get("jumping") and self.raw is not None and not self.raw.get("jumping")
        if self.place != sector or departing:
            self.place, self.since = sector, self.now
        self.raw = raw

    def left(self):
        """(the requests left of this pause, the frames left at this beacon, the frames left in this run), each None
        without its limit, none below 0."""
        requests = None if self.pause is None else max(0, self.pause - self.asked)
        beacon = None if self.beacon is None else max(0, self.beacon - (self.now - self.since))
        run = None if self.run is None else max(0, self.run - self.now)
        return requests, beacon, run

    def over(self):
        """Which limit of game time the run has reached ("beacon", "run"), or None."""
        _, beacon, run = self.left()
        return "run" if run == 0 else "beacon" if beacon == 0 else None

    def frames_left(self):
        """The frames an advance may let pass at most (None: as many as it asks)."""
        some = [frames for frames in self.left()[1:] if frames is not None]
        return min(some) if some else None

    def told(self):
        """What the mask is given of the count (None: nothing)."""
        if not self.shown:
            return None
        requests, beacon, run = self.left()
        return {"requests": requests, "beacon": beacon, "run": run, "aim": None if self.aim is None else list(self.aim)}

    def lost(self, observation):
        """Whether a pick that stands is let go at this observation, before the bot is told: our weapons in another
        order, or another ship, than in the observation it was made from."""
        if self.aim is None:
            return False
        if named(observation) == self.named and self.aim[1] in candidates.rooms(observation.get("enemy")):
            return False
        self.aim = self.named = None
        return True

    def given(self, observation):
        """The observation the bot is given at this decision: a first pick is held to the list made from it, and to
        nothing having been sent to the game since."""
        self.observation, self.sent = observation, False

    def hand(self, picks):
        """From a branch's write on (scripts/replay.py, Course.roll) the count is of the bot that plays on, as a run of
        that bot would count it there: whether the loop holds a beam's first pick is that bot's (picks). The requests,
        the clocks and a pick that stands are the run's and go on as they are. A bot that holds no pick is never handed
        a run with one standing (replay.plan refuses it before launch): the count does not let it go quietly here."""
        if not picks and self.aim is not None:
            raise ValueError(f"a beam's first pick {list(self.aim)} stands and the bot that plays on holds none")
        self.picks = picks

    def answer(self, action):
        """A request before the frame is asked -> None (the frame's), or what the bot is answered at once with no
        input: a pick taken ({"ok": True}), or a request the count leaves out (refused, with the rule's word)."""
        told = self.told()
        if told is None or not isinstance(action, dict) or not isinstance(action.get("type"), str):
            return None
        kind = action["type"]
        if kind in ("aim_first", "aim_cancel"):
            return self.pick(kind, action, told)
        completes = kind == "aim" and self.aim is not None and "to_room" in action
        if self.aim is not None and not (completes and (action.get("slot"), action.get("room")) == self.aim):
            return refused(PENDING)
        why = left_out(self.raw, told, word(kind))
        return refused(why) if why else None

    def pick(self, kind, action, told):
        """One of the two picks that send the game nothing."""
        fields = {"aim_first": {"slot", "room"}, "aim_cancel": set()}[kind]
        if set(action) != {"type", *fields} or any(type(action[name]) is not int for name in fields):
            return {"ok": False, "error": f"{kind}: its fields are {sorted(fields)}, each a number", "malformed": True}
        if kind == "aim_cancel":
            if self.aim is None:
                return refused(NO_PICK)
            self.aim = self.named = None
            return {"ok": True, "result": None}
        if self.sent:
            return {"ok": False, "error": NOT_SHOWN}
        why = left_out(self.raw, told, "aim_first")
        if why:
            return refused(why)
        if self.observation is None or action not in candidates.candidates(self.observation):
            return refused(UNLISTED)
        self.aim, self.named = (action["slot"], action["room"]), named(self.observation)
        return {"ok": True, "result": None}

    def counted(self, action, result, own):
        """A request has its answer: one more of this pause, unless this class answered it itself without taking it;
        none where it ended the pause. One the frame was asked has reached the game, whatever came of it. And a first
        pick is gone with the aim that was made of it, whatever came of that aim."""
        kind = action.get("type") if isinstance(action, dict) else None
        if own and not result["ok"] and not result.get("malformed"):
            return
        if not own:
            self.sent = True
        if not own and kind == "aim":
            self.aim = self.named = None
        if result["ok"] and kind in ("jump", "next_sector"):
            self.place = None  # Reset at the next decision, including a flight completed inside this request.
        operation = frame.OPERATIONS.get(kind)
        if result["ok"] and getattr(operation, "ends_pause", False):
            self.asked = 0
        else:
            self.asked += 1


def limited(decisions, max_decisions, asking):
    """What a run that has come to a limit ends as (onto its summary), or None: the environment's guard of its
    decisions, or a limit of game time, which is "out of limit" and says which."""
    if decisions >= max_decisions:
        return {"outcome": "decision_limit"}
    return {"outcome": "out_of_limit", "limit": asking.over()} if asking.over() else None


def refused(why):
    return {"ok": False, "error": REFUSED, "refused": why}


def ended(raw):
    """ "victory" or "defeat" when the run has ended, else None. Defeat sets the game-over flag.
    Victory opens the game-over window with the victory flag set, while the last event dialog may
    still be open: from then on every key and click goes to the game-over window (CommandGui::KeyDown
    and LButtonDown hand them to the first open window, and it comes first), so no player can answer
    that dialog."""
    windows = raw["windows"]
    if raw.get("gameover") or ("gameover" in windows and ("choice" not in windows or raw.get("victory"))):
        return "victory" if raw.get("victory") else "defeat"
    return None


# what the bot is given of a request that was not done, beside the reason's one word where there is one
REFUSED, NOT_SHOWN = "refused", "not shown"


def perform(env, raw, actions, frames, evidence=None, answered=None, asking=None):
    """Carry out one decision's actions in order, each through the frame (frame.py). -> (results,
    whether the game was moved on, frames to let pass). `results` is what the bot may be given. Of a request refused
    before any input, and of one not shown, it is a function of what the mask gave and of the request. Of one
    declined after its input, it is a function of that and of what the game then shows: the game's own visible
    answer to an input a player can give. For an order, equal destination marks before and after the parked
    picture mean "the order changed nothing that is shown". The member may already be bound there, stunned
    at its slot, or turned away by a full room or by no path. The checked slot before and after the click
    goes into evidence alongside any refusal text and the paths its inputs changed. It goes beside the
    results, for the checks, and to no bot.
    A refusal (ActionError), a handle the bot was not given (NotShown) and what is no request at all
    (Malformed: the bot's own error, "malformed") are recorded and the next action follows; anything
    else ends the run (play): a proven game freeze as a loss, an environment fault as such.
    A travel request waits the same when refused or not shown: the next decision gives the bot no new information
    about the reason.
    answered: the course's, called after each request with the answers so far, before the next one is sent.
    asking: what the loop counts (Asking; None: nothing): a request it leaves out, and a pick that sends the game
    nothing, is answered by it and never reaches the frame; an advance lets pass no more than is left of game time."""
    results, progressed = [], False
    # what the bot was given at this decision: a request names nothing else, whichever of the
    # decision's requests it is
    shown = handles(raw, env.aside)
    evidence = [] if evidence is None else evidence
    for number, action in enumerate(actions):
        readings = {}
        own = asking.answer(action) if asking is not None else None
        if own is not None:
            results.append(own)
            if own.get("refused"):
                evidence.append({"request": number, "why": f"the loop's count: {own['refused']}"})
            elif own.get("error") == NOT_SHOWN:
                evidence.append({"request": number, "why": f"the loop's count: {action['type']}: {SENT_SINCE}"})
            asking.counted(action, own, own=True)
            if answered:
                answered(results)
            continue
        env.time_left = asking.frames_left() if asking is not None else None
        try:
            result = env.do(action, shown, readings)
            if readings:
                evidence.append({"request": number, **readings})
            results.append({"ok": True, "result": result})
            progressed = progressed or action["type"] in PROGRESS
        except GameFrozen as error:
            error.turn = Turn(actions, results, evidence, progressed, frames, None, 0, 0.0)
            raise
        except frame.Malformed as error:
            results.append({"ok": False, "error": str(error), "malformed": True})
        except frame.NotShown as error:
            results.append({"ok": False, "error": NOT_SHOWN})
            evidence.append({"request": number, "why": str(error)})
            if action["type"] in TRAVEL:
                frames = max(frames, REFUSED_TRAVEL_WAIT)
        except ActionError as error:  # refused by the game or by the environment's own rules
            result = {"ok": False, "error": REFUSED}
            if error.reason:
                result["refused"] = error.reason
            results.append(result)
            told = {"request": number, "why": str(error), **readings}
            evidence.append(told if error.turned is None else {**told, "turned": error.turned})
            if action["type"] in TRAVEL:
                frames = max(frames, REFUSED_TRAVEL_WAIT)
        if asking is not None:
            asking.counted(action, results[-1], own=False)
        if answered:
            answered(results)
    return results, progressed, frames


class Turn(NamedTuple):
    """One decision carried out, as play goes on from it and its line says it."""

    actions: list
    results: list
    evidence: list  # the order watch and why requests were refused, for the record (perform)
    progressed: bool  # the game was moved on
    frames: int  # asked to pass besides the requests (present loop)
    step: dict | None  # and the bridge's answer to that
    passed: int  # the frames a stall is counted by
    wall: float  # seconds spent on them


def listed(bot, observation):
    """What a bot whose class says `listed` is handed beside the observation: the requests that can be asked
    now (candidates.py), made from that observation and from nothing else. () for any other bot."""
    return (candidates.candidates(observation),) if getattr(bot, "listed", False) else ()


def one_decision(env, bot, raw, course, observation, seen, _last, asking=None):
    """The present loop's decision: the bot answers with a list of requests and a number of frames, which
    the runner lets pass. (A bot that says `listed` is handed the requests that can be asked now beside the
    observation: listed.)"""
    actions, frames = course.decide(lambda: bot.decide(observation, *listed(bot, observation)), seen)
    evidence = []
    results, progressed, frames = perform(env, raw, actions, frames, evidence, course.answered, asking)
    course.stepping(results, frames)
    if not frames:
        return Turn(actions, results, evidence, progressed, frames, None, 0, 0.0)
    before = env.wall_in_steps
    try:
        info, _ = env.step(frames)
    except GameFrozen as error:
        error.turn = Turn(actions, results, evidence, progressed, frames, None, 0, 0.0)
        raise
    progressed = progressed or info["ship_updates"] > 0
    return Turn(actions, results, evidence, progressed, frames, info, info["frames"], env.wall_in_steps - before)


def one_request(env, bot, raw, course, observation, seen, last, asking=None):
    """The one-at-a-time loop's decision: the bot (its class says `one_request`) is asked for one request
    with the observation and with what came of its request before (None at the first; answered), and with
    the requests that can be asked now where it says `listed`, and gets a new observation after each. The
    game stands still but for a request that is game time (ftlenv/
    advance.py): no frame passes for anything else, whatever came of it, and a request whose own result
    waits on game time (a jump with its flight) is answered as no request of this loop, with no input.
    A decision here is one request: its line is a decision's like any other, with one entry in "actions"
    and "results", "frames" 0 and "step" null (how many frames an advance let pass is in its result)."""
    (action,), _ = course.decide(lambda: ([bot.ask(observation, last, *listed(bot, observation))], 0), seen)
    before, started = env.frames, time.monotonic()
    asked, evidence = None, []
    with contextlib.suppress(frame.Malformed):  # answered below, like any request
        asked = frame.make(action).time
    if asked == frame.ON_THE_WAY:
        why = f"{action['type']}: game time passes here by an advance alone: ask it with arrive false"
        results, progressed = [{"ok": False, "error": why, "malformed": True}], False
        course.answered(results)
    else:
        # no wait follows a travel request refused
        results, progressed, _ = perform(env, raw, [action], 0, evidence, course.answered, asking)
    course.stepping(results, 0)
    passed = env.frames - before
    if passed and asked != frame.ASKED:
        raise GameError(f"{action['type']}: {passed} frames passed with a request that is not game time")
    # Progress follows from what the bot is told: frames its own advance's answer says, or a request of
    # PROGRESS done. How far the game's ships came in them (ship_updates) it is not given, and whether the
    # run goes on must not follow from it: what bounds a run that only advances is the game-time limit.
    progressed = progressed or passed > 0
    wall = time.monotonic() - started if passed else 0.0
    return Turn([action], results, evidence, progressed, 0, None, passed, wall)


def answered(turn):
    """What a bot asked for one request at a time is told of it, beside the new observation: whether it was
    done, else the word of why not; and of game time its answer, which is made from what the bot could be
    given. Nothing else: an operation's value and a refusal's text may hold what it was not given."""
    (action,), (result,) = turn.actions, turn.results
    if result["ok"]:
        # (a pick that sends the game nothing is no operation of the frame: runner.Asking)
        timed = getattr(frame.OPERATIONS.get(action["type"]), "time", None) == frame.ASKED
        return {"ok": True, "refused": None, "answer": result["result"] if timed else None}
    why = "malformed" if result.get("malformed") else result.get("refused", "not_shown")
    return {"ok": False, "refused": why, "answer": None}


def ending(env, max_frames=1800):
    """What the game-over screen says ended the run (the screen opens some seconds after a ship is
    lost). A screen that does not open or carries no text is a failed reading (ReadingFailed)."""
    raw = env.current()
    waited = 0
    while "gameover" not in raw["windows"] and waited < max_frames:
        info, raw = env.step(60)
        waited += info["frames"]
    if "gameover" not in raw["windows"]:
        raise ReadingFailed(f"the game-over screen did not open within {waited} frames")
    if not isinstance(raw.get("gameover_text"), str):
        raise ReadingFailed("the game-over screen is open but its text was not read")
    return raw["gameover_text"]


def where_it_ended(summary, raw):
    """Where the run ended, from its last state. A state without the fields (the first one, kept
    when the reading after it failed, included) is a failed reading: counted, and the run keeps its
    summary line."""
    if not (raw and raw.get("map")):
        return
    world = raw["map"]
    player = raw.get("player") or {}  # the last reading may be of the star map only
    try:
        summary.update(
            sector=world["sector"] + 1,
            hull=player.get("hull"),
            scrap=player.get("scrap"),
            beacons=sum(1 for place in world["locations"] if place["visited"]),
            where=world["locations"][world["here"]].get("event_name") if "here" in world else None,
        )
    except (KeyError, IndexError, TypeError) as error:
        fault = f"the last state has no whole map: {error!r}"
        if summary["outcome"] == "env_failure":
            summary["summary_fault"] = fault  # beside the fault the run already has
        else:
            summary["ended_as"] = summary["outcome"]
            summary["outcome"] = "env_failure"
            summary["failure"] = "ReadingFailed"
            summary["detail"] = fault


def read_ending(env, summary):
    """The game-over text onto the summary. A failed reading is an environment fault even after the
    game has ended, and so is a state without the fields the screen is read from; what the run
    looked like before it is kept beside the fault."""
    try:
        summary["ending"] = ending(env)
    except (GameError, RuntimeError, KeyError, IndexError, TypeError) as error:
        summary["ended_as"] = summary["outcome"]
        summary["outcome"] = "env_failure"
        if isinstance(error, (GameError, RuntimeError)):
            summary["failure"] = type(error).__name__
            summary["detail"] = f"reading the ending: {error}"
        else:
            summary["failure"] = "ReadingFailed"
            summary["detail"] = f"reading the ending: the state has no field {error!r}"


def write(log, fights, line):
    """One line of the run's record. The fights it closes (ftlenv/fightlog.py) follow it, each as a
    line of its own: read from the record's lines alone, written to the record only."""
    log.write(json.dumps(line, separators=(",", ":")) + "\n")
    for result in fights.add(line):
        log.write(json.dumps(result, separators=(",", ":")) + "\n")


def write_boundaries(env, log, of):
    """The observations the requests of decision `of` let game time pass by, a line of their own (play)."""
    if env.boundaries:
        log.write(json.dumps({"boundaries": env.boundaries, "of": of}, separators=(",", ":")) + "\n")
        env.boundaries = []


def record_sounds(env, log, kept, after):
    """The sounds since the last call, written as a line of their own after decision line `after` when the
    run keeps them. Taken whether or not it does, so that a fault is never missed."""
    batch = env.take_sounds()
    if log and kept and batch:
        log.write(json.dumps({"sounds": batch, "after": after}, separators=(",", ":")) + "\n")


def picture(env, summary, evidence):
    """A picture of the state the run stopped in, into the file `evidence` (None: no picture).
    Optional: its failure is noted beside the run's own outcome and never hides it."""
    if not evidence or not env.game.conn:
        return
    mode = dict(env.mode)
    try:
        env.set_mode(WATCH)
        env.tick(3)
        env.screenshot(evidence)
        summary["evidence"] = str(evidence)
    except Exception as error:  # noqa: BLE001 - the picture is optional; its failure must not hide the run's own
        summary["evidence_error"] = str(error)
    env.mode = mode


def retire(env, summary, evidence):
    """The end of a game whose run ended in a fault. After a fault nothing more is asked of the game
    for the run and nothing more is recorded: the picture is the last thing asked of it, on a record
    already closed (its loops are in no record), and the process plays no other run, since nobody
    vouches for the state it is in (FTLEnv.reset then launches anew)."""
    if env.game.conn:
        picture(env, summary, evidence)
        env.game.kill_game()


def open_record(path, fixture=None):
    """The run's record, opened with its first line: its format, so that a record without its summary
    line (the last) is known as cut short, and what a test fixture gave the run, for a run that has
    one. On the disk before the game is asked for anything: a run cut short has no summary. Closed by
    play with the summary line."""
    log = gzip.open(path, "wt")  # noqa: SIM115 - closed with the summary line
    mark = {} if fixture is None else {"fixture": dict(fixture)}
    log.write(json.dumps({"record": {"format": FORMAT}, **mark}) + "\n")
    log.flush()
    return log


def begin(env, path):
    """A run's record begins (FTLEnv.opened). -> what its first line says a test tool writes, and the record
    (None: the run has none). One that could not be opened has not begun."""
    fixture = env.opened()
    try:
        log = open_record(path, fixture) if path else None
        if log:
            env.on_file(kinds.first_line(path))
        return fixture, log
    except BaseException:
        env.closed()
        raise


def given(env, raw, asking=None):
    """What the bot is given of this state, its digest, taken before the bot can touch it, and what the mask was
    given of the sounds (FTLEnv.heard: those since the observation the bot was given before) and of the loop's own
    count (Asking.told; None: the loop counts nothing)."""
    frame.decidable(raw, env.aside, "decision")
    heard = env.heard()
    counted = None
    if asking is not None:
        asking.at(raw, env.frames)
        counted = asking.told()
    observation = mask(raw, heard, counted)  # the bot is given only what a player could see and hear, and that count
    if asking is not None:
        if asking.lost(observation):  # a pick that names what this observation no longer shows: let go, then told
            counted = asking.told()
            observation = mask(raw, heard, counted)
        asking.given(observation)
    return observation, digest(observation), heard, counted


def taken(env, raw, course, n, asking=None):
    """-> (the state decision n is taken in, what the bot is given of it, its digest, what was heard, what the mask
    was given of the loop's count). What is heard from here on is the next observation's (FTLEnv.given)."""
    course.at(raw, n)
    observation, seen, heard, counted = given(env, raw, asking)

    def onward(picks):
        """Where a branch writes its number: from here the loop counts for the bot that plays on (Asking.hand). -> the
        digest of what that bot is given of the state before the write, which the write must not change."""
        if asking is not None:
            asking.hand(picks)
        return given(env, raw, asking)[1]

    rolled = course.roll(env, seen, onward)
    if rolled is not None:
        raw, (observation, seen, heard, counted) = rolled, given(env, rolled, asking)
    env.given()
    return raw, observation, seen, heard, counted


def record_events(env, log, fights, after, final=False):
    """The fight record since the last call (ftlenv/events.py), written as a line of its own after
    decision line `after`. Taken whether or not there is a log, so that a fault is never missed.
    final: the run ended, and the bridge first writes the state of this moment (env.final), which the
    run's last fight closes at."""
    failed = None
    if final:
        try:
            env.final()
        except GameError as error:  # raised after the record so far is written
            failed = error
    batch = env.take_events()
    if log and batch:
        write(log, fights, {"events": batch, "after": after})
    if failed:
        raise failed


def unwritten(env, fixture):
    """A run whose first line says nothing of a test tool's writing begins in a process no tool gave code."""
    if not fixture and env.game.evals:
        raise GameError("the game was given code (op eval) before a run whose first line says nothing of it")


class Free:
    """The course of a run that follows no record. What another one does at each of these places is its
    own (scripts/replay.py, Course); this one does nothing."""

    def holding(self, log):
        """The record, opened: every line of the run goes through what this returns."""
        return log

    def due(self, _n):
        """Decision n is about to begin: nothing of it has been asked of the game."""

    def at(self, _raw, _n):
        """The state decision n is taken in."""

    def listed(self, bot):
        """Whether the loop holds a beam's first pick (Asking: picks) from the run's start: the bot's that plays it."""
        return getattr(bot, "listed", False)

    def roll(self, _env, _seen, _onward):
        """That state is one a decision is taken in, and this is the digest of what the bot is given of it.
        -> the state the random state was written into, None where nothing is written. onward(picks): where it is
        written, the loop counts from there for the bot that plays on (runner.taken)."""

    def decide(self, ask, _seen):
        """-> (what is asked at this decision, the frames after it). ask() asks the bot: the loop hands it what it is
        given, and nothing else."""
        return ask()

    def tell(self, last):
        """What the bot is told, at the next decision, of the request it made at this one (one_request)."""
        return last

    def answered(self, results):
        """The last of these answers just came; the next request has not been sent."""

    def stepping(self, _results, _frames):
        """Every request of the decision has its answer; these frames are about to be let pass."""

    def close(self, summary):
        """The run stopped with this outcome; its closing lines are still to come."""

    def ended(self, summary):
        """Every line is written but the last, which this summary is."""


def unrolled(env, summary, fixture, rolled):
    """That a run whose first line says that a branch's number is written ended well and it was not written, whatever
    kind of branch it is (one held to its parent goes on as that without it). In words, or None."""
    if summary["outcome"] == "env_failure" or BRANCH not in (fixture or {}) or env.rolled[rolled:]:
        return None
    return "the record's first line says that a branch's number is written, and none was"


def misrolled(env, fixture, wrote, rolled, path):
    """What a branch's record says of its one write, its first line read once more from its file, against what
    was sent since: the decision and the number, not only the name. In words, or None."""
    sent = env.rolled[rolled:]
    if len(sent) != env.wrote[wrote:].count(BRANCH):
        return f"{env.wrote[wrote:].count(BRANCH)} writes of a branch are named, {len(sent)} known"
    if not sent:
        return None
    if not path:
        return "a branch's number was written and no record is on file"
    try:
        said = json.loads(kinds.first_line(path)).get("fixture")
    except (OSError, EOFError, ValueError) as error:
        return f"a branch's number was written and the record's first line cannot be read: {error}"
    if said != fixture or not isinstance(said, dict) or set(said) != {BRANCH}:
        return "a branch's number was written and the record's first line is not the one it began with"
    if sent != ((said[BRANCH].get("at"), said[BRANCH].get("number"), said[BRANCH].get("mix")),):
        return f"a branch's number was written as {sent}, the first line says {said[BRANCH]!r:.200}"
    return None


def hold_resets(env, summary, rolled, frozen=None):
    """Of a branch that mixes its number into the resets of the generator: what became of every one of them goes
    into its summary, and is held to the key that was sent (which is the first line's: misrolled). What cannot
    be read, or is not as it must be, is the environment's fault."""
    mixes = [mix for _, _, mix in env.rolled[rolled:] if mix is not None]
    if not mixes or summary["outcome"] == "env_failure":
        return
    try:
        summary["resets"] = resets.summary(frozen.resets) if frozen else env.resets()
        wrong = resets.fault(summary, mixes[0])
    except Exception as error:  # noqa: BLE001 - as in play's loop: the run keeps its summary line
        wrong = f"the resets could not be read: {error!r}"
    if wrong:
        detail = f"after the last decision: {wrong}"
        summary.update(ended_as=summary["outcome"], outcome="env_failure", failure="ReadingFailed", detail=detail)


def unsaid(env, summary, fixture, since, path):
    """A run's record ends: what was written to the game `since` it began (so many writes, so many of them a
    branch's) is held against the record's own first line (`fixture`), whatever became of the environment's
    mark in between. What that line does not speak of is the environment's fault, and the summary says so."""
    wrote, rolled = since
    names = sorted(set(env.wrote[wrote:]) - set(fixture or {}))
    wrong = misrolled(env, fixture, wrote, rolled, path)
    if wrong:
        fault = wrong
    elif names:
        fault = f"the game was written to ({', '.join(names)}) and the record's first line does not say so"
    elif not fixture and env.game.evals:
        fault = "the game was given code (op eval) and the record's first line says nothing of it"
    else:
        return
    if summary["outcome"] == "env_failure":
        summary["written_fault"] = fault  # beside the fault the run already has
    else:
        summary.update(ended_as=summary["outcome"], outcome="env_failure", failure="WrittenUnsaid", detail=fault)


def decided(take, env, bot, raw, course, observation, seen, last, asking=None):
    """A completed decision or the decision interrupted by a proven game freeze."""
    try:
        return take(env, bot, raw, course, observation, seen, last, asking), None
    except GameFrozen as error:
        if error.turn is None:
            raise
        return error.turn, error


def record_turn(env, log, fights, n, state, turn, frozen, sounds=False):
    """One decision and its events, including the last unanswered request when the game froze.
    The first len(results) requests completed. If all did, the freeze was in the following step.
    state: (the state, what was heard, the digest of what the bot was given, what the mask was given of the loop's
    count: on the line, "asking", only where there is one); sounds: whether the run keeps the sounds' own lines
    (record_sounds)."""
    raw, heard, seen, counted = state
    if frozen:
        count = len(turn.results)
        during = (
            {"request": count, "action": turn.actions[count]} if count < len(turn.actions) else {"step": turn.frames}
        )
        frozen.proof = {**frozen.proof, "during": during}
    if log:
        write(
            log,
            fights,
            {
                "n": n,
                "frame": env.frames,
                "raw": raw,
                "heard": heard,
                **({} if counted is None else {"asking": counted}),
                "seen": seen,
                "actions": turn.actions,
                "results": turn.results,
                **({"evidence": turn.evidence} if turn.evidence else {}),
                "frames": turn.frames,
                "step": turn.step,
                **({"freeze": frozen.proof} if frozen else {}),
            },
        )
        write_boundaries(env, log, n)
    record_sounds(env, log, sounds, n)
    record_events(env, log, fights, n)


def play(
    env: FTLEnv,
    bot,
    seed,
    log_path=None,
    max_decisions=20000,
    stall_limit=40,
    evidence=None,
    max_game_hours=3.0,
    cheat=False,
    boundaries=False,
    sounds=False,
    course=None,
    pause_requests=None,
    beacon_minutes=None,
):
    """Returns a summary dict. course: the record the run follows up to a decision (None: none). What a
    test tool writes into the run (env.fixture: extra crew, no fuel,
    ...) is written on the record's first line and into the summary (a run cut short has none): such a
    run is never counted as one of play (report.py, runs.py, compare.py). What that line says is fixed as
    it is written (FTLEnv.opened): a write it does not speak of is a fault where it is tried.
    outcome:
    victory | defeat      the game ended (loss_reason "game froze" for a proven terminal freeze)
    env_failure           crash, hang, protocol break or harness exception
    stalled               stall_limit decisions in a row in which the game did not advance at all
                          (when game time passed in them: only once STALL_FRAMES had passed). A decision
                          of the one-at-a-time loop whose advance let frames pass is none of them
    bot_stuck             the game runs, but the bot stayed at one beacon for IDLE_LIMIT without fighting (a run
                          with no beacon_minutes: one with them ends by those)
    decision_limit        max_decisions reached (the environment's own guard)
    out_of_limit          a limit of game time reached, and "limit" says which: "run" (max_game_hours) or "beacon"
                          (beacon_minutes at one beacon; None: no such limit). Not a defeat: told apart from one
                          (owner, 2026-11-30). pause_requests (None: no limit) ends no run: at it the bot can ask
                          only to let game time pass, or to answer or close what is open (Asking)
    boundaries: after a decision in which a request let game time pass, a line {"boundaries": [...], "of": n}
    with every observation that decided where it stopped, in order (frame.passage), for the checks.
    sounds: after a decision, a line {"sounds": [...], "after": n} with the sounds the game would have played
    from that decision's requests on (n -1: before the first), where there were any (ftlenv/sounds.py). A
    decision's line holds what the mask was given of them ("heard") in any case: the sounds since the
    observation before, and the loops that played then."""
    started = time.monotonic()
    one = getattr(bot, "one_request", False)
    take, last = (one_request if one else one_decision), None
    env.boundaries = [] if boundaries else None
    fixture, log = begin(env, log_path)
    since = len(env.wrote), len(env.rolled)
    summary = {
        "seed": seed,
        "bot": bot.name,
        "mode": dict(env.mode),
        "outcome": None,
        "decisions": 0,
        "cheat": cheat,
        "record_format": FORMAT,
        **({} if fixture is None else {"fixture": fixture}),
        "mask_version": VISIBLE_VERSION,  # what "seen" was taken under (scripts/contract.py)
        **({"loop": "one request at a time"} if one else {}),
    }
    course = course or Free()
    asking = Asking(pause_requests, beacon_minutes, max_game_hours, picks=course.listed(bot))
    log = course.holding(log)
    fights = Fights(aided=cheat)
    combat_frames = combat_wall = 0.0
    refused = idle_frames = 0
    raw = frozen = None
    last_combat = 0
    try:
        raw = env.reset(seed)
        unwritten(env, fixture)
        record_sounds(env, log, sounds, -1)  # what the run's start played
        summary["launch_wall"] = time.monotonic() - started
        while True:
            if ended(raw):
                summary["outcome"] = ended(raw)
                break
            asking.at(raw, env.frames)
            if limit := limited(summary["decisions"], max_decisions, asking):
                summary.update(limit)
                break
            in_combat = bool(raw.get("enemy") and raw["enemy"]["hostile"] and not raw["enemy"]["destroyed"])
            if in_combat:
                last_combat = asking.now
            # the older guard of a loop with no limit of its own at a beacon. A run told the plan's minutes at a
            # beacon ends by those, which its bot is shown (out_of_limit, above), and not by a time it is not told
            if asking.beacon is None and asking.now - max(asking.since, last_combat) > IDLE_LIMIT:
                summary["outcome"] = "bot_stuck"
                break
            env.decision = summary["decisions"]
            if cheat:
                env.boost()
                raw = env.observe()
                record_events(env, log, fights, summary["decisions"] - 1)  # what the aid did: before this decision
            course.due(summary["decisions"])
            raw, observation, seen, heard, counted = taken(env, raw, course, summary["decisions"], asking)
            turn, frozen = decided(take, env, bot, raw, course, observation, seen, last, asking)
            if in_combat:
                combat_frames += turn.passed
                combat_wall += turn.wall
            record_turn(env, log, fights, summary["decisions"], (raw, heard, seen, counted), turn, frozen, sounds)
            summary["decisions"] += 1
            if frozen:
                summary.update(outcome="defeat", loss_reason=FROZE)
                break
            refused = 0 if turn.progressed else refused + 1
            idle_frames = 0 if turn.progressed else idle_frames + turn.passed
            last = course.tell(answered(turn)) if one else None
            raw = env.current()  # read before a stall is called: the decision may have ended the run
            if refused >= stall_limit and (turn.passed == 0 or idle_frames >= STALL_FRAMES) and not ended(raw):
                summary["outcome"] = "stalled"
                summary["detail"] = f"last actions {turn.actions} -> {turn.results} {turn.evidence}"
                break
    except (GameCrashed, GameHung, GameError) as error:
        summary["outcome"] = "env_failure"
        summary["failure"] = type(error).__name__
        summary["detail"] = str(error)
        raw = env.raw
    except Exception:  # noqa: BLE001 - a run must end with a classified outcome, never with a lost process
        summary["outcome"] = "env_failure"
        summary["failure"] = "harness_error"
        summary["detail"] = traceback.format_exc()
        raw = env.raw
    raw, reported_frames = env.whole_at_freeze() if frozen else (raw, env.frames)
    course.close(summary)
    if summary["outcome"] == "stalled":
        picture(env, summary, evidence)
    where_it_ended(summary, raw)
    summary["doors"] = env.doors()  # what the watch of a ship's clean-up counted (FTLEnv.doors): 0 is written as 0
    summary.update(
        frames=reported_frames,
        game_seconds=(raw or {}).get("sim_time", reported_frames / 60),
        wall=time.monotonic() - started,
        step_wall=env.wall_in_steps,
        combat_frames=combat_frames,
        combat_wall=combat_wall,
    )
    if not frozen and summary["outcome"] in ("victory", "defeat"):  # read after the figures above, so that
        read_ending(env, summary)  # waiting for the screen does not enter them
    try:  # what the game did after the last decision (the wait for the closing screen included)
        record_sounds(env, log, sounds, summary["decisions"] - 1)
        final = not frozen and summary["outcome"] != "env_failure"
        record_events(env, log, fights, summary["decisions"] - 1, final=final)
    except Exception as error:  # noqa: BLE001 - classified as in the loop above: the run keeps its summary line
        if summary["outcome"] == "env_failure":
            summary["events_fault"] = str(error)  # beside the fault the run already has
        else:
            summary["ended_as"] = summary["outcome"]
            summary["outcome"] = "env_failure"
            summary["failure"] = type(error).__name__ if isinstance(error, GameError) else "harness_error"
            summary["detail"] = f"after the last decision: {error}"
    unsaid(env, summary, fixture, since, log_path)
    missing = unrolled(env, summary, fixture, since[1])
    if missing:
        summary.update(ended_as=summary["outcome"], outcome="env_failure", failure="ReadingFailed", detail=missing)
    hold_resets(env, summary, since[1], frozen)
    if log:
        try:  # the fight still open closes with the run
            for result in fights.finish(summary):
                log.write(json.dumps(result, separators=(",", ":")) + "\n")
        except Exception:  # noqa: BLE001 - as in the loop above: the run keeps its summary line
            if summary["outcome"] == "env_failure":
                summary["fights_fault"] = traceback.format_exc()
            else:
                summary["ended_as"] = summary["outcome"]
                summary["outcome"] = "env_failure"
                summary["failure"] = "harness_error"
                summary["detail"] = f"closing the last fight: {traceback.format_exc()}"
        course.ended(summary)
        try:  # the record's last line and its close (gzip writes its end here): a failure is a counted fault
            log.write(json.dumps({"summary": summary}) + "\n")
            log.close()
        except Exception:  # noqa: BLE001 - the run's summary still goes back to census
            if summary["outcome"] != "env_failure":
                summary["ended_as"] = summary["outcome"]
                summary["outcome"] = "env_failure"
                summary["failure"] = "harness_error"
            summary["record_fault"] = traceback.format_exc()
    if summary["outcome"] == "env_failure":
        retire(env, summary, evidence)
    env.closed()
    return summary
