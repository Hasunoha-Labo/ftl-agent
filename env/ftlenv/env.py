"""FTL environment: reset(seed) / observe / do / step, on top of one Game process.

A player's request goes through the frame (frame.py; `do`): every operation is a declaration in
operations.py, and nothing here knows one from another. Nothing here holds a screen position
either: an input goes to the game through its own top-level handlers, a key where the game has one
for the action, else the pointer at a thing named by number (lua/frame.lua, lua/targets.lua).
Everything here returns the RAW state (it contains hidden values). Agents must only
be given `visible.mask(raw)`; see visible.py.
"""

import copy
import json
import os
import re
import time

from . import advance as _advance  # noqa: F401 - registers its operations on the frame
from . import events, frame, kinds, resets, sounds
from . import operations as _operations  # noqa: F401 - registers the operations on the frame
from .frame import ReadingFailed
from .game import UN_SYSTEMS, Game, GameError, LaunchFailed

FPS = 60  # simulation frames per game second (fixed step)

FAST = {"render": True, "cap": False, "fixed": True, "draw": False}
WATCH = {"render": True, "cap": False, "fixed": True, "draw": True}  # same simulation, visible
VANILLA = {"render": True, "cap": True, "fixed": False, "draw": True}  # unmodified timing
REALCLOCK = {
    "render": True,
    "cap": True,
    "fixed": False,
    "draw": False,
}  # the game's clock and frame cap, nothing drawn


# Every key the environment presses by name (lua/frame.lua): each system's own keys up and down
# (as the game's hotkey table names them, SystemBox::KeyDown), the weapons', the crew members', the
# jump and ship buttons', the crew screen's, the Crystal's lockdown, the crew stations' two and
# force_autofire. The environment's settings (Game.settings) give each its own key.
HOTKEYS = (
    *UN_SYSTEMS,
    *(f"un_{name}" for name in UN_SYSTEMS),
    *(f"weapon{n}" for n in range(1, 5)),
    *(f"crew{n}" for n in range(1, 9)),
    *(f"drone{n}" for n in range(1, 4)),
    *(
        "jump",
        "ship_info",
        "ship_inv",
        "ship_crew",
        "lockdown",
        "savePositions",
        "loadPositions",
        "force_autofire",
        "open",
        "close",
        "activate_cloak",
        "activate_battery",
        "send_tele",
        "ret_tele",
        "start_hacking",
        "mindControl",
    ),
)


# The keys the environment presses by their code: Escape, an event's choices ("1" for the first,
# ChoiceBox::KeyDown takes the key less "1" as the choice, 0x4e55f1) and the two sector keys
# (StarMap::KeyDown, "1" and "2", 0x614cf9).
PRESSED_CODES = (27, *range(ord("1"), ord("9") + 1))
# What the game holds every key against before an open window takes it: CApp::OnKeyDown
# (force_autofire, pause) and CommandGui::KeyDown (increase_font, decrease_font, 0x4fd181-0x4fd1e6:
# they act and do not stop the key).
AHEAD_OF_WINDOWS = ("force_autofire", "pause", "increase_font", "decrease_font")
# The fixed keys CommandGui::KeyDown acts on before the ship's handlers take a key: Escape
# (0x4fd1ec), and "l" (0x4fd309) only with the command console on, which settings_fault refuses (the
# game's own default puts hacking on "l"). After them every key goes to CombatControl, CrewControl
# and SystemControl, and is held against the hotkeys left (jump, savePositions, loadPositions,
# hacking_overlay): none of those compares a fixed code.
FIXED_AHEAD_OF_SHIP = {27: "Escape"}
# what Game.settings writes (settings.ini) -> the field the game reads it into (lua/frame.lua)
WRITTEN = {
    "language": "language",
    "framelimit": "frame_limit",
    "vsync": "vsync",
    "fullscreen": "fullscreen",
    "sound": "sound",
    "music": "music",
    "dialog_keys": "dialog_keys",
}


def settings_fault(settings, written):
    """What is wrong with the settings the game took (lua/readings.lua, "settings"), against what the
    environment wrote (`written`, Game.settings). None when nothing is. Wrong:
    - a setting written that the game did not take (the language is the text the bot is given; the
      display decides where the pointer lands; the frame cap and sound are checked too);
    - event dialogs that do not take number keys at once (dialogKeys 1, ChoiceBox::KeyDown), the
      game in a full screen, or the command console on;
    - a pointer the game does not take where the window has it (CApp::OnMouseMove: a bar, a shift
      or a scale other than 1), which every press and the parking assume;
    - a key binding written (the un_ keys) that the game holds on another key;
    - a key the environment presses by name that is unbound, or that any other entry of the game's
      whole hotkey table also holds (every key is held against all of them on its way to the ship),
      or that is a fixed key acted on ahead of the ship (FIXED_AHEAD_OF_SHIP);
    - a key the environment presses by code that a hotkey acted on ahead of the windows holds."""
    for name, field in WRITTEN.items():
        if name not in written:
            continue
        want, got = written[name], settings[field]
        if isinstance(got, bool):
            want = bool(int(want))
        elif isinstance(got, int):
            want = int(want)
        if got != want:
            return f"{name} is {got!r} in the game, {want!r} was written"
    if settings["dialog_keys"] != 1:
        return f"dialogKeys is {settings['dialog_keys']}, not 1"
    if settings["fullscreen"] or settings["current_fullscreen"]:
        return f"the game runs in a full screen ({settings['fullscreen']}, {settings['current_fullscreen']})"
    if settings["command_console"]:
        return "the command console is on"
    pointer = settings["pointer"]
    if pointer["bar"] != [0, 0] or pointer["shift"] != [0, 0] or pointer["scale"] != [1, 1]:
        return f"the game moves the window's pointer: {pointer}"
    keys = settings["hotkeys"]
    if not keys:
        return "the hotkey table read as empty"
    missing = [name for name in HOTKEYS if not keys.get(name)]
    if missing:
        return f"no key bound to {', '.join(missing)}"
    for name in sorted(set(written) & set(HOTKEYS)):  # a key binding written (the un_ keys) is the one taken
        if keys[name] != int(written[name]):
            return f"{name} is key {keys[name]} in the game, {written[name]} was written"
    for name in HOTKEYS:
        others = sorted(other for other, code in keys.items() if code == keys[name] and other != name)
        if others:
            return f"key {keys[name]} is bound to {name} and to {', '.join(others)}"
        if keys[name] in FIXED_AHEAD_OF_SHIP:
            return f"{name} is bound to key {keys[name]}, {FIXED_AHEAD_OF_SHIP[keys[name]]}"
    for code in PRESSED_CODES:
        taken = [name for name in AHEAD_OF_WINDOWS if keys.get(name) == code]
        if taken:
            return f"key {code}, which the environment presses, is bound to {', '.join(taken)}"
    return None


# The frames a step may go on beyond those asked for when it would end in a pending arrival
# (lua/main.lua, progress). One has been enough in every one seen; more is a cap, not a wait.
STEP_OVER = 10
# With the game's own clock a step is asked for in game time, and how many frames that is the machine
# decides: about one a sixtieth. Twice as many is a cap for a clock that stands still, not a wait.
BY_TIME = 2


# The fixture marks that are no test tool's (scripts/replay.py): a run played again from its record, and
# a run that parts from one by its random state, which is all such a run writes (FTLEnv.roll).
REPLAY, BRANCH = OF_REPLAY = ("replay", "branch")


class SettingsRefused(GameError):
    """The game started without the settings the environment wrote for it (settings_fault): the
    run's environment fault, counted where it happened."""


class WrittenUnsaid(GameError):
    """A write to the game that the run's record does not speak of: the run is none of play and does not
    say so. It is not written."""


class FTLEnv:
    def __init__(self, label="env", display=90, mode=None, keep=False, settings=None, mute=True, rng_salt=0):
        self.rng_salt = rng_salt  # non-zero: same seed (same map), different random draws
        self.game = Game(label, display, keep=keep, settings=settings, mute=mute)
        self.mode = dict(mode or FAST)
        self.raw, self.fresh = None, False
        self.frames = 0  # simulation frames since reset
        self.wall_in_steps = 0.0  # wall seconds spent inside step()
        self.seed = None
        self.start_options = {}  # sent with "new": what is picked in the hangar
        self.boost_options = {}  # options of the coverage aid (lua/boost.lua)
        self.origins = events.Origins()  # what made each projectile of this run (ftlenv/events.py)
        self.hearing = sounds.Hearing()  # what this run has sounded (ftlenv/sounds.py)
        self.sounded = []  # and what of it is not taken for the record (take_sounds)

    def close(self):
        self.game.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    # ---- basic ops ----
    reuse = 0  # runs one game process may play before it is relaunched (0: always relaunch)
    started = None  # the game's reply to the last "new"
    aside = None  # what the collector told beside the state held (_take)
    _fixture = None  # what a tool has set (fixture)
    kept = None  # what the last look at passing game time left, and the frame it was taken at (frame.passage)
    boundaries = None  # a list: the observations the passages of this run's requests looked at (runner.play)
    run_open = False  # a run is being recorded (opened to closed)
    mark = None  # what that run's record says on its first line that a test tool writes into it
    announced = None  # its first line as it stands in its file (on_file), the text; None: none is on file
    decision = None  # the number of the decision that run is at (runner.play)
    rolled = ()  # every write of a branch, in order: (the decision it was made at, the number, the key) sent (roll)
    wrote = ()  # the names of what was written to the game, in order, whatever any record said of it (write)
    runs_in_process = 0
    played = ()  # the seeds the running process was given, in their order

    @property
    def fixture(self):
        """What the record of this environment's next run says of it (opened), a dict; None: a run of play. What a
        test tool writes into the game (write), as the tool has set it, and, where the run would start in a process
        that has played already (reusable), `process`: how many runs that was. Such a run is not as one of play: a
        process keeps of a run what decides the next (lua/main.lua). Within a run, what the tool has set. A run that
        says `process` alone is let the code any marked run is (opened, no_code), which is not meant to stay."""
        if self.run_open or not self.reusable():
            return self._fixture
        return {**(self._fixture or {}), "process": {"played": self.runs_in_process}}

    @fixture.setter
    def fixture(self, said):
        self._fixture = said

    def reusable(self):
        """Whether the next run starts in the running game's process, not a new one: there is a process that
        came up and did not fail, and the runs it may play are not used up."""
        game = self.game
        if not self.reuse or self.runs_in_process >= self.reuse:
            return False
        return game.proc is not None and game.proc.poll() is None and game.conn is not None

    def _back_to_menu(self):
        """Return the running game to its main menu instead of launching again. False, before
        anything is asked, if there is no usable process (reusable)."""
        if not self.reusable():
            return False
        game = self.game
        # Once asked, every failure (an error answered, a crash, a hang, an unreadable reply) is this
        # run's environment fault, never replaced by a fresh launch. The process is ended with it (an
        # error answered leaves the connection open), so the next run launches anew.
        try:
            game.ok("to_menu", timeout=30)
        except BaseException:
            game.kill_game()
            raise
        return True

    def reset(self, seed):
        """Start a new run with this seed: from the running game's main menu (reuse), else in a fresh
        process. Only a process that does not come up is LaunchFailed; every later failure is the
        run's own fault."""
        self.seed, self.frames, self.wall_in_steps = seed, 0, 0.0
        self.raw, self.started, self.fresh = None, None, False  # nothing of the previous seed is this one's
        self.kept = None
        if not self._back_to_menu():
            try:
                self.game.launch()
            except (GameError, OSError) as error:
                raise LaunchFailed(f"{type(error).__name__}: {error}") from error
            self.runs_in_process, self.played = 0, ()
        self.runs_in_process += 1
        # for the failure of a run whose process ends (Game.last_words): what this process was given, this seed last
        self.played = self.game.played = (*self.played, seed)
        # Timing mode first: with the real clock even the few frames of the hangar-to-game
        # transition advance the simulation by a wall-clock-dependent amount.
        self.game.ok("mode", **self.mode)
        if os.environ.get("FTL_BRIDGE_RNGTRACE") == "1":
            self.game.ok("rng_trace", on=True)
        extra = {"rng": seed + self.rng_salt} if self.rng_salt else {}
        # The fight record starts with the run: what the bridge handed over until now (the game going
        # back to its menu, or starting) belongs to no run, and every reply so far has emptied the
        # bridge's own buffer.
        self.game.events, self.game.sounds = [], []
        self.origins = events.Origins()
        self.hearing, self.sounded = sounds.Hearing(), []
        self.started = self.game.ok("new", seed=seed, timeout=180, **extra, **self.start_options)
        # the doors of this run (doors): what the way here cleaned up (the hangar's ship, a run before) is not its own
        self.game.doors_held, self.game.doors_left = 0, 0
        self._take(self.started)  # a state the reply could not carry is a failed reading, as anywhere
        written = dict(self.game.settings)
        if "cap" in self.mode:  # the timing mode sets the game's frame cap over settings.ini (lua/main.lua, set_mode)
            written["framelimit"] = int(self.mode["cap"])
        fault = settings_fault(self.read("settings"), written)
        if fault:
            raise SettingsRefused(f"the game did not take the environment's settings: {fault}")
        raw = self.observe()  # "new" returns at the opening event dialog (older bridges: a few loops before it)
        for _ in range(40):
            if raw.get("event"):
                break
            raw = self.tick(5)
        return raw

    def _take(self, packet, sections=None, playing=None):
        """Keep the state a reply carried. sections: what was asked for (None: all of it), playing: whether
        a run is under way (None: whether one was begun); the state is held to both. A reduced state
        (asked for with `sections`) serves the controller's own checks only: current() will fetch the
        whole state before anyone decides on it."""
        if "obs" not in packet:
            raise ReadingFailed(f"observation failed: {packet.get('obs_error')}")
        raw, aside = frame.parts(packet["obs"])
        self.aside, self.raw, self.fresh = aside, raw, False  # kept for the run's record whatever its form
        fault = frame.unlike(raw, aside, sections, self.started is not None if playing is None else playing)
        if fault:
            raise ReadingFailed(f"the state is not of the form the bridge gives: {fault}")
        self.fresh = not raw.get("partial")
        if self.fresh:
            self.last_whole = raw, self.frames
        return raw

    def whole_at_freeze(self):
        """The last complete observation and the frame count when the game sent it.
        A partial reading during transit can update both raw and frames before the next full state."""
        return self.last_whole if self.raw.get("partial") else (self.raw, self.frames)

    def doors(self):
        """For the run's summary: what the watch of a ship's clean-up counted in this run (vbridge.cpp, "a door that
        outlives its ship"). held: the crew the game would loop again that held a door of a ship being cleaned up
        (0 but in a run that ended there, as FreedDoorHeld); left_behind: those in no list that held one (the
        ship's own, dead or alive), never a fault; None where no reply of a game said (a stand-in)."""
        return {"held": getattr(self.game, "doors_held", 0), "left_behind": getattr(self.game, "doors_left", None)}

    def take_events(self):
        """The fight record since the last call (ftlenv/events.py), in the order the game made it.
        A record the bridge could not keep, a shot from no known weapon slot or artillery system, a
        game restored from a save (the record does not follow a restore), a record that cannot be read
        whole, or a projectile with no record of what made it, is an environment fault
        (ReadingFailed), never left out quietly."""
        blocks, self.game.events = self.game.events, []
        lost, unplaced, restored = (sum(block[i] for block in blocks) for i in (1, 2, 3))
        if lost or unplaced or restored:
            raise ReadingFailed(
                f"fight record: {lost} events could not be recorded, "
                f"{unplaced} shots from no known weapon slot or artillery system, "
                f"{restored} games restored from a save"
            )
        try:
            batch = [event for block in blocks for event in events.decode(block[0])]
            self.origins.check(batch)
        except ValueError as error:
            raise ReadingFailed(str(error)) from error
        return batch

    def listen(self):
        """What the replies since the last call brought of the sounds, into the run's hearing (ftlenv/sounds.py).
        A sound the bridge could not keep, that cannot be read or that the table does not hold, a loop that does
        not fit what the bridge holds as playing, and a loop of the application without its picture, in which
        three of the game's warnings start, are environment faults (ReadingFailed)."""
        blocks, self.game.sounds = self.game.sounds, []
        lost, undrawn = (sum(block[i] for block in blocks) for i in (1, 3))
        if lost:
            raise ReadingFailed(f"sounds: {lost} did not fit the bridge's buffer")
        if undrawn:
            raise ReadingFailed(f"sounds: the game's picture did not run in {undrawn} loops, and warnings start in it")
        try:
            for text, _, playing, _, music in blocks:
                batch = sounds.decode(text)
                self.hearing.add(batch, playing.split(",") if playing else (), sounds.music(music))
                self.sounded += batch
        except ValueError as error:
            raise ReadingFailed(str(error)) from error

    def heard(self):
        """What the mask is given of the sounds now (sounds.Hearing.heard): those since the observation the bot
        was last given. What else is asked or looked at in between takes none of them."""
        self.listen()
        return self.hearing.heard()

    def given(self):
        """The bot has been given the observation of now: what is heard from here on is the next one's."""
        self.listen()
        self.hearing.given()

    def take_sounds(self):
        """The sounds the game would have played since the last call, in order, for the run's record."""
        self.listen()
        batch, self.sounded = self.sounded, []
        return batch

    def observe(self, sections=None):
        """The raw state. sections: None for everything, or a list out of player, enemy, space,
        map, event (the top-level flags always come along)."""
        extra = {} if sections is None else {"sections": sections}
        return self._take(self.game.ok("observe", **extra), sections)

    def current(self, sections=None):
        """The raw state now: the last whole one received if nothing was done since, else a new one
        (of `sections` only, when given)."""
        return self.raw if self.fresh else self.observe(sections)

    def tick(self, n=1, sections=None):
        """Let the application loop run n times with the game paused (menus, dialogs)."""
        extra = {} if sections is None else {"sections": sections}
        return self._take(self.game.ok("tick", n=n, **extra), sections)

    def step(self, frames, timeout=None, sections=None, most=None):
        """Unpause for up to `frames` simulation frames (with the game's own clock: that much game
        time). Stops early at an event dialog, game over, etc. Not while an arrival is pending
        (lua/main.lua, progress): the step then goes on for the game to make it, up to `most` frames in
        all (None: STEP_OVER beyond those asked for), which no step exceeds in either mode. Returns
        (info, raw). A reply that says no frame was run is a broken reply (ReadingFailed): whoever
        counts frames to a cap would never reach it."""
        if most is None:
            most = frames * (1 if self.mode.get("fixed") else BY_TIME) + STEP_OVER
        started = time.monotonic()
        extra = {} if sections is None else {"sections": sections}
        packet = self.game.ok("step", frames=frames, most=most, timeout=timeout or 30 + most / 20, **extra)
        self.wall_in_steps += time.monotonic() - started
        info = packet.get("result")
        if not isinstance(info, dict):
            raise ReadingFailed(f"a step's reply says {info!r:.80} of itself")
        ran, why, updates = info.get("frames"), info.get("interrupted"), info.get("ship_updates")
        if type(ran) is not int or not 1 <= ran <= most:
            raise ReadingFailed(f"a step's reply says that {ran!r} frames ran, of at most {most}")
        if not (why is None or isinstance(why, str)) or type(updates) is not int or updates < 0:
            raise ReadingFailed(f"a step's reply says that {why!r} interrupted it after {updates!r} ship updates")
        self.frames += ran
        return info, self._take(packet, sections, playing=True)

    def read(self, name, **args):
        """A reading of the game by name (lua/readings.lua). It reads only, so the state held stays
        the state now. Its failure is CommandFailed."""
        packet = self.game.ok("read", name=name, args=args)
        if "result" not in packet:  # a reading that answers nothing (lua/json.lua leaves a nil out)
            raise ReadingFailed(f"the reading {name} answered nothing")
        return packet["result"]

    def run(self, steps, sections=None, held=()):
        """One request's whole script in one command (lua/frame.lua): what frame.py planned before
        the first input. held: what every input of it finds in the state as it is told here, or the
        script stops (frame.py, Request.locate). -> the reply: the bridge's answer as "result", and the
        state after it, which the frame takes (_take) once it has looked at the answer."""
        extra = {} if sections is None else {"sections": sections}
        return self.game.ok("run", steps=steps, held=list(held), **extra)

    def do(self, action, shown=None, evidence=None):
        """One request of a player's (a dict with "type" and the operation's fields), through the
        frame (frame.py: the one place a request is refused, sent and sorted). shown: what the bot was
        given at the decision (visible.handles); None: the decision is now. -> its result."""
        return frame.perform(self, action, shown, evidence)

    def write(self, name, code):
        """What a test tool does to the running game with its own hand (Lua code), by the name it has in
        `fixture`. Without that name the game is not written to, and while a run is recorded what counts
        is the name its record's first line gave (opened): a run that was written to says so from that
        line on. Code given to the game past this (Game.call, op eval) while the record says nothing of
        it is refused there, at that moment."""
        said = self.mark if self.run_open else self.fixture
        if name in OF_REPLAY:
            raise WrittenUnsaid(f"{name!r} is not a test tool's: a branch writes once, by itself (roll)")
        if name not in (said or {}):
            whose = "the record of this run" if self.run_open else "this environment's fixture"
            raise WrittenUnsaid(f"{whose} does not say that {name!r} is written")
        self.wrote = (*self.wrote, name)
        self.game.ok("eval", code=code)
        self.fresh = False

    def opened(self):
        """A run's record begins (runner.play, right before its first line): what that line says of a
        test tool's writing is fixed now, whatever becomes of `fixture` afterwards. -> it, or None. One
        record is open at a time: a second opening is refused (the run whose record it is holds what was
        written against its own first line once more where it ends: runner.unsaid)."""
        if self.run_open:
            raise WrittenUnsaid("a run's record is open already: what its first line says is fixed")
        names = set(self.fixture or ())
        if names & set(OF_REPLAY) and len(names) > 1:  # no other write beside the one of a branch
            raise WrittenUnsaid(f"a replay or a branch stands alone in a run's mark, not among {sorted(names)}")
        self.run_open, self.mark, self.announced, self.decision = True, copy.deepcopy(self.fixture), None, None
        open_to_tools = names - set(OF_REPLAY)  # a replay or a branch gives none of its own (roll)
        self.game.no_code = None if open_to_tools else "a run is recorded whose first line says nothing of it"
        return copy.deepcopy(self.mark)

    def on_file(self, line):
        """The run's first line went out to its file (runner.begin, which reads it back from there before the
        game is asked for anything): the text, which is all that roll goes by."""
        if not self.run_open or self.announced is not None:
            raise WrittenUnsaid("a run's first line goes to its file once, as its record begins")
        self.announced = line

    def branch(self):
        """What the run's first line, as it is on the file, says of the one write of a branch: its dict.
        A mark in memory that says otherwise is the environment's fault."""
        if self.announced is None:
            raise WrittenUnsaid("no record is on file that says that this run is a branch")
        said = json.loads(self.announced).get("fixture")
        if said != self.mark:
            raise WrittenUnsaid("what this run says of itself is not what the first line of its record says")
        if not isinstance(said, dict) or set(said) != {BRANCH} or not isinstance(said[BRANCH], dict):
            raise WrittenUnsaid("the record of this run does not say that it is a branch")
        return said[BRANCH]

    def roll(self):
        """The one write of a branch (scripts/replay.py): the game's random state becomes the number the
        run's first line names on file, at the decision it names, and no other. In a branch of a kind that mixes
        (kinds.MIXING), and in no other, the same write makes every later reset of the generator one of the key that
        line names (resets.py). Once, in a process no tool has given code before it. Read back: the key as the
        game has it, and the state after it is the one before it with that number. -> that state."""
        said = self.branch()
        if self.decision is None or self.decision != said.get("at"):
            raise WrittenUnsaid(f"this is decision {self.decision}, the record names decision {said.get('at')}")
        if self.game.evals:
            raise WrittenUnsaid("the game was given code before this: a branch writes its random state once, alone")
        number = said.get("number")
        if not isinstance(number, str) or not re.fullmatch("[0-9a-f]{16}", number):
            raise WrittenUnsaid(f"{number!r} is no random state (16 hex digits)")
        mix = said.get("mix")
        if (said.get("kind") in kinds.MIXING) != (mix is not None):
            raise WrittenUnsaid(f"a branch of kind {said.get('kind')!r} with the key {mix!r} for its resets")
        if mix is not None and not (isinstance(mix, str) and re.fullmatch("[0-7][0-9a-f]{7}", mix)):
            raise WrittenUnsaid(f"{mix!r} is no key for the resets (31 bits, 8 hex digits)")
        before, shut = self.current(), self.game.no_code
        self.game.no_code = None
        try:
            self.wrote = (*self.wrote, BRANCH)
            self.rolled = (*self.rolled, (self.decision, number, mix))
            if mix is None:
                self.game.ok("eval", code=f"bridge_set_rng(0x{number})")
            else:
                code = f"local key = bridge_mix(0x{mix}) bridge_set_rng(0x{number}) return key"
                taken = self.game.ok("eval", code=code).get("result")
                if taken != mix:
                    raise ReadingFailed(f"the resets are mixed with {taken!r}, not with {mix!r}")
            self.fresh = False
        finally:
            self.game.no_code = shut or "the one write of this branch is made"
        if self.observe() != {**before, "rng": number}:
            raise ReadingFailed("the state after the random state was written is not the one before it but for it")
        return self.raw

    def resets(self):
        """What became of the generator's resets in a branch that mixes them, for its summary (resets.fault holds
        it). Reads only, and no bot is given it."""
        return resets.summary(self.read("resets"))

    def closed(self):
        """The run's record ends: nothing more is said of this game."""
        self.run_open, self.mark, self.announced, self.decision = False, None, None, None
        self.game.no_code = None

    def boost(self):
        """The coverage aid (vanilla/lua/boost.lua), applied at this instant: keeps the ship alive and
        wears enemies down so that a weak bot reaches the late sectors. NOT play; results under it say
        nothing about skill. Called by the runner, never by a bot."""
        self.game.ok("boost", **self.boost_options)
        self.fresh = False

    def final(self):
        """The run ended: the bridge writes the fight state and counters of this moment into the
        fight record (a "final" record), for the fight still open. Reads only. With no player ship
        to read it from, ReadingFailed: the run's last fight would have no end."""
        if self.game.ok("final")["result"] is not True:
            raise ReadingFailed("the fight state at the run's end could not be read (no player ship)")

    def screenshot(self, path):
        """Only meaningful when mode draw=True (or after set_mode(WATCH))."""
        self.game.screenshot(path)

    def set_mode(self, mode):
        self.mode = dict(mode)
        self.game.ok("mode", **self.mode)
