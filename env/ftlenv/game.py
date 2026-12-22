"""One FTL process under a virtual display, spoken to over a Unix socket.

Runs inside the Linux container. Lowest layer: no game knowledge here. What is started, and how,
is the launcher's (vanilla/vgame.py, VanillaGame.launch).
"""

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import sounds
from .events import FORMAT

RUNTIME = Path(os.environ.get("FTLENV_RUNTIME", "/tmp/ftlenv"))

GAME_SHA256 = "23897b7e7b538da7b5858e86aed87bd2a1e567d33d12d956761099628f557d80"
LOCKS = Path("/tmp")
HELD = {}  # lock name -> the open file whose lock holds it for this process and its forks


def _hold(key, busy):
    """Hold the lock named `key` until this process and the children it forks end, or exit at once
    with `busy`. A lock (not a file's presence) so that a dead VM leaves none."""
    if key in HELD:
        return
    file = (LOCKS / f".ftlenv-{key}").open("w")  # kept open: it holds the lock
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        sys.exit(busy)
    HELD[key] = file


def hold_display(number):
    """Hold X display `number` (see _hold): a Game wipes its folder and kills any Xvfb on its number,
    so a second command on the same number would kill the first one's games."""
    _hold(f"display-{number}", f"display :{number} is in use by another command in the container; wait for it to end")


def hold_run(name):
    """Hold the run name `name` (see _hold): two commands writing one run's folder would mix their
    records, and their games, named after the run, would share and wipe one another's folders."""
    _hold(f"run-{name}", f"run {name!r} is being written by another command in the container; wait for it to end")


# what the bridge counts beside the fight record (vbridge.cpp, bridge_events): records the bridge could not keep,
# shots from no known weapon slot or artillery system, games restored from a save
EVENT_COUNTS = ("lost", "unplaced", "restored")


class GameError(RuntimeError):
    """An interrupted game command: a process, protocol or reading fault, or a proven terminal game freeze."""


class GameCrashed(GameError):
    pass


class GameHung(GameError):
    pass


FROZE = "game froze"


def selection_froze(proof):
    """GetCrewList for ship zero excludes drones. A regular member counts for victory
    while alive and not dying, or while ready to clone, wherever it stands."""
    if not (
        isinstance(proof, dict)
        and proof.get("site") == "SelectRandomCrew.GetCrewList"
        and type(proof.get("listed")) is int
        and proof["listed"] == 0
        and isinstance(proof.get("members"), list)
    ):
        return False
    for member in proof["members"]:
        if not isinstance(member, dict):
            return False
        if not all(type(member.get(k)) is int for k in ("owner", "animation", "ship", "place", "health_bits")):
            return False
        if not all(type(member.get(k)) is bool for k in ("dead", "clone_ready", "drone")):
            return False
        if member["owner"] != 0 or member["ship"] not in (-1, 0, 1) or member["place"] < -1:
            return False
        if (member["place"] == -1) != (member["ship"] == -1):
            return False
        if not member["drone"] and (member["clone_ready"] or (not member["dead"] and member["animation"] != 3)):
            return False
    return True


def result_name(summary):
    """Outcome for the counts, with a loss to the game's freeze listed separately."""
    return FROZE if summary["outcome"] == "defeat" and summary.get("loss_reason") == FROZE else summary["outcome"]


class GameFrozen(GameError):
    """A terminal loss when playing a decision. During reset or reading the ending this is an environment fault."""

    def __init__(self, proof, resets=None):
        super().__init__(FROZE)
        self.proof, self.resets = proof, resets
        self.turn = None


class LaunchFailed(GameError):
    """The game process did not come up at all: its display, the process itself, or the bridge's
    connection (VanillaGame.launch up to accept). Nothing of the run has happened, so this alone may
    give a seed back to a census's queue (census.py, dead_start). Everything after the connection is
    the run's own environment fault."""


class FreedDoorHeld(GameError):
    """A ship was about to be cleaned up, its doors freed, while crew members the game loops again still held one as
    the door they last passed: from there on the game itself reads and writes freed memory, and what follows is not
    the same on every process (vbridge.cpp, "a door that outlives its ship"). The bridge ended the process before
    anything was freed. An environment fault of the run: the game's own defect, never a result."""

    def __init__(self, label, proof):
        held = proof.get("members") if isinstance(proof, dict) else None
        if not (isinstance(held, list) and held and all(isinstance(one, dict) for one in held)):
            raise GameError(f"{label}: a reply says a freed door is held, with no whole evidence: {proof!r:.300}")
        said = "; ".join(
            f"member {one.get('member')} of ship {one.get('owner')}, on ship {one.get('on')}, "
            f"{'dead' if one.get('dead') else 'not dead'}: door {one.get('door')} "
            f"(rooms {one.get('room')} and {one.get('other_room')})"
            for one in held
        )
        super().__init__(
            f"{label}: ship {proof.get('ship')} is cleaned up in loop {proof.get('loop')} (at {proof.get('site')}) "
            f"while {len(held)} crew the game loops again hold a door of it: {said}"
        )
        self.proof = proof


class CommandFailed(GameError):
    """The bridge answered a command with an error: an assertion, a failed reading or a defect
    inside the game's process. A refusal is never an error there (it is decided before anything is
    sent, ftlenv/frame.py), so this is always an environment fault."""


# the systems as the game's hotkey table names them (SystemBox::KeyDown), in the order of their keys
UN_SYSTEMS = (
    *("shields", "engines", "oxygen", "weapons", "drones", "medbay", "teleporter", "cloaking", "artillery"),
    *("mind", "hacking"),
)


# What a process that is gone left behind, in the failure itself (Game.last_words): the text every one of them begins
# with (a reader that wants the failure's own line alone cuts here), the files of the game's folder read for it (the
# launcher's: what the process wrote to its output, where the bridge writes the calls a death came under, vbridge.cpp
# say_deaths; and the game's own log), and how much of each end is kept.
LAST_WORDS = "\nthis process had played "
LOGS = ("game.log", "FTL.log")
LOG_LINES, LOG_CHARACTERS = 60, 6000


def own_line(detail):
    """A failure's own words, without what a process that is gone left behind (for a line on the screen)."""
    return str(detail).split(LAST_WORDS)[0]


def log_end(path, start=0):
    """The end of a log from `start` on, as lines to say: at most LOG_LINES lines and LOG_CHARACTERS characters. A
    log that cannot be read is said as that, with the reason; one with nothing in it as empty."""
    try:
        with path.open("rb") as file:
            file.seek(start)
            text = file.read().decode(errors="replace")
    except OSError as error:
        return f"{path.name} could not be read ({type(error).__name__}: {error})"
    lines = text.splitlines()
    if not lines:
        return f"{path.name} holds nothing of this process"
    kept = lines[-LOG_LINES:]
    while len(kept) > 1 and sum(len(line) + 1 for line in kept) > LOG_CHARACTERS:
        kept = kept[1:]
    kept[0] = kept[0][-LOG_CHARACTERS:]
    return "\n".join(
        [f"{path.name} ended (its last {len(kept)} of {len(lines)} lines):", *(f"  {line}" for line in kept)]
    )


class Game:
    evals = 0  # the chunks of Lua this process was given (op eval): what can write to the game
    no_code = None  # why the game may be given no code now (FTLEnv.opened); None: it may
    played = ()  # the seeds this process was given, the one it is playing last (FTLEnv.reset)
    # what the watch of a ship's clean-up counted (vbridge.cpp, "a door that outlives its ship"), since FTLEnv.reset
    # set them: members the game loops again that held a door of the ship (the run ends there: FreedDoorHeld), and
    # members in no list that held one (every reply carries their number since the reply before; None: none came)
    doors_held, doors_left = 0, None
    log_from = 0  # where this process's part of the output file begins (the launcher's: a later launch appends)

    def __init__(self, label, display, *, settings=None, keep=False, mute=True):
        hold_display(display)
        self.mute = mute
        self.label, self.display = label, f":{display}"
        self.dir = RUNTIME / label
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)
        self.home = self.dir / "home"
        self.saves = self.home / ".local/share/FasterThanLight"
        self.saves.mkdir(parents=True)
        self.settings = {
            "language": "en",
            "framelimit": 1,
            "vsync": 0,
            "difficulty": 0,
            "dialog_keys": 1,
            "fullscreen": 0,
            "sound": 0,
            "music": 0,
            # The game binds no key to take power off a system (its un_<system> entries are 0);
            # SystemBox::KeyDown takes a bar off with that key when one is bound. The keypad's keys
            # (SDL 1.2 numbering, as the game's own table uses), which nothing else binds.
            **{f"un_{name}": 256 + n for n, name in enumerate(UN_SYSTEMS)},
            # The crew screen's key (the game binds none by default): the next keypad key (SDL 1.2's
            # keypad divide).
            "ship_crew": 256 + len(UN_SYSTEMS),
        }
        self.settings.update(settings or {})
        self.keep = keep
        self.seq = 0
        # the fight record as the replies brought it (ftlenv/events.py): (base64 block, and the
        # counts of EVENT_COUNTS), taken by FTLEnv.take_events
        self.events = []
        # the sounds as the replies brought them (ftlenv/sounds.py): (text, lost, the loops playing, loops of the
        # application without a picture, the music), taken by FTLEnv.listen
        self.sounds = []
        self.proc = self.xvfb = self.conn = self.server = None
        self.buffer = b""

    # ---- lifecycle ----
    def start_display(self):
        # A display number belongs to one Game. A lock file left by an unclean shutdown (the
        # container or its VM was killed) would make Xvfb refuse to start, so clear it first.
        number = self.display.lstrip(":")
        subprocess.run(
            ["pkill", "-f", f"Xvfb {self.display} "],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for stale in (Path(f"/tmp/.X{number}-lock"), Path(f"/tmp/.X11-unix/X{number}")):
            with contextlib.suppress(FileNotFoundError):
                stale.unlink()
        log = (self.dir / "xvfb.log").open("w")
        self.xvfb = subprocess.Popen(
            ["Xvfb", self.display, "-screen", "0", "1280x720x24", "-nolisten", "tcp"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 10
        while subprocess.run(
            ["xdpyinfo", "-display", self.display],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode:
            if time.monotonic() > deadline:
                self.xvfb.kill()
                self.xvfb = None  # so that the next launch tries again
                raise GameError("Xvfb did not start")
            time.sleep(0.05)

    def kill_game(self):
        if self.conn:
            self.conn.close()
            self.conn = None
        if self.server:
            self.server.close()
            self.server = None
        if self.proc:
            if self.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            self.proc = None

    def close(self):
        self.kill_game()
        if self.xvfb:
            self.xvfb.terminate()
            try:
                self.xvfb.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.xvfb.kill()
            self.xvfb = None
        if not self.keep:
            shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    # ---- protocol ----
    def call(self, op, *, timeout=30, **args):
        """Send one command, return its reply packet. Raises GameError if the process is lost."""
        if not self.conn:
            raise GameError(f"{self.label}: not running")
        if op == "eval" and self.no_code:
            raise GameError(f"{self.label}: no code is given to the game: {self.no_code}")
        self.seq += 1
        self.evals += op == "eval"
        try:
            self.conn.sendall(json.dumps({"seq": self.seq, "op": op, **args}).encode() + b"\n")
        except OSError as error:
            raise self._lost(f"send failed: {error}") from error
        deadline = time.monotonic() + timeout
        while True:
            end = self.buffer.find(b"\n")
            if end >= 0:
                line, self.buffer = self.buffer[:end], self.buffer[end + 1 :]
                try:
                    packet = json.loads(line)
                except ValueError as error:  # a broken reply is a broken protocol, never a refused action
                    self.kill_game()
                    raise GameError(f"{self.label}: unreadable reply to {op}: {error}") from error
                if not isinstance(packet, dict):
                    self.kill_game()
                    raise GameError(f"{self.label}: reply to {op} is not an object: {line[:80]!r}")
                if isinstance(packet.get("fatal"), str):
                    self.kill_game()
                    raise CommandFailed(f"{op}: {packet['fatal']}")
                # the fight record, in every reply (empty or not), kept beside the state, never in it
                block = (packet.pop("events", None), *(packet.pop(f"events_{n}", None) for n in EVENT_COUNTS))
                bridge_format = packet.pop("events_format", None)
                if not isinstance(block[0], str) or not all(type(count) is int and count >= 0 for count in block[1:]):
                    self.kill_game()
                    raise GameError(f"{self.label}: reply to {op} carries no whole fight record: {block!r:.200}")
                if bridge_format != FORMAT:
                    self.kill_game()
                    raise GameError(
                        f"{self.label}: the bridge writes record format {bridge_format}, this side reads {FORMAT}"
                    )
                # and the sounds, in every reply too
                heard = tuple(
                    packet.pop(f"sounds{part}", None) for part in ("", "_lost", "_playing", "_undrawn", "_music")
                )
                sounds_format = packet.pop("sounds_format", None)
                if not all(isinstance(heard[i], str) for i in (0, 2, 4)) or not all(
                    type(heard[i]) is int and heard[i] >= 0 for i in (1, 3)
                ):
                    self.kill_game()
                    raise GameError(f"{self.label}: reply to {op} carries no whole record of sounds: {heard!r:.200}")
                if sounds_format != sounds.FORMAT:
                    self.kill_game()
                    raise GameError(
                        f"{self.label}: the bridge writes sounds in format {sounds_format}, "
                        f"this side reads {sounds.FORMAT}"
                    )
                left = packet.pop("doors_left", None)
                if type(left) is not int or left < 0:
                    self.kill_game()
                    raise GameError(f"{self.label}: reply to {op} does not count the doors left behind: {left!r:.80}")
                self.doors_left = (self.doors_left or 0) + left
                if block[0] or any(block[1:]):
                    self.events.append(block)
                self.sounds.append(heard)  # (one that sounded nothing says what plays, too)
                if "door" in packet:  # the bridge has ended the process (it says so whatever it was asked)
                    self.kill_game()
                    fault = FreedDoorHeld(self.label, packet["door"])
                    self.doors_held = len(fault.proof["members"])
                    raise fault
                if packet.get("seq") == self.seq:
                    if type(packet.get("ok")) is not bool:
                        self.kill_game()
                        raise GameError(f"{self.label}: reply to {op} does not say whether it was done: {line[:80]!r}")
                    return packet
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                state = "exited" if self.proc.poll() is not None else "alive"
                self.kill_game()
                raise GameHung(f"{self.label}: no reply to {op} within {timeout}s (process {state}){self.last_words()}")
            self.conn.settimeout(min(remaining, 1.0))
            try:
                chunk = self.conn.recv(1 << 20)
            except TimeoutError:
                if self.proc.poll() is not None:
                    raise self._lost("process exited") from None
                continue
            except OSError as error:
                raise self._lost(f"recv failed: {error}") from error
            if not chunk:
                raise self._lost("connection closed")
            self.buffer += chunk

    def _lost(self, why):
        code = None
        if self.proc:
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = self.proc.wait(timeout=3)
        self.kill_game()
        return GameCrashed(f"{self.label}: {why} (exit code {code}){self.last_words()}")

    def last_words(self):
        """What a process that ended or was ended leaves to say why, for the failure of its run: the seeds it had
        played, and the ends of what it wrote (LOGS). Read when the failure is made: the folder goes with the Game
        (close). Never empty, and never a reason of its own: what cannot be read is said as that."""
        *before, now = [str(seed) for seed in self.played] or [None]
        seeds = (
            "no seed"
            if now is None
            else f"seed {now} alone"
            if not before
            else f"seed {now} after {len(before)} others in this process: {', '.join(before)}"
        )
        folder = getattr(self, "dir", None)
        if folder is None:
            return f"{LAST_WORDS}{seeds}\nno folder of the game is known, so nothing of its output"
        ends = [log_end(folder / name, self.log_from if name == LOGS[0] else 0) for name in LOGS]
        return "\n".join([f"{LAST_WORDS}{seeds}", *ends])

    def ok(self, op, **args):
        """call() that raises on a command-level error and returns the packet."""
        packet = self.call(op, **args)
        if "freeze" in packet:
            self.kill_game()
            if packet["ok"] or packet.get("error") != FROZE or not selection_froze(packet["freeze"]):
                raise CommandFailed(f"{op}: invalid game freeze evidence")
            raise GameFrozen(packet["freeze"], packet.get("resets"))
        if not packet["ok"]:
            raise CommandFailed(f"{op}: {packet.get('error', 'failed, with no word on why')}")
        return packet

    def screenshot(self, path):
        subprocess.run(["import", "-display", self.display, "-window", "root", str(path)], check=True)
