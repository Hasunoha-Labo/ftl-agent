"""Launcher for the unmodified game with the Hyperspace-free bridge (vbridge.so).
Same interface as ftlenv.game.Game; only what is started differs:
  game files  build/game: FTL.amd64, libsteam_api.so, the original ftl.dat (no mod applied)
  preload     vbridge.so alone
"""

import fcntl
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ftlenv import game as base
from ftlenv.env import FTLEnv

HERE = Path(__file__).resolve().parent
FILES = HERE / "build/game"
BRIDGE = HERE / "build/vbridge.so"
LUA = HERE / "lua"
RUNTIME = Path("/tmp/ftlenv-vanilla")


# No sound device, as on a computer without a sound card: the default device names a card that does
# not exist, so the engine's playback thread is never started. With a "null" device, which never
# blocks, that thread spun for the whole run (0.15 of a core natively, most of a core under Rosetta)
# mixing sound nobody hears.
ASOUND = "pcm.!default { type hw card 99 }\n"


# a build's own copy; no other folder here is called this (a game's is called after its run)
BASE = re.compile(r"base-\d+(-[0-9a-f]{8})?")


def _link_base(target):
    """Link this build's game files and bridge into `target`, over what it has. They are links into the
    build's own copy (a new folder per build, never written again), made here when it is missing; the
    copies of other builds are then removed, or one of 338 MB would stay for every build. A game
    reads its own links only, so a copy may go while games started from it run; the linking is done
    under the lock too, or another process's new build could remove the copy halfway through it."""
    newest = max(p.stat().st_mtime_ns for p in [*list(FILES.iterdir()), BRIDGE])
    wanted = f"{newest}-{zlib.crc32(ASOUND.encode()):08x}"  # a changed sound setting is a new folder too
    folder = RUNTIME / f"base-{wanted}"
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / ".stamp").exists():
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            for item in FILES.iterdir():
                shutil.copy2(item, folder / item.name)
            shutil.copy2(BRIDGE, folder / "vbridge.so")
            (folder / "asound.conf").write_text(ASOUND)
            (folder / ".stamp").write_text(wanted)
            for other in RUNTIME.iterdir():
                if other != folder and BASE.fullmatch(other.name):
                    shutil.rmtree(other)
        for item in folder.iterdir():
            if item.name != ".stamp":
                (target / item.name).unlink(missing_ok=True)
                os.link(item, target / item.name)


def freeze(folder):
    """Hold everything a launch reads from this checkout (the game files, the bridge, its Lua with
    the generated tables) in `folder`. Games started from it (VanillaEnv(files=folder)) are out of
    reach of a later edit or rebuild here. The game files and the bridge are links into this
    build's own copy (_link_base); the Lua is copied."""
    game = folder / "game"
    game.mkdir(parents=True)
    _link_base(game)
    shutil.copytree(LUA, folder / "lua")
    return folder


class VanillaGame(base.Game):
    def __init__(self, label, display, files=None, **options):
        super().__init__(label, display, **options)
        self.files = files  # None: this checkout's build, as it is at each launch
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir = RUNTIME / label
        shutil.rmtree(self.dir, ignore_errors=True)  # left by a game that was killed (a resume after a stop)
        self.dir.mkdir(parents=True)
        self.home = self.dir / "home"
        self.saves = self.home / ".local/share/FasterThanLight"
        self.saves.mkdir(parents=True)

    def launch(self, timeout=120, keep_saves=False):
        if self.xvfb is None:
            self.start_display()
        self.kill_game()
        self.evals = 0
        if self.files:
            for item in (self.files / "game").iterdir():
                (self.dir / item.name).unlink(missing_ok=True)
                os.link(item, self.dir / item.name)
        else:
            _link_base(self.dir)
        for item in self.saves.iterdir():
            if not keep_saves:
                item.unlink()
        (self.saves / "settings.ini").write_text("".join(f"{k}={v}\n" for k, v in self.settings.items()))
        path = self.dir / "bridge.sock"
        path.unlink(missing_ok=True)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(1)
        env = dict(
            os.environ,
            HOME=str(self.home),
            XDG_DATA_HOME=str(self.home / ".local/share"),
            DISPLAY=self.display,
            LD_LIBRARY_PATH=".",
            LD_PRELOAD="./vbridge.so",
            FTL_BRIDGE_SOCK=str(path),
            FTL_BRIDGE_LUA=str(self.files / "lua" if self.files else LUA),
            FTL_BRIDGE_MUTE="1" if self.mute else "0",
            FTL_BRIDGE_EARLY_DRAW="1" if getattr(self, "early_draw", False) else "0",
            FTL_BRIDGE_RNGTRACE=os.environ.get("FTL_BRIDGE_RNGTRACE", "0"),
            LIBGL_ALWAYS_SOFTWARE="1",
            GALLIUM_DRIVER="llvmpipe",
            LP_NUM_THREADS="1",
            vblank_mode="0",
            ALSA_CONFIG_PATH=str(self.dir / "asound.conf"),
            SDL_AUDIODRIVER="dummy",
        )
        env.pop("XDG_CONFIG_HOME", None)
        log = (self.dir / "game.log").open("a")
        self.played, self.log_from = [], log.tell()  # a process of its own: nothing played, its output from here on
        self.proc = subprocess.Popen(
            ["./FTL.amd64"], cwd=self.dir, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        self.server.settimeout(1)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.conn, _ = self.server.accept()
                break
            except TimeoutError:
                if self.proc.poll() is not None:
                    raise base.GameCrashed(
                        f"{self.label}: exited with {self.proc.returncode} before connecting{self.last_words()}"
                    ) from None
                if time.monotonic() > deadline:
                    self.kill_game()
                    raise base.GameHung(f"{self.label}: bridge did not connect{self.last_words()}") from None
        self.buffer = b""


class VanillaEnv(FTLEnv):
    """FTLEnv on the unmodified game."""

    def __init__(
        self,
        label="venv",
        display=80,
        mode=None,
        keep=False,
        settings=None,
        mute=True,
        rng_salt=0,
        reuse=0,
        difficulty=None,
        advanced=None,
        boost=None,
        files=None,
    ):
        """difficulty (0 easy, 1 normal, 2 hard) and advanced (Advanced Edition on/off) are picked in
        the hangar with the game's own buttons before each run; None leaves the game's setting alone
        (a fresh profile: easy, Advanced Edition off). boost: options of the coverage aid. files: a
        copy made by freeze() to start every game from (None: this checkout, read at each launch)."""
        super().__init__(label, display, mode=mode, keep=keep, settings=settings, mute=mute, rng_salt=rng_salt)
        self.reuse = reuse
        self.start_options = {
            key: value for key, value in (("difficulty", difficulty), ("advanced", advanced)) if value is not None
        }
        self.boost_options = dict(boost or {})
        self.game.close()
        self.game = VanillaGame(label, display, files=files, keep=keep, settings=settings, mute=mute)
        # nothing will be drawn in this mode: stub the draw sinks before the game preloads its images
        self.game.early_draw = not self.mode.get("draw", False)
