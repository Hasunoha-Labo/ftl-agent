"""Checks of the upgrade action on the running game, beyond what a recorded run shows. Inside the
container, one instance at a time (it holds its display like any other command):

    python3 /env/scripts/upgradecheck.py NAME --seeds 801-804 [--difficulty hard] [--advanced on]
        [--scrap N] [--inject STAGE] [--plan reactor]

It plays the upgrade test driver (ftlenv/bots/upgrade_driver.py, v3: a request first in every
decision) through runner.play, as census does, and writes the same records to env/runs/NAME, plus
checks/SEED.jsonl.gz: one line per upgrade request with what was asked, the answer, and
  - for a refusal, whether the game was left exactly as it was: the whole state read again right
    after (counters that move by design aside) equal to the state read just before, the loop
    counter unmoved (no application loop ran), and the game's own save file (continue.sav)
    byte for byte the same;
  - the game's own reading of the ship button's conditions (lua/readings.lua, upgrade_gate) next to
    the flag the bot was given, at every request, whatever the observation says;
  - for a purchase, the new level and the scrap paid at the price shown. Upgrades::Close (0x5897c0)
    applies the pending level. Neither purchase has a declined input or any permitted decline marks.
Looking seeds only. Not a census and not a result: nothing here is a measurement of play.

Test fixtures, never used for results (listed in vbridge.cpp):
  --scrap N    writes the player's scrap (ShipManager::currentScrap) to N once, right after the start,
               so that a run can buy up to the limits (the reactor's 25 bars cost about 490 scrap).
  --plan reactor  the driver buys reactor bars first, then every system to its limit.
  --inject STAGE  makes one reading fail in the first purchase that gets past the checks, at STAGE:
               screen-open (the screen read after the ship screens' key), screen-box (after the
               system's box is pressed): the script of the purchase (ftlenv/frame.py) is given a
               reading there that the game cannot show, so the game itself stops at that step, with
               the screens as they stand; state-accept (the whole state after ACCEPT, the Escape
               that closes the screen and applies the level, carries a collector error: the scrap is
               gone by then), garbled-accept (the reply after ACCEPT is not JSON). The run must end
               there as an environment fault.
"""

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
import operationcheck
from census import fingerprint, machine
from ftlenv import env as E
from ftlenv import frame
from ftlenv.bots import upgrade_driver
from ftlenv.frame import ActionError
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import mask
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"
SKIP = {"tick", "last_arrival", "wall", "rng_trace", "rng"}
DIFFICULTY = {"easy": 0, "normal": 1, "hard": 2}
STAGES = ("screen-open", "screen-box", "state-accept", "garbled-accept")
# what fails: (which, its number within the purchase's script); upgrade_screen is read three times
# in a purchase (after the ship screens' key, right after the box is pressed, once more before
# ACCEPT), the whole state comes once, with the answer
WHERE = {
    "screen-open": ("upgrade_screen", 1),
    "screen-box": ("upgrade_screen", 2),
    "state-accept": ("state", 1),
    "garbled-accept": ("state", 1),
}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in SKIP}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for key in sorted(set(a) | set(b)) for d in differences(a.get(key), b.get(key), f"{path}.{key}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def offer(raw, system):
    if system is None:
        entry = raw["player"]["reactor"]
        return entry["installed"], entry.get("upgrade_cost")
    entry = next(s for s in raw["player"]["systems"] if s["id"] == system)
    return entry["capacity"], entry.get("upgrade_cost")


class Checked(VanillaEnv):
    """VanillaEnv whose upgrade requests are watched (see the module text). What it writes into the game
    or its replies is its `fixture`, which its runs say of themselves (runner.play)."""

    def __init__(self, *args, inject=None, scrap=None, **kwargs):
        super().__init__(*args, **kwargs)
        written = {"scrap": scrap, "inject": inject}  # inject: a stage
        self.fixture = {name: value for name, value in written.items() if value is not None} or None
        self.inject, self.checks = None, []

    def reset(self, seed):
        raw = super().reset(seed)
        written = self.fixture or {}
        self.inject = written.get("inject")
        if "scrap" in written:  # once
            self.write("scrap", f"local G=_G.Game; G.player(G.app().world).currentScrap = {written['scrap']}")
            raw = self.observe()
        return raw

    def do(self, action, shown=None, evidence=None):
        frame.make(action)  # the environment's own entry check first: what is no request asks the game nothing
        if action["type"] not in ("upgrade", "upgrade_reactor"):
            return super().do(action, shown, evidence)
        system = action["system"] if action["type"] == "upgrade" else None
        before = operationcheck.state(self)
        allowed = mask(before)["upgrades_allowed"]
        gate = self.read("upgrade_gate")
        game_blocks = bool(gate["focus_open"] or gate["leave_crew"] or gate["write_error"] or gate["jumping"])
        game_blocks = game_blocks or not gate["active"]
        check = {
            "frame": self.frames,
            "asked": "reactor" if system is None else system,
            "operation": action["type"],
            "allowed": allowed,
            "unlike": [] if allowed is (not game_blocks) else ["ship button disagrees with game"],
            "game_allows": not game_blocks,
            "gate": gate,
            "scrap": before["player"]["scrap"],
            "windows": before["windows"],
            "map_open": before["map"]["open"] or before["map"]["choosing_sector"],
            "jumping": before["jumping"],
            "hazards": {k: v for k, v in before["space"].items() if k not in ("projectiles", "drones")},
            "enemy": bool(before.get("enemy") and before["enemy"]["hostile"] and not before["enemy"]["destroyed"]),
        }
        saved = operationcheck.save_file(self.game)
        self.checks.append(check)
        try:
            with self.injected():
                check["result"] = super().do(action, shown, evidence)
        except frame.NotShown:
            self.checks.pop()  # a handle outside this observation, recorded by runner.play
            raise
        except ActionError as error:
            after = operationcheck.state(self)
            operationcheck.refused(check, error, before, after, saved, self.game)
            if error.reason in ("situation", "scrap", "limit") and game_blocks != (error.reason == "situation"):
                check["unlike"].append("purchase refusal disagrees with ship button")
            check["save_existed"] = saved is not None  # else "unchanged" says only that none was written
            raise
        except Exception as error:
            check["fault"] = f"{type(error).__name__}: {error}"  # nothing more is asked of the game after it
            raise
        after = operationcheck.state(self)
        check["scrap_after"] = after["player"]["scrap"]

        level, price = offer(before, system)
        bought, _ = offer(after, system)
        if (
            game_blocks
            or price is None
            or bought != level + 1
            or check["scrap"] - check["scrap_after"] != price
            or check["result"] != {"level": bought, "paid": price}
        ):
            check["unlike"].append("purchased level, scrap paid or answer disagrees")
        return check["result"]

    def injected(self):
        env = self

        class Context:
            def __enter__(self):
                if env.inject is None:
                    return self
                real = env.game.ok
                kind, number = WHERE[env.inject]

                def ok(op, **args):
                    # the purchase's script: the one that presses the ship screens' key
                    if op != "run" or not any(step.get("hotkey") == "ship_info" for step in args["steps"]):
                        return real(op, **args)
                    env.inject = None
                    if kind == "upgrade_screen":  # a reading the game cannot show: its script stops there
                        reads = [s for s in args["steps"] if s["do"] == "read" and s["name"] == "upgrade_screen"]
                        reads[number - 1]["want"] = {"open": f"injected ({env.inject_name})"}
                        return real(op, **args)
                    if env.inject_name == "garbled-accept":
                        env.game.buffer = b'{"seq": "injected garbled reply\n' + env.game.buffer
                        return real(op, **args)
                    packet = real(op, **args)
                    packet["obs"]["errors"] = [f"injected ({env.inject_name})"]
                    return packet

                env.inject_name = env.inject
                env.game.ok = ok
                self.real = real
                return self

            def __exit__(self, *_exc):
                if hasattr(self, "real"):
                    env.game.ok = self.real

        return Context()


class ReactorFirst(upgrade_driver.UpgradeDriverV3):
    """--plan reactor: while the ship button can be pressed and the scrap reaches a price, stay and buy,
    one a decision: reactor bars to the limit first, then each system to its limit. Then, once, ask
    for one more of each (refused: the limit where it is reached). Then play on as the driver."""

    name = "upgrade-driver-v3-reactor"

    def __init__(self):
        super().__init__()
        self.last_round = None  # what is still to be asked once at the end

    @staticmethod
    def affordable(obs):
        player = obs["player"]
        items = [(upgrade_driver.REACTOR, player["reactor"]["upgrade_cost"])]
        items += [(s["id"], s["upgrade_cost"]) for s in player["systems"]]
        return [what for what, price in items if price is not None and price <= player["scrap"]]

    def decide(self, obs):
        if obs["upgrades_allowed"]:
            buy = self.affordable(obs)
            if buy:
                return [upgrade_driver.request(buy[0])], 1
            if self.last_round is None:
                self.last_round = [upgrade_driver.REACTOR] + [s["id"] for s in obs["player"]["systems"]]
            if self.last_round:
                return [upgrade_driver.request(self.last_round.pop(0))], 1
        return super().decide(obs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="801-801")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--scrap", type=int)
    parser.add_argument("--inject", choices=STAGES)
    parser.add_argument("--plan", choices=("driver", "reactor"), default="driver")
    parser.add_argument("--display", type=int, default=78)
    parser.add_argument("--max-decisions", type=int, default=20000)
    operationcheck.criterion(parser, question="Does each upgrade request agree with the game?", decides="disagreements")
    args = parser.parse_args()
    numbers = operationcheck.looking(args)
    if not args.name.startswith("u2-") or "/" in args.name:
        sys.exit("upgradecheck: a run name of its own, starting with u2-")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"upgradecheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)  # beside the trajectories, out of the tools' *.jsonl.gz
    # what just runs reads from a census (a manifest), with the tool's own conditions
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
        "machine": machine(),
    }
    bot = ReactorFirst if args.plan == "reactor" else upgrade_driver.UpgradeDriverV3
    conditions = {
        "tool": "upgradecheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "bot": bot.name,
        **{key: value for key, value in vars(args).items() if key != "name"},
    }
    record = {"name": args.name, "conditions": conditions, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {}
    if args.difficulty:
        start["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced:
        start["advanced"] = args.advanced == "on"
    environment = Checked(args.name, args.display, mode=E.FAST, inject=args.inject, scrap=args.scrap, **start)
    operationcheck.run(
        environment,
        bot,
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=partial(operationcheck.twice, fixture=environment.fixture) if args.twice else None,
    )


if __name__ == "__main__":
    main()
