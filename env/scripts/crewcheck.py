"""Checks of the crew order on the running game, beyond what a recorded run shows. Inside the
container, one instance a display:

    python3 /env/scripts/crewcheck.py NAME --seeds 101-110 [--difficulty hard] [--advanced on]
        [--display 79]

It plays the crew test driver (ftlenv/bots/crew_driver.py) through runner.play, as census does, and
writes the same records to env/runs/NAME, plus checks/SEED.jsonl.gz: one line per crew order with
what was asked, the situation as the bot saw it (the room's slots and our crew standing there, a
fight, a window), and the answer, sorted into
  taken      the click changed the destination marks shown on the member's ship;
  refused    the environment refused before any input: the whole state read again right after
             (counters that move by design aside) must equal the state read just before, with no
             application loop run and the same save file;
  declined   the destination marks stayed equal across the click and its parked picture;
  fault      anything else (the run ends there).
Looking seeds only. Not a census and not a result: nothing here is a measurement of play.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
import operationcheck
from census import fingerprint, machine
from ftlenv import env as E
from ftlenv import frame
from ftlenv.bots.crew_driver import CrewDriver, slots
from ftlenv.frame import ActionError
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import CREW_LISTS, at, destinations, handles, mask
from upgradecheck import DIFFICULTY
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"


def crew_marks(before, after, mine):
    """CrewControl::KeyDown selects just the named member before CrewControl::RButton (0x50c430).
    The point can fade a system box's keyPressed (SystemBox::MouseMove 0x57d737-0x57d7b7).
    The declined right click itself leaves the order alone (MoveToRoom 0x4855e0)."""
    if mine and after["input"]["selected_crew"] == [mine]:
        yield ".input.selected_crew"
        yield ".input.selected_crew[0].id"
        yield ".input.selected_crew[0].ship"
    for i, (was, now) in enumerate(
        zip(before["player"]["power_marks"]["boxes"], after["player"]["power_marks"]["boxes"], strict=False)
    ):
        if now["system"] == was["system"] and 0 <= now["key_pressed"] < was["key_pressed"]:
            yield f".player.power_marks.boxes[{i}].key_pressed"


class Checked(VanillaEnv):
    """VanillaEnv whose crew orders are watched (see the module text)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checks = []

    def do(self, action, shown=None, evidence=None):
        frame.make(action)  # the environment's own entry check first: what is no request asks the game nothing
        if action["type"] != "move":
            return super().do(action, shown, evidence)
        if shown is None:
            shown = handles(self.current(), self.aside)
        named = shown.thing("crew", action["crew"])  # the member the bot's handle stood for
        if named is None:
            return super().do(action, shown, evidence)  # a handle that was not given: the frame's own answer
        room = action["room"]
        before = operationcheck.state(self)
        seen = mask(before)
        # where it is now, as the frame will find it
        now, _ = handles(before, self.aside).found("crew", action["crew"], named, shown.things("crew"))
        member = now and at(before, now.row)
        side = {0: "player", 1: "enemy"}.get(member["on_ship"]) if member else None
        aboard = before.get(side) or {}
        target = aboard["rooms"][room] if 0 <= room < len(aboard.get("rooms", ())) else None
        ours = [c for c in seen["player"]["crew"] if member and c["ship"] == member["on_ship"]]
        enemy = before.get("enemy")
        check = {
            "frame": self.frames,
            "crew": member and member["id"],
            "operation": "move",
            "from": member and member["room"],
            "room": room,
            "slots": slots(target) if target else None,
            "standing": sum(c["room"] == room for c in ours),
            "fight": bool(enemy and enemy["hostile"] and not enemy["destroyed"]),
            "windows": before["windows"],
            "event": bool(before.get("event")),
            "unlike": [],
            "can_move": (seen["can"] or {}).get("move" if side == "player" else "move_aboard"),
        }
        open_to_move = all(before["input"][route] == "ship" for route in ("keys", "clicks", "rclicks"))
        open_to_move = open_to_move and aboard.get("drawn") == "interior"
        if side and check["can_move"] is not open_to_move:
            check["unlike"].append("move situation disagrees with input routes")
        saved = operationcheck.save_file(self.game)
        mine = {"ship": CREW_LISTS.index(now.row.rows), "id": now.row.place} if now else None
        slot_before = self.read("crew_slot", **mine) if mine else None
        self.checks.append(check)
        if evidence is None:
            evidence = {}
        try:
            check["result"] = super().do(action, shown, evidence)
            check["outcome"] = "taken"
            target_slot = {"room": room, "ship": member["on_ship"]}
            after_marks = mask(operationcheck.state(self))[side]["destinations"]
            if (
                not open_to_move
                or check["result"] is not True
                or self.read("crew_slot", **mine) != target_slot
                or after_marks == destinations(evidence["order_picture"]["before"])
            ):
                check["unlike"].append("crew answer or destination disagrees")
            return check["result"]
        except frame.NotShown:
            self.checks.pop()  # a handle outside this observation, recorded by runner.play
            raise
        except ActionError as error:
            after = operationcheck.state(self)
            declined = error.turned is not None
            check["outcome"] = "declined" if declined else "refused"
            check["reason"] = error.reason
            if error.reason in ("order", "situation", "no_key") and open_to_move == (error.reason == "situation"):
                check["unlike"].append("move answer disagrees with input routes")
            paused = (2 if member["on_ship"] == 0 else 3) if declined and member else 0
            marks = list(crew_marks(before, after, mine)) if declined else []
            if declined and mine:
                click = evidence["order_picture"]["before"]
                marks.extend(
                    frame.changes(before[side]["destinations"], click["destinations"], f".{side}.destinations")
                )
                if mask(after)[side]["destinations"] != destinations(click):
                    check["unlike"].append("declined order changed the parked marks")
                if self.read("crew_slot", **mine) not in (slot_before, {"room": room, "ship": member["on_ship"]}):
                    check["unlike"].append("crew slot changed to another room")
                if after["input"]["selected_crew"] != [mine]:
                    check["unlike"].append("the crew key did not leave the named member selected")
            operationcheck.refused(check, error, before, after, saved, self.game, marks=marks, paused=paused)
            raise
        except Exception as error:
            check["outcome"] = "fault"
            check["fault"] = f"{type(error).__name__}: {str(error)[:300]}"
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="101-101")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--display", type=int, default=79)
    parser.add_argument("--max-decisions", type=int, default=20000)
    operationcheck.criterion(parser, question="Does each crew request agree with the game?", decides="disagreements")
    args = parser.parse_args()
    numbers = operationcheck.looking(args)
    if "/" in args.name:
        sys.exit("crewcheck: a run name is one plain folder")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"crewcheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)  # beside the trajectories, out of the tools' *.jsonl.gz
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
        "machine": machine(),
    }
    conditions = {
        "tool": "crewcheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "bot": CrewDriver.name,
        **{key: value for key, value in vars(args).items() if key != "name"},
    }
    record = {"name": args.name, "conditions": conditions, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {}
    if args.difficulty:
        start["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced:
        start["advanced"] = args.advanced == "on"
    environment = Checked(args.name, args.display, mode=E.FAST, **start)
    operationcheck.run(
        environment,
        CrewDriver,
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=operationcheck.twice if args.twice else None,
    )


if __name__ == "__main__":
    main()
