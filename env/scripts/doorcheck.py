"""Checks of the door actions on the running game, beyond what a recorded run shows. Inside the
container, one instance at a time (it holds its display like any other command):

    python3 /env/scripts/doorcheck.py NAME --seeds 713-724 [--difficulty hard] [--advanced on] [--twice] [--bot NAME]

It plays a door test driver (ftlenv/bots/door_driver.py) through runner.play, as census does, and
writes the same records to env/runs/NAME, plus checks/SEED.jsonl.gz: one line per door request with
what was asked, `can` for it as the bot was given it at the decision and as it is just before the
request, the answer, the situation (windows, star map, jumping, enemy, intruder alert, the doors
system on the bar, selected crew, the rooms on fire, what is seen of each door and the frame the game
draws of it) and
  - for a refusal and for a request not shown, whether the game was left exactly as it was: the whole
    state read again right after (counters that move by design aside) equal to the state read just
    before, the random generator and the loop counter unmoved (no application loop ran), and the game's own save file
    byte for byte the same;
  - for a request done, the door flags read from the game again, and how many loops ran.
With --twice every seed is played again (again/SEED.jsonl.gz, its checks checks/SEED-again.jsonl.gz)
and held to the first play with
the gate's own comparison (scripts/gate.py). Looking seeds only. Not a census and not a result:
nothing here is a measurement of play. The all-doors hotkeys have no watched input and cannot decline
(DoorBox::KeyDown 0x578380, ShipManager::ManipulateAllDoors 0x4b8d30).
A single-door click that leaves its setting alone can decline; decline_marks describes its preparation.
The breaches the script counts (`violations`) are fixed
before any run: see VIOLATIONS.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
import operationcheck
from census import fingerprint
from ftlenv import env as E
from ftlenv import frame
from ftlenv.bots.door_driver import DoorAsker, DoorDriver, DoorPoker, DoorSetter
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import mask
from operationcheck import twice
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"
DIFFICULTY = {"easy": 0, "normal": 1, "hard": 2}
DOORS = 8
SIDES = ("doors", "airlocks")
SIDE_OF = {"door": "doors", "airlock": "airlocks"}  # a request for one door -> the list it names it in
NOT_SHOWN = "not shown"
PICTURES = ("closed", "between", "between", "between", "open")  # of the five frames of a door's animation
VIOLATIONS = (
    "a request done whose door flags read again differ from what the game's rule makes of it, or whose answer "
    "differs from what is seen of the doors before any input and then (the settings, as far as they are given, by "
    "the flags; the pictures by the frames read, none where the interior is not drawn)",
    "a refusal after which the state differs (counters aside), a loop ran, or the save file changed",
    "can true and the answer a refusal for the situation",
    "can false or unknown and the request done",
    "can at the decision other than can at its first request, no loop between",
    "a request done that ran other loops than planned (all doors 0, one door already set 0, otherwise 1, "
    "with crew selected 2), or did not put down exactly the crew that were selected for a door's click",
    "a request with the ship jumping or the star map open and the answer neither the refusal for the situation nor "
    "not shown",
    "a request while the star map waits and the answer not the refusal for the situation",
    "a request, whatever its end, before whose input a door was given otherwise than as it is: a picture other than "
    "that of the frame read (none where the interior is not drawn, or a window or the star map is over it), or a "
    "setting that is not the flag, or of a hacked door, or with no click on a door to be had",
    "a click declined although the setting requested stands",
)


def situation(raw):
    player = raw["player"]
    doors = next((s for s in player["systems"] if s["id"] == DOORS), None)
    enemy = raw.get("enemy")
    return {
        "windows": raw["windows"],
        "map_open": bool(raw["map"].get("open") or raw["map"].get("choosing_sector")),
        "map_waiting": bool(raw["map"].get("waiting")),
        "jumping": raw["jumping"],
        "destroyed": player["destroyed"],
        "enemy": bool(enemy and enemy["hostile"] and not enemy["destroyed"]),
        "intruders": player["intruders"],
        "doors_system": doors and {k: doors[k] for k in ("power", "health", "functioning", "ion_locks", "hack")},
        "selected_crew": len(raw["input"]["selected_crew"]),
        "burning": [(r["id"], r.get("fires"), r.get("oxygen")) for r in player["rooms"] if r.get("fires")],
        "buttons": raw.get("door_buttons"),
    }


def door_flags(raw):
    """Door::bOpen of each, as the game holds it."""
    return {side: [door["open"] for door in raw["player"][side]] for side in SIDES}


def pictures(raw):
    """The picture of each door by the frame read of it, written apart from visible.drawn_door; none
    unless the last drawing included the floor."""
    player, bare = raw["player"], raw["player"]["drawn"] != "interior"
    return {
        side: [PICTURES[door["frame"]] if door["frames"] == 5 and not bare else None for door in player[side]]
        for side in SIDES
    }


def seen_doors(seen):
    return {
        side: rows and [{"setting": door["setting"], "drawn": door["drawn"]} for door in rows]
        for side, rows in ((side, seen["player"][side]) for side in SIDES)
    }


class Checked(VanillaEnv):
    """VanillaEnv whose door actions are watched (see the module text)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checks = []
        self.decided = {}

    def run(self, steps, sections=None, held=()):
        packet = super().run(steps, sections, held)
        result = packet.get("result")
        if isinstance(result, dict) and "declined" in result:
            self.before_click = result["declined"]["before"]
        return packet

    def do(self, action, shown=None, evidence=None):
        frame.make(action)  # the environment's own entry check first: what is no request asks the game nothing
        kind = action["type"]
        if kind not in SIDE_OF and kind != "all_doors":
            return super().do(action, shown, evidence)
        self.before_click = None
        before = operationcheck.state(self)
        asked = {name: value for name, value in action.items() if name != "type"}
        name = "door" if kind in SIDE_OF else "open_all" if asked["open"] else "close_all"
        seen = mask(before)
        can = (seen["can"] or {}).get(name)
        check = {"frame": self.frames, "kind": kind, "operation": kind, "asked": asked, "can": can}
        check.update(situation(before))
        check["flags_before"] = door_flags(before)
        player = before["player"]
        check["input"] = {k: before["input"][k] for k in ("clicks", "armed")}
        check["hacked_before"] = {side: [door["hacked"] for door in player[side]] for side in SIDES}
        check["seen_before"], check["pictures_before"] = seen_doors(seen), pictures(before)
        check["held_open"] = {side: [door["fake_open"] for door in player[side]] for side in SIDES}
        if self.decided.get("tick") == before["tick"]:
            check["can_decided"] = (self.decided["can"] or {}).get(name)
        saved = operationcheck.save_file(self.game)
        self.checks.append(check)
        try:
            check["result"] = super().do(action, shown, evidence)
        except (frame.ActionError, frame.NotShown) as error:
            after = operationcheck.state(self)
            if isinstance(error, frame.NotShown):
                check["not_shown"] = True
                error_for_check = frame.ActionError(str(error), reason=NOT_SHOWN)
            else:
                error_for_check = error
            declined = error_for_check.turned is not None
            if declined:
                check["flags_after"] = door_flags(after)
            marks = decline_marks(before, after, self.before_click) if declined and kind in SIDE_OF else ()
            paused = 1 + bool(check["selected_crew"]) if declined and kind in SIDE_OF else 0
            operationcheck.refused(check, error_for_check, before, after, saved, self.game, marks=marks, paused=paused)
            check["save_existed"] = saved is not None
            judge_door(check)
            raise
        except Exception as error:
            check["fault"] = f"{type(error).__name__}: {error}"
            raise
        after = self.observe()
        check["flags_after"] = door_flags(after)
        check["selected_after"] = len(after["input"]["selected_crew"])
        check["seen_after"], check["pictures_after"] = seen_doors(mask(after)), pictures(after)
        check["loops_run"] = after["tick"] - before["tick"]
        judge_door(check)
        return check["result"]


DRIVERS = {driver.name: driver for driver in (DoorDriver, DoorAsker, DoorPoker, DoorSetter)}


class Watched:
    """A driver, with what it was given at each decision kept for the checks."""

    def __init__(self, driver, env):
        self.driver, self.env = driver, env
        self.name = driver.name

    def decide(self, obs):
        self.env.decided = {"tick": self.env.raw["tick"], "can": obs["can"]}
        return self.driver.decide(obs)


def turned(check):
    """The door flags one door's click must leave (Door::Manipulate 0x498d30): that setting turned
    over, no other touched, except that a hacked airlock is closed by the loop that runs (Ship::
    PauseLoop 0x4a2770 -> Door::OnLoop 0x499180)."""
    flags, name = copy.deepcopy(check["flags_before"]), SIDE_OF[check["kind"]]
    index = check["asked"][check["kind"]]
    target = check["asked"].get("open")
    if target is flags[name][index]:
        return flags, name, index
    flags["airlocks"] = [
        was and level < 1 for was, level in zip(flags["airlocks"], check["hacked_before"]["airlocks"], strict=True)
    ]
    flags[name][index] = not check["flags_before"][name][index]
    return flags, name, index


def wanted(flags, hacked, open_):
    """The door flags the open or close key must leave, which no operation predicts (Ship::ManipulateAllDoors
    0x4a4c20, read from the binary):
    close: every door not hacked (level below 1) and every airlock closed; open: while a door not
    hacked is closed, every such door opened and the airlocks left; else every airlock opened."""
    free = [level < 1 for level in hacked]
    if not open_:
        doors = [False if f else was for was, f in zip(flags["doors"], free, strict=True)]
        return {"doors": doors, "airlocks": [False] * len(flags["airlocks"])}
    if any(f and not was for was, f in zip(flags["doors"], free, strict=True)):
        doors = [True if f else was for was, f in zip(flags["doors"], free, strict=True)]
        return {"doors": doors, "airlocks": list(flags["airlocks"])}
    return {"doors": list(flags["doors"]), "airlocks": [True] * len(flags["airlocks"])}


def given(check):
    """Whether what the bot was given of every door just before the request is so of the game (read again):
    asked of any request, done, refused, not shown or broken. A setting not given of a door that is not hacked is
    not held here: the pointer may select none of it (a lockdown, a door being forced open: not in the check)."""
    over = check["windows"] or check["map_open"] or check["map_waiting"]
    clickable = check["kind"] not in SIDE_OF or check["can"] is True
    clickable = clickable and not (check["jumping"] or check["map_open"] or check["map_waiting"])
    for side in SIDES:
        rows = check["seen_before"][side]
        if rows is None:
            return False
        facts = (check[f"{name}_before"][side] for name in ("pictures", "flags", "hacked"))
        for row, picture, flag, hacked in zip(rows, *facts, strict=True):
            if row["drawn"] != (None if over else picture):
                return False
            if row["setting"] is not None and (row["setting"] is not flag or hacked != 0 or not clickable):
                return False
    return True


def answers(check, when):
    """Whether what a request answers of the doors `when` ("before", "after") is what is seen of them
    then: a picture that of the frame, a setting that of the flag or not given."""
    seen, drawn, flags = (check[f"{name}_{when}"] for name in ("seen", "pictures", "flags"))
    answer = check["result"][when]
    if check["kind"] in SIDE_OF:
        _, name, index = turned(check)
        expected = {"setting": flags[name][index], "drawn": drawn[name][index]}  # a click taken: the setting is given
        return answer == expected == seen[name][index]
    return answer == seen and all(
        item["drawn"] == picture and item["setting"] in (flag, None)
        for side in SIDES
        for item, picture, flag in zip(answer[side], drawn[side], flags[side], strict=True)
    )


def violations(check):
    """The VIOLATIONS this request breaks (their indices)."""
    out = []
    if "result" in check:
        put_down = False
        if check["kind"] in SIDE_OF:
            asked_for, side, index = turned(check)
            loops = 2 if check["selected_crew"] else 1
            put_down = check["result"]["put_down"] is not bool(check["selected_crew"]) or check["selected_after"] != 0
            if check["asked"].get("open") is check["flags_before"][side][index]:
                loops = 0
                put_down = check["result"]["put_down"] or check["selected_after"] != check["selected_crew"]
        else:
            asked_for = wanted(check["flags_before"], check["hacked_before"]["doors"], check["asked"]["open"])
            loops = 0
        if check["flags_after"] != asked_for or not all(answers(check, when) for when in ("before", "after")):
            out.append(0)
        if check["can"] is not True:
            out.append(3)
        if check["loops_run"] != loops or put_down:
            out.append(5)
    if "refused" in check and not check.get("declined"):
        if check["changed"] or check["loops_run"] or not check["save_unchanged"]:
            out.append(1)
        if check["can"] is True and check["refused"] == "situation":
            out.append(2)
    if "can_decided" in check and check["can_decided"] is not check["can"]:
        out.append(4)
    if (check["jumping"] or check["map_open"]) and check.get("refused") not in ("situation", NOT_SHOWN):
        out.append(6)
    if check["map_waiting"] and check.get("refused") != "situation":
        out.append(7)
    if check.get("declined") and check["kind"] in SIDE_OF:
        target, side, index = turned(check)
        if check["flags_after"][side][index] == target[side][index]:
            out.append(9)
    if not given(check):
        out.append(8)
    return sorted(out)


def decline_marks(before, after, before_click):
    """Door::Manipulate (0x498d30) leaves no mark on a declined click. Pointing first runs a
    paused loop; the click at rest can clear an existing crew selection (CrewControl::LButtonUp
    0x50e190). SystemBox::MouseMove (0x57d737) can fade an existing key press. Door::PauseLoop
    (0x498ec0) advances a door animation and its hit flash; Ship::PauseLoop (0x4a2770) also
    runs Door::OnLoop on airlocks. Accept these changes only if already present before the
    watched click, independently of the fresh reading after the request."""
    if before_click:
        # The click itself writes no door mark. A paused loop may also clear a prior power warning.
        if (
            before_click["player"]["power_marks"]["failed_powerup"]
            is after["player"]["power_marks"]["failed_powerup"]
            is False
        ):
            yield ".player.power_marks.failed_powerup"
        for side in SIDES:
            for i, (at, now) in enumerate(zip(before_click["player"][side], after["player"][side], strict=True)):
                prefix = f".player.{side}[{i}]"
                fields = ["frame", "hit"]
                if side == "airlocks":
                    fields.append("locked_down")
                    if at["hacked"]:
                        fields.extend(("open", "level"))
                for field in fields:
                    if at[field] == now[field]:
                        yield prefix + "." + field
                for field in ("at", "done", "running", "reverse"):
                    if at["anim"][field] == now["anim"][field]:
                        yield prefix + ".anim." + field
    if before["input"]["selected_crew"] and not after["input"]["selected_crew"]:
        yield ".input.selected_crew"
    for i, (old, new) in enumerate(
        zip(before["player"]["power_marks"]["boxes"], after["player"]["power_marks"]["boxes"], strict=False)
    ):
        if old["system"] == new["system"] and 0 <= new["key_pressed"] < old["key_pressed"]:
            yield f".player.power_marks.boxes[{i}].key_pressed"


def judge_door(check):
    try:
        check["violations"] = violations(check)
    except (KeyError, TypeError, IndexError):
        check["unlike"] = ["malformed door answer"]
        return
    check["unlike"] = [VIOLATIONS[i] for i in check["violations"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="713-713")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--bot", choices=tuple(DRIVERS), default=DoorDriver.name)
    parser.add_argument("--display", type=int, default=79)
    parser.add_argument("--max-decisions", type=int, default=20000)
    operationcheck.criterion(parser, require_direction=True)
    args = parser.parse_args()
    numbers = operationcheck.looking(args)
    if not args.name.startswith("d1-") or "/" in args.name:
        sys.exit("doorcheck: a run name of its own, starting with d1-")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"doorcheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)  # beside the trajectories, out of the tools' *.jsonl.gz
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
    }
    conditions = {
        "tool": "doorcheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "violations": VIOLATIONS,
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
        lambda: Watched(DRIVERS[args.bot](), environment),
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=twice if args.twice else None,
    )


if __name__ == "__main__":
    main()
