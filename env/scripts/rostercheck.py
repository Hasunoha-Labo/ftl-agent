"""Checks of the crew's own operations (dismiss, lockdown, the crew's stations), of the distress button and of WAIT
on the running game, beyond what a recorded run shows. Inside the container, one instance a display:

    python3 /env/scripts/rostercheck.py c1-NAME --seeds 301-320,338 [--difficulty hard] [--advanced on]
        [--crew crystal,engi,...] [--waiting PLACE] [--aboard RACE] [--fuel N]
        [--signal on|off|alternate] [--keep N] [--after-stale] [--reuse N] [--display 77]

It plays the roster test driver (ftlenv/bots/roster_driver.py) through runner.play, as census does, and
writes the same records to env/runs/NAME, plus checks/SEED.jsonl.gz: one line per request with what was asked, what
`can` said for it, the answer, and the starting star map on the first request (readings.lua distress), plus
  - for a refusal, whether the game was left exactly as it was: the whole state read again right
    after (counters that move by design aside) equal to the state read just before, the loop
    counter unmoved, and the game's own save file (continue.sav) byte for byte the same;
  - for a dismissal done, the member's name, where it was (ship 0 ours, 1 the enemy's, -1 waiting for the clone
    bay), and, recorded once game time has passed, whether the game lists it no longer (None: the bridge has no
    number for it, and it was not followed);
  - for a lockdown done, the room's doors as read after;
  - for a press of the distress button, the signal before and after, and that no game time passed;
  - for a wait, the signal it began with, and the event the wait brought (its name and its text).
Looking seeds only. Not a census and not a result: nothing here is a measurement of play. What --crew, --waiting,
--aboard and --fuel write into the game, and how such a run is marked: rosterfixture.py.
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
from contract import situation
from ftlenv import env as E
from ftlenv import frame, seeds
from ftlenv.bots.roster_driver import RosterDriver
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import mask
from gate import differences
from rosterfixture import RosterEnv
from runs import seed_range
from upgradecheck import DIFFICULTY
from vgame import LUA

RUNS = Path(__file__).resolve().parents[1] / "runs"
KINDS = ("dismiss", "lockdown", "save_stations", "return_stations", "distress_signal", "wait")


def numbers(raw, made):
    """Bridge identities of living members on either ship and every member on the crew screen.
    A dead object can outlast its roster slot until ShipManager::UpdateCrewmembers runs again.
    Off-ship slots name a place in the factory list, whose identities are read in crew_numbers.
    """
    rows = {(row["ship"], row["id"]) for row in raw["crew_screen"]["rows"] if row}
    listed = {
        (ship, member["id"]): member["number"]
        for ship, vessel in enumerate((raw["player"], raw.get("enemy")))
        if vessel is not None
        for member in vessel["crew"]
        if not member["dead"] or (ship, member["id"]) in rows
    }
    return listed | {(ship, place): made[place] or None for ship, place in rows if ship == -1}


def row_of(raw, row):
    """The entry of a raw state a Row (visible.py) is the path of."""
    for name in row.rows.strip(".").split("."):
        raw = raw[name]
    return raw[row.place]


class Checked(RosterEnv):
    """RosterEnv whose requests of KINDS are watched (see the module text)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checks, self.gone = [], []  # gone: the dismissals done that game time has not passed since

    def reset(self, seed):
        self.gone = []
        raw = super().reset(seed)
        self.start_reading = {"in_process": self.runs_in_process, **self.read("distress")}
        return self.current() if self.fixture else raw

    def step(self, frames, *args, **kwargs):
        info, raw = super().step(frames, *args, **kwargs)
        if self.gone:
            self.settle(self.observe() if kwargs.get("sections") is not None else raw)
        return info, raw

    def settle(self, raw):
        """Whether each member dismissed is off our crew, once game time has passed since."""
        due = [one for one in self.gone if one[-1] != self.frames]
        if not due:
            return
        there = numbers(raw, self.read("crew_numbers")).values()
        for check, number, _ in due:
            if number is None or (number not in there and None in there):
                check["gone"] = None
                check["unlike"].append("dismissed member could not be tracked")
                continue
            check["gone"] = number not in there
            if check["gone"] is False:
                check["unlike"].append("dismissed member still listed")
        self.gone = [one for one in self.gone if one[-1] == self.frames]

    def check_counts(self, check, screen):
        counts = self.read("crew_screen", row=0)
        for name in ("listed", "counted"):
            if screen[name] != counts[name]:
                check["unlike"].append(f"crew screen {name} is {screen[name]}, game reads {counts[name]}")

    def do(self, action, shown=None, evidence=None):
        op = frame.make(action)  # the environment's own entry check first: what is no request asks the game nothing
        kind = action["type"]
        if kind not in KINDS:
            return super().do(action, shown, evidence)
        before = operationcheck.state(self)
        asked = {key: value for key, value in action.items() if key != "type"}
        seen = mask(before)
        check = {
            "operation": kind,
            "unlike": [],
            "frame": self.frames,
            "kind": kind,
            **asked,
            "can": seen["can"][kind],
            "windows": before["windows"],
        }
        if check["can"] is not situation(before)[kind]:
            check["unlike"].append("visible permission disagrees with input routes")
        told = seen if shown is None else mask(shown.raw)  # what the bot was given at the decision
        check.update(given=given(told, action), moved=told != seen)
        if kind == "dismiss":
            self.check_counts(check, before["crew_screen"])
            check.update({name: before["crew_screen"][name] for name in ("counted", "listed", "over_full")})
        made = self.read("crew_numbers")
        if kind in ("wait", "distress_signal"):
            check.update(signal_before=before["map"]["distress_signal"], fuel=before["player"]["fuel"])
        saved = operationcheck.save_file(self.game)
        if not self.checks and hasattr(self, "start_reading"):
            check["reset"] = self.start_reading
        self.checks.append(check)
        request = frame.Request(self, op, evidence=evidence)
        try:
            check["result"] = request.perform(shown)
        except frame.ActionError as error:
            operationcheck.refused(check, error, before, operationcheck.state(self), saved, self.game)
            if error.reason == "gone" and check["given"]:
                check["absent_from_view"] = absent_from_view(told, seen, action)
            if disagrees(check):
                check["unlike"].append("visible permission disagrees with refusal")
            raise
        except frame.NotShown as error:
            after = operationcheck.state(self)
            check.update(
                not_shown=str(error),
                changed=differences(before, after),
                loops_run=after["tick"] - before["tick"],
                game_frames=after["sim_frames"] - before["sim_frames"],
                save_unchanged=operationcheck.save_file(self.game) == saved,
            )
            if disagrees(check):
                check["unlike"].append("shown handle rejected")
            raise
        except Exception as error:
            check["fault"] = f"{type(error).__name__}: {error}"
            raise
        after = self.observe()
        if any(field not in request.places for field in op.names):
            check["unlike"].append("operation reported success without resolving its target")
            return check["result"]
        check["loops_run"] = after["tick"] - before["tick"]
        if kind == "dismiss":
            self.check_counts(check, after["crew_screen"])
            _, row = request.places["row"]
            member = check["member"] = row_of(before, row)
            if (
                check["result"] != {"closed": not after["crew_screen"]["over_full"]}
                or after["crew_screen"]["listed"] != check["listed"] - 1
            ):
                check["unlike"].append("dismiss answer or roster size disagrees")
            self.gone.append((check, numbers(before, made)[member["ship"], member["id"]], self.frames))
        elif kind == "lockdown":
            member = row_of(before, request.places["crew"][1])
            room, stood = member["room"], member["on_ship"]
            ship = after["player" if stood == 0 else "enemy"]
            if check["result"] != {"room": room if ship["drawn"] == "interior" else None}:
                check["unlike"].append("lockdown room disagrees")
            doors = ship["doors"]
            check.update(ship=stood, doors=[d for d in doors if room in (d["room1"], d["room2"])])
            if any(not d["locked_down"] for d in check["doors"]):
                check["unlike"].append("room door did not lock")
        elif kind in ("save_stations", "return_stations"):
            said = self.read("crew_message")
            if not said["began"] or check["result"] != {"message": said["said"]}:
                check["unlike"].append("station message disagrees")
        elif kind == "distress_signal":
            check.update(signal_after=after["map"]["distress_signal"], map_open=after["map"]["open"])
            check["frames_run"] = after["sim_frames"] - before["sim_frames"]
            if (
                check["result"] != {"on": check["signal_after"]}
                or check["signal_before"] == check["signal_after"]
                or not check["map_open"]
                or check["frames_run"]
            ):
                check["unlike"].append("distress signal disagrees")
        elif kind == "wait":
            answer = check["result"]
            elapsed = after["sim_frames"] - before["sim_frames"]
            if not isinstance(answer, dict) or answer.get("frames") != elapsed:
                check["unlike"].append("wait frame count disagrees")
            event = after.get("event")
            check["event"] = event["text"] if event else None
            # the event's name at the beacon, which tells NO_FUEL_DISTRESS's list from NO_FUEL's
            check["event_name"] = after["map"]["locations"][after["map"]["here"]]["event_name"]
        if disagrees(check):
            check["unlike"].append("visible permission disagrees with success")
        return check["result"]


def given(seen, action):
    """Whether what a request names by a handle is something the bot was given (one that names nothing: yes)."""
    if action["type"] == "dismiss":
        return 0 <= action["row"] < len(seen["crew_screen"]["rows"] or [])
    if action["type"] == "lockdown":
        return 0 <= action["crew"] < len(seen["player"]["crew"])
    return True


def absent_from_view(told, seen, action):
    """A crew handle that was given can be gone only if no member now shown looks like it."""
    if action["type"] == "dismiss":
        old = told["crew_screen"]["rows"][action["row"]]
        rows, fields = seen["crew_screen"]["rows"] or [], ("name", "species")
    elif action["type"] == "lockdown":
        old = told["player"]["crew"][action["crew"]]
        rows, fields = seen["player"]["crew"], ("name", "species", "drone")
    else:
        return False
    return not any(all(row[field] == old[field] for field in fields) for row in rows)


def disagrees(check):
    """What the bot was told against the first answer: a request `can` allows must not be refused for the situation, one
    it does not allow must be; and one is "not shown" where its handle was none of those given, and, of those given,
    only where what is shown is no more what the decision was shown (an earlier request of it has `moved` things: the
    handle may be another's now, or one of two alike). (A fault is no answer, and counted as a fault.)"""
    if "fault" in check:
        return False
    if not check["given"]:
        return "not_shown" not in check
    if "not_shown" in check:
        return not check["moved"]
    if check.get("refused") == "gone":
        return check.get("absent_from_view") is not True
    return check["can"] is (check.get("refused") == "situation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="301")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--crew", default="", help="races joining at the start (test fixture)")
    parser.add_argument("--waiting", type=int, help="the crew member that waits for the clone bay (test fixture)")
    parser.add_argument("--aboard", help="a race joining us aboard the first enemy ship (test fixture)")
    parser.add_argument("--fuel", type=int, help="fuel after the start (test fixture)")
    parser.add_argument("--signal", choices=("on", "off", "alternate"), default="alternate")
    parser.add_argument("--keep", type=int, default=3, help="crew the driver keeps of its own accord")
    parser.add_argument("--after-stale", action="store_true", help="the driver's after_stale")
    parser.add_argument(
        "--reuse",
        type=int,
        default=0,
        help="runs one game process may play; a run after the first is marked, like a fixture",
    )
    parser.add_argument("--display", type=int, default=77)
    parser.add_argument("--max-decisions", type=int, default=20000)
    operationcheck.criterion(parser, question="Do the roster operations agree with the game?", decides="disagreements")
    args = parser.parse_args()
    if args.reuse and args.twice:
        parser.error("repeat comparison requires fresh game processes")
    if any(not getattr(args, key).strip() for key in seeds.CRITERION):
        parser.error("blank run criterion")
    try:
        numbers = seed_range(args.seeds)
    except ValueError:
        parser.error("--seeds needs comma-separated numbers or inclusive ranges")
    if not numbers:
        parser.error("--seeds gives an empty range")
    problem = seeds.refuse_unless_looking(numbers)
    if problem:
        sys.exit(f"rostercheck: {problem}")
    if not args.name.startswith("c1-") or "/" in args.name:
        sys.exit("rostercheck: a run name of its own, starting with c1-")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"rostercheck: {out} exists; choose a new name")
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
        "tool": "rostercheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "bot": RosterDriver.name,
        **{key: value for key, value in vars(args).items() if key != "name"},
    }
    record = {"name": args.name, "conditions": conditions, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {}
    if args.difficulty:
        start["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced:
        start["advanced"] = args.advanced == "on"
    written = {"waiting": args.waiting, "aboard": args.aboard, "fuel": args.fuel}
    written["crew"] = args.crew.split(",") if args.crew else None
    fixture = {name: value for name, value in written.items() if value is not None} or None
    environment = Checked(args.name, args.display, mode=E.FAST, fixture=fixture, reuse=args.reuse, **start)
    driver = partial(RosterDriver, args.signal, args.keep, after_stale=args.after_stale)
    operationcheck.run(
        environment,
        driver,
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=partial(operationcheck.twice, fixture=fixture) if args.twice else None,
    )


if __name__ == "__main__":
    main()
