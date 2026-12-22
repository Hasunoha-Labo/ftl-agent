"""Play a marked special-system fixture twice and judge its requests against fresh game readings."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
import operationcheck
import specialbattle
from branchcheck import first_difference
from census import fingerprint
from contract import situation
from ftlenv import frame, kinds
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import mask
from gearcheck import GIVE
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"


class Driver:
    name = "special-activation"

    def decide(self, obs):
        ask = {"type": "cloak"}
        if obs["event"]:
            option = next(o["index"] for o in obs["event"]["options"] if o["enabled"])
            return [ask, {"type": "battery"}, {"type": "choose", "choice": option}], 0
        return [{"type": "power", "system": 10, "level": 1}, ask, ask, {"type": "battery"}, {"type": "battery"}], 1


class Checked(VanillaEnv):
    def reset(self, seed):
        super().reset(seed)
        if "setup" in self.fixture:
            if self.fixture["setup"] == "hacking":
                self.write("give", GIVE % json.dumps(self.fixture["give"][0]))
            return self.observe()
        self.write("give", GIVE % ", ".join(map(json.dumps, self.fixture["give"])))
        return self.observe()

    def do(self, action, shown=None, evidence=None):
        name = action["type"]
        if name == "fixture_charge":
            self.write(
                "charge", "local p=Game.player(Game.app().world) p.jump_timer.first=p.jump_timer.second return true"
            )
            self.tick(1)
            return True
        if name == "fixture_scanner":
            self.write("scanner", GIVE % json.dumps("augment:LIFE_SCANNER"))
            self.tick(1)
            return True
        if name == "fixture_combat":
            return specialbattle.prepare(self)
        if "setup" in self.fixture and name not in ("jump", "power", "choose"):
            return self.battle_request(action, shown, evidence)
        if name not in ("cloak", "battery"):
            return super().do(action, shown, evidence)
        before = operationcheck.state(self)
        saved = operationcheck.save_file(self.game)
        check = {"operation": name, "asked": action, "can": mask(before)["can"][name], "unlike": []}
        self.checks.append(check)
        allowed = situation(before)[name]
        if allowed is not check["can"]:
            check["unlike"].append("can disagrees with the input route")
        try:
            result = super().do(action, shown, evidence)
        except frame.ActionError as error:
            operationcheck.refused(check, error, before, operationcheck.state(self), saved, self.game)
            if (error.reason == "situation") == allowed:
                check["unlike"].append("refusal at the wrong stage")
            raise
        except Exception as error:
            check["fault"] = str(error)
            raise
        after = operationcheck.state(self)
        check.update(
            result=result,
            before=before["special"][name],
            after=after["special"][name],
            loops=after["tick"] - before["tick"],
        )
        if (
            not allowed
            or result is not True
            or check["before"]["on"]
            or not check["after"]["on"]
            or next(s for s in after["player"]["systems"] if s["id"] == {"cloak": 10, "battery": 12}[name])["ion_locks"]
            != -1
            or check["loops"] != 1
        ):
            check["unlike"].append(f"{name} activation differs from its answer")
        if (
            name == "battery"
            and after["player"]["reactor"]["battery_max"] <= before["player"]["reactor"]["battery_max"]
        ):
            check["unlike"].append("battery activation supplied no additional bars")
        return result

    def battle_request(self, action, shown, evidence):
        name = action["type"]
        before = operationcheck.state(self)
        system = "teleporter" if self.fixture["setup"] == "leave_crew" else self.fixture["setup"]
        tele = before["special"][system]
        armed = tele and tele["armed"]
        check = {"operation": name, "asked": action, "decision": self.decision, "armed": armed, "unlike": []}
        if name == "move":
            member = next((c for c in mask(before)["player"]["crew"] if c["id"] == action["crew"]), None)
            check["aboard"] = bool(member and member["ship"] == 1)
        self.checks.append(check)
        saved = operationcheck.save_file(self.game)
        try:
            result = super().do(action, shown, evidence)
        except frame.ActionError as error:
            after = operationcheck.state(self)
            operationcheck.refused(
                check,
                error,
                before,
                after,
                saved,
                self.game,
                paused=int(name in ("hacking_target", "mind_target", "mind_target_self")),
            )
            if armed and action in specialbattle.CROSS and not operationcheck.untouched(check):
                check["unlike"].append("a blocked input changed the game")
            return_error = (
                name.startswith(("teleport_", "hacking_", "mind_"))
                and error.reason == "situation"
                and situation(before)[name]
            )
            if return_error:
                check["unlike"].append("a request shown as possible was refused before input")
            raise
        except frame.NotShown:
            check["not_shown"] = True
            after = operationcheck.state(self)
            check.update(
                changed=[] if after == before else ["state"],
                loops_run=after["tick"] - before["tick"],
                game_frames=after["sim_frames"] - before["sim_frames"],
                save_unchanged=saved == operationcheck.save_file(self.game),
            )
            raise
        except Exception as error:
            check["fault"] = str(error)
            raise
        after = operationcheck.state(self)
        now = after["special"][system]
        check.update(result=result, after=now, before=tele)
        if name in ("open_leave_crew", "leave_crew"):
            check_warning(action, before, after, check, result)
        if name.startswith("teleport_"):
            if not situation(before)[name]:
                check["unlike"].append("the route refused the request that succeeded")
            if name == "teleport_target":
                if not (
                    result is True and now["room"] == action["room"] and now["mode"] == armed and now["armed"] == 0
                ):
                    check["unlike"].append("the teleport arrow differs from the requested room or direction")
            else:
                expected = 0 if armed else 1 if name == "teleport_send_arm" else 2
                if type(result) is not int or result != expected or now["armed"] != expected:
                    check["unlike"].append("the teleport cursor differs from its answer")
        if name.startswith("mind_"):
            if not situation(before)[name]:
                check["unlike"].append("mind input reached an unavailable route")
            if name.startswith("mind_target"):
                if (
                    result is not True
                    or now["armed"]
                    or now["room"] != action["room"]
                    or now["ship"] != int(name == "mind_target")
                ):
                    check["unlike"].append("wrong mind target arrow")
            elif result != int(name == "mind_arm") or result != now["armed"]:
                check["unlike"].append("wrong mind cursor")
        if name.startswith("hacking_"):
            check_hacking(action, before, now, tele, check, result)
        if armed and action in specialbattle.CROSS:
            check["unlike"].append("a blocked input went through")
        return result


def check_hacking(action, before, now, tele, check, result):
    name = action["type"]
    armed = tele["armed"]
    if not situation(before)[name]:
        check["unlike"].append("hacking input reached an unavailable route")
    if name == "hacking_target":
        room = action["room"] if any(s["room"] == action["room"] for s in before["enemy"]["systems"]) else -1
        if result is not True or now["armed"] or now["room"] != room:
            check["unlike"].append("hacking arrow differed from the clicked room")
    elif name == "hacking_arm":
        if result != int(not armed) or now["armed"] != result:
            check["unlike"].append("hacking cursor differed from the requested toggle")
    elif result is not True or tele["pulse"] or not now["pulse"] or not tele["drone"]["attached"]:
        check["unlike"].append("the attached drone did not start its pulse")


def check_warning(action, before, after, check, result):
    name = action["type"]
    opened = "leave_crew" in after["windows"]
    mapped = after["map"]["open"]
    expected = (True, False) if name == "open_leave_crew" else (False, action["leave"])
    check.update(dialog=opened, map_open=mapped)
    if result is not True or (opened, mapped) != expected or not situation(before)[name]:
        check["unlike"].append("the warning or map does not match the request")
    if (
        before["player"]["fuel"] != after["player"]["fuel"]
        or before["enemy"]["player_crew_count"] != after["enemy"]["player_crew_count"]
    ):
        check["unlike"].append("answering the warning spent fuel or left crew")


def checked_play(env, *args, **kwargs):
    summary = play(env, *args, **kwargs)
    if env.fixture.get("setup") == "leave_crew":
        outcomes = [(c["dialog"], c["map_open"]) for c in env.checks if "dialog" in c]
        if env.checks and outcomes != [(True, False), (False, False), (True, False), (False, True)]:
            env.checks[-1]["unlike"].append("missing warning, cancellation, re-opening or confirmation")
        return summary
    if env.fixture.get("setup") == "mind" and env.checks:
        marks = [c["after"]["ship"] for c in env.checks if c["operation"].startswith("mind_target") and "result" in c]
        if marks != [0, 1] or not any(
            c["operation"] == "mind_target" and c.get("refused") in ("room", "situation") for c in env.checks
        ):
            env.checks[-1]["unlike"].append("fixture missed own room, dark room or enemy room")
        if not any(c["operation"] == "mind_arm" and c.get("declined") for c in env.checks):
            env.checks[-1]["unlike"].append("missing mind control cooldown decline")
        for action in specialbattle.CROSS:
            if (
                len({c["decision"] for c in env.checks if c["armed"] and c["asked"] == action and c.get("refused")})
                != 2
            ):
                env.checks[-1]["unlike"].append(f"{action} missed a mind cursor boundary")
        return summary
    if env.fixture.get("setup") == "hacking":
        if env.checks:
            marks = [c["after"]["room"] for c in env.checks if c["operation"] == "hacking_target" and "result" in c]
            pulses = [c for c in env.checks if c["operation"] == "hacking_pulse"]
            if (
                len(marks) != 2
                or marks[0] != -1
                or marks[1] < 0
                or not any(c.get("result") is True for c in pulses)
                or sum(bool(c.get("declined")) for c in pulses) != 2
            ):
                env.checks[-1]["unlike"].append("missing empty room, launch, flight, attachment or pulse ending")
            for action in specialbattle.CROSS:
                if (
                    len({c["decision"] for c in env.checks if c["asked"] == action and c["armed"] and c.get("refused")})
                    != 2
                ):
                    env.checks[-1]["unlike"].append(f"{action} missed a hacking cursor boundary")
        return summary
    if "setup" in env.fixture:
        if env.checks:
            marks = [c for c in env.checks if c["operation"] == "teleport_target" and "result" in c]
            if [c["after"]["mode"] for c in marks] != [1, 2, 2]:
                env.checks[-1]["unlike"].append("the fixture did not mark the send room and the return room")
            for mode in (1, 2):
                for action in specialbattle.CROSS:
                    steps = {
                        c["decision"]
                        for c in env.checks
                        if c["asked"] == action and c["armed"] == mode and c.get("refused")
                    }
                    if len(steps) != 2:
                        env.checks[-1]["unlike"].append(f"{action} was not checked in both decisions for mode {mode}")
            orders = [c for c in env.checks if c.get("aboard")]
            delivered = [c for c in orders if c.get("result") is True]
            if (
                len(delivered) != 1
                or len(marks) != 3
                or not (
                    marks[0]["decision"] < delivered[0]["decision"] < marks[-1]["decision"]
                    and delivered[0]["asked"]["room"] == marks[-1]["after"]["room"]
                )
            ):
                env.checks[-1]["unlike"].append("missing order aboard between sending and recalling the crew member")
            competed = {
                c["decision"]
                for c in orders
                if c["armed"] == 2 and c.get("refused") == "situation" and operationcheck.untouched(c)
            }
            if len(competed) != 2:
                env.checks[-1]["unlike"].append("missing blocked order aboard in both recall decisions")
            team = mask(env.current())["player"]["crew"]
            if len(team) != 3 or any(c["ship"] != 0 for c in team):
                env.checks[-1]["unlike"].append("the crew member did not return home")
            if not any(c.get("declined") for c in env.checks):
                env.checks[-1]["unlike"].append("no teleporter key was declined")
        return summary
    for name in ("cloak", "battery"):
        stages = {
            "done" if "result" in c else "declined" if c.get("declined") else c.get("refused")
            for c in env.checks
            if c["operation"] == name
        }
        if env.checks and not {"done", "declined", "situation"} <= stages:
            env.checks[-1]["unlike"].append(f"{name} fixture missed an expected ending")
    return summary


def twice(first, again):
    return first_difference(*(list(kinds.rows(path, take=(kinds.FIXTURE,))) for path in (first, again)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--battle", choices=("teleporter", "hacking", "mind", "leave_crew"))
    parser.add_argument("--seeds", default="959-959")
    operationcheck.criterion(
        parser,
        question="Does each special request reach its visible target?",
        decides="zero wrong endings and identical replays",
    )
    args = parser.parse_args()
    numbers = operationcheck.looking(args)
    if not args.name.startswith("special-") or "/" in args.name:
        parser.error("choose a run name beginning with special-")
    hold_run(args.name)
    out = RUNS / args.name
    out.mkdir()
    (out / "checks").mkdir()
    (out / "again").mkdir()
    fixture = {"give": ["system:cloaking:0", "system:battery:0"]}
    if args.battle:
        gifts = (
            specialbattle.TELEPORT_GIFTS
            if args.battle in ("teleporter", "leave_crew")
            else ["system:hacking:2", "parts:3", *specialbattle.TELEPORT_GIFTS[1:]]
        )
        if args.battle == "mind":
            gifts = ["system:mind:2", *specialbattle.TELEPORT_GIFTS[1:]]
        fixture = {"give": gifts, "setup": args.battle}
        if args.battle == "leave_crew":
            fixture["charge"] = "fill the jump drive once a crew member stands on the enemy"
        if args.battle == "mind":
            fixture["scanner"] = "augment:LIFE_SCANNER"
    record = {
        "name": args.name,
        "conditions": {
            **vars(args),
            "tool": "specialcheck",
            "fixture": fixture,
            "difficulty": "hard",
            "advanced": "on",
            "cheat": True,
            "backend": "vanilla",
            "salt": 0,
        },
        "starts": [
            {
                "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
                "command": sys.argv,
                "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
                "workers": 1,
                "seeds": args.seeds,
            }
        ],
    }
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    env = Checked(args.name, 288, difficulty=2, advanced=True)
    env.fixture = fixture
    operationcheck.run(
        env,
        {
            "teleporter": specialbattle.TeleportDriver,
            "hacking": specialbattle.HackingDriver,
            "mind": specialbattle.MindDriver,
            "leave_crew": specialbattle.LeaveCrewDriver,
        }.get(args.battle, Driver),
        numbers,
        out,
        156 if args.battle else 3,
        checked_play,
        compare_repeat=twice,
    )


if __name__ == "__main__":
    main()
