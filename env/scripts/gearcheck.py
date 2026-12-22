"""Checks of the gear operations on the running game, beyond what a recorded run shows. Inside the
container, one instance at a time (it holds its display like any other command):

    python3 /env/scripts/gearcheck.py NAME --seeds 201-210 [--difficulty hard] [--advanced on]
        [--give THING,THING,...] [--battery] [--start-battery N] --question TEXT --decides TEXT --stop TEXT

It plays the gear test driver (ftlenv/bots/gear_driver.py: a gear request first in every decision)
through runner.play, as census does, and writes the same records to env/runs/NAME, plus
checks/SEED.jsonl.gz: one line per gear request (the kinds in WATCHED; not one that names what the bot was not
given, which the run's record says) and per power request, with what was asked, the `can` the bot was given for
it, the answer, and
  - for a refusal before any input, whether the game was left alone: the whole state read again right after
    (counters that move by design aside) equal to the state read just before, the loop counter unmoved (no
    application loop ran), and the game's own save file (continue.sav) byte for byte the same;
  - for a decline (reason "power"), what the state differs in: the marks a declined key leaves;
  - for a success, what a state read again right after shows otherwise of the slot, the box or the bars the
    request named and of the ones beside them (unlike: a second writing, apart from ftlenv/operations.py);
  - for an input the formula is held beside (ftlenv/bars.py), what the formula said: true, false, or null
    where what is shown does not determine it. A disagreement ends the run as a fault.
The situation is read a second time from the raw state by contract.py (situation: not the function
the environment refuses with, visible.refusal): a disagreement is a request it calls open and the
environment refused for the situation, or the other way round, and any difference from the `can` the
bot is given. Looking seeds only. Not a census and not a result.

Test fixtures, never used for results. A run that has one says so from its first line on
({"fixture": {...}}, runner.play); "give", "battery" and "start_battery" are the names there:
  --give A,B,...     right after the start, gives the player these, each by the game's own call: a
                     weapon (its blueprint name), "drone:NAME", "augment:NAME" the way a reward does
                     (CommandGui::AddWeapon, AddDrone, AddAugment: a free slot, else the cargo, else the
                     over-capacity boxes, which open the equipment screen); "system:NAME:N" as the store
                     does (ShipManager::AddSystem), N levels above its first, and the screens built again;
                     "crew:RACE" (CompleteShip::AddCrewMember); "parts:N" drone parts.
  --battery          in a fight, presses the backup battery's key whenever it is off (after a step).
  --start-battery N  once, when the battery is on and no bar of it is used: N of its bars already in the
                     weapons system and to be handed out, as the game leaves it when it loads a save
                     (ShipManager::ImportShip); a run of ours never loads one.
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
from census import fingerprint
from contract import situation
from ftlenv import env as E
from ftlenv import frame
from ftlenv.bots import gear_driver
from ftlenv.frame import ActionError
from ftlenv.game import hold_run
from ftlenv.operations import f32
from ftlenv.runner import play
from ftlenv.visible import mask
from upgradecheck import DIFFICULTY
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"
# the test fixture's Lua: names as std::strings built in the game's own heap, then the game's own calls
STRING = """
local G = _G.Game
local function cstring(text)
    local new = G.sym("operator new(unsigned long)")
    local at = native_call(new, "l", #text + 1)
    for i = 1, #text do mem_write(at + i - 1, "u8", text:byte(i)) end
    mem_write(at + #text, "u8", 0)
    local str, alloc = native_call(new, "l", 8), native_call(new, "l", 8)
    native_call(G.sym("std::basic_string<char, std::char_traits<char>, std::allocator<char> >"
        .. "::basic_string(char const*, std::allocator<char> const&)"), "v", str, at, alloc)
    return str
end
"""
GIVE = (
    STRING
    + """
local gui, manager, player = G.app().gui, G.sym("BlueprintManager::Blueprints"), G.player(G.app().world)
local function reward(kind, class, name)
    local bp = native_call(G.sym("BlueprintManager::Get" .. class .. "Blueprint(std::string)"), "l",
        manager, cstring(name))
    native_call(G.sym("CommandGui::Add" .. kind .. "(" .. class .. "Blueprint const*, bool)"), "v",
        G.addr(gui), bp, false)
end
local ways = {
    weapon = function(name) reward("Weapon", "Weapon", name) end,
    drone = function(name) reward("Drone", "Drone", name) end,
    augment = function(name) reward("Augment", "Augment", name) end,
    crew = function(race)
        native_call(G.sym("CompleteShip::AddCrewMember(std::string, std::string, bool)"), "l",
            G.addr(G.app().world.playerShip), cstring(race), cstring(race), 0)
    end,
    system = function(text)
        local name, levels = text:match("^(%%a+):(%%d+)$")
        local id = native_call(G.sym("ShipSystem::NameToSystemId(std::string)"), "i", cstring(name))
        native_call(G.sym("ShipManager::AddSystem(int)"), "v", G.addr(player), id)
        native_call(G.sym("ShipSystem::UpgradeSystem(int)"), "v", G.addr(player:GetSystem(id)), tonumber(levels))
        native_call(G.sym("Upgrades::OnInit(ShipManager*)"), "v", G.addr(gui.upgradeScreen), G.addr(player))
        native_call(G.sym("SystemControl::CreateSystemBoxes()"), "v", G.addr(gui.sysControl))
    end,
    parts = function(n)
        native_call(G.sym("ShipManager::ModifyDroneCount(int)"), "v", G.addr(player), tonumber(n))
    end,
}
for _, text in ipairs({%s}) do
    local kind, rest = text:match("^(%%a+):(.+)$")
    ways[kind or "weapon"](rest or text)
end
return true
"""
)
# the backup battery's power already in the weapons system, as the game loads it from a save
# (ShipManager::ImportShip 0x4cd8c7 and the weapons' ForceBatteryPower)
START_BATTERY = """
local G = _G.Game
local player = G.player(G.app().world)
local manager = native_call(G.sym("PowerManager::GetPowerManager(int)"), "l", 0)
native_call(G.sym("PowerManager::ForceBatteryPower(int)"), "v", manager, %d)
native_call(G.sym("WeaponSystem::ForceBatteryPower(int)"), "v", G.addr(player.weaponSystem), %d)
return true
"""
# the backup battery's key, as a player's
BATTERY = """
local app, frame = _G.Game.app(), _G.FTLBridge.frame
local key = assert(frame.hotkeys().activate_battery, "the battery has no key")
bridge_key(app, key, true)
bridge_key(app, key, false)
return true
"""

WATCHED = ("weapon_power", "drone_power", "hold_fire", "aim_self", "power", "reorder_weapon", "reorder_drone", "equip")


def can_of(action):
    """The name of a request's entry of `can`; None for a system's power, whose way is not known from it alone."""
    kind = action["type"]
    if kind in ("weapon_power", "drone_power"):
        return f"{kind}_{'on' if action['on'] else 'off'}"
    return None if kind == "power" else kind


def said(op):
    """What the formula said of a request's keys, one after the other (a slot's own key: one), or None."""
    expected = getattr(op, "expected", ...)
    if expected is ...:
        return None
    return [one is not None for one in expected] if isinstance(expected, list) else [expected is not None]


PACKED = ("weapon", "drone", "augment")  # the boxes of which an item always lies in the first free one


def unlike_boxes(action, before, after, result):
    """What the boxes show otherwise after a move: what there is at all is the same, the item is in the box named (in
    one of its kind, where that kind keeps its items packed and the box was empty, or keeps them by their names, as the
    augments are), what was there is where the item came from, the boxes neither of the two kinds keep their own, and
    the answer is what is in which box."""
    was, now = ([(b["kind"], b.get("name")) for b in raw["equipment"]["boxes"]] for raw in (before, after))
    source, target = action["source"], action["target"]
    (kind, item), (other, there) = was[source], was[target]
    if sorted(name for _, name in was if name) != sorted(name for _, name in now if name):
        yield "what the boxes hold is not what they held"
    of = [n for n, box in enumerate(now) if box == (other, item)]
    had = [n for n, box in enumerate(was) if box == (other, item)]
    if other != "augment" and (there is not None or other not in PACKED):
        if target not in of:
            yield f"box {target} does not hold {item}"
    elif len(of) != len(had) + (kind != other and there != item):
        yield f"no {other} box more holds {item}"
    if kind != other and there is not None:
        back, stood = ([n for n, box in enumerate(boxes) if box == (kind, there)] for boxes in (now, was))
        if len(back) != len(stood) + (there != item) or (kind not in PACKED and source not in back):
            yield f"{there} is not where {item} was"
    apart = [n for n, (one, _) in enumerate(was) if n not in (source, target) and not {one} & {kind, other} & {*PACKED}]
    if any(was[n] != now[n] for n in apart):
        yield "a box the move has nothing to do with holds another"
    if result != [[box["id"], box["name"]] for box in after["equipment"]["boxes"] if box["drawn"] and box.get("name")]:
        yield "the answer is not what is in the boxes"


def volley(weapon):
    """How many targets a weapon's next volley takes (ProjectileFactory::ClearAiming 0x450a4d-0x450a6a)."""
    return max(1, weapon["charge_level"]) if weapon["charge_levels"] > 1 else weapon["shots"]


def unlike(action, before, after, result):
    """What the state right after a success shows otherwise than the request says: a list of words, empty when
    all of it is there."""
    kind, out = action["type"], []

    def see(right, word):
        if not right:
            out.append(word)

    if kind == "power":
        bars = {s["id"]: s["power"] + s["bonus_power"] + s["battery_power"] for s in after["player"]["systems"]}
        see(
            type(result) is int and bars[action["system"]] == result,
            f"system {action['system']} does not have the {result} bars answered",
        )
    elif kind == "equip":
        out += unlike_boxes(action, before, after, result)
    else:
        of = "drones" if kind in ("drone_power", "reorder_drone") else "weapons"
        was, now = before["player"][of], after["player"][of]
        names = [one["name"] for one in was]
        slot = action["slot"]
        if kind.startswith("reorder"):
            see(result == [one["name"] for one in now], "the answer is not the equipped order")
            to = action["to"]
            names[slot], names[to] = names[to], names[slot]
            selection = before["input"]["selected_crew"] if slot == to else []
            see(after["input"]["selected_crew"] == selection, "crew selection after the armament drag disagrees")
        see([one["name"] for one in now] == names, f"the {of} do not lie as the request says")
        if kind in ("weapon_power", "drone_power"):
            want = [action["on"] if n == slot else one["powered"] for n, one in enumerate(was)]
            see(result is action["on"], "the answer is not the power requested")
            see([one["powered"] for one in now] == want, f"the {of} on are not those the request leaves on")
        elif kind == "hold_fire":
            count, had = now[slot]["targets"], was[slot]["targets"]
            see(result == {"targets": count}, "the answer is not how many targets the weapon has")
            see(
                count == 0 or count == had < volley(was[slot]),
                "its targets are not cleared, nor those of a volley begun",
            )
        elif kind == "aim_self":
            see(result is True, "the answer is not a taken aim")
            aimed = now[slot]["targets"]
            see(aimed > 0 and now[slot]["target_ship"] == 0, "the weapon does not aim at our own ship")
        for n, one in enumerate(now if kind in ("hold_fire", "aim_self") else ()):
            see(n == slot or one["targets"] == was[n]["targets"], f"weapon {n}'s targets changed")
    return out


def decline_marks(action, before, after):
    """The independent allowance for a declined input. Upgrade, reorder, equip, hold_fire and
    aim_self have no declined input. A system key presses only its own box (SystemBox::KeyDown
    0x57b613); an up key can start its warning (SystemBox::MouseClick). The reactor sets failedPowerup
    (IncreasePower 0x644d30); WeaponSystem::ForceIncreasePower 0x653197 and DroneSystem::PowerDrone
    clear the corresponding unallocated battery bars. A slot's own key first disarms the selected
    weapon (WeaponControl::SelectArmament 0x593028, DroneControl::SelectArmament 0x512890)."""
    kind = action["type"]
    marks = after["player"]["power_marks"]
    if kind == "power":
        system = action["system"]
        was = next(s for s in before["player"]["systems"] if s["id"] == system)
        up = action["level"] > was["power"] + was["bonus_power"] + was["battery_power"]
        for i, box in enumerate(marks["boxes"]):
            if box["system"] == system:
                path = f".player.power_marks.boxes[{i}]"
                if f32(box["key_pressed"]) == f32(0.15):
                    yield path + ".key_pressed"
                if up and box["warning"] is True:
                    yield path + ".warning"
        if not up:
            return
    elif kind in ("weapon_power", "drone_power") and action["on"]:
        system = 3 if kind == "weapon_power" else 4
        if after["input"]["armed_slot"] == -1 and after["input"]["rclicks"] == "ship":
            yield ".input.armed_slot"
            if before["input"]["armed_slot"] != -1 and not after["input"]["armed"]:
                yield ".input.armed"
            if before["input"]["rclicks"] == "disarm":
                yield ".input.rclicks"
    else:
        return
    if marks["failed_powerup"] is True:
        yield ".player.power_marks.failed_powerup"
    battery = {3: "weapons_battery", 4: "drones_battery"}.get(system)
    if battery and marks.get(battery) == 0:
        yield ".player.power_marks." + battery


class Checked(VanillaEnv):
    """VanillaEnv whose gear requests are watched (see the module text)."""

    def __init__(self, *args, fixture=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixture, self.checks, self.battery_given = fixture, [], False

    def written(self, name):
        return (self.fixture or {}).get(name)

    def reset(self, seed):
        self.battery_given = False
        raw = super().reset(seed)
        if self.written("give"):  # once at the start
            self.write("give", GIVE % ", ".join(json.dumps(name) for name in self.written("give")))
            raw = self.observe()
        return raw

    def step(self, frames, timeout=None, sections=None, most=None):
        info, raw = super().step(frames, timeout, sections, most)
        if self.written("battery") and not raw["windows"] and not raw["jumping"]:
            self.battery(self.observe())
            raw = self.observe(sections)
        return info, raw

    def battery(self, raw):
        """The test fixtures --battery and --start-battery, after a step."""
        enemy = raw.get("enemy")
        fight = enemy and enemy["hostile"] and not enemy["destroyed"]
        if fight and raw["input"]["keys"] == "ship" and not raw["player"]["reactor"]["battery_max"]:
            self.write("battery", BATTERY)
            raw = self.observe()
        count = self.written("start_battery")
        reactor = raw["player"]["reactor"]
        if count and not self.battery_given and reactor["battery_max"] and not reactor["battery"]:
            self.write("start_battery", START_BATTERY % (count, count))
            self.battery_given = True

    def do(self, action, shown=None, evidence=None):
        op = frame.make(action)  # the frame's own entry check first: what is no request asks the game nothing
        if op.kind not in WATCHED:
            return super().do(action, shown, evidence)
        before = operationcheck.state(self)
        name = can_of(action)
        given, again = mask(before)["can"], situation(before)
        check = {
            "frame": self.frames,
            "asked": action,
            "operation": op.kind,
            "can": given[name] if given and name else None,
            "situation": again[name] if again and name else None,
            "windows": before["windows"],
            "map_open": before["map"]["open"] or before["map"]["choosing_sector"],
            "jumping": before["jumping"],
            "enemy": bool(before.get("enemy") and before["enemy"]["hostile"] and not before["enemy"]["destroyed"]),
        }
        saved, request = operationcheck.save_file(self.game), frame.Request(self, op, evidence=evidence)
        check["rules"] = request.rules  # the situations it came to ask
        try:
            check["result"] = request.perform(shown)
        except frame.NotShown:
            raise
        except ActionError as error:
            after = operationcheck.state(self)
            marks = decline_marks(action, before, after) if error.turned is not None else ()
            operationcheck.refused(check, error, before, after, saved, self.game, marks=marks)
            check["formula"] = said(op)
            if disagrees(check):
                check["unlike"] = ["situation disagrees"]
            if check["declined"] and op.kind in ("weapon_power", "drone_power") and not action["on"]:
                check.setdefault("unlike", []).append("the power-off click cannot decline")
            self.checks.append(check)
            raise
        except Exception as error:
            check["fault"] = f"{type(error).__name__}: {error}"
            self.checks.append(check)
            raise
        check["formula"] = said(op)
        situation_differs = disagrees(check)
        check["unlike"] = unlike(action, before, self.observe(), check["result"])
        if situation_differs:
            check["unlike"].append("situation disagrees")
        self.checks.append(check)
        return check["result"]


def disagrees(check):
    """The second writing of the situation against the `can` the bot is given, and, where the request came to
    ask it (an own reason to refuse comes first), against the answer: refused for it exactly where it is false.
    A state from which it cannot be told disagrees with any answer. A success whose state shows otherwise
    (unlike) disagrees too."""
    if check.get("unlike"):
        return True
    if can_of(check["asked"]) is None:
        return False
    if check["situation"] is None or check["situation"] != check["can"]:
        return True
    return bool(check["rules"]) and check["situation"] == (check.get("refused") == "situation")


def fixture_of(args):
    """What the run writes into the game, named as the module text says; None for nothing."""
    fixture = {
        "give": [thing for thing in args.give.split(",") if thing],
        "battery": args.battery,
        "start_battery": args.start_battery,
    }
    return {name: value for name, value in fixture.items() if value} or None


def conditions_of(args, fixture):
    return {
        "tool": "gearcheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": fixture is not None,
        "fixture": fixture,
        "bot": gear_driver.GearDriver.name,
        **{key: value for key, value in vars(args).items() if key != "name"},
    }


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="201-201")
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--give", default="")
    parser.add_argument("--battery", action="store_true")
    parser.add_argument("--start-battery", type=int, default=0)
    parser.add_argument("--display", type=int, default=77)
    parser.add_argument("--max-decisions", type=int, default=20000)
    # fixed before the run and written into its manifest: what it asks, the counts that decide it,
    # and when it stops
    operationcheck.criterion(parser)
    return parser.parse_args(argv)


def main():
    args = arguments()
    numbers = operationcheck.looking(args)
    if not args.name.startswith("g1-") or "/" in args.name:
        sys.exit("gearcheck: a run name of its own, starting with g1-")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"gearcheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
    }
    fixture = fixture_of(args)
    conditions = conditions_of(args, fixture)
    record = {"name": args.name, "conditions": conditions, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {}
    if args.difficulty:
        start["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced:
        start["advanced"] = args.advanced == "on"
    environment = Checked(args.name, args.display, mode=E.FAST, fixture=fixture, **start)
    operationcheck.run(
        environment,
        gear_driver.GearDriver,
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=partial(operationcheck.twice, fixture=environment.fixture) if args.twice else None,
    )


if __name__ == "__main__":
    main()
