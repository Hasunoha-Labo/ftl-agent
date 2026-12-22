"""Every operation a player's request can ask for, each a declaration on the frame (frame.py).

What is written per operation, and nowhere else: its own refusals in its own order (read from the
game's code: what the game would not take), the script of inputs, and what the state must show
afterwards. What is not written here: when to observe, how to send, what counts as refused, as a
fault or as declined, how many loops ran. That is the frame's.
"""

import copy
import json
import struct
from dataclasses import dataclass
from typing import ClassVar

from . import shape
from .bars import DRONES, WEAPONS, Bars
from .frame import (
    ABSENT,
    HELD,
    ON_THE_WAY,
    OTHER,
    SEEN,
    Advance,
    Done,
    Gate,
    Hold,
    Operation,
    Plan,
    Read,
    Refusal,
    Refuse,
    Situation,
    carries,
    click,
    closed_up,
    key,
    leaves,
    loops,
    need,
    needed,
    operation,
    park,
    point,
    press,
    read,
    release,
    shows,
    swapped,
    traded,
)
from .shape import DRONE, STORE_COUNTED, STORE_REPAIRS, WEAPON
from .visible import (
    CREW_LISTS,
    DOORS,
    OWN_DRONE,
    OWN_WEAPON,
    STANDS,
    UNSELECTED,
    UNWORKABLE,
    at,
    closed_star_map,
    crew_way,
    doors_given,
    doors_seen,
    mind_rooms,
    shown_windows,
    store_asks,
    takes_bars,
    unselected,
)

MAP = ("map", "event")  # the state sections the travel and menu operations look at
TRAVEL = (*MAP, "player", "enemy")  # and what visible.refusal asks of them before the star map

# What an input turns over at once, field by field (each shown on the game unless said otherwise;
# frame.py, `turns`).
# where inputs go, and whether the equipment screen is a tab of the window there: a window opened or closed
ROUTES = (".input.keys", ".input.clicks", ".input.rclicks", ".equipment.way")


def ordered(value):
    """A reading as text for a message, its fields in one fixed order (the bridge's tables come in
    whatever order the embedded Lua walks them)."""
    return json.dumps(value, sort_keys=True)


@operation
@dataclass
class Choose(Operation):
    """Pick an option of the open event dialog with its number key, as a player does: the game's
    own ChoiceBox::KeyDown takes it (CommandGui::KeyDown hands keys to the dialog only if it is
    the first open window and the ship is not jumping). One key per request, and one per dialog of a
    decision: whatever dialog is open after it is another one (`names`), even when it reads the same.

    Three loops, and the choice is used in the first of them (read from the binary). The key sets the
    dialog's selectedChoice (0x4e5624); ChoiceBox::GetChoice alone takes it, closing the dialog and
    setting it back to -1 (0x4e5e18), and is reached from CommandGui::GetChoice alone, which only
    WorldManager::PauseLoop calls (0x63865c), once a loop in which the game is paused
    (CommandGui::IsPaused; CApp::OnLoop 0x41bec8-0x41bf10), as the bridge keeps it and as an open
    dialog makes it. What can delay it is one thing: CommandGui::GetChoice gives -1 while the ship
    jumps (0x4f87c2), and a ship that jumps takes no key in the first place (key_goes). UpdateLocation
    in the same PauseLoop (0x638976) opens the next dialog. The two loops after are the game's and
    the recorded runs': the number is part of what a run is (loops draw from the generator)."""

    choice: int
    kind = "choose"
    result = SEEN
    sees = ("event",)
    names: ClassVar[dict] = {"choice": "option"}
    refuses = ("disabled",)

    def request(self, raw):
        yield Situation("choose")
        options, index = raw["event"]["options"], self.choice
        yield Refuse("disabled", not options[index]["enabled"] and f"option {index} is disabled")
        return Plan(
            [
                # ChoiceBox::KeyDown takes the key less "1" (0x4e55f1) and sets selectedChoice, which
                # the state does not collect: the key turns over nothing in it
                key(code=ord("1") + index, to="choice", needs=[need(f".event.options[{index}]", enabled=True)]),
                read("choice", want={"selected": index}),
                loops(3),
                read("choice", want={"selected": -1}),
            ],
            sections=("event",),
        )


@operation
@dataclass
class CloseWindows(Operation):
    """Close a window (the leave-crew dialog, the store, the star map, the ship screens: the first of
    these in the game's order, visible.escape_closes) with Escape, as a player would. -> how many
    Escapes it pressed: 0 when there was nothing to close. One Escape per request: how many windows
    one Escape closes only the game says, and the loops of a request are planned before its first
    input (in every recorded use, 105, one Escape left nothing open). What is still open afterwards
    the next observation shows.

    A deliberate exception to doing what the game would: with an event dialog in front there is nothing to close,
    also where a store stands open behind it, which the screen does not show (visible.shown_windows). The game's
    own Escape would close that store (visible.ESCAPE_ORDER), and no request may say by what comes of it that
    there is one.

    Nor with the star map in front of a store that stands open, which the screen does not show either: the Escape
    is given as for the map alone, the game closes the store and leaves the map (0x4fd6b0 comes ahead of 0x4fd712),
    and the answer is the same, one Escape. So what must have closed is something of what the game has open, shown or
    not. (Shown on the game once, by a tool: the leave-crew question open, the store's own key under it, for which the
    environment binds none, and Yes, 0x4fe318, which asks for no window. No request reaches it. Read and not made: an
    event that opens a store (UpdateLocation, 0x6333ea) in the very loop the question is opened, whose pause comes a
    loop late (0x4fed03), would do without the key.)"""

    kind = "close_windows"
    result = SEEN
    sees = (*MAP, "shop")  # a store window open is held to there being a store (shape._places)
    holds = ("closed",)

    @staticmethod
    def open_now(raw):
        # the sector choice stands on an open map only: StarMap::Close takes both flags down (0x614df3,
        # 0x614df7), and Escape asks for bOpen alone (0x4fd712)
        world = raw["map"]
        return [window for window in shown_windows(raw) if window != "choice"], world["open"]

    def request(self, raw):
        windows, self.star_map = self.open_now(raw)
        self.had = raw["windows"], self.star_map
        if (not windows and not self.star_map) or "gameover" in windows:
            return Done(0)  # nothing left to close, or the run has ended
        yield Situation("close")
        return Plan(
            [
                key(
                    code=27,
                    to="escape",
                    # what it closes is the first of these in the game's order (visible.escape_closes)
                    needs=[
                        needed(".windows", raw["windows"]),
                        need(".map", open=self.star_map, waiting=raw["map"]["waiting"]),
                        need("", gameover=False),
                    ],
                    turns=(
                        ".windows[*]",
                        *MAP_CLOSES,
                        *((".special.leave_crew",) if "leave_crew" in windows else ()),
                    ),
                    opens="top_window",
                ),
                loops(3),
            ],
            sections=MAP,
        )

    def after(self, raw, _got):
        left = raw["windows"], raw["map"]["open"]
        yield Hold("closed", left == self.had and f"Escape closed nothing: windows {left[0]}, star map {left[1]}")
        return 1


def f32(number):
    """A number rounded to single precision (a float of the game's, sent with fewer digits)."""
    return struct.unpack("f", struct.pack("f", number))[0]


KEY_PRESSED = f32(0.15)  # the float SystemBox::KeyDown stores to keyPressed (0x57b613)
# What a power key turns over: of the system's own entry and of the reactor, what a bar moved is (and
# the battery's share: read from PowerManager, not shown on the game); and the marks every key leaves
# on its box, a key up also on the reactor (declined_key_marks).
MOVED = ("power", "effective_power", "functioning", "battery_power")
REACTOR = (".player.reactor.used", ".player.reactor.available", ".player.reactor.battery")
KEY_MARKS = (".player.power_marks.boxes[*].key_pressed",)
KEY_UP_MARKS = (".player.power_marks.boxes[*].warning", ".player.power_marks.failed_powerup")
# and besides: the engines' evasion and whether the JUMP button counts them as working; which weapon
# the weapons or the drones key's walk powers (the game picks it); for a drone sent out, sent_out.
# What the game's own update of everyone aboard may change (ShipManager::UpdateCrewmembers 0x4c63d0, which it runs
# once a loop of game time and once more, paused or not, as it places a drone aboard, ShipManager::PowerDrone
# 0x4c7933): one step of every member of the ship's list (CrewMember::OnLoop 0x486fd0, CrewDrone's 0x435000), and
# whatever that step brings to its end. Read from the binary, each group with what writes it. Read only, not brought
# about on the game: a door forced, a skill gained, a Crystal's lockdown and its charge, an intruder's ion damage, the
# death of a boarding drone of the enemy's, a member gone to another ship by teleporter, the sensors' rooms, a member
# that starts on a door or leaves it. Brought about (seed 301, a system repair drone's key in the frame before a
# walker's door is held, and in the one before it is let go): the hold of a door, which the allowance did not name.
# A field is named as the state has it (shape.CREW marks with "?" one a member may lack: attacked_door, ability), and
# one that changes inside is named field by field (frame.lua, turned_over).
CREW_STEP = tuple(name for name in shape.CREW if name not in ("id", "skills") and not name.endswith("?"))
CREW_UPDATE = (
    # a member's step: it walks, is healed or hurt, learns, starts and stops what it does (OnLoop; the repair, the
    # fight and the sight of the rooms: 0x4828e0, CheckFighting 0x483850, SetRoomBlackout 0x4c6a2f)
    *(f".player.crew[*].{field}" for field in (*CREW_STEP, "at_goal", "intruder")),
    ".player.crew[*].skills[*]",
    # the door it begins to break down, or no longer does: its step looks for a new goal (UpdateMovement 0x487ca3,
    # GetNewGoal 0x486ef3, which sets blockingDoor and the target at 0x48513d-0x48514c)
    ".player.crew[*].attacked_door",
    # a Crystal's charge, which its own step adds to (CrystalAlien::OnLoop 0x4880e0-0x48810f) up to what it needs
    *(f".player.crew[*].ability.{field}" for field in ("charge", "ready")),
    ".player.rooms[*].blacked_out",
    # a death, or a member gone to another ship, is taken out of the list (0x487a27-0x487bbb; the erasing 0x4c66de):
    # the ones after it move up, under its place every field is another's (the door one breaks and the ability one
    # has are there or not, as a whole), and the boxes, the selection and the crew screen's rows name places;
    # a drone's death marks the drone, ours or one that boarded us (Drone::SetDestroyed 0x440fd0: 0x43520d).
    # Brought about (cand-sp-all, seed 314): one dismissed stays in the list, dead, until game time passes or this
    # update runs; a drone's key then closed the list up under a Crystal and three rows.
    ".player.crew[*]",
    ".player.crew[*].ability",
    *(f".input.{members}[*].id" for members in ("crew_boxes", "selected_crew")),
    ".crew_screen.rows[*].id",
    *(f".player.{field}" for field in ("crew_count", "player_crew_count", "player_crew_aboard", "intruders")),
    *(f".{ship}.drones[*].{field}" for ship in ("player", "enemy") for field in ("dead", "destroyed_timer")),
    # who mans a system and who stands in its room (0x4c641c, 0x4c6c9a), and what hangs on it
    *(f".player.systems[*].{field}" for field in ("manned", "occupied", "effective_power", "functioning")),
    *(f".player.{field}" for field in ("evasion", "sensors[*]")),
    *(f".jump_key.{field}" for field in ("engines", "pilot")),
    # a repair, the bars it gives back (ShipSystem::PartialRepair 0x64ba60, CheckForRepower 0x64b730, the reactor's
    # PowerManager::IncreasePower 0x644d30), and sabotage and the bars it takes (DamageOverTime 0x64b680, AddDamage
    # 0x649610, of shields 0x645490, weapons 0x652df0 and drones 0x6407d0: the last two power off what they hold)
    *(f".player.systems[*].{field}" for field in ("repair_progress", "damage_progress", "health")),
    *(f".player.systems[*].{field}" for field in ("max_power", "power", "battery_power", "bonus_power")),
    *REACTOR,
    ".player.power_marks.failed_powerup",
    ".player.weapons[*].powered",
    ".player.drones[*].powered",
    ".space.drones[*].powered",
    # a fire put out (Fire::Repair 0x499800) and a breach sealed (Repairable::PartialRepair 0x49b960)
    *(f".player.rooms[*].{field}" for field in ("fires", "breaches")),
    *(f".player.systems[*].{field}" for field in ("on_fire", "breached")),
    # what a member does to the room it is in: a Zoltan's death, an ion intruder (GetRoomDamage 0x481090, 0x434ce0;
    # DamageArea 0x4c6991, ShipSystem::IonDamage 0x64bb90), a Crystal's lockdown (ActivatePower 0x487f9f)
    ".player.systems[*].ion_locks",
    # doors broken and locked down (Door::ApplyDamage), and doors walked through: one held open for a walker
    # (Door::FakeOpen 0x498470, from the step at 0x487828 and from GetNewGoal 0x4853f1) or let go (FakeClose
    # 0x498530, from 0x487a50 and 0x48502d), each of which starts the door's picture (Animation::Start 0x5a1580,
    # StartReverse 0x5a16f0: the frame it stands at and the three flags, not the time it has run)
    *(f".player.doors[*].{field}" for field in ("open", "forced_open", "locked_down")),
    *(f".player.doors[*].{field}" for field in ("fake_open", "frame", "anim.done", "anim.running", "anim.reverse")),
)
FLIES = ("powered", "deployed", "in_view", "space", "position.x", "position.y")


def sent_out(item, flying, aboard):
    """What sending a drone out changes besides its power (DroneSystem::PowerDrone 0x6410c2, a drone that is not
    deployed): a part is used and it is no longer destroyed; of one that flies (its entry of the space's list), its
    place and the ship whose space it is in, and the generator where its first goal is drawn (PickDestination); of
    one that goes aboard, what CrewMember::Restart 0x483300 and the room it is put in write to its entry of the crew,
    and the update of everyone aboard that comes with it. A drone of each of the two kinds was shown."""
    return (
        *(f"{item}.{field}" for field in ("deployed", "dead")),
        *(f".space.drones[{n}].{field}" for n in flying for field in FLIES),
        *(CREW_UPDATE if aboard else ()),
        ".player.drone_parts",
        ".rng",
    )


POWERED_WITH = {
    "engines": (".player.evasion", ".jump_key.engines"),
    "weapons": (".player.weapons[*].powered", ".player.power_marks.weapons_battery"),
    "drones": (
        ".player.drones[*].powered",
        *(path.replace("[0]", "[*]") for path in sent_out(".player.drones[0]", [0], True)),
        ".player.power_marks.drones_battery",
    ),
}


def declined_key_marks(before, after, system, up):
    """The state `before` a power key with what the game writes for a key that moves no bar taken
    from `after` (read from the binary; collected as player.power_marks, never shown to the bot):
    the system box's keyPressed set to 0.15 (SystemBox::KeyDown, every key); for a key up also its
    warning started (SystemBox::MouseClick), the reactor's failedPowerup set (PowerManager::
    IncreasePower 0x644d30) and, for weapons or drones, the battery power still to hand out set to
    0 (WeaponSystem::ForceIncreasePower 0x653197, DroneSystem::PowerDrone). A mark that changed in
    any other way is left as it was, so that the comparison shows it."""
    expected = copy.deepcopy(before)
    marks, now = expected["player"]["power_marks"], after["player"]["power_marks"]
    for box, later in zip(marks["boxes"], now["boxes"], strict=False):
        if box["system"] == system and later["system"] == system:
            if f32(later["key_pressed"]) == KEY_PRESSED:
                box["key_pressed"] = later["key_pressed"]
            if up and later["warning"]:
                box["warning"] = True
    if up:
        if now["failed_powerup"]:
            marks["failed_powerup"] = True
        battery = {3: "weapons_battery", 4: "drones_battery"}.get(system)
        if battery and now[battery] == 0:
            marks[battery] = 0
    return expected


def formula_keys(player, system, up, keys):
    """What the formula says each of so many keys of a system leaves, one after the other: its bars and which
    weapons or drones are on, None from the first it does not determine on."""
    model, out = Bars(player, system), []
    for _ in range(keys):
        known = model.key(up) is not None and (not out or out[-1] is not None)
        out.append({"bars": model.bars, "on": model.on} if known else None)
    return out


def formula_slot(player, system, slot):
    """Whether the formula says the own key of an unpowered weapon or drone powers it (None: not determined)."""
    return Bars(player, system).slot(slot)


@operation
@dataclass
class Power(Operation):
    """Bring a system's power to `level` the way a player does: its own key once per bar up, its
    un_ key once per bar down (SystemBox::KeyDown; the environment's settings bind the un_ keys,
    Game.settings). -> the power the game then gives the system: the level asked for, or the level
    reached when a key on the way moved no bar (a partial change is not a refusal). Done as it stands, with
    no input, when that is its level already.

    A bar is what the game counts as one: of the reactor, of the battery, or given by a crew member
    (`bars`). With the reactor full a key up takes the battery's, and a key down gives the battery's
    back first (PowerManager::IncreasePower 0x644d07, DecreasePower 0x644c0c).

    Whether a bar can move only the game says (shields take two bars a key, the weapons key walks the
    unpowered weapons), but for the systems that take none (visible.takes_bars), which are refused before
    any input. The game's rules as a formula (bars.py) are held beside its answer, key by key ("formula").
    So every key is watched, and a key that
    moves no bar and turns no weapon or drone on or off (un_weapons can turn one off whose bars are
    all a crew member's, WeaponSystem::ForceDecreasePower 0x653007) is shown to have been declined:
    the whole raw state after it (everything collected, hidden values included; no loop runs) equals the state right
    before it, apart from what the game writes for a declined key (declined_key_marks). When the
    first key is the declined one the request is refused (reason "power"). One key may move more
    than one bar: the script ends at the level. A key that moves the bars the other way is a fault at
    that key.

    The keys planned are those to what the system can hold: no increase takes the bars past its
    `capacity` (powerState.second bounds them in both ForceIncreasePower 0x649570 and RawIncreasePower
    0x64b480), and none below 0. A level past either is asked as the end it can come to, and from that
    end as one key, which the game declines."""

    system: int
    level: int
    kind = "power"
    result = SEEN
    names: ClassVar[dict] = {"system": "system"}
    plain: ClassVar[dict] = {"level": "a number of bars"}
    refuses = ("no_bars",)
    holds = ("formula",)
    declined_as = "power"

    @staticmethod
    def bars(system):
        """The bars a system has, as the game counts them (ShipSystem::IncreasePower 0x64b5b4 and
        ForceIncreasePower 0x64957b: powerState.first, iBonusPower, iBatteryPower). lua/readings.lua,
        bars, is the same sum read from the game."""
        return system["power"] + system["bonus_power"] + system["battery_power"]

    def request(self, raw):
        system, level = self.system, self.level
        found = [s for s in raw["player"]["systems"] if s["id"] == system]  # one (Request.locate)
        now = self.bars(found[0])
        if level == now:
            return Done(now)
        yield Refuse("no_bars", not takes_bars(found[0]) and f"system {system} takes no power bars")
        self.up = up = level > now
        yield Situation("power_up" if up else "power_down")
        name = "medbay" if found[0]["name"] == "clonebay" else found[0]["name"]  # SystemBox::KeyDown names it so
        hotkey = name if up else f"un_{name}"
        place = raw["player"]["systems"].index(found[0])
        turns = (
            *(f".player.systems[{place}].{moved}" for moved in MOVED),
            *REACTOR,
            *KEY_MARKS,
            *(KEY_UP_MARKS if up else ()),
            *POWERED_WITH.get(name, ()),
        )
        # the box a system's key works is the one of the system of that name (SystemBox::KeyDown)
        bar = [need(f".player.systems[{place}]", id=system, name=found[0]["name"], subsystem=False)]
        steps = []
        level = min(max(level, 0), found[0]["capacity"])
        self.keys = max(1, abs(level - now))
        moves = {"bars": "up" if up else "down"}
        # The power key changes bars immediately. CombatControl updates an armed system cursor
        # on its next paused loop. Finish that update before another request can use the old cursor.
        cursor = raw.get("special", {}).get(name) if name in ("teleporter", "mind") else None
        for number in range(1, self.keys + 1):
            if steps:  # the level may be there already
                steps.append(read("power_reached", ends=True, system=system, level=level, up=up))
            watch = ("system_power", {"system": system})
            steps.append(key(hotkey, needs=bar, turns=turns, watch=watch, moves=moves, name=f"key{number}"))
            if cursor and cursor["armed"]:
                steps.append(loops(1))
        self.expected = formula_keys(raw["player"], system, up, self.keys)
        return Plan(steps)

    def formulas(self, got, pressed):
        """What each key left held against the formula (None: not determined by what is shown)."""
        for number in range(1, pressed + 1):
            says, shows = self.expected[number - 1], got[f"key{number}"]["after"]
            shows = {"bars": shows["bars"], "on": list(shows["on"])}
            why = f"key {number} of system {self.system}: the formula says {ordered(says)}, the game {ordered(shows)}"
            yield Hold("formula", says is not None and says != shows and why)

    def after(self, _raw, got):
        pressed = max(number for number in range(1, self.keys + 1) if f"key{number}" in got)
        yield from self.formulas(got, pressed)
        return got[f"key{pressed}"]["after"]["bars"]

    def marks(self, before, after):
        return declined_key_marks(before, after, self.system, self.up)

    def declined(self, inputs, _raw, got):
        yield from self.formulas(got, inputs + 1)
        if inputs == 0:
            return Refusal("power", f"system {self.system}: the game moved no bar")
        return Done(got[f"key{inputs + 1}"]["after"]["bars"])


# ---- the weapons' and the drones' boxes ----

# an armed weapon takes the right click
ARMED = (".input.armed_slot", ".input.armed", ".input.rclicks")


def declined_slot_marks(before, after, system):
    """The state `before` a slot's own key with what the game writes for one that powers nothing taken from
    `after` (read from the binary): whatever was armed is disarmed (SelectArmament 0x593028, before it asks
    anything), the reactor's failedPowerup set, the battery power still to hand
    out set to 0. A mark that changed in any other way is left as it was, so that the comparison shows it."""
    expected = copy.deepcopy(before)
    if after["input"]["armed_slot"] == -1 and after["input"]["rclicks"] == "ship":
        if before["input"]["rclicks"] == "disarm":
            expected["input"]["rclicks"] = "ship"
        expected["input"]["armed_slot"] = -1
        if before["input"]["armed_slot"] != -1 and after["input"]["armed"] is False:
            expected["input"]["armed"] = False
    # CombatControl::KeyDown calls DisarmTeleporter after the drone slot key (0x4f7ce1).
    tele = expected.get("special", {}).get("teleporter")
    if (
        system == DRONES
        and tele
        and after["special"]["teleporter"]["room"] == -1
        and after["special"]["teleporter"]["mode"] == 0
    ):
        tele.update(room=-1, mode=0)
    marks, now = expected["player"]["power_marks"], after["player"]["power_marks"]
    if now["failed_powerup"]:
        marks["failed_powerup"] = True
    battery = {WEAPONS: "weapons_battery", DRONES: "drones_battery"}[system]
    if now.get(battery) == 0:
        marks[battery] = 0
    return expected


# Why a slot's own key powers nothing is one reason, "power" (SlotPower); the game says which on its screen, in a
# warning the observation does not have. What the observation has of each, in the order the game asks
# (WeaponControl::SelectArmament 0x592f20, DroneControl::SelectArmament 0x512890):
#   the missiles        `missiles` against the weapon's own need (0x593082). Told whole, for a slot's own key.
#   the drone parts     `drone_parts`, and the drone's `deployed`. Told whole.
#   the system's lock   the system's `ion_locks` and `hack`. Told whole ("locked" where it is the right click's).
#   the system's bars   the item's `power` and `bonus_power`, the system's bars and `max_power` (0x5930c0). Told but
#                       for a bar of the battery's that a loaded game left to hand out (a run of ours loads none).
#                       The warnings that tell a system too small, damaged or full apart (0x5930f2, 0x5931aa,
#                       0x593237) are not in it.
#   the reactor's bars  `reactor`, the battery's bars in it (PowerManager). Told whole but for the same bar.
#   nothing to deploy   whether there is a ship before us, and its shields' second layer; not the rest of what the
#   against             drone itself asks (Drone::CanBeDeployed and its target), nor the warning (0x512a07, 0x512ab8,
#                       0x512ad3). Not told whole.
#   being rebuilt       the drone's `destroyed_timer`, above nothing: the pixels of the bar in its box. Told but
#                       for the last quarter of a second of it, when the bar has no pixel left and only the box's
#                       colour, which is not given, says it still (visible._own_drones).


class SlotPower(Operation):
    """What the weapons' and the drones' own power requests share: power the one in a slot on with its own key
    (the slot's: WeaponControl::SelectArmament 0x592f20, DroneControl::SelectArmament 0x512890), off with the
    right click on its box (CombatControl::MouseRClick hands it to ArmamentControl::RButton, which calls
    DeselectArmament for the box under the pointer). -> whether it is powered then. Done as it stands, with no
    input, when it is so already.

    Whether the key powers it only the game says (its bars, the reactor's, the missiles and drone parts, a drone
    being rebuilt or with nothing to be sent out against): the key is watched, and one that powers nothing is
    shown to have been declined (reason "power"). The formula (bars.py) is held beside the game's answer. The
    right click takes the power of any powered one whose system is not locked, which the screen shows: refused
    before any input ("locked": ShipSystem::GetLocked 0x649e80)."""

    result = HELD
    plain: ClassVar[dict] = {"on": "a switch"}
    refuses = ("locked",)
    holds = ("formula",)
    declined_as = "power"
    of = None  # "weapon" or "drone"
    system = None  # its system's id

    def with_it(self, _raw, _item):
        """What else the power of one changes."""
        return ()

    def request(self, raw):
        slot, on, of = self.slot, self.on, self.of
        if raw["player"][f"{of}s"][slot]["powered"] == on:
            return Done(on)
        yield Situation(f"{of}_power_{'on' if on else 'off'}")
        systems = raw["player"]["systems"]
        place = next((n for n, one in enumerate(systems) if one["id"] == self.system), -1)
        locked = systems[place]["ion_locks"] == -1 or systems[place]["ion_locks"] > 0 or systems[place]["hack"] > 1
        yield Refuse("locked", not on and locked and f"the {of}s' system is locked: the right click takes no power")
        item = f".player.{of}s[{slot}]"
        turns = (
            *(f".player.systems[{place}].{moved}" for moved in MOVED),
            *REACTOR,
            *ARMED,
            f"{item}.powered",
            ".player.power_marks.failed_powerup",
            f".player.power_marks.{of}s_battery",
            *self.with_it(raw, item),
        )
        tele = raw["special"]["teleporter"]
        if of == "drone" and on and tele and tele["room"] >= 0:
            turns += (".special.teleporter.room", ".special.teleporter.mode")
        stands = [need(item, slot=slot, powered=not on)]
        if on:
            self.expected = formula_slot(raw["player"], self.system, slot)
            watch = ("armament", {"kind": of, "slot": slot})
            return Plan(
                [
                    key(f"{of}{slot + 1}", needs=stands, turns=turns, watch=watch, name="key"),
                    read("armament", kind=of, slot=slot, want={"powered": True}),
                ]
            )
        return Plan(
            [
                point({f"{of}_box": slot}, loops=1, needs=stands),
                click("right", to=["ship", "disarm"], needs=stands, turns=turns),
                read("armament", kind=of, slot=slot, want={"powered": False}),
                park(),
            ]
        )

    def after(self, _raw, _got):
        if self.on:
            why = f"{self.of} {self.slot}: the formula says its key powers nothing, and the game powered it"
            yield Hold("formula", self.expected is False and why)
        return self.on

    def marks(self, before, after):
        return declined_slot_marks(before, after, self.system)

    def declined(self, _inputs, _raw, _got):
        why = f"{self.of} {self.slot}: the formula says its key powers it, and the game powered nothing"
        yield Hold("formula", self.expected is True and why)
        return Refusal("power", f"{self.of} {self.slot}: the game powered nothing")


@operation
@dataclass
class WeaponPower(SlotPower):
    """Power a weapon on or off (SlotPower)."""

    slot: int
    on: bool
    kind = "weapon_power"
    names: ClassVar[dict] = {"slot": "weapon"}
    of, system = "weapon", WEAPONS


@operation
@dataclass
class DronePower(SlotPower):
    """Power a drone on or off (SlotPower). One that is not out is sent out by its key and uses a drone part."""

    slot: int
    on: bool
    kind = "drone_power"
    names: ClassVar[dict] = {"slot": "drone"}
    of, system = "drone", DRONES

    def with_it(self, raw, item):
        """It is sent out; the lists it is in by its ship and its name, or as one of our drones aboard."""
        name, space, player = raw["player"]["drones"][self.slot]["name"], raw["space"]["drones"], raw["player"]
        flying = [n for n, one in enumerate(space) if one["owner"] == 0 and one["name"] == name]
        aboard = any(one["drone"] and one["owner"] == 0 for one in player["crew"])
        return sent_out(item, flying, aboard)


# what holding its fire clears of a weapon (ProjectileFactory::ClearAiming 0x450a30)
CLEARED = ("targets", "last_targets", "fire_when_ready")


def in_volley(weapon):
    """Whether the weapon is part-way through a volley: it holds targets, and fewer than a volley takes (each shot
    takes its own with it). The game then takes no aim for it: ProjectileFactory::Fire 0x4517c0 returns at once
    (0x45180a) with its targets as they were, though the click has disarmed the weapon and set its autofire
    (WeaponControl::Fire). What a volley takes is NumTargetsRequired's count (0x451190): the weapon's shots (numShots,
    the blueprint's: 0x4500a1), or of one that charges in levels its charge level, 1 at least. A beam holds its two
    points and takes one shot: never.
    Shown on the game: a run of the uniform bot that ended on it (cand-uni, seed 118: a burst of three, two left)."""
    takes = weapon["shots"] if weapon["charge_levels"] <= 1 else max(1, weapon["charge_level"])
    return 0 < weapon["targets"] < takes


VOLLEY = "weapon {} is part-way through its volley: the game takes no aim for it until the last shot is out"


@operation
@dataclass
class HoldFire(Operation):
    """Have a weapon hold its fire: its key, which arms the powered weapon and clears what it aims at
    (WeaponControl::SelectArmament -> ProjectileFactory::ClearAiming: the targets, those kept for autofire, the
    mark to fire when charged), then the right click that disarms it (CombatControl::MouseRClick). -> {"targets":
    how many targets it then has}: 0, but for a weapon that has fired part of a volley, which keeps them
    (ClearAiming leaves them while there are fewer than its next volley's shots).

    The right click takes the power of every weapon and drone whose box has the pointer by the game's last loop,
    wherever the pointer is then: so the pointer rests for one loop first (target `rest`), and no box may have
    it."""

    slot: int
    kind = "hold_fire"
    result = SEEN
    names: ClassVar[dict] = {"slot": "weapon"}
    refuses = ("unpowered", "hacked")

    def request(self, raw):
        slot = self.slot
        weapon = raw["player"]["weapons"][slot]
        yield Refuse("unpowered", not weapon["powered"] and f"weapon {slot} is unpowered: its key would power it")
        yield Refuse("hacked", weapon["hack"] > 1 and f"weapon {slot} is hacked: its key arms nothing")
        yield Situation("hold_fire")
        ready = need(f".player.weapons[{slot}]", shown_as={"hack": ">1"}, slot=slot, powered=True, hack=False)
        cleared = [f".player.weapons[{slot}].{what}" for what in CLEARED]
        return Plan(
            [
                point({"rest": "right"}, loops=1, needs=[ready]),
                key(f"weapon{slot + 1}", needs=[ready], turns=(*ARMED, *cleared)),
                read("aiming", want={"armed": slot}),
                click("right", to=["ship", "disarm"], needs=[ready, need(".input", armed_slot=slot)], turns=ARMED),
                read("aiming", want={"armed": -1}),
                park(),
            ]
        )

    def after(self, raw, _got):
        return {"targets": raw["player"]["weapons"][self.slot]["targets"]}
        yield


@operation
@dataclass
class AimSelf(Operation):
    """Aim a bomb at a room of our own ship: point at the room, the weapon's key, one loop in which the game takes
    the room under the pointer as the armed bomb's (CombatControl::CanTargetSelf, selectedSelfRoom), the click
    (CombatControl::SelectTarget hands the point to WeaponControl::Fire on our own ship), with force_autofire
    held for it as for an enemy room (Aim). -> True. The room selected, and after the click what the weapon took:
    its targets in that room of our ship and its autofire.

    Whether force_autofire is held is decided at the click, from the game's autofire flag read then (lua/frame.lua,
    STEP.click; the same for Aim). With three weapon slots or more that flag is the button on the screen, which the
    observation gives; a ship with fewer has the flag without the button (visible: autofire_button None), so there
    the input hangs on a value the bot is not shown."""

    slot: int
    room: int
    autofire: bool = True
    kind = "aim_self"
    result = HELD
    names: ClassVar[dict] = {"slot": "weapon", "room": "player_room"}
    plain: ClassVar[dict] = {"autofire": "a switch"}
    refuses = ("not_bomb", "unpowered", "hacked", "volley")

    def request(self, raw):
        slot, room = self.slot, self.room
        weapon = raw["player"]["weapons"][slot]
        kind = weapon["type"]
        yield Refuse("not_bomb", kind != "BOMB" and f"weapon {slot} is a {kind}: only a bomb aims at our own ship")
        yield Refuse("unpowered", not weapon["powered"] and f"weapon {slot} is unpowered: its key would power it")
        yield Refuse("hacked", weapon["hack"] > 1 and f"weapon {slot} is hacked: its key arms nothing")
        yield Refuse("volley", in_volley(weapon) and VOLLEY.format(slot))
        yield Situation("aim_self")
        auto = self.autofire is not False
        cleared = [f".player.weapons[{slot}].{what}" for what in CLEARED]
        fires = (*ARMED, *cleared, *(f".player.weapons[{slot}].{took}" for took in ("target_ship", "autofire")), ".rng")
        ready = need(
            f".player.weapons[{slot}]", shown_as={"hack": ">1"}, slot=slot, type="BOMB", powered=True, hack=False
        )
        return Plan(
            [
                point({"player_room": room}, loops=1, needs=[ready]),
                key(f"weapon{slot + 1}", needs=[ready], turns=(*ARMED, *cleared)),
                read("self_aiming", want={"armed": slot}),
                loops(1),
                read("self_aiming", want={"armed": slot, "room": room}),
                click(autofire=auto, needs=[ready, need(".input", armed_slot=slot)], turns=fires),
                read("self_targets", slot=slot, room=room, want={"fired": True, "as_asked": True, "autofire": auto}),
                park(),
            ]
        )

    def after(self, _raw, _got):
        return True
        yield


class Reorder(Operation):
    """What the weapons' and the drones' own order requests share: the one in a box of the ship view dragged onto
    another one's box, as a player does, which changes the two over (ArmamentControl::MouseMove swaps the one
    dragged with the one in each box the pointer comes to that holds one, WeaponSystem::SwapWeapons,
    DroneSystem::SwapDrones). The press takes hold of the box under the pointer (ArmamentControl::LButton
    0x4de5b0), the next loop that finds another box under the pointer changes the two over and holds it at its new
    place (MouseMove 0x4df2e0), the release lets go (LButtonUp 0x4df220). CrewControl::LButtonUp runs first:
    with no door or crew box at the drop and no additive selection, it clears the old crew selection. The
    armament boxes lie outside the ship and select no new member (0x50e190-0x50e1e1). -> the names in
    their order then. Done as it stands, with no input, when the two are one.

    The drag starts once the pointer is more than 6 points from where it rested, so two loops find it at rest on
    the box first (ArmamentControl::MouseMove takes the last point as where a drag starts only while none runs).
    The boxes show the list again once a loop has run without a drag (WeaponControl::OnLoop)."""

    result = HELD
    of = None  # "weapon" or "drone"

    def request(self, raw):
        slot, to, of = self.slot, self.to, self.of
        if slot == to:
            return Done(self.order(raw))
        yield Situation(f"reorder_{of}")

        def holds(box, *, dragging, left=-1):
            return carries("armament_drag", {"box": box, "dragging": dragging, "left": left}, kind=of)

        mine = [need(f".player.{of}s[{slot}]", slot=slot)]
        others = [need(f".player.{of}s[{to}]", slot=to)]
        selected = raw["input"]["selected_crew"]
        removed = [f".input.selected_crew[{i}]" for i in range(len(selected))]
        return Plan(
            [
                point({f"{of}_box": slot}, loops=2, needs=mine),
                press(carries=holds(slot, dragging=False), needs=mine, begins=("armament_drag",)),
                point(
                    {f"{of}_drop": to},
                    loops=1,
                    parked=False,
                    needs=others,
                    carries=holds(to, dragging=True, left=slot),
                    then=[leaves("slot", swapped, "to")],
                ),
                release(carries=holds(-1, dragging=False), needs=others, turns=removed),
                *([read("crew_order", want={"selected": []})] if selected else []),
                read("armament_drag", kind=of, want={"dragging": False}),
                park(),
                loops(1),
                read("armament_shown", kind=of, want={"shown": True}),
            ]
        )

    def order(self, raw):
        return [one["name"] for one in raw["player"][f"{self.of}s"]]

    def after(self, raw, _got):
        return self.order(raw)
        yield


@operation
@dataclass
class ReorderWeapon(Reorder):
    """Change two weapons over (Reorder): the key of a weapon is its place."""

    slot: int
    to: int
    kind = "reorder_weapon"
    names: ClassVar[dict] = {"slot": "weapon", "to": "weapon"}
    of = "weapon"


@operation
@dataclass
class ReorderDrone(Reorder):
    """Change two drones over (Reorder)."""

    slot: int
    to: int
    kind = "reorder_drone"
    names: ClassVar[dict] = {"slot": "drone", "to": "drone"}
    of = "drone"


CARGO = ("cargo", "over_capacity")  # plain boxes (EquipmentBox::IsCargoBox): any weapon or drone
SYSTEM_OF = {"weapon": WEAPONS, "drone": DRONES}  # the slots of a system, which keep their items packed
MOVED_ITEM = ("holds", "name")


def takes(source, target):
    """Whether a box takes what another holds, by the rule with which the game marks every other box blocked
    (Equipment::OnLoop 0x51c260): a weapon where CanHoldWeapon says so, a drone where CanHoldDrone does (a weapon
    or drone slot its own kind; a cargo box or the over-capacity box, 0x515920 and 0x515960, when it is empty or
    holds that kind); an augment where CanHoldAugment does (an augment box) and the box is empty; and, whatever
    they hold, between two cargo boxes (the over-capacity box one of them) and between the over-augment box and an
    augment slot."""
    thing, there, kind = source.get("holds"), target.get("holds"), target["kind"]
    if kind in CARGO:
        return source["kind"] in CARGO or (thing in SYSTEM_OF and there in (None, thing))
    if kind in ("augment", "over_augment") and thing == "augment":
        return there is None or "over_augment" in (source["kind"], kind)
    return thing == kind


def equipped(rows, place, other):
    """The boxes of the equipment screen after one's item is moved onto another (Equipment::MouseUp 0x51c5a0): into
    an empty one, else the two items change places. The weapon and drone slots keep their items packed (an item
    taken out closes the gap, WeaponSystem::RemoveWeapon; one put into an empty slot goes after the others,
    AddWeapon 0x6540e0), and the augment slots show the ship's list, in the order of the names."""
    out = traded(*MOVED_ITEM)(rows, place, other)
    for kind in (*SYSTEM_OF, "augment"):
        slots = [place for place, row in enumerate(out) if row != OTHER and row["kind"] == kind]
        items = [{name: out[slot].get(name) for name in MOVED_ITEM} for slot in slots]
        items = [item for item in items if item["holds"] is not None]
        if kind == "augment":
            items.sort(key=lambda item: item["name"].encode())
        items += [dict.fromkeys(MOVED_ITEM)] * (len(slots) - len(items))
        for slot, item in zip(slots, items, strict=True):
            out[slot] = {**out[slot], **item}
    return out


def boxes_of(raw):
    """The boxes of the equipment screen as the rows of their table (visible.TABLES, box)."""
    fields = ("id", "kind", "slot", *MOVED_ITEM)
    return [{name: box.get(name) for name in fields} if box["drawn"] else OTHER for box in raw["equipment"]["boxes"]]


def equips(raw, kinds):
    """What a move on the equipment screen turns over at once, by the kinds of the two boxes: the boxes, and of a
    system's slots the ship's list (a whole entry that comes or goes, every field of one that another takes the place
    of), the system's power and what is armed; and a drone of ours that is taken out of its slot is out no longer
    (DroneSystem::DroneRemoval 0x640dd0: one aboard is then dead in the crew's list, CrewDrone::SetDeployed)."""
    player = raw["player"]
    out = [f".equipment.boxes[*].{name}" for name in MOVED_ITEM]
    for kind, fields in (("weapon", shape.WEAPON), ("drone", shape.DRONE)):
        if kind not in kinds:
            continue
        place = next(n for n, one in enumerate(player["systems"]) if one["id"] == SYSTEM_OF[kind])
        out += [f".player.{kind}s[*]", f".aside.{kind}s[*]", *(f".player.{kind}s[*].{field}" for field in fields)]
        out += [*(f".player.systems[{place}].{moved}" for moved in MOVED), *REACTOR, *ARMED]
        out += [f".player.power_marks.{kind}s_battery"]
    if "drone" in kinds:
        flying = [n for n, one in enumerate(raw["space"]["drones"]) if one["owner"] == 0]
        aboard = [n for n, one in enumerate(player["crew"]) if one["drone"] and one["owner"] == 0]
        out += [f".space.drones[{n}].{name}" for n in flying for name in ("powered", "deployed", "in_view")]
        out += [f".player.crew[{n}].dead" for n in aboard]
    return tuple(out)


def moved_offers(shop, before, after):
    """The price the game already gave each carried item follows it to its new box. Only changed
    boxes acquire a price or lose one. Moving gear can also change which sale items fit."""
    if not shop["here"]:
        return {}, []

    def item(row):
        return (row["holds"], row["name"])

    prices = {item(row): offer.get("price") for row, offer in zip(before, shop["sell"], strict=True) if row != OTHER}
    changed = {
        n: prices.get(item(b))
        for n, (a, b) in enumerate(zip(before, after, strict=True))
        if a != OTHER and b != OTHER and item(a) != item(b)
    }

    def free(rows, kind):
        return any(row != OTHER and row["kind"] in (kind, "cargo") and row["holds"] is None for row in rows)

    fits = {kind for kind in ("weapon", "drone") if free(before, kind) != free(after, kind)}

    def augments(rows):
        return [row["name"] for row in rows if row != OTHER and row["kind"] == "augment" and row["holds"]]

    had, have = augments(before), augments(after)
    lights = []
    for box in shop["boxes"]:
        if not box["on_sale"]:
            continue
        if box["kind"] == "augment":
            # A store can sell an augment below three installed, and a duplicate only if it stacks.
            # The blueprint decides stacking; the light already shown rules out impossible transitions.
            for stacks in (False, True):
                was = len(had) < 3 and (stacks or box["name"] not in had)
                now = len(have) < 3 and (stacks or box["name"] not in have)
                if was == box["lit"] and was != now:
                    lights.append(f".shop.boxes[{box['id']}].lit")
                    break
        elif box["kind"] in fits and box["lit"] == free(before, box["kind"]):
            lights.append(f".shop.boxes[{box['id']}].lit")
    return changed, [*(f".shop.sell[{n}].price" for n in changed), *lights]


@operation
@dataclass
class Equip(Operation):
    """Move what is in a box of the equipment screen onto another box, by the game's own drag: the press takes hold
    of the item (Equipment::MouseClick), the next loops mark the boxes that take it not and select the one under
    the pointer, if it does (Equipment::OnLoop, MouseMove), the release moves it there or changes the two items
    over (MouseUp). -> what is then in which box (id, name).

    The screen is brought before the player first where it is not shown: with its key (ship_inv), closed again with
    Escape, or, where a window it is a tab of is open, with a click on its tab, and the tab shown before is clicked
    again after. Opening it, or the tab there and back, leaves in the game besides the move a request for its
    automatic save (visible.ROUTES, equipment_screen)."""

    source: int
    target: int
    kind = "equip"
    result = HELD
    sees = ("player", "space", "shop")
    names: ClassVar[dict] = {"source": "box", "target": "box"}
    refuses = ("same_box", "empty", "blocked")
    holds = ("moved", "closed")

    def request(self, raw):
        yield Situation("equip")
        boxes, way = raw["equipment"]["boxes"], raw["equipment"]["way"]
        one, two = boxes[self.source], boxes[self.target]
        yield Refuse("same_box", self.source == self.target and "the source and the target are the same box")
        what = f"{one['kind']} box {one['slot']}"
        yield Refuse("empty", one.get("holds") is None and f"{what} holds nothing")
        why = f"{two['kind']} box {two['slot']} does not take the {one.get('holds')} {one.get('name')}"
        yield Refuse("blocked", not takes(one, two) and why)
        # where the screen is, and what brings it there and back
        place = "ship_screens" if way == "key" else raw["input"]["clicks"]
        open_, close = (), ()
        self.windows, self.way = list(raw["windows"]), way
        before = boxes_of(raw)
        self.then = equipped(before, self.source, self.target)
        self.prices, offers = moved_offers(raw["shop"], before, self.then)
        route = {"turns": (".windows[*]", *ROUTES), "opens": "equipment_screen"}
        if way == "key":
            calm = [needed(".windows", []), need(".map", open=False), need(".equipment", way="key")]
            over = [needed(".windows", ["equipment", "ship"]), need("", gameover=False)]
            open_ = [key("ship_inv", needs=calm, **route), loops(2), read("equipment_tab", want={"shown": True})]
            close = [key(code=27, to="escape", needs=over, **route), loops(2)]
        elif way == "tab":
            tab = (yield Read("equipment_tab"))["tab"]
            if place == "store":
                route["turns"] = (*route["turns"], ".shop.tab")
            there = [need(".equipment", way="tab")]
            open_ = [
                point({"window_tab": "equipment"}, loops=1, to=place, needs=there),
                click(to=place, needs=there, **route),
                read("equipment_tab", want={"shown": True}),
                park(),
                loops(2),
            ]
            back = [need(".equipment", way="shown")]
            close = [
                point({"window_tab": tab}, loops=1, to=place, needs=back),
                click(to=place, needs=back, **route),
                read("equipment_tab", want={"shown": False, "tab": tab}),
                park(),
                loops(2),
            ]

        def holds(box, *, selling=False, **more):
            held = {"dragging": True, "box": self.source, "selling": selling, **more}
            return carries("equipment_drag", held, box=box)

        here = [need(".equipment", way="shown")]
        drop = {"selected": self.target, "blocked": False}
        free = carries("equipment_drag", {"dragging": False}, box=self.target)
        return Plan(
            [
                *open_,
                point({"equipment_box": self.source}, loops=1, to=place, needs=here),
                press(carries=holds(self.source), to=place, needs=here, begins=("equipment_drag",)),
                point(
                    {"equipment_box": self.target},
                    loops=2,
                    parked=False,
                    to=place,
                    needs=here,
                    carries=holds(self.target, **drop),
                ),
                release(
                    carries=free,
                    to=place,
                    needs=here,
                    turns=[*equips(raw, {one["kind"], two["kind"]}), *offers],
                    then=[leaves("source", equipped, "target")],
                ),
                park(),
                loops(1),
                read("equipment_shown", want={"shown": True}),
                *close,
            ]
        )

    def after(self, raw, _got):
        now = boxes_of(raw)
        yield Hold("moved", now != self.then and f"the move left {ordered(now)}, not {ordered(self.then)}")
        for n, price in self.prices.items():
            yield Hold(
                "moved",
                raw["shop"]["sell"][n].get("price") != price and f"the sale price did not follow the item to box {n}",
            )
        windows, way = list(raw["windows"]), raw["equipment"]["way"]
        yield Hold("closed", (windows, way) != (self.windows, self.way) and f"the move left {windows}, the way {way}")
        return [[box["id"], box["name"]] for box in now if box != OTHER and box["name"]]


@operation
@dataclass
class Aim(Operation):
    """Fire a weapon at an enemy room the way a player does: point at the room, the weapon's key
    (WeaponControl::SelectArmament, as a player's 1-4), one loop in which CombatControl::
    UpdateAiming puts the aiming point in the room, the click (CombatControl::SelectTarget hands
    the points to WeaponControl::Fire), with force_autofire held for the click when `autofire`
    differs from the autofire button (WeaponControl::Fire gives the weapon the button's state
    flipped by it). A beam takes two clicks, the first in `room`, the second one loop after the
    pointer has gone to `to_room`: the beam runs from the first point toward it as far as its
    length (CombatControl::CalculateSecondary), in whatever room that is. Before each click the
    game's own state is held against what was asked: the weapon armed, the room selected, the
    click going to the ship; and right after the click that fires, what the weapon took (its
    targets in the room asked, or a beam's two points, the first as clicked and the second where the
    game had put it right before the second click; its autofire). -> True."""

    slot: int
    room: int
    autofire: bool = True
    to_room: int | None = None
    kind = "aim"
    result = HELD
    names: ClassVar[dict] = {"slot": "weapon", "room": "enemy_room", "to_room": "enemy_room"}
    plain: ClassVar[dict] = {"autofire": "a switch"}
    sees = ("player", "enemy")
    refuses = ("no_enemy", "unpowered", "hacked", "volley", "beam")

    def request(self, raw):
        slot, room, to_room = self.slot, self.room, self.to_room
        enemy = raw["enemy"]  # there is one: its rooms were given (Request.locate)
        yield Refuse("no_enemy", (not enemy["hostile"] or enemy["destroyed"]) and "no hostile enemy ship")
        weapon = raw["player"]["weapons"][slot]
        yield Refuse("unpowered", not weapon["powered"] and f"weapon {slot} is unpowered: its key would power it")
        # WeaponControl::SelectArmament arms nothing then (read from the binary)
        yield Refuse("hacked", weapon["hack"] > 1 and f"weapon {slot} is hacked: its key arms nothing")
        yield Refuse("volley", in_volley(weapon) and VOLLEY.format(slot))
        beam = weapon["type"] == "BEAM"
        yield Refuse(
            "beam",
            beam and (to_room is None or to_room == room) and "a beam is drawn from one room to another: give to_room",
        )
        yield Refuse("beam", not beam and to_room is not None and "to_room is for beams")
        yield Situation("aim")
        auto = self.autofire is not False
        # the click hands the weapon its targets and disarms it; WeaponControl::Fire draws from the generator
        cleared = [f".player.weapons[{slot}].{what}" for what in CLEARED]
        fires = (*ARMED, *cleared, *(f".player.weapons[{slot}].{took}" for took in ("target_ship", "autofire")), ".rng")
        # The game selects a room of a ship that is not cloaked or has crew of ours aboard, and a weapon
        # fires at a hostile one. The key arms the weapon of its slot: an unpowered one's powers it instead
        # (WeaponControl::SelectArmament 0x592f7c -> 0x593020), a hacked one's does nothing (0x592f99).
        sight = {"player_crew_aboard": True} if enemy["cloaked"] else {"cloaked": False}
        ship = need(".enemy", hostile=True, destroyed=False, **sight)
        ready = need(f".player.weapons[{slot}]", shown_as={"hack": ">1"}, slot=slot, powered=True, hack=False)
        aimed = [ship, ready, need(".input", armed_slot=slot)]
        steps = [
            point({"enemy_room": room}, loops=1, needs=[ship, ready]),
            # its key clears what it aimed at before (WeaponControl::SelectArmament 0x5932c8)
            key(f"weapon{slot + 1}", needs=[ship, ready], turns=(*ARMED, *cleared)),
            read("aiming", want={"armed": slot}),  # a weapon its key did not arm is not clicked for
            loops(1),
            read("aiming", want={"armed": slot, "room": room}),
        ]
        if beam:
            steps += [
                click(needs=aimed, turns=fires),  # the beam's first point
                read("aiming", want={"points": [{"room": room}]}, name="first"),
                point({"enemy_room": to_room}, loops=1, parked=False, needs=aimed),
                read("aiming", want={"armed": slot, "room": to_room}, name="second"),
            ]
        steps += [
            click(autofire=auto, needs=aimed, turns=fires),
            read(
                "weapon_targets",
                slot=slot,
                room=room,
                using={"first": "first", "second": "second"} if beam else None,
                want={"fired": True, "as_asked": True, "autofire": auto},
            ),
            park(),
        ]
        return Plan(steps)

    def after(self, _raw, _got):
        return True
        yield


# the selected crew members: one that comes or goes, and which one a place holds
SELECTED = tuple(f".input.selected_crew[*]{of}" for of in ("", ".ship", ".id", ".away"))


CREW_KEYS = 8  # crew1-8


def crew_named(crew):
    """A crew member (its raw row) as the observation's `input` names one: the ship whose list holds it, and its
    place in that."""
    return {"ship": CREW_LISTS.index(crew.rows), "id": crew.place}


def crew_box(raw, crew):
    """The place in the crew list on the screen (from 1) of one of ours, by its raw row; None for one without a
    box."""
    boxes = raw["input"]["crew_boxes"]
    return next((n + 1 for n, box in enumerate(boxes) if box == crew_named(crew)), None)


def left_alone(crew, member):
    """What an order turns over at once of the member it is given to: one that was breaking a door down no longer
    is. CrewMember::MoveToRoom 0x4855e0, once it has a slot and a path (0x485758), takes the member's target away
    and forgets the door in its way unless the new path begins at it (SetCurrentTarget 0x48575f, blockingDoor
    0x485786), and the state names that door only while it is both (observe.lua, attacked_door). An order the game
    does not take returns before that (0x485740): it changes none of it (`marks`). Of that member alone, and only
    where the state of the request names a door.
    Shown on the game: three runs of the uniform bot that ended on it (cand-uni: seeds 90, 151, 158)."""
    if member.get("attacked_door") is None:
        return {}
    return {"turns": (f"{crew}.attacked_door",), "marks": ()}


@operation
@dataclass
class Move(Operation):
    """Send a crew member (the bot names it by the handle it was given) to a room of the ship it
    stands in, the way a player does: point at the room, the crew member's key (crew1-8, in the order
    of the crew boxes on screen; CrewControl::KeyDown selects that one alone), the right click
    (CrewControl::RButton -> ShipManager::CommandCrewMoveRoom).
    The game chooses the slot. -> True. At each input the game's own state must agree: the box,
    the selection, no door under the pointer (a right click would work the door), the room and
    the ship the right click would order for; and right after it the slot the order gave.

    A changed set of anonymous destination marks on this ship shows that the order was taken. The
    marks include the number drawn on each tile. Compare the picture just before the click with the paused picture after
    the pointer is parked. Equal marks mean "the order changed nothing that is shown" (refused: order).
    This covers a member already bound for the requested room, a member stunned at its slot, a room
    full by the game's slot marks, and no path. The crew key may have selected the member in every
    case. Its private slot is checked at the click and goes into the record's evidence.

    MoveToRoom (0x4855e0) checks its slot even if the member is still walking out of the room it
    stands in. The stun check is within half a pixel of the slot (0x4855f9); the full-room check
    counts slots reserved by incoming members, including a mind-controlled enemy on our side;
    FindPath can return distance -1. The picture identifies no holder of a mark, so does not settle
    these cases before the click.

    What the right click touches that the collector does not hold, taken or not (CommandGui::
    RButtonDown 0x4fad70), and why none of it can be told later. CrewControl::RButton sets
    CrewControl::selectedRoom to -1 (0x50c457): read by RButton and OnTouch, and written first by
    CrewControl::MouseMove in every loop (0x50f001); the script reads the room the click would order
    for in the loop it is given. CombatControl::MouseRClick (0x4f7b90) disarms whatever was armed: the
    weapon, teleporter, mind control or hacking armed keeps the click from the crew, and the
    situation refuses (rclick_goes); with nothing armed ArmWeapon(-1) and the aiming points emptied
    are what they were, WeaponControl::RButton (0x5967d0) writes the armed slot -1, no armed weapon
    and the two bytes of its box that only StatusColor draws by, and ArmamentControl::RButton, as
    SystemControl::RButton, acts on a box the pointer is over, which it is not: it is on the room
    (the game's own selection, read back)."""

    crew: int
    room: int
    slot: object = ABSENT
    kind = "move"
    result = SEEN
    names: ClassVar[dict] = {"crew": "crew", "room": ("room", "crew")}
    plain: ClassVar[dict] = {"slot": "refused whatever it is"}
    refuses = ("slot", "crew", "no_key")
    declined_as = "order"

    def request(self, raw):
        crew, room = self.crew, self.room
        yield Refuse("slot", self.slot is not ABSENT and "a player cannot choose the slot; the game does")
        member = at(raw, crew)
        # (CrewMember::GetControllable 0x48ec70). It is on one of the ships: the room is one of that ship's
        cannot = member["owner"] != 0 or member["dead"] or not member["controllable"]
        yield Refuse("crew", cannot and "the crew member cannot be ordered")
        stands = member["on_ship"]
        on_player = STANDS[stands] == "player"
        yield Situation("move" if on_player else "move_aboard")
        mine, number = crew_named(crew), crew_box(raw, crew)
        yield Refuse(
            "no_key",
            (number is None or number > CREW_KEYS) and f"the crew member has no crew key (crew list place {number})",
        )
        # the crew key is counted by the boxes on the screen; CrewControl selects a member that can be
        # ordered, and orders the selected ones that stand on the ship the pointer is on (RButton 0x50c430)
        able = need(crew, owner=0, dead=False, controllable=True, on_ship=stands)
        box = needed(f".input.crew_boxes[{number - 1}]", mine)
        picked = needed(".input.selected_crew", [mine])
        bound = {"room": room, "ship": stands}
        return Plan(
            [
                # CrewControl takes an enemy room from the one CombatControl found on the loop before
                point({"player_room": room}, loops=1, needs=[able, box], name="pointed")
                if on_player
                else point({"enemy_room": room}, loops=2, for_crew=True, needs=[able, box], name="pointed"),
                read("crew_box", number=number, want=mine),
                key(f"crew{number}", needs=[able, box], turns=SELECTED),
                read("crew_order", want={"selected": [mine], "door": False, "room": room, "player_ship": on_player}),
                # The private watch verifies this member's slot immediately. The parked loop draws the public marks.
                click(
                    "right",
                    needs=[able, box, picked],
                    **left_alone(crew, member),
                    watch=("crew_slot", mine),
                    asked=bound,
                    name="order",
                ),
                read("crew_slot", **mine, want=bound),
                park(picture=True),
            ],
            order_ship=STANDS[stands],
        )

    def after(self, _raw, _got):
        return True
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("order", "the order changed nothing that is shown")
        yield


class ActivateSystem(Operation):
    """Press a system activation key. Its handler may leave a disabled or active system alone."""

    system = None
    extra_turns = ()
    box = None
    hotkey = None
    active = "on"
    result = HELD
    declined_as = "inactive"

    def request(self, raw):
        yield Situation(self.kind)
        place = next(i for i, system in enumerate(raw["player"]["systems"]) if system["id"] == self.system)
        path = f".player.systems[{place}]"
        return Plan(
            [
                key(
                    self.hotkey or f"activate_{self.kind}",
                    needs=[need(path, id=self.system)],
                    turns=(
                        f"{path}.ion_locks",
                        f".special.{self.box or self.kind}.{self.active}",
                        f".special.{self.box or self.kind}.fill",
                        *self.extra_turns,
                    ),
                    watch=(self.kind, {}),
                    marks=[],
                ),
                loops(1),
                read(self.kind, want={"on": True}),
            ]
        )

    def after(self, _raw, _got):
        return True
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("inactive", f"the {self.kind} did not activate")
        yield


@operation
@dataclass
class Cloak(ActivateSystem):
    kind = "cloak"
    system = 10


@operation
@dataclass
class Battery(ActivateSystem):
    """The battery's key starts the system and adds its power to the reactor (0x63cfe0)."""

    kind = "battery"
    system = 12
    extra_turns = (".player.reactor.battery_max",)


@operation
@dataclass
class HackingPulse(ActivateSystem):
    kind = "hacking_pulse"
    system, box, hotkey, active = 15, "hacking", "start_hacking", "pulse"


class CursorKey(Operation):
    """The system key toggles its cursor. The teleporter puts either cursor down on either key."""

    result = HELD
    declined_as = "inactive"
    box = "teleporter"
    reading = "teleport_mode"
    toggles = True
    mode = None
    hotkey = None
    changes = ()

    def request(self, raw):
        yield Situation(self.kind)
        was = raw["special"][self.box]["armed"]
        if was and not self.toggles:
            return Done(was)
        self.next_mode = 0 if was else self.mode
        return Plan(
            [
                key(
                    self.hotkey,
                    needs=[need(f".special.{self.box}", armed=was)],
                    turns=(
                        f".special.{self.box}.armed",
                        ".input.armed",
                        ".input.rclicks",
                        *self.changes,
                    ),
                    watch=(self.reading, {}),
                    marks=[],
                ),
                loops(1),
                read(self.reading, want={"armed": self.next_mode}),
            ]
        )

    def after(self, _raw, _got):
        return self.next_mode
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("inactive", f"the {self.box} cursor stayed the same")
        yield


@operation
@dataclass
class TeleportSendArm(CursorKey):
    kind = "teleport_send_arm"
    mode, hotkey = 1, "send_tele"


@operation
@dataclass
class TeleportReturnArm(CursorKey):
    kind = "teleport_return_arm"
    mode, hotkey = 2, "ret_tele"


@operation
@dataclass
class MindArm(CursorKey):
    kind = "mind_arm"
    box, reading, mode, hotkey = "mind", "mind_mode", 1, "mindControl"
    toggles = False
    changes = (".special.mind.room", ".special.mind.ship")


@operation
@dataclass
class MindDisarm(Operation):
    kind = "mind_disarm"
    result = HELD

    def request(self, _raw):
        yield Situation(self.kind)
        ready = need(".special.mind", armed=1)
        return Plan(
            [
                point({"rest": "right"}, loops=1, needs=[ready]),
                click("right", to="disarm", needs=[ready], turns=(".special.mind.armed", *ARMED)),
                read("mind_mode", want={"armed": 0}),
                park(),
            ]
        )

    def after(self, _raw, _got):
        return 0
        yield


class MindRoom(Operation):
    result = HELD
    declined_as = "inactive"
    refuses = ("room",)
    side = None

    def request(self, raw):
        yield Situation(self.kind)
        yield Refuse(
            "room",
            self.room not in (mind_rooms(raw, self.side) or ()) and "the mind control cursor cannot select that room",
        )
        ready = need(".special.mind", armed=1)
        return Plan(
            [
                point(
                    {f"{self.side}_room": self.room},
                    loops=1,
                    needs=[ready],
                    **({"for_mind": True} if self.side == "player" else {}),
                ),
                click(
                    needs=[ready],
                    turns=(
                        ".special.mind.armed",
                        ".special.mind.room",
                        ".special.mind.ship",
                        ".input.armed",
                        ".input.rclicks",
                        *SELECTED,
                    ),
                    watch=("mind_mode", {}),
                    marks=[],
                ),
                read("mind_marker", want={"room": self.room, "ship": int(self.side == "enemy")}),
                park(),
                loops(1),
                read("mind_mode", want={"armed": 0}),
            ]
        )

    def after(self, _raw, _got):
        return True
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("inactive", "the mind control cursor stayed armed")
        yield


@operation
@dataclass
class MindTarget(MindRoom):
    room: int
    kind, side = "mind_target", "enemy"
    names: ClassVar[dict] = {"room": "enemy_room"}


@operation
@dataclass
class MindTargetSelf(MindRoom):
    room: int
    kind, side = "mind_target_self", "player"
    names: ClassVar[dict] = {"room": "player_room"}


@operation
@dataclass
class HackingArm(CursorKey):
    kind = "hacking_arm"
    box, reading, mode, hotkey = "hacking", "hacking_mode", 1, "start_hacking"
    changes = (".special.hacking.room",)  # SetArmed(true) clears the old arrow (0x642585).


@operation
@dataclass
class HackingTarget(Operation):
    room: int
    kind = "hacking_target"
    names: ClassVar[dict] = {"room": "enemy_room"}
    result = HELD
    declined_as = "inactive"

    def request(self, raw):
        yield Situation(self.kind)
        ready = need(".special.hacking", armed=1)
        marker = self.room if any(s["room"] == self.room for s in raw["enemy"]["systems"]) else -1
        return Plan(
            [
                point({"enemy_room": self.room}, loops=1, needs=[ready]),
                click(
                    needs=[ready],
                    turns=(
                        ".special.hacking.armed",
                        ".special.hacking.room",
                        ".input.armed",
                        ".input.rclicks",
                        *SELECTED,
                    ),
                    watch=("hacking_mode", {}),
                    marks=[],
                ),
                read("hacking_marker", want={"room": marker}),
                park(),
                loops(1),
                read("hacking_mode", want={"armed": 0}),
            ]
        )

    def after(self, _raw, _got):
        return True
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("inactive", "the hacking cursor stayed armed")
        yield


@operation
@dataclass
class TeleportTarget(Operation):
    """Click the highlighted enemy room. The paused arrow shows a request awaiting unpause."""

    room: int
    kind = "teleport_target"
    result = HELD
    names: ClassVar[dict] = {"room": "enemy_room"}

    def request(self, raw):
        yield Situation(self.kind)
        mode = raw["special"]["teleporter"]["armed"]
        ready = need(".special.teleporter", armed=mode)
        return Plan(
            [
                point({"enemy_room": self.room}, loops=1, needs=[ready]),
                click(
                    needs=[ready],
                    turns=(
                        ".special.teleporter.armed",
                        ".special.teleporter.room",
                        ".special.teleporter.mode",
                        ".input.armed",
                        ".input.rclicks",
                        *SELECTED,
                    ),
                ),
                read("teleport_marker", want={"mode": mode, "room": self.room}),
                park(),
                loops(1),
                read("teleport_mode", want={"armed": 0}),
            ]
        )

    def after(self, _raw, _got):
        return True
        yield


@operation
@dataclass
class Lockdown(Operation):
    """The Crystal's lockdown, the way a player uses it: the crew member's key (the bot names the member by
    its handle; crew1-8, in the order of the crew boxes on screen), which selects that one alone, then the
    lockdown key. With it CrewControl::KeyDown calls ActivatePower on every selected member that is PowerReady
    (0x50de1d-0x50de39; CrystalAlien::PowerReady 0x48eb20: the charge at least the need). ActivatePower (0x488170)
    sets the charge to 0 and locks down the room the member stands in, on the ship its own pointer names
    (Ship::LockdownRoom 0x4aad00): shards from the member to the room's walls, its doors locked. -> {"room"}. The
    selection is then this member alone, as any crew key leaves it.

    The game asks of the member that it is not turned by mind control (its crew key then selects nobody,
    0x50dae6), has the ability and has it charged; not which ship it stands on, whether it is stunned, whether
    the room has doors, or whether a lockdown of the room is under way, and neither does this.

    Not asked for here: the lockdown by a member that waits for the clone bay. It keeps its box and the game
    takes both keys for it, but its selection falls away in the game's next loop (CrewControl::OnLoop
    0x50ca97): it works only with no loop between the keys, which is no player's input (ruled 2026-11-30). It has no
    handle (player.crew_waiting is seen, not named), so a request for it is NotShown."""

    crew: int
    kind = "lockdown"
    result = SEEN
    names: ClassVar[dict] = {"crew": "crew"}
    refuses = ("crew", "no_key", "no_ability", "not_ready")

    def request(self, raw):
        crew = self.crew
        yield Situation("lockdown")
        member = at(raw, crew)
        yield Refuse("crew", member["mind_controlled"] and "the crew member cannot be ordered")
        number = crew_box(raw, crew)
        # (before the ability: without a box it is not on the screen)
        yield Refuse(
            "no_key",
            (number is None or number > CREW_KEYS) and f"the crew member has no crew key (crew list place {number})",
        )
        ability = member.get("ability")
        yield Refuse("no_ability", ability is None and "the crew member has no ability to use")
        yield Refuse(
            "not_ready", not ability["ready"] and "the ability is not charged"
        )  # (no number: the bar is coarser)
        mine = crew_named(crew)
        able = need(crew, owner=0, dead=False, mind_controlled=False)
        ready = need(f"{crew}.ability", ready=True)
        box = needed(f".input.crew_boxes[{number - 1}]", mine)
        self.room = member["room"]
        return Plan(
            [
                read("crew_box", number=number, want=mine),
                read("lockdown", **mine, want={"room": self.room, "ready": True}, name="before"),
                key(f"crew{number}", needs=[able, box], turns=SELECTED),
                read("crew_selected", want=[mine]),
                key(
                    "lockdown",
                    needs=[able, ready, needed(".input.selected_crew", [mine])],
                    # ActivatePower draws from the generator for the sound it plays (0x4881f7)
                    turns=(
                        *(f"{crew}.ability.{field}" for field in ("ready", "charge")),
                        *(f".{ship}.doors[*].locked_down" for ship in STANDS.values()),
                        ".rng",
                    ),
                ),
                read(
                    "lockdown",
                    **mine,
                    using={"before": "before"},
                    want={
                        "more": True,
                        "own": True,
                        "closed": True,
                        "room": self.room,
                        "charge": 0,
                        "ready": False,
                    },
                ),
            ]
        )

    def after(self, _raw, _got):
        ship = STANDS.get(at(_raw, self.crew).get("on_ship"))
        return {"room": self.room if ship and _raw[ship].get("drawn") == "interior" else None}
        yield


# what Yes on the crew screen's confirmation turns over at once: the boxes and the counts of our crew, and the
# member killed, on whichever ship's list it is
DISMISSED = (
    ".equipment.way",  # Yes closes the priority popup that blocked the equipment tab
    *(f".crew_screen.{field}" for field in ("counted", "listed", "full", "over_full", "rows[*]")),
    *(f".crew_screen.rows[*].{field}" for field in ("ship", "id", "away", "name", "species")),
    # of one in neither ship's list: one that waited for the clone bay no longer does (Kill 0x483677), and one between
    # the ships, which may be selected, is dead
    ".input.crew_boxes[*].away",
    ".input.crew_boxes[*].health",
    ".input.selected_crew[*].away",
    # (CrewMember::Kill 0x4835e0)
    *(
        f".{ship}.crew[*].{field}"
        for ship in STANDS.values()
        for field in ("dead", "health", "controllable", "mind_controlled", "repairing", "fighting")
    ),
    *(f".{ship}.{field}" for ship in STANDS.values() for field in ("crew_count", "player_crew_count")),
)


def off_the_door(raw, row):
    """What Yes turns over besides, of the one killed: the game ends its target and its fight with it
    (CrewMember::Kill 0x48361e, 0x483630), so one that was breaking a door down no longer is. Only of the member
    the row names, and only where it breaks a door down in the state of the request. Shown on the game: the
    list-alone bot's run with every system given (cand-sp2-all, seed 314, decision 41), a Crystal shut in by a
    locked-down door and at it."""
    named = raw["crew_screen"]["rows"][row]
    if not named or named["ship"] not in STANDS:
        return ()
    ship, place = STANDS[named["ship"]], named["id"]
    breaks = raw[ship]["crew"][place].get("attacked_door") is not None
    return (f".{ship}.crew[{place}].attacked_door",) if breaks else ()


def let_go(raw):
    """What Yes may turn over besides, of the doors: the one killed may stand in a doorway, mid-walk, and the game lets
    that door go at once (CrewMember::Kill 0x48363c -> Door::FakeClose 0x498530). Only of a door the game holds open
    for a walker in the state of the request (fake_open; the game stands still from there to the click), and of it
    that hold and its picture started back (Animation::StartReverse 0x5a16f0; of one open by its setting too,
    Animation::Start 0x5a1580: the tracker's done, running and reverse, and the frame counted anew). Never a door's
    setting, and no door that was not held. Which member holds which door the state does not say: any held door of
    the two ships may be let go. The enemy's doors are read without their picture (observe.lua).
    Shown on the game: nine runs of the uniform bot that ended on it (cand-uni: seeds 11, 25, 28, 41, 49, 54, 60, 64,
    65), every one a held door, its done and reverse and its hold, or the hold alone."""
    parts = {"player": ("fake_open", "frame", "anim.done", "anim.running", "anim.reverse"), "enemy": ("fake_open",)}
    return tuple(
        f".{ship}.doors[{place}].{part}"
        for ship in STANDS.values()
        for place, door in enumerate((raw.get(ship) or {}).get("doors", ()))
        if door["fake_open"]
        for part in parts[ship]
    )


def emptied(rows, place):
    """The boxes of the crew screen with the one named gone: those after it have moved up (closed_up), and as
    there are always as many boxes, the last is empty or another's."""
    return [*closed_up(rows, place), OTHER]


@operation
@dataclass
class Dismiss(Operation):
    """Dismiss a crew member from the crew screen, the way a player does: the crew screen brought up by its key
    or its tab (unless it is open already), the delete button of the member's box, Yes on the game's confirmation,
    and Escape unless the screen stays locked. The bot names a row of the crew screen: anyone the game lists,
    aboard our ship, on the enemy's, or waiting for the clone bay. -> {"closed": whether the screen was closed}.

    What the game does (read from the binary): the delete button's click (CrewEquipBox::MouseClick 0x517da0, the
    button hovered, more than one of our crew) sets the box's bConfirmDelete; the next loop's render
    (CrewManifest::OnRender 0x5111c4-0x5112fb) takes it into confirmingDelete and opens the confirmation, which
    alone is handed the pointer while it is open; Yes (CrewManifest::MouseClick 0x510d70) kills the box's member
    (CrewEquipBox::RemoveItem 0x515e00 -> CrewMember::Kill), counts our crew anew (0x515e28) and lists the boxes
    anew. The game takes the member off the ship in its next unpaused loop. Escape closes the ship screens; with
    someone left for the last box they stay locked on the crew screen (TabbedWindow::OnLoop 0x586930).

    How many are left after it is one fewer than the game lists in the state of the request (crew_screen.listed,
    CrewMemberFactory::GetCrewList), and the first reading of the crew screen asks that as many are listed still.
    It is not taken from the game's own count there (crew_screen.counted): that one is of the last time it counted,
    and stands one above after an event that took a member (visible.py, player.crew_count). Yes makes the game count
    anew, so after it the two are the same. The bot is given the count, and not the list's number.
    With the count one above, the delete button takes the last member too, as the game's own does: the dismissal is
    done with nobody left, and once the game goes on it ends the run (CommandGui::CheckGameover 0x4f8d50, which
    returns at once while the ship screens are open).
    The count has been one above the list and never below it: of 310,578 recorded decisions 220 above and none
    below, no path found, not proved impossible.
    Not followed: what a saved game says of one killed and not yet taken off the ship (ShipManager::ExportShip
    0x4ca2fc, CrewMember::OutOfGame); the environment loads none."""

    row: int
    kind = "dismiss"
    result = HELD
    names: ClassVar[dict] = {"row": "crew_row"}
    holds = ("counted", "closed")

    # what the game's own path to the crew screen asks, by how it comes onto the screen (lua/readings.lua, crew_gate)
    ways: ClassVar[dict] = {
        "open": {"open": True, "tabs": True},
        "tab": {"open": False, "tabs": True, "tab": True},
        "key": {"goes": "ship", "open": False, "danger": False, "allowed": True},
    }

    def request(self, raw):
        way = crew_way(raw)
        yield Situation("dismiss", gate=way and Gate("crew_gate", {"rendering": True, **self.ways[way]}))
        row, before = self.row.place, raw["crew_screen"]
        self.left = before["listed"] - 1
        self.stays = self.left >= len(before["rows"])
        windows = ["crew", "ship"]  # the two are in front of every other (crew_way)
        shown = [needed(".windows", windows)]
        several = [*shown, need(".crew_screen", counted=True, shown_as={"counted": ">1"})]
        calm = [
            needed(".windows", []),
            need(".map", open=False, choosing_sector=False),
            need(".upgrade_button", active=True),
            need("", jumping=False, gameover=False),
        ]
        tabs = [needed(".windows", list(raw["windows"])), need(".crew_screen", locked=False)]
        bring = {
            "open": [],
            "key": [
                key("ship_crew", needs=calm, turns=(".windows[*]", *ROUTES), opens="crew_screen"),
                read("crew_screen", want={"open": True}, row=row),
                # CrewManifest::Open; the first loop opens the ship screens, the second turns them to it
                loops(2),
            ],
            "tab": [
                point({"crew_tab": True}, loops=1, to="ship_screens", needs=tabs),
                click(to="ship_screens", needs=tabs, turns=(".windows[*]", ".equipment.way"), opens="crew_screen"),
                read("crew_screen", want={"open": True}, row=row),
                loops(1),
            ],
        }[way]
        asking = {"open": True, "tabs": True, "counted": before["counted"], "asking": True}
        one_fewer = {"counted": self.left, "listed": self.left}
        return Plan(
            [
                *bring,
                read(
                    "crew_screen",
                    want={
                        "open": True,
                        "tabs": True,
                        "confirming": -1,
                        "dialog": False,
                        "asking": False,
                        "listed": before["listed"],
                    },
                    row=row,
                ),
                point({"crew_delete": row}, loops=1, to="ship_screens", parked=way != "tab", needs=several),
                click(to="ship_screens", needs=several, begins=("dismissal",)),
                read("crew_screen", want=asking, row=row),
                loops(1),  # its render opens the confirmation
                read("crew_screen", want={"confirming": row, "dialog": True, "counted": before["counted"]}, row=row),
                point({"crew_yes": row}, loops=1, to="ship_screens", parked=False, needs=several),
                click(
                    to="ship_screens",
                    needs=several,
                    turns=(*DISMISSED, *let_go(raw), *off_the_door(raw, row)),
                    then=[leaves("row", emptied)],
                ),
                read(
                    "crew_screen",
                    want={"confirming": -1, "dialog": False, "yes": True, "asking": False, **one_fewer},
                    row=row,
                ),
                park(),
                loops(1),  # TabbedWindow::OnLoop sets the lock anew
                read("crew_screen", want={"open": True, "tabs": True, "locked": self.stays}, row=row),
                *([] if self.stays else self.closing(windows)),
            ]
        )

    def closing(self, windows):
        return [
            key(
                code=27,
                to="escape",
                needs=[
                    needed(".windows", windows),
                    need(".map", open=False),
                    need(".crew_screen", locked=False, over_full=False),
                    need("", gameover=False),
                ],
                turns=(".windows[*]", *ROUTES),
                opens="crew_screen",
            ),
            read("crew_screen", want={"open": False, "tabs": False}, row=self.row.place),
            loops(2),
        ]

    def after(self, raw, _got):
        counted = raw["crew_screen"]["counted"]
        yield Hold("counted", counted != self.left and f"after the dismissal the game counts {counted} crew")
        opened = [window for window in raw["windows"] if window in ("crew", "ship")]
        yield Hold(
            "closed",
            opened != (["crew", "ship"] if self.stays else [])
            and f"after the dismissal these windows are open: {raw['windows']}",
        )
        return {"closed": not self.stays}


class Stations(Operation):
    """What the two keys of the crew's stations share (CommandGui::KeyDown 0x4fd754, 0x4fd8e5). The game asks
    nothing before it takes either but that the key goes to the ship's handlers, and answers with a message by
    the crew list (its own clock begins anew), which is all it shows of the stations: -> {"message": which of
    its texts it was}. Where the crew is sent the next observations show."""

    result = SEEN
    holds = ("answered",)
    hotkey = None
    answers = ()

    def orders(self, _raw):
        """What the key turns over at once of the crew it orders: nothing, of the key that orders nobody."""
        return ()

    def request(self, raw):
        yield Situation(self.kind)
        turns = (".crew_message", *self.orders(raw))
        return Plan(
            [
                key(self.hotkey, needs=[need("", jumping=False, gameover=False)], turns=turns),
                read("crew_message", want={"began": True}, name="message"),
            ]
        )

    def after(self, _raw, got):
        said = got["message"]["said"]
        yield Hold("answered", said not in self.answers and f"the game answered {said}")
        return {"message": said}


# ---- doors ----


def doors_gate(why, gate):
    """Where the rule refuses a door request for the doors system (`why`), the game's own answer
    (ShipManager::DoorsFunction 0x4ba9d0) must be the same."""
    if why in UNWORKABLE and gate["works"]:
        return f"the state says {why}, the game's own reading {ordered(gate)}"
    return None


DOORS_WORK = Gate("doors_work", {"works": True}, problem=doors_gate)


def doors_system(player):
    """What the game asks of the doors system before it works a door (visible.doors_block), as needs."""
    place = next(n for n, system in enumerate(player["systems"]) if system["id"] == DOORS)
    path = f".player.systems[{place}]"
    return [
        need(path, shown_as={"ion_locks": ">0", "hack": ">1"}, id=DOORS, functioning=True, ion_locks=False, hack=False),
        need(path, shown_as={"ion_locks": "=-1"}, ion_locks=False),
    ]


def moved_door(name, place="*"):
    """What a door worked turns over at once: its setting, and its picture started toward it from where it
    is (Door::Manipulate 0x498d30, Open 0x498c70, Close 0x498bb0)."""
    door = f".player.{name}[{place}]"
    return (f"{door}.open", f"{door}.frame", *(f"{door}.anim.{part}" for part in ("at", "done", "running", "reverse")))


@operation
@dataclass
class AllDoors(Operation):
    """Open or close all doors the way a player does: the doors system's "open" or "close" key
    (DoorBox::KeyDown 0x578380 takes it with its button lit and calls ShipManager::ManipulateAllDoors
    0x4b8d30, which asks DoorsFunction). What the game then does with each door is its own (Ship::
    ManipulateAllDoors 0x4a4c20) and is not predicted: the key may move no door, and only the doors' settings
    and pictures may change. -> {"before", "after"}: what is seen of the doors and the airlocks
    (visible.doors_seen: each one's setting, as far as it can be had, and its picture). The picture
    after is that of no loop since the key: the doors it works start moving from it."""

    open: bool
    kind = "all_doors"
    result = SEEN
    plain: ClassVar[dict] = {"open": "which of the two keys"}
    holds = ("doors_work",)

    def request(self, raw):
        yield Situation("open_all" if self.open else "close_all", gate=DOORS_WORK)
        button = "open" if self.open else "close"
        self.seen = doors_seen(raw)
        if all(door["setting"] is self.open for side in self.seen.values() for door in side):
            return Done({"before": self.seen, "after": self.seen})
        lit = need(".door_buttons", **{button: True})
        return Plan(
            [
                key(
                    button,
                    needs=[lit, *doors_system(raw["player"])],
                    turns=(*moved_door("doors"), *moved_door("airlocks")),
                )
            ]
        )

    def after(self, raw, _got):
        return {"before": self.seen, "after": doors_seen(raw)}
        yield


class ClickDoor(Operation):
    """What the two door requests share: click one door or airlock, as a player does: the pointer on it,
    one loop for the game to select it (CrewControl::MouseMove 0x50e920), the left click
    (CommandGui::LButtonDown 0x4fe230, LButtonUp 0x4facb0 -> CrewControl::LButtonUp 0x50e0e0 -> Door::
    Manipulate 0x498d30, which turns its setting, Door::bOpen, over). The request is the click; what it
    does to the door is the game's: a door drawn open only because crew walk through it has its setting
    closed, and the click sets it open. The setting is what the bot is given as `setting` wherever the
    request is taken. With an explicit open setting it is done without input if already there.
    Otherwise the watched click is taken whenever its reading shows the target.

    While crew are selected the game selects no door (0x50ea2b), and no key puts them down
    (CrewControl::ClearSelectedCrew is called from a touch alone, 0x4ff8e0): the left click where nothing
    is does (LButtonUp with no door and no crew box's button under the pointer, 0x50e190-0x50e1c8; it
    then selects the crew under the pointer, none). It is given where the pointer rests, when the game has
    found nothing there in the loop before it (lua/targets.lua, rest).

    The loops are the plan's: one before each click. The door's setting right after the click is held to
    be the other one. -> {"before", "after", "put_down"}: the door's {"setting", "drawn"} before any input and
    right after the click, and whether crew were put down for it. The picture after is the one the loop before the
    click left: the click starts the door's animation from it, and the next loop draws the first of it.

    Refused: "situation" (visible.refusal "door": the doors system not working, the left button going
    elsewhere, anything armed, the star map waiting); and the door the pointer would not select, one whose setting
    is not given, for what the bot is given of it (visible.unselected): "locked_down", "hacked", "unselected". What
    the game itself asks, in its own order (visible.selected), the conditions of the second click hold."""

    result = SEEN
    refuses = tuple(UNSELECTED)
    holds = ("doors_work",)
    declined_as = "door"
    plain: ClassVar[dict] = {"open": "the setting requested, if given"}
    rows = None  # the list the door is in

    def request(self, raw):
        place = getattr(self, self.kind)
        yield Situation("door", gate=DOORS_WORK)
        player = raw["player"]
        given = doors_given(raw)[self.rows][place]
        why = unselected(given)
        for reason, text in UNSELECTED.items():
            yield Refuse(reason, why == reason and text)
        self.place, self.seen = place, {name: given[name] for name in ("setting", "drawn")}
        if self.open is not None and given["setting"] is self.open:
            return Done({"before": self.seen, "after": self.seen, "put_down": False})
        target = {"open": not given["setting"] if self.open is None else self.open}
        address = {"list": self.rows, "place": place}
        path = f".player.{self.rows}[{place}]"
        calm = [need(".input", armed=False), *doors_system(player)]
        ready = [
            *calm,
            needed(".input.selected_crew", []),
            need(path, locked_down=False, forced_open=False, hacked=0),
        ]
        steps = []
        self.put_down = bool(raw["input"]["selected_crew"])
        if self.put_down:
            steps = [
                point({"rest": "left"}, loops=1, needs=calm),
                click(needs=calm, turns=SELECTED),
                read("crew_order", want={"selected": [], "door": False}),
            ]
        return Plan(
            [
                *steps,
                point({self.kind: place}, loops=1, needs=ready),
                click(needs=ready, turns=moved_door(self.rows, place), watch=("door", address), marks=(), asked=target),
                read("door", **address, want=target),
                park(),
            ]
        )

    def after(self, raw, _got):
        return {"before": self.seen, "after": doors_seen(raw)[self.rows][self.place], "put_down": self.put_down}
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("door", "the door stayed at the other setting")
        yield


@operation
@dataclass
class SaveStations(Stations):
    """Save the crew's stations: the slot each of our crew aboard our ship has reserved is its station, one
    elsewhere has none (ShipManager::SaveCrewPositions, 0x4b75a9-0x4b75fd). Of one who stands that is where it
    stands; of one who walks, where its order takes it."""

    kind = "save_stations"
    hotkey = "savePositions"
    answers = ("stations_saved",)


@operation
@dataclass
class ClickInnerDoor(ClickDoor):
    """Click a door between two rooms, by its place in the list given (ClickDoor)."""

    door: int
    open: bool | None = None
    kind = "door"
    names: ClassVar[dict] = {"door": "door"}
    rows = "doors"


@operation
@dataclass
class ReturnStations(Stations):
    """Send the crew to their saved stations: those aboard with a saved station to it, or to another slot of
    its room where it is taken; those aboard without one to the slot they have or the nearest free one
    (ShipManager::RestoreCrewPositions, which leaves out those turned by mind control, 0x4bed5c, and those not
    aboard, 0x4bedd4). With no station saved the key is taken all the same, and the message says so. "return_stations"
    says that a member has a station saved, and promises no arrival: the game says it on finding a
    saved room and slot, before it asks for the way there (0x4beeca-0x4beef0), which a closed path or a full
    room refuses (0x4858c2-0x485942)."""

    kind = "return_stations"
    hotkey = "loadPositions"
    answers = ("return_stations", "no_stations")

    def orders(self, raw):
        """The key orders each of ours aboard, and an order taken takes its member off the door it was breaking down
        (left_alone: CrewMember::RestorePosition has MoveToRoom's own end, 0x48597f and 0x4859a6, and
        RestoreCrewPositions calls MoveToRoom too, 0x4bef6e). Of those of ours the state of the request names a door
        of, and of no other. Shown on the game: a run of the uniform bot that ended on it (cand-uni2, seed 90)."""
        return tuple(
            f".player.crew[{place}].attacked_door"
            for place, member in enumerate(raw["player"]["crew"])
            if member["owner"] == 0 and member.get("attacked_door") is not None
        )


@operation
@dataclass
class ClickAirlock(ClickDoor):
    """Click an airlock, a door between a room and space, by its place in the list given (ClickDoor)."""

    airlock: int
    open: bool | None = None
    kind = "airlock"
    names: ClassVar[dict] = {"airlock": "airlock"}
    rows = "airlocks"


# ---- the upgrade screen ----

# what the ship button's own path asks (lua/readings.lua, upgrade_gate), where the bot is told it can upgrade
SHIP_BUTTON = Gate(
    "upgrade_gate", {"focus_open": 0, "leave_crew": False, "write_error": False, "jumping": False, "active": True}
)


SHIP_SCREENS = ("ship", "upgrades")  # the windows of an open upgrade screen (main.lua, WINDOWS)


class Purchase(Operation):
    """What the two purchases of the upgrade screen share. The way a player does it: the ship screens'
    key (the ship button's, with the same conditions, CommandGui::KeyDown), the system's box on the upgrade
    screen, Escape (it closes the ship screens the way ACCEPT does; closing the upgrade screen
    applies what is pending, Upgrades::Close 0x5897c0). The game charges the scrap and applies the
    level by its own rules. -> {"level": the new level, "paid": the scrap the game took}, checked
    against the price the observation showed, right after the click and once more before Escape
    applies it. Refused, before anything is pressed: "situation"
    (visible.upgrade_block: a window or the star map open, jumping, danger; held against the game's
    own reading of what its click path asks), "limit" (no next level), "scrap"."""

    result = HELD
    refuses = ("limit", "scrap")
    holds = ("closed", "one_system", "bought")
    at = None  # the target of the box pressed
    # ShipSystem::UpgradeSystem 0x649f50 (health: an undamaged one's; max_power: GetMaxPower reads the level), and
    # the price of the level after it
    applied = ("capacity", "max_power", "max_health", "health", "upgrade_cost")

    def offer(self, player):
        """-> the system's entries in the state (one, Request.locate), its level and
        the price of the next one (None: the screen shows none, the game sells no next level)."""
        found = [s for s in player["systems"] if s["id"] == self.system]
        return found, found and found[0]["capacity"], found and found[0].get("upgrade_cost")

    def request(self, raw):
        yield Situation("upgrade", gate=SHIP_BUTTON)
        system = self.system
        found, level, price = self.offer(raw["player"])
        yield Refuse("limit", price is None and f"level {level} is the limit: the game sells no next level")
        scrap = raw["player"]["scrap"]
        yield Refuse("scrap", price > scrap and f"too little scrap: {scrap} for a price of {price}")
        self.level, self.price, self.scrap = level, price, scrap
        box = {} if system is None else {"system": system}
        # the purchase waits on the screen, and the price shown is the next level's, until Escape applies it
        pending = self.pending(found, raw["player"])
        taken = {"open": True, "boxes": 1, "pending": 1, "scrap": scrap - price}
        # The ship screens' key opens them in no danger, over no window (CommandGui::KeyDown; SHIP_BUTTON is
        # the game's own reading of the same, taken right before it). The box sells the level after this one
        # at this price, with the scrap for it (UpgradeBox::MouseClick, ReactorButton::OnClick); Escape
        # closes the ship screens, with nothing above them, and that applies what waits.
        at, level_at = self.entry(found, raw["player"])
        calm = [
            needed(".windows", []),
            need(".map", open=False, choosing_sector=False),
            need(".upgrade_button", active=True),
            need("", jumping=False, gameover=False),
        ]
        shown = [needed(".windows", list(SHIP_SCREENS)), need(".map", open=False)]
        offered = [*shown, need(at, ["upgrade_pending"], **{level_at: level}, upgrade_cost=price)]
        bought = [*shown, need(at, **{level_at: level}, upgrade_pending=1), need(".player", scrap=scrap - price)]
        affordable = need(".player", scrap=scrap)
        return Plan(
            [
                key("ship_info", needs=calm, turns=(".windows[*]", *ROUTES), opens="ship_screens"),
                loops(2),
                read("upgrade_screen", want={"open": True}, **box),
                point(
                    {self.at: True if system is None else system},
                    loops=1,
                    to="ship_screens",
                    needs=[*offered, affordable],
                ),
                click(  # the scrap is taken at the click
                    to="ship_screens",
                    needs=[*offered, affordable],
                    turns=(".player.scrap", *pending),
                    begins=("upgrade_pending",),
                ),
                read("upgrade_screen", want=taken, **box),
                park(),
                loops(2),
                read("upgrade_screen", want=taken, **box),
                key(  # Upgrades::Close applies the level
                    code=27,
                    to="escape",
                    needs=[*bought, need("", gameover=False)],
                    turns=(*self.bought(found, raw["player"]), *pending, ".windows[*]", *ROUTES),
                    opens="ship_screens",
                ),
                loops(2),
            ]
        )

    def entry(self, found, player):
        """Where the state holds the thing bought, and its level in it."""
        return f".player.systems[{player['systems'].index(found[0])}]", "capacity"

    def bought(self, found, player):
        """Where the state holds what the level bought: in the system's own entry."""
        return [f".player.systems[{player['systems'].index(found[0])}].{field}" for field in self.applied]

    def pending(self, found, player):
        """Where the state holds what the press on the box leaves waiting, and the price it moves."""
        place = player["systems"].index(found[0])
        return [f".player.systems[{place}].{field}" for field in ("upgrade_pending", "upgrade_cost")]

    def after(self, raw, _got):
        system, level, price, scrap = self.system, self.level, self.price, self.scrap
        yield Hold("closed", raw["windows"] and f"the upgrade screen stays open after ACCEPT: {raw['windows']}")
        found, now, _ = self.offer(raw["player"])
        yield Hold("one_system", len(found) != 1 and f"after the purchase the state has {len(found)} systems {system}")
        paid = raw["player"]["scrap"]
        yield Hold(
            "bought",
            (now, paid) != (level + 1, scrap - price)
            and f"upgrade of {system}: level {level}->{now}, scrap {scrap}->{paid}, price {price}",
        )
        return {"level": now, "paid": price}


@operation
@dataclass
class Upgrade(Purchase):
    """Buy one level of a system (its id), through the upgrade screen (Purchase)."""

    system: int
    kind = "upgrade"
    names: ClassVar[dict] = {"system": "system"}
    at = "upgrade_box"


@operation
@dataclass
class UpgradeReactor(Purchase):
    """Buy one reactor bar, through the upgrade screen. -> {"level": the bar count, "paid"}."""

    kind = "upgrade_reactor"
    at = "upgrade_reactor"
    system = None  # the reactor is none

    def offer(self, player):
        reactor = player["reactor"]
        return [reactor], reactor["installed"], reactor.get("upgrade_cost")

    def entry(self, _found, _player):
        return ".player.reactor", "installed"

    def bought(self, _found, _player):
        return (".player.reactor.installed", ".player.reactor.max", ".player.reactor.available")

    def pending(self, _found, _player):
        return (".player.reactor.upgrade_pending", ".player.reactor.upgrade_cost")


# ---- the store ----


STORE_SEES = ("shop",)
STORE_WINDOWS = (".windows[*]", ".shop.tab", *ROUTES)


def store_button():
    """The steps that open the closed store with its STORE button, as a player does (the button's key,
    "store", is bound to nothing in the game's own settings): the store is there with its first tab, on the
    page it was left on (TabbedWindow::Open 0x585fa0), which no one sees while it is closed. One loop
    after it: the boxes set their lights and prices in their own loop, only while the store is open
    (StoreBox::OnLoop, RepairStoreBox::OnLoop)."""
    calm = [
        need("", jumping=False, gameover=False),
        need(".shop", here=True),
        need(".shop.button", active=True),
    ]
    return [
        point({"store_button": True}, loops=1, needs=calm),
        click(needs=calm, turns=STORE_WINDOWS, opens="store"),
        read("store_shown", want={"open": True, "tab": 0}),
    ]


@operation
@dataclass
class StoreOpen(Operation):
    """Open the store at this beacon with its STORE button. -> True."""

    kind = "store_open"
    result = HELD
    sees = STORE_SEES
    holds = ("opened",)

    def request(self, _raw):
        yield Situation("store_open")
        return Plan([*store_button(), park(), loops(1)], sections=STORE_SEES)

    def after(self, raw, _got):
        windows = raw["windows"]
        yield Hold("opened", windows != ["store"] and f"the STORE button was pressed, and open are {windows}")
        return True


def store_tab(windows, shown, tab, parked=True):
    """The steps that show a tab of the open store (0: buy, 1: sell) with its button, from the one shown."""
    stands = [needed(".windows", windows), need(".shop", tab=shown)]
    return [
        point({"store_tab": tab}, loops=1, to="store", parked=parked, needs=stands),
        click(to="store", needs=stands, turns=(".shop.tab", ".windows[*]", ".equipment.way"), opens="store_tab"),
        read("store_shown", want={"open": True, "tab": tab}),
    ]


# What a purchase turns over at the click that makes it, by the kind of box (read from the binary).
# Besides, of every kind: the scrap, the box's stock, and which boxes the game would light.
CREW_JOINS = (".player.crew[*]", ".rng")  # (a new member's looks are drawn)
BOX_FILLS = (".equipment.boxes[*].holds", ".equipment.boxes[*].name", ".shop.sell[*].price")
DRONE_JOINS = (".player.drones[*]", *CREW_JOINS, *BOX_FILLS)  # (a crew drone's body: ShipManager::CreateDrone 0x4c34b0)
# A system (ShipManager::AddSystem 0x4c40b0): a place at the end of the list, or the medbay's or clonebay's
# for the other, whose bars go back (0x4c4dd2, 0x4c4f2d); what bars the reactor and the battery give it. A
# member in that room is sent to a slot of it anew (0x4c4672, 0x4c4744). A drone system comes with a drone.
NEW_SYSTEM = (
    *("id", "name", "power", "capacity", "effective_power", "bonus_power", "battery_power", "health", "max_health"),
    *("repair_progress", "damage_progress", "ion_locks", "hack", "manned", "on_fire", "breached", "occupied"),
    *("functioning", "power_cap", "power_loss", "max_level", "upgrade_cost"),
)
SYSTEM_JOINS = (
    ".player.systems[*]",
    *(f".player.systems[*].{name}" for name in NEW_SYSTEM),
    *(f".player.reactor.{name}" for name in ("used", "available", "battery")),
    ".player.power_marks.boxes[*].system",
    ".player.power_marks.drones_battery",
    ".player.power_marks.failed_powerup",  # it asks for one bar, whether or not there is one (0x4c4573)
    ".player.rooms[*].system",
    ".player.crew[*].at_goal",
    *DRONE_JOINS,
)
BOUGHT = {
    "fuel": (".player.fuel",),
    "missiles": (".player.missiles",),
    "drone_parts": (".player.drone_parts",),
    "repair": (".player.hull",),
    "repair_all": (".player.hull",),
    "weapon": (".player.weapons[*]", ".aside.weapons[*]", ".rng", *BOX_FILLS),  # (a weapon's first state is drawn)
    "drone": DRONE_JOINS,
    "augment": BOX_FILLS,
    "system": SYSTEM_JOINS,
    "crew": (*CREW_JOINS, ".player.crew_count", ".player.player_crew_count"),
}


SWAPPED = {5: 13, 13: 5}  # the medbay and the clonebay, each of which takes the other's place


def resettled(raw, system):
    """What a medbay or a clonebay bought turns over besides, of those in its room: the game takes everyone aboard
    our ship whose room that is out of its slot and sends it to one of the room anew, wherever it stood
    (ShipManager::AddSystem, of systems 5 and 13 on the player's ship alone, 0x4c45c2-0x4c45d7: the members
    gathered at 0x4c465e-0x4c46bb, each sent by CrewMember::MoveToRoom with `force` at 0x4c4744; SystemStoreBox::
    Purchase calls AddSystem at the click, 0x56ceb7). An order the game takes ends what the member did to a door
    (left_alone), so one of them that was breaking a door down no longer is. The room is the one the system it
    replaces has; where it replaces none the room is the ship blueprint's to say and no state names it, and it is
    any room. Read from the binary and held by a stand-in state; not brought about on the game (a door of our own
    ship that will not open to one of ours, at a store)."""
    player = raw["player"]
    there = [room["id"] for room in player["rooms"] if room.get("system") == SWAPPED[system]]
    return tuple(
        f".player.crew[{place}].attacked_door"
        for place, member in enumerate(player["crew"])
        if member.get("attacked_door") is not None and (not there or member["room"] in there)
    )


def aboard(raw):
    """What the ship has of what a store sells one of, by its places: the things in its lists and in the boxes of
    the equipment screen, each with what a sale of it brings, the systems, and our own crew.
    (Of a box that is not drawn, none.)"""
    player = raw["player"]
    return {
        "weapons": [one["name"] for one in player["weapons"]],
        "drones": [one["name"] for one in player["drones"]],
        "boxes": [
            [box["kind"], box.get("holds"), box.get("name"), sold.get("price")] if box["drawn"] else [None] * 4
            for box, sold in zip(raw["equipment"]["boxes"], raw["shop"]["sell"], strict=True)
        ],
        "systems": [[one["id"], one["name"]] for one in player["systems"]],
        "crew": [[one["name"], one["species"]] for one in player["crew"] if one["owner"] == 0 and not one["dead"]],
    }


def joined(raw, box):
    """`aboard` once the thing in a store box is bought, by the game's own rules (read from the binary, and so in
    every recorded purchase): a weapon or drone at the end of the ship's list while that is shorter than its slots
    (for a drone, with Drone Control aboard), else in the first empty cargo box (Equipment::AddWeapon 0x51fdd0,
    AddDrone 0x51f0b0); an augment among the ship's, which are kept by name (ShipInfo's map, AddAugmentation
    0x4da090); a system at the end of the list, or in the place of the one it replaces (ShipManager::AddSystem
    0x4c40b0), and a drone system's drone as any other (SystemStoreBox::Purchase 0x56cea0); a crew member at the
    end (ShipManager::AddCrewMember), its name the game's to give. (A drone's body is in the crew's list too, and dead
    until the drone is out.) The room of a system is the ship blueprint's to say: that the two name each other is
    held apart (Buy.misplaced)."""
    out, kind, half = aboard(raw), box["kind"], box["price"] // 2  # (half its cost, what a sale brings)

    def stowed(kind, name, sale):
        slots = [row for row in out["boxes"] if row[0] == kind]
        held = out[f"{kind}s"]
        ready = {"weapon": WEAPONS, "drone": DRONES}[kind] in [number for number, _ in out["systems"]]
        if ready and len(held) < len(slots):
            row = slots[len(held)]
            held.append(name)
        else:
            row = next(row for row in out["boxes"] if row[0] == "cargo" and row[2] is None)
        row[1:] = kind, name, sale

    if kind in CLOSE_UP:
        stowed(kind, box["name"], half)
    elif kind == "augment":
        rows = [row for row in out["boxes"] if row[0] == "augment"]
        held = [(row[2], row[3]) for row in rows if row[2] is not None]
        for row, (name, sale) in zip(rows, sorted([*held, (box["name"], half)]), strict=False):
            row[1:] = "augment", name, sale
    elif kind == "system":
        numbers, this = [number for number, _ in out["systems"]], [box["system"], box["name"]]
        if SWAPPED.get(box["system"]) in numbers:
            out["systems"][numbers.index(SWAPPED[box["system"]])] = this
        else:
            out["systems"].append(this)
        if box["system"] == DRONES:
            # Installing Drone Control draws its previously hidden slots, empty before the included drone arrives.
            for slot in raw["equipment"]["boxes"]:
                if slot["kind"] == "drone" and not slot["drawn"]:
                    out["boxes"][slot["id"]] = ["drone", None, None, None]
        if "free" in box:
            stowed("drone", box["free"], None)  # (of which no price is shown)
    elif kind == "crew":
        out["crew"].append([None, box["name"]])
    return out


@operation
@dataclass
class Buy(Operation):
    """Buy one of a store box (`item`: its id in the observation's store; a repair is a box like any other)
    the way a player does: open the store if closed, show its buy tab and the box's page (Store::KeyDown,
    "1" or "2"), click the box. The game takes the scrap and gives the thing by its own rules: a weapon or drone
    to a free slot, else to a cargo box; a drone system with a drone; one unit of fuel, missiles or drone
    parts; one point of hull, or all that is missing. A system that replaces another (medbay and
    clonebay) or takes the last system slot is confirmed by the game first (visible.store_asks, told by what is
    shown); `confirm` is the answer given then (True: yes; False: no, nothing is bought).
    -> {"bought", "paid", "asked": what the game asked, or None}.

    Not a Purchase: the store applies a purchase at the click and closes nothing, and whether the scrap
    reaches the price is the game's to say (StoreBox::Activate 0x568e41, before any question), never a refusal
    of ours: declined "scrap", the click that left scrap, stock and question as they were and made the scrap
    counter flash.

    Refused, before any input, for what the store shows: "sold_out"; "unavailable", the box greyed out (no room
    aboard for it, or a whole hull); "unanswered", a question to come and no answer named (none comes of what
    the scrap does not reach)."""

    item: int
    confirm: bool | None = None
    kind = "buy"
    result = HELD
    sees = ("shop", "player")
    names: ClassVar[dict] = {"item": "item"}
    plain: ClassVar[dict] = {"confirm": "an answer"}
    refuses = ("sold_out", "unavailable", "unanswered")
    declined_as = "scrap"
    holds = ("paid", "given", "placed")

    def request(self, raw):
        yield Situation("buy")
        shop, item = raw["shop"], self.item
        self.box = box = shop["boxes"][item]
        yield Refuse("sold_out", box.get("left", 1) < 1 and f"item {item} is sold out")
        yield Refuse("unavailable", not box["lit"] and f"the store greys out item {item}")
        player = raw["player"]
        self.scrap = scrap = player["scrap"]
        # (the game asks nothing of what the scrap does not reach: SystemStoreBox::Activate 0x5691e5)
        asked = box["kind"] == "system" and box["price"] <= scrap
        self.asks = asks = store_asks(raw, box["system"]) if asked else None
        yield Refuse(
            "unanswered", asks is not None and self.confirm is None and f"the game will ask {asks}: name an answer"
        )
        self.gave = {}  # what the ship has of it then, of what is counted or is aboard once
        if box["kind"] in STORE_COUNTED:
            self.gave = {box["kind"]: player[box["kind"]] + 1}
        elif box["kind"] in STORE_REPAIRS:
            self.gave = {"hull": player["hull"] + 1 if box["kind"] == "repair" else player["max_hull"]}
        given = not asks or self.confirm
        self.paid = box["price"] if given else 0
        self.has = joined(raw, box) if given else aboard(raw)
        is_open = "store" in raw["windows"]
        steps = [] if is_open else store_button()
        parked = not steps
        if is_open and shop["tab"] != 0:
            steps += store_tab(raw["windows"], shop["tab"], 0)
            parked = False
        page = box.get("page")  # None: shown on every page
        if page is not None and not (is_open and page == shop["page"]):
            steps += [
                key(
                    code=ord(str(page)),
                    to="store",
                    needs=[needed(".windows", ["store"]), need(".shop", tab=0)],
                    turns=(".shop.page",),
                ),
                read("store_shown", want={"open": True, "tab": 0, "page": page}),
            ]
        at = f".shop.boxes[{item}]"
        there = {name: box[name] for name in ("kind", "name", "system", "price", "free") if name in box}
        # The game lights the box for what is lit in the state, and sells it at this price
        # (StoreBox::MouseClick 0x5688e0; Activate asks the scrap against it)
        offered = [
            needed(".windows", ["store"]),
            need(".shop", tab=0, **({} if page is None else {"page": page})),
            need(at, on_sale=True, lit=True, **there),
        ]
        stock = {"left": box["left"]} if "left" in box else {}
        bought = {"scrap": scrap - box["price"], **({"left": box["left"] - 1} if stock else {})}
        kept = {"scrap": scrap, **stock}
        turns = [".player.scrap", ".shop.boxes[*].on_sale", ".shop.boxes[*].lit"]
        turns += [f"{at}.left"] if stock else []
        turns += [".shop.boxes[*].price"] if box["kind"] in STORE_REPAIRS else []
        turns += BOUGHT.get(box["kind"], ())
        if box["kind"] == "crew":
            self.roster = raw["crew_screen"]
            place = self.roster["listed"]
            turns += [".crew_screen.counted", ".crew_screen.listed", f".crew_screen.rows[{place}]"]
            if place + 1 == len(self.roster["rows"]) - 1:
                turns.append(".crew_screen.full")
        self.replacement = None
        if box["kind"] == "system" and box["system"] in SWAPPED:
            turns += resettled(raw, box["system"])
            # AddSystem keeps the level but replaces the damaged bay with a working one. Only the
            # confirmed swap can restore usable bars, and only in the replaced system's slot.
            for place, old in enumerate(player["systems"]):
                if asks and self.confirm and old["id"] == SWAPPED[box["system"]] and old["max_power"] < old["capacity"]:
                    turns.append(f".player.systems[{place}].max_power")
                    self.replacement = place, old["capacity"]
        if box["kind"] == "system" and box["system"] == DRONES:
            slots = [b for b in raw["equipment"]["boxes"] if b["kind"] == "drone" and not b["drawn"]]
            if slots:
                if given:
                    self.gave["drone_slots"] = sum(b["kind"] == "drone" for b in raw["equipment"]["boxes"])
                turns += [".player.drone_slots", *(f".equipment.boxes[{b['id']}].drawn" for b in slots)]
        steps += [
            loops(1),
            point({"store_box": item}, loops=1, to="store", parked=parked, needs=offered),
            read("store_box", box=item, want={"lit": True, "price": box["price"], **stock}),
        ]
        # A declined click leaves everything as it was: it turns over nothing. The loop in which the game shows it
        # runs after a purchase too.
        asking = {"to": "store", "needs": offered, "watch": ("store_purchase", {"box": item}), "marks": ()}
        asking["shown"] = shows("too_little_scrap", {"flashing": True, "started": True})
        if not asks:
            steps += [
                click(**asking, turns=turns),
                read("store_purchase", box=item, want={**bought, "asked": False}),
                park(),
            ]
        else:
            asked = {"box": item, "asks": asks, "shown": asks, **kept}
            answer = "yes" if self.confirm else "no"
            steps += [
                # (while it asks, no tab takes the pointer: Store::PriorityPopup 0x5776b0)
                click(**asking, turns=(".equipment.way",), begins=("store_question",)),
                read("store_question", want=asked),
                point({"store_confirm": answer}, loops=1, to="store", parked=False, needs=offered),
                read("store_question", want=asked),
                click(to="store", needs=offered, turns=[".equipment.way", *(turns if self.confirm else ())]),
                read("store_purchase", box=item, want={**(bought if self.confirm else kept), "asked": False}),
                # The HUD can still hold the system the confirmed purchase replaced.
                loops(1),
                park(),
            ]
        return Plan(steps)

    def after(self, raw, _got):
        player = raw["player"]
        now = player["scrap"]
        yield Hold("paid", now != self.scrap - self.paid and f"scrap {self.scrap}->{now}, for {self.paid} paid")
        other = [f"{name} {player[name]}, not {count}" for name, count in self.gave.items() if player[name] != count]
        yield Hold("given", other and f"bought, and {', '.join(other)}")
        yield Hold("placed", self.misplaced(raw))
        return {"bought": not self.asks or self.confirm, "paid": self.paid, "asked": self.asks}

    def misplaced(self, raw):
        """Where what the ship has is not what it must have now (joined), or None."""
        has, want, player = aboard(raw), copy.deepcopy(self.has), raw["player"]
        if self.box["kind"] == "crew" and has["crew"]:
            want["crew"][-1] = [has["crew"][-1][0], want["crew"][-1][1]]
        for row, now in zip(want["boxes"], has["boxes"], strict=True):
            if row[2] is not None and row[3] is None:
                row[3] = now[3]
        other = [f"{name} are {has[name]}, not {want[name]}" for name in want if has[name] != want[name]]
        if self.box["kind"] == "crew" and not other:
            other = self.hired_roster(raw)
        if self.box["kind"] == "system" and not other:
            rooms = {room["id"]: room.get("system") for room in player["rooms"]}
            other = [
                f"system {one['id']} is in room {one['room']}, and that has system {rooms.get(one['room'])}"
                for one in player["systems"]
                if one["id"] == self.box["system"] and rooms.get(one["room"]) != one["id"]
            ]
            if self.replacement is not None:
                place, level = self.replacement
                bay = player["systems"][place]
                if any(bay[field] != level for field in ("capacity", "health", "max_power")):
                    other.append(f"replacement system {bay['id']} is not fully usable at level {level}")
        return other and f"bought, and the {'; the '.join(other)}"

    def hired_roster(self, raw):
        """GetCrewList appends the new member. Its ship row, name and species must match the hire."""
        screen = raw["crew_screen"]
        place = self.roster["listed"]
        crew = raw["player"]["crew"]
        member = crew[len(crew) - 1]
        row = {"ship": 0, "id": member["id"], "name": member["name"], "species": member["species"]}
        rows = list(self.roster["rows"])
        rows[place] = row
        count = place + 1
        expected = {**self.roster, "rows": rows, "listed": count, "counted": count, "full": count >= len(rows) - 1}
        return [] if screen == expected else ["crew roster does not match the member hired"]

    def declined(self, _inputs, _raw, _got):
        return Refusal("scrap", f"the game shows too little scrap ({self.scrap}) for item {self.item}")
        yield


# The boxes of a kind whose things close up when one is taken out (the ship's own lists): at once, or
# in the loop after, which shows the ship's list in them (Equipment::OnLoop 0x51c39e).
CLOSE_UP = ("weapon", "drone")
EMPTY = {"holds": None, "name": None}


def moved_up(rows, place):
    """The boxes of this one's kind with each holding what the next one held, from this one on."""
    kind, out = rows[place]["kind"], list(rows)
    alike = [spot for spot, row in enumerate(rows) if spot >= place and row != OTHER and row["kind"] == kind]
    for spot, after in zip(alike, [*alike[1:], None], strict=True):
        out[spot] = {**rows[spot], **(EMPTY if after is None else {name: rows[after][name] for name in EMPTY})}
    return out


def taken_out(rows, place):
    """The box named, right after its thing is sold: empty in cargo; slots read from the ship's weapon, drone
    and augment lists have already closed up at this release."""
    if rows[place]["kind"] in (*CLOSE_UP, "augment"):
        return moved_up(rows, place)
    return [{**row, **EMPTY} if at == place else row for at, row in enumerate(rows)]


def list_closes(path, count, place, form):
    """The places that turn over when a thing leaves a list of `count`: every field of it and of those after
    it but the last, which is gone as a whole."""
    fields = [name.rstrip("?") for name in form]
    moved = [f"{path}[{at}].{name}" for at in range(place, count - 1) for name in fields]
    return [*moved, f"{path}[{count - 1}]"]


SOLD_BARS = ("power", "effective_power", "functioning", "battery_power", "bonus_power")


@operation
@dataclass
class Sell(Operation):
    """Sell what one of the ship's boxes holds (`box`: its id in the observation's equipment), as a player does:
    open the store if closed, show its sell tab, drag the thing onto the sell box (Equipment::MouseClick
    0x51bd40, MouseMove 0x51f840, MouseUp 0x51c5a0). The game pays half the blueprint's cost and takes the thing:
    the weapons, drones and augments after it close up, and a weapon's or drone's bars go back to the reactor
    (WeaponSystem::RemoveWeapon 0x6534d0, DroneSystem::RemoveDrone 0x640ea0). -> {"got": the scrap}.

    Refused, before any input: "empty", a box that holds nothing (it is not taken hold of, 0x51bd60)."""

    box: int
    kind = "sell"
    result = HELD
    sees = ("shop", "player", "space")
    names: ClassVar[dict] = {"box": "box"}
    refuses = ("empty",)
    holds = ("paid", "gone")

    def request(self, raw):
        yield Situation("sell")
        shop, number, player = raw["shop"], self.box, raw["player"]
        box = raw["equipment"]["boxes"][number]
        yield Refuse("empty", "holds" not in box and f"box {number} holds nothing")
        price = shop["sell"][number]["price"]
        self.scrap, self.price = player["scrap"], price
        self.left = self.without(raw, box)
        is_open = "store" in raw["windows"]
        steps = [] if is_open else store_button()
        shown = shop["tab"] if is_open else 0
        if shown != 1:
            steps += store_tab(raw["windows"] if is_open else ["store"], shown, 1, parked=is_open)
        there = [
            needed(".windows", ["equipment", "store"]),
            need(".shop", tab=1),
            need(".equipment", way="shown"),
            need(f".shop.sell[{number}]", price=price),
        ]
        scrap = self.scrap
        held = {"dragging": True, "box": number, "selling": False, "scrap": scrap}
        empty_handed = {"dragging": False, "box": -1, "scrap": scrap + price}
        return Plan(
            [
                *steps,
                loops(1),
                point({"equipment_box": number}, loops=1, to="store", parked=is_open and shown == 1, needs=there),
                press(to="store", carries=carries("store_sale", held), needs=there, begins=("equipment_drag",)),
                point(
                    {"sell_box": True},
                    loops=1,
                    to="store",
                    parked=False,
                    needs=there,
                    carries=carries("store_sale", {**held, "selling": True}),
                ),
                release(
                    to="store",
                    carries=carries("store_sale", empty_handed),
                    needs=there,
                    turns=self.turns(raw, box),
                    then=[leaves("box", taken_out)],
                ),
                read("store_sale", want=empty_handed),
                park(),
                loops(1),
            ]
        )

    def turns(self, raw, box):
        """What the button up turns over: the scrap, the box and, of a list, those after it, which boxes of the
        store would light; a weapon's or drone's bars; of a drone that is out, its body."""
        kind, slot = box["kind"], box["slot"]
        out = [".player.scrap", ".shop.boxes[*].lit"]
        for spot in self.alike(raw, box):
            out += [f".equipment.boxes[{spot}].holds", f".equipment.boxes[{spot}].name", f".shop.sell[{spot}].price"]
        if kind not in CLOSE_UP:
            return out
        player = raw["player"]
        name, form, system = ("weapons", WEAPON, WEAPONS) if kind == "weapon" else ("drones", DRONE, DRONES)
        out += list_closes(f".player.{name}", len(player[name]), slot, form)
        place = next(at for at, one in enumerate(player["systems"]) if one["id"] == system)
        out += [f".player.systems[{place}].{field}" for field in SOLD_BARS] + [*REACTOR]
        if kind == "weapon":
            return out + [f".aside.weapons[{at}]" for at in range(slot, len(player[name]))]
        return [
            *out,
            ".player.power_marks.drones_battery",
            ".player.crew[*].dead",
            ".space.drones[*].deployed",
            ".space.drones[*].powered",
        ]

    def after(self, raw, _got):
        player = raw["player"]
        now = player["scrap"]
        yield Hold("paid", now != self.scrap + self.price and f"scrap {self.scrap}->{now}, for {self.price} got")
        has = {name: self.carried(player, name) for name in self.left if name != "prices"}
        has["prices"] = self.prices(raw)
        other = [f"{name} are {has[name]}, not {want}" for name, want in self.left.items() if has[name] != want]
        yield Hold("gone", other and f"sold, and the {'; the '.join(other)}")
        return {"got": self.price}

    @staticmethod
    def alike(raw, box):
        """The boxes whose things close up into this one: those of its kind from it on, where the kind is a list."""
        boxes = raw["equipment"]["boxes"] if box["kind"] in (*CLOSE_UP, "augment") else [box]
        return [one["id"] for one in boxes if one["kind"] == box["kind"] and one["id"] >= box["id"]]

    @staticmethod
    def carried(player, name):
        # A sale holds the rows the player can read. Hidden firing history cannot decide its answer. (A weapon's
        # factor is read with them: its box's height is drawn from it, visible._own_weapons.)
        fields = (*OWN_WEAPON, "cooldown_modifier") if name == "weapons" else OWN_DRONE
        return [{field: row[field] for field in fields} for row in player[name]]

    @staticmethod
    def prices(raw):
        return {
            row["id"]: row.get("price")
            for row, box in zip(raw["shop"]["sell"], raw["equipment"]["boxes"], strict=True)
            if box["drawn"]
        }

    def without(self, raw, box):
        """What the ship has and what the store pays for it when the thing is gone: the rows after it as they
        are, in the places before theirs (the paused game changes nothing else of them)."""
        prices = self.prices(raw)
        alike = [n for n in self.alike(raw, box) if n in prices]
        for spot, after in zip(alike, [*alike[1:], None], strict=True):
            prices[spot] = None if after is None else raw["shop"]["sell"][after].get("price")
        out = {"prices": prices}
        if box["kind"] in CLOSE_UP:
            name = box["kind"] + "s"
            rows = self.carried(raw["player"], name)
            rows.pop(box["slot"])
            out[name] = [{**row, "slot": slot} for slot, row in enumerate(rows)]
        return out


# ---- the star map ----

# the star map as it opens or closes: the window, its buttons laid out, the beacon under the pointer
STAR_MAP = (".map.open", ".map.choosing_sector", ".map.buttons", ".map.hover")
MAP_OPENS = (*STAR_MAP, *ROUTES, ".rng")  # StarMap::Open draws from the generator (0x614e82)
# StarMap::Close takes the mark off the sectors linked to this one (Sector::visited, 0x614daf: what the
# sector choice marks; read from the binary)
MAP_CLOSES = (*STAR_MAP, ".map.sectors[*].visited", *ROUTES)


# what the game's jump key asks before it opens the star map (lua/readings.lua, jump_gate)
JUMP_KEY = {"goes": "ship", "charged": True, "engines": True, "pilot": True, "active": True, "crew_on_enemy": 0}


# and what of it the state shows (the drive's charge, where the key goes and the crew aboard the enemy are the
# reading's, taken right before the key with no loop between)
JUMP_KEY_NEEDS = [
    need("", ["event"], jumping=False, gameover=False),
    need(".map", open=False, choosing_sector=False, waiting=False),
    need(".jump_key", engines=True, pilot=True),
    need(".ftl_button", active=True),
]


def refused_as(why):
    """The kind of a refusal to open the star map, for the game's own reading to be held against."""
    return "crew" if why.startswith("crew of ours") else "situation"


def jump_gate(why, gate):
    """Where the state refuses to open the star map (`why`, visible.opening_refusal): the game's own
    reading of what its jump key asks must refuse it for the same."""
    opens = all(gate[name] == value for name, value in JUMP_KEY.items() if name != "crew_on_enemy")
    game = None if opens and not gate["crew_on_enemy"] else "crew" if opens else "situation"
    if game != refused_as(why):
        return f"the state says {why}, the game's own reading {ordered(gate)}"
    return None


@operation
@dataclass
class OpenMap(Operation):
    """Open the star map with the game's jump key, as a player does. -> True."""

    kind = "open_map"
    result = HELD
    sees = TRAVEL
    holds = ("jump_gate", "opened")

    def request(self, _raw):
        yield Situation(
            closed_star_map,
            gate=Gate(
                "jump_gate",
                JUMP_KEY,
                when=lambda raw: not (raw["map"]["open"] or raw["map"]["choosing_sector"]),
                problem=jump_gate,
            ),
        )
        steps = [key("jump", needs=JUMP_KEY_NEEDS, turns=MAP_OPENS, opens="star_map"), loops(3)]
        return Plan(steps, sections=TRAVEL)

    def after(self, raw, _got):
        yield Hold(
            "opened",
            not raw["map"]["open"] and "the jump key was pressed with the game's conditions met and no map opened",
        )
        return True


@operation
@dataclass
class OpenLeaveCrew(Operation):
    """Open the jump warning with friendly crew aboard the enemy."""

    kind = "open_leave_crew"
    result = HELD
    sees = TRAVEL
    holds = ("opened",)

    def request(self, raw):
        self.windows = [*raw["windows"], "leave_crew"]
        count = raw["enemy"]["player_crew_count"] if raw.get("enemy") else 0
        yield Situation("open_leave_crew", gate=Gate("jump_gate", {**JUMP_KEY, "crew_on_enemy": count}))
        return Plan(
            [
                key(
                    "jump",
                    needs=[*JUMP_KEY_NEEDS, need(".enemy", player_crew_count=count)],
                    turns=(".windows[*]", ".special.leave_crew", ".input.clicks"),
                    opens="crew_warning",
                ),
                loops(1),
            ],
            sections=TRAVEL,
        )

    def after(self, raw, _got):
        yield Hold(
            "opened",
            (sorted(raw["windows"]) != sorted(self.windows) or not raw["special"]["leave_crew"] or raw["map"]["open"])
            and "the jump warning did not open",
        )
        return True


@operation
@dataclass
class LeaveCrew(Operation):
    """Answer the displayed jump warning. Yes opens the map; a destination is a separate request."""

    leave: bool
    kind = "leave_crew"
    plain: ClassVar[dict] = {"leave": "which dialog button"}
    result = HELD
    sees = MAP
    holds = ("answered",)
    refuses = ("disabled",)

    def request(self, raw):
        yield Situation("leave_crew")
        self.remaining = [w for w in raw["windows"] if w != "leave_crew"]
        choice = "yes" if self.leave else "no"
        buttons = raw["special"]["leave_crew"]
        yield Refuse("disabled", not buttons[choice] and "the requested button is off")
        active = need(".special.leave_crew", **{choice: True})
        changes = MAP_OPENS if self.leave else (".input.clicks",)
        return Plan(
            [
                point({"leave_crew": choice}, to="leave_crew", loops=1, needs=[active]),
                click(
                    to="leave_crew",
                    needs=[active],
                    turns=(".windows[*]", ".special.leave_crew", *changes),
                    opens="crew_warning",
                ),
                read("leave_answer", want={"open": False, "map": self.leave}),
                park(),
                loops(1),
            ],
            sections=MAP,
        )

    def after(self, raw, _got):
        yield Hold(
            "answered",
            (
                raw["windows"] != self.remaining
                or raw["special"]["leave_crew"] is not False
                or raw["map"]["open"] != self.leave
            )
            and "the warning or star map disagrees with the button pressed",
        )
        return True


class Travel(Operation):
    """What the star map's three share. Arrival as the game completes a jump:
    WorldManager::CheckForNewLocation sees CommandGui::IsJumpComplete (0x63572e; ForceJumpComplete
    at 0x635790), which calls ShipManager::JumpArrive, counted by the bridge (last_arrival).
    StarMap::GetNewLocation (0x61c279) writes the new place at the input, long before. So an
    arrival is a count other than the one read right before the input that begins the jump."""

    sees = TRAVEL
    max_frames = 1800
    arrivals = None  # the bridge's arrival count read by the script before the jump begins
    arrive = True  # false: back as soon as it is begun, no game time passed (each one's own switch)

    @property
    def time(self):
        return ON_THE_WAY if self.arrive else None

    def landed(self, raw):
        return raw.get("last_arrival") != self.arrivals


@operation
@dataclass
class Jump(Travel):
    """Press a connected beacon on the open star map (the
    game's own selection read back before the click; the click held against what the star map then
    records, StarMap::MouseClick: readyToTravel and potentialLoc the beacon). -> {"frames",
    "interrupted"} at arrival, or right after the click with arrive false."""

    beacon: int
    arrive: bool = True
    kind = "jump"
    result = HELD
    names: ClassVar[dict] = {"beacon": "beacon"}
    plain: ClassVar[dict] = {"arrive": "a switch"}
    refuses = ("not_connected",)
    holds = ("taken", "begun", "arrived")

    def request(self, raw):
        beacon, here = self.beacon, raw["map"]["here"]
        # With the FTL_JUMPER augmentation the game would also take a visited beacon other than the
        # current one (StarMap::MouseMove 0x6217f6-0x621855 makes it potentialLoc); the observation
        # carries no augmentations, so the environment offers the links only.
        yield Refuse(
            "not_connected",
            beacon not in raw["map"]["locations"][here]["links"]
            and f"beacon {beacon} is not connected to {here}: the environment jumps along links only"
            " (with FTL_JUMPER the game would also take a visited beacon)",
        )
        yield Situation("jump")
        self.flight = Advance(
            f"jump to {beacon}", lambda r: r["map"]["here"] == beacon and self.landed(r), self.max_frames
        )
        # the open map takes the click on a beacon linked to this one (MouseMove makes it potentialLoc), and
        # the jump with fuel (GetNewLocation)
        linked = [
            need(".map", open=True, choosing_sector=False, waiting=False, here=here),
            need(f".map.locations[{here}]", links=raw["map"]["locations"][here]["links"]),
            need(".player", shown_as={"fuel": ">0"}, fuel=True),
        ]
        return Plan(
            [
                read("counters", name="counters"),
                point({"beacon": beacon}, loops=1, to="map", needs=linked),
                # StarMap::MouseClick takes the beacon and closes the map
                click(to="map", needs=linked, turns=MAP_CLOSES),
                read("map_click", want={"ready": True, "beacon": beacon}),
                park(),
                loops(2),  # the loop after the click makes the beacon the current location and starts the jump
            ],
            sections=MAP,
            advances=(self.flight,) if self.arrive else (),
        )

    def after(self, raw, got):
        beacon = self.beacon
        self.arrivals = got["counters"].get("last_arrival")
        yield Hold("taken", raw["map"]["open"] and "the star map selected the beacon and did not take the jump")
        yield Hold(
            "begun",
            (not raw["jumping"] or raw["map"]["here"] != beacon)
            and f"the jump to {beacon} did not begin: at {raw['map']['here']}",
        )
        if not self.arrive:
            return {"frames": 0, "interrupted": None}
        total, raw = yield self.flight
        # also when the run ended on the way
        yield Hold(
            "arrived", raw["map"]["here"] != beacon and f"the ship is at beacon {raw['map']['here']}, not {beacon}"
        )
        return total


DRAWS_SECTOR = (".map.sector", ".map.secret_sector", ".map.current_sector", ".map.current_sector_level")


def sector_button(secret):
    turns = (
        (*DRAWS_SECTOR, *MAP_CLOSES, ".rng") if secret else (".map.choosing_sector", ".map.buttons.next_sector.active")
    )
    # the button is taken while it is on, on the open map with no choice and no wait on it, and only with
    # fuel does what follows begin; which of the two it does is the secret sector's flag
    pressable = [
        need(".map", open=True, choosing_sector=False, waiting=False, secret_sector=secret),
        need(".map.buttons.next_sector", active=True),
        need(".player", shown_as={"fuel": ">0"}, fuel=True),
    ]
    return [
        point({"map_button": "next_sector"}, loops=1, to="map", needs=pressable),
        click(to="map", needs=pressable, turns=turns, opens="star_map" if secret else "sector_choice"),
    ]


@operation
@dataclass
class OpenSectorMap(Operation):
    """Press the exit button. The next decision sees the sector choices."""

    kind = "open_sector_map"
    sees = TRAVEL
    result = SEEN

    def request(self, _raw):
        yield Situation("open_sector_map")
        return Plan(
            [*sector_button(False), read("map_shown", want={"choosing": True}), park(), loops(10)], sections=MAP
        )


@operation
@dataclass
class NextSector(Travel):
    """Press the selected sector's number key (StarMap::KeyDown: 1 for the first linked sector, 2 for the second; it
    reads the second without checking that there is one, so 2 is pressed only when there is; the
    sector the key chose is read before any loop runs). In a secret sector
    (StarMap::bSecretSector) the player has no choice: the button itself moves the run on and draws
    the next sector from those of the next level (StarMap::MouseClick 0x618caa, 0x618cf0-0x618e28:
    within the click it advances worldLevel, makes the drawn sector the current one, closes the map
    and readies the jump), so there `sector` is None, and the game's pick is read right after the
    click, before the parking and any loop, held there to be a sector of the next level, held to the
    arrival. The public answer contains only the travel time and interruption."""

    sector: int | None = None
    arrive: bool = True
    kind = "next_sector"
    result = HELD
    names: ClassVar[dict] = {"sector": "sector"}
    plain: ClassVar[dict] = {"arrive": "a switch"}
    refuses = ("no_sector", "not_linked", "no_key")
    holds = ("taken", "begun", "arrived")

    def request(self, raw):
        sector, world = self.sector, raw["map"]
        yield Situation("next_sector")
        self.secret = world["secret_sector"]
        self.flight = Advance("travel to the next sector", self.landed, self.max_frames)
        # outside a secret sector the button opens the sector choice; in one the click itself draws
        # the next sector (0x618dd1, from the generator), moves the run on (the level, 0x617115; the
        # current sector and its mark; no longer a secret one) and closes the map (read from the
        # binary, StarMap::MouseClick 0x618caa-0x618e28; no recorded run has been in one)
        if self.secret:
            following = world["sector"] + 1
            steps = [
                read("counters", name="counters"),
                read("map_shown", name="from"),
                *sector_button(True),
                read(
                    "sector_drawn",
                    want={"secret_sector": False, "level": following, "sector_level": following},
                    name="drawn",
                ),
                park(),
                loops(5),
            ]
            return Plan(steps, sections=MAP, advances=(self.flight,) if self.arrive else ())
        yield Refuse(
            "no_sector", sector is None and "outside a secret sector the player picks the next sector: name it"
        )
        current = world["current_sector"]
        links = world["sectors"][current]["links"]
        yield Refuse("not_linked", sector not in links and f"sector {sector} is not linked to {current}")
        number = links.index(sector)
        yield Refuse("no_key", number > 1 and f"sector {sector} is the third linked one: the game has keys for two")
        steps = [
            read("map_shown", want={"choosing": True}, name="from"),
            read("counters", name="counters"),
            # StarMap::KeyDown sets finalSectorChoice, which the state does not collect
            # (the key counts by the links of the sector the ship is in, StarMap::KeyDown 0x614cf0)
            key(
                code=ord("1") + number,
                to="map",
                needs=[
                    need(".map", choosing_sector=True, waiting=False, secret_sector=False, current_sector=current),
                    need(f".map.sectors[{current}]", links=links),
                ],
            ),
            read("sector_choice", want={"final": sector}),
            loops(5),  # within these the game makes the chosen sector the current one and starts the jump
        ]
        return Plan(steps, sections=MAP, advances=(self.flight,) if self.arrive else ())

    def after(self, raw, got):
        self.arrivals = got["counters"].get("last_arrival")
        level, world = got["from"]["sector"], raw["map"]
        if self.secret:
            sector = got["drawn"]["sector"]
        else:
            sector = self.sector
            yield Hold("taken", world["choosing_sector"] and "the sector map did not take the sector's key")
        yield Hold(
            "begun",
            (not raw["jumping"] or world["sector"] != level + 1 or world.get("current_sector") != sector)
            and f"the jump to sector {sector} did not begin: sector {world['sector']}, "
            f"current {world.get('current_sector')}",
        )
        if not self.arrive:
            return {"frames": 0, "interrupted": None}
        total, raw = yield self.flight
        # also when the run ended on the way
        yield Hold(
            "arrived",
            raw["map"].get("current_sector") != sector
            and f"the ship went to sector {raw['map'].get('current_sector')}, not {sector}",
        )
        return total


@operation
@dataclass
class Wait(Travel):
    """Out of fuel: press WAIT on the open star map, and let game time pass until the wait has run
    its course. The game keeps the map open while it waits (StarMap::waiting runs, WAIT and the
    map's close button go grey) and closes it when the wait is over, with an event or without;
    there is no jump. What the wait brings comes on the frame after the map closes (shown on the
    running game: the wait runs 120 frames, the map closes on the last, the event's dialog opens on
    the next): on the last an arrival is pending, and the frame's stop rule goes on over it. With arrive
    false the wait is begun and no more: game time asked for lets it run its course."""

    arrive: bool = True
    kind = "wait"
    plain: ClassVar[dict] = {"arrive": "a switch"}
    result = SEEN
    holds = ("begun",)

    def request(self, _raw):
        yield Situation("wait")
        pressable = [
            need(".map", open=True, choosing_sector=False, waiting=False),
            need(".map.buttons.wait", active=True),
        ]
        self.passing = Advance("wait", lambda r: not r["map"]["open"] and not r["map"]["waiting"], self.max_frames)
        return Plan(
            [
                point({"map_button": "wait"}, loops=1, to="map", needs=pressable),
                # StarMap::MouseClick starts the wait and turns WAIT and the distress button off (0x618c40)
                click(
                    to="map",
                    needs=pressable,
                    turns=(".map.waiting", ".map.buttons.wait.active", ".map.buttons.distress.active"),
                ),
                read("map_shown", want={"waiting": True}),
                park(),
                loops(1),
            ],
            sections=MAP,
            advances=(self.passing,) if self.arrive else (),
        )

    def after(self, raw, _got):
        yield Hold("begun", not raw["map"]["waiting"] and "WAIT was pressed and the game did not start waiting")
        if not self.arrive:
            return {"frames": 0, "interrupted": None}
        total, _ = yield self.passing
        return total


@operation
@dataclass
class DistressSignal(Operation):
    """Out of fuel, on the open star map: one press of the distress button, which turns the signal on or off. No game
    time passes and the map stays open. The wait a WAIT then begins brings a ship answering the signal or not (StarMap::
    SetupNoFuel picks NO_FUEL_DISTRESS or NO_FUEL, 0x61b1e7). -> {"on": how the signal stands then}.

    The button must be active and under the pointer (StarMap::MouseClick 0x618b5c). Without fuel, StarMap::OnLoop
    can light it again during WAIT, but StarMap::MouseMove skips the buttons then. The WAIT button, the drive and
    the engines are not asked. The same click then readies a jump to
    the beacon under the pointer, if any, and closes the map: the script reads that there is none before it, and that
    none is readied after it."""

    kind = "distress_signal"
    result = SEEN
    sees = MAP

    def request(self, raw):
        yield Situation("distress_signal")
        signal = raw["map"]["distress_signal"]
        lit = [
            need(".map", open=True, choosing_sector=False, waiting=False, distress_signal=signal),
            need(".map.buttons.distress", active=True),
        ]
        free = {"beacon": False, "ready": False, "open": True}  # nothing the click would do besides
        return Plan(
            [
                point({"map_button": "distress"}, loops=1, to="map", needs=lit),
                read("distress", want={**free, "signal": signal}),
                click(to="map", needs=lit, turns=(".map.distress_signal",)),
                read("distress", want={**free, "signal": not signal}),
                park(),
                loops(1),
            ],
            sections=MAP,
        )

    def after(self, raw, _got):
        return {"on": raw["map"]["distress_signal"]}
        yield
