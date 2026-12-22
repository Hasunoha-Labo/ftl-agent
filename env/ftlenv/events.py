"""The fight record: what the game itself did with projectiles and hulls, as it did it.

The bridge (vanilla/vbridge.cpp, "fight record") writes a fixed-size record at the moment the game
performs each of these, and hands them over with its replies. They are for people reading a run and
for checking the environment; they are never an input to a bot or to anything that teaches one:
Game.call takes them out of every reply before the state is read, the runner writes them to the run's
record as lines of their own ({"events": [...], "after": n}, after decision line n; n is -1 for what
the game did before the first decision line), and nothing that decides reads them.

An event is stored as a list: its kind, then the fields FIELDS names for that kind. "frame" is the
simulated frame it happened in (the same count as a decision's raw["sim_frames"]); while the game
stands still (the bot's actions, dialogs) it is the frame the decision was taken at. "shot" is the
projectile's own number (Projectile::selfId), or None outside any projectile's update.

Every projectile that appears in an event was made in front of the record (a "make" event names what
made it), and a weapon's, a crystal shard's or the flagship's barrage shot was let go into space
(a "fire" event) before anything else happened to it; Origins checks both, and a run where either
fails has an environment fault.
"""

import base64
import binascii
import itertools
import struct
from collections import defaultdict, deque

RECORD = struct.Struct("<iBbhI7i")  # vbridge.cpp, struct Event: 40 bytes
FLOAT, FLOAT_BITS = struct.Struct("<f"), struct.Struct("<i")  # a float the bridge wrote as its bits
DOUBLE, PAIR = struct.Struct("<d"), struct.Struct("<II")  # a double written as two words, the low first
NO_SHOT = 0xFFFFFFFF
NO_VALUE = -(2**31)  # vbridge.cpp: a value with nothing to read it from (a ship without shields)
KINDS = {
    1: "fire",
    2: "shield",
    3: "miss",
    4: "system",
    5: "hull",
    6: "state",
    7: "make",
    8: "area",
    9: "resist",
    10: "arrive",
    11: "ship",
    12: "status",
    13: "outcome",
    14: "resources",
    15: "final",
    16: "down",
    17: "jump",
    18: "system_state",
    19: "crew_state",
    20: "crew",
    21: "fire_tile",
    22: "breach",
    23: "intruder",
    24: "verdict",
    25: "beam",
    26: "drone_hit",
    27: "end",
    28: "power",
    29: "switch",
    30: "hacked",
    31: "unit",
    32: "intent",
    33: "act",
    34: "order",
    35: "task",
    36: "door",
    37: "repeats",
    38: "dropped",
    39: "alive",
    40: "request",
}

# What each kind holds, in order after the kind. ship: 0 the player, 1 the enemy.
FIELDS = {
    # a ship let a shot go into space (ShipManager::GetNextShot returned it): the ship, where from
    # (by: "weapon" with its weapon slot, "artillery" with the index of that artillery system, or
    # "queue": the ship's own queue of crystal shards and barrage shots, slot None); or an asteroid or a
    # defense battery's shot left its queue for space (by "asteroids", "battery"; ship: its owner as the
    # game holds it, slot None); the shot, the
    # ship it flies at (space), the point it is aimed at in that ship's coordinates, its owner
    "fire": ("frame", "ship", "slot", "shot", "space", "x", "y", "owner", "by"),
    # the shield bubble's answer to the shot (ShipManager::CollisionShield), on every frame it is
    # given: answer 1 solid, 2 shield, 3 missed (the evasion roll, made at the bubble); the shot's
    # shield piercing; what the hit met (shield layers, super shield); the layers and the super
    # shield before and after. The game stops the shot on answer 2 when layers_met > piercing or
    # super_met > 0 (Projectile::CollisionCheck, 0x446f90), and lets it through otherwise
    "shield": (
        "frame",
        "ship",
        "shot",
        "piercing",
        "answer",
        "layers_met",
        "super_met",
        "layers_before",
        "layers_after",
        "super_before",
        "super_after",
    ),
    # ShipManager::DamageArea's evasion roll said miss, and the game showed "MISS" at that point
    "miss": ("frame", "ship", "shot", "x", "y"),
    # ShipManager::DamageSystem: the room hit, the system in it (None: no system), its health and
    # ion locks before and after; site: the game's call site (SITES)
    "system": (
        "frame",
        "ship",
        "room",
        "shot",
        "site",
        "system",
        "health_before",
        "health_after",
        "ion_before",
        "ion_after",
    ),
    # a write of the hull: before, after, the amount asked for; site: which game code did it (SITES);
    # room and system: the system whose explosion it is (site 0x4C871A only), else None
    "hull": ("frame", "ship", "shot", "site", "before", "after", "amount", "room", "system"),
    # the shot's own flags changed in its own update (FLAGS: one bit each), and the space it is in
    "state": ("frame", "ship", "shot", "before", "after", "space"),
    # a projectile was made (Projectile::Projectile): its owner (ship), its kind (projectile: CLASSES) and what
    # made it (MAKERS), the space it is meant for, the point it is aimed at. A crew laser (maker "crew")
    # is built with owner 1 and space 1 whoever shoots; its ship and space are those of the crew member
    # shooting instead (CrewAnimation::iShipId and currentShip: whose crew, and which ship it stands in).
    # A drone's shot is built with owner = the space the drone flies in; its ship is the drone's own
    # (Drone::iShipId) instead. A defense battery's is built with owner 0 and is nobody's (-1) after; its ship is -1.
    # Every one but a crew laser (drawn by its crew's animation, and gone with its picture) is closed by exactly one
    # "end", "dropped" or "alive" record, in a run that ended with its "final" one
    "make": ("frame", "ship", "shot", "projectile", "maker", "space", "x", "y"),
    # ShipManager::DamageArea answered (the one place a projectile reaches a ship's rooms): the ship,
    # the room the point is in (None: no room there), the shot, who asked (AREA_CALLERS), the answer
    # (true: hit), whether the hit was forced (no evasion roll unless the ship is jumping), whether
    # the ship was jumping, the point, the damage it carried
    "area": ("frame", "ship", "room", "shot", "caller", "hit", "forced", "jumping", "x", "y", "damage"),
    # ShipManager::ResistDamage said resisted, in DamageArea (RESISTS: which)
    "resist": ("frame", "ship", "shot", "what"),
    # a jump ended: the ship arrived at a beacon (ShipManager::JumpArrive)
    "arrive": ("frame", "ship"),
    # WorldManager::CreateShip put a ship at the beacon (on arrival, or after an event choice): its
    # number in the run (from 1; the flagship gets a new number at each stage), whether the call was
    # for the flagship, the ship event's hostility and the new ship's own, the flagship's stage (None)
    "ship": ("frame", "number", "boss", "event_hostile", "hostile", "stage"),
    # after a loop of the game, the fight state changed (FIGHT_STATE): the player's enemy by its number
    # (0: none; a ship no "ship" record put there is a fault), the flags, the flagship's stage (None: the
    # enemy is not the flagship); and the counters then (COUNTERS)
    "status": ("frame", "enemy", "flags", "stage", "enemy_hull", "hull", "missiles", "drone_parts", "fuel"),
    # WorldManager::OnLoop asked for one of the enemy's outcome events (OUTCOMES): its number in the run
    # (from 1; the resources records of that event and of the events its choices lead to carry it), and
    # the state and counters at that moment, before the event's window or its resources
    "outcome": ("frame", "what", "number", "enemy", "flags", "enemy_hull", "hull", "missiles", "drone_parts", "fuel"),
    # an event's resources applied to the player (WorldManager::ModifyResources), as the changes in the
    # player's counters; where (RESOURCE_SITES); the items the event asks to give (items: bits in ITEMS
    # order), those ModifyResources could not store and sent to the full-cargo event instead (full:
    # names from OVERFLOWS); whether the event puts or keeps a ship at the beacon, and a hostile one
    # (ship_present, ship_hostile); the crew members it asks to add (crew; below 0: to remove) and the
    # change in the player's living crew (crew_added); the outcome it belongs to (its number, None: no
    # outcome event)
    "resources": (
        "frame",
        "where",
        "scrap",
        "fuel",
        "missiles",
        "drone_parts",
        "items",
        "full",
        "ship_present",
        "ship_hostile",
        "crew",
        "crew_added",
        "outcome",
    ),
    # the run ended (the controller asked): the state and counters as in "status", changed or not
    "final": ("frame", "enemy", "flags", "stage", "enemy_hull", "hull", "missiles", "drone_parts", "fuel"),
    # two projectiles met in space and both end (Projectile::CollisionMoving answered 1 to the other's
    # Projectile::CollisionCheck): the target's owner (ship), the target, the shot whose update asked
    # (by; None: none), the space. Which is the target is only which the game updated second
    "down": ("frame", "ship", "shot", "by", "space"),
    # a ship began a jump (ShipManager::JumpLeave, before it takes the fuel): the ship, which call
    # (JUMP_SITES), and the fight state and counters then, as in "status"
    "jump": ("frame", "ship", "where", "enemy", "flags", "enemy_hull", "hull", "missiles", "drone_parts", "fuel"),
    # right after each status, outcome, jump and final record: each system of both ships (ship; system:
    # its name, SYSTEM_NAMES), its health and maximum, power, ion locks and room
    "system_state": ("frame", "ship", "system", "health", "max_health", "power", "ion", "room"),
    # and each member of each ship's crew list (ship: whose list; place: its place in the list), its
    # health and maximum, whether dead, a drone, out of the game, mind controlled, its room, the ship it
    # stands in (on_ship) and whose crew it is (owner)
    "crew_state": (
        "frame",
        "ship",
        "place",
        "health",
        "max_health",
        "dead",
        "drone",
        "out",
        "mind_controlled",
        "room",
        "on_ship",
        "owner",
        "animation",
        "clone_ready",
    ),
    # a crew member's health changed (vbridge.cpp, crew_change): the sum of its changes by one cause
    # since that sum was last written, at the frame of its last change; a change while a projectile was
    # being updated is written at once, with its number (projectile; None: none). ship and place: whose
    # crew list held it and where, at its last change (None: neither ship's); cause: the code address
    # the change came from (CREW_CAUSES); change: the sum, exact; calls: how many changes; health:
    # after the last; died: its health reached 0 by this cause; drone; enemy_crew: the enemy's own;
    # member: the lifetime number at the write (raw crew.number), including for an unlisted clone
    "crew": (
        "frame",
        "ship",
        "place",
        "cause",
        "change",
        "calls",
        "health",
        "projectile",
        "died",
        "drone",
        "enemy_crew",
        "member",
    ),
    # a tile of a ship began or stopped burning (its Fire's fDamage above 0, the game's own test): the
    # ship, the tile's room, the projectile being updated (shot; None: none), the tile (x, y in the
    # ship's grid), started (False: it stopped), and where the bridge saw it (SEEN: after the ship's
    # own update, after a hit on it, or before a reply, an input's or a boundary record)
    "fire_tile": ("frame", "ship", "room", "shot", "x", "y", "started", "seen"),
    # a section of a ship's hull was breached or repaired (its OuterHull's fDamage above 0): as fire_tile,
    # x and y the section's place in the ship
    "breach": ("frame", "ship", "room", "shot", "x", "y", "started", "seen"),
    # a member of a ship's crew list became an intruder there or stopped being one, by the game's own
    # test (CrewMember::GetIntruder: in a ship not its own, or mind controlled in its own) and alive: the
    # ship, its place in that list, its owner, started (False: it stopped), how (HOWS), the room it was
    # last found in, and whether it is a drone
    "intruder": ("frame", "ship", "place", "owner", "started", "how", "room", "drone"),
    # what a beam, a bomb or a defense battery's shot holds of its own CollisionCheck's verdict changed in
    # its update (projectile: which; before, after: VERDICTS' bits for it), in the space of that ship; a
    # beam's damage left after the shields, before and after. A defense battery's shot that will miss is written as it
    # is made, where the game decides it (SpaceManager::UpdatePDS)
    "verdict": ("frame", "ship", "shot", "projectile", "before", "after", "damage_before", "damage_after"),
    # a beam that went through the shields entered a room (ShipManager::DamageBeam looked up the room it is
    # at and the room it was at, and the two differ): the room, the one it was in (None: none), the damage
    # it carries there, the point; written before what it does there
    "beam": ("frame", "ship", "room", "shot", "from", "damage", "x", "y"),
    # a shot met a drone in space or was dodged by it (the CollisionMoving of SpaceDrone, HackingDrone and
    # BoarderPodDrone): the drone's owner (ship), its kind (DRONES), the shot; answer 1: it met it, and ends;
    # dodged: the drone's own roll, and the shot flies on; destroyed: this blew the drone up; its stun after
    # (the game's time); its own number; the shot's damage and ion damage
    "drone_hit": (
        "frame",
        "ship",
        "drone",
        "shot",
        "answer",
        "dodged",
        "destroyed",
        "stun",
        "number",
        "damage",
        "ion",
    ),
    # a projectile freed: its owner as the game holds it (ship; a drone's: the space the drone flew in), its
    # flags then (FLAGS), by whom (ENDS), the space it was in and the one it flew at, where it was, its kind.
    # "dead" is set by Projectile::Kill alone: out of the bounds of space (SpaceManager::OnLoop, 0x472511), a
    # beam cut short (BeamWeapon::OnUpdate, 0x42f326), or by the three that clear space
    "end": ("frame", "ship", "shot", "flags", "by", "space", "destination", "x", "y", "projectile"),
    # a shot made, never let go and never freed, as the game lost it: its owner as it was made, how (DROPS: "no_ship" an
    # asteroid SpaceManager::OnLoop took out of its generator's queue and kept nowhere, the ship it is meant for being
    # none of those in space, with its place among them and how many there are; "jumped" it waited
    # in a weapon's queue, emptied as its ship jumps; "weapon_gone", "ship_gone" it waited in
    # the queue of a weapon or a ship destroyed)
    "dropped": ("frame", "ship", "shot", "how", "destination", "ships"),
    # a shot with neither an end nor a drop at the run's end: its owner as it was made, where it is (FOUND) and the ship
    # there (of: None, no ship's)
    "alive": ("frame", "ship", "shot", "found", "of"),
    # a ship's controls (vbridge.cpp, "a ship's controls"): either ship's, as the bridge found them changed
    # between two of its looks; where: "loop" (inside ShipManager::OnLoop), "ai" (inside ShipAI::OnLoop) or
    # "elsewhere" (a shot, the player's input, an event). A system's bars: its power, battery power and bonus
    # power before and after; place: the system's place in the ship's list (a ship may have two of a kind)
    "power": (
        "frame",
        "ship",
        "system",
        "place",
        "where",
        "power_before",
        "power_after",
        "battery_before",
        "battery_after",
        "bonus_before",
        "bonus_after",
    ),
    # a system switched: cloaking and battery 0 off, 1 on; mind (control) how many it holds; hacking 0 nothing
    # sent, 1 its drone sent, 2 attached, 3 its pulse on, and the system it hacks (target; None: none)
    "switch": ("frame", "ship", "system", "place", "where", "before", "after", "target"),
    # how far a system is hacked by the other ship (ShipSystem::iHackEffect)
    "hacked": ("frame", "ship", "system", "place", "where", "before", "after"),
    # a weapon (list "weapon"), drone ("drone"), drone of the flagship's surge ("surge_drone") or hacking drone
    # ("hacking_drone") in its place (slot): its state before and after (UNIT_FLAGS); a drone's kind (DRONES) and
    # its own number (None: a weapon). Another in its place (a drone's kind or number, a weapon's blueprint): two
    # records, the one gone (after 0) and the other there (before 0)
    "unit": ("frame", "ship", "slot", "where", "list", "before", "after", "drone", "number"),
    # ShipAI's own: whether it surrendered, is escaping, has its stalemate clock running (INTENT_FLAGS), the time
    # left until it jumps. Hidden from a player
    "intent": ("frame", "ship", "where", "before", "after", "timer"),
    # the teleport a ship's AI asks for (ShipAI::iTeleportRequest) changed, where it did (by: REQUEST_SITES, "ai" its
    # own loop, "evacuation" WorldManager::OnLoop, "taken" by its ship, the act following, or none where crew of the
    # last one is still on its way): before and after, how many of its crew it wants to send over, or -1: to call them
    # back, from which room (room_before, room_after)
    "request": ("frame", "ship", "by", "site", "before", "after", "room_before", "room_after"),
    # an action taken where the game takes it (ACTS): by whom (ACT_SITES), the game's call; about: the system
    # a hack is ordered of or is on (an order waits until the hacking system has power; "switch" says when its drone
    # goes out and to which), the room a teleport takes crew from, the ship of mind control's target, the member mind
    # control lost (its number in the run) (None: nothing); before and after: 0 or 1 (a hack ordered: before, the system
    # whose order waited, None: none), a lock count (pulse), how many crew (mind control, teleports), the super shield;
    # and its upper limit, before and after (None: an act not of the super shield): set by the flagship's stage
    # (super_shield), filled by a ship's own equipment where it has no upper limit (refill_shield), charged by a drone
    # (charge_shield), drained by an AI no longer hostile (drain_shield). What ends is an act too, whoever
    # ends it: cloaking off, a hack stopped (stop_hack), mind control given up (mind_release) or one of its
    # members lost (mind_lost)
    "act": ("frame", "ship", "what", "by", "site", "about", "before", "after", "limit_before", "limit_after"),
    # a crew member told to go to a room, as it is told: whose list holds it and where (ship, place; None: neither's),
    # by whom (ORDER_SITES), the game's call; the room, the one it was bound for before (bound) and the one it is in;
    # goes: the game's answer (False: no place there, no way, or that is where it is bound already); the place in the
    # room it is told (spot; None: any, or the call has none) and whether its place is chosen anew even where it is
    # bound for the room already (anew); for the AI's own orders the task (TASKS) and its system it has in mind (None:
    # none, or not the AI's); whose crew it is, the ship it is aboard, and its number in the run, from 1: its own from
    # when the record first met it until the game destroyed it, whichever list it is in (the state's crew has the same
    # numbers)
    "order": (
        "frame",
        "ship",
        "place",
        "by",
        "site",
        "room",
        "bound",
        "in_room",
        "goes",
        "spot",
        "anew",
        "task",
        "task_system",
        "owner",
        "aboard",
        "member",
    ),
    # the AI's task for a crew member changed (CrewMember::SetTask, ClearTask): by whom (TASK_SITES; "cleared": found
    # idle, the game itself cleared it, where a member changes rooms by itself or dies; "unseen"), the task, its
    # system and its room before and after; whose crew it is and its number. The player's crew has none but idle
    "task": (
        "frame",
        "ship",
        "place",
        "by",
        "site",
        "task_before",
        "system_before",
        "room_before",
        "task",
        "system",
        "room",
        "owner",
        "member",
    ),
    # Door orders and changes without an order. Inner doors use their own ID, airlocks their ship-list place.
    # Alongside both rooms and the open transition, record forced-open and lockdown state, plus the room the AI
    # orders it for and the room of the task it has in mind (CrewAI::SafeBlowoutOxygen takes a list place for a room).
    "door": (
        "frame",
        "ship",
        "door",
        "by",
        "site",
        "room1",
        "room2",
        "open_before",
        "open",
        "forced",
        "locked",
        "airlock",
        "for_room",
        "task_room",
    ),
    # the game did again, frame after frame, what the last records of one item (a door, a crew member's orders, the
    # teleport a ship's AI asks for, one kind of its acts: item_of) before this one say: how many records those are
    # (lines), all of one frame (first); how many more were done, in their order, all of them in each frame after it (of
    # the last frame maybe the first few alone), and that last frame. Cycles gives them one by one. ship, place, of
    # (its kind) and site are the first line's, the owner too (an order: whose crew, and the member; else the ship), and
    # whether a door is an airlock. A run is ended by anything else done to its item, what changes it, and a fight's
    # start or end (vbridge.cpp, repeated): a fight's records are all of it. And by another order of what is done in one
    # frame, whatever it is done to: a frame's records, those it counts each at the place of the record it is like, are
    # in the game's order (in_order)
    "repeats": (
        "frame",
        "ship",
        "place",
        "of",
        "site",
        "first",
        "last",
        "more",
        "lines",
        "owner",
        "member",
        "airlock",
    ),
}
# What a player cannot see on the screen, and what one can, kind by kind: every field of a kind is HIDDEN (for some
# ship, room or sensor level it is; env/OBSERVATION.md has the levels), SHOWN with the part of the screen it stands on,
# or INTERNAL, the record's own numbering, in any kind. The record is read by people, by checks and, in training
# collection alone, by the value estimate (AGENTS.md, invariants); nothing that picks an action reads it. A shown field
# says what the screen shows by the time it happens; a record is no more exact about when than the screen, but for
# "frame"
INTERNAL = ("frame", "shot", "number", "member", "site", "where", "seen", "calls", "place")
HIDDEN = {
    "fire": ("x", "y"),  # where it is aimed
    "shield": (),
    "miss": (),
    "system": ("health_before", "health_after", "ion_before", "ion_after"),
    "hull": (),
    "state": ("before", "after"),
    "make": ("projectile", "maker", "space", "x", "y"),  # before it is let go it is in a queue, not on the screen
    "area": ("caller", "forced", "jumping"),
    "resist": (),
    "arrive": (),
    "ship": ("event_hostile",),
    "status": (),
    "outcome": (),
    "resources": ("ship_present", "ship_hostile", "outcome"),
    "final": (),
    "down": (),
    "jump": (),
    "system_state": ("health", "max_health", "power", "ion"),
    "crew_state": (
        "health",
        "max_health",
        "dead",
        "drone",
        "out",
        "mind_controlled",
        "room",
        "on_ship",
        "owner",
        "animation",
        "clone_ready",
    ),
    "crew": ("ship", "cause", "change", "health", "projectile", "died", "drone", "enemy_crew"),
    "fire_tile": ("room", "x", "y", "started"),
    "breach": ("room", "x", "y", "started"),
    "intruder": ("owner", "started", "how", "room", "drone"),
    "verdict": ("before", "after", "damage_before", "damage_after"),
    "beam": ("from", "damage"),
    "drone_hit": ("stun",),
    "end": ("flags", "by", "destination"),
    "dropped": ("ship", "how", "destination", "ships"),  # it is never on the screen
    "alive": ("found", "of"),
    "power": ("power_before", "power_after", "battery_before", "battery_after", "bonus_before", "bonus_after"),
    "switch": ("before", "after", "target"),  # the switch itself: the screen shows its effect, later or none
    "hacked": ("before", "after"),
    "unit": ("before", "after", "drone"),
    "intent": ("before", "after", "timer"),
    "request": ("by", "before", "after", "room_before", "room_after"),
    "act": ("what", "by", "about", "before", "after", "limit_before", "limit_after"),
    "order": ("by", "room", "bound", "in_room", "goes", "spot", "anew", "task", "task_system", "owner", "aboard"),
    "task": ("by", "task_before", "system_before", "room_before", "task", "system", "room", "owner"),
    "door": ("by", "open_before", "open", "forced", "locked", "for_room", "task_room"),
    "repeats": ("of", "first", "last", "more", "lines", "owner", "airlock"),
}
_HALF = "the half of the screen: our ship's or the enemy window"
_ROOM = "the ship's plan, its rooms always drawn"
_ICON = "the system's icon in its room on the ship's plan"
_SPACE = "the projectile drawn in the space of that ship"
_HULLS = "the hull bars, ours at the top and the enemy's in its window"
_STORES = "the counters at the top: scrap, fuel, missiles, drone parts"
_LAYERS = "the shield's rings round the ship, and the green ones of a super shield"
_WINDOW = "the event's window"
_STATE = {
    "enemy": "the enemy window",
    "flags": "the enemy window (hostile or not, destroyed, jumping) and our ship's own jump and end",
    "enemy_hull": _HULLS,
    "hull": _HULLS,
    "missiles": _STORES,
    "drone_parts": _STORES,
    "fuel": _STORES,
}
_STAGE = {"stage": "the flagship, drawn with the parts it has at each stage"}
SHOWN = {
    "fire": {
        "ship": _HALF,
        "slot": "the weapon on the ship's hull that fires",
        "space": _SPACE,
        "owner": "the ship it comes from",
        "by": "the weapon, artillery or asteroid field it comes from",
    },
    "shield": {
        "ship": _HALF,
        "piercing": "the weapon's description, the enemy's weapons' too when pointed at",
        "answer": "the shield's flash, or MISS",
        **dict.fromkeys(("layers_met", "super_met", "layers_before", "layers_after"), _LAYERS),
        **dict.fromkeys(("super_before", "super_after"), _LAYERS),
    },
    "miss": {"ship": _HALF, "x": "where MISS is written", "y": "where MISS is written"},
    "system": {"ship": _HALF, "room": "the explosion drawn at the room", "system": _ICON},
    "hull": {
        "ship": _HALF,
        **dict.fromkeys(("before", "after", "amount"), _HULLS),
        "room": "the system's icon turned red in its room",
        "system": _ICON,
    },
    "state": {"ship": "the ship it came from", "space": _SPACE},
    "make": {"ship": _HALF},
    "area": {
        "ship": _HALF,
        "room": "the explosion drawn at the room",
        "hit": "the explosion, or MISS",
        "x": "where the explosion is drawn",
        "y": "where the explosion is drawn",
        "damage": "the weapon's description, and the number the hit writes over the room",
    },
    "resist": {"ship": _HALF, "what": "RESIST, written over the room"},
    "arrive": {"ship": _HALF},
    "ship": {"boss": "the flagship, named in its window", "hostile": "the enemy window's red frame", **_STAGE},
    "status": {**_STATE, **_STAGE},
    "outcome": {"what": _WINDOW, **_STATE},
    "resources": {
        **dict.fromkeys(("scrap", "fuel", "missiles", "drone_parts"), _STORES),
        **dict.fromkeys(("items", "full", "crew", "crew_added"), _WINDOW),
    },
    "final": {**_STATE, **_STAGE},
    "down": {"ship": "the ship it came from", "by": "the two projectiles that burst", "space": _SPACE},
    "jump": {"ship": _HALF, **_STATE},
    "system_state": {"ship": _HALF, "system": _ICON, "room": _ROOM},
    "crew_state": {"ship": _HALF},
    "crew": {},
    "fire_tile": {"ship": _HALF},
    "breach": {"ship": _HALF},
    "intruder": {"ship": _HALF},
    "verdict": {"ship": _HALF, "projectile": _SPACE},
    "beam": {"ship": _HALF, "room": "the beam drawn over the room", "x": "the beam's end", "y": "the beam's end"},
    "drone_hit": {
        "ship": "whose drone it is, by its colour",
        "drone": "the drone drawn in space",
        "answer": "the drone's burst or flash",
        "dodged": "MISS at the drone",
        "destroyed": "the drone's explosion",
        "damage": "the weapon's description",
        "ion": "the weapon's description",
    },
    "end": {"ship": "the ship it came from", "space": _SPACE, "x": _SPACE, "y": _SPACE, "projectile": _SPACE},
    "dropped": {},
    "alive": {"ship": "the ship it came from"},
    "power": {"ship": _HALF, "system": _ICON},
    "switch": {"ship": _HALF, "system": _ICON},
    "hacked": {"ship": _HALF, "system": "the lock drawn on the hacked system's icon"},
    "unit": {"ship": _HALF, "slot": "the weapon's or drone's place on the ship", "list": "a weapon or a drone"},
    "intent": {"ship": "the enemy window: the only ship with one"},
    "request": {"ship": _HALF},
    "act": {"ship": _HALF},
    "order": {"ship": _HALF},
    "task": {"ship": _HALF},
    "door": {"ship": _HALF, **dict.fromkeys(("door", "room1", "room2", "airlock"), "the doors on the ship's plan")},
    "repeats": {"ship": _HALF},
}
# The record's format, written in each run's summary line ("record_format"). It changes when a kind is
# added or a kind's fields change; a run recorded in another format is not read (play the seed again).
# 22 adds each ship's drawn destination marks, member stun and the drawings around a crew order to the run record.
# 23 adds to each decision's line what the mask was given of the sounds ("heard"), and the sounds' own lines where a
# run keeps them (runner.play, sounds).
FORMAT = 23
FIGHT_STATE = ("enemy_hostile", "enemy_destroyed", "enemy_jumping", "jumping", "destroyed")  # bit 0 first
# vbridge.cpp, addr::calls_EventGenerator_GetBaseEvent, in that order; then enum Outcome: the
# flagship's (BossShip::GetSubEvent; boss_automated: its crew dead, it fights on) and the run won
OUTCOMES = (
    "crew_stuck",
    "escape",
    "surrender",
    "stalemate_surrender",
    "gotaway",
    "destroyed",
    "dead_crew",
    "boss_escaped",
    "boss_destroyed",
    "boss_automated",
    "boss_stalemate",
    "victory",
)
# vbridge.cpp, addr::calls_ShipManager_JumpLeave, in that order
JUMP_SITES = ("ImportShip", "RunCommand", "CommandGui::OnLoop", "ShipAI::OnLoop", "ShipAI::OnLoop")
# where ModifyResources was called from: WorldManager::CreateChoiceBox (an event's window opened) and
# WorldManager::PauseLoop (a choice made in it)
RESOURCE_SITES = ("CreateChoiceBox", "PauseLoop")
ITEMS = ("weapon", "drone", "augment")
# vbridge.cpp, addr::calls_EventGenerator_GetBaseEvent_full, in that order: what could not be stored
OVERFLOWS = ("weapon", "owned_augment", "drone", "augment")
OVERFLOW_ITEMS = {"weapon": "weapon", "owned_augment": "augment", "drone": "drone", "augment": "augment"}
SYSTEM_NAMES = {
    0: "shields",
    1: "engines",
    2: "oxygen",
    3: "weapons",
    4: "drones",
    5: "medbay",
    6: "pilot",
    7: "sensors",
    8: "doors",
    9: "teleporter",
    10: "cloaking",
    11: "artillery",
    12: "battery",
    13: "clonebay",
    14: "mind",
    15: "hacking",
}

# the game's call sites the record comes through (vbridge.cpp, addr::calls_*)
SITES = {
    0x4C0912: "a projectile's hit (ShipManager::DamageArea)",
    0x4C02BE: "ion spent on the shield at the bubble (ShipManager::CollisionMoving)",
    0x4C0F77: "the sun (ShipManager::SunDamage)",
    0x4C5E16: "a beam (ShipManager::DamageBeam)",
    0x62EF5D: "an event (WorldManager::PossibleDamage)",
    0x4C0C12: "a projectile's hit (ShipManager::DamageArea)",
    0x4C0F89: "the sun (ShipManager::SunDamage)",
    0x4C5E5C: "a beam (ShipManager::DamageBeam)",
    0x4C5F35: "a beam (ShipManager::DamageBeam)",
    0x41FC95: "a boarding drone (CompleteShip::AddBoarders)",
    0x4C871A: "a system exploding (ShipManager::OnLoop, after ShipSystem::GetExploded)",
    0x4FC9FC: "the debug console (CommandGui::RunCommand)",
    0x62EE3E: "an event (WorldManager::PossibleDamage)",
    0x4B7C46: "scrap with a repair augment (ShipManager::ModifyScrapCount)",
    0x4B8B3D: "the ship blowing up (ShipManager::Blowup)",
    0x56904A: "a repair bought at a store (RepairStoreBox::Purchase)",
    0x569173: "a repair bought at a store (RepairStoreBox::Purchase)",
}
PROJECTILE_HIT = 0x4C0C12  # the hull site of an ordinary projectile's hit
SYSTEM_HIT = 0x4C0912  # the system site of a hit that got past DamageArea's evasion roll
ION_AT_BUBBLE = 0x4C02BE  # the system site of ion spent on the shield system at the bubble
EXPLOSION = 0x4C871A  # the hull site of a system's explosion
BEAM_SITES = {0x4C5E5C, 0x4C5F35, 0x4C5E16}  # ShipManager::DamageBeam's hull and system writes: a beam's hit
FLAGS = ("missed", "hit_target", "started_death", "dead", "passed_target")  # Projectile, bit 0 first
SHIELD_ANSWERS = {1: "solid", 2: "shield", 3: "missed"}
LAUNCHERS = {0: "weapon", 1: "artillery", 2: "queue", 3: "asteroids", 4: "battery"}  # vbridge.cpp, enum Launcher

# The calls of Projectile::Projectile (vbridge.cpp, addr::calls_Projectile_ctor): the kind of projectile.
CLASSES = {
    0x42EBB1: "beam",
    0x42EE9C: "beam",
    0x4346E4: "bomb",
    0x444D5E: "missile",
    0x445377: "missile",
    0x44A2CE: "asteroid",
    0x44AF8C: "crew laser",
    0x44B818: "defense shot",
    0x451394: "laser",
    0x4528FA: "laser",
    0x469599: "laser",
    0x4BE5EC: "laser",
}
# What made it: the call of the kind's constructor; a laser is built in place, so the call of
# Projectile::Projectile says it.
MAKERS = {
    0x451532: "save",
    0x45252B: "weapon",
    0x469067: "drone",
    0x4514BF: "save",
    0x4529AC: "weapon",
    0x469662: "drone",
    0x45146A: "save",
    0x452855: "weapon",
    0x4694F0: "drone",
    0x4BE1E2: "crystal",
    0x42DB4F: "asteroids",
    0x451415: "save",
    0x48E1F8: "crew",
    0x451313: "save",
    0x470E28: "defense",
    0x470F7E: "defense",
}
LASER_MAKERS = {0x451394: "save", 0x4528FA: "weapon", 0x469599: "drone", 0x4BE5EC: "barrage"}
# which constructor each maker call is of, so that a (kind, maker) pair the game cannot produce is a fault
MAKER_KIND = {
    0x451532: "beam",
    0x45252B: "beam",
    0x469067: "beam",
    0x4514BF: "bomb",
    0x4529AC: "bomb",
    0x469662: "bomb",
    0x45146A: "missile",
    0x452855: "missile",
    0x4694F0: "missile",
    0x4BE1E2: "missile",
    0x42DB4F: "asteroid",
    0x451415: "asteroid",
    0x48E1F8: "crew laser",
    0x451313: "defense shot",
    0x470E28: "defense shot",
    0x470F7E: "defense shot",
}
# makers whose shots are let into space (a "fire" event) after they are made and before anything else: by a
# ship, or out of the asteroid generator's or the defense batteries' queue. The others (a drone's) are there
# at once, or never (a crew laser: drawn by its crew's animation)
LAUNCHED = {"weapon", "crystal", "barrage", "asteroids", "defense"}

# the bits of a verdict record, bit 0 first (vbridge.cpp, verdict_of). A beam: checked against the ship it
# is aimed at; through its shields now. A bomb: missed (the evasion roll when it
# arrives), stopped by a super shield, gone off. A defense battery's shot: past its target, missed
VERDICTS = {
    "beam": ("checked", "pierced"),
    "bomb": ("missed", "super_shield", "exploded"),
    "defense shot": ("passed", "missed"),
}
# vbridge.cpp, enum ShotType (the game's own Projectile::GetType)
TYPES = {0: "laser", 1: "laser", 2: "asteroid", 3: "missile", 4: "bomb", 5: "beam", 6: "defense shot"}
# DroneSystem::StringToDrone's numbers, and vbridge.cpp, HACKING_DRONE
DRONES = {
    0: "defense",
    1: "combat",
    2: "repair",
    3: "battle",
    4: "boarder",
    5: "ship_repair",
    7: "shield",
    8: "hacking",
}
# who freed a projectile (the return address of the call of its deleting destructor)
ENDS = {
    0x471DF5: "space",  # SpaceManager::OnLoop, once its Dead() says so
    0x46F789: "cleared",  # SpaceManager::Clear
    0x46F889: "cleared",  # SpaceManager::ClearProjectiles
    0x46F689: "cleared",  # SpaceManager::Restart
    0x452107: "weapon",  # ProjectileFactory::Update: made, not let go, and its weapon made another
}

WHERE = ("loop", "ai", "elsewhere")  # vbridge.cpp, enum Part
UNIT_LISTS = ("weapon", "drone", "surge_drone", "hacking_drone")
UNIT_FLAGS = ("there", "powered", "deployed", "dead", "arrived")  # bit 0 first
INTENT_FLAGS = ("surrendered", "escaping", "stalemate")  # bit 0 first
ACTS = (  # vbridge.cpp, enum Act
    "cloak",
    "battery",
    "hack",
    "pulse",
    "stop_hack",
    "mind_order",
    "mind_start",
    "mind_release",
    "send",
    "return",
    "barrage",
    "surge_drones",
    "super_shield",
    "drain_shield",
    "mind_lost",
    "refill_shield",
    "charge_shield",
)
# who did it, by the call it came through (a jmp: the call of the function it is in). A teleport's: the call of
# CompleteShip::InitiateTeleport. "system": the system's own loop carries out what was queued
ACT_SITES = {
    0x5DBDF9: "ai",  # CombatAI::OnLoop -> ShipManager::SetCloaked
    0x578F1C: "player",  # CloakingBox
    0x57B9A5: "player",
    0x63DCF3: "hacked",  # CloakingSystem::OnLoop: under a hack of 2 and more
    0x63DDA1: "expired",  # its time is over
    0x63DDB5: "not_working",  # it does not function
    0x4CD8AA: "save",  # ShipManager::ImportShip
    0x541704: "player",  # BatteryBox
    0x5417C2: "player",
    0x5E126E: "ai",  # ShipAI::OnLoop
    0x63D266: "hacked",  # BatterySystem::OnLoop
    0x63D33F: "not_working",
    0x63D357: "expired",
    0x4F4476: "player",  # CombatControl::SelectTarget -> StartHacking
    0x5E108D: "ai",  # ShipAI::OnLoop -> CombatAI::OnLoop -> StartHacking, InitiatePulse
    0x53E417: "player",  # HackBox
    0x5427A0: "player",
    0x5E1217: "ai",  # ShipAI::OnLoop -> StopHacking: its ship is no longer hostile
    0x4F4764: "player",  # CombatControl::SelectTarget -> QueueMindControl
    0x5DB120: "ai",  # CombatAI::UpdateMindControl
    0x643AD3: "system",  # MindSystem::OnLoop -> InitiateMindControl
    0x5DB049: "ai",
    0x6430CC: "jump",  # MindSystem::Jump
    0x643119: "hack_ended",  # MindSystem::SetHackingLevel
    0x643130: "hacked",
    0x643E72: "expired",  # MindSystem::OnLoop
    0x4C9363: "ship_destroyed",  # ShipManager::OnLoop -> MindSystem::ShipDestroyed
    0x643EDA: "none_held",
    0x643D9A: "no_power",  # MindSystem::OnLoop: it holds more than its power allows
    0x643B8E: "out_of_game",  # MindSystem::OnLoop drops a member it holds (vbridge.cpp, addr::mind_drops)
    0x643BA6: "dying",
    0x643BBE: "dead",
    0x643BD2: "not_controlled",  # its control was taken off elsewhere
    0x63D650: "jump",  # CloakingSystem::Jump
    0x63CD50: "jump",  # BatterySystem::Jump
    0x641F30: "ship_destroyed",  # HackingSystem::ShipDestroyed
    0x641F85: "jump",  # HackingSystem::Jump
    0x642796: "new_target",  # HackingSystem::OnLoop: a hack ordered of another
    0x6428DC: "drone_destroyed",  # HackingSystem::OnLoop
    0x421094: "ai",  # CompleteShip::OnLoop: ShipAI::GetTeleportCommand
    0x4FEE45: "player",  # CommandGui::OnLoop
    0x41A339: "ai",  # BossShip::OnLoop
    0x41A4E3: "ai",
    0x41A505: "ai",
    0x419C2A: "stage",  # BossShip::StartStage
    0x5E11DE: "ai",  # ShipAI::OnLoop -> DrainSuperShields: its ship is no longer hostile
    0x6458F3: "equipment",  # Shields::OnLoop: the ship's own, where its super shield has no upper limit
    0x466CA4: "drone",  # SuperShieldDrone::OnLoop -> Shields::AddSuperShield
}

# who changed the teleport a ship's AI asks for, by the call
REQUEST_SITES = {
    0x421269: "ai",  # CompleteShip::OnLoop -> ShipAI::OnLoop
    0x63710C: "evacuation",  # WorldManager::OnLoop -> ShipAI::SetEvacRequest
    0x63713D: "evacuation",
    0x421083: "taken",  # CompleteShip::OnLoop -> ShipAI::GetTeleportCommand
}
FOUND = ("space", "asteroid_queue", "battery_queue", "weapon", "artillery", "queue", "nowhere")  # vbridge.cpp, Found
DROPS = ("no_ship", "weapon_gone", "ship_gone", "jumped")  # vbridge.cpp, enum Dropped
SUPER_SHIELD = ("super_shield", "drain_shield", "refill_shield", "charge_shield")  # the acts that write it
TELEPORTS = ("send", "return")
TARGETED = ("hack", "pulse", "stop_hack")  # the acts about a system

# the ids of a CrewTask (CrewAI; the game has no names for them): to man a system, repair it, put a fire out, close a
# breach; nothing; it cannot move; to the medbay; to fight intruders; to the teleporter
TASKS = ("man", "repair", "fire", "breach", "idle", "stuck", "heal", "intruders", "teleport")
# who sends a crew member, by the call
ORDER_SITES = {
    0x50C4E1: "player",  # CrewControl::RButton
    0x50D281: "player",  # CrewControl::OnTouch
    0x4BEF6E: "stations",  # ShipManager::RestoreCrewPositions: back to the stations saved
    0x4BEEF0: "stations",
    0x5DC9D1: "ai_assign",  # CrewAI::AssignTask (nothing calls it)
    0x5DD1D9: "ai_heal",  # CrewAI::CheckForHealing
    0x5DD8E8: "ai_assign",  # CrewAI::AttemptToAssign
    0x5DDA47: "ai_assign",
    0x5DE51C: "ai_intruders",  # CrewAI::UpdateIntruders: crew on a ship not its own
    0x5DF54D: "ai_drones",  # CrewAI::UpdateDrones
    0x5DF7FD: "ai_drones",
    0x5DF914: "ai_drones",
    0x435191: "drone",  # CrewDrone::OnLoop: a drone's own way
    0x485858: "mind_control",  # CrewMember::SetMindControl: a place among those it now fights or joins
    0x487D3E: "own_room",  # CrewMember::OnLoop: to the first place of its own room
    0x4C4744: "system_added",  # ShipManager::AddSystem
}
# who changes the AI's task for a crew member, by the call (CrewAI's functions; "drone": CrewDrone::OnLoop)
TASK_SITES = {
    0x5DC9F8: "ai_assign",
    0x5DD1F7: "ai_heal",
    0x5DD90F: "ai_assign",
    0x5DDA6C: "ai_assign",
    0x5DDC22: "ai_update",  # CrewAI::UpdateCrewMember
    0x5DDD79: "ai_update",
    0x5DDDBC: "ai_update",
    0x5DDE01: "ai_update",
    0x5DDE3F: "ai_update",
    0x5DE04D: "ai_update",
    0x5DE3B4: "ai_intruders",
    0x5DE539: "ai_intruders",
    0x5DF56F: "ai_drones",
    0x5DF823: "ai_drones",
    0x5DF942: "ai_drones",
    0x4351CB: "drone",
    0x5DF6A1: "ai_drones",
}
# who orders a door, by the call
DOOR_SITES = {
    0x50C46C: "player",  # CrewControl::RButton, LButtonUp: the door under the pointer
    0x50E17F: "player",
    0x50D192: "player",  # CrewControl::OnTouch
    0x50D410: "player",
    0x4A4CA7: "all_doors",  # Ship::ManipulateAllDoors: the doors buttons
    0x4A4E2B: "all_doors",
    0x4A4CBE: "all_doors",
    0x4A4DCD: "all_doors",
    0x4A500C: "ai_breach",  # Ship::ManipulateDoors: of one room, asked by CrewAI::CheckForProblems alone
    0x4A506C: "ai_breach",
    0x4A4F54: "ai_breach",
    0x4A4FBC: "ai_breach",
    0x5DCC6D: "ai_fire",  # CrewAI::SafeBlowoutOxygen
    0x5DCAE3: "ai_airlocks",  # CrewAI::CloseAirlocks
    0x4A25CF: "restart",  # Ship::Restart
    0x4A2610: "restart",
    0x4AB828: "save",  # Ship::LoadState
    0x4AB8A8: "save",
}

SEEN = ("loop", "hit", "reply")  # vbridge.cpp, enum Seen
HOWS = (  # vbridge.cpp, enum How
    "boarded",
    "returned",
    "died",
    "left",
    "ship_gone",
    "mind_control",
    "control_ended",
    "restarted",
    "drone_state",
)
# where a crew member's health changed (the "crew" record's cause: the return address its stub was
# entered with, vbridge.cpp, crew_change). A call's own site (its return address) for the calls of
# DirectModifyHealth, Kill, Clone, Restart and SetHealthBoost; through a tail jump or a virtual call,
# the address of the call that led there
CREW_CAUSES = {
    0x420DC7: "teleport",  # CompleteShip::InitiateTeleport
    0x420E1F: "teleport",
    0x483E9D: "medbay",  # CrewMember::UpdateHealth: fMedbay (the medbay's healing, or the slug's room)
    0x483F43: "suffocation",  # UpdateHealth: bSuffocating (less with O2_MASKS)
    0x483F93: "fire",  # UpdateHealth: iOnFire, the fires in its room
    0x4B6CAD: "clone_healing",  # ShipManager::CloneHealing
    0x4B91FA: "boarding_drones_destroyed",  # ShipManager::DestroyBoardingDrones -> ModifyHealth
    # ShipManager::DamageCrew -> ShipDamage, from:
    0x4C03A8: "weapon_on_crew",  # ShipManager::CollisionMoving (a shot through the rooms)
    0x4C06D4: "weapon_on_crew",  # ShipManager::DamageArea (a shot's or a bomb's room)
    0x4C5C3F: "beam_on_crew",  # ShipManager::DamageBeam
    0x48735B: "melee",  # CrewMember::OnLoop: its crewTarget's ApplyDamage (a fight between crew)
    # CrewMember::Kill
    0x4B7EBF: "removed",  # ShipManager::RemoveCrewmember
    0x4B80CB: "event_kill",  # ShipManager::KillCrew (an event's removed crew)
    0x4BF834: "event_kill",  # ShipManager::KillRandomCrew
    0x4BF983: "event_kill",  # ShipManager::KillSpecificCrew
    0x4C787F: "ship_destroyed",  # ShipManager::KillEveryone (its ship blown up, or ended)
    0x4CDFED: "save",  # ShipManager::ImportShip
    0x515E23: "dismissed",  # CrewEquipBox::RemoveItem
    # CrewMember::Clone
    0x63015B: "event_clone",  # WorldManager::ModifyResources
    0x63E2D0: "clone",  # CloneSystem::CloneReady: back from the clone bay
    # CrewMember::Restart outside Clone
    0x435346: "drone_deployed",  # CrewDrone::SetDeployed
    0x435A46: "drone_deployed",  # IonDrone::SetDeployed
    # CrewMember::SetHealthBoost
    0x487AB7: "health_boost",  # CrewMember::OnLoop
    0x643C0E: "mind_control_boost",  # MindSystem::OnLoop
}

# who asked ShipManager::DamageArea (the return address of the call)
AREA_CALLERS = {
    0x446F0F: "projectile",  # Projectile::CollisionCheck
    0x433A1A: "bomb",  # BombProjectile::CollisionCheck
    0x44680B: "defense shot",  # PDSFire::CollisionCheck
    0x4B6AC5: "ShipManager::DamageTarget",
    0x4C6994: "death effect",  # ShipManager::UpdateCrewmembers: a crew member's death (EnergyAlien)
}
RESISTS = {
    0x4C0712: "rock armor",  # ROCK_ARMOR: the hull takes no damage from the hit
    0x4C07BC: "system casing",  # SYSTEM_CASING: the system takes no damage
    0x4C0AFC: "system casing (no system; answer unused)",
    0x4C59FF: "rock armor (beam)",  # ShipManager::DamageBeam: the hull takes no damage from the beam
    0x4C5CC6: "system casing (beam)",
    0x4C638A: "system casing (beam, no system; answer unused)",
}


def header_format(first):
    """The version the first line names, independent of whether the record is complete."""
    number = first.get("record", {}).get("format")
    if number is None or number < FORMAT:
        return "earlier"
    return "later" if number > FORMAT else "current"


def format_of(rows):
    """What a run file's lines (parsed, in order) are: "current" (this FORMAT, whole: its first line
    names the format and its last is the summary), "earlier" (an earlier format: no such first line,
    or a smaller number), "later" (a format this code does not know), or "incomplete" (this format,
    cut short: no summary line, or no line at all)."""
    if not rows:
        return "incomplete"
    version = header_format(rows[0])
    return "incomplete" if version == "current" and "summary" not in rows[-1] else version


def _int16(value):
    return value - 0x10000 if value & 0x8000 else value


def _none(value):
    return None if value < 0 else value


def decode(text):
    """The bridge's base64 block -> events as lists (kind first). Anything that is not a whole number
    of known records raises ValueError: the record is never read in part."""
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, TypeError) as error:
        raise ValueError(f"fight record: not base64 ({error})") from error
    if not data or len(data) % RECORD.size:
        raise ValueError(f"fight record: {len(data)} bytes is not a whole number of {RECORD.size}-byte records")
    out = []
    for frame, kind, ship, slot, number, *values in RECORD.iter_unpack(data):
        if kind not in KINDS:
            raise ValueError(f"fight record: unknown kind {kind}")
        name = KINDS[kind]
        shot = None if number == NO_SHOT else number
        if name == "fire":
            space, x, y, owner, by = values[:5]
            if by not in LAUNCHERS:
                raise ValueError(f"fight record: unknown launcher {by}")
            out.append([name, frame, ship, _none(slot), shot, space, x, y, owner, LAUNCHERS[by]])
        elif name == "shield":
            answer, met, super_met, *shields = values
            shields = [None if value == NO_VALUE else value for value in shields]  # a ship without shields
            out.append([name, frame, ship, shot, slot, answer, met, super_met, *shields])
        elif name == "miss":
            out.append([name, frame, ship, shot, *values[:2]])
        elif name == "system":
            site, system, *state = values[:6]
            if system < 0:  # no system in that room
                system, state = None, [None] * 4
            out.append([name, frame, ship, slot, shot, site, system, *state])
        elif name == "hull":
            site, before, after, amount, room, system = values[:6]
            out.append([name, frame, ship, shot, site, before, after, amount, _none(room), _none(system)])
        elif name == "state":
            out.append([name, frame, ship, shot, *values[:3]])
        elif name == "make":
            site, maker, space, x, y = values[:5]
            made = _made(site, maker)
            _shooter(made[1], ship, space, frame)
            out.append([name, frame, ship, shot, *made, space, x, y])
        elif name == "area":
            caller, hit, forced, jumping, x, y, damage = values
            if slot < -1:  # vbridge.cpp: the room is written by the lookup DamageArea always makes
                raise ValueError(f"fight record: DamageArea answered without looking up a room (frame {frame})")
            out.append(
                [name, frame, ship, _none(slot), shot, caller, bool(hit), bool(forced), bool(jumping), x, y, damage]
            )
        elif name == "resist":
            if values[0] not in RESISTS:
                raise ValueError(f"fight record: unknown ResistDamage site {values[0]:#x}")
            out.append([name, frame, ship, shot, RESISTS[values[0]]])
        elif name == "down":
            out.append([name, frame, ship, shot, None if values[0] == -1 else values[0] & 0xFFFFFFFF, values[1]])
        elif name in ("verdict", "beam", "drone_hit", "end", "dropped", "alive"):
            out.append(_shot_end(name, frame, ship, slot, shot, values))
        elif name in BOUNDARY:
            out.append(_boundary(name, frame, ship, slot, number, values))
        elif name == "system_state":
            if slot not in SYSTEM_NAMES:
                raise ValueError(f"fight record: unknown system type {slot} (frame {frame})")
            out.append([name, frame, ship, SYSTEM_NAMES[slot], *values[:5]])
        elif name in ("crew", "fire_tile", "breach", "intruder", *CONTROL_KINDS, *ORDER_KINDS):
            out.append(_state_change(name, frame, ship, slot, shot, values))
        elif name == "crew_state":
            health, top = (FLOAT.unpack(FLOAT_BITS.pack(v))[0] for v in values[:2])
            bits = values[2]
            flags_ = [bool(bits >> i & 1) for i in range(4)]
            out.append([name, frame, ship, slot, health, top, *flags_, *values[3:7], bool(bits & 16)])
        else:
            out.append([name, frame, ship])
    return out


BOUNDARY = ("ship", "status", "final", "outcome", "jump", "resources")  # the records of where fights begin and end


def _shot_end(name, frame, ship, slot, shot, values):
    """A record of what became of a shot (verdict, beam, drone_hit, end), as a list."""
    if name == "dropped":
        return [name, frame, ship, shot, _index(DROPS, slot, "drop", frame), *map(_none, values[:2])]
    if name == "alive":
        return [name, frame, ship, shot, _index(FOUND, values[0], "place of a shot", frame), _none(slot)]
    if name == "beam":
        return [name, frame, ship, slot, shot, _none(values[0]), *values[1:4]]
    if name == "drone_hit":
        answer, dodged, destroyed, stun, *rest = values
        if slot not in DRONES:
            raise ValueError(f"fight record: unknown kind of drone {slot} (frame {frame})")
        stun = FLOAT.unpack(FLOAT_BITS.pack(stun))[0]
        return [name, frame, ship, DRONES[slot], shot, answer, bool(dodged), bool(destroyed), stun, *rest]
    if name == "verdict":
        kind = TYPES.get(values[0])
        if kind not in VERDICTS:
            raise ValueError(f"fight record: a verdict of a projectile of type {values[0]} (frame {frame})")
        return [name, frame, ship, shot, kind, *values[1:5]]
    by, space, destination, x, y, kind = values[:6]
    if by not in ENDS or kind not in TYPES:
        raise ValueError(f"fight record: a projectile of type {kind} freed from {by:#x} (frame {frame})")
    return [name, frame, ship, shot, slot, ENDS[by], space, destination, x, y, TYPES[kind]]


def _state_change(name, frame, ship, slot, shot, values):
    """A crew record (the exact change, from its two halves) or a fire_tile, breach or intruder record, as a list;
    one of a ship's controls by _control."""
    if name in CONTROL_KINDS:
        return _control(name, frame, ship, slot, values)
    if name in ORDER_KINDS:
        return _order(name, frame, ship, slot, values)
    if name == "crew":
        if not shot:
            raise ValueError(f"fight record: no lifetime member number in a crew record (frame {frame})")
        cause, low, high, calls, health, by, bits = values
        change = DOUBLE.unpack(PAIR.pack(low & 0xFFFFFFFF, high & 0xFFFFFFFF))[0]
        health = FLOAT.unpack(FLOAT_BITS.pack(health))[0]
        by = None if by & 0xFFFFFFFF == NO_SHOT else by & 0xFFFFFFFF
        flags_ = [bool(bits >> i & 1) for i in range(3)]
        return [name, frame, _none(ship), _none(slot), cause & 0xFFFFFFFF, change, calls, health, by, *flags_, shot]
    if name == "intruder":
        owner, started, how, room, drone = values[:5]
        if how not in range(len(HOWS)):
            raise ValueError(f"fight record: unknown change of an intruder {how} (frame {frame})")
        return [name, frame, ship, slot, owner, bool(started), HOWS[how], room, bool(drone)]
    x, y, started, seen = values[:4]
    if seen not in range(len(SEEN)):
        raise ValueError(f"fight record: unknown place a tile was seen {seen} (frame {frame})")
    return [name, frame, ship, slot, shot, x, y, bool(started), SEEN[seen]]


CONTROL_KINDS = ("power", "switch", "hacked", "unit", "intent", "act", "request")  # the records of a ship's controls


def _control(name, frame, ship, slot, values):
    """A record of a ship's controls (CONTROL_KINDS), as a list."""
    if name == "act":
        site, about, before, after, asked, *limits = values
        what = _index(ACTS, slot, "act", frame)
        by = asked if what in TELEPORTS else site
        about = _system(about, frame) if what in TARGETED else _none(about)
        if what == "hack":
            before = _system(before, frame)
        by = ACT_SITES.get(by, f"{by & 0xFFFFFFFF:#x}")
        limits = limits if what in SUPER_SHIELD else [None, None]
        return [name, frame, ship, what, by, site, about, before, after, *limits]
    if name == "request":
        return [name, frame, ship, _site(REQUEST_SITES, values[0], "request", frame), *values[:5]]
    where = _index(WHERE, values[0] & 0xFF, "where", frame)
    if name == "intent":
        before, after, timer = values[1:4]
        return [name, frame, ship, where, before, after, FLOAT.unpack(FLOAT_BITS.pack(timer))[0]]
    if name == "unit":
        kind, before, after, drone, number = values[1:6]
        kind = _index(UNIT_LISTS, kind, "list of units", frame)
        if drone >= 0 and drone not in DRONES:
            raise ValueError(f"fight record: unknown kind of drone {drone} (frame {frame})")
        return [name, frame, ship, slot, where, kind, before, after, DRONES.get(drone), _none(number)]
    if slot not in SYSTEM_NAMES:
        raise ValueError(f"fight record: unknown system type {slot} (frame {frame})")
    head = [name, frame, ship, SYSTEM_NAMES[slot], values[0] >> 8, where]
    if name == "switch":
        return [*head, values[1], values[2], _system(values[3], frame)]
    return head + list(values[1:7] if name == "power" else values[1:3])


ORDER_KINDS = ("order", "task", "door", "repeats")  # where the crew is sent, and the doors
REPEATING = ("act", "order", "door", "request")  # the kinds whose records may be of a cycle


IDLE = TASKS.index("idle")  # with no system: as the game leaves a task it clears


def _task(packed, frame):
    """A CrewTask's id and system, as the bridge packs them, named (None, None: none was given)."""
    if packed < 0:
        return None, None
    task, system = packed & 255, (packed >> 8) - 1
    if system >= 0 and system not in SYSTEM_NAMES:
        raise ValueError(f"fight record: unknown system type {system} of a task (frame {frame})")
    return _index(TASKS, task, "task", frame), SYSTEM_NAMES.get(system)


def _system(number, frame):
    """A system by its type (None: none)."""
    if number >= 0 and number not in SYSTEM_NAMES:
        raise ValueError(f"fight record: unknown system type {number} (frame {frame})")
    return SYSTEM_NAMES.get(number)


def _site(sites, site, what, frame):
    if site not in sites:
        raise ValueError(f"fight record: unknown {what} site {site:#x} (frame {frame})")
    return sites[site]


def _order(name, frame, ship, slot, values):
    """A record of where the crew is sent or of a door (order, task, door, repeats), as a list."""
    if name == "repeats":
        packed, *rest, whose = values[:6]
        kind, lines = KINDS.get(packed & 255), packed >> 8
        if kind not in REPEATING:
            raise ValueError(f"fight record: repeats of an unknown kind {packed & 255} (frame {frame})")
        owner, member = (whose & 15, whose >> 8 or None) if kind == "order" else (ship, None)
        airlock = kind == "door" and bool(whose)
        return [name, frame, _none(ship), _none(slot), kind, *rest, lines, owner, member, airlock]
    site = values[0]
    if name == "order":
        room, bound, in_room, goes, task, whose = values[1:]
        by = _site(ORDER_SITES, site, "order", frame)
        where = [_none(room), _none(bound), _none(in_room)]
        told = [bool(goes & 1), _none((goes >> 8) - 2), bool(goes & 2)]
        aboard = whose >> 4 & 15
        who = [whose & 15, aboard if aboard in (0, 1) else None, whose >> 8 or None]
        return [name, frame, _none(ship), _none(slot), by, site, *where, *told, *_task(task, frame), *who]
    if name == "task":
        before, room_before, after, room, owner, member = values[1:]
        # found changed, no call seen: cleared by the game itself (idle, in the room it is in), or something unknown
        by = _site(TASK_SITES, site, "task", frame) if site else "cleared" if after == IDLE else "unseen"
        was = [*_task(before, frame), _none(room_before)]
        became = [*_task(after, frame), _none(room)]
        return [name, frame, _none(ship), _none(slot), by, site, *was, *became, owner, member or None]
    room1, room2, before, after, for_room, task_room = values[1:]
    if site:
        by = _site(DOOR_SITES, site, "door", frame)
    elif after & 1:
        by = "broken" if after & 2 else "unseen"
    else:
        by = "lockdown" if after & 4 else "hacked" if after & 16 else "unseen"
    state = [bool(before & 1), *(bool(after >> bit & 1) for bit in range(4))]
    rooms = [_none(room1), _none(room2)]
    return [name, frame, ship, slot, by, site, *rooms, *state, _none(for_room), _none(task_room)]


def _index(names, slot, what, frame):
    if not 0 <= slot < len(names):
        raise ValueError(f"fight record: unknown {what} call {slot} (frame {frame})")
    return names[slot]


def _boundary(name, frame, ship, slot, number, values):
    """A record of where fights begin and end, decoded (see decode)."""
    if name == "ship":
        made, event_hostile, hostile, stage = values[:4]
        # hostile -1: the new ship has no ShipManager to read it from
        hostile = None if hostile < 0 else bool(hostile)
        return [name, frame, made, bool(slot), bool(event_hostile), hostile, _none(stage)]
    if name == "resources":
        scrap, fuel, missiles, drones, items, crew, outcome = values
        full = [what for index, what in enumerate(OVERFLOWS) if items >> (3 + index) & 1]
        asked, added = _int16(crew & 0xFFFF), _int16(crew >> 16 & 0xFFFF)
        where = _index(RESOURCE_SITES, slot, "ModifyResources", frame)
        present, hostile = bool(items >> 7 & 1), bool(items >> 8 & 1)
        kept = [items & 7, full, present, hostile, asked, added, outcome or None]
        return [name, frame, where, scrap, fuel, missiles, drones, *kept]
    _registered(values[0], name, frame)
    if name == "outcome":
        return [name, frame, _index(OUTCOMES, slot, "outcome", frame), number, *values]
    if name == "jump":
        return [name, frame, ship, _index(JUMP_SITES, slot, "JumpLeave", frame), *values]
    return [name, frame, values[0], values[1], _none(slot), *values[2:]]  # status, final


def _registered(enemy, name, frame):
    """The enemy of a fight state is the number WorldManager::CreateShip gave it (0: none). -1 is a ship
    the bridge saw no CreateShip for: its fight could not be told apart from another's, a fault."""
    if enemy < 0:
        raise ValueError(f"fight record: a {name} record of an enemy no CreateShip call made (frame {frame})")


def _shooter(maker, ship, space, frame):
    """A crew laser or a drone's shot whose shooter the bridge did not see (ship -2) is a fault."""
    if maker == "crew" and (ship not in (0, 1) or space not in (0, 1)):
        raise ValueError(f"fight record: a crew laser outside CrewAnimation::UpdateShooting (frame {frame})")
    if maker == "drone" and ship not in (0, 1):
        raise ValueError(f"fight record: a drone's shot outside SpaceDrone::GetNextProjectile (frame {frame})")


def _made(site, maker):
    """(kind, maker) of a make record, or ValueError for a pair the game cannot produce."""
    if site not in CLASSES:
        raise ValueError(f"fight record: unknown Projectile::Projectile site {site:#x}")
    kind = CLASSES[site]
    if site in LASER_MAKERS:
        if maker:
            raise ValueError(f"fight record: a laser built in place inside another constructor ({maker:#x})")
        return kind, LASER_MAKERS[site]
    if MAKER_KIND.get(maker) != kind:
        raise ValueError(f"fight record: a {kind} made from {maker:#x}")
    return kind, MAKERS[maker]


class Origins:
    """What made each projectile of one run, from the record as it comes. check() raises ValueError
    for a projectile in an event with no "make" before it, a second "make" of the same number, a
    launched kind's shot doing anything before its "fire" (but its end, by the weapon that made it or with
    the space its queue was of), a
    projectile doing anything after its "end", a repeats record that fits no records (Cycles), or a projectile restored
    from a save (a restored projectile is made with a number the game replaces after the make, so that the record
    cannot follow it; the bridge also counts every restore as a fault)."""

    def __init__(self):
        self.made = {}  # shot -> maker
        self.fired = set()
        self.ended = set()
        self.cycles = Cycles()

    def check(self, batch):
        for event in batch:
            fields = named(event)
            self.cycles.add(fields)
            shot = fields.get("shot")
            if event[0] == "make":
                if fields["maker"] == "save":
                    raise ValueError(f"fight record: projectile {shot} restored from a save (frame {fields['frame']})")
                if shot in self.made:
                    raise ValueError(f"fight record: projectile {shot} made twice")
                self.made[shot] = fields["maker"]
                continue
            if shot is None:
                continue
            if shot not in self.made:
                raise ValueError(f"fight record: projectile {shot} ({event[0]}, frame {fields['frame']}) made unseen")
            if shot in self.ended:
                raise ValueError(f"fight record: projectile {shot} ({event[0]}, frame {fields['frame']}) after its end")
            if event[0] in ("end", "dropped", "alive"):
                self.ended.add(shot)
                if event[0] != "end" or fields["by"] != "space":
                    continue
            if event[0] == "verdict" and self.made[shot] == "defense":
                continue  # decided as it is made
            if event[0] == "fire":
                if shot in self.fired:
                    raise ValueError(f"fight record: projectile {shot} let go twice")
                self.fired.add(shot)
            elif self.made[shot] in LAUNCHED and shot not in self.fired:
                raise ValueError(
                    f"fight record: projectile {shot} ({self.made[shot]}) in a {event[0]} event before it was let go"
                )


ACT_ITEMS = {  # the acts that are done to the same thing, of those that may be of a cycle (vbridge.cpp, act_item)
    **dict.fromkeys(TELEPORTS, "teleports"),
    "hack": "hack",
    **dict.fromkeys(SUPER_SHIELD, "super shield"),
}


REPEATED = ("order", "door", "request", "act")  # the kinds a repeats record counts more of


def item_of(record):
    """What a record is done to, of those a repeats record counts more of, and a repeats record itself: a door, a crew
    member, what a ship's AI asks for, or what an act is done to. None: no such record."""
    repeats = record["kind"] == "repeats"
    kind = record["of"] if repeats else record["kind"]
    if kind == "order":
        return kind, record["member"]
    if kind == "door":
        return kind, record["ship"], record["place" if repeats else "door"], record["airlock"]
    if kind == "request":
        return kind, record["ship"]
    if kind == "act":
        acted = ACT_ITEMS.get(ACTS[record["place"]] if repeats else record["what"])
        return acted and (kind, record["ship"], acted)
    return None


class Cycles:
    """What a run's repeats records count, one by one. add(record), in the record's order -> the records it stands for:
    for a repeats record, those of its item done again, each with its own frame; for any other, none. ValueError: a
    repeats record that fits no such records."""

    LINES = 8  # vbridge.cpp, REPEAT_LINES

    def __init__(self):
        self.last = defaultdict(lambda: deque(maxlen=self.LINES))
        self.reach = {}  # the last frame rebuilt of each item

    def add(self, record):
        item = item_of(record)
        if record["kind"] == "repeats" and (
            item is None
            or (record["airlock"] and record["of"] != "door")
            or (record["member"] is not None) != (record["of"] == "order")
        ):
            raise ValueError(f"fight record: a repeats record of nothing (frame {record['frame']})")
        if item is None:
            return []
        if record["frame"] < self.reach.get(item, record["frame"]):
            raise ValueError(
                f"fight record: a {record['kind']} of frame {record['frame']}, rebuilt up to frame {self.reach[item]}"
            )
        if record["kind"] != "repeats":
            self.last[item].append(record)
            return []
        first, last, more, count = (record[key] for key in ("first", "last", "more", "lines"))
        lines = list(self.last.pop(item, ()))[-count:] if 0 < count <= self.LINES else []
        told = f"fight record: {record['of']} repeated from frame {first} (frame {record['frame']})"
        if len(lines) != count or not lines or any(line["frame"] != first for line in lines):
            raise ValueError(f"{told}: not {count} lines of it there")
        head = {"place": lines[0].get("place", lines[0].get("door"))}
        if record["of"] == "act":
            head["place"] = ACTS.index(lines[0]["what"])
        head |= {"ship": lines[0]["ship"], "site": lines[0]["site"], "owner": lines[0].get("owner", lines[0]["ship"])}
        if any(record[key] != value for key, value in head.items()):
            raise ValueError(f"{told}: the lines before it are of another")
        if more < 1 or last != first + 1 + (more - 1) // count:
            raise ValueError(f"{told}: {more} more of {count} lines up to frame {last}")
        if last > record["frame"]:
            raise ValueError(f"{told}: up to frame {last}, which is still to come")
        self.reach[item] = last
        return [
            line | {"frame": first + 1 + i // count, "seq": record.get("seq"), "like": line.get("seq")}
            for i, line in zip(range(more), itertools.cycle(lines), strict=False)
        ]


def in_order(records, rebuilt):
    """The records of the kinds a repeats record counts, and those it counts (rebuilt: what Cycles gave of them), each
    frame's in the order the game did them: a written one by its place in the record ("seq"), a rebuilt one by that of
    the record it is like ("like")."""
    written = [(r["frame"], r["seq"], r) for r in records if r["kind"] in REPEATED]
    return [r for *_, r in sorted([*written, *((r["frame"], r["like"], r) for r in rebuilt)], key=lambda row: row[:2])]


def named(event):
    """An event as a dict of its fields."""
    fields = FIELDS[event[0]]
    if event[0] == "crew" and len(event) == len(fields):
        raise ValueError("crew data recorded in an earlier format (play the seed again)")
    return {"kind": event[0], **dict(zip(fields, event[1:], strict=True))}


def flags(bits):
    return [name for index, name in enumerate(FLAGS) if bits >> index & 1]


def verdicts(projectile, bits):
    return [name for index, name in enumerate(VERDICTS[projectile]) if bits >> index & 1]
