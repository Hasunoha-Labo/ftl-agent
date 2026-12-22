"""A test driver for the gear actions (a weapon's or drone's power, holding fire, a bomb at our own ship, changing
two weapons or drones over, the equipment screen). Not a player and not a baseline: it plays like the simple bot
and asks for one gear action first in every decision, whatever the situation (in and out of fights, with windows
open, on the star map, while the ship jumps), so that a recorded run holds each action's answer next to the `can`
the bot was given. Like the upgrade driver (v3) it makes two jumps a run in steps of its own, so that requests
also land while the star map is open and while the ship jumps. Before each of the first DWELLS jumps it stays,
while `can` lets the equipment screen open, until it has asked for each of EQUIPS once there.

The requests go round in a fixed order, each built from the observation (and while `can` lets the equipment screen
open, every other request is an equipment move instead):
  power      the next weapon slot in turn, one past the last included (not shown), asked for the power it
             does not have; the slot just turned off is asked on again next time. The simple bot's own power
             changes to the weapons and drone systems are left out (else they would give the bar back first,
             and the key would only meet a weapon already on)
  hold       the first weapon that aims at something, else slot 0
  reorder    the first and the last weapon changed over (twice in a row: back as they were); every fourth time onto
             the first place that has none instead (not shown). With two drones, every other time the drones
  equip      in turn (EQUIPS): the first weapon into the first empty weapon slot (it goes after the others); the
             first weapon onto the second (they change over); one the game would not take (a weapon onto a cargo box
             that holds a drone: blocked; else an empty cargo box as the source: empty; else a box onto itself); a
             weapon in the cargo into a free slot, else the last weapon out to an empty cargo box, else the first
             cargo box's weapon changed over with the first slot's; an augment over the limit onto the first
             augment slot, else the first augment onto the second slot (empty: it is back at once; full: blocked);
             two cargo boxes with different kinds in them, else the first cargo item onto an empty cargo box; the
             item over capacity onto the first cargo box; the first augment onto the one over the limit (the two
             change over); an augment onto a cargo box (blocked); the item over capacity into the first weapon
             slot (the slot's weapon goes over capacity and is lost at the jump); the first drone onto the second;
             a drone in the cargo into a free slot, else the last drone out to an empty cargo box. At peace carried
             out, in danger not shown (the equipment is not in the observation then)
  bomb       a bomb at our own room 0, then held at once by the next hold (it is cleared before it
             is charged; a bomb that fires on its own is the run's to show); with no bomb, slot 0
             (refused: not a bomb)
  drone      the next drone slot in turn (the first when there are none: not shown), asked for the power it
             does not have; so a drone taken off in a fight is asked on again after it, and a drone that
             is out without its power is asked on with no enemy there
Zoltan crew members are sent to the weapons' room, the second to the drones' (one order
each): their power is in the sums of the keys.
"""

from .simple import SimpleBot

WEAPONS, DRONES = 3, 4
EQUIPS = (
    "to_free_slot",
    "two_slots",
    "not_taken",
    "in_or_out",
    "augments",
    "cargo_swap",
    "overflow_to_cargo",
    "augment_over",
    "augment_to_cargo",
    "overflow_to_slot",
    "two_drones",
    "drone_in_or_out",
)
ORDER = ("power", "hold", "reorder", "equip", "bomb", "drone")


class Boxes:
    """The boxes of the equipment screen by their kind, as the observation lists them."""

    def __init__(self, equipment):
        self.of = {}
        for box in equipment or []:
            self.of.setdefault(box["kind"], []).append(box)

    def __getitem__(self, kind):
        return self.of.get(kind, [])

    def full(self, kind, holds=None):
        return [box for box in self[kind] if box["holds"] and holds in (None, box["holds"])]

    def empty(self, kind):
        return [box for box in self[kind] if not box["holds"]]


class GearDriver(SimpleBot):
    name = "gear-driver-v8"
    MAP_TRIPS = 2
    DWELLS = 3

    def __init__(self):
        super().__init__()
        self.turn = 0
        self.power_slot = 0
        self.drone_slot = 0
        self.reorders = 0
        self.equips = 0
        self.sent = set()  # the posts a Zoltan was ordered to (a handle moves when a drone joins the crew list)
        self.restore = None  # a weapon slot turned off by the driver, to be turned on again
        self.bombed = None  # the bomb's slot aimed at our ship, to be held next
        self.trips = 0
        self.dwells = 0
        self.here = 0  # how many of EQUIPS were asked for since the last jump, while the screen opens
        self.trip = []

    def power(self, obs):
        weapons = obs["player"]["weapons"]
        if self.restore is not None and self.restore < len(weapons):
            slot, self.restore = self.restore, None
            return {"type": "weapon_power", "slot": slot, "on": True}
        slot = self.power_slot % (len(weapons) + 1)
        self.power_slot += 1
        if slot == len(weapons):
            return {"type": "weapon_power", "slot": slot, "on": True}
        on = not weapons[slot]["powered"]
        if not on:
            self.restore = slot
        return {"type": "weapon_power", "slot": slot, "on": on}

    def hold(self, obs):
        weapons = obs["player"]["weapons"]
        if self.bombed is not None and self.bombed < len(weapons):
            slot, self.bombed = self.bombed, None
            return {"type": "hold_fire", "slot": slot}
        aiming = [w["slot"] for w in weapons if w["targets"]]
        return {"type": "hold_fire", "slot": aiming[0] if aiming else 0}

    def reorder(self, obs):
        self.reorders += 1
        of = "drone" if len(obs["player"]["drones"]) > 1 and self.reorders % 4 in (1, 2) else "weapon"
        items = obs["player"][f"{of}s"]
        if self.reorders % 4 == 0 or len(items) < 2:
            return {"type": f"reorder_{of}", "slot": 0, "to": len(items)}
        return {"type": f"reorder_{of}", "slot": 0, "to": len(items) - 1}

    def equip(self, obs):
        """From the observation alone, the next of EQUIPS that has boxes to be asked for; out of sight of the screen,
        the first box onto itself (not shown)."""
        boxes = Boxes(obs["equipment"])
        for _ in EQUIPS:
            found = getattr(self, EQUIPS[self.equips % len(EQUIPS)])(boxes)
            self.equips += 1
            if found:
                return {"type": "equip", "source": found[0]["id"], "target": found[1]["id"]}
        return {"type": "equip", "source": 0, "target": 0}

    def to_free_slot(self, boxes):
        weapons, free = boxes.full("weapon"), boxes.empty("weapon")
        return weapons and free and (weapons[0], free[0])

    def two_slots(self, boxes):
        weapons = boxes.full("weapon")
        return len(weapons) > 1 and weapons[:2]

    def not_taken(self, boxes):
        drones, weapons, free = boxes.full("cargo", "drone"), boxes.full("weapon"), boxes.empty("cargo")
        if drones and weapons:
            return weapons[0], drones[0]
        if free and boxes["weapon"]:
            return free[0], boxes["weapon"][0]
        return boxes["weapon"] and (boxes["weapon"][0], boxes["weapon"][0])

    def in_or_out(self, boxes):
        stored, weapons = boxes.full("cargo", "weapon"), boxes.full("weapon")
        empty, free = boxes.empty("cargo"), boxes.empty("weapon")
        if stored and free:
            return stored[0], boxes["weapon"][-1]
        if weapons and empty:
            return weapons[-1], empty[0]
        return stored and boxes["weapon"] and (stored[0], boxes["weapon"][0])

    def augments(self, boxes):
        over = boxes.full("over_augment")
        if over:
            return over[0], boxes["augment"][0]
        return boxes.full("augment") and boxes["augment"][:2]

    def cargo_swap(self, boxes):
        full = boxes.full("cargo")
        others = [box for box in full if box["holds"] != full[0]["holds"]]
        onto = others or boxes.empty("cargo")
        return full and onto and (full[0], onto[0])

    def overflow_to_cargo(self, boxes):
        over = boxes.full("over_capacity")
        return over and (over[0], boxes["cargo"][0])

    def augment_over(self, boxes):
        return boxes.full("augment") and boxes["over_augment"] and (boxes["augment"][0], boxes["over_augment"][0])

    def augment_to_cargo(self, boxes):
        return boxes.full("augment") and (boxes["augment"][0], boxes["cargo"][0])

    def overflow_to_slot(self, boxes):
        over = boxes.full("over_capacity")
        return over and (over[0], boxes["weapon"][0])

    def two_drones(self, boxes):
        drones = boxes.full("drone")
        return len(drones) > 1 and drones[:2]

    def drone_in_or_out(self, boxes):
        stored, drones = boxes.full("cargo", "drone"), boxes.full("drone")
        empty, free = boxes.empty("cargo"), boxes.empty("drone")
        if stored and free:
            return stored[0], free[0]
        return drones and empty and (drones[-1], empty[0])

    def bomb(self, obs):
        bombs = [w["slot"] for w in obs["player"]["weapons"] if w["type"] == "BOMB" and w["powered"]]
        if bombs:
            self.bombed = bombs[0]
            return {"type": "aim_self", "slot": bombs[0], "room": 0}
        return {"type": "aim_self", "slot": 0, "room": 0}

    def drone(self, obs):
        drones = obs["player"]["drones"]
        slot = self.drone_slot % max(1, len(drones))
        self.drone_slot += 1
        return {"type": "drone_power", "slot": slot, "on": not (drones and drones[slot]["powered"])}

    def zoltans(self, obs):
        rooms = {s["id"]: s["room"] for s in obs["player"]["systems"]}
        posts = [rooms[system] for system in (WEAPONS, DRONES) if system in rooms]
        crew = [c for c in obs["player"]["crew"] if c["species"] == "energy" and c.get("id") is not None]
        orders = []
        for c, post in zip(crew, posts, strict=False):
            if post not in self.sent and c["room"] != post and (obs["can"] or {}).get("move"):
                self.sent.add(post)
                orders.append({"type": "move", "crew": c["id"], "room": post})
        return orders

    def request(self, obs):
        name = ORDER[self.turn % len(ORDER)]
        self.turn += 1
        if (obs["can"] or {}).get("equip") and self.turn % 2:  # the screen opens seldom: use it
            name = "equip"
            self.here += 1
        if self.bombed is not None:  # a bomb aimed at our ship is held at once
            name = "hold"
        return getattr(self, name)(obs)

    def hand_jump(self, beacon):
        return [
            ([], 1),
            ([], 1),
            ([{"type": "jump", "beacon": beacon, "arrive": False}], 1),
        ]

    def decide(self, obs):
        ask = [self.request(obs), *self.zoltans(obs)]
        if self.trip and (obs.get("event") or obs["windows"]):
            self.trip = []
        if self.trip:
            actions, frames = self.trip.pop(0)
            return ask + actions, frames
        if obs["player"]["jumping"]:
            return ask, 30
        actions, frames = SimpleBot.decide(self, obs)
        actions = [a for a in actions if not (a["type"] == "power" and a["system"] in (WEAPONS, DRONES))]
        jumps = [a for a in actions if a["type"] in ("open_map", "jump", "next_sector")]
        if jumps and self.dwells < self.DWELLS:
            if (obs["can"] or {}).get("equip") and self.here < len(EQUIPS):
                return ask + [a for a in actions if a not in jumps], 1
            self.dwells += 1
            self.here = 0
        jumps = [a for a in jumps if a["type"] == "jump"]
        if jumps and self.trips < self.MAP_TRIPS:
            self.trips += 1
            self.trip = self.hand_jump(jumps[0]["beacon"])
            return ask + [a for a in actions if a["type"] != "jump"], 1
        return ask + actions, frames
