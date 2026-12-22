"""A test driver for the door actions. Not a player and not a baseline: it plays like the simple bot
and puts one door request first in every decision, whatever the situation, so that a recorded run
holds the answer at every decision and can be held against `can` decision by decision. Its choices
come from the decision count and the observation alone.

The requests, in a cycle of eight decisions (k counts the cycles), with space let in seldom and
briefly, so that the crew live on: while an airlock is open (and no room is being vented) the
request is close all, except that an airlock the driver opened by itself is first asked once to
close by itself; and the airlocks are opened only while every room it can see into holds
BREATHABLE oxygen or more and the decision lets at most BRIEF frames pass with no travel (else the
step clicks an inner door instead):
  0: door k (of player.doors) clicked;
  1: open all;
  2: open all again when k is a multiple of 4 (the game opens the airlocks on the second press),
     else door k+2 clicked;
  3: close all;
  4, 5: when k is 2 more than a multiple of 4, airlock k opened (closed again by the rule above);
     else door k+3, then door k+4 clicked;
  6: a crew member of ours moved to the next room, then door k+1 clicked (the move leaves the
     crew member selected, so the door is worked only after the selection is put down);
  7: a door that does not exist (not shown) when k is even, else door 0 clicked twice (as it was).
While a room it can see into burns, it vents it instead: first it moves our crew out of the room,
then closes all doors, then opens the room's airlocks or, without one, the door to a neighbour that has one and that
neighbour's airlocks, one door a decision, each only if a click opens it; it holds them open
until the room shows no fire, then closes all doors. A room it cannot vent that way, or one still
burning after VENT_LIMIT decisions, it leaves.

Of its jumps (the simple bot's choice), the first of every three is made by hand: the beacon
pressed and the ship left jumping; while it jumps, a door and open all are asked (both refused).
In the second of every three it opens the star map first, asks a door and close all there (both
refused), and closes the map again.
"""

from .simple import SimpleBot

VENT_LIMIT = 60
# the air every room it can see into must hold before it lets space in: the floor's picture (0 empty, 26 full),
# 24 a floor no redder than the second shade, a level above 88
BREATHABLE = 24
DOORS = 8  # the doors system's id
BRIEF = 60  # the most frames a decision may let pass with an airlock opened in it


def click(listing, index, kind):
    return {"type": kind, kind: index % len(listing)}


def covered(obs):
    """Whether a window is over the ship or its interior is not drawn: no door's picture is given."""
    return any(door["drawn"] is None for door in obs["player"]["doors"])


class DoorDriver(SimpleBot):
    name = "door-driver-v6"

    def __init__(self):
        super().__init__()
        self.decisions = 0
        self.vent = None  # {"room", "steps": [door requests still to make], "since"}
        self.left = set()  # rooms not to vent again
        self.alone = None  # the airlock opened by itself, to be asked once to close by itself
        self.jumps = 0

    @staticmethod
    def ours(obs):
        return [m for m in obs["player"]["crew"] if m["ship"] == 0 and m["controllable"] and m["id"] is not None]

    def vent_plan(self, obs, room):
        """The door requests that open `room` to space, or None."""
        player = obs["player"]
        airlocks = player["airlocks"] or []
        own = [i for i, a in enumerate(airlocks) if a["room1"] == room]
        if own:
            return [{"type": "airlock", "airlock": i} for i in own]
        for index, door in enumerate(player["doors"]):
            if room not in (door["room1"], door["room2"]):
                continue
            other = door["room2"] if door["room1"] == room else door["room1"]
            theirs = [i for i, a in enumerate(airlocks) if a["room1"] == other]
            if theirs:
                return [{"type": "door", "door": index}, *({"type": "airlock", "airlock": i} for i in theirs)]
        return None

    @staticmethod
    def shut(obs, step):
        """Whether a click on the door a step names opens it."""
        player = obs["player"]
        item = player["doors"][step["door"]] if "door" in step else player["airlocks"][step["airlock"]]
        return item["drawn"] == "closed" if item["setting"] is None else not item["setting"]

    def venting(self, obs):
        """-> the actions of this decision while a room is vented (moves, then at most one door request),
        or None when nothing is vented."""
        if obs["player"]["rooms"] is None:
            return None
        rooms = {r["id"]: r for r in obs["player"]["rooms"]}
        if self.vent is None:
            burning = [r["id"] for r in obs["player"]["rooms"] if r["fires"] and r["id"] not in self.left]
            for room in burning:
                steps = self.vent_plan(obs, room)
                if steps:
                    closing = {"type": "all_doors", "open": False}
                    self.vent = {"room": room, "steps": [closing, *steps], "since": self.decisions}
                    break
                self.left.add(room)
            if self.vent is None:
                return None
        room = self.vent["room"]
        fires = rooms[room]["fires"]
        if fires == 0 or self.decisions - self.vent["since"] > VENT_LIMIT:
            self.left.add(room)
            self.vent = None
            return [{"type": "all_doors", "open": False}]
        moves = []
        free = [r for r in sorted(rooms) if r != room and not rooms[r]["fires"]]
        for member in self.ours(obs):
            if member["room"] == room and free:
                moves.append({"type": "move", "crew": member["id"], "room": free[0]})
        if moves:
            return moves
        while self.vent["steps"]:
            step = self.vent["steps"].pop(0)
            if step["type"] == "all_doors" or self.shut(obs, step):
                return [step]
        return []  # held open: no request

    def request(self, obs, n, brief=True):
        """-> the door request of decision n (and a crew move before it at step 6). `brief`: the
        decision lets little time pass (no travel, a second at most), else no airlock is opened."""
        player = obs["player"]
        doors, airlocks = player["doors"], player["airlocks"] or []
        step, k = n % 8, n // 8
        # under a window the pictures are not given: none is known to be open
        ajar = [
            i
            for i, a in enumerate(airlocks)
            if (a["drawn"] not in ("closed", None) if a["setting"] is None else a["setting"])
        ]
        alone, self.alone = self.alone, None
        if ajar:  # space let in is shut out first
            if ajar == [alone]:
                return [{"type": "airlock", "airlock": alone}]
            return [{"type": "all_doors", "open": False}]
        breathable = (
            brief
            and player["rooms"] is not None
            and all(r["oxygen"] is None or r["oxygen"] >= BREATHABLE for r in player["rooms"])
        )
        if not doors:
            return [{"type": "all_doors", "open": step % 2 == 0}]
        if step == 0:
            return [click(doors, k, "door")]
        if step == 1 or (step == 2 and k % 4 == 0 and breathable):
            return [{"type": "all_doors", "open": True}]
        if step == 2:
            return [click(doors, k + 2, "door")]
        if step == 3:
            return [{"type": "all_doors", "open": False}]
        if step in (4, 5):
            if step == 4 and k % 4 == 2 and airlocks and breathable:
                self.alone = k % len(airlocks)
                return [{"type": "airlock", "airlock": self.alone}]
            return [click(doors, k + step - 1, "door")]
        if step == 6:
            crew = self.ours(obs)
            move = []
            if crew and player["rooms"]:
                member = crew[k % len(crew)]
                move = [{"type": "move", "crew": member["id"], "room": (member["room"] + 1) % len(player["rooms"])}]
            return [*move, click(doors, k + 1, "door")]
        if k % 2 == 0:
            return [{"type": "door", "door": len(doors)}]
        return self.twice(doors)

    @staticmethod
    def twice(doors):
        return [click(doors, 0, "door"), click(doors, 0, "door")]

    def decide(self, obs):
        n = self.decisions
        self.decisions += 1
        quiet = not obs.get("event") and not obs["windows"]
        doors = obs["player"]["doors"]
        if quiet and obs["player"]["jumping"]:  # a jump made by hand: asked, then let on to arrive
            return [click(doors, n, "door"), {"type": "all_doors", "open": True}], 30
        actions, frames = super().decide(obs)
        if quiet and actions and actions[-1]["type"] == "jump":
            self.jumps += 1
            if self.jumps % 3 == 1:
                actions[-1] = {**actions[-1], "arrive": False}
                frames = 1
            elif self.jumps % 3 == 2:
                there = [click(doors, n, "door"), {"type": "all_doors", "open": False}]
                actions[-1:] = [*there, actions[-1]]
        vented = self.venting(obs) if quiet and not covered(obs) else None
        brief = frames <= BRIEF and not any(a["type"] in ("jump", "next_sector", "wait") for a in actions)
        return [*(vented if vented is not None else self.request(obs, n, brief)), *actions], frames


class DoorSetter(DoorDriver):
    """Set the door to its other setting twice, then restore it, in one decision."""

    name = "door-driver-v7"

    @staticmethod
    def twice(doors):
        toggle = click(doors, 0, "door")
        setting = doors[0]["setting"]
        if setting is None:
            return [toggle, toggle]
        target = {**toggle, "open": not setting}
        return [target, target, {**toggle, "open": setting}]


class DoorAsker(DoorDriver):
    """DoorDriver with requests before its own that the game refuses: a click of every door (up to EACH a
    decision) whose setting is not given while a click on a door is taken, that is one the pointer does not select
    (forced open, locked down, hacked); and a door, an airlock and open all while the doors system does not work, is
    locked by ion or is hacked. A refusal gives the game no input, so its runs are DoorDriver's and meet what
    those met."""

    name = "door-asker-v2"
    EACH = 3

    def refused(self, obs):
        player = obs["player"]
        doors = next((s for s in player["systems"] if s["id"] == DOORS), None)
        if doors and (not doors["functioning"] or doors["ion_locks"] or doors["hack"] > 1):
            return [{"type": "door", "door": 0}, {"type": "airlock", "airlock": 0}, {"type": "all_doors", "open": True}]
        if not obs["can"]["door"]:
            return []
        unselected = [
            {"type": kind, kind: place}
            for kind, side in (("door", "doors"), ("airlock", "airlocks"))
            for place, item in enumerate(player[side])
            if item["setting"] is None
        ]
        return [unselected[(self.decisions + i) % len(unselected)] for i in range(min(self.EACH, len(unselected)))]

    def decide(self, obs):
        actions, frames = super().decide(obs)
        player = obs["player"]
        if obs.get("event") or obs["windows"] or player["jumping"] or covered(obs):
            return actions, frames
        return [*self.refused(obs), *actions], frames


class DoorPoker(SimpleBot):
    """A test driver of a case DoorDriver meets seldom: it plays like the simple bot and asks for a click of a
    door drawn open whose setting is closed, held open by crew walking through it (not one it set closed itself
    less than SHUT decisions ago). What it opened so it clicks again, SHUT decisions on, if it is open.
    Where no enemy ship is hostile it first walks our crew about at each beacon: three orders each, the last one
    back to the rooms it found them in, WALK decisions of STEP frames after each."""

    name = "door-poker-v3"
    SHUT, WALK, STEP = 8, 25, 6

    def __init__(self):
        super().__init__()
        self.decisions = 0
        self.opened, self.shut = {}, {}  # a door it set open, and one it set closed -> the decision it did
        self.homes, self.legs, self.left = {}, 0, 0

    def clicks(self, obs):
        player = obs["player"]
        if not obs["can"]["door"]:
            return []
        n = self.decisions
        for place, item in enumerate(player["doors"]):
            if (
                item["drawn"] == "open"
                and item["setting"] is False
                and n - self.shut.get(place, -self.SHUT) >= self.SHUT
            ):
                self.opened[place] = n
                return [{"type": "door", "door": place}]
        for place, when in sorted(self.opened.items()):
            item = player["doors"][place]
            if n - when >= self.SHUT and item["setting"] is not None:
                del self.opened[place]
                self.shut[place] = n  # its picture stays open a while
                return [{"type": "door", "door": place}] if item["setting"] else []
        return []

    def walk(self, obs):
        """The moves of this decision, None once the walk of this beacon is over."""
        player = obs["player"]
        crew = [m for m in player["crew"] if m["ship"] == 0 and m["controllable"] and m["id"] is not None]
        if not player["rooms"]:
            return None
        if not self.homes:
            self.legs, self.left = 0, 0
            self.homes = {m["name"]: m["room"] for m in crew}
        if self.left:
            self.left -= 1
            return []
        if self.legs == 3:
            return None
        self.legs, self.left = self.legs + 1, self.WALK
        rooms = len(player["rooms"])
        goals = [(m["room"] + 5 + self.legs) % rooms if self.legs < 3 else self.homes.get(m["name"], 0) for m in crew]
        return [{"type": "move", "crew": m["id"], "room": goal} for m, goal in zip(crew, goals, strict=True)]

    def decide(self, obs):
        self.decisions += 1
        actions, frames = super().decide(obs)
        if any(a["type"] in ("next_sector", "jump") for a in actions):
            self.homes = {}
            return actions, frames
        if obs.get("event") or obs["windows"] or obs["player"]["jumping"] or covered(obs):
            return actions, frames
        asked = self.clicks(obs)
        enemy = obs.get("enemy")
        if not (enemy and enemy["hostile"] and not enemy["destroyed"]):
            moves = self.walk(obs)
            if moves is not None:
                return [*asked, *(a for a in actions if a["type"] == "power"), *moves], self.STEP
        return [*asked, *actions], frames
