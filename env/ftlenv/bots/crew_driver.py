"""A test driver for the crew order ("move"). Not a player and not a baseline: it plays like the
simple bot and, in between, asks for crew orders in the situations a recorded run should show, from
the visible observation alone:
  free     a member to a room of our ship where fewer of our crew stand than the room has slots;
  full     a member to a room whose every slot one of our crew stands in (the game may decline);
  fight    either of the two while a hostile ship is there, so that the orders meet the fight;
  window   an order while an event dialog is shown (the environment refuses before any input).
One request every PERIOD of its own decisions, free and full in turn (none when no room is so);
the window case at every WINDOW_EVERY-th event dialog. The room's slots are its size in squares of
35 pixels, as the game lays them out; which slots are taken by members on their way is not in the
observation.
"""

from .simple import SimpleBot

SQUARE = 35  # the game's tile, in pixels (ShipGraph: a room's slots are its squares)


def slots(room):
    return (room["w"] // SQUARE) * (room["h"] // SQUARE)


class CrewDriver(SimpleBot):
    name = "crew-driver-v1"
    PERIOD = 3
    WINDOW_EVERY = 2

    def __init__(self):
        super().__init__()
        self.turn = self.asked = self.events = 0

    @staticmethod
    def order(obs, want_full):
        """-> a move to a full room (want_full) or a free one, of a member who stands elsewhere, or None."""
        player = obs["player"]
        crew = [c for c in player["crew"] if c["ship"] == 0]
        standing = {}
        for member in crew:
            standing[member["room"]] = standing.get(member["room"], 0) + 1
        rooms = [r for r in player["rooms"] or () if (standing.get(r["id"], 0) >= slots(r)) == want_full]
        for room in sorted(rooms, key=lambda r: r["id"]):
            member = next((c for c in crew if c["room"] != room["id"]), None)
            if member is not None:
                return {"type": "move", "crew": member["id"], "room": room["id"]}
        return None

    def decide(self, obs):
        actions, frames = super().decide(obs)
        if not obs["started"] or not obs["player"]["crew"]:
            return actions, frames
        if obs.get("event"):
            self.events += 1
            if self.events % self.WINDOW_EVERY == 0:
                move = self.order(obs, want_full=False) or self.order(obs, want_full=True)
                return ([move] if move else []) + actions, frames
            return actions, frames
        if obs["windows"]:
            return actions, frames
        self.turn += 1
        if self.turn % self.PERIOD:
            return actions, frames
        self.asked += 1
        move = self.order(obs, want_full=self.asked % 2 == 0)
        return ([move] if move else []) + actions, frames
