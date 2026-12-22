"""A test driver for the crew's own operations and the distress signal. Not a player and not a baseline: it
plays like the simple bot and, in between, asks for dismissals, lockdowns and the crew's stations, including
requests the game should refuse, so that a recorded run shows each case (scripts/rostercheck.py watches each one).

Each decision begins with one request, in turn:
  a dismissal, of a row of the crew screen: of one who is not among ours aboard (on the enemy ship, or waiting for
    the clone bay) if there is one, else the last that is not a Crystal, whenever the ship has more crew than it
    takes (the game holds the crew screen open: the request must be done); else, where `can` says it can be done,
    of the first row wherever the game counts more of ours than it shows (visible.py, player.crew_count: after an
    event that took a member), be it the last of them; of one not among ours aboard at once, and from the sixtieth
    decision on, while we have more than `keep`
    (three), up to twice a run; else, where `can` says it cannot, of the first row (refused, or not shown);
  a lockdown: by a Crystal, one aboard the enemy ship first, ready or not (done, or refused: not ready), or, once a run,
    by a crew member with no ability (refused).
With no enemy and no window, STATIONS decisions after the last time: the stations saved, then the first two crew
members aboard sent to each other's rooms, and, when they have had the time to get there, all sent
back to their stations. Before the first saving, once, sent back.
While the crew screen is held open the simple bot's own actions are left out (the request that comes first empties
the screen) but for the answer to an event dialog and the closing of a store, which take the input ahead of it.
Where the simple bot would wait and can, it opens the star map first, presses the distress button if the signal does not
stand as `signal` says ("on", "off", or the two in turn, from on), and waits: a decision each, by what is shown.
With `after_full` all of that begins when the game first holds the crew screen open: until then it is the simple bot.
With `after_stale` the simple bot plays, but for that one dismissal, at the first decision it can be asked for at.
"""

from .simple import SimpleBot


def stale(player):
    """Whether the game counts more of ours than are shown, aboard either ship, waiting or between the two."""
    return player["crew_count"] > sum(len(player[name]) for name in ("crew", "crew_waiting", "crew_between"))


class RosterDriver(SimpleBot):
    name = "roster-driver-v3"
    DISMISSALS = 2  # done in a run where `can` allows, besides the ones the full crew screen asks for
    LATER = 60  # decisions before the first dismissal `can` allows: a crew reward may come first
    STATIONS = 12

    def __init__(self, signal="alternate", keep=3, after_full=False, after_stale=False):
        super().__init__()
        self.signal, self.keep, self.after_full, self.after_stale = signal, keep, after_full, after_stale
        self.turn = self.saved = self.waits = self.dismissed = 0
        self.asked_none = self.asked_unsaved = False
        self.sent = 0  # game time the crew were sent to each other's rooms at, 0: not

    def dismissal(self, obs):
        rows, player = obs["crew_screen"]["rows"], obs["player"]
        if not obs["can"]["dismiss"]:  # whether or not the rows are shown
            return [{"type": "dismiss", "row": 0}]
        aboard = {m["id"] for m in player["crew"] if m["ship"] != 1}
        away = [row["row"] for row in rows if row["crew"] not in aboard]
        ours = [row["row"] for row in rows if row["crew"] in aboard and row["species"] != "crystal"]
        if player["crew_over_full"] or obs["crew_screen"]["locked"]:
            return [{"type": "dismiss", "row": (away or ours)[-1]}]
        if stale(player):
            return [{"type": "dismiss", "row": 0}]
        if away:
            return [{"type": "dismiss", "row": away[0]}]
        late = self.turn >= self.LATER and self.dismissed < self.DISMISSALS
        if ours and late and player["crew_count"] > self.keep:
            self.dismissed += 1
            return [{"type": "dismiss", "row": ours[-1]}]
        return []

    def lockdown(self, obs):
        crew = [m for m in obs["player"]["crew"] if m["box"] is not None]
        crystals = [m for m in crew if m["ability"]]
        crystal = next((m for m in crystals if m["ship"] == 1), crystals[0] if crystals else None)
        if crystal:
            return [{"type": "lockdown", "crew": crystal["id"]}]
        if crew and not self.asked_none:
            self.asked_none = True
            return [{"type": "lockdown", "crew": crew[0]["id"]}]
        return []

    def stations(self, obs):
        aboard = [m for m in obs["player"]["crew"] if m["ship"] != 1 and m["room"] is not None]
        if len(aboard) < 2 or obs["enemy"] or obs["windows"] or not obs["can"]["save_stations"]:
            return []
        if not self.asked_unsaved:
            self.asked_unsaved = True
            return [{"type": "return_stations"}]
        if self.sent:
            if obs["time"] - self.sent < 8:
                return []
            self.sent = 0
            return [{"type": "return_stations"}]
        if self.turn - self.saved < self.STATIONS:
            return []
        self.saved = self.turn
        first, second = aboard[:2]
        self.sent = obs["time"]
        return [
            {"type": "save_stations"},
            {"type": "move", "crew": first["id"], "room": second["room"]},
            {"type": "move", "crew": second["id"], "room": first["room"]},
        ]

    def signalled(self, actions, obs, frames):
        if not actions or actions[-1]["type"] != "wait":
            return actions, frames
        shown = obs["map"]["distress_signal"]
        if shown is None:
            return actions, frames
        if shown is not (self.signal == "on" or (self.signal == "alternate" and self.waits % 2 == 0)):
            return [{"type": "distress_signal"}], frames
        self.waits += 1
        return [{"type": "wait"}], frames

    def decide(self, obs):
        if self.after_stale:
            if not (stale(obs["player"]) and obs["can"]["dismiss"] and not self.dismissed):
                return super().decide(obs)
            self.dismissed = 1
            return [{"type": "dismiss", "row": 0}], 1
        full = obs["crew_screen"]["locked"] or obs["player"]["crew_over_full"]
        if self.after_full and not full:
            return super().decide(obs)
        self.after_full = False
        self.turn += 1
        ask = self.dismissal(obs) if self.turn % 2 else self.lockdown(obs)
        actions, frames = super().decide(obs)
        if full:
            return ask + [action for action in actions if action["type"] in ("choose", "close_windows")], 1
        ask = ask + self.stations(obs)
        actions, frames = self.signalled(actions, obs, frames)
        return ask + actions, frames


class AfterStale(RosterDriver):
    """The same with `after_stale`, for the tools that give a bot no options (census.py)."""

    name = "roster-driver-v3-after-stale"

    def __init__(self):
        super().__init__(after_stale=True)
