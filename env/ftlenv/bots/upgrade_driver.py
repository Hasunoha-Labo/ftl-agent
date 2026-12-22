"""A test driver for the upgrade actions. Not a player and not a baseline: it plays like the simple
bot and, in between, asks the game for upgrades in a fixed order, including requests the game should
refuse, so that a recorded run shows each case.

Asked for, in this order, whenever the ship button is not greyed out:
  once, before anything else: the dearest next level on offer, if the scrap does not reach it
  (the game should refuse: too little scrap);
  then the plan below, one step at a time when the scrap reaches its price;
  once, when piloting has reached its limit: one more piloting level (refused: the limit).
And at most three times in a run, in danger (the ship button greyed out): the next step of the plan
when the scrap reaches it (refused: danger).
"""

from .simple import SimpleBot

SHIELDS, ENGINES, PILOT = 0, 1, 6
REACTOR = "reactor"
# (what, the level or bar count it is bought up to)
PLAN = [(SHIELDS, 3), (REACTOR, 9), (SHIELDS, 4), (REACTOR, 10), (PILOT, 2), (PILOT, 3), (ENGINES, 3), (REACTOR, 12)]


def request(what):
    return {"type": "upgrade_reactor"} if what == REACTOR else {"type": "upgrade", "system": what}


class UpgradeDriver(SimpleBot):
    name = "upgrade-driver-v1"
    DANGER_REQUESTS = 3

    def __init__(self):
        super().__init__()
        self.probed = self.limit_asked = False
        self.danger_asked = 0

    @staticmethod
    def offer(obs, what):
        """-> (level now, price of the next one or None)."""
        player = obs["player"]
        if what == REACTOR:
            return player["reactor"]["installed"], player["reactor"]["upgrade_cost"]
        system = next((s for s in player["systems"] if s["id"] == what), None)
        return (None, None) if system is None else (system["capacity"], system["upgrade_cost"])

    def upgrades(self, obs):
        scrap = obs["player"]["scrap"]
        step = next(((what, goal) for what, goal in PLAN if (self.offer(obs, what)[0] or goal) < goal), None)
        price = self.offer(obs, step[0])[1] if step else None
        affordable = price is not None and price <= scrap
        if not obs["upgrades_allowed"]:
            if affordable and self.danger_asked < self.DANGER_REQUESTS:
                self.danger_asked += 1
                return [request(step[0])]
            return []
        if not self.probed:
            self.probed = True
            prices = [(s["upgrade_cost"], s["id"]) for s in obs["player"]["systems"] if s["upgrade_cost"] is not None]
            dearest = max(prices, default=None)
            if dearest and dearest[0] > scrap:
                return [request(dearest[1])]
        level, limit_price = self.offer(obs, PILOT)
        if level is not None and limit_price is None and not self.limit_asked:
            self.limit_asked = True
            return [request(PILOT)]
        return [request(step[0])] if affordable else []

    def decide(self, obs):
        actions, frames = super().decide(obs)
        if obs.get("event") or obs["windows"]:
            return actions, frames
        return self.upgrades(obs) + actions, frames


class UpgradeDriverV3(UpgradeDriver):
    """The second test driver: an upgrade request first in every decision, whatever the situation,
    so that a recorded run holds the action's answer at every decision and can be held against
    `upgrades_allowed` decision by decision. The request is the next step of the plan when the scrap
    reaches its price (bought, or refused for the situation), else the dearest next level the scrap
    does not reach (refused: scrap), else a system at its limit (refused: limit), else the reactor.
    Twice a run, where the simple bot is about to jump, it makes the jump in steps of its own, one
    frame each: a decision with nothing, one that opens the star map, one with nothing, one that
    presses the beacon and does not wait for the arrival; so that requests also land while the star
    map is open and while the ship jumps. While it jumps, it asks and lets 30 frames pass."""

    name = "upgrade-driver-v3"
    MAP_TRIPS = 2

    def __init__(self):
        super().__init__()
        self.trips = 0
        self.trip = []  # remaining steps of a manually timed jump

    def request(self, obs):
        scrap = obs["player"]["scrap"]
        step = next(((what, goal) for what, goal in PLAN if (self.offer(obs, what)[0] or goal) < goal), None)
        price = self.offer(obs, step[0])[1] if step else None
        if price is not None and price <= scrap:
            return request(step[0])
        systems = obs["player"]["systems"]
        dear = [
            (s["upgrade_cost"], s["id"]) for s in systems if s["upgrade_cost"] is not None and s["upgrade_cost"] > scrap
        ]
        if dear:
            return request(max(dear)[1])
        full = [s["id"] for s in systems if s["max_level"] is not None and s["upgrade_cost"] is None]
        if full:
            return request(full[0])
        return request(REACTOR)

    def decide(self, obs):
        ask = [self.request(obs)]
        if self.trip and (obs.get("event") or obs["windows"]):
            self.trip = []  # something opened on the way: no click may land on it
        if self.trip:
            step = self.trip.pop(0)
            if step == "open":
                return [*ask, {"type": "open_map"}], 1
            if step == "pick" and obs["map"]["open"]:
                actions, _ = SimpleBot.decide(self, obs)
                return ask + [dict(a, arrive=False) if a["type"] == "jump" else a for a in actions], 1
            return ask, 1
        if obs["player"]["jumping"]:  # the jump made by hand: let it arrive (the simple bot never sees one)
            return ask, 30
        actions, frames = SimpleBot.decide(self, obs)
        if self.trips < self.MAP_TRIPS and obs["player"]["fuel"] > 0 and any(a["type"] == "open_map" for a in actions):
            self.trips += 1
            self.trip = ["pause", "open", "pause", "pick"]
            return ask + [a for a in actions if a["type"] != "open_map"], 1
        return ask + actions, frames
