"""A test driver for the store's actions. Not a player and not a baseline: it plays like the simple
bot, heads for stores it knows of, and asks the store for something in every decision, including
requests the game or the environment should refuse, so that a recorded run holds each case and the
answer to a store request beside `can` at every decision.

At each store it reaches (one visit per beacon), one request a decision, in this order, each made
when the observation offers it: close it (an arrival opens it), open it, open it again; the refusals (an
item that does not exist, one sold out, one greyed out; one dearer than the scrap, every system dearer than it
(no answer named, and then yes: the game asks nothing about what it declines) and a repair dearer than it,
which the game declines, twice the first of them with a purchase, a sale and a decline in the same decision, the
flash of the last decline
still running; a box that does not exist, an empty one);
every item it can buy, the cheapest first, until none is left that it can (a system: first with no answer
named, then no, then yes, so that each question of the game is met unanswered and answered); one hull point,
then the rest; one sale each of a cargo box, an augment, a drone, what is over capacity and, with three weapons
or more, the first weapon (those after it close up), each asked for twice in its decision (the second names what
the first has taken away); the refusals again; close the store; from the closed store, what is dearer than the
scrap once more; close it again. A step whose action `can` says the situation does not
allow is asked anyway (refused for the situation) and kept for the next decision, but the second opening,
which the situation always refuses. Everywhere else, one of the store requests in turn, and where a choice is shown the
windows closed first (nothing closes it: a choice alone, and the store an arrival opens behind it).
"""

import collections

from .simple import SimpleBot, route

ROTATION = ({"type": "buy", "item": 99}, {"type": "store_open"}, {"type": "sell", "box": 99})
NO_SUCH = 99
CAN = {"close_windows": "close"}  # the entry of `can` that speaks for a request


class StoreDriver(SimpleBot):
    name = "store-driver-v9"

    def __init__(self):
        super().__init__()
        self.turn = 0
        self.visited = set()
        self.plan, self.place = [], None
        self.asked = collections.Counter()  # how often each system item was asked for, at this visit

    # ---- the steps of a visit: obs -> a request, or None when it does not apply now ----
    @staticmethod
    def items(obs):
        return [i for i in obs["shop"]["items"] if i["kind"] not in ("repair", "repair_all")]

    def dear(self, obs):
        scrap = obs["player"]["scrap"]
        over = [i for i in self.items(obs) if i["available"] and i["price"] > scrap]
        return {"type": "buy", "item": max(over, key=lambda i: i["price"])["id"], "confirm": True} if over else None

    def probe_steps(self):
        dear = self.dear

        def missing(_obs):
            return {"type": "buy", "item": NO_SUCH}

        def sold_out(obs):
            gone = [i for i in self.items(obs) if i["left"] == 0]
            return {"type": "buy", "item": gone[0]["id"]} if gone else None

        def greyed(obs):
            grey = [i for i in self.items(obs) if not i["available"] and i["left"]]
            return {"type": "buy", "item": grey[0]["id"]} if grey else None

        def dear_systems(obs):
            scrap = obs["player"]["scrap"]
            over = [i for i in obs["shop"]["items"] if i["kind"] == "system" and i["available"] and i["price"] > scrap]
            answers = ({}, {"confirm": True})
            return [{"type": "buy", "item": i["id"], **answer} for i in over for answer in answers] or None

        def dear_repair(obs):
            return self.repair(obs, "repair_all", affordable=False)

        def amid_the_flash(obs):
            """A decline while the last one's flash runs, then a purchase, a sale and a decline while it does."""
            one, other, sold = dear(obs), self.cheapest(obs), self.sale("cargo")(obs) or self.sale("augment")(obs)
            return [one, one, other, *([sold] if sold else []), one] if one and other else None

        def no_box(_obs):
            return {"type": "sell", "box": NO_SUCH}

        def empty_box(obs):
            empty = [box for box in obs["equipment"] or () if box["holds"] is None]
            return {"type": "sell", "box": empty[0]["id"]} if empty else None

        return [missing, sold_out, greyed, dear, dear_systems, dear_repair, amid_the_flash, no_box, empty_box]

    @staticmethod
    def sale(kind, enough=1):
        def step(obs):
            held = [box for box in obs["equipment"] or () if box["kind"] == kind and box["holds"] is not None]
            return {"type": "sell", "box": held[0]["id"]} if len(held) >= enough else None

        step.twice = True
        return step

    @staticmethod
    def repair(obs, kind, affordable=True):
        scrap = obs["player"]["scrap"]
        found = [i for i in obs["shop"]["items"] if i["kind"] == kind and i["available"]]
        return {"type": "buy", "item": found[0]["id"]} if found and (found[0]["price"] <= scrap) is affordable else None

    def cheapest(self, obs):
        scrap = obs["player"]["scrap"]
        can = [i for i in self.items(obs) if i["available"] and i["price"] <= scrap]
        item = min(can, key=lambda i: (i["price"], i["id"])) if can else None
        return item and {"type": "buy", "item": item["id"], "confirm": True}

    def purchase(self, obs):
        found = self.cheapest(obs)
        if found is None:
            return None
        item = next(i for i in obs["shop"]["items"] if i["id"] == found["item"])
        if item["kind"] == "system":
            self.asked[item["id"]] += 1
            if self.asked[item["id"]] <= 2:
                answer = {"confirm": False} if self.asked[item["id"]] == 2 else {}
                return {"type": "buy", "item": item["id"], **answer}
        return found

    purchase.repeat = True

    def visit_plan(self):
        def open_(_obs):
            return {"type": "store_open"}

        def again(_obs):
            return {"type": "store_open"}

        def repair_one(obs):
            return self.repair(obs, "repair")

        def repair_all(obs):
            return self.repair(obs, "repair_all")

        def close(obs):
            return {"type": "close_windows"} if obs["shop"]["open"] else None

        again.once = True  # the situation refuses it: asked once, not kept
        probes = self.probe_steps()
        kinds = ("cargo", "augment", "drone", "over_capacity", "over_augment")
        sales = [*map(self.sale, kinds), self.sale("weapon", enough=3)]
        return [
            close,
            open_,
            again,
            *probes,
            self.purchase,
            repair_one,
            repair_all,
            *sales,
            *probes,
            close,
            self.dear,
            close,
        ]

    def next_request(self, obs):
        while self.plan:
            step = self.plan[0]
            request = step(obs)
            if request is None:
                self.plan.pop(0)
                continue
            requests = request if isinstance(request, list) else [request] * (2 if getattr(step, "twice", False) else 1)
            kind = requests[0]["type"]
            if getattr(step, "once", False) or (obs["can"][CAN.get(kind, kind)] and not getattr(step, "repeat", False)):
                self.plan.pop(0)  # asked where the situation allows it: done, whatever the answer
            return requests
        return None

    # ---- the play around the requests ----
    @staticmethod
    def toward_store(obs, actions):
        """A jump the simple bot would make goes instead toward the nearest beacon known to hold a
        store and not yet visited, if there is one (outside the flagship's sector)."""
        world = obs["map"]
        if not world["locations"] or any(place["boss"] for place in world["locations"]):
            return actions
        path = route(world["locations"], world["here"], lambda place: place["store"] and not place["visited"])
        if not path:
            return actions
        return [dict(a, beacon=path[0]) if a["type"] == "jump" else a for a in actions]

    def decide(self, obs):
        if obs["player"].get("crew_over_full") and obs["can"]["dismiss"]:
            return [{"type": "dismiss", "row": obs["crew_screen"]["rows"][-1]["row"]}], 1
        self.turn += 1
        shop, world = obs.get("shop"), obs["map"]
        if self.place is None:
            self.place = (world["sector"], None)
        if shop is not None and self.place not in self.visited:
            self.visited.add(self.place)
            self.plan = self.visit_plan()
        # no store, or one that cannot be looked at now: a visit begun waits
        asked = self.next_request(obs) if shop is not None else None
        if asked is not None:
            fight = obs.get("enemy") and obs["enemy"]["hostile"] and not obs["enemy"]["destroyed"]
            if obs.get("event") or "choice" in obs["windows"] or fight:
                # the dialog or the fight as the simple bot plays it, the store left open
                actions, frames = SimpleBot.decide(self, obs)
                return [*asked, *[a for a in actions if a["type"] != "close_windows"]], frames
            return asked, 1
        actions, frames = SimpleBot.decide(self, obs)
        first = [{"type": "close_windows"}] if "choice" in obs["windows"] else []
        actions = self.toward_store(obs, actions)
        for action in actions:
            if action["type"] in ("jump", "next_sector"):
                self.place = (world["sector"] + int(action["type"] == "next_sector"), action.get("beacon"))
                self.plan, self.asked = [], collections.Counter()
        return [*first, ROTATION[self.turn % len(ROTATION)], *actions], frames
