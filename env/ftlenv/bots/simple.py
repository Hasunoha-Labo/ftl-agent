"""The simplest bot that can finish a run. A baseline and an environment exerciser, not a player.

Rules: head for the exit by the shortest route; take the first enabled event option; in a fight
give the weapons power and fire everything at the enemy's shield room; leave a fight that has
lasted three minutes; never buy or upgrade.
"""

from collections import deque

SHIELDS, ENGINES, OXYGEN, WEAPONS, MEDBAY = 0, 1, 2, 3, 5
PRIORITY = [(SHIELDS, 99), (OXYGEN, 1), (ENGINES, 1), (WEAPONS, 99), (ENGINES, 99), (MEDBAY, 1)]


def route(locations, start, is_goal):
    previous, queue = {start: None}, deque([start])
    while queue:
        a = queue.popleft()
        if is_goal(locations[a]) and a != start:
            path = []
            while a is not None:
                path.append(a)
                a = previous[a]
            return path[::-1][1:]
        for b in locations[a]["links"]:
            if b not in previous:
                previous[b] = a
                queue.append(b)
    return None


class SimpleBot:
    name = "simple-v1"
    FIGHT_LIMIT = 180  # game seconds

    def __init__(self):
        self.fight_start = None

    def power_plan(self, obs):
        systems = {s["id"]: s for s in obs["player"]["systems"]}
        budget = obs["player"]["reactor"]["max"]
        target = {}
        for system, wanted in PRIORITY:
            if system not in systems or budget <= 0:
                continue
            s = systems[system]
            usable = s["health"] - (s["capacity"] - s["max_health"]) if "health" in s else s["capacity"]
            usable = max(0, min(s["capacity"], usable))
            level = min(wanted, usable, target.get(system, 0) + budget)
            budget -= level - target.get(system, 0)
            target[system] = level
        lower = [{"type": "power", "system": k, "level": v} for k, v in target.items() if systems[k]["power"] > v]
        raise_ = [{"type": "power", "system": k, "level": v} for k, v in target.items() if systems[k]["power"] < v]
        return lower + raise_

    def decide(self, obs):
        """obs is the visible observation (ftlenv.visible.mask). Returns (actions, frames_to_advance)."""
        if obs.get("event"):
            option = next(o["index"] for o in obs["event"]["options"] if o["enabled"])
            return [{"type": "choose", "choice": option}], 0
        if "choice" in obs["windows"]:  # dialog still opening
            return [], 1
        if obs["windows"]:
            return [{"type": "close_windows"}], 0
        world = obs["map"]
        if world["choosing_sector"]:
            sector = world["sectors"][world["current_sector"]]["links"][0]
            return [{"type": "next_sector", "sector": sector}], 0
        if world["open"]:
            return self.navigate(obs)
        actions = self.power_plan(obs)
        enemy = obs.get("enemy")
        if enemy and enemy["hostile"] and not enemy["destroyed"]:
            rooms = {s["id"]: s["room"] for s in enemy["systems"]}
            room = rooms.get(SHIELDS, rooms.get(WEAPONS, 0))
            for w in obs["player"]["weapons"]:
                if enemy["rooms"] and w["powered"] and w["targets"] == 0:
                    actions.append({"type": "aim", "slot": w["slot"], "room": room})
            if self.fight_start is None:
                self.fight_start = obs["time"]
            charged = obs["player"]["ftl_charge"] >= obs["player"]["ftl_charge_max"]
            if obs["time"] - self.fight_start < self.FIGHT_LIMIT or not charged:
                return actions, 60
        else:
            self.fight_start = None
        if obs["can"] and obs["can"]["open_map"]:
            return [*actions, {"type": "open_map"}], 0
        return actions, 120

    @staticmethod
    def navigate(obs):
        world = obs["map"]
        can = obs["can"]
        if can["wait"] and not can["jump"]:
            return [{"type": "wait"}], 0
        if not can["jump"]:
            return ([{"type": "close_windows"}], 0) if can["close"] else ([], 120)
        here = world["locations"][world["here"]]
        boss = any(place["boss"] for place in world["locations"])
        if here["exit"] and not boss:
            if can["open_sector_map"]:
                return [{"type": "open_sector_map"}], 0
            if can["next_sector"]:
                return [{"type": "next_sector"}], 0
        path = route(
            world["locations"], world["here"], (lambda place: place["boss"]) if boss else (lambda place: place["exit"])
        )
        if not path:  # already on the goal (e.g. sitting on the flagship's beacon after it left): any neighbour
            path = [here["links"][0]]
        return [{"type": "jump", "beacon": path[0]}], 0
