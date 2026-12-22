"""What a batch of recorded runs actually exercised, and what it did not.

    coverage.py NAME [NAME ...]        (census folders under env/runs)

Reads every decision of every run (the raw states) and counts what was met: sectors, hazards,
enemy ships with their systems, weapons, drones and crew, what happened to the player's ship,
windows and dialogs, the flagship's stages, the actions used and the ones the game refused.
The lists of things never met are as much the point as the counts. Runs that are no runs of play (a test
fixture, a replay, a branch: ftlenv/kinds.py) are told apart, each kind by itself: paths they reached are no
evidence of what play reaches.
"""

import collections
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import kinds
from ftlenv.game import own_line, result_name

RUNS = Path(__file__).resolve().parents[1] / "runs"
WINDOWS = ("choice", "store", "gameover", "ship", "upgrades", "crew", "equipment", "menu", "options", "input")
WINDOWS += ("leave_crew", "write_error")
ACTIONS = ("choose", "close_windows", "jump", "next_sector", "wait", "power", "aim", "move")
SYSTEMS = ("shields", "engines", "oxygen", "weapons", "drones", "medbay", "pilot", "sensors", "doors", "teleporter")
SYSTEMS += ("cloaking", "artillery", "battery", "clonebay", "mind", "hacking")
ADVANCED = ("battery", "clonebay", "mind", "hacking")  # systems that exist only with Advanced Edition
FLAGSHIP = ("BOSS_1_", "BOSS_2_", "BOSS_3_")  # its three stages; other blueprints also start with BOSS_
HAZARDS = ("nebula", "storm", "sun_level", "pulsar_level", "pds", "asteroids")
BETWEEN_SECTORS = "(between sectors)"  # the place of a state with no current beacon


def runs_of(name):
    return sorted((RUNS / name).glob("*.jsonl.gz"), key=lambda p: int(p.name.split(".")[0]))


class Coverage:
    def __init__(self):
        self.count = collections.defaultdict(collections.Counter)  # what -> item -> decisions it was seen at
        self.runs = collections.defaultdict(collections.Counter)  # what -> item -> runs it was seen in
        self.summaries = []
        self.decisions = 0
        self.fight_seconds = []
        self.stage_seconds = collections.defaultdict(list)
        self.starts = collections.Counter()
        self.flagship_runs = 0  # runs in which the flagship was fought

    def see(self, seen, what, item):
        self.count[what][item] += 1
        seen.add((what, item))

    def place(self, seen, raw, row):
        """Where the ship is, what is open on screen, what was asked of the game and what it answered."""
        world = raw["map"]
        if world.get("current_sector") is None:  # the secret sector is not one of `sectors`
            self.see(seen, "sector kinds", "secret")
        else:
            sector = world["sectors"][world["current_sector"]]
            self.see(seen, "sector kinds", f"{sector['type']} ({sector['name']})")
        self.see(seen, "sector number", world["sector"] + 1)
        if "here" in world:
            self.see(seen, "beacon events (internal names)", world["locations"][world["here"]].get("event_name"))
        else:  # the sector jump runs: the game has no current beacon (StarMap::currentLoc, lua/observe.lua)
            self.see(seen, "beacon events (internal names)", BETWEEN_SECTORS)
        for hazard in HAZARDS:
            if raw["space"][hazard]:
                self.see(seen, "hazards", hazard)
        for window in raw["windows"]:
            self.see(seen, "windows", window)
        if raw.get("event"):
            self.see(seen, "dialogs by number of options", len(raw["event"]["options"]))
            for option in raw["event"]["options"]:
                self.see(seen, "dialog option kinds", f"kind {option['kind']}, enabled {option['enabled']}")
        why = {item["request"]: item["why"] for item in row.get("evidence", ()) if "why" in item}
        actions, results = row["actions"], row["results"]
        if "freeze" in row and len(results) < len(actions):
            self.see(seen, "actions", actions[len(results)]["type"])  # sent, but never answered
            actions = actions[: len(results)]  # the remaining requests were never sent
        for number, (action, result) in enumerate(zip(actions, results, strict=True)):
            self.see(seen, "actions", action["type"])
            if not result["ok"]:
                self.see(seen, "refused actions", f"{action['type']}: {why.get(number, result['error'])}")
            elif isinstance(result.get("result"), dict) and result["result"].get("interrupted"):
                self.see(seen, "travel ended by", result["result"]["interrupted"])
        if row.get("step") and row["step"].get("interrupted"):
            self.see(seen, "steps ended by", row["step"]["interrupted"])

    def own_ship(self, seen, player):
        for system in player["systems"]:
            self.see(seen, "player systems", system["name"])
            for key, label in (("hack", "hacked"), ("ion_locks", "ioned")):
                if system[key] > 0:
                    self.see(seen, "done to the player", f"{system['name']} {label}")
            if system["health"] < system["max_health"]:
                self.see(seen, "done to the player", f"{system['name']} damaged")
        for weapon in player["weapons"]:
            self.see(seen, "player weapons", weapon["name"])
        for drone in player.get("drones") or []:
            self.see(seen, "player drones", drone["name"])
        for member in player["crew"]:
            if member["dead"]:
                continue
            if member["owner"] == 0:
                self.see(seen, "player crew species", member["species"])
                if member["mind_controlled"]:
                    self.see(seen, "done to the player", "crew mind-controlled")
            else:
                self.see(seen, "boarders (species)", member["species"])
        if any(room["fires"] for room in player["rooms"]):
            self.see(seen, "done to the player", "fire")
        if any(room["breaches"] for room in player["rooms"]):
            self.see(seen, "done to the player", "hull breach")
        if not player["sensors"][0]:
            self.see(seen, "done to the player", "own interior not visible")
        self.see(seen, "sensors provide (own rooms, enemy rooms, enemy power, enemy charge)", str(player["sensors"]))

    def other_ship(self, seen, enemy, space):
        for system in enemy["systems"]:
            self.see(seen, "enemy systems", system["name"])
        for weapon in enemy["weapons"]:
            self.see(seen, "enemy weapons", weapon["name"])
        for drone in enemy.get("drones") or []:  # what it carries, deployed or not
            self.see(seen, "enemy drones carried", drone["name"])
        for member in enemy["crew"]:
            self.see(seen, "enemy crew species", member["species"])
        for key, label in (("cloaked", "cloaked"), ("automated", "automated ship"), ("jumping", "jumping away")):
            if enemy[key]:
                self.see(seen, "enemy states", label)
        if (enemy.get("shields") or {}).get("super", 0) > 0:
            self.see(seen, "enemy states", "super shield up")
        # the raw lists also hold drones still in a bay and shots that have ended: not counted
        for drone in space["drones"]:
            if drone.get("deployed"):
                self.see(seen, "drones in space", f"{drone['name']} (owner {drone['owner']})")
        for shot in space["projectiles"]:
            if not shot.get("dead"):
                self.see(seen, "projectiles in flight (type, owner)", f"{shot['type']}, {shot['owner']}")

    def run(self, path, take=(kinds.PLAY,)):
        """take: the kinds of run read (ftlenv/kinds.py); another is refused."""
        seen = set()
        fight = None  # (enemy name, time the fight was first seen)
        for row in kinds.rows(path, take):
            if "summary" in row:
                self.summaries.append(row["summary"])
                continue
            if "raw" not in row:  # a line of the fight record (ftlenv/events.py)
                continue
            raw = row["raw"]
            self.decisions += 1
            player, enemy, now = raw["player"], raw.get("enemy"), raw["sim_time"]
            if row["n"] == 0:
                key = f"difficulty {raw['difficulty']}, Advanced Edition {raw['advanced_edition']}"
                self.starts[f"{key}, scrap {player['scrap']}, ship {player['name']}"] += 1
            self.place(seen, raw, row)
            self.own_ship(seen, player)
            fighting = bool(enemy and enemy["hostile"] and not enemy["destroyed"])
            if fight and (not fighting or enemy["name"] != fight[0]):
                self.fight_seconds.append(now - fight[1])
                if fight[0].startswith(FLAGSHIP):
                    self.stage_seconds[fight[0]].append(now - fight[1])
                fight = None
            if enemy:
                self.see(seen, "ships met", enemy["name"])
            if fighting:
                fight = fight or (enemy["name"], now)
                self.see(seen, "ships fought", enemy["name"])
                self.other_ship(seen, enemy, raw["space"])
        for what, item in seen:
            self.runs[what][item] += 1
        if any(what == "ships fought" and item.startswith(FLAGSHIP) for what, item in seen):
            self.flagship_runs += 1

    def report(self, names, kind=kinds.PLAY):
        total = len(self.summaries)
        of = "" if kind == kinds.PLAY else f"{kind.upper()} "
        print(f"== {', '.join(names)}: {total} {of}runs, {self.decisions} decisions")
        print("   started as:", dict(self.starts))
        print("   outcomes:", dict(collections.Counter(result_name(s) for s in self.summaries)))
        print(f"   runs that fought the flagship: {self.flagship_runs} of {total}")
        print(
            "   the game's own closing words:",
            dict(collections.Counter(s["ending"] for s in self.summaries if s.get("ending"))),
        )
        for summary in self.summaries:
            if summary["outcome"] != "victory":
                where = f"sector {summary.get('sector')} at {summary.get('where')}"
                detail = own_line(summary.get("detail", ""))[-200:]
                print(
                    f"     seed {summary['seed']}: {result_name(summary)}, {where} "
                    f"{summary.get('failure', '')} {detail}"
                )
        walls = sorted(s["wall"] for s in self.summaries)
        games = sorted(s["game_seconds"] for s in self.summaries)
        if walls:
            for label, values in (("wall", walls), ("game", games)):
                middle = statistics.median(values)
                print(f"   {label} seconds per run: min {values[0]:.0f}, median {middle:.0f}, max {values[-1]:.0f}")
            print("   wall seconds by seed:", {s["seed"]: round(s["wall"]) for s in self.summaries})
        if self.fight_seconds:
            fights = sorted(self.fight_seconds)
            middle = statistics.median(fights)
            print(f"   fights: {len(fights)}, game seconds each: median {middle:.0f}, max {fights[-1]:.0f}")
        for stage, seconds in sorted(self.stage_seconds.items()):
            print(f"   {stage}: fought {len(seconds)} times, game seconds median {statistics.median(seconds):.0f}")
        for what in sorted(self.count):
            items = sorted(self.count[what].items(), key=lambda item: (-self.runs[what][item[0]], str(item[0])))
            listed = ", ".join(f"{item} ({self.runs[what][item]} runs)" for item, _ in items[:60])
            more = f", ... and {len(items) - 60} more" if len(items) > 60 else ""
            print(f"   {what} [{len(items)}]: {listed}{more}")
        print("   -- never met in these runs --")
        for what, known in (
            ("windows", WINDOWS),
            ("actions", ACTIONS),
            ("enemy systems", SYSTEMS),
            ("player systems", SYSTEMS),
            ("hazards", HAZARDS),
        ):
            missing = [item for item in known if item not in self.count[what]]
            print(f"   {what}: {', '.join(missing) or 'none missing'}")
        advanced = [name for name in ADVANCED if name in self.count["enemy systems"]]
        dlc = sum(1 for name in self.count["ships fought"] if name.endswith("_DLC"))
        print(f"   Advanced Edition content met: enemy systems {advanced}; {dlc} ship blueprints ending in _DLC fought")


def main():
    read, refused = {kinds.PLAY: Coverage()}, []
    for name in sys.argv[1:]:
        for path in runs_of(name):
            try:
                kind = kinds.of_record(path).name
                read.setdefault(kind, Coverage()).run(path, (kind,))
            except kinds.Disagrees as error:
                refused.append(f"{path}: {error}")
    for kind in kinds.KINDS:  # what was met is told of the runs of play, and of each other kind apart
        if kind in read:
            read[kind].report(sys.argv[1:], kind)
    for line in refused:
        print(f"REFUSED: {line}")


if __name__ == "__main__":
    main()
