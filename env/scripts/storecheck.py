"""Checks of the store's actions on the running game, beyond what a recorded run shows. Inside the
container, one instance at a time (it holds its display like any other command):

    python3 /env/scripts/storecheck.py s1-NAME --seeds 13-20 --question "..." [--difficulty hard]
        [--advanced on] [--scrap N] [--inject STAGE]

It plays the store test driver (ftlenv/bots/store_driver.py: a store request in every decision)
through runner.play, as census does, and writes the same records to env/runs/NAME, plus
checks/SEED.jsonl.gz: one line per store request with what was asked, `can` for it, the answer, and
  - for a refusal, and for a decline the store's windows and page aside (it was opened and turned to ask), whether
    the game was left exactly as it was: the whole state read again right
    after (counters that move by design aside) equal to the state read just before, the loop
    counter unmoved (no application loop ran), and the game's own save file (continue.sav) byte for
    byte the same (a decline that opened the store: the game saves then, visible.ROUTES "store");
  - whether the answer agrees with `can`: a refusal for the situation exactly where `can` is false;
  - after a request done, from a state read anew: every value drawn of every drawn box of the ship and of the store
    in its place, and every count (`wrong`, came_of, whose rules are not the request's own);
  - after a request done with the store left open, every box of the store as the state
    shows it (light and price, lua/observe.lua's reading of the game's rules) against the game's own
    light, price and stock (the reading store_box; with the sell tab shown, the price and the stock alone);
  - what the store offered (kind, page) at each request, for the list of kinds and pages seen;
  - the flash of the scrap counter right before the request and right after it (`flash`, the reading
    too_little_scrap, with how long it has run);
  - for a request done, the loops it ran: they must follow from what was shown before it alone (the
    store open or not, its tab and page, the item's page, the question foreseen: `loops_key`).
Looking seeds only. Not a census and not a result: nothing here is a measurement of play.

Test fixtures, never used for results (the run says so of itself, `fixture`, and report and runs
leave such runs out of their counts):
  --scrap N    writes the player's scrap (ShipManager::currentScrap) to N once, right after the start,
               so that a run can buy until the ship has no room (cargo, augmentations, crew, systems).
  --inject STAGE  makes one answer wrong at the first store request that reaches STAGE: shown, box,
               purchase, question, sale (that reading of the script is wanted otherwise than the game can
               show), drag (what the pointer must hold after the press, the same), flash (what a declined purchase
               must show, the same, until one is declined), errors (the reply after
               the script tells an error of the collector), garbled (the reply is not JSON). Or the question
               foreseen for a purchase is made wrong in the script sent: unasked (left out where the game
               will ask), asked (put in where it will not, the scrap reaching the price, and yes named for it).
               The run must end there as an environment fault, with no question answered.
"""

import argparse
import copy
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
import operationcheck
from census import fingerprint
from contract import situation
from ftlenv import env as E
from ftlenv import frame, operations
from ftlenv.bots.store_driver import StoreDriver
from ftlenv.frame import ActionError
from ftlenv.game import hold_run
from ftlenv.runner import play
from ftlenv.visible import mask
from gate import differences
from upgradecheck import DIFFICULTY
from vgame import LUA, VanillaEnv

RUNS = Path(__file__).resolve().parents[1] / "runs"
READINGS = {
    "shown": "store_shown",
    "box": "store_box",
    "purchase": "store_purchase",
    "question": "store_question",
    "sale": "store_sale",
}
STAGES = (*READINGS, "drag", "flash", "errors", "garbled", "unasked", "asked")
WATCHED = ("store_open", "buy", "sell")


def offered(shop):
    """What the store offered: kind and page of each box that holds something."""
    return sorted({(b["kind"], b.get("page")) for b in shop["boxes"] if b["kind"] != "empty"}, key=str)


def loops_key(action, seen, result):
    """What was shown before a request that decides how many loops it runs."""
    shop = seen["shop"]
    item = next((i for i in shop["items"] if i["id"] == action.get("item")), {})
    asked = result.get("asked") if isinstance(result, dict) else None
    return [action["type"], shop["open"], shop["tab"] == "sell", bool(item), asked]


COUNTED = ("fuel", "missiles", "drone_parts")
SWAPPED = {5: 13, 13: 5}  # the medbay and the clonebay, each of which takes the other's place
DRONE_CONTROL = 4
SMALL = (6, 7, 8, 12)  # piloting, sensors, doors and the battery, which have places of their own
NOT_SHOWN = "not shown"  # what a value becomes, where nothing shown says it


def rows_of_ship(obs):
    """Every drawn box of the ship's, by its number: what it is, what it holds, and what a sale of that brings."""
    price = {row["box"]: row["price"] for row in obs["shop"]["sell"]}
    return {b["id"]: [b["kind"], b["slot"], b["holds"], b["name"], price.get(b["id"])] for b in obs["equipment"]}


def rows_of_store(obs):
    """Every box of the store's, by its number, with everything drawn of it."""
    return {item["id"]: dict(item) for item in obs["shop"]["items"]}


def ship_after(seen, item, box, drones_ready, drone_slots):
    """`rows_of_ship` after a purchase (`item`, an item of the store) or a sale (`box`): the thing bought in the
    first empty box that takes it, the augments by their names; the thing sold gone, and the weapons, drones and
    augments after it closed up."""
    rows = rows_of_ship(seen)
    if item and item["system"] == DRONE_CONTROL and not any(row[0] == "drone" for row in rows.values()):
        # Equipment puts these slots immediately before the augments (Equipment::OnInit).
        end = min(number for number, row in rows.items() if row[0] == "augment")
        for slot, number in enumerate(range(end - drone_slots, end)):
            rows[number] = ["drone", slot, None, None, None]

    def put(numbers, things):
        for number, thing in zip(numbers, [*things, *[(None, None, None)] * len(numbers)], strict=False):
            rows[number] = [*rows[number][:2], *thing]

    def of(kind):
        return [number for number, row in rows.items() if row[0] == kind]

    def filled(numbers):
        return [tuple(rows[number][2:]) for number in numbers if rows[number][2] is not None]

    if item is not None and item["kind"] in ("weapon", "drone", "augment"):
        sort, thing = item["kind"], (item["kind"], item["name"], item["price"] // 2)
    elif item is not None and item["free"] is not None:
        sort, thing = "drone", ("drone", item["free"], NOT_SHOWN)
    else:
        sort = thing = None
    if sort == "augment":
        put(of(sort), sorted([*filled(of(sort)), thing]))
    elif sort is not None:
        own = of(sort) if sort != "drone" or drones_ready else []
        taken = next((number for number in [*own, *of("cargo")] if rows[number][2] is None), None)
        if taken is not None:
            rows[taken] = [*rows[taken][:2], *thing]
    elif box is not None:
        rows[box["id"]] = [*rows[box["id"]][:2], None, None, None]
        if box["kind"] in ("weapon", "drone", "augment"):
            put(of(box["kind"]), filled(of(box["kind"])))
    return rows


def store_after(seen, item, ship, player, drones_ready):
    """`rows_of_store` after a request, `item` bought in it or None: of that one fewer, nothing drawn of it and no
    light once there is none; all else as it was, but the price of a full repair (what is missing, at the price of
    one) and the lights, by the stock and by the room there is aboard (`ship`: ship_after; `player`: after the
    request). Not shown: whether a second of an augment aboard is lit, and whether a system or a crew member still
    has room once one of its kind is bought."""
    rows = rows_of_store(seen)
    if item is not None and item["left"] is not None:
        rows[item["id"]]["left"] -= 1
    empty = {row[0] for row in ship.values() if row[2] is None}
    aboard = {row[3] for row in ship.values()}
    missing = player["max_hull"] - player["hull"]
    unit = next((row["price"] for row in rows.values() if row["kind"] == "repair"), None)
    for row in rows.values():
        if row["left"] == 0:
            row.update(name=None, system=None, price=None, free=None, available=False)
        elif row["kind"] in ("weapon", "drone"):
            own = row["kind"] in empty and (row["kind"] != "drone" or drones_ready)
            row["available"] = own or "cargo" in empty
        elif row["kind"] == "augment":
            row["available"] = NOT_SHOWN if row["name"] in aboard else "augment" in empty
        elif row["kind"] in ("repair", "repair_all"):
            row["available"] = missing > 0
            if row["kind"] == "repair_all" and unit is not None:
                row["price"] = unit * missing
        elif item is not None and row["kind"] == item["kind"] in ("system", "crew") and row["available"]:
            row["available"] = NOT_SHOWN
    return rows


def questioned(seen, item):
    """Whether the game asks before it sells an item: a system in the place of the one aboard that it replaces, or
    of those that take one of the eight places of the main systems, the last (with the Advanced Edition on)."""
    aboard = {system["id"]: system["subsystem"] for system in seen["player"]["systems"]}
    if item["kind"] != "system":
        return False
    last = item["system"] not in SMALL and list(aboard.values()).count(False) == 7 and seen["advanced_edition"]
    return SWAPPED.get(item["system"]) in aboard or last


def unlike(now, want):
    """The places of two tables of the same form that differ, by their names. (NOT_SHOWN is like anything.)"""
    if want == NOT_SHOWN:
        return []
    if isinstance(want, dict) and isinstance(now, dict) and set(want) == set(now):
        return [f"{name}{text}" for name in want for text in unlike(now[name], want[name])]
    if isinstance(want, list) and isinstance(now, list) and len(want) == len(now):
        return [f"[{at}]{text}" for at, pair in enumerate(zip(now, want, strict=True)) for text in unlike(*pair)]
    return [] if now == want else [f" {now}, not {want}"]


def came_of(action, seen, now):
    """What is wrong with a store after a request that says it was done, from what the bot is shown before it and
    from a state read anew after it (`seen`, `now`: masks), by rules of its own, apart from the request's. After any
    of them every value drawn of every drawn box, the ship's and the store's, is what it must be in its place
    (ship_after, store_after), and so is everything counted (scrap, hull, fuel, missiles, drone parts), by its
    amount, the ship's lists, its systems with their levels and its crew. -> a list of texts.

    Not compared (NOT_SHOWN), since nothing shown before the request decides it:
      - the light of an augment of which one is aboard already: of some the game sells no second one, and of which,
        only its blueprint says;
      - the light of the store's systems after a system is bought, and of its crew after a crew member is: how many
        more the ship takes is the game's own count, of which no more is asked here;
      - the level of a new system: the store's box shows none;
      - the name of a new crew member: the game draws it;
      - what a sale of the drone that comes with a system brings: its price stands in no box of the store."""
    wrong = []
    for obs in (seen, now):
        if obs["shop"] is None:
            return ["the store is not shown"]
        if obs["equipment"] is None or obs["shop"]["sell"] is None:
            return ["the ship's boxes are not shown"]

    def expect(name, was, want):
        texts = unlike(was, want)
        if texts:
            wrong.append(f"{name}: {'; '.join(texts)}")

    def sorts(rows, kind):
        return sorted(row[3] for row in rows.values() if row[2] == kind)

    def listed(obs):
        return [[weapon["name"] for weapon in obs["player"]["weapons"]], [d["name"] for d in obs["player"]["drones"]]]

    def systems(obs):
        return [[system["id"], system["capacity"]] for system in obs["player"]["systems"]]

    def crew(obs):
        return [[member["name"], member["species"]] for member in obs["player"]["crew"]]

    was, player = seen["player"], now["player"]
    kind, item, box = action["type"], None, None
    if kind == "buy":
        item = next(i for i in seen["shop"]["items"] if i["id"] == action["item"])
    elif kind == "sell":
        box = next(b for b in seen["equipment"] if b["id"] == action["box"])
    tab = {"buy": "buy", "sell": "sell"}.get(kind, now["shop"]["tab"])
    page = item["page"] if item is not None and item["page"] is not None else now["shop"]["page"]
    shown = {name: now["shop"][name] for name in ("open", "tab", "page", "pages")}
    expect("open", shown, {"open": True, "tab": tab, "page": page, "pages": seen["shop"]["pages"]})
    if item is not None and action.get("confirm") is False and questioned(seen, item):
        item = None  # a no takes nothing
    got = next(row["price"] for row in seen["shop"]["sell"] if row["box"] == box["id"]) if box else 0
    expect("scrap", player["scrap"], was["scrap"] - (item["price"] if item else 0) + got)
    bought = item["kind"] if item else None
    joins = [item["system"]] if bought == "system" else []
    place = [number for number, _ in systems(seen)]
    aboard = [*systems(seen)]
    for number in joins:
        other = SWAPPED.get(number)
        at = place.index(other) if other in place else len(aboard)
        aboard[at : at + 1] = [[number, NOT_SHOWN]]  # (a new one's level)
    ready = DRONE_CONTROL in [number for number, _ in aboard]
    prior = rows_of_ship(seen)
    drone_slots = player["drone_slots"]
    if DRONE_CONTROL in joins and not any(row[0] == "drone" for row in prior.values()):
        weapons = [n for n, row in prior.items() if row[0] == "weapon"]
        if weapons:
            # The visible weapon and augment rows bracket every slot that the new system reveals.
            drone_slots = min(n for n, row in prior.items() if row[0] == "augment") - max(weapons) - 1
            expect("drone slots", player["drone_slots"], drone_slots)
    ship = ship_after(seen, item, box, ready, drone_slots)
    full = {"repair": was["hull"] + 1, "repair_all": was["max_hull"]}.get(bought, was["hull"])
    counts = {name: was[name] + (name == bought) for name in COUNTED} | {"hull": full, "max_hull": was["max_hull"]}
    expect("stock", rows_of_store(now), store_after(seen, item, ship, {**was, **counts}, ready))
    for name, count in counts.items():
        expect(name, player[name], count)
    sort = {"system": "drone"}.get(bought, bought) if item else box and box["holds"]
    if sort in ("weapon", "drone", "augment"):
        names = sorts(prior, sort)
        if box:
            names.remove(box["name"])
        elif bought == sort:
            names.append(item["name"])
        elif item["free"] is not None:
            names.append(item["free"])
        expect(sort, sorts(rows_of_ship(now), sort), sorted(names))
    expect("box", rows_of_ship(now), ship)
    own = [[b["name"] for b in now["equipment"] if b["kind"] == which and b["holds"]] for which in ("weapon", "drone")]
    expect("lists", listed(now), own)
    expect("systems", systems(now), aboard)
    expect("crew", crew(now), [*crew(seen), *([[NOT_SHOWN, item["name"]]] if bought == "crew" else [])])
    return wrong


def decline_view(before, item):
    """What opening the buy tab and showing the requested page changes before the declined click.
    The item stays in stock and the ship receives and spends nothing. A closed store saves on opening."""
    expected = copy.deepcopy(before)
    opened = "store" not in before["windows"]
    switched = before["shop"]["tab"] != 0
    if opened or switched:
        expected["windows"] = ["store"]
        expected["equipment"]["way"] = "tab"
        expected["input"].update(keys="store", clicks="store", rclicks="store")
        expected["shop"]["tab"] = 0
    if item["page"] is not None:
        expected["shop"]["page"] = item["page"]
    return expected, 3 + int(opened or switched)


class Checked(VanillaEnv):
    """VanillaEnv whose store requests are watched (see the module text). What it writes into the game
    or its replies is its `fixture`, which its runs say of themselves (runner.play)."""

    def __init__(self, *args, inject=None, scrap=None, **kwargs):
        super().__init__(*args, **kwargs)
        written = {"scrap": scrap, "inject": inject}  # inject: a stage
        self.fixture = {name: value for name, value in written.items() if value is not None} or None
        self.inject, self.checks = None, []

    def reset(self, seed):
        raw = super().reset(seed)
        written = self.fixture or {}
        self.inject = written.get("inject")
        if "scrap" in written:  # once
            self.write("scrap", f"local G=_G.Game; G.player(G.app().world).currentScrap = {written['scrap']}")
            raw = self.observe()
        return raw

    def stock(self, raw):
        """Every box of the open store against the game's own light, price and stock; with the sell tab shown, the
        price and the stock (a box sets its light only while it is shown, StoreBox::OnLoop 0x56c3a0)."""
        told = ("lit", "price", "left") if raw["shop"]["tab"] == 0 else ("price", "left")
        boxes = [b for b in raw["shop"]["boxes"] if b["kind"] != "empty"]
        games = [self.read("store_box", box=b["id"]) for b in boxes]
        disagree = [
            {"box": b, "game": game}
            for b, game in zip(boxes, games, strict=True)
            if any(b[name] != game[name] for name in told if name in b)
        ]
        return {"boxes": len(boxes), "disagree": disagree}

    def do(self, action, shown=None, evidence=None):
        frame.make(action)  # the environment's own entry check first: what is no request asks the game nothing
        if action["type"] not in WATCHED:
            return super().do(action, shown, evidence)
        before = operationcheck.state(self)
        seen = mask(before)
        can, shop = seen["can"][action["type"]], before["shop"]
        check = {
            "operation": action["type"],
            "frame": self.frames,
            "asked": action,
            "can": can,
            "unlike": [] if situation(before)[action["type"]] is can else ["situation disagrees with can"],
            "scrap": before["player"]["scrap"],
            "hull": before["player"]["hull"],
            "windows": before["windows"],
            "store": {name: shop.get(name) for name in ("here", "tab", "page")},
            "offered": offered(shop),
        }
        if action["type"] == "sell" and seen["equipment"] is not None:
            check["box"] = next((box for box in seen["equipment"] if box["id"] == action["box"]), None)
        if action["type"] == "buy" and seen["shop"] is not None:
            check["item"] = item = next((i for i in seen["shop"]["items"] if i["id"] == action["item"]), None)
            if item and item["system"] is not None:
                check["asks"] = operations.store_asks(before, item["system"])
                if self.inject == "asked" and check["asks"] is None and item["price"] <= before["player"]["scrap"]:
                    check["asked"] = action = {**action, "confirm": True}  # unanswered it is refused before any input
        saved = operationcheck.save_file(self.game)
        check["flash"] = [self.read("too_little_scrap")]
        self.checks.append(check)
        try:
            check["result"] = self.injecting(check, lambda: super(Checked, self).do(action, shown, evidence))
        except (ActionError, frame.NotShown) as error:
            after = operationcheck.state(self)
            check["flash"].append(self.read("too_little_scrap"))
            observed = error
            if isinstance(error, frame.NotShown):
                check["not_shown"] = True
                observed = ActionError(str(error), reason="not_shown")
            marks, paused = (), 0
            if observed.turned is not None:
                expected, paused = decline_view(before, check["item"])
                marks = differences(before, expected)
                actual = {**after, "tick": expected["tick"]}
                if wrong := differences(expected, actual):
                    check["unlike"].append(f"decline left a different state at {wrong}")
                if not check["flash"][-1]["flashing"] or not check["flash"][-1]["started"]:
                    check["unlike"].append("decline did not start the scrap counter flash")
                check["store_opened"] = "store" not in before["windows"] and after["windows"] == ["store"]
            operationcheck.refused(check, observed, before, after, saved, self.game, marks=marks, paused=paused)
            if not check.get("not_shown") and (observed.reason == "situation") == can:
                check["unlike"].append("situation disagrees with the refusal")
            raise
        except Exception as error:
            check["fault"] = f"{type(error).__name__}: {error}"  # nothing more is asked of the game after it
            raise
        if not can:
            check["unlike"].append("request done where can is false")
        after = self.observe()  # read anew: not what the request itself was told
        check["wrong"] = came_of(action, seen, mask(after))[:10]
        check["flash"].append(self.read("too_little_scrap"))
        check["scrap_after"] = after["player"]["scrap"]
        check["loops_run"] = after["tick"] - before["tick"]
        check["loops_key"] = loops_key(action, seen, check["result"])
        if "store" in after["windows"]:
            check["stock"] = self.stock(after)
            if check["stock"]["disagree"]:
                check["unlike"].append("stock differs from the game")
        check["unlike"].extend(check["wrong"])
        return check["result"]

    def injecting(self, check, request):
        """A request, with the answer --inject says made wrong in it where the request reaches it."""
        stage, real, foreseen = self.inject, self.game.ok, operations.store_asks
        if stage is None:
            return request()

        def fire():
            self.inject = None
            check["injected"] = stage

        def ok(op, **args):
            if op != "run" or self.inject is None or stage in ("asked", "unasked"):
                return real(op, **args)
            if stage in READINGS:
                reads = [s for s in args["steps"] if s["do"] == "read" and s["name"] == READINGS[stage]]
                if reads:
                    fire()
                    reads[-1]["want"] = {"open": "injected", "box": "injected", "scrap": "injected", "lit": "injected"}
                return real(op, **args)
            if stage == "flash":
                for step in args["steps"]:
                    if "shown" in step:
                        step["shown"]["want"] = {"started": "injected"}
                packet = real(op, **args)
                if "does not show it" in packet["result"].get("stop", {}).get("why", ""):
                    fire()
                return packet
            if stage == "drag":
                for step in args["steps"]:
                    if step["do"] == "press":
                        fire()
                        step["carries"]["want"] = {"box": "injected"}
                return real(op, **args)
            fire()
            if stage == "garbled":
                self.game.buffer = b'{"seq": "injected garbled reply\n' + self.game.buffer
                return real(op, **args)
            packet = real(op, **args)
            packet["obs"]["errors"] = ["injected (errors)"]
            return packet

        def asks(raw, system):
            told = foreseen(raw, system)
            if self.inject is None or (stage == "unasked") != (told is not None) or stage not in ("asked", "unasked"):
                return told
            if stage == "asked" and not (check["asked"].get("confirm") and check["item"]["price"] <= check["scrap"]):
                return told  # unanswered it is refused, and declined for the scrap: neither meets the question
            fire()
            return None if stage == "unasked" else "confirm_buy_medbay"

        self.game.ok, operations.store_asks = ok, asks
        try:
            return request()
        finally:
            self.game.ok, operations.store_asks = real, foreseen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", default="13-13")
    operationcheck.criterion(
        parser,
        question="Does every checked store request agree with the game on both plays?",
        decides="no failed seeds",
    )
    parser.add_argument("--difficulty", choices=tuple(DIFFICULTY))
    parser.add_argument("--advanced", choices=("on", "off"))
    parser.add_argument("--scrap", type=int)
    parser.add_argument("--inject", choices=STAGES)
    parser.add_argument("--display", type=int, default=77)
    parser.add_argument("--max-decisions", type=int, default=20000)
    args = parser.parse_args()
    numbers = operationcheck.looking(args)
    if not args.name.startswith(("s1-", "s2-")) or "/" in args.name:
        sys.exit("storecheck: a run name of its own, starting with s1- or s2-")
    hold_run(args.name)
    out = RUNS / args.name
    if out.exists():
        sys.exit(f"storecheck: {out} exists; choose a new name")
    (out / "checks").mkdir(parents=True)  # beside the trajectories, out of the tools' *.jsonl.gz
    start_entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "seeds": args.seeds,
        "workers": 1,
        "code": fingerprint(LUA, LUA.parent / "build/vbridge.so"),
        "git": os.environ.get("FTL_GIT_COMMIT", "unknown"),
    }
    conditions = {
        "tool": "storecheck",
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "bot": StoreDriver.name,
        **{key: value for key, value in vars(args).items() if key != "name"},
    }
    record = {"name": args.name, "conditions": conditions, "starts": [start_entry]}
    (out / "manifest.json").write_text(json.dumps(record, indent=1))
    start = {}
    if args.difficulty:
        start["difficulty"] = DIFFICULTY[args.difficulty]
    if args.advanced:
        start["advanced"] = args.advanced == "on"
    environment = Checked(args.name, args.display, mode=E.FAST, inject=args.inject, scrap=args.scrap, **start)
    operationcheck.run(
        environment,
        StoreDriver,
        numbers,
        out,
        args.max_decisions,
        play,
        compare_repeat=partial(operationcheck.twice, fixture=environment.fixture),
    )


if __name__ == "__main__":
    main()
