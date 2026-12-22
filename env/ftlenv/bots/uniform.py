"""Bots that pick, each with the same chance, among the requests that can be asked now. Not players: the
baseline a learner is measured against, and a way to ask the real game everything the list holds.

Such a bot says `listed`, and the runner hands it the list beside the observation (ftlenv/candidates.py: made
from that observation and from nothing else), in the canonical order. It says `draws` too: it is made with a
draw number (0 unless the launch says another, which the run's manifest records).

The draw is the bot's own, made where the bot runs and never in the game: number k of a run is SHA-256 of the
run's key and k, and the key is SHA-256 of the draw number and of the first observation the bot is given (its
canonical bytes, those of visible.digest). The bot is not given the seed. Same start and same draw number give the
same first observation, the same key and so the same picks; whoever plays a recorded run again asks the bot at
every decision, so its count stands where it stood. No generator of the machine's and no hash() of Python's is
in it: the same bytes everywhere.

A beam's aim is two requests, as a learner is handed it: the loop that asks holds the first pick (runner.Asking),
and the list a bot is handed after an `aim_first` is that pick's completions and its cancel. The bots here hold
nothing of it: one draw, one request of the list (the v1 bots made the two picks themselves inside one request).

The uniform bot loses within a beacon or two, so what it asks it asks at the start of a run. Mixed is the tool that
asks the list far into one: a bot that gets far plays, one request at a time, and at one decision in a few, drawn by
the same stream, one request of the list is asked in the place of its own.
"""

import hashlib
import json

from .one_request import OneRequestEvent
from .simple import SimpleBot
from .store_driver import StoreDriver

FRAMES = 15  # the present loop's: what UniformPairs lets pass after its two requests (0.25 s)


class NothingToAsk(LookupError):
    """A decision at which the list is empty: nothing can be asked, and the run has not ended."""


class Draws:
    """The picks of one run, in order."""

    def __init__(self, draw):
        self.draw, self.key, self.drawn = draw, None, 0

    def below(self, observation, count):
        """The next draw: a number below `count`, each with the same chance (but for 2**-64 of it)."""
        if self.key is None:
            seen = json.dumps(observation, sort_keys=True, separators=(",", ":"))
            self.key = hashlib.sha256(f"{self.draw}:{seen}".encode()).hexdigest()
        number = int.from_bytes(hashlib.sha256(f"{self.key}:{self.drawn}".encode()).digest()[:8], "big")
        self.drawn += 1
        return number % count

    def pick(self, observation, requests):
        """One request of the list, each with the same chance."""
        if not requests:
            windows, event = observation["windows"], observation["event"] is not None
            raise NothingToAsk(f"nothing can be asked: windows {windows}, a dialog {event}")
        return requests[self.below(observation, len(requests))]


class Uniform:
    """One request a decision (the one-at-a-time loop): game time passes where an advance is picked."""

    name = "uniform-v2"
    one_request = True
    listed = True
    draws = True

    def __init__(self, draw=0):
        self.picks = Draws(draw)

    def ask(self, observation, _last, requests):
        return self.picks.pick(observation, requests)


class Outside(Uniform):
    """A test tool for the count of the loop that asks (runner.Asking): the uniform bot, which at one decision in
    `one_in`, drawn by the same stream, asks a request no list holds, for the loop to answer before any input. With
    a first pick standing, an advance ("aim_pending"); with no request of the pause left, a one-frame advance
    ("pause_limit"); elsewhere, in turn, a cancel where no pick stands ("no_pick") and the first pick of a weapon
    and a room no ship has ("unlisted", or "pause_limit" where one request is left)."""

    name = "outside-v1"
    one_in = 6

    def __init__(self, draw=0):
        super().__init__(draw)
        self.turn = 0

    def ask(self, observation, _last, requests):
        if self.picks.below(observation, self.one_in):
            return self.picks.pick(observation, requests)
        if observation["aim_pending"] is not None:
            return {"type": "advance_short"}
        if (observation["limits"] or {}).get("requests") == 0:
            return {"type": "advance_frame"}
        self.turn += 1
        return {"type": "aim_cancel"} if self.turn % 2 else {"type": "aim_first", "slot": 99, "room": 99}


class UniformPairs:
    """Two requests a decision (the present loop), both picked from the one list: the second as the list was
    before the first was carried out. A test tool for what one request leaves another."""

    name = "uniform-pairs-v2"
    listed = True
    draws = True

    def __init__(self, draw=0):
        self.picks = Draws(draw)

    def decide(self, observation, requests):
        if not requests:
            return [], FRAMES
        return [self.picks.pick(observation, requests) for _ in range(2)], FRAMES


def kind(request):
    """What a request is a case of, as far as the request itself says: its type, its switches and the ship it names
    (so an order aboard the enemy is another kind than one on our ship, and power on another than power off)."""
    said = sorted((name, value) for name, value in request.items() if isinstance(value, bool) or name == "ship")
    return (request["type"], *said)


def only_the_list(observation):
    """Whether the loop's count leaves a driver nothing of its own to ask (visible.left_out)."""
    limits = observation["limits"] or {}
    return observation["aim_pending"] is not None or limits.get("requests") == 0


class Mixed:
    """A bot that gets far (`plays`, asked one request at a time the way one_request.py asks the simple bot, game
    time by advance_event), and at one decision in `one_in`, drawn by its own stream, one request of the list in
    the place of that bot's: the bot is not asked at that decision, and goes on at the next from what it then sees.
    Where the loop's count leaves only the list (a beam's first pick standing, which the next request must complete
    or cancel; no request of this pause left) the list is asked too: the driver knows neither.
    Which request: each of the list with the same chance; with `spread`, each of those of the kind (kind) this run
    has asked least so far, the driver's requests counted too: so that what can rarely be asked is asked when it
    can. A test tool: what it measures is the list far into a run, not play."""

    one_request = True
    listed = True
    draws = True
    plays = SimpleBot
    one_in = 8
    spread = False
    keeps = 0  # it dismisses no one while the list offers no more dismissals than this

    def __init__(self, draw=0):
        self.picks = Draws(draw)
        self.drives = OneRequestEvent()
        self.drives.plays = self.plays()
        self.asked = {}  # kind -> how often this run asked it

    def own(self, observation, requests):
        others = [request for request in requests if request["type"] != "dismiss"]
        if others and len(requests) - len(others) <= self.keeps:
            requests = others
        if self.spread:
            least = min(self.asked.get(kind(request), 0) for request in requests)
            requests = [request for request in requests if self.asked.get(kind(request), 0) == least]
        return self.picks.pick(observation, requests)

    def ask(self, observation, last, requests):
        drawn = self.picks.below(observation, self.one_in) == 0 or only_the_list(observation)
        request = self.own(observation, requests) if drawn and requests else self.drives.ask(observation, last)
        self.asked[kind(request)] = self.asked.get(kind(request), 0) + 1
        return request


class MixedSimple(Mixed):
    name = "mixed-simple-v2"


class MixedStore(Mixed):
    name = "mixed-store-v2"
    plays = StoreDriver


class SpreadSimple(Mixed):
    name = "spread-simple-v2"
    one_in = 4
    spread = True


class Spread(Mixed):
    """The list alone, the kind asked least first (the driver is asked where the list is empty: nowhere so far). It
    takes the second step of what has two as soon as the first is done (a system armed, then its target: a kind
    not yet asked), which a draw among the whole list seldom does. It keeps two of its crew: a kind asked as
    often as any other, dismissal ended the first runs within two hundred decisions, the crew gone (cand-sp-tele,
    cand-sp-hack). It gets nowhere by itself: for fixture runs with the coverage aid."""

    name = "spread-v2"
    one_in = 1
    spread = True
    keeps = 2
