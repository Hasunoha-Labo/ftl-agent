"""Test tools of the one-at-a-time loop (runner.one_request). Not players and not baselines: each does
what the simple bot does, one request at a time, and lets game time pass by one kind of advance alone
wherever the simple bot has frames pass, or travels.

Such a bot says `one_request` and is asked with ask(observation, last): the observation, and what came of
its request before (None at the first; {"ok", "refused", "answer"}: runner.answered). It returns one
request.
"""

from .simple import SimpleBot

TRAVEL = ("jump", "next_sector", "wait")


class OneRequest:
    one_request = True
    advance = None  # the kind of advance it asks for

    def __init__(self):
        self.plays = SimpleBot()
        self.left = []  # the rest of the simple bot's last answer
        self.then = False  # game time is to pass after them

    def ask(self, obs, _last):
        opened = obs.get("event") or [window for window in obs["windows"] if window != "choice"]
        if opened:  # something opened on the way: no request of the old answer may land on it
            self.left, self.then = [], False
        elif obs["player"]["jumping"] or "choice" in obs["windows"]:  # in flight, or a dialog still opening
            self.left, self.then = [], False
            return {"type": self.advance}
        if not self.left and not self.then:
            actions, frames = self.plays.decide(obs)
            travels = [action["type"] in TRAVEL for action in actions]
            self.left = [
                dict(action, arrive=False) if travel else action
                for action, travel in zip(actions, travels, strict=True)
            ]
            self.then = frames > 0 or any(travels)
        if self.left:
            request = self.left.pop(0)
            if request["type"] in ("open_map", "open_sector_map"):
                # Navigation gets a new decision from the newly drawn page.
                self.left, self.then = [], False
            return request
        self.then = False
        return {"type": self.advance}


class OneRequestEvent(OneRequest):
    name = "one-request-event"
    advance = "advance_event"


class OneRequestShort(OneRequest):
    name = "one-request-short"
    advance = "advance_short"


class OneRequestMedium(OneRequest):
    name = "one-request-medium"
    advance = "advance_medium"


class OneRequestFrame(OneRequest):
    """In a fight FRAMES advances of a frame, one after another, then one of 2 s; an event's outside.

    What its golden run so does not reach, and what holds it: a frame outside a fight (and in a flight), and the frame
    that ends a WAIT at its arrival, the fourth game of the lockstep (scripts/advancecheck.py play; the WAIT with
    --fuel 0); a frame refused where a window, a dialog or the star map stands, tests/test_advance.py
    (test_where_game_time_would_not_pass_none_is_let_pass), which has the WAIT's end too
    (test_a_step_is_longer_than_asked_only_over_the_arrival_a_wait_ends_in)."""

    name = "one-request-frame"
    advance = "advance_frame"
    FRAMES = 15

    def __init__(self):
        super().__init__()
        self.taken = 0

    def ask(self, obs, last):
        request = super().ask(obs, last)
        if request["type"] != self.advance:
            return request
        enemy = obs["enemy"]
        if not (enemy and enemy["hostile"] and not enemy["destroyed"]):
            return {"type": "advance_event"}
        self.taken = (self.taken + 1) % (self.FRAMES + 1)
        return request if self.taken else {"type": "advance_medium"}
