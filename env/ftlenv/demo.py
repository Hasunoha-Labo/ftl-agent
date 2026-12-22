"""Demonstrations of the frame's steps that no operation uses yet: imported by the tests and by
scripts/probes/demos.py and by nothing that plays a run, so no bot can ask for one (the runner knows the
operations of operations.py). Each goes, with its target and reading in lua/targets.lua and
lua/readings.lua, when an operation uses the step it shows."""

from dataclasses import dataclass

from .frame import (
    SEEN,
    Operation,
    Plan,
    Refusal,
    Refuse,
    Situation,
    click,
    need,
    operation,
    park,
    point,
    read,
    shows,
)
from .operations import Upgrade


@operation
@dataclass
class DemoUnaffordable(Upgrade):
    """The upgrade screen's box pressed whatever the scrap: with too little the game declines (UpgradeBox::MouseClick
    0x58ae20 queues event 6), and shows it in its next loop, the scrap's box flashing (ShipStatus::OnLoop 0x560290
    starts noMoneyTracker). A watched click that turns something over, in a script that points."""

    kind = "demo_unaffordable"
    result = SEEN
    refuses = ("limit",)
    holds = ()
    declined_as = "scrap"

    def request(self, raw):
        asks, send = super().request(raw), None
        try:
            while True:
                item = asks.send(send)
                send = None if isinstance(item, Refuse) and item.reason == "scrap" else (yield item)
        except StopIteration as end:
            plan = end.value
        at = next(n for n, step in enumerate(plan.steps) if step["do"] == "click")
        plan.steps[at] |= {
            "watch": {"name": "upgrade_screen", "args": {"system": self.system}},
            "marks": [],
            "shown": shows("demo_no_money", {"flashing": True}),
        }
        return plan

    def after(self, _raw, _got):
        return None
        yield

    def declined(self, _inputs, _raw, _got):
        return Refusal("scrap", "the game does not sell it")
        yield


def ship_view(raw):
    where = raw["input"]["clicks"]
    return None if where == "ship" else f"clicks go to {where}"


@operation
@dataclass
class DemoPutDown(Operation):
    """The selected crew put down by a left click where the pointer rests, when the game has found nothing there
    (CrewControl::LButtonUp 0x50e190-0x50e1c8)."""

    kind = "demo_put_down"
    result = SEEN
    refuses = ("none",)

    def request(self, raw):
        yield Situation(ship_view)
        yield Refuse("none", not raw["input"]["selected_crew"] and "no crew is selected")

        calm = [need(".input", armed_slot=-1)]
        selected = (".input.selected_crew[*]", ".input.selected_crew[*].ship", ".input.selected_crew[*].id")
        return Plan(
            [
                point({"rest": "left"}, loops=1, needs=calm),
                click(needs=calm, turns=selected),
                read("crew_order", want={"selected": []}),
                park(),
            ]
        )
