"""The bots a run can be recorded with, by the name a run's manifest records."""

from .crew_driver import CrewDriver
from .door_driver import DoorAsker, DoorDriver, DoorPoker, DoorSetter
from .gear_driver import GearDriver
from .one_request import OneRequestEvent, OneRequestFrame, OneRequestMedium, OneRequestShort
from .roster_driver import AfterStale, RosterDriver
from .simple import SimpleBot
from .store_driver import StoreDriver
from .uniform import MixedSimple, MixedStore, Outside, Spread, SpreadSimple, Uniform, UniformPairs
from .upgrade_driver import UpgradeDriver, UpgradeDriverV3

ONE_REQUEST = (OneRequestEvent, OneRequestShort, OneRequestMedium, OneRequestFrame)
BOTS = {
    bot.name: bot
    for bot in (
        SimpleBot,
        UpgradeDriver,
        UpgradeDriverV3,
        CrewDriver,
        StoreDriver,
        GearDriver,
        DoorDriver,
        DoorAsker,
        DoorPoker,
        DoorSetter,
        RosterDriver,
        AfterStale,
        *ONE_REQUEST,
        Uniform,
        Outside,
        UniformPairs,
        MixedSimple,
        MixedStore,
        SpreadSimple,
        Spread,
    )
}


def options(name, draw=None):
    """What a run's conditions say its bot is made with ("bot_options"), as a launch gives it: the draw number
    of a bot whose class says `draws` (0 where the launch names none). {} where there is nothing to say; a draw
    number given to a bot that draws nothing is refused (ValueError)."""
    if getattr(BOTS[name], "draws", False):
        return {"bot_options": {"draw": draw or 0}}
    if draw is not None:
        raise ValueError(f"{name} draws nothing: it takes no draw number")
    return {}


def made(conditions):
    """The bot of a run, made as its conditions say."""
    return BOTS[conditions["bot"]](**conditions.get("bot_options", {}))
