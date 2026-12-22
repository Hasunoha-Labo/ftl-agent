"""Single-fight start, training-only values and outcome contract."""

import math
from dataclasses import asdict, dataclass

from learn import signals

HIDDEN_FIELDS: tuple[str, ...] = (
    "count",
    "health",
    "manning",
    "fighting",
    "repairing",
    "in_shields",
    "in_engines",
    "in_weapons",
    "total",
    "evasion",
    "shields",
    "engines",
    "weapons",
    "powered",
    "soonest",
    "fullest",
    "mean",
    "shield_recharge",
    "missiles",
    "drone_parts",
    "drones_held",
    "fires",
    "breaches",
    "oxygen_low",
    "oxygen_mean",
    "systems_on_fire",
)
HIDDEN_WIDTH = len(HIDDEN_FIELDS)


def hidden_enemy_vector(raw) -> list[float]:
    if not raw.get("enemy"):
        raise ValueError("missing enemy")
    groups = signals.hidden_enemy(raw)
    values = {k: v for group in signals.ENEMY_BUNDLES for k, v in groups[group].items()}
    vector = [values[k] for k in HIDDEN_FIELDS]
    if len(vector) != 26 or not all(map(math.isfinite, vector)):
        raise ValueError("invalid hidden enemy vector")
    return vector


def adjudicate_fight(
    how, *, player_dead, surrender_wins=True, run_limit=None, death_reason="ship_lost"
) -> tuple[bool, float, str]:
    """Read the original binary-reward records (before reward version 2)."""
    if player_dead:
        if death_reason not in ("ship_lost", "defeat"):
            raise ValueError(f"invalid death reason {death_reason!r}")
        return False, 0.0, death_reason
    if how in ("destroyed", "dead_crew") or (how == "surrendered" and surrender_wins):
        return True, 1.0, how
    if how in (
        "gotaway",
        "jumped_away",
        "hostility_ended",
        "enemy_gone",
        "removed",
        "ship_lost",
        "surrendered",
        "run_ended",
    ):
        return False, 0.0, how
    if how is None and run_limit in ("decision_limit", "out_of_limit:beacon", "out_of_limit:run"):
        return False, 0.0, str(run_limit)
    raise ValueError(f"unknown fight outcome {how!r}")


@dataclass(frozen=True)
class BranchSpec:
    parent_dir: str
    at: int
    index: int = 0
    mix: bool = True
    other_code: str | None = None
    expected_parent_whole: str | None = None

    def __post_init__(self):
        for name in ("parent_dir", "other_code"):
            value = getattr(self, name)
            if name == "other_code" and value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid {name}")
        for name in ("at", "index"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} requires a non-negative integer")
        if type(self.mix) is not bool:
            raise ValueError("mix requires a boolean")
        whole = self.expected_parent_whole
        if whole is not None and (
            not isinstance(whole, str) or len(whole) != 64 or any(c not in "0123456789abcdef" for c in whole)
        ):
            raise ValueError("invalid expected_parent_whole")


@dataclass(frozen=True)
class FightSpec:
    seed: int
    salt: int = 0
    difficulty: int = 2
    advanced: bool = True
    pause_requests: int = 100
    beacon_minutes: float = 15.0
    max_game_hours: float = 3.0
    max_decisions: int = 200_000
    expose_hidden: bool = False
    surrender_wins: bool = True
    prelude_bot: str | None = "one-request-event"
    max_prelude_decisions: int = 500
    stall_limit: int = 200
    record_path: str | None = None
    branch: BranchSpec | None = None
    manifest_sha256: str | None = None
    bot: str | None = None

    def __post_init__(self):
        if self.branch is not None:
            if not isinstance(self.branch, BranchSpec):
                raise ValueError("invalid branch")
            if self.record_path is None:
                raise ValueError("branch start requires record_path")
        if self.bot is not None and (not isinstance(self.bot, str) or not self.bot.strip()):
            raise ValueError("invalid bot")
        if self.manifest_sha256 is not None and (
            not isinstance(self.manifest_sha256, str)
            or len(self.manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.manifest_sha256)
        ):
            raise ValueError("invalid manifest_sha256")
        if type(self.stall_limit) is not int or self.stall_limit < 1:
            raise ValueError("stall_limit requires a positive integer")
        if self.record_path is not None and (not isinstance(self.record_path, str) or not self.record_path.strip()):
            raise ValueError("invalid record_path")
        for name in ("seed", "salt", "difficulty", "pause_requests", "max_decisions", "max_prelude_decisions"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} requires an integer")
        if (
            self.difficulty not in (0, 1, 2)
            or self.max_prelude_decisions < 0
            or min(self.pause_requests, self.max_decisions) < 1
        ):
            raise ValueError("invalid difficulty or decision limits")
        for name in ("advanced", "expose_hidden", "surrender_wins"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} requires a boolean")
        for name, rate in (("beacon_minutes", 3600), ("max_game_hours", 216000)):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value * rate) or round(value * rate) < 1:
                raise ValueError(f"{name} requires a finite positive duration of at least one frame")
        if self.prelude_bot is not None and (not isinstance(self.prelude_bot, str) or not self.prelude_bot.strip()):
            raise ValueError("invalid prelude_bot")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, spec):
        if isinstance(branch := spec.get("branch"), dict):
            spec = spec | {"branch": BranchSpec(**branch)}
        return cls(**spec)


FULLGAME_HIDDEN_WIDTH = HIDDEN_WIDTH + 1


@dataclass(frozen=True)
class FullGameSpec(FightSpec):
    prelude_bot: str | None = None
    max_prelude_decisions: int = 0
    fullgame: bool = True
    stow_guard: bool = True
    power_guard: bool = False

    def __post_init__(self):
        super().__post_init__()
        if type(self.stow_guard) is not bool:
            raise ValueError("stow_guard requires a boolean")
        if type(self.power_guard) is not bool:
            raise ValueError("power_guard requires a boolean")
        if (
            self.fullgame is not True
            or self.difficulty != 2
            or not self.advanced
            or self.prelude_bot is not None
            or self.branch is not None
            or self.max_prelude_decisions != 0
            or self.pause_requests != 100
        ):
            raise ValueError("full game requires a fresh Hard AE start without a prelude")
