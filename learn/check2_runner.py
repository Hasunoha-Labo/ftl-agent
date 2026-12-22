"""Run and judge the predeclared single-fight experiment."""

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import logging
import math
import os
import pickle
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "env"))
from ftlenv import kinds
from ftlenv import seeds as seed_alloc
from ftlenv.game import FROZE

from learn import bridge, check2, encode, launcher, ppo, priors
from learn._worker import check_reward, is_prelude_unstarted, reward_class
from learn.check2_collect import PersistentCollector, WholeFightCollector
from learn.fight import HIDDEN_WIDTH, FightSpec, adjudicate_fight
from learn.model import VALID_READOUTS, Net

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)
LIMITS = {"max_decisions": 4000, "stall_limit": 200, "pause_requests": 100, "beacon_minutes": 15.0}
REFERENCE = "one-request-event"
CRITERION = {
    "question": (
        "With the five-part stack (readout=ship, two_stage=True, whole_fight_gae=True, wave_fights=8, "
        "separate_va_clip=True, entropy_pk_detached=True, micro_chunk=64), rate=0.0001, U=100 updates/pair and "
        "terminal reward v2 (intermediate=0, gamma=1.0, surrender_wins=True), does single-fight PPO improve "
        "sampled wins (T=1.0) over its matched initialization?"
    ),
    "decides": (
        "Lower 97.5% paired bootstrap bound on ppo-ge0-sampled minus init-sampled win rate > 0.05 "
        "(both sampled at T=1.0 from fixed per-folder evaluation generator seeds; greedy arms not evaluated)."
    ),
    "direction": "higher",
    "stop": (
        "10 pairs, U=100 updates/pair (W=8, 8 complete fights/update), confirmation parents 103,001..103,025 "
        "(first 20 eligible of 25, two mixed branches), learning seeds from 10,490,001 (10,000/pair). "
        "Stop at >5 parent skips, any fault, no finish by update 50 of pair 0, >25% rollback (>25/100) or "
        ">50% first-step shortening (>50/100), or 48 hours active."
    ),
}
LOOKING_DIAGNOSTIC_CRITERION = {
    "question": (
        "With stateless symlog input scaling (and the calibrated rate), does single-fight PPO on looking "
        "seeds eliminate c2-prod5 value explosion and passive advance_medium / stall collapse, and improve "
        "sampled and greedy win rates over matched initialization?"
    ),
    "decides": (
        "All 3 pairs: init V_B in [-1.0, +1.0] (mean |V_B| <= 0.5) and end V_B >= 95% in [-0.10, +1.10] "
        "(100% in [-0.25, +1.25]), with per-pair init vs trained V_B at update-1 and update-200 and per-update "
        "V_B logged; estimate_b_mse u1-20 < 0.50 (all 3) and u181-200 < 0.15 & < u1-20 (>= 2/3); "
        "0/3 pairs collapse to greedy advance_medium >= 80% with dlogP(advance_medium) > +0.40 or "
        "decision_limit=4000 >= 90%; completed/update >= 0.30 over u101-200 (all 3) with u101-200 train "
        "win rate > u1-100 (>= 2/3); looking-seed eval (20 parents x 2 mixed branches, faults=0): "
        "sampled ppo-ge0 > init overall & in >= 2/3 pairs, and greedy ppo-ge0 >= init overall "
        "(> init in >= 2/3 pairs to advance directly)."
    ),
    "direction": "higher",
    "stop": (
        "3 pairs, U=200 updates/pair (W=8, D=512), looking eval parents 1..25 (first 20 eligible of 25, "
        "2 mixed branches, greedy + sampled eval), learning starts from 10,200,001 (10,000/pair). "
        "Stop at >5 parent skips, any fault, no finish by update 50 of pair 0, >25% rollback or "
        ">50% first-step shortening, or 12 hours."
    ),
}
LOOKING_DIAGNOSTIC_REWARD_V2_CRITERION = {
    "question": (
        "With terminal hull credit and flat -1 time-outs, does single-fight PPO improve sampled and greedy "
        "wins over matched initialization and reduce greedy time-outs on looking seeds?"
    ),
    "decides": (
        "All 3 pairs: init V_B in [-1.0, +1.0] (mean |V_B| <= 0.5) and end V_B >= 95% in [-1.10, +1.10] "
        "(100% in [-1.25, +1.25]), with per-pair init vs trained V_B at update-1 and update-200 and per-update "
        "V_B logged; estimate_b_mse u1-20 < 2.00 (all 3) and u181-200 < 0.60 & < u1-20 (>= 2/3); "
        "0/3 pairs collapse to greedy advance_medium >= 80% with dlogP(advance_medium) > +0.40 or "
        "decision_limit=4000 >= 90%; completed/update >= 0.30 over u101-200 (all 3) with u101-200 train "
        "win rate > u1-100 (>= 2/3); looking-seed eval (20 parents x 2 mixed branches, faults=0): "
        "greedy time-out-or-jump share (timeout_or_jump class: decision_limit + stalled + out_of_limit:beacon + "
        "out_of_limit:run + jumped_away, /40 per pair; report jumped_away counts separately as information) "
        "trained <= init in all 3 pairs and strictly lower in >= 2/3; sampled ppo-ge0 > init overall & in "
        ">= 2/3 pairs, and greedy ppo-ge0 >= init overall (> init in >= 2/3 pairs to advance directly)."
    ),
    "direction": "higher",
    "stop": (
        "3 pairs, U=200 updates/pair (W=8, D=512), looking eval parents 1..25 (first 20 eligible of 25, "
        "2 mixed branches, greedy + sampled eval), learning starts from 10,230,001 (10,000/pair). "
        "Stop at >5 parent skips, any fault, no finish by update 50 of pair 0, >25% rollback or "
        ">50% first-step shortening, or 12 hours."
    ),
}
LOOKING_DIAGNOSTIC_TIMESTEP_GAE_CRITERION = {
    "question": (
        "With game-time-step GAE (lam=0.95 once per sim_frames > 0 decision; effective lam=1, gamma=1 on "
        "paused decisions), terminal hull credit and flat -1 time-outs, does single-fight PPO improve sampled "
        "and greedy wins over matched initialization and reduce greedy time-outs on looking seeds?"
    ),
    "decides": LOOKING_DIAGNOSTIC_REWARD_V2_CRITERION["decides"]
    + " Also require train mean terminal reward u101-200 > u1-100 in >= 2/3 pairs.",
    "direction": "higher",
    "stop": (
        "3 pairs, U=200 updates/pair (W=8, D=512), looking eval parents 1..25 (first 20 eligible of 25, "
        "2 mixed branches, greedy + sampled eval), learning starts from 10,260,001 (10,000/pair). "
        "Stop at >5 parent skips, any fault, no finish by update 50 of pair 0, >25% rollback or "
        ">50% first-step shortening, or 12 hours."
    ),
}
LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION = {
    "question": (
        "With 5x longer training (U=1000 updates/pair, checkpoints every 100 updates u100..u1000), game-time-step "
        "GAE (lam=0.95 once per sim_frames > 0 decision; effective lam=1, gamma=1 on paused decisions), terminal "
        "hull credit and flat -1 time-outs, does single-fight PPO raise training mean terminal reward, improve "
        "sampled wins over matched initialization, and move policy probabilities consistently away from "
        "initialization on a fixed init-sampled frame set?"
    ),
    "decides": (
        "All 3 pairs: init V_B in [-1.0, +1.0] (mean |V_B| <= 0.5) and end V_B (u1000) >= 95% in [-1.10, +1.10] "
        "(100% in [-1.25, +1.25]), with per-pair init vs trained V_B at update-1 and update-1000, per-update V_B "
        "(1000/1000), and checkpoint state/file sha256 at u100..u1000 logged; estimate_b_mse u1-20 < 2.00 (all 3) "
        "and u901-1000 < 0.60 & < u1-20 (>= 2/3, both unweighted and completion-weighted); completed/update >= "
        "0.30 over u801-1000 (all 3); train mean terminal reward u801-1000 > u1-200 in >= 2/3 pairs (from training "
        "summary excluding no_fight:* unstarted rows, sliced by events completed counts; report fight counts in "
        "each window); looking-seed eval (u1000 only, 20 parents x 2 mixed branches, faults=0): sampled ppo-ge0 > "
        "init overall (/120) and in >= 2/3 pairs (/40 per pair); direction consistency on the pre-defined fixed "
        "frame set (each pair's init-sampled eval folders b0+b1, post-fixture frames, independent of training): in "
        ">= 2/3 pairs, at non-forced combat frames (requests != 0, event is None), let d_u be the median over frames "
        "of dlogP_u(k*_u1000) of the u1000 net's greedy top-1 action for u in (init=0, 100, ..., 1000) with d_0 = 0; "
        "path efficiency E = |d_1000 - d_0| / sum_i |d_{u_{i+1}} - d_{u_i}| over the 10 intervals satisfies E >= 0.60 "
        "(E approx 0.3 is expected for a random walk of 10 steps), AND d_u keeps one strict non-zero sign across all "
        "8 checkpoints u300..u1000 (all > 0 or all < 0; neither condition alone decides). Reported as information only "
        "(do not decide): mean KL(trained||init) over non-forced combat frames across u100..u1000 (including "
        "KL(u1000) vs KL(u100), adjacent increases /9, and Spearman rho, since KL grows under a pure random walk "
        "too), forced-frame advance_event and advance_short dlogP per checkpoint and forced-frame advance_event path "
        "efficiency E, greedy ppo-ge0 vs init wins, greedy timeout_or_jump share, and jumped_away counts."
    ),
    "direction": "higher",
    "stop": (
        "3 pairs, U=1000 updates/pair (W=8, D=512, intermediate checkpoints every 100 updates u100..u900 plus "
        "final u1000; only u1000 evaluated in the 32-folder eval), looking eval parents 1..25 (first 20 eligible "
        "of 25, 2 mixed branches, greedy + sampled eval), learning starts from 10,290,001 (10,000/pair). Stop at "
        ">5 parent skips, any fault, no finish by update 50 of pair 0, >25% rollback (>250/1000) or >50% "
        "first-step shortening (>500/1000), or 18 hours active."
    ),
}
WEIGHTS_POLICY = "Keep trained checkpoints until supervisor decision. Reconstruct initialization from its seed."
WALL_CAP = 172_800.0
LOOKING_DIAGNOSTIC_WALL_CAP = 64_800.0
LOOKING_DIAGNOSTIC_CHECKPOINT_EVERY = 100
CAP_BASIS = "active"
PAUSE_EXIT_CODE = 75
ARMS = ("init", "ppo-ge0", "uniform-v2", REFERENCE)
SAMPLED_ARMS = ("init-sampled", "ppo-ge0-sampled")
ALL_ARMS = (*ARMS, *SAMPLED_ARMS)
PRODUCTION_ARMS = (*SAMPLED_ARMS, "uniform-v2", REFERENCE)
SAMPLED_EVAL_SEED_BASE = 30_000
V_B_KEYS = ("v_b_mean", "v_b_std", "v_b_min", "v_b_max", "v_b_abs_mean", "v_b_frac_calibrated")
FIVE_PART_DEFAULTS = {
    "readout": "mean",
    "two_stage": False,
    "whole_fight_gae": False,
    "wave_fights": None,
    "separate_va_clip": False,
    "entropy_pk_detached": False,
    "micro_chunk": None,
}
_FIVE_PART_SETTINGS_DEFAULTS = {
    "separate_va_clip": False,
    "entropy_pk_detached": False,
    "micro_chunk": None,
}
_TRAINING_ARCH_DEFAULTS = {
    "readout": "mean",
    "two_stage": False,
    "whole_fight_gae": False,
    "wave_fights": None,
}
_LEGACY_UPDATE_DIAG_KEYS = frozenset(
    {
        "picking",
        "expecting",
        "grading",
        "entropy",
        "whole",
        "steps",
        "share",
        "first_step_moved",
        "grad_norm_picker",
        "grad_norm_grader",
        "accepted_moved",
        "shortened",
        "rolled_back",
        "first_step_shortened",
    }
)


def _uses_five_part_options(config):
    return any(getattr(config, key) != default for key, default in FIVE_PART_DEFAULTS.items())


def _effective_wave_fights(config):
    if not config.whole_fight_gae:
        return None
    return config.workers if config.wave_fights is None else config.wave_fights


def _validate_five_part_fields(config):
    if config.readout not in VALID_READOUTS:
        raise ValueError(f"readout must be one of {VALID_READOUTS}, got {config.readout!r}")
    for flag in ("two_stage", "whole_fight_gae", "separate_va_clip", "entropy_pk_detached"):
        if type(getattr(config, flag)) is not bool:
            raise ValueError(f"{flag} must be a bool")
    if config.wave_fights is not None:
        if type(config.wave_fights) is not int or config.wave_fights < 1:
            raise ValueError("wave_fights must be a positive integer")
        if not config.whole_fight_gae:
            raise ValueError("wave_fights requires whole_fight_gae=True")
    if config.micro_chunk is not None and (type(config.micro_chunk) is not int or config.micro_chunk < 1):
        raise ValueError("micro_chunk must be a positive integer")
    if config.entropy_pk_detached and not config.two_stage:
        raise ValueError("entropy_pk_detached requires two_stage=True")


VALID_EVENTS = frozenset(
    {
        "launch",
        "parent_skipped",
        "selected",
        "claimed",
        "training",
        "update",
        "checkpoint",
        "checkpoint_snapshot",
        "eval_folder",
        "pause_requested",
        "paused",
        "resumed",
        "crash_recovered",
        "finished",
    }
)
_OWNED_SUFFIX = re.compile(
    r"^(?:aborted-.+|parents|train-p\d+-[A-Za-z0-9._-]+|eval-[A-Za-z0-9._-]+-p\d+-b\d+|eval-ref-[A-Za-z0-9._-]+-b\d+)$"
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class StopTriggered(Exception):
    pass


class ResumeRefused(ValueError):
    pass


def arms_for(config):
    if config.mode == "production":
        return PRODUCTION_ARMS
    return ALL_ARMS if config.mode == "looking-diagnostic" else ARMS


def judged_arms(config):
    """The (init, trained) arms the pass rule compares; their error buckets also hold training-state faults."""
    return SAMPLED_ARMS if config.mode == "production" else ("init", "ppo-ge0")


def requires_reward_version(config):
    return config.mode in ("production", "looking-diagnostic")


def wall_cap(config):
    return LOOKING_DIAGNOSTIC_WALL_CAP if config.mode == "looking-diagnostic" else WALL_CAP


def sampled_eval_seed(pair, branch):
    if type(pair) is not int or pair < 0 or type(branch) is not int or branch not in (0, 1):
        raise ValueError("invalid sampled evaluation pair or branch")
    return SAMPLED_EVAL_SEED_BASE + 100 * pair + branch


def episode_sample_generator(generator_seed, seed):
    if type(generator_seed) is not int or generator_seed < 0 or type(seed) is not int or seed < 0:
        raise ValueError("invalid sampled evaluation generator or fight seed")
    raw = hashlib.sha256(f"sampled-eval:{generator_seed}:{seed}".encode()).digest()[:8]
    derived = int.from_bytes(raw, "little") & ((1 << 63) - 1)
    return torch.Generator().manual_seed(derived)


_PRODUCTION_DESIGN = {
    "mode": "production",
    "pairs": 10,
    "parents": 20,
    "parent_scan_limit": 25,
    "max_parent_skips": 5,
    "parent_first": 103_001,
    "learning_first": 10_490_001,
    "slice_size": 10_000,
    "workers": 8,
    "decisions": 512,
    "updates": 100,
    "rate": 1e-4,
    "checkpoint_every": None,
    "readout": "ship",
    "two_stage": True,
    "whole_fight_gae": True,
    "wave_fights": 8,
    "separate_va_clip": True,
    "entropy_pk_detached": True,
    "micro_chunk": 64,
}
_LOOKING_DIAGNOSTIC_DEFAULTS = {
    "mode": "looking-diagnostic",
    "pairs": 3,
    "parents": 20,
    "parent_scan_limit": 25,
    "max_parent_skips": 5,
    "parent_first": 1,
    "learning_first": 10_290_001,
    "slice_size": 10_000,
    "workers": 8,
    "decisions": 512,
    "updates": 1000,
    "checkpoint_every": LOOKING_DIAGNOSTIC_CHECKPOINT_EVERY,
    "rate": 3e-5,
}
_LOOKING_DIAGNOSTIC_ONLY_FLAGS = (
    ("--rate", "rate"),
    ("--updates", "updates"),
    ("--learning-first", "learning_first"),
    ("--checkpoint-every", "checkpoint_every"),
)


def _is_default_looking_diagnostic(config):
    return (
        not _uses_five_part_options(config)
        and float(config.rate) == _LOOKING_DIAGNOSTIC_DEFAULTS["rate"]
        and all(getattr(config, k) == v for k, v in _LOOKING_DIAGNOSTIC_DEFAULTS.items() if k != "rate")
    )


def _reject_disallowed_diag_flags(parser, args):
    if args.mode != "looking-diagnostic":
        for flag, attr in _LOOKING_DIAGNOSTIC_ONLY_FLAGS:
            if getattr(args, attr) is not None:
                parser.error(f"{flag} is only supported with --mode looking-diagnostic")


def _base_net_arm(arm):
    if arm == "init-sampled":
        return "init"
    if arm == "ppo-ge0-sampled":
        return "ppo-ge0"
    return arm


@dataclass(frozen=True)
class Check2Config:
    mode: str = "production"
    pairs: int = 10
    parents: int = 20
    parent_scan_limit: int = 25
    max_parent_skips: int = 5
    parent_first: int = 101_001
    learning_first: int = 10_000_001
    slice_size: int = 10_000
    workers: int = 8
    decisions: int = 512
    updates: int = 200
    rate: float = 3e-5
    checkpoint_every: int | None = None
    readout: str = "mean"
    two_stage: bool = False
    whole_fight_gae: bool = False
    wave_fights: int | None = None
    separate_va_clip: bool = False
    entropy_pk_detached: bool = False
    micro_chunk: int | None = None

    @classmethod
    def production(cls):
        return cls(**_PRODUCTION_DESIGN)

    @classmethod
    def looking_diagnostic(cls, **changes):
        if "mode" in changes:
            raise ValueError("looking-diagnostic mode is fixed")
        return cls(**(_LOOKING_DIAGNOSTIC_DEFAULTS | changes))

    @classmethod
    def dry_run(cls, **changes):
        if "mode" in changes:
            raise ValueError("dry-run mode is fixed")
        return cls(
            **(
                {
                    "mode": "dry-run",
                    "pairs": 1,
                    "parents": 2,
                    "parent_scan_limit": 3,
                    "max_parent_skips": 5,
                    "parent_first": 1,
                    "learning_first": 101,
                    "slice_size": 100,
                    "workers": 2,
                    "decisions": 8,
                    "updates": 2,
                }
                | changes
            )
        )

    def __post_init__(self):
        if self.mode == "production" and not _dicts_strictly_equal(
            {k: getattr(self, k) for k in self.__dataclass_fields__}, _PRODUCTION_DESIGN, numeric_keys=("rate",)
        ):
            raise ValueError("production design is fixed")
        try:
            rate_finite = type(self.rate) in (int, float) and math.isfinite(float(self.rate)) and self.rate > 0
        except OverflowError:
            rate_finite = False
        if not rate_finite:
            raise ValueError("rate must be a positive finite number")
        if self.mode == "looking-diagnostic":
            if type(self.checkpoint_every) is not int or self.checkpoint_every < 1:
                raise ValueError("checkpoint_every must be a positive integer")
        elif self.checkpoint_every is not None:
            raise ValueError("checkpoint_every is only supported in looking-diagnostic mode")
        _validate_five_part_fields(self)
        numbers = {
            k: v for k, v in vars(self).items() if k not in ("mode", "rate", "checkpoint_every", *FIVE_PART_DEFAULTS)
        }
        for name, value in numbers.items():
            minimum = 0 if name == "max_parent_skips" else 1
            if type(value) is not int or value < minimum:
                raise ValueError("expected positive integer counts and seeds")
        if self.mode == "dry-run":
            if float(self.rate) != self.__dataclass_fields__["rate"].default:
                raise ValueError("rate override is only supported in looking-diagnostic mode")
            if (
                max(
                    self.parent_first + self.parent_scan_limit - 1,
                    self.learning_first + self.pairs * self.slice_size - 1,
                )
                > 1000
            ):
                raise ValueError("dry-run requires looking seeds")
        elif self.mode == "looking-diagnostic":
            parent_last = self.parent_first + self.parent_scan_limit - 1
            learning_last = self.learning_first + self.pairs * self.slice_size - 1
            if seed_alloc.kind(self.parent_first) != ("looking", None) or seed_alloc.kind(parent_last) != (
                "looking",
                None,
            ):
                raise ValueError("looking-diagnostic requires looking parent seeds (1-1000)")
            if (
                self.learning_first < 10_290_001
                or seed_alloc.kind(self.learning_first) != ("learning", None)
                or seed_alloc.kind(learning_last) != ("learning", None)
            ):
                raise ValueError("looking-diagnostic requires learning training starts from 10,290,001")
        elif self.mode != "production":
            raise ValueError("invalid mode")
        if self.parents > self.parent_scan_limit or self.decisions % self.workers:
            raise ValueError("invalid parent or decision budget")
        if self.whole_fight_gae:
            needed = self.updates * _effective_wave_fights(self)
            if needed > self.slice_size:
                raise ValueError(
                    f"whole_fight_gae requires at least {needed} seeds "
                    f"(updates={self.updates} * wave_fights={_effective_wave_fights(self)}), "
                    f"exceeding slice_size={self.slice_size}"
                )
        parent_stop = self.parent_first + self.parent_scan_limit
        learning_stop = self.learning_first + self.pairs * self.slice_size
        if self.parent_first < learning_stop and self.learning_first < parent_stop:
            raise ValueError("parent and learning seeds must be disjoint")

    def learning_seeds(self, pair):
        if not 0 <= pair < self.pairs:
            raise ValueError("pair outside design")
        first = self.learning_first + self.slice_size * pair
        return range(first, first + self.slice_size)

    @property
    def parent_seeds(self):
        return range(self.parent_first, self.parent_first + self.parent_scan_limit)

    @property
    def stated(self):
        if self.mode == "production":
            return dict(_PRODUCTION_STATED)
        if self.mode == "looking-diagnostic":
            if _is_default_looking_diagnostic(self):
                return LOOKING_DIAGNOSTIC_U1000_TRAJECTORY_CRITERION | {"kind": "looking", "block": None}
            return _five_part_looking_criterion(self) | {"kind": "looking", "block": None}
        return None


def _five_part_looking_criterion(config):
    wave_fights = _effective_wave_fights(config)
    rate_text = f"rate={float(config.rate)!r}"
    budget = (
        f"{wave_fights} complete non-truncated fights/update (whole-fight advancing-only GAE, gamma=1.0, lam=0.95)"
        if config.whole_fight_gae
        else f"D={config.decisions} decisions/update (persistent collector, advancing-only GAE, gamma=1.0, lam=0.95)"
    )
    opts = [
        rate_text,
        f"readout={config.readout}",
        f"two_stage={config.two_stage}",
        f"whole_fight_gae={config.whole_fight_gae}",
    ]
    if config.whole_fight_gae:
        opts.append(f"wave_fights={wave_fights}")
    opts.extend(
        [
            f"separate_va_clip={config.separate_va_clip}",
            f"entropy_pk_detached={config.entropy_pk_detached}",
            f"micro_chunk={config.micro_chunk}",
        ]
    )
    opts_text = ", ".join(opts)
    max_rb = config.updates // 4
    max_fs = config.updates // 2
    hours = round(LOOKING_DIAGNOSTIC_WALL_CAP / 3600)
    parent_last = config.parent_first + config.parent_scan_limit - 1
    no_finish_clause = "no finish by update 50 of pair 0, " if config.updates >= 50 else ""
    snaps = snapshot_updates(config)
    if len(snaps) == 1:
        snap_clause = (
            f"checkpoint_every={config.checkpoint_every} intermediate snapshot state/file sha256 "
            f"(1 snapshot: u{snaps[0]}) logged"
        )
    elif snaps:
        snap_clause = (
            f"checkpoint_every={config.checkpoint_every} intermediate snapshot state/file sha256 "
            f"({len(snaps)} snapshots: u{snaps[0]}..u{snaps[-1]}) logged"
        )
    else:
        snap_clause = f"no intermediate snapshots (checkpoint_every={config.checkpoint_every} >= U={config.updates})"
    diag_items = ["greedy wins", "timeout_or_jump share", "h_kind/h_within", "separate clip counts"]
    if _uses_five_part_options(config):
        diag_items.append("n_frames_no_enemy_ship")
    diag_text = ", ".join(diag_items[:-1]) + f", and {diag_items[-1]}"
    return {
        "question": (
            f"With looking-diagnostic options ({opts_text}), U={config.updates} updates/pair, {budget}, "
            "and terminal reward v2 (intermediate=0, gamma=1.0, surrender_wins=True), does single-fight PPO "
            "improve sampled wins over matched initialization on held-out looking parents?"
        ),
        "decides": (
            f"All {config.pairs} pairs with faults=0: init and end (u{config.updates}) V_B summaries plus "
            f"per-update V_B ({config.updates}/{config.updates}) and {snap_clause}; "
            f"looking-seed eval ({config.parents} parents x 2 mixed branches): "
            f"sampled ppo-ge0 > init overall (/{config.pairs * config.parents * 2}) and in a majority of pairs. "
            f"Report {diag_text} as diagnostics."
        ),
        "direction": "higher",
        "stop": (
            f"{config.pairs} pairs, U={config.updates} updates/pair (W={config.workers}, {rate_text}, {budget}, "
            f"checkpoint_every={config.checkpoint_every}), looking eval parents {config.parent_first}..{parent_last} "
            f"(first {config.parents} eligible of {config.parent_scan_limit}, 2 mixed branches, greedy + sampled "
            f"eval), learning starts from {config.learning_first:,} ({config.slice_size:,}/pair). "
            f"Stop at >{config.max_parent_skips} parent skips, any fault, {no_finish_clause}"
            f">25% rollback (>{max_rb}/{config.updates}) or >50% first-step shortening (>{max_fs}/{config.updates}), "
            f"or {hours} hours active."
        ),
    }


def snapshot_updates(config) -> tuple[int, ...]:
    if config.mode != "looking-diagnostic":
        return ()
    return tuple(range(config.checkpoint_every, config.updates, config.checkpoint_every))


def snapshot_path(state_dir, arm, pair, update) -> Path:
    return Path(state_dir) / "weights" / f"{arm}-p{pair}-u{update:04d}.pt"


class TimingLock:
    def __init__(self, path, info=None):
        self.path = Path(path).expanduser()
        self.info = info

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        payload = {"pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if self.info:
            payload.update(self.info)
        try:
            os.write(self.fd, (json.dumps(payload, allow_nan=False) + "\n").encode("utf-8"))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.path.exists() and os.path.samestat(os.fstat(self.fd), self.path.stat()):
                self.path.unlink()
        finally:
            os.close(self.fd)


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _format_utc(timestamp):
    return datetime.fromtimestamp(float(timestamp), tz=UTC).isoformat().replace("+00:00", "Z")


def _parse_utc(text):
    if not isinstance(text, str) or not text.endswith("Z"):
        raise ValueError(f"invalid UTC timestamp {text!r}")
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"naive UTC timestamp {text!r}")
    return parsed.timestamp()


def _is_finite_nonneg(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0.0


def _is_hex64(value):
    return isinstance(value, str) and bool(_HEX64.match(value))


def _write_json_atomic(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _torch_save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    with tmp.open("rb") as saved:
        os.fsync(saved.fileno())
    tmp.replace(path)


def _pid_alive(pid):
    if type(pid) is not int or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _describe_existing_lock(lock_path, state_dir=None):
    lock_path = Path(lock_path).expanduser()
    pid = None
    with contextlib.suppress(OSError, ValueError):
        payload = _load_json(lock_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            pid = payload.get("pid")
    alive = _pid_alive(pid)
    report_status = None
    if state_dir is not None:
        with contextlib.suppress(OSError, ValueError):
            report = _load_json((Path(state_dir) / "report.json").read_text(encoding="utf-8"))
            if isinstance(report, dict):
                report_status = report.get("status")
    if alive is True:
        return f"timing lock {lock_path} is held by live process pid={pid}"
    if alive is False:
        status_note = f" and report status is {report_status!r}" if report_status is not None else ""
        return f"stale timing lock {lock_path} has dead owner pid={pid}{status_note} (torn state; refusing to repair)"
    return f"timing lock {lock_path} already exists (refusing to repair)"


def _training_settings(config):
    return ppo.Settings(
        rate=float(config.rate),
        epochs=4,
        batches=4,
        clip=0.2,
        value_weight=0.5,
        entropy_weight=0.01,
        largest_step=0.5,
        furthest=0.02,
        gamma=1.0,
        lam=0.95,
        grader_epochs=0,
        steps=config.decisions // config.workers,
        separate_va_clip=config.separate_va_clip,
        entropy_pk_detached=config.entropy_pk_detached,
        micro_chunk=config.micro_chunk,
    )


def _next_unit(config, completed_pairs, completed_evals):
    if completed_pairs < config.pairs:
        return {"phase": "train", "pair": completed_pairs}
    sched = list(schedule(config))
    if completed_evals < len(sched):
        arm, pair, branch = sched[completed_evals]
        return {"phase": "eval", "index": completed_evals, "arm": arm, "pair": pair, "branch": branch}
    return {"phase": "judge"}


def _is_legal_pause_prefix(config, completed_pairs, completed_evals):
    if type(completed_pairs) is not int or type(completed_evals) is not int:
        return False
    sched_len = len(list(schedule(config)))
    if 1 <= completed_pairs <= config.pairs and completed_evals == 0:
        return True
    return completed_pairs == config.pairs and 1 <= completed_evals <= sched_len


def _state_dict_hash(state_dict):
    digest = hashlib.sha256()
    for name, tensor in state_dict.items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def state_hash(net):
    return _state_dict_hash(net.state_dict())


def check_progress(pair, update, completed):
    if pair == 0 and update == 50 and not completed:
        raise StopTriggered("zero_completion")


def check_step_sizes(updates, rollbacks, shortened):
    if 4 * rollbacks > updates or 2 * shortened > updates:
        raise StopTriggered("step_size_pathology")


def default_docker_context(context=None):
    if context is not None:
        return context or None
    return os.environ.get("FTL_DOCKER_CONTEXT", "colima-ftl" if sys.platform == "darwin" else "") or None


def machine_name():
    if os.environ.get("FTL_MACHINE"):
        return os.environ["FTL_MACHINE"]
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            name = subprocess.check_output(["scutil", "--get", "LocalHostName"], text=True).strip()
            if name:
                return name
    return socket.gethostname()


def verify_container_mount(container, *, context=None, env_dir=ROOT / "env"):
    command = [
        "docker",
        *(["--context", context] if context else []),
        "inspect",
        container,
        "--format",
        '{{.State.Running}}\n{{range .Mounts}}{{if eq .Destination "/env"}}{{.Source}}{{end}}{{end}}',
    ]
    lines = subprocess.check_output(command, text=True).splitlines()
    running = lines[0].strip() if lines else ""
    mounted = lines[1].strip() if len(lines) > 1 else ""
    if running != "true":
        raise ValueError(f"container {container!r} is not running")
    expected = str(Path(env_dir).resolve())
    if not mounted or str(Path(mounted).resolve()) != expected:
        raise ValueError(f"container {container!r} mounts /env from {mounted!r}, expected {expected!r}")


def _runs_dir_exists(path):
    """Return False for a missing path, and reject an existing unusable directory entry."""
    if path.is_dir():
        return True
    if os.path.lexists(path):
        raise ValueError(f"runs directory {path} is not a directory")
    return False


def verify_runs_dir_writable(runs_dir, *, require_exists=False):
    """Check the host can list existing runs and create the next one."""
    path = Path(runs_dir)
    if _runs_dir_exists(path):
        if not os.access(path, os.R_OK):
            raise ValueError(f"runs directory {path} is not readable by current user")
        try:
            with os.scandir(path):
                pass
        except OSError as exc:
            raise ValueError(f"runs directory {path} is not readable by current user: {exc}") from exc
        try:
            with NamedTemporaryFile(dir=path, prefix=".write-probe-", delete=True):
                pass
        except OSError as exc:
            raise ValueError(f"runs directory {path} is not writable by current user: {exc}") from exc
        return
    if require_exists:
        raise ValueError(f"runs directory {path} does not exist")
    parent = path.parent
    if not parent.is_dir():
        raise ValueError(f"runs parent directory {parent} does not exist")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"runs parent directory {parent} is not writable by current user")


def census_command(config, folder, *, container="ftldev", context=None, git="unknown", machine=None):
    flags = {k: config.stated[k] for k in seed_alloc.CRITERION} if config.stated else {}
    command = [
        "docker",
        *(["--context", context] if context else []),
        "exec",
        "-e",
        f"FTL_GIT_COMMIT={git}",
        *(["-e", f"FTL_MACHINE={machine}"] if machine else []),
        container,
        "python3",
        "/env/scripts/census.py",
        folder.name,
        "--seeds",
        f"{config.parent_seeds.start}-{config.parent_seeds.stop - 1}",
        "--difficulty",
        "hard",
        "--advanced",
        "on",
        "--salt",
        "0",
        "--max-game-hours",
        "3.0",
        "--bot",
        REFERENCE,
        "--workers",
        str(config.workers),
    ]
    for key, value in (LIMITS | flags).items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    return command


def census(config, folder, *, container="ftldev", context=None, git="unknown", machine=None):
    command = census_command(config, folder, container=container, context=context, git=git, machine=machine)
    subprocess.run(command, cwd=ROOT, check=True, start_new_session=True)


def verify_parents_from_disk(config, folder, *, event=None, deadline=lambda: None, expected_git=None):
    manifest = _load_json((folder / "manifest.json").read_text())
    expected = {
        "bot": REFERENCE,
        "difficulty": 2,
        "advanced": True,
        "limits": LIMITS,
        "salt": 0,
        "max_game_hours": 3.0,
        "mode": "fast",
        "backend": "vanilla",
        "cheat": False,
    }
    if any(manifest["conditions"].get(k) != v for k, v in expected.items()):
        raise ValueError("parent run conditions differ from design")
    if manifest.get("stated") != config.stated:
        raise ValueError("parent criterion changed")
    starts_log = manifest.get("starts")
    if not isinstance(starts_log, list) or not starts_log or not all(isinstance(s, dict) for s in starts_log):
        raise ValueError("parent manifest has no starts")
    if len({s.get("code") for s in starts_log}) != 1:
        raise ValueError("parent manifest starts have inconsistent code")
    if (
        expected_git is not None
        and config.mode in ("production", "looking-diagnostic")
        and any(s.get("git") != expected_git for s in starts_log)
    ):
        raise ValueError("parent manifest git differs from launch")
    with kinds.summary_file(folder).open("rb") as stream:
        rows = list(_jsonl_rows(stream, kinds.summary_file(folder), allow_partial=False))
    if sorted(line["seed"] for line in rows) != list(config.parent_seeds):
        raise ValueError("missing or duplicate parent summary")
    for line in rows:
        first, closing = kinds.ends(folder / f"{line['seed']}.jsonl.gz")
        worker_ok = "worker" not in line or (type(line["worker"]) is int and line["worker"] >= 0)
        trimmed = {k: v for k, v in line.items() if k != "worker"}
        if (
            not worker_ok
            or closing is None
            or kinds.of(first, closing, line).name != kinds.PLAY
            or trimmed != closing
            or line["outcome"] == "env_failure"
        ):
            raise ValueError("parent record integrity failure")
    starts = {}
    skipped = []
    for seed in config.parent_seeds:
        deadline()
        try:
            found = launcher.find_fight_starts(folder, [seed], fight_number=1, require_no_standing_pick=True)
        except launcher.IneligibleFight as exc:
            if event is not None:
                event("parent_skipped", seed=seed, reason=str(exc))
            skipped.append((seed, str(exc)))
        else:
            if len(starts) < config.parents:
                starts.update(found)
    if len(skipped) > config.max_parent_skips or len(starts) < config.parents:
        raise StopTriggered("parent_yield")
    last = starts_log[-1]
    machine = last.get("machine")
    if machine is not None and (not isinstance(machine, dict) or not {"name", "cpu"}.issubset(machine)):
        raise ValueError("invalid machine in parent manifest")
    return starts, last, skipped


def record_and_select_parents(config, folder, event, *, run_census=census, deadline=lambda: None, expected_git=None):
    if folder.exists():
        raise ValueError("parent run already exists")
    deadline()
    run_census(config, folder)
    deadline()
    starts, last, _ = verify_parents_from_disk(
        config, folder, event=event, deadline=deadline, expected_git=expected_git
    )
    return starts, last


def schedule(config):
    for arm in arms_for(config):
        for pair in range(1 if arm == REFERENCE else config.pairs):
            for branch in (0, 1):
                yield arm, pair, branch


def eval_name(exp, arm, pair, branch):
    tag = f"ref-{arm}" if arm == REFERENCE else f"{arm}-p{pair}"
    return f"{exp}-eval-{tag}-b{branch}"


def expected_names(config, exp):
    trains = {f"{exp}-train-p{pair}-ppo-ge0" for pair in range(config.pairs)}
    evals = {eval_name(exp, arm, pair, branch) for arm, pair, branch in schedule(config)}
    return trains, evals


def _owns_run_folder(entry, exp):
    prefix = f"{exp}-"
    return entry.is_dir() and entry.name.startswith(prefix) and bool(_OWNED_SUFFIX.match(entry.name[len(prefix) :]))


def recorded_win(summary):
    outcome = summary["outcome"]
    if "reward_version" in summary:
        if (
            type(summary["reward_version"]) is not int
            or summary["reward_version"] != 2
            or not isinstance(outcome, str)
            or outcome.startswith("no_fight:")
        ):
            raise ValueError("invalid recorded fight")
        check_reward(outcome, summary["win"], summary["reward"], surrender_wins=True)
        return summary["win"]
    # Original binary-reward evaluation records remain readable.
    if outcome in (FROZE, "stalled", "decision_limit", "out_of_limit:beacon", "out_of_limit:run"):
        win = False
    else:
        win, _, _ = adjudicate_fight(outcome, player_dead=outcome == "defeat", death_reason="defeat")
    if summary["win"] is not win or type(summary["reward"]) not in (int, float) or summary["reward"] != int(win):
        raise ValueError("invalid fight result")
    return win


_PRODUCTION_STATED = CRITERION | {"kind": "confirmation", "block": [103001, 104000]}
_LEGACY_V1_LOOKING_STATED = LOOKING_DIAGNOSTIC_CRITERION | {"kind": "looking", "block": None}


def _stated_requires_reward_version(stated):
    """Current production and every looking-diagnostic criterion since reward v2 require reward_version == 2."""
    if not isinstance(stated, dict):
        return False
    if stated == _PRODUCTION_STATED:
        return True
    return stated.get("kind") == "looking" and stated != _LEGACY_V1_LOOKING_STATED


def _resolve_require_reward_version(stated, require_reward_version):
    if require_reward_version is None:
        return _stated_requires_reward_version(stated)
    if type(require_reward_version) is not bool:
        raise ValueError("require_reward_version must be a bool or None")
    return require_reward_version


def _check_arm_bot_options(conditions, arm, branch, pair, stated):
    opts = conditions.get("bot_options")
    if arm == "uniform-v2":
        if pair is None and stated == _PRODUCTION_STATED:
            raise ValueError("production uniform-v2 evaluation requires pair")
        if pair is not None and not _dicts_strictly_equal(opts, {"draw": pair}):
            raise ValueError("wrong uniform draw options")
    elif arm in SAMPLED_ARMS:
        if pair is None and stated == _PRODUCTION_STATED:
            raise ValueError("production sampled evaluation requires pair")
        if pair is not None:
            want = {"sampling": "multinomial", "generator_seed": sampled_eval_seed(pair, branch)}
            if not _dicts_strictly_equal(opts, want):
                raise ValueError(f"wrong sampled generator_seed or bot_options: {opts!r} != {want!r}")
        elif (
            not isinstance(opts, dict)
            or set(opts) != {"sampling", "generator_seed"}
            or opts["sampling"] != "multinomial"
            or type(opts["generator_seed"]) is not int
            or opts["generator_seed"] < 0
        ):
            raise ValueError(f"wrong sampled bot_options: {opts!r}")
    elif opts is not None:
        raise ValueError("unexpected bot_options for non-drawing arm")


def read_arm_from_disk(
    folder, seeds, digest, stated, arm, branch, *, pair=None, wholes=None, require_reward_version=None
):
    need_reward_version = _resolve_require_reward_version(stated, require_reward_version)
    wins = np.zeros(len(seeds), dtype=np.int8)
    errors = []
    try:
        if arm not in ALL_ARMS:
            raise ValueError(f"unexpected arm {arm!r}")
        raw = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("manifest digest differs")
        manifest = _load_json(raw)
        conditions = manifest["conditions"]
        expected = {
            "backend": "vanilla",
            "mode": "fast",
            "cheat": False,
            "difficulty": 2,
            "advanced": True,
            "salt": 0,
            "surrender_wins": True,
            "max_game_hours": 3.0,
            "limits": LIMITS,
            "bot": arm,
        }
        if (
            manifest.get("stated") != stated
            or conditions.get("expose_hidden")
            or any(conditions.get(k) != v for k, v in expected.items())
        ):
            raise ValueError("wrong criterion or evaluation conditions")
        _check_arm_bot_options(conditions, arm, branch, pair, stated)
        parent = conditions["parent"]
        if parent.get("kind") != "branch":
            raise ValueError("wrong parent kind")
        marks = parent["marks"]
        by_seed = {}
        with kinds.summary_file(folder).open("rb") as stream:
            for row in _jsonl_rows(stream, kinds.summary_file(folder), allow_partial=False):
                seed = row["seed"]
                if seed in by_seed or seed not in seeds:
                    raise ValueError(f"duplicate or unexpected summary {seed}")
                by_seed[seed] = row
        if set(marks) != {str(s) for s in seeds}:
            raise ValueError("wrong parent seeds")
        extra = {p.name for p in folder.glob("*.jsonl.gz")} - {f"{s}.jsonl.gz" for s in seeds}
        if extra:
            raise ValueError(f"unexpected trajectory files: {sorted(extra)}")
    except (ValueError, OSError, EOFError, KeyError, TypeError, AttributeError) as exc:
        return wins, [f"{folder}: {exc}"] * len(seeds)
    for i, seed in enumerate(seeds):
        try:
            rows = kinds.rows(folder / f"{seed}.jsonl.gz", take=(kinds.MIXED,))
            first = next(rows, None)
            last = first
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("invalid trajectory row")
                last = row
            closing = last.get("summary") if last else None
            summary = by_seed[seed]
            if not first or closing != summary:
                raise ValueError("record disagrees with summary")
            kind = kinds.of(first, closing, summary)
            mark = marks[str(seed)]
            if (
                kind.name != kinds.MIXED
                or kind.mark != mark
                or first.get("fixture") != {"branch": mark}
                or mark["index"] != branch
                or mark["seed"] != seed
                or (isinstance(seeds, dict) and mark["at"] != seeds[seed])
                or (wholes is not None and mark.get("whole") != wholes[seed])
            ):
                raise ValueError("wrong branch mark")
            if summary.get("bot") != arm or summary.get("manifest_sha256") != digest:
                raise ValueError("record summary does not match evaluation arm or manifest")
            if need_reward_version and "reward_version" not in summary:
                raise ValueError("missing reward version for diagnostic")
            wins[i] = recorded_win(summary)
        except (ValueError, OSError, EOFError, KeyError, TypeError) as exc:
            errors.append(f"{folder}/{seed}: {exc}")
    return wins, errors


def _reject_constant(token):
    raise ValueError(f"nonfinite JSON constant {token}")


def _load_json(raw):
    return json.loads(raw, parse_constant=_reject_constant)


def _read_events_with_prefixes(events_path):
    raw = Path(events_path).read_bytes()
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError("empty events log")
    hasher = hashlib.sha256()
    parsed = []
    for line_no, raw_line in enumerate(lines, 1):
        hasher.update(raw_line)
        text = raw_line.decode("utf-8")
        if not text.strip():
            raise ValueError(f"blank line at events.jsonl:{line_no}")
        ev = _load_json(text)
        if not isinstance(ev, dict):
            raise ValueError(f"invalid event row at events.jsonl:{line_no}")
        parsed.append((line_no, ev, hasher.hexdigest()))
    return raw, parsed


def _verify_pause_event(ev, expected_pause_id, config, state, errors):
    exp, claimed_trains, started_trains, finished_trains, claimed_evals, finished_evals = state
    expected_trains = {f"{exp}-train-p{p}-ppo-ge0" for p in finished_trains}
    if claimed_trains != expected_trains or started_trains != finished_trains or claimed_evals != finished_evals:
        errors["unexpected"].append("paused event occurred with an in-flight pair or evaluation folder")
    completed_pairs = ev.get("completed_pairs")
    completed_evals = ev.get("completed_evals")
    if (
        type(completed_pairs) is not int
        or type(completed_evals) is not int
        or completed_pairs != len(finished_trains)
        or completed_evals != len(finished_evals)
        or not _is_legal_pause_prefix(config, completed_pairs, completed_evals)
        or ev.get("next_unit") != _next_unit(config, completed_pairs, completed_evals)
    ):
        errors["unexpected"].append("paused event boundary or next_unit is illegal")
    if type(ev.get("pause_id")) is not int or ev.get("pause_id") != expected_pause_id:
        errors["unexpected"].append(f"paused event pause_id {ev.get('pause_id')!r} != {expected_pause_id}")


def _verify_resume_event(ev, open_pause, launch, errors):
    pause_ev, prefix_sha, pause_line_no = open_pause
    if (
        type(ev.get("pause_id")) is not int
        or ev.get("pause_id") != pause_ev.get("pause_id")
        or ev.get("paused_events_sha256") != prefix_sha
        or type(ev.get("paused_events_lines")) is not int
        or ev.get("paused_events_lines") != pause_line_no
        or ev.get("next_unit") != pause_ev.get("next_unit")
    ):
        errors["unexpected"].append("resumed event does not match paused prefix")
    if launch is None or ev.get("git") != launch.get("git") or ev.get("device") != launch.get("device"):
        errors["unexpected"].append("resumed event identity disagrees with launch")
    try:
        paused_ts = _parse_utc(pause_ev.get("utc"))
        resumed_ts = _parse_utc(ev.get("utc"))
    except ValueError as exc:
        errors["unexpected"].append(str(exc))
        paused_ts = resumed_ts = None
    dur = ev.get("pause_duration_s")
    active_s, paused_s, total_s = ev.get("active_s"), ev.get("paused_s"), ev.get("total_s")
    times_ok = (
        _is_finite_nonneg(dur)
        and _is_finite_nonneg(active_s)
        and _is_finite_nonneg(paused_s)
        and _is_finite_nonneg(total_s)
        and _is_finite_nonneg(pause_ev.get("active_s"))
        and _is_finite_nonneg(pause_ev.get("paused_s"))
        and abs(active_s - pause_ev["active_s"]) <= 1e-6
        and abs(paused_s - (pause_ev["paused_s"] + dur)) <= 1e-3
        and abs(total_s - (active_s + paused_s)) <= 1e-3
    )
    if (
        paused_ts is not None
        and resumed_ts is not None
        and (resumed_ts < paused_ts or (times_ok and abs(dur - (resumed_ts - paused_ts)) > 1e-3))
    ):
        times_ok = False
    if not times_ok:
        errors["unexpected"].append("resumed event elapsed time fields are invalid")


def _track_work_event(
    kind, ev, train_prefix, eval_prefix, claimed_trains, claimed_evals, started_trains, finished_trains, finished_evals
):
    if kind == "claimed":
        name = ev.get("name_of_run")
        if isinstance(name, str) and name.startswith(train_prefix):
            claimed_trains.add(name)
        elif isinstance(name, str) and name.startswith(eval_prefix):
            claimed_evals.add(name)
    elif kind == "training":
        if ev.get("arm") == "ppo-ge0" and type(ev.get("pair")) is int:
            started_trains.add(ev["pair"])
    elif kind == "checkpoint":
        if ev.get("arm") == "ppo-ge0" and type(ev.get("pair")) is int:
            finished_trains.add(ev["pair"])
    elif kind == "eval_folder":
        name = ev.get("name_of_run")
        if isinstance(name, str):
            finished_evals.add(name)


@dataclass
class _EventClock:
    active_floor: float = 0.0
    paused_s: float = 0.0
    pauses: int = 0
    last_utc: float = -math.inf

    def observe(self, ev, config):
        kind = ev["event"]
        elapsed = ev.get("elapsed_s")
        if not _is_finite_nonneg(elapsed) or elapsed + 1e-6 < self.active_floor:
            raise ResumeRefused(f"{kind}: invalid or decreasing elapsed_s")
        if kind == "launch" and "launch_utc" in ev:
            self.last_utc = _parse_utc(ev["launch_utc"])
        if kind in ("pause_requested", "paused", "resumed", "crash_recovered"):
            stamp = _parse_utc(ev.get("utc"))
            if stamp < self.last_utc:
                raise ResumeRefused("UTC moved backward in event history")
            self.last_utc = stamp
        if kind in ("pause_requested", "paused", "resumed", "crash_recovered", "finished"):
            active, paused, total = (ev.get(k) for k in ("active_s", "paused_s", "total_s"))
            if (
                not all(_is_finite_nonneg(v) for v in (active, paused, total))
                or (kind != "resumed" and active + 1e-6 < self.active_floor)
                or elapsed + 1e-6 < active
                or abs(total - (active + paused)) > 1e-3
                or (kind != "resumed" and abs(paused - self.paused_s) > 1e-6)
            ):
                raise ResumeRefused(f"{kind}: invalid elapsed time fields")
            if active >= wall_cap(config) and (
                kind in ("paused", "resumed", "crash_recovered")
                or (kind == "finished" and ev.get("status") == "complete")
            ):
                raise ResumeRefused(f"{kind}: active time reached wall clock cap")
            if kind == "pause_requested":
                source, sig = ev.get("source"), ev.get("signal")
                if "signal" not in ev or not (
                    (source == "signal" and type(sig) is int) or (source == "sentinel" and sig is None)
                ):
                    raise ResumeRefused("invalid pause_requested source or signal")
            elif kind == "resumed":
                self.paused_s = paused
            elif kind == "paused":
                self.pauses += 1
            elif kind == "finished" and not _strict_field_equal(ev.get("pauses"), self.pauses):
                raise ResumeRefused("finished pause count differs from history")
        self.active_floor = max(self.active_floor, elapsed)


def _verify_pause_chain(parsed, config, exp, errors, *, prefix, running=False):
    launch = None
    selected = None
    open_pause = None
    expected_pause_id = 1
    saw_finished = False
    clock = _EventClock()
    claimed_trains, claimed_evals = set(), set()
    started_trains, finished_trains, finished_evals = set(), set(), set()
    train_prefix, eval_prefix = f"{exp}-train-", f"{exp}-eval-"
    for line_no, ev, prefix_sha in parsed:
        kind = ev.get("event")
        if kind not in VALID_EVENTS:
            errors["unexpected"].append(f"unexpected event {kind!r}")
            continue
        if saw_finished:
            errors["unexpected"].append(f"unexpected event {kind!r} after finished")
            continue
        if open_pause is not None and kind != "resumed":
            errors["unexpected"].append(f"unexpected event {kind!r} while paused")
            continue
        try:
            clock.observe(ev, config)
        except ValueError as exc:
            errors["unexpected"].append(str(exc))
        if kind == "launch":
            if launch is not None or line_no != 1:
                errors["unexpected"].append("duplicate or misplaced launch event")
            else:
                launch = ev
        elif kind == "selected":
            if selected is not None or launch is None:
                errors["unexpected"].append("duplicate or misplaced selected event")
            else:
                selected = ev
        elif kind in ("claimed", "training", "checkpoint", "eval_folder"):
            _track_work_event(
                kind,
                ev,
                train_prefix,
                eval_prefix,
                claimed_trains,
                claimed_evals,
                started_trains,
                finished_trains,
                finished_evals,
            )
        elif kind == "checkpoint_snapshot":
            pair = ev.get("pair")
            if (
                config.mode != "looking-diagnostic"
                or type(pair) is not int
                or pair not in started_trains
                or pair in finished_trains
            ):
                errors["unexpected"].append("unexpected checkpoint_snapshot outside an active diagnostic pair")
        elif kind == "paused":
            _verify_pause_event(
                ev,
                expected_pause_id,
                config,
                (
                    exp,
                    claimed_trains,
                    started_trains,
                    finished_trains,
                    claimed_evals,
                    finished_evals,
                ),
                errors,
            )
            open_pause = (ev, prefix_sha, line_no)
            expected_pause_id += 1
        elif kind == "resumed":
            if open_pause is None:
                errors["unexpected"].append("unexpected resumed event without matching paused event")
            else:
                _verify_resume_event(ev, open_pause, launch, errors)
                open_pause = None
        elif kind == "finished":
            if prefix is not None:
                errors["unexpected"].append("cannot resume a finished experiment")
            elif (
                ev.get("status") != "complete"
                or type(ev.get("faults")) is not int
                or ev.get("faults") != 0
                or ev.get("stop_reason") is not None
            ):
                errors["unexpected"].append("finished event records a halted or incomplete run")
            saw_finished = True
    if launch is None:
        errors["unexpected"].append("missing launch event")
    if prefix is None or running:
        if open_pause is not None:
            errors["unexpected"].append("unclosed paused event at judgment")
    elif open_pause is None or parsed[-1][1].get("event") != "paused":
        errors["unexpected"].append("events log does not end with a paused event")
    elif (open_pause[0].get("completed_pairs"), open_pause[0].get("completed_evals")) != prefix:
        errors["unexpected"].append("paused event prefix disagrees with resume target")
    return launch, selected


def _strict_field_equal(actual_val, expected_val, *, allow_numeric=False, numeric_keys=()):
    if allow_numeric:
        if type(actual_val) not in (int, float) or type(expected_val) not in (int, float):
            return False
        try:
            a_f, e_f = float(actual_val), float(expected_val)
        except OverflowError:
            return False
        return math.isfinite(a_f) and math.isfinite(e_f) and actual_val == expected_val
    if type(actual_val) is not type(expected_val):
        return False
    if isinstance(expected_val, dict):
        return _dicts_strictly_equal(actual_val, expected_val, numeric_keys=numeric_keys)
    if isinstance(expected_val, list):
        return len(actual_val) == len(expected_val) and all(
            _strict_field_equal(a, e, numeric_keys=numeric_keys) for a, e in zip(actual_val, expected_val, strict=True)
        )
    return actual_val == expected_val


def _dicts_strictly_equal(actual, expected, *, numeric_keys=()):
    if not isinstance(actual, dict) or set(actual) != set(expected):
        return False
    return all(
        _strict_field_equal(actual[k], v, allow_numeric=k in numeric_keys, numeric_keys=numeric_keys)
        for k, v in expected.items()
    )


_POST_26EE6D4_UPDATE_KEYS = frozenset(
    {
        "h_kind",
        "h_within",
        "grad_norm_backbone",
        "grad_norm_policy_head",
        "grad_norm_pol_bb",
        "grad_norm_v_a_head",
        "clip_pol_bb_steps",
        "clip_v_a_head_steps",
        "clip_combined_picker_steps",
        "clip_grader_steps",
        "total_picker_steps",
        "total_grader_steps",
        "step1_ratio_min",
        "step1_ratio_max",
        "step1_ratio_mean",
        "batch_decisions",
        "cumulative_decisions",
        "n_frames_no_enemy_ship",
    }
)


def _has_post_26ee6d4_marker(ev):
    kind = ev.get("event")
    if kind == "update":
        return any(k in ev for k in _POST_26EE6D4_UPDATE_KEYS)
    if kind == "training":
        settings = ev.get("settings")
        return any(k in ev for k in _TRAINING_ARCH_DEFAULTS) or (
            isinstance(settings, dict) and any(k in settings for k in _FIVE_PART_SETTINGS_DEFAULTS)
        )
    return kind == "checkpoint_snapshot"


def _valid_legacy_events(events, config):
    if events is None:
        return True  # A config-only comparison has no journal to date.
    try:
        rows = iter(events)
    except TypeError:
        return False
    saw_update = False
    for ev in rows:
        if not isinstance(ev, dict) or _has_post_26ee6d4_marker(ev):
            return False
        kind = ev.get("event")
        if kind == "update":
            saw_update = True
            if config.mode == "dry-run" and not _valid_v_b_stats({k: ev.get(k) for k in V_B_KEYS}):
                return False
        elif config.mode == "dry-run" and kind == "checkpoint":
            try:
                _verify_v_b_summary(ev.get("v_b_summary"), config.updates)
            except ValueError:
                return False
        elif config.mode == "dry-run" and kind == "crash_recovered":
            return False
    return saw_update


def _valid_launch_config(actual, config, *, events=None):
    expected = _serialized_config(config)
    if _dicts_strictly_equal(actual, expected, numeric_keys=("rate",)):
        return True
    if _uses_five_part_options(config) or not isinstance(actual, dict):
        return False
    # Pre-u1000 legacy looking-diagnostic logs omitted checkpoint_every (e.g. 26ee6d4) and had no
    # checkpoint_every override, no checkpoint_snapshot events, and no PR-#46 diagnostic keys.
    if (
        config.mode == "looking-diagnostic"
        and "checkpoint_every" not in actual
        and config.checkpoint_every == LOOKING_DIAGNOSTIC_CHECKPOINT_EVERY
        and not snapshot_updates(config)
    ):
        legacy_expected = {k: v for k, v in expected.items() if k != "checkpoint_every"}
    # Pre-f7af4c2 legacy dry-run logs serialized the default rate (3e-5).
    elif config.mode == "dry-run" and "rate" in actual:
        legacy_expected = expected | {"rate": Check2Config.__dataclass_fields__["rate"].default}
    else:
        return False
    return _dicts_strictly_equal(actual, legacy_expected, numeric_keys=("rate",)) and _valid_legacy_events(
        events, config
    )


def _serialized_settings(config):
    data = asdict(_training_settings(config))
    if data.get("grader_rate") is None:
        data.pop("grader_rate", None)
    if data.get("macro_grader_rate") is None:
        data.pop("macro_grader_rate", None)
    if data.get("decouple_clip") is False:
        data.pop("decouple_clip", None)
    if not _uses_five_part_options(config):
        for key in _FIVE_PART_SETTINGS_DEFAULTS:
            data.pop(key, None)
    return data


def _valid_training_settings(actual, config):
    expected = _serialized_settings(config)
    if _dicts_strictly_equal(actual, expected, numeric_keys=("rate",)):
        return True
    if not _uses_five_part_options(config):
        return _dicts_strictly_equal(actual, expected | _FIVE_PART_SETTINGS_DEFAULTS, numeric_keys=("rate",))
    return False


def _valid_training_arch(ev, config):
    if _uses_five_part_options(config):
        want = {
            "readout": config.readout,
            "two_stage": config.two_stage,
            "whole_fight_gae": config.whole_fight_gae,
            "wave_fights": _effective_wave_fights(config),
        }
        return all(k in ev and type(ev[k]) is type(v) and ev[k] == v for k, v in want.items())
    if not any(k in ev for k in _TRAINING_ARCH_DEFAULTS):
        return True
    return all(k in ev and type(ev[k]) is type(v) and ev[k] == v for k, v in _TRAINING_ARCH_DEFAULTS.items())


def _check_five_part_update_counters(ev, config, comp, running_cum):
    bd = ev.get("batch_decisions")
    cd = ev.get("cumulative_decisions")
    no_es = ev.get("n_frames_no_enemy_ship")
    if config.whole_fight_gae:
        wins = ev.get("wins")
        trunc = ev.get("truncated")
        ok = (
            comp == _effective_wave_fights(config)
            and type(trunc) is int
            and trunc == 0
            and type(wins) is int
            and 0 <= wins <= comp
            and type(bd) is int
            and bd >= comp
            and type(cd) is int
            and cd == running_cum + bd
            and type(no_es) is int
            and 0 <= no_es <= bd
        )
        return cd if ok else None
    if _uses_five_part_options(config):
        wins = ev.get("wins")
        trunc = ev.get("truncated")
        ok = (
            type(bd) is int
            and bd == config.decisions
            and type(wins) is int
            and 0 <= wins <= comp <= bd
            and type(trunc) is int
            and 0 <= trunc <= config.workers
            and type(cd) is int
            and cd == running_cum + bd
            and type(no_es) is int
            and 0 <= no_es <= bd
        )
        return cd if ok else None
    return running_cum


def _verify_pair_updates(pair, pair_updates, config, errors, *, partial=False):
    trained_bucket = judged_arms(config)[1]
    indices = [ev.get("update") for ev in pair_updates]
    count = len(indices) if partial else config.updates
    if count > config.updates or any(type(n) is not int for n in indices) or indices != list(range(1, count + 1)):
        errors[trained_bucket].append(f"pair {pair}: non-contiguous update events {indices!r}")
        return
    completed = rolled = shortened = running_cum = 0
    for ev in pair_updates:
        n = ev["update"]
        comp = ev.get("completed")
        rb = ev.get("rolled_back")
        fs = ev.get("first_step_shortened")
        bad_float = any(isinstance(v, float) and not math.isfinite(v) for v in ev.values())
        if type(comp) is not int or comp < 0 or type(rb) is not bool or type(fs) is not bool or bad_float:
            errors[trained_bucket].append(f"pair {pair} update {n}: invalid or nonfinite update event")
            return
        next_cum = _check_five_part_update_counters(ev, config, comp, running_cum)
        if next_cum is None:
            errors[trained_bucket].append(f"pair {pair} update {n}: invalid five-part or whole-fight update counters")
            return
        running_cum = next_cum
        if config.mode == "looking-diagnostic" and not _valid_v_b_stats({k: ev.get(k) for k in V_B_KEYS}):
            errors[trained_bucket].append(f"pair {pair} update {n}: missing or invalid V_B stats")
            return
        completed += comp
        rolled += rb
        shortened += fs
        try:
            check_progress(pair, n, completed)
            check_step_sizes(config.updates, rolled, shortened)
        except StopTriggered as exc:
            errors[trained_bucket].append(f"pair {pair} update {n}: stop rule violated ({exc})")
            return


def _collect_training_events(events, expected_keys, config, errors):
    init_bucket, trained_bucket = judged_arms(config)
    training_seen = {}
    ckpt_events = {}
    snapshots = {}
    allowed_updates = set(snapshot_updates(config))
    updates_by_pair = {pair: [] for pair, _ in expected_keys}
    for ev in events:
        kind = ev.get("event")
        key = (ev.get("pair"), ev.get("arm"))
        if kind == "training":
            if key not in expected_keys:
                errors["unexpected"].append(f"unexpected training event {key}")
                continue
            sha = ev.get("init_sha256")
            if key in training_seen or not _is_hex64(sha):
                errors[init_bucket].append(f"invalid or duplicate training event {key}")
            else:
                training_seen[key] = sha
            if not _valid_training_settings(ev.get("settings"), config):
                errors[trained_bucket].append(f"pair {key[0]}: unexpected settings in training event")
            if not _valid_training_arch(ev, config):
                errors[trained_bucket].append(f"pair {key[0]}: unexpected architecture metadata in training event")
        elif kind == "update":
            if key not in expected_keys:
                errors["unexpected"].append(f"unexpected update event {key}")
            else:
                updates_by_pair[key[0]].append(ev)
        elif kind == "checkpoint_snapshot":
            pair, arm = key
            n = ev.get("update")
            if (
                type(pair) is not int
                or arm != "ppo-ge0"
                or key not in training_seen
                or key in ckpt_events
                or type(n) is not int
                or n not in allowed_updates
                or (pair, n) in snapshots
                or not updates_by_pair[pair]
                or updates_by_pair[pair][-1].get("update") != n
            ):
                errors["unexpected"].append(f"unexpected checkpoint_snapshot {key} update {n}")
            else:
                snapshots[pair, n] = ev
        elif kind == "checkpoint":
            if key not in expected_keys:
                errors["unexpected"].append(f"unexpected checkpoint event {key}")
            elif key in ckpt_events:
                errors[trained_bucket].append(f"duplicate checkpoint event {key}")
            else:
                ckpt_events[key] = ev
    for pair in sorted(updates_by_pair):
        _verify_pair_updates(pair, updates_by_pair[pair], config, errors)
    return training_seen, ckpt_events, snapshots


def _serialized_config(config):
    data = asdict(config)
    if config.mode != "looking-diagnostic":
        data.pop("checkpoint_every")
    if config.mode == "dry-run":
        data.pop("rate", None)
    if not _uses_five_part_options(config):
        for key in FIVE_PART_DEFAULTS:
            data.pop(key, None)
    return data


def _valid_v_b_stats(stats):
    if not isinstance(stats, dict) or set(stats) != set(V_B_KEYS):
        return False
    try:
        finite = all(type(v) in (int, float) and math.isfinite(v) for v in stats.values())
    except OverflowError:
        return False
    if not finite:
        return False
    scale = max(abs(stats["v_b_min"]), abs(stats["v_b_max"]), 1.0)
    tol = 1e-5 * scale
    return (
        stats["v_b_std"] >= 0.0
        and stats["v_b_abs_mean"] >= 0.0
        and stats["v_b_min"] <= stats["v_b_max"]
        and stats["v_b_min"] - tol <= stats["v_b_mean"] <= stats["v_b_max"] + tol
        and 0.0 <= stats["v_b_frac_calibrated"] <= 1.0
    )


def _verify_v_b_summary(summary, updates):
    if not isinstance(summary, dict) or set(summary) != {"update_1", "update_last"}:
        raise ValueError("checkpoint v_b_summary missing update_1 or update_last")
    u1, ulast = summary["update_1"], summary["update_last"]
    if not isinstance(u1, dict) or set(u1) != {"init", "trained"}:
        raise ValueError("checkpoint v_b_summary.update_1 invalid")
    if (
        not isinstance(ulast, dict)
        or set(ulast) != {"update", "init", "trained"}
        or type(ulast.get("update")) is not int
        or ulast["update"] != updates
    ):
        raise ValueError("checkpoint v_b_summary.update_last invalid")
    for label, entry in (
        ("u1.init", u1["init"]),
        ("u1.trained", u1["trained"]),
        ("ulast.init", ulast["init"]),
        ("ulast.trained", ulast["trained"]),
    ):
        if not _valid_v_b_stats(entry):
            raise ValueError(f"checkpoint v_b_summary.{label} has invalid or nonfinite stats")


def _verify_ckpt_architecture(path, ckpt, event, readout, two_stage):
    if readout not in VALID_READOUTS or type(two_stage) is not bool:
        raise ValueError(f"{path}: invalid expected checkpoint architecture metadata")
    sources = (ckpt,) if event is None else (ckpt, event)
    non_default = readout != "mean" or two_stage
    for src in sources:
        has_r, has_t = "readout" in src, "two_stage" in src
        if non_default and not (has_r and has_t):
            raise ValueError(f"{path}: checkpoint missing readout or two_stage metadata")
        if has_r != has_t:
            raise ValueError(f"{path}: checkpoint has partial architecture metadata")
        if has_r and (type(src["readout"]) is not str or src["readout"] != readout):
            raise ValueError(f"{path}: checkpoint readout differs")
        if has_t and (type(src["two_stage"]) is not bool or src["two_stage"] != two_stage):
            raise ValueError(f"{path}: checkpoint two_stage differs")


def load_checkpoint(
    path, event, pair, bundle_id, schema_digest, *, update=None, check_hash=True, readout="mean", two_stage=False
):
    """Load CPU weights only after checking the event against the requested artifact and its identity."""
    if Path(event["path"]).name != path.name:
        raise ValueError(f"{path}: checkpoint path differs")
    digest = file_hash(path)
    if digest != event["file_sha256"]:
        raise ValueError(f"{path}: checkpoint file_sha256 differs")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"{path}: invalid checkpoint file") from exc
    expected = {"init_seed": pair, "bundle_id": bundle_id, "schema_digest": schema_digest}
    if update is not None:
        expected["update"] = update
    for key, value in expected.items():
        if value is None or any(type(src[key]) is not type(value) or src[key] != value for src in (ckpt, event)):
            raise ValueError(f"{path}: checkpoint {key} differs")
    _verify_ckpt_architecture(path, ckpt, event, readout, two_stage)
    state = ckpt["state_dict"]
    if not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError(f"{path}: invalid checkpoint state dict")
    sha = _state_dict_hash(state)
    if check_hash and not sha == ckpt["sha256"] == event["sha256"]:
        raise ValueError(f"{path}: checkpoint state sha256 differs")
    return state, digest, sha


def _unit_run_name(exp, unit):
    if unit["phase"] == "train":
        return f"{exp}-train-p{unit['pair']}-ppo-ge0"
    if unit["phase"] == "eval":
        return eval_name(exp, unit["arm"], unit["pair"], unit["branch"])
    return None


def _jsonl_rows(stream, path, *, allow_partial):
    for line in stream:
        terminated = line[-1:] in (b"\n", "\n")
        if not terminated and not allow_partial:
            raise ResumeRefused(f"{path}: unterminated JSON line")
        try:
            row = _load_json(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if allow_partial and not terminated:
                break
            raise ResumeRefused(f"{path}: invalid JSON line") from exc
        if not isinstance(row, dict):
            raise ResumeRefused(f"{path}: invalid JSON row")
        yield row


def _checked_summary_seed(row, path):
    if not isinstance(row, dict) or type(row.get("seed")) is not int:
        raise ResumeRefused(f"{path}: invalid summary seed")
    if row.get("outcome") == "env_failure" or row.get("failure"):
        raise ResumeRefused(f"{path}: recorded environment fault")
    return row["seed"]


def _attempt_summaries(path, *, completed):
    summaries = {}
    with path.open("rb") as stream:
        for row in _jsonl_rows(stream, path, allow_partial=not completed):
            seed = _checked_summary_seed(row, path)
            if seed in summaries:
                raise ResumeRefused(f"{path}: duplicate summary for seed {seed}")
            row.pop("worker", None)
            summaries[seed] = row
    return summaries


def _require_trajectory_kind(path, expected, first, *summaries):
    try:
        kind = kinds.of(first, *summaries).name
    except ValueError as exc:
        raise ResumeRefused(f"{path}: invalid trajectory kind: {exc}") from exc
    if kind != expected:
        raise ResumeRefused(f"{path}: expected trajectory kind {expected}, found {kind}")


def _inspect_trajectory(path, seed, *, completed, expected_kind, bot, manifest_sha):
    first = closing = None
    if not completed and path.stat().st_size == 1 and path.read_bytes() == b"\x1f":
        return None
    try:
        for row in _jsonl_rows(kinds._lines(path), path, allow_partial=not completed):
            if closing is not None:
                raise ResumeRefused(f"{path}: more rows after closing summary")
            if first is None:
                record = row.get("record")
                if (
                    "summary" in row
                    or "raw" in row
                    or not isinstance(record, dict)
                    or type(record.get("format")) is not int
                    or record["format"] < kinds.FIRST
                ):
                    raise ResumeRefused(f"{path}: missing current trajectory header")
                first = row
                _require_trajectory_kind(path, expected_kind, first)
            elif "record" in row:
                raise ResumeRefused(f"{path}: repeated trajectory header")
            if "summary" in row:
                closing = row["summary"]
                if _checked_summary_seed(closing, path) != seed:
                    raise ResumeRefused(f"{path}: trajectory summary seed differs")
                if closing.get("bot") != bot or (
                    manifest_sha is not None and closing.get("manifest_sha256") != manifest_sha
                ):
                    raise ResumeRefused(f"{path}: trajectory summary bot or manifest differs")
                outcome = closing.get("outcome")
                if not is_prelude_unstarted(outcome):
                    try:
                        reward_class(outcome, surrender_wins=True)
                    except ValueError as exc:
                        raise ResumeRefused(f"{path}: invalid outcome {outcome!r}") from exc
                _require_trajectory_kind(path, expected_kind, first, closing)
            if ("outcome" in row or "failure" in row) and _checked_summary_seed(row, path) != seed:
                raise ResumeRefused(f"{path}: trajectory summary seed differs")
    except EOFError as exc:
        if completed:
            raise ResumeRefused(f"{path}: incomplete gzip trajectory") from exc
    except UnicodeDecodeError as exc:
        if completed or exc.reason != "unexpected end of data":
            raise ResumeRefused(f"{path}: invalid trajectory encoding") from exc
    except gzip.BadGzipFile as exc:
        raise ResumeRefused(f"{path}: corrupt gzip trajectory") from exc
    if completed and first is None:
        raise ResumeRefused(f"{path}: missing trajectory header")
    return closing


def _training_claim(config, name):
    stated = None if config.mode == "dry-run" else {"kind": "learning", "block": None, "training": name}
    return {"bot": "ppo-ge0", "expose_hidden": True, "stated": stated}


def _eval_claim(config, parent_dir, starts, wholes, arm, pair, branch):
    return {
        "bot": arm,
        "stated": config.stated,
        "parent_dir": parent_dir,
        "fight_starts": starts,
        "branch_index": branch,
        "mix": True,
        "expected_parent_wholes": wholes,
        "draw": pair if arm == "uniform-v2" else None,
        "generator_seed": sampled_eval_seed(pair, branch) if arm in SAMPLED_ARMS else None,
    }


def _verify_attempt_manifest(path, name, seeds, *, git, workers, claim_options):
    data = _load_json(path.read_bytes())
    if not isinstance(data, dict) or data.get("name") != name:
        raise ResumeRefused(f"{path}: manifest belongs to another run")
    try:
        conditions, stated = launcher.expected_run(
            path.parent.parent, name, seeds, git=git, limits=LIMITS, **claim_options
        )
    except launcher._load_replay().Refused as exc:
        raise ResumeRefused(f"{path}: invalid manifest parent: {exc}") from exc
    starts = data.get("starts")
    if not isinstance(starts, list) or len(starts) != 1 or not isinstance(starts[0], dict):
        raise ResumeRefused(f"{path}: invalid manifest start")
    # These four values describe the historical launch. Its shape, seed span, git and worker count belong to the plan.
    historical = {k: starts[0].get(k) for k in ("started", "command", "code", "machine")}
    expected = launcher.manifest_for_start(name, conditions, stated, seeds, git=git, workers=workers, **historical)
    if not _dicts_strictly_equal(
        data.pop("conditions", None), expected.pop("conditions"), numeric_keys=("max_game_hours", "beacon_minutes")
    ) or not _dicts_strictly_equal(data, expected):
        raise ResumeRefused(f"{path}: manifest fields differ")


def _inspect_attempt(folder, name, claimed_sha, seeds, *, git, claim_options, training, config, completed=False):
    """Read the original manifest even after its containing directory has been renamed."""
    if folder.is_symlink() or not folder.is_dir():
        raise ResumeRefused(f"{folder}: missing or invalid attempt folder")
    manifest = folder / "manifest.json"
    if manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
        raise ResumeRefused(f"{manifest}: unexpected attempt entry")
    manifest_sha = None
    if completed or claimed_sha is not None or manifest.exists():
        manifest_sha = launcher.manifest_digest(folder)
        if claimed_sha is not None and manifest_sha != claimed_sha:
            raise ResumeRefused(f"{folder}: aborted manifest digest differs")
        _verify_attempt_manifest(manifest, name, seeds, git=git, workers=config.workers, claim_options=claim_options)
    open_count = 0
    summaries = {}
    trajectories = {}
    highest = None
    for entry in folder.iterdir():
        if entry.is_symlink() or not entry.is_file():
            raise ResumeRefused(f"{entry}: unexpected attempt entry")
        if entry == manifest or (
            not completed
            and (
                entry.name in ("manifest.json.tmp", "summary.jsonl.tmp") or re.fullmatch(r"tmp[a-z0-9_]{8}", entry.name)
            )
        ):
            continue
        if not manifest.exists():
            raise ResumeRefused(f"{entry}: trajectory or summary without a manifest")
        if entry == kinds.summary_file(folder):
            summaries = _attempt_summaries(entry, completed=completed)
            touched = summaries
        else:
            match = re.fullmatch(r"(0|[1-9][0-9]*)\.jsonl\.gz(\.tmp)?", entry.name)
            if not match or (match[2] and completed):
                raise ResumeRefused(f"{entry}: unexpected attempt file")
            seed = int(match[1])
            if not match[2] and seed in seeds:
                closing = _inspect_trajectory(
                    entry,
                    seed,
                    completed=completed,
                    expected_kind=kinds.PLAY if training else kinds.MIXED,
                    bot=claim_options["bot"],
                    manifest_sha=manifest_sha,
                )
                if closing is not None:
                    trajectories[seed] = closing
                elif completed:
                    open_count += 1
                    if not training or config.whole_fight_gae or open_count > config.workers:
                        raise ResumeRefused(f"{entry}: unexpected open trajectory")
            touched = (seed,)
        for seed in touched:
            if seed not in seeds:
                raise ResumeRefused(f"{entry}: seed {seed} outside remaining slice")
            highest = max(seed, highest) if highest is not None else seed
    if completed and not _dicts_strictly_equal(trajectories, summaries):
        raise ResumeRefused(f"{folder}: summary.jsonl differs from completed trajectories")
    return highest


def _validate_attempt_tail(config, unit, name, tail, device):
    claim = training = None
    updates, snapshots = [], {}
    if sum(row["event"] == "pause_requested" for row in tail) > 1:
        raise ResumeRefused("duplicate pause_requested in aborted unit")
    for row in tail:
        kind = row["event"]
        if kind == "pause_requested":
            continue
        if kind == "claimed":
            if (
                name is None
                or row.get("name_of_run") != name
                or claim is not None
                or not _is_hex64(row.get("manifest_sha256"))
            ):
                raise ResumeRefused("unexpected or duplicate claim in aborted unit")
            claim = row["manifest_sha256"]
            continue
        if (
            unit["phase"] != "train"
            or claim is None
            or type(row.get("pair")) is not int
            or row["pair"] != unit["pair"]
            or row.get("arm") != "ppo-ge0"
        ):
            raise ResumeRefused("unexpected work in aborted unit")
        if kind == "training":
            # On CUDA the launch can say "cuda" while the constructed net reports "cuda:0".
            training_device = row.get("device")
            indexed_cuda = (
                device == "cuda" and isinstance(training_device, str) and re.fullmatch(r"cuda:[0-9]+", training_device)
            )
            if (
                training is not None
                or (training_device != device and not indexed_cuda)
                or not _valid_training_settings(row.get("settings"), config)
                or not _valid_training_arch(row, config)
                or not _is_hex64(row.get("init_sha256"))
                or not _strict_field_equal(row.get("init_seed"), unit["pair"])
                or not _strict_field_equal(row.get("collect_seed"), 10000 + unit["pair"])
                or not _strict_field_equal(row.get("update_seed"), 20000 + unit["pair"])
            ):
                raise ResumeRefused("invalid aborted training identity, settings or architecture")
            training = row["init_sha256"]
        elif kind == "update" and training is not None:
            updates.append(row)
        elif kind == "checkpoint_snapshot" and training is not None:
            n = row.get("update")
            if type(n) is not int or n != len(updates) or n not in snapshot_updates(config) or n in snapshots:
                raise ResumeRefused("invalid aborted checkpoint_snapshot")
            snapshots[n] = row
        else:
            raise ResumeRefused(f"unexpected {kind!r} in aborted unit")
    if updates:
        errors = {judged_arms(config)[1]: []}
        _verify_pair_updates(unit["pair"], updates, config, errors, partial=True)
        if messages := errors[judged_arms(config)[1]]:
            raise ResumeRefused("; ".join(messages))
    return claim, training, snapshots


class _CrashHistory:
    """Replay durable boundaries on the original numbered, hashed lines. Only completed attempts survive."""

    def __init__(self, parsed, config, exp, state, runs):
        self.config, self.exp, self.state, self.runs = config, exp, state, runs
        self.launch = parsed[0][1]
        if (
            self.launch.get("event") != "launch"
            or self.launch.get("exp") != exp
            or self.launch.get("cap_basis") != CAP_BASIS
            or not _dicts_strictly_equal(self.launch.get("config"), _serialized_config(config), numeric_keys=("rate",))
        ):
            raise ResumeRefused("launch disagrees with crash configuration")
        self.clock = _EventClock(last_utc=_parse_utc(self.launch.get("launch_utc")))
        self.effective = []
        self.selected = None
        self.boundary = (0, 0)
        self.tail_start = self.crash_count = 0
        self.learning_first, self.aborted_initial, self.archived_folders = {}, {}, set()
        self.retrying = False
        self.open_pause = False
        for line_no, ev, digest in parsed:
            kind = ev["event"]
            if kind == "crash_recovered":
                fields = self.recovery_fields(ev["utc"], ev["active_s"], recorded=ev)
                for key, value in fields.items():
                    if key not in ev or not _strict_field_equal(
                        ev[key], value, allow_numeric=key in ("active_s", "paused_s", "total_s")
                    ):
                        raise ResumeRefused(f"crash_recovered {key} differs from verified prefix")
                if not _dicts_strictly_equal(ev["next_unit"], fields["next_unit"]):
                    raise ResumeRefused("crash_recovered next_unit differs")
                validate_cuda_memory_fraction(self.launch["device"], ev["cuda_memory_fraction"])
                self.crash_count += 1
                self.retrying = True
                if fields["aborted_run_folder"]:
                    self.archived_folders.add(fields["aborted_run_folder"])
                if fields["next_learning_seed"] is not None:
                    self.learning_first[self.boundary[0]] = fields["next_learning_seed"]
                del self.effective[self.tail_start :]
            elif kind in ("checkpoint", "eval_folder"):
                self.advance(ev)
            elif kind == "selected":
                if self.selected is not None or any(
                    r["event"] not in ("parent_skipped", "launch") for _, r, _ in self.effective
                ):
                    raise ResumeRefused("misplaced selected event")
                self.selected = ev
            elif kind in ("paused", "resumed"):
                if kind == "paused" and any(row["event"] != "pause_requested" for row in self.tail):
                    raise ResumeRefused("paused with an in-flight unit")
                self.open_pause = kind == "paused"
            self.effective.append((line_no, ev, digest))
            if kind in ("selected", "checkpoint", "eval_folder", "resumed", "crash_recovered"):
                self.tail_start = len(self.effective)
            self.clock.observe(ev, config)
            self.lines, self.digest = line_no, digest

    @property
    def tail(self):
        return [ev for _, ev, _ in self.effective[self.tail_start :]]

    def advance(self, ev):
        completed_pairs, completed_evals = self.boundary
        unit = _next_unit(self.config, completed_pairs, completed_evals)
        if not self.selected or self.open_pause:
            raise ResumeRefused("unit completed outside running experiment")
        if (
            unit["phase"] == "train"
            and ev["event"] == "checkpoint"
            and type(ev["pair"]) is int
            and ev["pair"] == completed_pairs
            and ev["arm"] == "ppo-ge0"
        ):
            self.boundary = (completed_pairs + 1, completed_evals)
        elif (
            unit["phase"] == "eval"
            and ev["event"] == "eval_folder"
            and ev["name_of_run"] == _unit_run_name(self.exp, unit)
        ):
            self.boundary = (completed_pairs, completed_evals + 1)
        else:
            raise ResumeRefused("durable units are out of schedule order")
        # Bind all work before this completion to this unit, including attempts retried after a crash.
        claim, initial, _ = _validate_attempt_tail(
            self.config, unit, _unit_run_name(self.exp, unit), self.tail, self.launch["device"]
        )
        if unit["phase"] == "train" and self.aborted_initial.get(completed_pairs, initial) != initial:
            raise ResumeRefused(f"pair {completed_pairs}: aborted step-0 weights differ")

        if self.retrying and self.runs is not None:
            name = _unit_run_name(self.exp, unit)
            self.inspect_folder(self.runs / name, name, claim, unit, completed=True)
        self.retrying = False

    def inspect_folder(self, folder, name, claim, unit, *, completed=False):
        training = unit["phase"] == "train"
        if training:
            pair = unit["pair"]
            allocated = self.config.learning_seeds(pair)
            seeds = range(self.learning_first.get(pair, allocated.start), allocated.stop)
            options = _training_claim(self.config, name)
        else:
            parent = self.runs / f"{self.exp}-parents"
            starts, wholes = ({int(k): v for k, v in self.selected[field].items()} for field in ("starts", "wholes"))
            seeds = starts
            options = _eval_claim(self.config, parent, starts, wholes, unit["arm"], unit["pair"], unit["branch"])
            options["code"] = _load_json((parent / "manifest.json").read_bytes())["starts"][-1]["code"]
        return _inspect_attempt(
            folder,
            name,
            claim,
            seeds,
            git=self.launch["git"],
            claim_options=options,
            training=training,
            config=self.config,
            completed=completed,
        )

    def recovery_fields(self, utc, active, *, recorded=None):
        """Derive the recovery event from this prefix, reading either the live or the archived attempt."""
        if not self.selected or self.open_pause or any(r["event"] == "finished" for _, r, _ in self.effective):
            raise ResumeRefused("crash recovery requires a running, selected experiment")
        if (
            _parse_utc(utc) < self.clock.last_utc
            or not _is_finite_nonneg(active)
            or active + 1e-6 < self.clock.active_floor
        ):
            raise ResumeRefused("crash UTC or active time moved backward")
        completed_pairs, completed_evals = self.boundary
        unit = _next_unit(self.config, completed_pairs, completed_evals)
        name = _unit_run_name(self.exp, unit)
        tail = self.tail
        claim, initial, snapshots = _validate_attempt_tail(self.config, unit, name, tail, self.launch["device"])
        if initial is not None and self.aborted_initial.setdefault(completed_pairs, initial) != initial:
            raise ResumeRefused(f"pair {completed_pairs}: aborted step-0 weights differ")
        crash_id = self.crash_count + 1
        archive = f"{self.exp}-aborted-c{crash_id}-{name[len(self.exp) + 1 :]}" if name else None
        if recorded is not None:
            if recorded["aborted_run_folder"] is None:
                archive = None
        elif name is None or not os.path.lexists(self.runs / name):
            archive = None
        if claim is not None and archive is None:
            raise ResumeRefused("missing claimed aborted run folder")
        seeds = None
        if unit["phase"] == "train":
            allocated = self.config.learning_seeds(completed_pairs)
            seeds = range(self.learning_first.get(completed_pairs, allocated.start), allocated.stop)
        next_seed = seeds.start if seeds is not None else None
        if archive and self.runs is not None:
            folder = self.runs / (name if recorded is None else archive)
            if recorded is None and os.path.lexists(self.runs / archive):
                raise ResumeRefused(f"{archive}: quarantine destination already exists")
            highest = self.inspect_folder(folder, name, claim, unit)
            if highest is not None and seeds is not None:
                next_seed = highest + 1
        elif seeds is not None and self.runs is None and archive:
            next_seed = recorded["next_learning_seed"]
        if seeds is not None:
            minimum = (
                self.config.updates * _effective_wave_fights(self.config)
                if self.config.whole_fight_gae
                else self.config.workers
            )
            if type(next_seed) is not int or next_seed < seeds.start or seeds.stop - next_seed < minimum:
                raise ResumeRefused("insufficient remaining learning seeds")
        archive_root = self.state / "aborted"
        if os.path.lexists(archive_root) and (not archive_root.is_dir() or archive_root.is_symlink()):
            raise ResumeRefused(f"{archive_root}: invalid weight archive")
        archive_dir = archive_root / f"crash-{crash_id}"
        weights = self.state / "weights" if recorded is None else archive_dir
        suffix = r"(?:-u[0-9]+)?" if self.config.mode == "looking-diagnostic" else ""
        if weights.is_symlink() or (recorded is None and not weights.is_dir()):
            raise ResumeRefused(f"{weights}: invalid weights directory")
        pattern = re.compile(rf"ppo-ge0-p{completed_pairs}{suffix}\.pt(?:\.tmp)?")
        if recorded is None and os.path.lexists(archive_dir):
            raise ResumeRefused(f"{archive_dir}: quarantine destination already exists")
        moved = []
        if weights.is_dir():
            for path in sorted(weights.iterdir()):
                if seeds is not None and pattern.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                    moved.append(path.name)
                elif recorded is not None:
                    raise ResumeRefused(f"{path}: unexpected archived weight")
        for n, snapshot in snapshots.items():
            path = weights / snapshot_path(self.state, "ppo-ge0", completed_pairs, n).name
            load_checkpoint(
                path,
                snapshot,
                completed_pairs,
                self.selected["bundle_id"],
                self.selected["schema_digest"],
                update=n,
                readout=self.config.readout,
                two_stage=self.config.two_stage,
            )
        return {
            "crash_id": crash_id,
            "utc": utc,
            "crashed_events_sha256": self.digest,
            "crashed_events_lines": self.lines,
            "active_s": active,
            "paused_s": self.clock.paused_s,
            "total_s": active + self.clock.paused_s,
            "git": self.launch["git"],
            "device": self.launch["device"],
            "completed_pairs": completed_pairs,
            "completed_evals": completed_evals,
            "next_unit": unit,
            "aborted_events": len(tail),
            "aborted_run_folder": archive,
            "next_learning_seed": next_seed,
            "aborted_weight_files": moved,
        }


def _verify_training_and_checkpoints(
    state_path,
    events,
    config,
    errors,
    *,
    completed_pairs,
    expected_bundle_id=None,
    expected_schema_digest=None,
    pending_weights=(),
):
    init_bucket, trained_bucket = judged_arms(config)
    expected_keys = {(pair, "ppo-ge0") for pair in range(completed_pairs)}
    training_seen, ckpt_events, snapshots = _collect_training_events(events, expected_keys, config, errors)
    weights_dir = state_path / "weights"
    expected_weights = {f"ppo-ge0-p{pair}.pt" for pair in range(completed_pairs)}
    for pair in range(completed_pairs):
        for update in snapshot_updates(config):
            path = snapshot_path(state_path, "ppo-ge0", pair, update)
            expected_weights.add(path.name)
            try:
                load_checkpoint(
                    path,
                    snapshots[pair, update],
                    pair,
                    expected_bundle_id,
                    expected_schema_digest,
                    update=update,
                    readout=config.readout,
                    two_stage=config.two_stage,
                )
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors[trained_bucket].append(f"{path}: missing or invalid checkpoint_snapshot ({exc})")
    if weights_dir.is_dir():
        for entry in sorted(weights_dir.iterdir()):
            if entry.name not in expected_weights and entry.name not in pending_weights:
                errors["unexpected"].append(f"{entry}: unexpected checkpoint file")
    elif completed_pairs > 0:
        errors[trained_bucket].append(f"{weights_dir}: missing weights directory")
    init_hashes = {}
    ckpt_hashes = {}
    for pair in range(completed_pairs):
        ge0_init = training_seen.get((pair, "ppo-ge0"))
        if ge0_init is None:
            errors[init_bucket].append(f"pair {pair}: missing training init_sha256")
        else:
            init_hashes[pair] = ge0_init
        ev = ckpt_events.get((pair, "ppo-ge0"))
        path = weights_dir / f"ppo-ge0-p{pair}.pt"
        if ev is None:
            errors[trained_bucket].append(f"pair {pair}: missing checkpoint event for ppo-ge0")
            continue
        try:
            if file_hash(path) != ev["file_sha256"]:
                raise ValueError("checkpoint file digest differs")
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if (
                ckpt.get("init_seed") != pair
                or ckpt.get("sha256") != ev["sha256"]
                or _state_dict_hash(ckpt["state_dict"]) != ev["sha256"]
                or ckpt.get("bundle_id") != ev.get("bundle_id")
                or ckpt.get("schema_digest") != ev.get("schema_digest")
            ):
                raise ValueError("checkpoint state hash or identity differs")
            if expected_bundle_id is not None and ckpt.get("bundle_id") != expected_bundle_id:
                raise ValueError("checkpoint bundle_id differs from selected")
            if expected_schema_digest is not None and ckpt.get("schema_digest") != expected_schema_digest:
                raise ValueError("checkpoint schema_digest differs from selected")
            _verify_ckpt_architecture(path, ckpt, ev, config.readout, config.two_stage)
            if config.mode == "looking-diagnostic":
                if "v_b_summary" not in ev:
                    raise ValueError("checkpoint missing v_b_summary")
                _verify_v_b_summary(ev["v_b_summary"], config.updates)
            ckpt_hashes[pair, "ppo-ge0"] = ev["sha256"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors[trained_bucket].append(f"{path}: {exc}")
    return init_hashes, ckpt_hashes


def _verify_one_eval_event(arm, pair, branch, name, ev, claimed, starts, init_hashes, ckpt_hashes, runs_path, errors):
    if ev is None:
        errors[arm].append(f"{name}: missing eval_folder event")
        return
    if name not in claimed:
        errors[arm].append(f"{name}: missing claimed event")
    elif runs_path is not None:
        try:
            if launcher.manifest_digest(runs_path / name) != claimed[name]:
                raise ValueError("eval manifest digest differs")
        except (OSError, ValueError) as exc:
            errors[arm].append(f"{name}: {exc}")
    base_arm = _base_net_arm(arm)
    expected_net = (
        init_hashes.get(pair)
        if base_arm == "init"
        else ckpt_hashes.get((pair, "ppo-ge0"))
        if base_arm == "ppo-ge0"
        else None
    )
    summary_sha = ev.get("summary_sha256")
    if (
        ev.get("arm") != arm
        or type(ev.get("pair")) is not int
        or ev.get("pair") != pair
        or type(ev.get("branch")) is not int
        or ev.get("branch") != branch
        or type(ev.get("total")) is not int
        or ev.get("total") != len(starts)
        or not _is_hex64(summary_sha)
        or "wins" in ev
        or "outcomes" in ev
    ):
        errors[arm].append(f"{name}: eval_folder metadata invalid or leaks outcomes")
    elif runs_path is not None:
        try:
            if file_hash(kinds.summary_file(runs_path / name)) != summary_sha:
                raise ValueError("eval summary digest differs")
        except (OSError, ValueError) as exc:
            errors[arm].append(f"{name}: {exc}")
    if base_arm in ("init", "ppo-ge0"):
        if expected_net is None or ev.get("net_sha256") != expected_net:
            errors[arm].append(f"{name}: net_sha256 {ev.get('net_sha256')!r} != expected {expected_net!r}")
    elif ev.get("net_sha256") is not None:
        errors[arm].append(f"{name}: unexpected net_sha256 for reference arm")
    if arm in SAMPLED_ARMS:
        want_seed = sampled_eval_seed(pair, branch)
        if type(ev.get("generator_seed")) is not int or ev.get("generator_seed") != want_seed:
            errors[arm].append(f"{name}: generator_seed {ev.get('generator_seed')!r} != expected {want_seed!r}")
    elif ev.get("generator_seed") is not None:
        errors[arm].append(f"{name}: unexpected generator_seed for non-sampled arm")


def _verify_claimed_and_eval_events(
    events, config, exp, starts, init_hashes, ckpt_hashes, errors, *, runs_dir, completed_pairs, completed_evals
):
    trained_bucket = judged_arms(config)[1]
    sched = list(schedule(config))
    expected_trains = {f"{exp}-train-p{pair}-ppo-ge0" for pair in range(completed_pairs)}
    expected_eval_tuples = sched[:completed_evals]
    expected_evals = {eval_name(exp, arm, pair, branch) for arm, pair, branch in expected_eval_tuples}
    expected_claimed = expected_trains | expected_evals
    claimed = {}
    eval_events = {}
    for ev in events:
        kind = ev.get("event")
        if kind == "claimed":
            name = ev.get("name_of_run")
            digest = ev.get("manifest_sha256")
            if name not in expected_claimed:
                errors["unexpected"].append(f"unexpected claimed event {name!r}")
            elif name in claimed or not _is_hex64(digest):
                errors["unexpected"].append(f"invalid or duplicate claimed event {name!r}")
            else:
                claimed[name] = digest
        elif kind == "eval_folder":
            name = ev.get("name_of_run")
            if name not in expected_evals:
                errors["unexpected"].append(f"unexpected eval_folder event {name!r}")
            elif name in eval_events:
                arm = ev.get("arm") if ev.get("arm") in arms_for(config) else "unexpected"
                errors[arm].append(f"duplicate eval_folder event for {name}")
            else:
                eval_events[name] = ev
    runs_path = Path(runs_dir) if runs_dir is not None else None
    for name in sorted(expected_trains):
        digest = claimed.get(name)
        if digest is None:
            errors[trained_bucket].append(f"{name}: missing claimed event")
        elif runs_path is not None:
            try:
                if launcher.manifest_digest(runs_path / name) != digest:
                    raise ValueError("train manifest digest differs")
            except (OSError, ValueError) as exc:
                errors[trained_bucket].append(f"{name}: {exc}")
    for arm, pair, branch in expected_eval_tuples:
        name = eval_name(exp, arm, pair, branch)
        _verify_one_eval_event(
            arm, pair, branch, name, eval_events.get(name), claimed, starts, init_hashes, ckpt_hashes, runs_path, errors
        )
    return claimed, expected_claimed


_DISK_ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    OverflowError,
    EOFError,
    RuntimeError,
    pickle.UnpicklingError,
)


def _verify_history(parsed, state, config, exp, starts, runs_dir, prefix, errors):
    folders = set()
    if any(row["event"] == "crash_recovered" for _, row, _ in parsed):
        history = _CrashHistory(parsed, config, exp, state, Path(runs_dir) if runs_dir is not None else None)
        parsed, folders = history.effective, history.archived_folders
    _verify_records(state, config, exp, starts, runs_dir, prefix, parsed, errors, folders)
    return [ev for _, ev, _ in parsed]


def verify_state_from_disk(state_dir, config, exp, starts, arrays=None, *, runs_dir=None, prefix=None):
    del arrays  # wins are always recomputed from disk by read_arm_from_disk, never read from events.jsonl
    errors = {arm: [] for arm in (*arms_for(config), "unexpected")}
    state = Path(state_dir)
    try:
        _, parsed = _read_events_with_prefixes(state / "events.jsonl")
        _verify_history(parsed, state, config, exp, starts, runs_dir, prefix, errors)
    except _DISK_ERRORS as exc:
        errors["unexpected"].append(f"{state}: {exc}")
    return errors


def _verify_weight_archives(state, events):
    root = state / "aborted"
    expected = {
        f"crash-{ev['crash_id']}" for ev in events if ev["event"] == "crash_recovered" and ev["aborted_weight_files"]
    }
    if not os.path.lexists(root) and not expected:
        return
    if root.is_symlink() or not root.is_dir():
        raise ResumeRefused(f"{root}: invalid weight archive")
    entries = list(root.iterdir())
    if {p.name for p in entries} != expected or any(p.is_symlink() or not p.is_dir() for p in entries):
        raise ResumeRefused(f"{root}: weight archive directories differ from recovery events")


def _verify_records(
    state_path, config, exp, starts, runs_dir, prefix, parsed, errors, folders, *, running=False, pending_weights=()
):
    if prefix is None:
        completed_pairs, completed_evals = config.pairs, len(list(schedule(config)))
    elif not isinstance(prefix, tuple) or len(prefix) != 2 or not (running or _is_legal_pause_prefix(config, *prefix)):
        errors["unexpected"].append(f"illegal resume prefix {prefix!r}")
        return errors
    else:
        completed_pairs, completed_evals = prefix
    events = [ev for _, ev, _ in parsed]
    _verify_weight_archives(state_path, events)
    launch, selected = _verify_pause_chain(parsed, config, exp, errors, prefix=prefix, running=running)
    if isinstance(launch, dict) and not _valid_launch_config(launch.get("config"), config, events=events):
        errors["unexpected"].append("launch event config disagrees with expected config")
    bundle_id = selected.get("bundle_id") if isinstance(selected, dict) else None
    schema_digest = selected.get("schema_digest") if isinstance(selected, dict) else None
    parent_manifest_sha = selected.get("parent_manifest_sha256") if isinstance(selected, dict) else None
    if not _is_hex64(parent_manifest_sha):
        errors["unexpected"].append("selected event missing valid parent_manifest_sha256")
    elif runs_dir is not None:
        parent_dir = Path(runs_dir) / f"{exp}-parents"
        try:
            if launcher.manifest_digest(parent_dir) != parent_manifest_sha:
                raise ValueError("parent manifest digest differs")
        except (OSError, ValueError) as exc:
            errors["unexpected"].append(f"{parent_dir}: {exc}")
    init_hashes, ckpt_hashes = _verify_training_and_checkpoints(
        state_path,
        events,
        config,
        errors,
        completed_pairs=completed_pairs,
        expected_bundle_id=bundle_id,
        expected_schema_digest=schema_digest,
        pending_weights=pending_weights,
    )
    _, expected_claimed = _verify_claimed_and_eval_events(
        events,
        config,
        exp,
        starts,
        init_hashes,
        ckpt_hashes,
        errors,
        runs_dir=runs_dir,
        completed_pairs=completed_pairs,
        completed_evals=completed_evals,
    )
    if runs_dir is not None:
        runs_path = Path(runs_dir)
        expected_folders = {f"{exp}-parents"} | expected_claimed | folders
        if runs_path.is_dir():
            for entry in sorted(runs_path.iterdir()):
                if _owns_run_folder(entry, exp) and entry.name not in expected_folders:
                    errors["unexpected"].append(f"{entry}: unexpected experiment folder")
    return errors


@torch.no_grad()
def _grade_value_summary(net, pair_tensors, *, chunk=64):
    seen_cpu, hidden_cpu = pair_tensors
    device = ppo._device(net)
    total = len(hidden_cpu.told) if hasattr(hidden_cpu, "told") else len(hidden_cpu)
    parts = []
    for start in range(0, total, chunk):
        rows = slice(start, min(start + chunk, total))
        parts.append(net.grade(seen_cpu.take(rows).to(device), hidden_cpu.take(rows).to(device)).detach().cpu())
    return check2.value_summary(torch.cat(parts))


def _eval_v_b_summary(net, init_state_cpu, initial_sha, u1_cpu, u_last_cpu, updates):
    net.eval()
    trained_u1 = _grade_value_summary(net, u1_cpu)
    trained_last = _grade_value_summary(net, u_last_cpu)
    net.load_state_dict(init_state_cpu)
    if state_hash(net) != initial_sha:
        raise ValueError("step-0 weights differed during V_B summary")
    init_u1 = _grade_value_summary(net, u1_cpu)
    init_last = _grade_value_summary(net, u_last_cpu)
    return {
        "update_1": {"init": init_u1, "trained": trained_u1},
        "update_last": {"update": updates, "init": init_last, "trained": trained_last},
    }


def _paired_diagnostic_summary(wins_a, wins_b):
    denom = int(wins_a.size)
    per_pair_a = [int(row.sum()) for row in wins_a]
    per_pair_b = [int(row.sum()) for row in wins_b]
    return {
        "wins_init": int(wins_a.sum()),
        "wins_trained": int(wins_b.sum()),
        "denominator": denom,
        "rate_init": float(wins_a.sum() / denom) if denom else 0.0,
        "rate_trained": float(wins_b.sum() / denom) if denom else 0.0,
        "mean_diff": float((wins_b.sum() - wins_a.sum()) / denom) if denom else 0.0,
        "per_pair_init": per_pair_a,
        "per_pair_trained": per_pair_b,
        "pairs_improved": sum(b > a for a, b in zip(per_pair_a, per_pair_b, strict=True)),
        "pairs_worse": sum(b < a for a, b in zip(per_pair_a, per_pair_b, strict=True)),
    }


def judge_from_disk(config, runs, exp, starts, digests, *, wholes=None, state_dir=None):
    active_arms = arms_for(config)
    arrays = {
        arm: np.zeros((1 if arm == REFERENCE else config.pairs, len(starts), 2), dtype=np.int8) for arm in active_arms
    }
    errors = {arm: [] for arm in (*active_arms, "unexpected")}
    runs_path = Path(runs)
    expected_trains, expected_evals = expected_names(config, exp)
    expected_claimed = expected_trains | expected_evals
    expected_folders = {f"{exp}-parents"} | expected_claimed
    if state_dir is None and runs_path.is_dir():
        for entry in sorted(runs_path.iterdir()):
            if _owns_run_folder(entry, exp) and entry.name not in expected_folders:
                errors["unexpected"].append(f"{entry}: unexpected experiment folder")
    for name in sorted(set(digests) - expected_claimed):
        errors["unexpected"].append(f"{name}: unexpected digest entry")
    for arm, pair, branch in schedule(config):
        name = eval_name(exp, arm, pair, branch)
        values, faults = read_arm_from_disk(
            runs_path / name,
            starts,
            digests.get(name),
            config.stated,
            arm,
            branch,
            pair=pair,
            wholes=wholes,
            require_reward_version=requires_reward_version(config),
        )
        arrays[arm][pair, :, branch] = values
        errors[arm].extend(faults)
    if state_dir is not None:
        for arm, state_errors in verify_state_from_disk(
            state_dir, config, exp, starts, arrays, runs_dir=runs_path
        ).items():
            errors[arm].extend(state_errors)
    faults = sum(map(len, errors.values()))
    out = {
        "faults": faults,
        "errors": errors,
        "check2_passed": False,
        "wins": {arm: int(values.sum()) for arm, values in arrays.items()},
    }
    if faults:
        return out
    if config.mode == "looking-diagnostic":
        out["diagnostic_eval"] = {
            "greedy": _paired_diagnostic_summary(arrays["init"], arrays["ppo-ge0"]),
            "sampled": _paired_diagnostic_summary(arrays["init-sampled"], arrays["ppo-ge0-sampled"]),
            "uniform_v2_wins": int(arrays["uniform-v2"].sum()),
            "reference_wins": int(arrays[REFERENCE].sum()),
        }
        return out
    init_arm, trained_arm = judged_arms(config)
    q1 = check2.evaluate_paired_wins(
        arrays[init_arm],
        arrays[trained_arm],
        delta=0.05,
        confidence=0.975,
        replicates=10_000,
        seed=0,
        min_pairs=10,
        min_parents=20,
        faults_a=len(errors[init_arm]),
        faults_b=len(errors[trained_arm]),
    )
    out["q1"] = asdict(q1)
    out["check2_passed"] = bool(config.mode == "production" and out["q1"]["passes"])
    return out


class Experiment:
    def __init__(
        self,
        config,
        exp,
        state_dir,
        runs_dir,
        bundle,
        *,
        git,
        device=None,
        cuda_memory_fraction=None,
        env_mount=None,
        clock=time.monotonic,
        wall_clock=time.time,
        run_census=census,
        episode_factory=None,
        python_cmd=None,
    ):
        if not exp or Path(exp).name != exp or exp.startswith("."):
            raise ValueError("expected a plain experiment name")
        runs_path = Path(runs_dir)
        _runs_dir_exists(runs_path)  # Resolving first would turn a dangling link into a creatable path.
        self.config, self.exp, self.state, self.runs = config, exp, Path(state_dir).resolve(), runs_path.resolve()
        if self.state.is_relative_to(self.runs):
            raise ValueError("state directory must be outside runs")
        self.bundle = bundle
        self.git, self.clock, self.wall_clock, self.run_census = git, clock, wall_clock, run_census
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.cuda_memory_fraction = validate_cuda_memory_fraction(self.device, cuda_memory_fraction)
        self.env_mount = (
            Path(env_mount).resolve()
            if env_mount is not None
            else (self.runs.parent if self.runs.name == "runs" else None)
        )
        self.episode = episode_factory or (
            lambda spec: bridge.BridgeEpisode(
                spec, self.bundle, schema=self.schema, python_cmd=python_cmd, env_mount=self.env_mount
            )
        )
        self.digests, self.weights, self.initial = {}, {}, {}
        self.learning_first = {}
        self.retry_archives = {}
        self.parent = self.runs / f"{exp}-parents"
        self.started = 0.0
        self.prior_active_s = 0.0
        self.paused_s = 0.0
        self.pause_count = 0
        self._pause_signal = None
        self._pause_logged = False

    def _active_s(self):
        return self.prior_active_s + max(0.0, self.clock() - self.started)

    def _pause_request_path(self):
        return self.state / "pause.request"

    def _check_pause_request(self):
        if self._pause_logged:
            return True
        if self._pause_signal is not None:
            source, sig = "signal", self._pause_signal
        elif self._pause_request_path().exists():
            source, sig = "sentinel", None
        else:
            return False
        active_s = self._active_s()
        self.event(
            "pause_requested",
            source=source,
            signal=sig,
            utc=_format_utc(self.wall_clock()),
            active_s=active_s,
            paused_s=self.paused_s,
            total_s=active_s + self.paused_s,
            durable=True,
        )
        self._pause_logged = True
        return True

    @contextlib.contextmanager
    def _install_signal_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = {}

        def handler(signum, _frame):
            if self._pause_signal is None:
                self._pause_signal = signum

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, handler)
        try:
            yield
        finally:
            for sig, prev in previous.items():
                signal.signal(sig, prev)

    def _write_running_report(self, completed_pairs, completed_evals, *, active_s=None):
        active = self._active_s() if active_s is None else active_s
        payload = {
            "status": "running",
            "stop_reason": None,
            "faults": 0,
            "exp": self.exp,
            "mode": self.config.mode,
            "git": self.git,
            "device": str(self.device),
            "cap_basis": CAP_BASIS,
            "active_s": active,
            "paused_s": self.paused_s,
            "total_s": active + self.paused_s,
            "pauses": self.pause_count,
            "completed_pairs": completed_pairs,
            "total_pairs": self.config.pairs,
            "completed_evals": completed_evals,
            "total_evals": len(list(schedule(self.config))),
            "next_unit": _next_unit(self.config, completed_pairs, completed_evals),
            "weights_policy": WEIGHTS_POLICY,
        }
        _write_json_atomic(self.state / "report.json", payload)

    def _commit_pause(self, completed_pairs, completed_evals):
        pause_id = self.pause_count + 1
        paused_utc = _format_utc(self.wall_clock())
        active_s = self._active_s()
        if active_s >= wall_cap(self.config):
            raise StopTriggered("wall_clock_cap")
        total_s = active_s + self.paused_s
        next_unit = _next_unit(self.config, completed_pairs, completed_evals)
        self.event(
            "paused",
            pause_id=pause_id,
            utc=paused_utc,
            active_s=active_s,
            paused_s=self.paused_s,
            total_s=total_s,
            completed_pairs=completed_pairs,
            completed_evals=completed_evals,
            next_unit=next_unit,
            durable=True,
        )
        events_bytes = (self.state / "events.jsonl").read_bytes()
        paused_report = {
            "status": "paused",
            "stop_reason": "operator_pause",
            "faults": 0,
            "pause_id": pause_id,
            "paused_utc": paused_utc,
            "cap_basis": CAP_BASIS,
            "active_s": active_s,
            "paused_s": self.paused_s,
            "total_s": total_s,
            "pauses": pause_id,
            "completed_pairs": completed_pairs,
            "total_pairs": self.config.pairs,
            "completed_evals": completed_evals,
            "total_evals": len(list(schedule(self.config))),
            "next_unit": next_unit,
            "events_sha256": hashlib.sha256(events_bytes).hexdigest(),
            "events_lines": len(events_bytes.splitlines()),
            "exp": self.exp,
            "mode": self.config.mode,
            "git": self.git,
            "config": _serialized_config(self.config),
            "bundle_id": self.bundle.bundle_id,
            "schema_digest": self.schema.digest(),
            "device": str(self.device),
            "weights_policy": WEIGHTS_POLICY,
        }
        _write_json_atomic(self.state / "report.json", paused_report)
        self.pause_count = pause_id
        with contextlib.suppress(OSError):
            self._pause_request_path().unlink()
        notice = (
            f"PAUSED pause_id={pause_id} events_sha256={paused_report['events_sha256']} "
            f"events_lines={paused_report['events_lines']} "
            f"next_unit={json.dumps(next_unit, sort_keys=True)}"
        )
        with contextlib.suppress(OSError, ValueError):
            if sys.stdout is not None:
                sys.stdout.write(notice + "\n")
                sys.stdout.flush()
        LOG.info(notice)
        return paused_report

    def event(self, name, *, durable=False, **fields):
        with (self.state / "events.jsonl").open("a", encoding="utf-8") as out:
            # Resume starts from the paused active time, so both fields must freeze the same sample.
            elapsed = fields["active_s"] if name == "paused" else self._active_s()
            out.write(json.dumps(dict(event=name, elapsed_s=elapsed, **fields), allow_nan=False) + "\n")
            if durable:
                out.flush()
                os.fsync(out.fileno())

    def deadline(self):
        if self._active_s() >= wall_cap(self.config):
            raise StopTriggered("wall_clock_cap")

    def net(self, pair):
        extra = (
            {"readout": self.config.readout, "two_stage": self.config.two_stage}
            if (self.config.readout != "mean" or self.config.two_stage)
            else {}
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(pair)
            net = Net(self.schema, width=128, layers=4, heads=4, priors=self.bundle, **extra)
        return net.to(self.device)

    def _record_fault_summary(self, folder, record_path, digest):
        if record_path and Path(record_path).is_file():
            with contextlib.suppress(ValueError, OSError, EOFError):
                launcher.append_summary(folder, record_path, expected_manifest_sha256=digest)

    def claim(self, name, seeds, **args):
        if (self.runs / name).exists():
            raise ValueError(f"run folder exists: {name}")
        folder, _ = launcher.claim_run(
            self.runs,
            name,
            seeds,
            git=self.git,
            code=self.code,
            machine=self.machine,
            workers=self.config.workers,
            limits=LIMITS,
            retry_archives=self.retry_archives,
            **args,
        )
        digest = launcher.manifest_digest(folder)
        self.digests[name] = digest
        self.event("claimed", name_of_run=name, manifest_sha256=digest, durable=True)
        return folder, digest

    def train_arm(self, pair):
        self.deadline()
        cfg = self.config
        is_diag = cfg.mode == "looking-diagnostic"
        snapshot_set = set(snapshot_updates(cfg))
        net = self.net(pair)
        if not ppo.pinned(ppo._device(net)):
            raise ValueError("training requires pinned device")
        initial = state_hash(net)
        if self.initial.setdefault(pair, initial) != initial:
            raise ValueError("step-0 weights differ")
        init_state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()} if is_diag else None
        arm = "ppo-ge0"
        name = f"{self.exp}-train-p{pair}-{arm}"
        allocated = cfg.learning_seeds(pair)
        seeds = range(self.learning_first.get(pair, allocated.start), allocated.stop)
        folder, digest = self.claim(name, seeds, **_training_claim(cfg, name))

        def make(seed):
            return self.episode(
                FightSpec(
                    seed,
                    salt=0,
                    difficulty=2,
                    advanced=True,
                    max_game_hours=3.0,
                    surrender_wins=True,
                    bot=arm,
                    record_path=str(folder / f"{seed}.jsonl.gz"),
                    manifest_sha256=digest,
                    expose_hidden=True,
                    **LIMITS,
                )
            )

        def finished(spec):
            launcher.append_summary(folder, spec.record_path, expected_manifest_sha256=digest)

        def faulted(spec):
            self._record_fault_summary(folder, spec.record_path, digest)

        collect, update = [torch.Generator().manual_seed(base + pair) for base in (10000, 20000)]
        settings = _training_settings(cfg)
        use_five_part = _uses_five_part_options(cfg)
        wave_fights = _effective_wave_fights(cfg)
        arch_fields = (
            {
                "readout": cfg.readout,
                "two_stage": cfg.two_stage,
                "whole_fight_gae": cfg.whole_fight_gae,
                "wave_fights": wave_fights,
            }
            if use_five_part
            else {}
        )
        ckpt_arch = {"readout": cfg.readout, "two_stage": cfg.two_stage} if use_five_part else {}
        self.event(
            "training",
            settings=_serialized_settings(cfg),
            pair=pair,
            arm=arm,
            device=str(ppo._device(net)),
            init_seed=pair,
            init_sha256=initial,
            collect_seed=collect.initial_seed(),
            update_seed=update.initial_seed(),
            durable=True,
            **arch_fields,
        )
        optim = ppo.optimizers(net, settings.rate)
        completed = rolled = shortened = cumulative_decisions = 0
        u1_cpu = u_last_cpu = None
        collector_cls = WholeFightCollector if cfg.whole_fight_gae else PersistentCollector
        budget = wave_fights if cfg.whole_fight_gae else cfg.decisions
        with collector_cls(
            make, seeds, cfg.workers, collect, on_episode_done=finished, on_episode_fault=faulted
        ) as collector:
            for n in range(1, cfg.updates + 1):
                self.deadline()
                before = self.clock()
                batch = collector.collect(
                    net, budget, settings.gamma, settings.lam, **({"record_v_b": True} if is_diag else {})
                )
                self.deadline()
                collected = self.clock()
                batch_decisions = len(batch.picks) if hasattr(batch, "picks") else cfg.decisions
                diag = check2.update_paired(net, optim, batch, settings, update, grader_draws=None)
                batch_stats = {
                    k: getattr(batch, k)
                    for k in (
                        "completed",
                        "wins",
                        "truncated",
                        "unstarted",
                        "sim_frames",
                        "estimate_a_mse",
                        "estimate_b_mse",
                    )
                }
                if use_five_part:
                    cumulative_decisions += batch_decisions
                    batch_stats["batch_decisions"] = batch_decisions
                    batch_stats["cumulative_decisions"] = cumulative_decisions
                    batch_stats["n_frames_no_enemy_ship"] = getattr(batch, "no_enemy_ship_frames", 0)
                if is_diag:
                    for key in V_B_KEYS:
                        if hasattr(batch, key):
                            batch_stats[key] = getattr(batch, key)
                    if hasattr(batch, "seen") and hasattr(batch, "hidden"):
                        if n == 1:
                            u1_cpu = (batch.seen.to("cpu"), batch.hidden.to("cpu"))
                        if n == cfg.updates:
                            u_last_cpu = (batch.seen.to("cpu"), batch.hidden.to("cpu"))
                del batch
                release_cuda_cache(self.device)
                if not all(math.isfinite(x) for x in diag.values()) or not all(
                    torch.isfinite(p).all() for p in net.parameters()
                ):
                    raise FloatingPointError("nonfinite update")
                diag["first_step_shortened"] = diag["steps"] == 1 and diag["shortened"]
                logged_diag = (
                    diag
                    if (is_diag or use_five_part)
                    else {k: v for k, v in diag.items() if k in _LEGACY_UPDATE_DIAG_KEYS}
                )
                completed += batch_stats["completed"]
                rolled += diag["rolled_back"]
                shortened += diag["first_step_shortened"]
                self.event(
                    "update",
                    arm=arm,
                    pair=pair,
                    update=n,
                    collect_wall_s=collected - before,
                    update_wall_s=self.clock() - collected,
                    **logged_diag,
                    **batch_stats,
                )
                check_progress(pair, n, completed)
                check_step_sizes(cfg.updates, rolled, shortened)
                if is_diag and n in snapshot_set:
                    snap_path = snapshot_path(self.state, arm, pair, n)
                    state_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                    metadata = {
                        "schema_digest": self.schema.digest(),
                        "bundle_id": self.bundle.bundle_id,
                        "init_seed": pair,
                        "update": n,
                        "sha256": _state_dict_hash(state_cpu),
                        **ckpt_arch,
                    }
                    _torch_save_atomic(dict(state_dict=state_cpu, **metadata), snap_path)
                    del state_cpu
                    self.event(
                        "checkpoint_snapshot",
                        arm=arm,
                        pair=pair,
                        path=str(snap_path),
                        file_sha256=file_hash(snap_path),
                        durable=True,
                        **metadata,
                    )
                self._check_pause_request()
        path = self.state / "weights" / f"{arm}-p{pair}.pt"
        metadata = {
            "schema_digest": self.schema.digest(),
            "bundle_id": self.bundle.bundle_id,
            "init_seed": pair,
            "sha256": state_hash(net),
            **ckpt_arch,
        }
        state_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        _torch_save_atomic(dict(state_dict=state_cpu, **metadata), path)
        self.weights[pair, arm] = file_hash(path)
        del optim
        v_b_summary = (
            _eval_v_b_summary(net, init_state_cpu, initial, u1_cpu, u_last_cpu, cfg.updates)
            if is_diag and u1_cpu is not None and u_last_cpu is not None
            else None
        )
        self.event(
            "checkpoint",
            arm=arm,
            pair=pair,
            path=str(path),
            file_sha256=self.weights[pair, arm],
            durable=True,
            **metadata,
            **({"v_b_summary": v_b_summary} if v_b_summary is not None else {}),
        )
        del net, init_state_cpu, u1_cpu, u_last_cpu
        release_cuda_cache(self.device)

    def restored(self, pair, arm):
        if arm not in ("init", "ppo-ge0", *SAMPLED_ARMS):
            raise ValueError(f"unexpected net arm {arm!r}")
        base_arm = _base_net_arm(arm)
        net = self.net(pair)
        if state_hash(net) != self.initial[pair]:
            raise ValueError("reconstructed step-0 weights differ")
        if base_arm != "init":
            path = self.state / "weights" / f"{base_arm}-p{pair}.pt"
            if file_hash(path) != self.weights[pair, base_arm]:
                raise ValueError("checkpoint digest differs")
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            if (ckpt["bundle_id"], ckpt["schema_digest"], ckpt["init_seed"]) != (
                self.bundle.bundle_id,
                self.schema.digest(),
                pair,
            ):
                raise ValueError("checkpoint identity differs")
            _verify_ckpt_architecture(path, ckpt, None, self.config.readout, self.config.two_stage)
            net.load_state_dict(ckpt["state_dict"])
            if state_hash(net) != ckpt["sha256"]:
                raise ValueError("checkpoint weights differ")
        return net.eval()

    def evaluate_folder(self, starts, wholes, arm, pair, branch):
        self.deadline()
        folder_started = self.clock()
        is_sampled = arm in SAMPLED_ARMS
        name = eval_name(self.exp, arm, pair, branch)
        options = _eval_claim(self.config, self.parent, starts, wholes, arm, pair, branch)
        gen_seed = options["generator_seed"]
        folder, digest = self.claim(name, starts, **options)
        specs = launcher.make_branch_specs(folder, manifest_sha256=digest, code=self.code)
        if any(getattr(spec, "expose_hidden", False) for spec in specs):
            raise ValueError("evaluation requires visible-only episode specs")
        net = self.restored(pair, arm) if arm not in (REFERENCE, "uniform-v2") else None
        waiting = iter(specs)
        active = []
        with ExitStack() as stack:
            while True:
                starting = []
                for spec in islice(waiting, self.config.workers - len(active)):
                    self.deadline()
                    episode = stack.enter_context(self.episode(spec))
                    episode.send_reset()
                    ep_draws = episode_sample_generator(gen_seed, spec.seed) if is_sampled else None
                    starting.append((episode, ep_draws))
                for episode, ep_draws in starting:
                    try:
                        frame, _ = episode.recv_reset()
                    except bridge.BridgeFault:
                        self._record_fault_summary(folder, episode.spec.record_path, digest)
                        raise
                    if frame is None:
                        raise ValueError("branch reset ended before the fight")
                    check2.check_visible_eval_frame(frame)
                    active.append((episode, frame, ep_draws))
                if not active:
                    break
                self.deadline()
                for episode, frame, ep_draws in active:
                    if net is None:
                        episode.send_play_bot(pair if arm == "uniform-v2" else None)
                    elif is_sampled:
                        episode.send_step(ppo.sample(net, frame, ep_draws))
                    else:
                        episode.send_step(ppo.best(net, frame))
                continuing = []
                for episode, _, ep_draws in active:
                    try:
                        frame, _, info = episode.recv_play_bot() if net is None else episode.recv_step()
                    except bridge.BridgeFault:
                        self._record_fault_summary(folder, episode.spec.record_path, digest)
                        raise
                    if frame is None:
                        row = launcher.append_summary(folder, episode.spec.record_path, expected_manifest_sha256=digest)
                        if row["win"] is not info["win"] or row["outcome"] != info["reason"]:
                            raise ValueError("worker result differs from record")
                    else:
                        check2.check_visible_eval_frame(frame)
                        continuing.append((episode, frame, ep_draws))
                active = continuing
                self._check_pause_request()
        summary_sha256 = file_hash(kinds.summary_file(folder))
        self.event(
            "eval_folder",
            name_of_run=name,
            arm=arm,
            pair=pair,
            branch=branch,
            net_sha256=state_hash(net) if net is not None else None,
            summary_sha256=summary_sha256,
            total=len(specs),
            wall_s=self.clock() - folder_started,
            durable=True,
            **({"generator_seed": gen_seed} if is_sampled else {}),
        )
        del net
        release_cuda_cache(self.device)

    def _validate_resume_report(self):
        if self._pause_request_path().exists():
            raise ResumeRefused("pause.request sentinel is still present; remove it before resuming")
        report_path = self.state / "report.json"
        events_path = self.state / "events.jsonl"
        if not report_path.is_file() or not events_path.is_file():
            raise ResumeRefused("missing report.json or events.jsonl for resume")
        try:
            report = _load_json(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ResumeRefused(f"corrupt report.json: {exc}") from exc
        if not isinstance(report, dict):
            raise ResumeRefused("report.json must be a JSON object")
        if (
            report.get("status") != "paused"
            or report.get("stop_reason") != "operator_pause"
            or type(report.get("faults")) is not int
            or report.get("faults") != 0
            or type(report.get("pause_id")) is not int
            or type(report.get("events_lines")) is not int
        ):
            raise ResumeRefused(
                f"refusing resume for status={report.get('status')!r}, "
                f"stop_reason={report.get('stop_reason')!r}, faults={report.get('faults')!r}"
            )
        if report.get("cap_basis") != CAP_BASIS:
            raise ResumeRefused(f"report cap_basis {report.get('cap_basis')!r} != {CAP_BASIS!r}")
        expected_identity = {
            "exp": self.exp,
            "mode": self.config.mode,
            "git": self.git,
            "config": _serialized_config(self.config),
            "device": str(self.device),
        }
        for key, want in expected_identity.items():
            if report.get(key) != want:
                raise ResumeRefused(f"resume {key} mismatch: report has {report.get(key)!r}, current has {want!r}")
        if not ppo.pinned(self.device):
            raise ResumeRefused("resume requires pinned device")
        if isinstance(self.bundle, Path):
            self.bundle = priors.load_bundle(self.bundle)
        self.schema = encode.schema(self.bundle, hidden=HIDDEN_WIDTH)
        if report.get("bundle_id") != self.bundle.bundle_id or report.get("schema_digest") != self.schema.digest():
            raise ResumeRefused("resume bundle_id or schema_digest differs from paused report")
        return report, events_path

    def _validate_resume_state(self, *, expect_events_sha256=None):
        if not _is_hex64(expect_events_sha256):
            raise ResumeRefused("resume requires a valid 64-hex expect_events_sha256 external anchor")
        try:
            verify_runs_dir_writable(self.runs, require_exists=True)
        except (ValueError, OSError) as exc:
            raise ResumeRefused(str(exc)) from exc
        report, events_path = self._validate_resume_report()
        try:
            raw_events, parsed = _read_events_with_prefixes(events_path)
        except (OSError, ValueError) as exc:
            raise ResumeRefused(f"corrupt events.jsonl: {exc}") from exc
        events_sha256 = hashlib.sha256(raw_events).hexdigest()
        events_lines = len(parsed)
        if report.get("events_sha256") != events_sha256 or report.get("events_lines") != events_lines:
            raise ResumeRefused("events.jsonl digest or line count disagrees with paused report.json")
        if events_sha256 != expect_events_sha256:
            raise ResumeRefused(
                f"events.jsonl sha256 {events_sha256} disagrees with external anchor {expect_events_sha256}"
            )
        events = [ev for _, ev, _ in parsed]
        launch = events[0]
        if (
            launch.get("event") != "launch"
            or launch.get("git") != self.git
            or launch.get("config") != _serialized_config(self.config)
            or launch.get("device") != str(self.device)
            or launch.get("cap_basis") != CAP_BASIS
            or launch.get("exp") != self.exp
        ):
            raise ResumeRefused("launch event disagrees with resume configuration")
        last_ev = events[-1]
        completed_pairs = report.get("completed_pairs")
        completed_evals = report.get("completed_evals")
        if not _is_legal_pause_prefix(self.config, completed_pairs, completed_evals):
            raise ResumeRefused(f"illegal pause boundary ({completed_pairs!r}, {completed_evals!r})")
        next_unit = _next_unit(self.config, completed_pairs, completed_evals)
        if (
            last_ev.get("event") != "paused"
            or last_ev.get("pause_id") != report.get("pause_id")
            or last_ev.get("utc") != report.get("paused_utc")
            or last_ev.get("active_s") != report.get("active_s")
            or last_ev.get("paused_s") != report.get("paused_s")
            or last_ev.get("total_s") != report.get("total_s")
            or last_ev.get("completed_pairs") != completed_pairs
            or last_ev.get("completed_evals") != completed_evals
            or last_ev.get("next_unit") != next_unit
            or report.get("next_unit") != next_unit
        ):
            raise ResumeRefused("final paused event disagrees with report.json")
        now_ts = float(self.wall_clock())
        try:
            paused_ts = _parse_utc(report["paused_utc"])
        except ValueError as exc:
            raise ResumeRefused(str(exc)) from exc
        if now_ts < paused_ts:
            raise ResumeRefused(f"wall clock moved backward ({now_ts} < {paused_ts})")
        pause_duration_s = now_ts - paused_ts
        starts, wholes = self._verified_parents(events)
        state_errors = {arm: [] for arm in (*arms_for(self.config), "unexpected")}
        try:
            events = _verify_history(
                parsed,
                self.state,
                self.config,
                self.exp,
                starts,
                self.runs,
                (completed_pairs, completed_evals),
                state_errors,
            )
        except _DISK_ERRORS as exc:
            raise ResumeRefused(str(exc)) from exc
        self._restore_completed(events, completed_pairs, completed_evals, starts, wholes, state_errors)
        return {
            "report": report,
            "events_sha256": events_sha256,
            "events_lines": events_lines,
            "now_ts": now_ts,
            "pause_duration_s": pause_duration_s,
            "starts": starts,
            "wholes": wholes,
            "completed_pairs": completed_pairs,
            "completed_evals": completed_evals,
            "next_unit": next_unit,
        }

    def _verified_parents(self, events):
        selected_events = [ev for ev in events if ev.get("event") == "selected"]
        if len(selected_events) != 1:
            raise ResumeRefused("missing or duplicate selected event")
        selected = selected_events[0]
        if selected.get("bundle_id") != self.bundle.bundle_id or selected.get("schema_digest") != self.schema.digest():
            raise ResumeRefused("selected event bundle_id or schema_digest mismatch")
        if not self.parent.is_dir():
            raise ResumeRefused(f"missing parent folder {self.parent}")
        try:
            starts, last_parent, skipped = verify_parents_from_disk(self.config, self.parent, expected_git=self.git)
        except (OSError, ValueError, StopTriggered) as exc:
            raise ResumeRefused(f"parent verification failed: {exc}") from exc
        replay = launcher._load_replay()
        wholes = {s: replay.Parent(self.parent / f"{s}.jsonl.gz").whole() for s in starts}
        if not _dicts_strictly_equal(
            selected.get("starts"), {str(k): v for k, v in starts.items()}
        ) or not _dicts_strictly_equal(selected.get("wholes"), {str(k): v for k, v in wholes.items()}):
            raise ResumeRefused("selected starts or wholes disagree with parent records on disk")
        logged_skips = [(ev.get("seed"), ev.get("reason")) for ev in events if ev.get("event") == "parent_skipped"]
        if logged_skips != skipped:
            raise ResumeRefused("parent_skipped events disagree with parent records on disk")
        self.code, self.machine = last_parent["code"], last_parent["machine"]
        return starts, wholes

    def _restore_completed(self, events, completed_pairs, completed_evals, starts, wholes, state_errors):
        all_errors = [msg for msgs in state_errors.values() for msg in msgs]
        if all_errors:
            raise ResumeRefused("; ".join(all_errors))
        self.digests = {ev["name_of_run"]: ev["manifest_sha256"] for ev in events if ev.get("event") == "claimed"}
        self.initial = {ev["pair"]: ev["init_sha256"] for ev in events if ev.get("event") == "training"}
        self.weights = {(ev["pair"], ev["arm"]): ev["file_sha256"] for ev in events if ev.get("event") == "checkpoint"}
        sched = list(schedule(self.config))
        for arm, pair, branch in sched[:completed_evals]:
            name = eval_name(self.exp, arm, pair, branch)
            _, arm_faults = read_arm_from_disk(
                self.runs / name,
                starts,
                self.digests[name],
                self.config.stated,
                arm,
                branch,
                pair=pair,
                wholes=wholes,
                require_reward_version=requires_reward_version(self.config),
            )
            if arm_faults:
                raise ResumeRefused("; ".join(arm_faults))
        if self.cuda_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(self.cuda_memory_fraction, self.device.index)
        for pair in range(completed_pairs):
            if state_hash(self.net(pair)) != self.initial[pair]:
                raise ResumeRefused(f"reconstructed step-0 weights differ for pair {pair}")
        release_cuda_cache(self.device)
        self.learning_first = {
            ev["next_unit"]["pair"]: ev["next_learning_seed"]
            for ev in events
            if ev["event"] == "crash_recovered" and ev["next_learning_seed"] is not None
        }

        for ev in events:
            if ev["event"] == "crash_recovered":
                self._remember_archive(ev)

    def _remember_archive(self, recovery):
        archive = recovery["aborted_run_folder"]
        if recovery["next_learning_seed"] is not None and archive and (self.runs / archive / "manifest.json").is_file():
            self.retry_archives[archive] = (
                launcher.manifest_digest(self.runs / archive),
                recovery["next_learning_seed"],
            )

    def _validate_crash(self, expect_events_sha256):
        """Check the runs directory and plan the archive moves before changing any experiment record."""
        try:
            verify_runs_dir_writable(self.runs, require_exists=True)
            return self._read_crash_state(expect_events_sha256)
        except ResumeRefused:
            raise
        except _DISK_ERRORS as exc:
            raise ResumeRefused(f"invalid crash state: {exc}") from exc

    def _read_crash_state(self, expect_events_sha256):
        if os.path.lexists(self._pause_request_path()):
            raise ResumeRefused("pause.request sentinel is still present")
        try:
            report = _load_json((self.state / "report.json").read_bytes())
        except ValueError as exc:
            raise ResumeRefused(f"corrupt report.json: {exc}") from exc
        identity = {
            "status": "running",
            "stop_reason": None,
            "faults": 0,
            "cap_basis": CAP_BASIS,
            "exp": self.exp,
            "mode": self.config.mode,
            "git": self.git,
            "device": str(self.device),
        }
        if not all(k in report and _strict_field_equal(report[k], v) for k, v in identity.items()):
            raise ResumeRefused("running report identity, status, stop_reason or faults differs")
        raw, parsed = _read_events_with_prefixes(self.state / "events.jsonl")
        if isinstance(expect_events_sha256, str):
            expect_events_sha256 = expect_events_sha256.lower()
        if not raw.endswith(b"\n") or not _is_hex64(expect_events_sha256) or parsed[-1][2] != expect_events_sha256:
            raise ResumeRefused("incomplete events line or events.jsonl disagrees with external anchor")
        if not ppo.pinned(self.device):
            raise ResumeRefused("crash recovery requires pinned device")
        history = _CrashHistory(parsed, self.config, self.exp, self.state, self.runs)
        if history.launch["git"] != self.git or history.launch["device"] != str(self.device):
            raise ResumeRefused("launch git or device differs")
        if (
            not _is_finite_nonneg(report["active_s"])
            or not _is_finite_nonneg(report["paused_s"])
            or report["paused_s"] != history.clock.paused_s
        ):
            raise ResumeRefused("invalid running report elapsed time")
        active = max(float(report["active_s"]), history.clock.active_floor)
        fields = history.recovery_fields(_format_utc(self.wall_clock()), active)
        completed_pairs, completed_evals = history.boundary
        reported = (report["completed_pairs"], report["completed_evals"])
        previous = (completed_pairs, completed_evals - 1) if completed_evals else (completed_pairs - 1, 0)
        if not all(type(n) is int and n >= 0 for n in reported) or reported not in (history.boundary, previous):
            raise ResumeRefused("running report disagrees with durable boundary")
        if isinstance(self.bundle, Path):
            self.bundle = priors.load_bundle(self.bundle)
        self.schema = encode.schema(self.bundle, hidden=HIDDEN_WIDTH)
        records = history.effective[: history.tail_start]
        events = [ev for _, ev, _ in records]
        starts, wholes = self._verified_parents(events)
        folders = history.archived_folders.copy()
        if fields["aborted_run_folder"] is not None:
            folders.add(_unit_run_name(self.exp, fields["next_unit"]))
        errors = {arm: [] for arm in (*arms_for(self.config), "unexpected")}
        _verify_records(
            self.state,
            self.config,
            self.exp,
            starts,
            self.runs,
            history.boundary,
            records,
            errors,
            folders,
            running=True,
            pending_weights=fields["aborted_weight_files"],
        )
        self._restore_completed(events, completed_pairs, completed_evals, starts, wholes, errors)
        if (
            completed_pairs in history.aborted_initial
            and state_hash(self.net(completed_pairs)) != history.aborted_initial[completed_pairs]
        ):
            raise ResumeRefused(f"pair {completed_pairs}: reconstructed aborted step-0 weights differ")
        return fields, starts, wholes, sum(ev["event"] == "resumed" for ev in events)

    def recover_crash(self, *, started=None, expect_events_sha256=None):
        fields, starts, wholes, self.pause_count = self._validate_crash(expect_events_sha256)
        self.started = self.clock() if started is None else started
        self.prior_active_s, self.paused_s = fields["active_s"], fields["paused_s"]
        self._pause_signal = None
        self._pause_logged = False
        completed_pairs, completed_evals = fields["completed_pairs"], fields["completed_evals"]
        if self.prior_active_s >= wall_cap(self.config):
            # Record the terminal cap through the ordinary deadline path before moving or retrying any work.
            return self._execute_from(starts, wholes, completed_pairs=completed_pairs, completed_evals=completed_evals)
        unit = fields["next_unit"]
        if archive := fields["aborted_run_folder"]:
            (self.runs / _unit_run_name(self.exp, unit)).rename(self.runs / archive)
            self._remember_archive(fields)
            _sync_directory(self.runs)
        if fields["aborted_weight_files"]:
            destination = self.state / "aborted" / f"crash-{fields['crash_id']}"
            destination.mkdir(parents=True)
            for filename in fields["aborted_weight_files"]:
                (self.state / "weights" / filename).rename(destination / filename)
            for directory in (destination, self.state / "weights", destination.parent, self.state):
                _sync_directory(directory)
        if fields["next_learning_seed"] is not None:
            self.learning_first[unit["pair"]] = fields["next_learning_seed"]
        self.event("crash_recovered", **fields, cuda_memory_fraction=self.cuda_memory_fraction, durable=True)
        self._write_running_report(completed_pairs, completed_evals, active_s=self.prior_active_s)
        return self._execute_from(starts, wholes, completed_pairs=completed_pairs, completed_evals=completed_evals)

    def _finalize_terminal(self, result):
        active_s = self._active_s()
        if result["status"] == "complete" and active_s >= wall_cap(self.config):
            result.update(status="incomplete", stop_reason="wall_clock_cap", check2_passed=False)
        result.update(
            active_s=active_s,
            paused_s=self.paused_s,
            total_s=active_s + self.paused_s,
            pauses=self.pause_count,
        )
        _write_json_atomic(self.state / "report.json", result)
        self.event(
            "finished",
            status=result["status"],
            stop_reason=result["stop_reason"],
            faults=result["faults"],
            active_s=active_s,
            paused_s=self.paused_s,
            total_s=active_s + self.paused_s,
            pauses=self.pause_count,
            durable=True,
        )
        return result

    def _execute_from(self, starts, wholes, *, completed_pairs, completed_evals):
        result = {
            "status": "incomplete",
            "stop_reason": None,
            "faults": 0,
            "check2_passed": False,
            "device": str(self.device),
            "cap_basis": CAP_BASIS,
            "weights_policy": WEIGHTS_POLICY,
        }
        paused = False
        try:
            with self._install_signal_handlers():
                self.deadline()
                for pair in range(completed_pairs, self.config.pairs):
                    self.train_arm(pair)
                    completed_pairs = pair + 1
                    if self._check_pause_request():
                        paused_report = self._commit_pause(completed_pairs, completed_evals)
                        paused = True
                        return paused_report
                    self._write_running_report(completed_pairs, completed_evals)
                sched = list(schedule(self.config))
                for idx in range(completed_evals, len(sched)):
                    arm, pair, branch = sched[idx]
                    self.evaluate_folder(starts, wholes, arm, pair, branch)
                    completed_evals = idx + 1
                    if self._check_pause_request():
                        paused_report = self._commit_pause(completed_pairs, completed_evals)
                        paused = True
                        return paused_report
                    self._write_running_report(completed_pairs, completed_evals)
                self.deadline()
                judged = judge_from_disk(
                    self.config, self.runs, self.exp, starts, self.digests, wholes=wholes, state_dir=self.state
                )
                self.deadline()
                result.update(
                    judged,
                    status="complete" if not judged["faults"] else "halted",
                    stop_reason="disk_integrity" if judged["faults"] else None,
                )
        except StopTriggered as exc:
            result.update(stop_reason=str(exc), status="incomplete" if str(exc) == "wall_clock_cap" else "halted")
        except Exception as exc:  # noqa: BLE001 - persist every fault at the experiment boundary, without retry
            result.update(stop_reason=type(exc).__name__, detail=str(exc), faults=1, status="halted")
        finally:
            if not paused:
                self._finalize_terminal(result)
            release_cuda_cache(self.device)
        return result

    def run(self, *, started=None):
        self.started = self.clock() if started is None else started
        self.prior_active_s = 0.0
        self.paused_s = 0.0
        self.pause_count = 0
        self._pause_signal = None
        self._pause_logged = False
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / "events.jsonl").touch(exist_ok=False)
        self._write_running_report(0, 0, active_s=0.0)
        result = {
            "status": "incomplete",
            "stop_reason": None,
            "faults": 0,
            "check2_passed": False,
            "device": str(self.device),
            "cap_basis": CAP_BASIS,
            "weights_policy": WEIGHTS_POLICY,
        }
        try:
            with self._install_signal_handlers():
                (self.state / "weights").mkdir()
                self.event(
                    "launch",
                    exp=self.exp,
                    weights_policy=WEIGHTS_POLICY,
                    config=_serialized_config(self.config),
                    git=self.git,
                    device=str(self.device),
                    cuda_memory_fraction=self.cuda_memory_fraction,
                    cap_basis=CAP_BASIS,
                    launch_utc=_format_utc(self.wall_clock()),
                    durable=True,
                )
                self.deadline()
                if not ppo.pinned(self.device):
                    raise ValueError("experiment requires pinned device")
                if self.cuda_memory_fraction is not None:
                    torch.cuda.set_per_process_memory_fraction(self.cuda_memory_fraction, self.device.index)
                if isinstance(self.bundle, Path):
                    self.bundle = priors.load_bundle(self.bundle)
                self.schema = encode.schema(self.bundle, hidden=HIDDEN_WIDTH)
                self.deadline()
                self.runs.mkdir(parents=True, exist_ok=True)
                verify_runs_dir_writable(self.runs, require_exists=True)
                starts, last = record_and_select_parents(
                    self.config,
                    self.parent,
                    self.event,
                    run_census=self.run_census,
                    deadline=self.deadline,
                    expected_git=self.git,
                )
                self.code, self.machine = last["code"], last["machine"]
                replay = launcher._load_replay()
                wholes = {s: replay.Parent(self.parent / f"{s}.jsonl.gz").whole() for s in starts}
                self.event(
                    "selected",
                    starts=starts,
                    wholes=wholes,
                    parent_manifest_sha256=launcher.manifest_digest(self.parent),
                    bundle_id=self.bundle.bundle_id,
                    schema_digest=self.schema.digest(),
                    durable=True,
                )
        except StopTriggered as exc:
            result.update(stop_reason=str(exc), status="incomplete" if str(exc) == "wall_clock_cap" else "halted")
            return self._finalize_terminal(result)
        except Exception as exc:  # noqa: BLE001 - persist every fault at the experiment boundary, without retry
            result.update(stop_reason=type(exc).__name__, detail=str(exc), faults=1, status="halted")
            return self._finalize_terminal(result)
        return self._execute_from(starts, wholes, completed_pairs=0, completed_evals=0)

    def resume(self, *, started=None, expect_events_sha256=None):
        verified = self._validate_resume_state(expect_events_sha256=expect_events_sha256)
        report = verified["report"]
        self.started = self.clock() if started is None else started
        self.prior_active_s = float(report["active_s"])
        self.paused_s = float(report["paused_s"]) + verified["pause_duration_s"]
        self.pause_count = int(report["pause_id"])
        self._pause_signal = None
        self._pause_logged = False
        self.event(
            "resumed",
            pause_id=self.pause_count,
            utc=_format_utc(verified["now_ts"]),
            paused_events_sha256=verified["events_sha256"],
            paused_events_lines=verified["events_lines"],
            pause_duration_s=verified["pause_duration_s"],
            active_s=self.prior_active_s,
            paused_s=self.paused_s,
            total_s=self.prior_active_s + self.paused_s,
            git=self.git,
            device=str(self.device),
            cuda_memory_fraction=self.cuda_memory_fraction,
            next_unit=verified["next_unit"],
            durable=True,
        )
        self._write_running_report(
            verified["completed_pairs"], verified["completed_evals"], active_s=self.prior_active_s
        )
        return self._execute_from(
            verified["starts"],
            verified["wholes"],
            completed_pairs=verified["completed_pairs"],
            completed_evals=verified["completed_evals"],
        )


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def validate_cuda_memory_fraction(device, fraction):
    if fraction is None:
        return None
    if type(fraction) is bool or not isinstance(fraction, (int, float)):
        raise ValueError("cuda_memory_fraction must be a float in (0, 1]")
    value = float(fraction)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("cuda_memory_fraction must be finite and in (0, 1]")
    if torch.device(device).type != "cuda":
        raise ValueError("cuda_memory_fraction requires a CUDA device")
    return value


def release_cuda_cache(device):
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def _reclaim_stale_lock(lock, info, experiment, anchor):
    """Keep competing reclaimers serialized on the original inode through the final identity check."""
    if lock.is_symlink() or not lock.is_file():
        raise ResumeRefused("invalid timing lock file")
    with lock.open("rb") as stale:
        fcntl.flock(stale, fcntl.LOCK_EX | fcntl.LOCK_NB)
        payload = _load_json(stale.read().decode("utf-8"))
        if (
            not isinstance(payload, dict)
            or _pid_alive(payload.get("pid")) is not False
            or any(payload.get(key) != info[key] for key in ("experiment", "mode", "git"))
        ):
            raise ResumeRefused("timing lock is live, invalid, or belongs to another launch")
        experiment._validate_crash(anchor)
        if not os.path.samestat(os.fstat(stale.fileno()), lock.lstat()) or _pid_alive(payload["pid"]) is not False:
            raise ResumeRefused("timing lock changed during crash validation")
        lock.unlink()


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("production", "dry-run", "looking-diagnostic"), required=True)
    parser.add_argument("--confirm-production", action="store_true")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--learning-first", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--readout", choices=VALID_READOUTS)
    parser.add_argument("--two-stage", action="store_true", default=None)
    parser.add_argument("--whole-fight-gae", action="store_true", default=None)
    parser.add_argument("--wave-fights", type=int)
    parser.add_argument("--separate-va-clip", action="store_true", default=None)
    parser.add_argument("--entropy-pk-detached", action="store_true", default=None)
    parser.add_argument("--micro-chunk", type=int)
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true")
    restart.add_argument("--recover-crash", action="store_true")
    parser.add_argument("--expect-events-sha256")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--container")
    parser.add_argument("--docker-context")
    parser.add_argument("--machine")
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args(argv)
    production = args.mode == "production"
    looking_diagnostic = args.mode == "looking-diagnostic"
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    if production and (not args.confirm_production or dirty):
        parser.error("production requires --confirm-production and a clean committed checkout")
    _reject_disallowed_diag_flags(parser, args)
    if looking_diagnostic and dirty:
        parser.error("looking-diagnostic requires a clean committed checkout")
    if args.recover_crash and args.expect_events_sha256 is not None:
        args.expect_events_sha256 = args.expect_events_sha256.lower()
    if args.resume or args.recover_crash:
        if not _is_hex64(args.expect_events_sha256):
            parser.error("--resume or --recover-crash requires --expect-events-sha256 <64-hex>")
    elif args.expect_events_sha256 is not None:
        parser.error("--expect-events-sha256 is valid only with --resume or --recover-crash")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() + (
        "-dirty" if dirty else ""
    )
    runs_dir = ROOT / "env/runs"
    try:
        device = resolve_device(args.device)
        cuda_memory_fraction = validate_cuda_memory_fraction(device, args.cuda_memory_fraction)
        diag_overrides = {
            attr: getattr(args, attr) for _, attr in _LOOKING_DIAGNOSTIC_ONLY_FLAGS if getattr(args, attr) is not None
        }
        stack_overrides = {key: getattr(args, key) for key in FIVE_PART_DEFAULTS if getattr(args, key) is not None}
        if production:
            if stack_overrides:
                raise ValueError("production design is fixed")
            config = Check2Config.production()
        elif looking_diagnostic:
            config = Check2Config.looking_diagnostic(**diag_overrides, **stack_overrides)
        else:
            config = Check2Config.dry_run(**stack_overrides)
    except ValueError as exc:
        parser.error(str(exc))
    ppo.pin()
    if not ppo.pinned(device):
        parser.error(f"device {device} is not pinned (on CUDA, launch with CUBLAS_WORKSPACE_CONFIG=:4096:8)")
    container = (
        args.container
        or os.environ.get("FTL_CONTAINER")
        or ("ftl-" + ROOT.name if ROOT.parent.name == "lanes" else "ftldev")
    )
    context = default_docker_context(args.docker_context)
    machine = args.machine or machine_name()
    try:
        verify_container_mount(container, context=context, env_dir=ROOT / "env")
        verify_runs_dir_writable(runs_dir)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    lock = Path(
        args.lock
        or (
            Path("~/ftl-remote/timing.lock")
            if (production or looking_diagnostic)
            else args.state_dir.with_suffix(".lock")
        )
    ).expanduser()
    if lock.exists() and not args.recover_crash:
        parser.error(_describe_existing_lock(lock, args.state_dir))
    lock_info = {
        "experiment": args.experiment,
        "mode": args.mode,
        "git": git,
        "device": str(device),
        "container": container,
        "resume": args.resume,
        "recover_crash": args.recover_crash,
        "cuda_memory_fraction": cuda_memory_fraction,
    }
    experiment = Experiment(
        config,
        args.experiment,
        args.state_dir,
        runs_dir,
        args.bundle,
        git=git,
        device=device,
        cuda_memory_fraction=cuda_memory_fraction,
        env_mount=ROOT / "env",
        run_census=lambda cfg, folder: census(
            cfg, folder, container=container, context=context, git=git, machine=machine
        ),
        python_cmd=bridge.docker_command(container, context=context),
    )
    with ExitStack() as stack:
        try:
            if args.recover_crash and os.path.lexists(lock):
                _reclaim_stale_lock(lock, lock_info, experiment, args.expect_events_sha256)
            stack.enter_context(TimingLock(lock, info=lock_info))
        except FileExistsError:
            parser.error(_describe_existing_lock(lock, args.state_dir))
        except (OSError, ValueError, OverflowError) as exc:
            parser.error(str(exc))
        try:
            if args.recover_crash:
                # Another owner could have acquired and released the lock after stale unlink.
                # Only the evidence checked under our exclusive lock authorizes archive moves.
                result = experiment.recover_crash(started=started, expect_events_sha256=args.expect_events_sha256)
            elif args.resume:
                result = experiment.resume(started=started, expect_events_sha256=args.expect_events_sha256)
            else:
                result = experiment.run(started=started)
        except ResumeRefused as exc:
            parser.error(str(exc))
    if result["status"] == "complete":
        return 0
    if result["status"] == "paused":
        return PAUSE_EXIT_CODE
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
