"""Keep one frozen policy across decision-bounded waves until all scheduled episodes end.

Frames spill to a temporary file. GAE crosses wave boundaries and the optimizer
receives every selected row once in the batch, including the first decision.
"""

import math
import pickle
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import pairwise
from tempfile import TemporaryFile

import torch
from ftlenv import advance, frame, operations  # noqa: F401 - register request declarations
from ftlenv.game import result_name

from learn import check2, ppo
from learn.fullgame_score import require_play_summary
from learn.fullgame_value import (
    CLEAR_DEFEAT_CAP,
    COMBAT_SHORT_ADVANCE_ACTS,
    COMBAT_SHORT_ADVANCE_CAP_STEPS,
    COMBAT_SHORT_ADVANCE_FREE,
    COMBAT_SHORT_ADVANCE_STEP,
    EQUIP_DEFEAT_CAP,
    EQUIP_FUEL_DEFEAT_CAP,
    HEALTH_BAR_MAX,
    IMMUTABLE_START_VALUE,
    MACRO_CRITIC_SEG_CAP,
    MACRO_ECON_SCALE,
    MACRO_PACED_ECON_SCALE,
    MACRO_PACED_SECTOR_BONUS,
    MACRO_PACED_SURVIVAL_WEIGHT,
    MACRO_SECTOR_BONUS,
    MACRO_SPIN_CAP,
    MACRO_SPIN_STEP_PENALTY,
    MACRO_SPIN_THRESHOLD,
    MACRO_SURVIVAL_WEIGHT,
    MACRO_TIMEOUT_PENALTY_SCRAP,
    MACRO_TRUE_PROGRESS_ACTS,
    MACRO_VICTORY_BONUS_SCRAP,
    O2_STEP_WEIGHT,
    PACED_TACTICAL_PROGRESS_ACTS,
    PACED_TACTICAL_SECTOR_BONUS,
    START_EQUIP_FUEL,
    START_FUEL,
    START_VALUE,
    SURVIVAL_ECONOMY_PROGRESS_ACTS,
    TACTICAL_PROGRESS_ACTS,
    TACTICAL_READINESS_ACTS,
    TACTICAL_SECTOR_BONUS,
    TACTICAL_SPIN_HARD_CAP,
    TIMEOUT_PENALTY_SCRAP,
    clear_terminal_reward,
    equip_fuel_repair_terminal_reward,
    equip_fuel_terminal_reward,
    equip_terminal_reward,
    jumped_away_survival_bout_reward,
    natural,
    pos_int,
    validate_bout_record,
    validate_bouts,
    validate_crew_hp_pair,
    validate_macro_segment_record,
    validate_macro_segments,
    validate_survival_bout_o2,
    validate_survival_bout_record,
    validate_survival_bouts,
)
from learn.layout import KNOWN, pack_frame
from learn.model import PackedHidden, PackedSeen, hide, see
from learn.repair import OXYGEN, is_frame_unready

STAGES = (
    "worker_game_step",
    "host_encode",
    "gpu_inference",
    "ppo_update",
    "trajectory_write_compress",
    "worker_tail_wait",
)


# Starting crew (3 humans at 45 scrap) and hull (30 at 2). In actor units this is 195/2000.
ACTOR_BASELINE_SCRAP = 195
ENDS_PAUSE_ACTS = frozenset(
    kind for kind, operation in frame.OPERATIONS.items() if getattr(operation, "ends_pause", False)
)


def fixed_actor_baseline(zero, scrap, *, elapsed_actor=False, clear_settlement=False):
    if type(clear_settlement) is not bool:
        raise ValueError("clear settlement requires a boolean")
    if clear_settlement:
        if zero is not False or scrap is not None or elapsed_actor is not False:
            raise ValueError("clear settlement cannot be combined with another actor baseline or elapsed actor")
        return 0.0
    if type(elapsed_actor) is not bool or (elapsed_actor and scrap is None):
        raise ValueError("elapsed actor requires a boolean and a fixed actor baseline of 195")
    if scrap is None:
        if type(zero) is not bool:
            raise ValueError("zero baseline requires a boolean")
        return 0.0 if zero else None
    if type(zero) is not bool or zero or type(scrap) is not int or scrap != ACTOR_BASELINE_SCRAP:
        raise ValueError("actor baseline scrap must be 195 and cannot be combined with a zero baseline")
    return scrap / 2000


def two_chain(
    rewards, estimates, combat, frames, macro_commit, *, bootstrap=0.0, elapsed_actor=False, clear_clock=False
):
    """One episode (or prefix with explicit bootstrap), gamma=1, lambda=.95.

    Combat uses the chronological trace; macros decay only on committed steps,
    folding every intervening reward. The collector passes whole episodes.
    The optional actor clock discounts a timed transition's entire residual
    and continuation once per 120 simulated frames. The macro clock counts
    only macro time, even when the folded reward includes combat. With
    clear_clock, combat steps decay by simulated time while noncombat steps
    decay both traces only on committed steps.
    """
    if type(elapsed_actor) is not bool or type(clear_clock) is not bool or (elapsed_actor and clear_clock):
        raise ValueError("invalid actor clock")
    if not rewards or len({len(rewards), len(estimates), len(combat), len(frames), len(macro_commit)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    for fighting, elapsed, commit in zip(combat, frames, macro_commit, strict=True):
        if type(fighting) is not bool or type(commit) is not bool or type(elapsed) is not int or elapsed < 0:
            raise ValueError("invalid decision metadata")
        if (fighting and commit) or (not clear_clock and not fighting and elapsed and not commit):
            raise ValueError("inconsistent macro commit")
    if not math.isfinite(bootstrap) or not all(map(math.isfinite, (*rewards, *estimates))):
        raise ValueError("nonfinite full-game trajectory")
    chronological = macro = folded = 0.0
    ahead = next_macro = bootstrap
    gains = [0.0] * len(rewards)
    for t in reversed(range(len(rewards))):
        value = estimates[t]
        if clear_clock:
            folded += rewards[t]
            if combat[t]:
                if frames[t] > 0:
                    decay = 0.95 ** (frames[t] / 120)
                    chronological = decay * (rewards[t] + ahead - value + chronological)
                else:
                    chronological = rewards[t] + ahead - value + chronological
                gains[t] = chronological
            else:
                step_decay = 0.95 if macro_commit[t] else 1.0
                chronological = rewards[t] + ahead - value + step_decay * chronological
                macro = folded + next_macro - value + step_decay * macro
                next_macro, folded = value, 0.0
                gains[t] = macro
            ahead = value
            continue
        timed = elapsed_actor and frames[t] > 0
        if timed:
            decay = 0.95 ** (frames[t] / 120)
            chronological = decay * (rewards[t] + ahead - value + chronological)
        else:
            chronological = rewards[t] + ahead - value + (0.95 if frames[t] else 1.0) * chronological
        folded += rewards[t]
        if combat[t]:
            gains[t] = chronological
        else:
            if timed:
                macro = decay * (folded + next_macro - value + macro)
            else:
                macro = folded + next_macro - value + (0.95 if macro_commit[t] else 1.0) * macro
            next_macro, folded = value, 0.0
            gains[t] = macro
        ahead = value
    return gains, [g + v for g, v in zip(gains, estimates, strict=True)]


def equip_step_rewards(equipment, terminal_equipment, outcome):
    """Per-step equipment changes in 1/2000 units, settled at run end under Equipment+Clear rules."""
    if not equipment:
        raise ValueError("empty equipment trajectory")
    values = [natural(v) for v in equipment]
    term_equip = natural(terminal_equipment)
    if values[0] != IMMUTABLE_START_VALUE or values[-1] != term_equip:
        raise ValueError("equipment trajectory does not match Hard Kestrel A start or terminal equipment")
    step_rewards = [(values[t + 1] - values[t]) / 2000 for t in range(len(values) - 1)]
    step_rewards.append(equip_terminal_reward(term_equip, outcome=outcome))
    if outcome == "victory":
        settled = 2000
    elif outcome == "defeat":
        settled = min(term_equip, EQUIP_DEFEAT_CAP) - IMMUTABLE_START_VALUE
    else:
        settled = min(IMMUTABLE_START_VALUE, term_equip) - TIMEOUT_PENALTY_SCRAP - IMMUTABLE_START_VALUE
    if (
        IMMUTABLE_START_VALUE + sum(round(r * 2000) for r in step_rewards[:-1]) != term_equip
        or any(abs(r * 2000 - round(r * 2000)) > 1e-9 for r in step_rewards)
        or sum(round(r * 2000) for r in step_rewards) != settled
    ):
        raise ValueError("bout-settlement equipment rewards do not settle to the outcome")
    return step_rewards


def bout_chains(bouts, equip_rewards, estimates, state_combat, state_strategic_commit):
    """State-routed per-bout Check-2 combat chain (gamma=1, lam=1) and Equipment+Clear macro chain (lam=0.95)."""
    if (
        not equip_rewards
        or len({len(equip_rewards), len(estimates), len(state_combat), len(state_strategic_commit)}) != 1
    ):
        raise ValueError("inconsistent full-game trajectory")
    for fighting, commit in zip(state_combat, state_strategic_commit, strict=True):
        if type(fighting) is not bool or type(commit) is not bool:
            raise ValueError("invalid decision metadata")
        if fighting and commit:
            raise ValueError("inconsistent state strategic commit")
    if not all(map(math.isfinite, (*equip_rewards, *estimates))):
        raise ValueError("nonfinite full-game trajectory")
    if not isinstance(bouts, (list, tuple)):
        raise ValueError("invalid bouts sequence")
    total = len(equip_rewards)
    gains = [0.0] * total
    targets = [0.0] * total
    prev_end = -1
    covered = 0
    for bout in bouts:
        if isinstance(bout, dict) and set(bout) == {"start", "end", "c2_reward"}:
            start, end, reward = bout["start"], bout["end"], bout["c2_reward"]
            if (
                type(start) is not int
                or type(end) is not int
                or start < 0
                or end < start
                or type(reward) not in (int, float)
                or type(reward) is bool
                or not math.isfinite(reward)
                or not -1.0 <= reward <= 1.0
                or (reward == 0 and math.copysign(1.0, reward) < 0)
            ):
                raise ValueError("invalid minimal bout record")
        else:
            validate_bout_record(bout)
            start, end, reward = bout["start"], bout["end"], bout["c2_reward"]
        if start <= prev_end or end >= total:
            raise ValueError("bouts must be strictly ordered, disjoint and in range")
        if not all(state_combat[start : end + 1]):
            raise ValueError("bout contains a non-combat state")
        r_c = 0.0 if reward == 0 else float(reward)
        for k in range(start, end + 1):
            gains[k] = r_c - estimates[k]
            targets[k] = r_c
        covered += end - start + 1
        prev_end = end
    if covered != sum(state_combat):
        raise ValueError("state_combat decisions are not covered by bouts")
    folded = carried = next_macro = 0.0
    for t in reversed(range(total)):
        folded += equip_rewards[t]
        if not state_combat[t]:
            step_decay = 0.95 if state_strategic_commit[t] else 1.0
            value = estimates[t]
            carried = (folded + next_macro - value) + step_decay * carried
            gains[t] = carried
            targets[t] = carried + value
            next_macro, folded = value, 0.0
    return gains, targets


def equip_fuel_step_rewards(equip_fuel, terminal_equip_fuel, outcome, *, bad_death):
    """Per-step Equip+3*Fuel changes in 1/2000 units, settled at run end under survival-settlement rules."""
    if not equip_fuel:
        raise ValueError("empty equip+fuel trajectory")
    if type(bad_death) is not bool:
        raise ValueError("bad_death requires a boolean")
    values = [natural(v) for v in equip_fuel]
    term_ef = natural(terminal_equip_fuel)
    if values[0] != START_EQUIP_FUEL or values[-1] != term_ef:
        raise ValueError("equip+fuel trajectory does not match Hard Kestrel A start or terminal equip+fuel")
    step_rewards = [(values[t + 1] - values[t]) / 2000 for t in range(len(values) - 1)]
    step_rewards.append(equip_fuel_terminal_reward(term_ef, outcome=outcome, bad_death=bad_death))
    if outcome == "victory":
        settled = 2000
    elif outcome == "defeat" and not bad_death:
        settled = min(term_ef, EQUIP_FUEL_DEFEAT_CAP) - TIMEOUT_PENALTY_SCRAP - START_EQUIP_FUEL
    else:
        settled = min(START_EQUIP_FUEL, term_ef) - TIMEOUT_PENALTY_SCRAP - START_EQUIP_FUEL
    if (
        START_EQUIP_FUEL + sum(round(r * 2000) for r in step_rewards[:-1]) != term_ef
        or any(abs(r * 2000 - round(r * 2000)) > 1e-9 for r in step_rewards)
        or sum(round(r * 2000) for r in step_rewards) != settled
    ):
        raise ValueError("survival-settlement equip+fuel rewards do not settle to the outcome")
    return step_rewards


def equip_fuel_repair_step_rewards(ef_rc, *, terminal_ef_rc, terminal_ef, outcome, scale=MACRO_ECON_SCALE):
    """Per-step Equip+3*Fuel+repair_credit changes in 1/scale units, settled at run end."""
    pos_int(scale)
    if not ef_rc:
        raise ValueError("empty equip+fuel+repair trajectory")
    values = [natural(v) for v in ef_rc]
    term_rc = natural(terminal_ef_rc)
    term_base = natural(terminal_ef)
    if term_base > term_rc:
        raise ValueError("terminal equip+fuel exceeds terminal equip+fuel+repair")
    if values[0] != START_EQUIP_FUEL or values[-1] != term_rc:
        raise ValueError(
            "equip+fuel+repair trajectory does not match Hard Kestrel A start or terminal equip+fuel+repair"
        )
    step_rewards = [(values[t + 1] - values[t]) / scale for t in range(len(values) - 1)]
    step_rewards.append(equip_fuel_repair_terminal_reward(term_rc, term_ef=term_base, outcome=outcome, scale=scale))
    if outcome == "victory":
        settled = max(term_rc, EQUIP_FUEL_DEFEAT_CAP) + MACRO_VICTORY_BONUS_SCRAP - START_EQUIP_FUEL
    elif outcome == "defeat":
        settled = min(term_rc, EQUIP_FUEL_DEFEAT_CAP) - START_EQUIP_FUEL
    else:
        settled = min(START_EQUIP_FUEL, term_base) - MACRO_TIMEOUT_PENALTY_SCRAP - START_EQUIP_FUEL
    if (
        START_EQUIP_FUEL + sum(round(r * scale) for r in step_rewards[:-1]) != term_rc
        or any(abs(r * scale - round(r * scale)) > 1e-9 for r in step_rewards)
        or sum(round(r * scale) for r in step_rewards) != settled
    ):
        raise ValueError("macro-prog equip+fuel+repair rewards do not settle to the outcome")
    return step_rewards


def _minimal_span_reward(record, *, low, high, label):
    start, end, reward = record["start"], record["end"], record["survival_reward"]
    if (
        type(start) is not int
        or type(end) is not int
        or start < 0
        or end < start
        or type(reward) not in (int, float)
        or type(reward) is bool
        or not math.isfinite(reward)
        or not low <= reward <= high
        or (reward == 0 and math.copysign(1.0, reward) < 0)
    ):
        raise ValueError(f"invalid minimal {label} record")
    return start, end, 0.0 if reward == 0 else float(reward)


def survival_chains(survival_bouts, macro_segments, ef_rewards, estimates, state_combat):
    """Exact MC survival chains (lam=1): C3b combat bouts and M5d segment-local survival + Equip+3*Fuel macro."""
    if not ef_rewards or len({len(ef_rewards), len(estimates), len(state_combat)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in state_combat):
        raise ValueError("invalid decision metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    if not isinstance(survival_bouts, (list, tuple)) or not isinstance(macro_segments, (list, tuple)):
        raise ValueError("invalid survival bouts or macro segments sequence")
    total = len(ef_rewards)
    gains = [0.0] * total
    targets = [0.0] * total
    prev_end = -1
    covered = 0
    for bout in survival_bouts:
        if isinstance(bout, dict) and set(bout) == {"start", "end", "survival_reward"}:
            start, end, r_c = _minimal_span_reward(bout, low=-1.0, high=1.0, label="survival bout")
        else:
            validate_survival_bout_record(bout)
            start, end = bout["start"], bout["end"]
            r_c = 0.0 if bout["survival_reward"] == 0 else float(bout["survival_reward"])
        if start <= prev_end or end >= total:
            raise ValueError("survival bouts must be strictly ordered, disjoint and in range")
        if not all(state_combat[start : end + 1]):
            raise ValueError("survival bout contains a non-combat state")
        for k in range(start, end + 1):
            gains[k] = r_c - estimates[k]
            targets[k] = r_c
        covered += end - start + 1
        prev_end = end
    if covered != sum(state_combat):
        raise ValueError("state_combat decisions are not covered by survival bouts")
    all_full_segments = bool(macro_segments) and all(
        isinstance(seg, dict) and set(seg) != {"start", "end", "survival_reward"} for seg in macro_segments
    )
    if all_full_segments:
        validate_macro_segments(macro_segments, state_combat)
    seg_surv = [0.0] * total
    prev_end = -1
    covered_macro = 0
    for seg in macro_segments:
        if isinstance(seg, dict) and set(seg) == {"start", "end", "survival_reward"}:
            start, end, r_surv = _minimal_span_reward(seg, low=-1.0, high=0.0, label="macro segment")
        else:
            validate_macro_segment_record(seg)
            start, end = seg["start"], seg["end"]
            r_surv = 0.0 if seg["survival_reward"] == 0 else float(seg["survival_reward"])
        if start <= prev_end or end >= total:
            raise ValueError("macro segments must be strictly ordered, disjoint and in range")
        if any(state_combat[start : end + 1]):
            raise ValueError("macro segment contains a combat state")
        for k in range(start, end + 1):
            seg_surv[k] = r_surv
        covered_macro += end - start + 1
        prev_end = end
    if covered_macro != sum(not flag for flag in state_combat):
        raise ValueError("non-combat decisions are not covered by macro segments")
    suffix_ef = 0.0
    for t in reversed(range(total)):
        suffix_ef += ef_rewards[t]
        if not state_combat[t]:
            target = seg_surv[t] + suffix_ef
            targets[t] = target
            gains[t] = target - estimates[t]
    return gains, targets


def pause_zero_weights(frames, state_combat):
    """Inverse-run-length weights (PauseInv_zero) for contiguous zero-frame runs at constant state_combat."""
    if not frames or len(frames) != len(state_combat):
        raise ValueError("inconsistent pause_zero_weights trajectory")
    for elapsed, fighting in zip(frames, state_combat, strict=True):
        if type(elapsed) is not int or elapsed < 0 or type(fighting) is not bool:
            raise ValueError("invalid decision metadata for pause_zero_weights")
    total = len(frames)
    weights = [1.0] * total
    i = 0
    while i < total:
        if frames[i] > 0:
            i += 1
            continue
        combat_flag = state_combat[i]
        j = i + 1
        while j < total and frames[j] == 0 and state_combat[j] == combat_flag:
            j += 1
        run_weight = 1.0 / (j - i)
        for k in range(i, j):
            weights[k] = run_weight
        i = j
    return weights


def combat_only_pause_zero_weights(frames, state_combat):
    """Inverse-run-length weights (PauseInv_zero) on combat zero-frame runs only; macro steps keep 1.0."""
    if not frames or len(frames) != len(state_combat):
        raise ValueError("inconsistent combat_only_pause_zero_weights trajectory")
    for elapsed, fighting in zip(frames, state_combat, strict=True):
        if type(elapsed) is not int or elapsed < 0 or type(fighting) is not bool:
            raise ValueError("invalid decision metadata for combat_only_pause_zero_weights")
    total = len(frames)
    weights = [1.0] * total
    i = 0
    while i < total:
        if frames[i] > 0 or not state_combat[i]:
            i += 1
            continue
        j = i + 1
        while j < total and frames[j] == 0 and state_combat[j]:
            j += 1
        run_weight = 1.0 / (j - i)
        for k in range(i, j):
            weights[k] = run_weight
        i = j
    return weights


def macro_seg_inv_weights(frames, state_combat, macro_segments):
    """Combat PauseInv_zero weights + per-segment capped macro critic weights min(1.0, MACRO_CRITIC_SEG_CAP / L)."""
    weights = combat_only_pause_zero_weights(frames, state_combat)
    validate_macro_segments(macro_segments, state_combat)
    for seg in macro_segments:
        start, end = seg["start"], seg["end"]
        seg_len = end - start + 1
        seg_weight = min(1.0, MACRO_CRITIC_SEG_CAP / seg_len)
        for k in range(start, end + 1):
            weights[k] = seg_weight
    return weights


def _c3c_base_targets(survival_bouts, survival_bout_o2, macro_segments, ef_rewards, state_combat):
    validate_survival_bouts(survival_bouts, state_combat)
    validate_survival_bout_o2(survival_bout_o2, survival_bouts)
    validate_macro_segments(macro_segments, state_combat)
    total = len(ef_rewards)
    base_target = [0.0] * total
    macro_by_start = {seg["start"]: seg for seg in macro_segments}
    bout_starts = set()
    for bout, o2_info in zip(survival_bouts, survival_bout_o2, strict=True):
        bout_starts.add(bout["start"])
        reward = 0.0 if bout["survival_reward"] == 0 else float(bout["survival_reward"])
        if bout["outcome"] == "won":
            o2_pen = 0.25 * max(0.0, (80.0 - o2_info["end_ship_o2"]) / 80.0) + (0.15 if o2_info["end_o2_down"] else 0.0)
            reward = max(-1.0, min(1.0, reward - o2_pen))
            next_seg = macro_by_start.get(bout["end"] + 1)
            if next_seg is not None:
                reward = max(-1.0, min(1.0, reward + 0.5 * float(next_seg["survival_reward"])))
            if reward == 0.0:
                reward = 0.0
        for k in range(bout["start"], bout["end"] + 1):
            base_target[k] = reward
    seg_surv = [0.0] * total
    for seg in macro_segments:
        r_surv = 0.0 if seg["survival_reward"] == 0 else float(seg["survival_reward"])
        for k in range(seg["start"], seg["end"] + 1):
            seg_surv[k] = r_surv
    suffix_ef = 0.0
    for t in reversed(range(total)):
        suffix_ef += ef_rewards[t]
        if not state_combat[t]:
            base_target[t] = seg_surv[t] + suffix_ef
    return base_target, bout_starts


def paced_survival_chains(
    survival_bouts, survival_bout_o2, macro_segments, ef_rewards, estimates, state_combat, frames, accepted
):
    """C3c bout-end O2 + 0.5 post-bout folding, M5d+Equip+3*Fuel macro, immediate refusal & excess pause penalties."""
    if not ef_rewards or len({len(ef_rewards), len(estimates), len(state_combat), len(frames), len(accepted)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *accepted)):
        raise ValueError("invalid decision metadata")
    if any(type(elapsed) is not int or elapsed < 0 for elapsed in frames):
        raise ValueError("invalid frame metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    base_target, bout_starts = _c3c_base_targets(
        survival_bouts, survival_bout_o2, macro_segments, ef_rewards, state_combat
    )
    total = len(ef_rewards)
    gains = [0.0] * total
    targets = [0.0] * total
    combat_zero_streak = 0
    for t in range(total):
        if not state_combat[t]:
            combat_zero_streak = 0
            exc_pen = 0.0
        else:
            if t in bout_starts:
                combat_zero_streak = 0
            if frames[t] == 0:
                combat_zero_streak += 1
                exc_pen = -0.005 * min(10, combat_zero_streak - 2) if combat_zero_streak > 2 else 0.0
            else:
                combat_zero_streak = 0
                exc_pen = 0.0
        ref_pen = -0.20 if not accepted[t] else 0.0
        target = base_target[t] + exc_pen + ref_pen
        targets[t] = target
        gains[t] = target - estimates[t]
    return gains, targets


def _apply_combat_pause_streak(base_target, bout_starts, estimates, state_combat, ends_pause):
    total = len(base_target)
    gains = [0.0] * total
    targets = [0.0] * total
    combat_pause_streak = 0
    for t in range(total):
        if not state_combat[t]:
            combat_pause_streak = 0
            exc_pen = 0.0
        else:
            if t in bout_starts:
                combat_pause_streak = 0
            if ends_pause[t]:
                combat_pause_streak = 0
                exc_pen = 0.0
            else:
                combat_pause_streak += 1
                exc_pen = -0.02 * min(15, combat_pause_streak - 3) if combat_pause_streak > 3 else 0.0
        target = base_target[t] + exc_pen
        targets[t] = target
        gains[t] = target - estimates[t]
    return gains, targets


def critic_paced_survival_chains(
    survival_bouts, survival_bout_o2, macro_segments, ef_rewards, estimates, state_combat, ends_pause
):
    """C3c bout-end O2 + 0.5 post-bout folding, M5d+Equip+3*Fuel macro, bounded combat excess pause-streak penalty."""
    if not isinstance(state_combat, (list, tuple)) or not isinstance(ends_pause, (list, tuple)):
        raise ValueError("invalid decision metadata")
    if not ef_rewards or len({len(ef_rewards), len(estimates), len(state_combat), len(ends_pause)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *ends_pause)):
        raise ValueError("invalid decision metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    base_target, bout_starts = _c3c_base_targets(
        survival_bouts, survival_bout_o2, macro_segments, ef_rewards, state_combat
    )
    return _apply_combat_pause_streak(base_target, bout_starts, estimates, state_combat, ends_pause)


def macro_prog_survival_chains(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    ends_pause,
):
    """C3c combat + bounded combat pause streak; macro = 0.5*seg_surv + suffix_ef_rc + 0.35*(max_sector - sector)."""
    if not isinstance(state_combat, (list, tuple)) or not isinstance(ends_pause, (list, tuple)):
        raise ValueError("invalid decision metadata")
    if not ef_rc_rewards or len({len(ef_rc_rewards), len(estimates), len(state_combat), len(ends_pause)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *ends_pause)):
        raise ValueError("invalid decision metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rc_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    if type(max_sector) is not int or not 1 <= max_sector <= 8:
        raise ValueError(f"invalid max_sector: {max_sector!r}")
    base_target, bout_starts = _c3c_base_targets(
        survival_bouts, survival_bout_o2, macro_segments, ef_rc_rewards, state_combat
    )
    if max_sector < max((seg["sector"] for seg in macro_segments), default=1):
        raise ValueError("max_sector below macro segment sector")
    total = len(ef_rc_rewards)
    seg_surv = [0.0] * total
    seg_sector = [0] * total
    for seg in macro_segments:
        r_surv = 0.0 if seg["survival_reward"] == 0 else float(seg["survival_reward"])
        sec = seg["sector"]
        for k in range(seg["start"], seg["end"] + 1):
            seg_surv[k] = r_surv
            seg_sector[k] = sec
    suffix_ef_rc = 0.0
    for t in reversed(range(total)):
        suffix_ef_rc += ef_rc_rewards[t]
        if not state_combat[t]:
            base_target[t] = (
                MACRO_SURVIVAL_WEIGHT * seg_surv[t] + suffix_ef_rc + MACRO_SECTOR_BONUS * (max_sector - seg_sector[t])
            )
    return _apply_combat_pause_streak(base_target, bout_starts, estimates, state_combat, ends_pause)


_VISIT_BOUNDARY_ACTS = frozenset({"jump", "next_sector", "wait"})


def _score_beacon_visit(act_names, v_start, v_end, penalties):
    np_cnt = 0
    r_spin = [0.0] * (v_end - v_start + 1)
    for idx, u in enumerate(range(v_start, v_end + 1)):
        if act_names[u] not in MACRO_TRUE_PROGRESS_ACTS:
            np_cnt += 1
            if np_cnt > MACRO_SPIN_THRESHOLD:
                r_spin[idx] = MACRO_SPIN_STEP_PENALTY
    suffix = 0.0
    for idx in range(len(r_spin) - 1, -1, -1):
        suffix += r_spin[idx]
        penalties[v_start + idx] = -min(MACRO_SPIN_CAP, suffix) if suffix > 0.0 else 0.0


def macro_beacon_spin_penalties(macro_segments, state_combat, act_names, accepted) -> list[float]:
    """Per-beacon-visit bounded backward suffix spin penalty on non-combat steps; combat steps get 0.0."""
    if (
        not isinstance(state_combat, (list, tuple))
        or not isinstance(act_names, (list, tuple))
        or not isinstance(accepted, (list, tuple))
    ):
        raise ValueError("invalid decision metadata for macro_beacon_spin_penalties")
    if not state_combat or len({len(state_combat), len(act_names), len(accepted)}) != 1:
        raise ValueError("inconsistent macro_beacon_spin_penalties trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *accepted)):
        raise ValueError("state_combat and accepted require booleans")
    if any(type(name) is not str or not name for name in act_names):
        raise ValueError("act_names requires non-empty strings")
    validate_macro_segments(macro_segments, state_combat)
    total = len(state_combat)
    seg_sector = [0] * total
    for seg in macro_segments:
        sec = seg["sector"]
        for k in range(seg["start"], seg["end"] + 1):
            seg_sector[k] = sec
    penalties = [0.0] * total
    visit_start = None
    for t in range(total):
        if state_combat[t]:
            if visit_start is not None:
                _score_beacon_visit(act_names, visit_start, t - 1, penalties)
                visit_start = None
            continue
        starts_new = (
            t == 0
            or state_combat[t - 1]
            or seg_sector[t] > seg_sector[t - 1]
            or (accepted[t - 1] and act_names[t - 1] in _VISIT_BOUNDARY_ACTS)
        )
        if starts_new:
            if visit_start is not None:
                _score_beacon_visit(act_names, visit_start, t - 1, penalties)
            visit_start = t
    if visit_start is not None:
        _score_beacon_visit(act_names, visit_start, total - 1, penalties)
    return penalties


def macro_paced_survival_chains(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    ends_pause,
    act_names,
    accepted,
):
    """C3c combat + combat pause streak; macro = 0.5*seg_surv + suffix_ef_rc + 0.20*(max_sector - sector) + spin."""
    if (
        not isinstance(state_combat, (list, tuple))
        or not isinstance(ends_pause, (list, tuple))
        or not isinstance(act_names, (list, tuple))
        or not isinstance(accepted, (list, tuple))
    ):
        raise ValueError("invalid decision metadata")
    if (
        not ef_rc_rewards
        or len({len(ef_rc_rewards), len(estimates), len(state_combat), len(ends_pause), len(act_names), len(accepted)})
        != 1
    ):
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *ends_pause, *accepted)):
        raise ValueError("invalid decision metadata")
    if any(type(name) is not str or not name for name in act_names):
        raise ValueError("invalid act_names metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rc_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    if type(max_sector) is not int or not 1 <= max_sector <= 8:
        raise ValueError(f"invalid max_sector: {max_sector!r}")
    base_target, bout_starts = _c3c_base_targets(
        survival_bouts, survival_bout_o2, macro_segments, ef_rc_rewards, state_combat
    )
    if max_sector < max((seg["sector"] for seg in macro_segments), default=1):
        raise ValueError("max_sector below macro segment sector")
    m_pen = macro_beacon_spin_penalties(macro_segments, state_combat, act_names, accepted)
    total = len(ef_rc_rewards)
    seg_surv = [0.0] * total
    seg_sector = [0] * total
    for seg in macro_segments:
        r_surv = 0.0 if seg["survival_reward"] == 0 else float(seg["survival_reward"])
        sec = seg["sector"]
        for k in range(seg["start"], seg["end"] + 1):
            seg_surv[k] = r_surv
            seg_sector[k] = sec
    suffix_ef_rc = 0.0
    for t in reversed(range(total)):
        suffix_ef_rc += ef_rc_rewards[t]
        if not state_combat[t]:
            base_target[t] = (
                MACRO_PACED_SURVIVAL_WEIGHT * seg_surv[t]
                + suffix_ef_rc
                + MACRO_PACED_SECTOR_BONUS * (max_sector - seg_sector[t])
                + m_pen[t]
            )
    return _apply_combat_pause_streak(base_target, bout_starts, estimates, state_combat, ends_pause)


def _score_tactical_beacon_visit(
    act_names, unready_flags, v_start, v_end, penalties, *, progress_acts=TACTICAL_PROGRESS_ACTS
):
    length = v_end - v_start + 1
    np_cnt = 0
    total_np = 0
    excess = [False] * length
    r_spin = [0.0] * length
    for idx, u in enumerate(range(v_start, v_end + 1)):
        act = act_names[u]
        if act in progress_acts:
            continue
        total_np += 1
        readiness_exempt = unready_flags[u] and act in TACTICAL_READINESS_ACTS and total_np <= TACTICAL_SPIN_HARD_CAP
        if not readiness_exempt:
            np_cnt += 1
        is_excess = (not readiness_exempt and np_cnt > MACRO_SPIN_THRESHOLD) or total_np > TACTICAL_SPIN_HARD_CAP
        excess[idx] = is_excess
        if is_excess:
            r_spin[idx] = MACRO_SPIN_STEP_PENALTY
    suffix = 0.0
    for idx in range(length - 1, -1, -1):
        suffix += r_spin[idx]
        u = v_start + idx
        penalties[u] = -min(MACRO_SPIN_CAP, suffix) if (excess[idx] and suffix > 0.0) else 0.0


def _beacon_spin_penalties(
    macro_segments, state_combat, act_names, accepted, unready_flags, *, progress_acts, fn_name
) -> list[float]:
    if (
        not isinstance(state_combat, (list, tuple))
        or not isinstance(act_names, (list, tuple))
        or not isinstance(accepted, (list, tuple))
        or not isinstance(unready_flags, (list, tuple))
    ):
        raise ValueError(f"invalid decision metadata for {fn_name}")
    if not state_combat or len({len(state_combat), len(act_names), len(accepted), len(unready_flags)}) != 1:
        raise ValueError(f"inconsistent {fn_name} trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *accepted, *unready_flags)):
        raise ValueError("state_combat, accepted and unready_flags require booleans")
    if any(type(name) is not str or not name for name in act_names):
        raise ValueError("act_names requires non-empty strings")
    validate_macro_segments(macro_segments, state_combat)
    total = len(state_combat)
    seg_sector = [0] * total
    for seg in macro_segments:
        sec = seg["sector"]
        for k in range(seg["start"], seg["end"] + 1):
            seg_sector[k] = sec
    penalties = [0.0] * total
    visit_start = None
    for t in range(total):
        if state_combat[t]:
            if visit_start is not None:
                _score_tactical_beacon_visit(
                    act_names, unready_flags, visit_start, t - 1, penalties, progress_acts=progress_acts
                )
                visit_start = None
            continue
        starts_new = (
            t == 0
            or state_combat[t - 1]
            or seg_sector[t] > seg_sector[t - 1]
            or (accepted[t - 1] and act_names[t - 1] in _VISIT_BOUNDARY_ACTS)
        )
        if starts_new:
            if visit_start is not None:
                _score_tactical_beacon_visit(
                    act_names, unready_flags, visit_start, t - 1, penalties, progress_acts=progress_acts
                )
            visit_start = t
    if visit_start is not None:
        _score_tactical_beacon_visit(
            act_names, unready_flags, visit_start, total - 1, penalties, progress_acts=progress_acts
        )
    return penalties


def tactical_beacon_spin_penalties(macro_segments, state_combat, act_names, accepted, unready_flags) -> list[float]:
    """Forward/local-only beacon spin penalties: zero on progress acts, np_cnt<=20, and unready readiness acts."""
    return _beacon_spin_penalties(
        macro_segments,
        state_combat,
        act_names,
        accepted,
        unready_flags,
        progress_acts=TACTICAL_PROGRESS_ACTS,
        fn_name="tactical_beacon_spin_penalties",
    )


def paced_tactical_beacon_spin_penalties(
    macro_segments, state_combat, act_names, accepted, unready_flags
) -> list[float]:
    """Bout9 beacon spin penalties: removes open_map and close from exempt progress acts to stop map-churn."""
    return _beacon_spin_penalties(
        macro_segments,
        state_combat,
        act_names,
        accepted,
        unready_flags,
        progress_acts=PACED_TACTICAL_PROGRESS_ACTS,
        fn_name="paced_tactical_beacon_spin_penalties",
    )


def survival_economy_beacon_spin_penalties(
    macro_segments, state_combat, act_names, accepted, unready_flags
) -> list[float]:
    """Bout10 beacon spin penalties: removes store_open from exempt progress acts to stop store open/close churn."""
    return _beacon_spin_penalties(
        macro_segments,
        state_combat,
        act_names,
        accepted,
        unready_flags,
        progress_acts=SURVIVAL_ECONOMY_PROGRESS_ACTS,
        fn_name="survival_economy_beacon_spin_penalties",
    )


_COMBAT_SNAPSHOT_KEYS = frozenset(
    {
        "p_hull",
        "p_max_hull",
        "e_hull",
        "e_max_hull",
        "crew_count",
        "crew_hp",
        "after_p_hull",
        "after_e_hull",
        "after_crew_count",
        "after_crew_hp",
    }
)
_COMBAT_SNAPSHOT_O2_KEYS = frozenset({"o2_down", "after_o2_down"})


def _validate_combat_snapshot(snap):
    if not isinstance(snap, dict) or set(snap) not in (
        _COMBAT_SNAPSHOT_KEYS,
        _COMBAT_SNAPSHOT_KEYS | _COMBAT_SNAPSHOT_O2_KEYS,
    ):
        raise ValueError("invalid combat snapshot keys")
    natural(snap["p_hull"])
    pos_int(snap["p_max_hull"])
    if snap["e_hull"] is not None:
        natural(snap["e_hull"])
    if snap["e_max_hull"] is not None:
        pos_int(snap["e_max_hull"])
    validate_crew_hp_pair(snap["crew_count"], snap["crew_hp"])
    if snap["after_p_hull"] is not None:
        natural(snap["after_p_hull"])
    if snap["after_e_hull"] is not None:
        natural(snap["after_e_hull"])
    if snap["after_crew_count"] is not None or snap["after_crew_hp"] is not None:
        validate_crew_hp_pair(snap["after_crew_count"], snap["after_crew_hp"])
    if "o2_down" in snap:
        if snap["o2_down"] is not None and type(snap["o2_down"]) is not bool:
            raise ValueError("invalid combat snapshot o2_down")
        if snap["after_o2_down"] is not None and type(snap["after_o2_down"]) is not bool:
            raise ValueError("invalid combat snapshot after_o2_down")


def _validate_tactical_bouts(survival_bouts, state_combat):
    if not isinstance(survival_bouts, (list, tuple)):
        raise ValueError("invalid survival bouts sequence")
    total = len(state_combat)
    prev_end = -1
    covered = 0
    for bout in survival_bouts:
        mode = (
            "survival_ordered"
            if isinstance(bout, dict) and bout.get("outcome") == "jumped_away" and bout.get("survival_reward") != -1.0
            else "legacy"
        )
        validate_survival_bout_record(bout, retreat_reward_mode=mode)
        start, end = bout["start"], bout["end"]
        if start <= prev_end or end >= total:
            raise ValueError("survival bouts must be strictly ordered, disjoint and in range")
        if not all(state_combat[start : end + 1]):
            raise ValueError("survival bout contains a non-combat state")
        covered += end - start + 1
        prev_end = end
    if covered != sum(state_combat):
        raise ValueError("state_combat decisions are not covered by survival bouts")


def _tactical_bout_outcome_reward(bout, o2_info, next_seg, end_snap):
    outcome = bout["outcome"]
    if outcome == "won":
        reward = 0.0 if bout["survival_reward"] == 0 else float(bout["survival_reward"])
        o2_pen = 0.25 * max(0.0, (80.0 - o2_info["end_ship_o2"]) / 80.0) + (0.15 if o2_info["end_o2_down"] else 0.0)
        reward = max(-1.0, min(1.0, reward - o2_pen))
        if next_seg is not None:
            reward = max(-1.0, min(1.0, reward + 0.5 * float(next_seg["survival_reward"])))
    elif outcome == "jumped_away":
        p_end = end_snap["after_p_hull"]
        if p_end is None:
            raise ValueError("jumped_away bout requires visible after_p_hull snapshot")
        reward = jumped_away_survival_bout_reward(p_end, bout["p_max_hull"], bout["p_start_crew"], bout["p_end_crew"])
        if bout["survival_reward"] != -1.0 and abs(float(bout["survival_reward"]) - reward) > 1e-12:
            raise ValueError("survival_ordered jumped_away reward disagrees with snapshot")
    else:
        reward = 0.0 if bout["survival_reward"] == 0 else float(bout["survival_reward"])
    return 0.0 if reward == 0.0 else float(reward)


def _tactical_bout_step_rewards(bout, r_bout, combat_snapshots, *, o2_step_weight=0.0):
    start, end = bout["start"], bout["end"]
    length = end - start + 1
    p_max = bout["p_max_hull"]
    e_max = bout["e_max_hull"]
    sc_n = max(1, bout["p_start_crew"])
    sc_hp = max(1, bout["p_start_crew"] * HEALTH_BAR_MAX)
    has_ship = bout["has_ship"]
    outcome = bout["outcome"]
    step_r = [0.0] * length
    for k, u in enumerate(range(start, end + 1)):
        snap = combat_snapshots[u]
        _validate_combat_snapshot(snap)
        if (
            has_ship
            and (u < end or outcome in ("won", "defeat"))
            and snap["e_hull"] is not None
            and snap["after_e_hull"] is not None
        ):
            d_e = (snap["e_hull"] - snap["after_e_hull"]) / e_max
        else:
            d_e = 0.0
        d_p = (snap["p_hull"] - snap["after_p_hull"]) / p_max if snap["after_p_hull"] is not None else 0.0
        d_cn = (snap["crew_count"] - snap["after_crew_count"]) / sc_n if snap["after_crew_count"] is not None else 0.0
        d_chp = (snap["crew_hp"] - snap["after_crew_hp"]) / sc_hp if snap["after_crew_hp"] is not None else 0.0
        val = 0.5 * d_e - 0.4 * d_p - 0.4 * d_cn - 0.2 * d_chp
        if o2_step_weight != 0.0:
            o2_before = snap.get("o2_down")
            o2_after = snap.get("after_o2_down")
            if type(o2_before) is bool and type(o2_after) is bool:
                val += o2_step_weight * float(int(o2_before) - int(o2_after))
        step_r[k] = val
    step_r[-1] += r_bout - sum(step_r)
    if abs(sum(step_r) - r_bout) >= 1e-12:
        raise ValueError("within-bout step rewards failed exact conservation")
    return step_r


def _validate_tactical_chain_args(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    frames,
    ends_pause,
    act_names,
    accepted,
    unready_flags,
    combat_snapshots,
):
    seq_args = (state_combat, ends_pause, act_names, accepted, unready_flags, frames, combat_snapshots)
    if any(not isinstance(seq, (list, tuple)) for seq in seq_args):
        raise ValueError("invalid decision metadata")
    if not ef_rc_rewards or len({len(ef_rc_rewards), len(estimates), *(len(seq) for seq in seq_args)}) != 1:
        raise ValueError("inconsistent full-game trajectory")
    if any(type(flag) is not bool for flag in (*state_combat, *ends_pause, *accepted, *unready_flags)):
        raise ValueError("invalid boolean decision metadata")
    if any(type(elapsed) is not int or elapsed < 0 for elapsed in frames):
        raise ValueError("invalid frame metadata")
    if any(type(name) is not str or not name for name in act_names):
        raise ValueError("invalid act_names metadata")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (*ef_rc_rewards, *estimates)):
        raise ValueError("nonfinite full-game trajectory")
    if type(max_sector) is not int or not 1 <= max_sector <= 8:
        raise ValueError(f"invalid max_sector: {max_sector!r}")
    _validate_tactical_bouts(survival_bouts, state_combat)
    validate_survival_bout_o2(survival_bout_o2, survival_bouts)
    validate_macro_segments(macro_segments, state_combat)
    if max_sector < max((seg["sector"] for seg in macro_segments), default=1):
        raise ValueError("max_sector below macro segment sector")


def _bout_excess_penalties(start, end, ends_pause, act_names, *, penalize_short_advance):
    """Per-step combat pacing penalties; uses min(pause_pen, short_pen) to avoid double-counting advance_frame."""
    length = end - start + 1
    exc_list = [0.0] * length
    streak = 0
    as_streak = 0
    for k, u in enumerate(range(start, end + 1)):
        if ends_pause[u]:
            streak = 0
            pause_pen = 0.0
        else:
            streak += 1
            pause_pen = -0.02 * min(15, streak - 3) if streak > 3 else 0.0
        if penalize_short_advance:
            if act_names[u] in COMBAT_SHORT_ADVANCE_ACTS:
                as_streak += 1
                short_pen = (
                    -COMBAT_SHORT_ADVANCE_STEP
                    * min(COMBAT_SHORT_ADVANCE_CAP_STEPS, as_streak - COMBAT_SHORT_ADVANCE_FREE)
                    if as_streak > COMBAT_SHORT_ADVANCE_FREE
                    else 0.0
                )
            else:
                as_streak = 0
                short_pen = 0.0
            exc_list[k] = min(pause_pen, short_pen)
        else:
            exc_list[k] = pause_pen
    return exc_list


def _tactical_chains_impl(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    frames,
    ends_pause,
    act_names,
    accepted,
    unready_flags,
    combat_snapshots,
    *,
    sector_bonus,
    spin_fn,
    penalize_short_advance,
    o2_step_weight=0.0,
):
    _validate_tactical_chain_args(
        survival_bouts,
        survival_bout_o2,
        macro_segments,
        ef_rc_rewards,
        max_sector,
        estimates,
        state_combat,
        frames,
        ends_pause,
        act_names,
        accepted,
        unready_flags,
        combat_snapshots,
    )
    total = len(ef_rc_rewards)
    gains = [0.0] * total
    targets = [0.0] * total
    macro_by_start = {seg["start"]: seg for seg in macro_segments}
    for bout, o2_info in zip(survival_bouts, survival_bout_o2, strict=True):
        start, end = bout["start"], bout["end"]
        length = end - start + 1
        _validate_combat_snapshot(combat_snapshots[end])
        r_bout = _tactical_bout_outcome_reward(bout, o2_info, macro_by_start.get(end + 1), combat_snapshots[end])
        step_r = _tactical_bout_step_rewards(bout, r_bout, combat_snapshots, o2_step_weight=o2_step_weight)
        exc_list = _bout_excess_penalties(
            start, end, ends_pause, act_names, penalize_short_advance=penalize_short_advance
        )
        rem = 0.0
        for k in range(length - 1, -1, -1):
            rem += step_r[k]
            targets[start + k] = rem if penalize_short_advance else rem + exc_list[k]
        step_r_t = torch.tensor(step_r, dtype=torch.float64)
        est_t = torch.tensor(estimates[start : end + 1], dtype=torch.float64)
        ends_t = torch.zeros(length, dtype=torch.bool)
        ends_t[-1] = True
        adv_t = torch.tensor([frames[u] > 0 for u in range(start, end + 1)], dtype=torch.bool)
        gae_adv, _ = check2.time_step_advantages(
            step_r_t, est_t, ends_t, torch.tensor(0.0, dtype=torch.float64), adv_t, gamma=1.0, lam=0.95
        )
        for k in range(length):
            gains[start + k] = float(gae_adv[k].item()) + exc_list[k]

    m_pen = spin_fn(macro_segments, state_combat, act_names, accepted, unready_flags)
    seg_surv = [0.0] * total
    seg_sector = [0] * total
    for seg in macro_segments:
        r_surv = 0.0 if seg["survival_reward"] == 0 else float(seg["survival_reward"])
        sec = seg["sector"]
        for k in range(seg["start"], seg["end"] + 1):
            seg_surv[k] = r_surv
            seg_sector[k] = sec
    suffix_ef_rc = 0.0
    for t in reversed(range(total)):
        suffix_ef_rc += ef_rc_rewards[t]
        if not state_combat[t]:
            target = (
                MACRO_PACED_SURVIVAL_WEIGHT * seg_surv[t]
                + suffix_ef_rc
                + sector_bonus * (max_sector - seg_sector[t])
                + m_pen[t]
            )
            targets[t] = target
            gains[t] = target - estimates[t]
    return gains, targets


def tactical_survival_chains(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    frames,
    ends_pause,
    act_names,
    accepted,
    unready_flags,
    combat_snapshots,
):
    """Bout8 tactical survival chains: exact-conserving within-bout time-step GAE + clean local macro pacing."""
    return _tactical_chains_impl(
        survival_bouts,
        survival_bout_o2,
        macro_segments,
        ef_rc_rewards,
        max_sector,
        estimates,
        state_combat,
        frames,
        ends_pause,
        act_names,
        accepted,
        unready_flags,
        combat_snapshots,
        sector_bonus=TACTICAL_SECTOR_BONUS,
        spin_fn=tactical_beacon_spin_penalties,
        penalize_short_advance=False,
    )


def paced_tactical_chains(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    frames,
    ends_pause,
    act_names,
    accepted,
    unready_flags,
    combat_snapshots,
):
    """Bout9 paced tactical chains: adds combat advance_short spam penalty, map-churn spin penalty, & 0.20 sector."""
    return _tactical_chains_impl(
        survival_bouts,
        survival_bout_o2,
        macro_segments,
        ef_rc_rewards,
        max_sector,
        estimates,
        state_combat,
        frames,
        ends_pause,
        act_names,
        accepted,
        unready_flags,
        combat_snapshots,
        sector_bonus=PACED_TACTICAL_SECTOR_BONUS,
        spin_fn=paced_tactical_beacon_spin_penalties,
        penalize_short_advance=True,
    )


def survival_economy_chains(
    survival_bouts,
    survival_bout_o2,
    macro_segments,
    ef_rc_rewards,
    max_sector,
    estimates,
    state_combat,
    frames,
    ends_pause,
    act_names,
    accepted,
    unready_flags,
    combat_snapshots,
):
    """Bout10 survival-economy chains: unshifted within-bout step rewards, store_open spin guard, 0.20 sector."""
    return _tactical_chains_impl(
        survival_bouts,
        survival_bout_o2,
        macro_segments,
        ef_rc_rewards,
        max_sector,
        estimates,
        state_combat,
        frames,
        ends_pause,
        act_names,
        accepted,
        unready_flags,
        combat_snapshots,
        sector_bonus=PACED_TACTICAL_SECTOR_BONUS,
        spin_fn=survival_economy_beacon_spin_penalties,
        penalize_short_advance=True,
        o2_step_weight=O2_STEP_WEIGHT,
    )


def _frame_o2_down(frame_obj, schema) -> bool | None:
    """Purely visible O2-down status: True iff unique oxygen system has KNOWN health==0, False iff >=1, else None."""
    if "system" not in schema.kinds:
        return None
    sys_kind = schema.kind("system")
    sys_fields = schema.fields[sys_kind]
    if "id" not in sys_fields or "health" not in sys_fields:
        return None
    id_slot = sys_fields.index("id")
    health_slot = sys_fields.index("health")
    found = [
        i
        for i, k in enumerate(frame_obj.kinds)
        if int(k) == sys_kind and frame_obj.states[i, id_slot] == KNOWN and frame_obj.values[i, id_slot] == OXYGEN
    ]
    if len(found) != 1:
        return None
    row = found[0]
    if frame_obj.states[row, health_slot] != KNOWN:
        return None
    h = float(frame_obj.values[row, health_slot])
    if not h.is_integer() or h < 0:
        return None
    return h == 0.0


def _frame_hull_snapshot(frame_obj, schema):
    """Extract purely visible (p_hull, p_max_hull, e_hull, e_max_hull) from an encoded visible Frame."""
    ps_kind = schema.kind("player_ship")
    ps_rows = [i for i, k in enumerate(frame_obj.kinds) if int(k) == ps_kind]
    if len(ps_rows) != 1:
        raise ValueError("visible frame requires exactly 1 player_ship")
    ps_row = ps_rows[0]
    ps_fields = schema.fields[ps_kind]

    def val(row, fields, name):
        slot = fields.index(name)
        return frame_obj.values[row, slot] if frame_obj.states[row, slot] == KNOWN else None

    p_hull_raw, p_max_raw = val(ps_row, ps_fields, "hull"), val(ps_row, ps_fields, "max_hull")
    if p_hull_raw is None or p_max_raw is None:
        raise ValueError("visible player_ship missing hull or max_hull")
    p_hull = max(0, int(p_hull_raw))
    p_max = pos_int(int(p_max_raw))

    e_hull = e_max = None
    if "enemy_ship" in schema.kinds:
        es_kind = schema.kind("enemy_ship")
        es_rows = [i for i, k in enumerate(frame_obj.kinds) if int(k) == es_kind]
        if len(es_rows) > 1:
            raise ValueError("visible frame has multiple enemy_ship records")
        if len(es_rows) == 1:
            es_row = es_rows[0]
            es_fields = schema.fields[es_kind]
            destroyed = val(es_row, es_fields, "destroyed") == 1
            eh_raw, em_raw = val(es_row, es_fields, "hull"), val(es_row, es_fields, "max_hull")
            if destroyed:
                e_hull = 0
            elif eh_raw is not None:
                e_hull = max(0, int(eh_raw))
            if em_raw is not None and int(em_raw) > 0:
                e_max = int(em_raw)
    return p_hull, p_max, e_hull, e_max


class FrameFile:
    """Random-access packed frames, private to this update (no external pickle input)."""

    def __init__(self, stream):
        self.stream, self.offsets = stream, []

    def append(self, frame):
        self.offsets.append(self.stream.tell())
        pickle.dump(pack_frame(frame), self.stream, protocol=5)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        self.stream.seek(self.offsets[i])
        return pickle.load(self.stream)


@dataclass
class Trajectory:
    rows: list = field(default_factory=list)
    a: list = field(default_factory=list)
    b: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    combat: list = field(default_factory=list)
    frames: list = field(default_factory=list)
    macro_commit: list = field(default_factory=list)
    strategic_commit: list = field(default_factory=list)
    state_combat: list = field(default_factory=list)
    state_strategic_commit: list = field(default_factory=list)
    equipment: list = field(default_factory=list)
    fuel: list = field(default_factory=list)
    repair_credit: list = field(default_factory=list)
    crew_credit: list = field(default_factory=list)
    missile_credit: list = field(default_factory=list)
    shield_bubble_credit: list = field(default_factory=list)
    bouts: list = field(default_factory=list)
    survival_bouts: list = field(default_factory=list)
    survival_bout_o2: list = field(default_factory=list)
    macro_segments: list = field(default_factory=list)
    accepted: list = field(default_factory=list)
    ends_pause: list = field(default_factory=list)
    act_names: list = field(default_factory=list)
    unready_flags: list = field(default_factory=list)
    combat_snapshots: list = field(default_factory=list)
    outcome: str | None = None
    terminal_ship_value: int | None = None
    terminal_non_vital: int | None = None
    terminal_equipment: int | None = None
    terminal_fuel: int | None = None
    terminal_repair_credit: int | None = None
    terminal_crew_credit: int | None = None
    terminal_missile_credit: int | None = None
    terminal_shield_bubble_credit: int | None = None
    terminal_crew_count: int | None = None
    terminal_crew_hp: int | None = None
    max_sector: int | None = None


@dataclass(frozen=True, kw_only=True)
class FullGameBatch(check2.PairedBatch):
    diagnostics: dict


def _standardize(gain, combat, weights=None):
    """Use the population moments of each whole cohort group before rounding to float32."""
    diagnostics = {}
    out = gain.to(dtype=torch.float64, copy=True)
    if weights is not None:
        if (
            not torch.is_tensor(weights)
            or weights.ndim != 1
            or weights.shape != out.shape
            or weights.dtype is torch.bool
            or not weights.is_floating_point()
        ):
            raise ValueError("sample weights must be a 1-D float tensor matching gain shape")
        w_all = weights.to(dtype=torch.float64)
        if not bool(torch.isfinite(w_all).all()) or not bool((w_all > 0).all()):
            raise ValueError("sample weights must be positive finite numbers")
    for name, mask in (("combat", combat), ("macro", ~combat)):
        raw = out[mask]
        diagnostics[f"{name}_decisions"] = len(raw)
        if weights is None:
            std = raw.std(correction=0).item() if len(raw) >= 2 else 0.0
            diagnostics[f"raw_{name}_adv_std"] = std
            out[mask] = (raw - raw.mean()) / std if std > 1e-8 else 0.0
        else:
            w = w_all[mask]
            w_sum = w.sum().item()
            diagnostics[f"effective_{name}_weight"] = w_sum
            if len(raw) >= 2 and w_sum > 0.0:
                mean = (w * raw).sum() / w_sum
                var = (w * (raw - mean).pow(2)).sum() / w_sum
                std = math.sqrt(max(0.0, var.item()))
            else:
                mean = torch.tensor(0.0, dtype=torch.float64, device=out.device)
                std = 0.0
            diagnostics[f"raw_{name}_adv_std"] = std
            out[mask] = (raw - mean) / std if std > 1e-8 else 0.0
    return out.float(), diagnostics


def add_times(timers, info):
    for key in ("worker_game_step", "host_encode", "trajectory_write_compress", "worker_tail_wait"):
        value = info[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid wall time for {key}")
        timers[key] += value


def check_policy(net):
    if net.readout != "ship" or net.two_stage is not True:
        raise ValueError("invalid full-game policy architecture")


class Collector:
    def __init__(self, net, draws, *, train, temperature, timers, frames=None):
        check_policy(net)
        self.net, self.draws, self.train = net, draws, train
        self.temperature, self.timers, self.frames = temperature, timers, frames
        if temperature not in (0.5, 1.0) or (train and temperature != 1.0):
            raise ValueError("invalid policy temperature")
        self.episodes, self.active, self.traces, self.next_equipment, self.next_fuel = {}, {}, {}, {}, {}
        self.next_repair_credit = {}
        self.next_crew_credit = {}
        self.next_missile_credit = {}
        self.next_shield_bubble_credit = {}
        self.next_crew = {}
        self.next_hulls = {}
        self.next_o2_down = {}
        self.picks, self.logs, self.results = [], [], []

    def start(self, episodes):
        for episode in episodes:
            seed = episode.spec.seed
            if seed in self.episodes:
                raise ValueError("duplicate episode seed")
            self.episodes[seed] = episode
            episode.send_reset()
        for seed, episode in self.episodes.items():
            frame, info = episode.recv_reset()
            add_times(self.timers, info)
            if frame is None or info["decision"] != 0:
                raise ValueError("full game must begin at decision zero")
            if self.train:
                initial_equip = natural(info.get("equipment_value"))
                if initial_equip != IMMUTABLE_START_VALUE:
                    raise ValueError("unexpected initial equipment value")
                initial_fuel = natural(info.get("fuel"))
                if initial_fuel != START_FUEL:
                    raise ValueError("unexpected initial fuel value")
                initial_repair_credit = natural(info.get("repair_credit"))
                if initial_repair_credit != 0:
                    raise ValueError("unexpected initial repair credit")
                initial_crew_credit = natural(info.get("crew_credit"))
                if initial_crew_credit != 0:
                    raise ValueError("unexpected initial crew credit")
                initial_missile_credit = natural(info.get("missile_credit"))
                if initial_missile_credit != 0:
                    raise ValueError("unexpected initial missile credit")
                initial_shield_bubble_credit = natural(info.get("shield_bubble_credit"))
                if initial_shield_bubble_credit != 0:
                    raise ValueError("unexpected initial shield bubble credit")
                self.next_equipment[seed] = initial_equip
                self.next_fuel[seed] = initial_fuel
                self.next_repair_credit[seed] = initial_repair_credit
                self.next_crew_credit[seed] = initial_crew_credit
                self.next_missile_credit[seed] = initial_missile_credit
                self.next_shield_bubble_credit[seed] = initial_shield_bubble_credit
                self.next_crew[seed] = (natural(info.get("crew_count")), natural(info.get("crew_hp")))
                self.next_hulls[seed] = _frame_hull_snapshot(frame, self.net.schema)
                self.next_o2_down[seed] = _frame_o2_down(frame, self.net.schema)
            self.active[seed], self.traces[seed] = frame, Trajectory()

    @torch.no_grad()
    def infer(self, frames, generator):
        net, start = self.net, time.perf_counter()
        device = ppo._device(net)
        seen = see(frames, net.schema).to(device)
        hidden = hide(frames, net.schema).to(device) if self.train else None
        self.timers["host_encode"] += time.perf_counter() - start
        start = time.perf_counter()
        if self.train:
            scores, a, b = net(seen, hidden)
            if not torch.isfinite(scores[seen.offered]).all():
                raise ValueError("nonfinite policy score")
            picks, logs = check2._sample(scores, seen, generator, normalized=True)
            result = picks.tolist(), logs.tolist(), a.tolist(), b.tolist()
        else:
            (row,) = net.scores(seen)
            scores = row[seen.offered[0]]
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite policy score")
            weights = (scores / self.temperature).softmax(dim=0)
            result = [torch.multinomial(weights.cpu(), 1, generator=generator).item()], [], [], []
        self.timers["gpu_inference"] += time.perf_counter() - start
        return result

    def _advance_credit(self, store, seed, info, key, label):
        val = natural(info.get(key))
        if val < store[seed]:
            raise ValueError(f"{label} decreased")
        store[seed] = val

    def _record_train_step(self, seed, trace, frame, pick, log, est_a, est_b, after, info):
        if (
            type(info["strategic_commit"]) is not bool
            or type(info["state_combat"]) is not bool
            or type(info["state_strategic_commit"]) is not bool
        ):
            raise ValueError("invalid strategic commit")
        if type(info.get("accepted")) is not bool:
            raise ValueError("invalid action accepted flag")
        act_name = self.net.schema.acts[int(frame.acts[pick])]
        start = time.perf_counter()
        trace.rows.append(len(self.frames))
        self.frames.append(frame)
        self.timers["trajectory_write_compress"] += time.perf_counter() - start
        self.picks.append(pick)
        self.logs.append(log)
        trace.a.append(est_a)
        trace.b.append(est_b)
        trace.combat.append(info["combat"])
        trace.frames.append(info["sim_frames"])
        trace.accepted.append(info["accepted"])
        trace.ends_pause.append(bool(info["accepted"] and act_name in ENDS_PAUSE_ACTS))
        trace.act_names.append(act_name)
        trace.macro_commit.append(info["macro_commit"])
        trace.strategic_commit.append(info["strategic_commit"])
        trace.state_combat.append(info["state_combat"])
        trace.state_strategic_commit.append(info["state_strategic_commit"])
        trace.equipment.append(self.next_equipment[seed])
        trace.fuel.append(self.next_fuel[seed])
        trace.repair_credit.append(self.next_repair_credit[seed])
        trace.crew_credit.append(self.next_crew_credit[seed])
        trace.missile_credit.append(self.next_missile_credit[seed])
        trace.shield_bubble_credit.append(self.next_shield_bubble_credit[seed])
        trace.unready_flags.append(is_frame_unready(frame, self.net.schema, burning_sound_id=self.net.burning_sound_id))
        p_hull, p_max, e_hull, e_max = self.next_hulls[seed]
        crew_c, crew_hp = self.next_crew[seed]
        o2_down = self.next_o2_down[seed]
        if after is not None:
            self.next_equipment[seed] = natural(info.get("equipment_value"))
            self.next_fuel[seed] = natural(info.get("fuel"))
            self._advance_credit(self.next_repair_credit, seed, info, "repair_credit", "repair credit")
            self._advance_credit(self.next_crew_credit, seed, info, "crew_credit", "crew credit")
            self._advance_credit(self.next_missile_credit, seed, info, "missile_credit", "missile credit")
            self._advance_credit(
                self.next_shield_bubble_credit, seed, info, "shield_bubble_credit", "shield bubble credit"
            )
            after_hulls = _frame_hull_snapshot(after, self.net.schema)
            after_crew = (natural(info.get("crew_count")), natural(info.get("crew_hp")))
            after_o2_down = _frame_o2_down(after, self.net.schema)
            self.next_hulls[seed] = after_hulls
            self.next_crew[seed] = after_crew
            self.next_o2_down[seed] = after_o2_down
            after_p_hull, after_e_hull = after_hulls[0], after_hulls[2]
            after_crew_c, after_crew_hp = after_crew
        else:
            self.next_hulls.pop(seed)
            self.next_crew.pop(seed)
            self.next_o2_down.pop(seed)
            after_p_hull = info.get("terminal_player_hull")
            after_e_hull = info.get("terminal_enemy_hull")
            after_crew_c = info.get("terminal_crew_count")
            after_crew_hp = info.get("terminal_crew_hp")
            after_o2_down = None
        trace.combat_snapshots.append(
            {
                "p_hull": p_hull,
                "p_max_hull": p_max,
                "e_hull": e_hull,
                "e_max_hull": e_max,
                "crew_count": crew_c,
                "crew_hp": crew_hp,
                "after_p_hull": after_p_hull,
                "after_e_hull": after_e_hull,
                "after_crew_count": after_crew_c,
                "after_crew_hp": after_crew_hp,
                "o2_down": o2_down,
                "after_o2_down": after_o2_down,
            }
        )

    def _finish_train_episode(self, seed, trace, info):
        ship_value = natural(info.get("ship_value"))
        non_vital = natural(info.get("non_vital"))
        equipment = natural(info.get("equipment_value"))
        fuel = natural(info.get("fuel"))
        if START_VALUE + sum(round(r * 2000) for r in trace.rewards[:-1]) != ship_value:
            raise ValueError("terminal ship value differs from episode rewards")
        if equipment > non_vital or ship_value - non_vital < 2:
            raise ValueError("invalid terminal ship breakdown")
        for actual, store, label in (
            (equipment, self.next_equipment, "equipment value"),
            (fuel, self.next_fuel, "fuel value"),
            (natural(info.get("repair_credit")), self.next_repair_credit, "repair credit"),
            (natural(info.get("crew_credit")), self.next_crew_credit, "crew credit"),
            (natural(info.get("missile_credit")), self.next_missile_credit, "missile credit"),
            (natural(info.get("shield_bubble_credit")), self.next_shield_bubble_credit, "shield bubble credit"),
        ):
            if actual != store.pop(seed):
                raise ValueError(f"terminal {label} differs from episode history")
        bouts = info.get("bouts")
        validate_bouts(bouts, trace.state_combat)
        trace.bouts = bouts
        survival_bouts = info.get("survival_bouts")
        validate_survival_bouts(survival_bouts, trace.state_combat)
        trace.survival_bouts = survival_bouts
        survival_bout_o2 = info.get("survival_bout_o2")
        validate_survival_bout_o2(survival_bout_o2, survival_bouts)
        trace.survival_bout_o2 = survival_bout_o2
        macro_segments = info.get("macro_segments")
        validate_macro_segments(macro_segments, trace.state_combat)
        trace.macro_segments = macro_segments
        term_crew_count = info.get("terminal_crew_count")
        term_crew_hp = info.get("terminal_crew_hp")
        if info["reason"] == "game froze":
            if term_crew_count is not None or term_crew_hp is not None:
                raise ValueError("frozen full-game outcome cannot carry terminal crew")
        else:
            validate_crew_hp_pair(term_crew_count, term_crew_hp)
        trace.terminal_crew_count = term_crew_count
        trace.terminal_crew_hp = term_crew_hp

    def round(self, seeds):
        frames = [self.active[s] for s in seeds]
        if self.train:
            picks, logs, a, b = self.infer(frames, self.draws)
        else:
            # Both numerical inference and the random stream are independent of the other games.
            picks = []
            for seed, frame in zip(seeds, frames, strict=True):
                check2.check_visible_eval_frame(frame)
                chosen, _, _, _ = self.infer([frame], self.draws[seed])
                picks.extend(chosen)
        for seed, pick in zip(seeds, picks, strict=True):
            self.episodes[seed].send_step(pick)
        for i, seed in enumerate(seeds):
            after, reward, info = self.episodes[seed].recv_step()
            add_times(self.timers, info)
            trace = self.traces[seed]
            trace.rewards.append(reward)
            if self.train:
                self._record_train_step(seed, trace, frames[i], picks[i], logs[i], a[i], b[i], after, info)
            if after is None:
                # Every validated reward is an integer number of 1/2000 units.
                if sum(round(r * 2000) for r in trace.rewards) != 2000 * int(info["win"]):
                    raise ValueError("full-game rewards do not settle to the outcome")
                if self.train:
                    self._finish_train_episode(seed, trace, info)
                trace.outcome = info["reason"]
                trace.terminal_ship_value = info["ship_value"]
                trace.terminal_non_vital = info["non_vital"]
                trace.terminal_equipment = info["equipment_value"]
                trace.terminal_fuel = info["fuel"]
                trace.terminal_repair_credit = info["repair_credit"]
                trace.terminal_crew_credit = info["crew_credit"]
                trace.terminal_missile_credit = info["missile_credit"]
                trace.terminal_shield_bubble_credit = info["shield_bubble_credit"]
                row = info["summary"]
                require_play_summary(row)
                if (
                    row["seed"] != seed
                    or row["decisions"] != len(trace.rewards)
                    or result_name(row) != info["reason"]
                    or row["win"] is not info["win"]
                ):
                    raise ValueError("worker summary differs from observed episode")
                sectors = row.get("sectors")
                if not isinstance(sectors, list) or not 1 <= len(sectors) <= 8:
                    raise ValueError("invalid terminal sectors in summary")
                max_sector = len(sectors)
                if self.train and max_sector < max((seg["sector"] for seg in trace.macro_segments), default=1):
                    raise ValueError("max_sector below macro segment sector")
                trace.max_sector = max_sector
                self.results.append(row)
                del self.active[seed]
            else:
                self.active[seed] = after

    def wave(self, decisions, episodes):
        if min(decisions, episodes) < 1:
            raise ValueError("wave bounds must be positive")
        count = 0
        before = len(self.results)
        while self.active and count < decisions and len(self.results) - before < episodes:
            n = min(decisions - count, episodes - (len(self.results) - before))
            seeds = list(self.active)[:n]
            self.round(seeds)
            # Rotate partial batches so a long episode cannot starve its peers.
            for seed in seeds:
                if seed in self.active:
                    self.active[seed] = self.active.pop(seed)
            count += len(seeds)
        return count, self.results[before:]

    def _validate_settlement_options(
        self,
        *,
        zero_actor_baseline,
        actor_baseline_scrap,
        elapsed_actor,
        clear_settlement,
        bout_settlement,
        survival_settlement,
        paced_survival_settlement,
        critic_paced_survival_settlement,
        macro_prog_survival_settlement,
        macro_paced_survival_settlement,
        tactical_survival_settlement,
        paced_tactical_settlement,
        survival_economy_settlement,
    ):
        return _resolve_settlement_options(
            self.net,
            train=self.train,
            zero_actor_baseline=zero_actor_baseline,
            actor_baseline_scrap=actor_baseline_scrap,
            elapsed_actor=elapsed_actor,
            clear_settlement=clear_settlement,
            bout_settlement=bout_settlement,
            survival_settlement=survival_settlement,
            paced_survival_settlement=paced_survival_settlement,
            critic_paced_survival_settlement=critic_paced_survival_settlement,
            macro_prog_survival_settlement=macro_prog_survival_settlement,
            macro_paced_survival_settlement=macro_paced_survival_settlement,
            tactical_survival_settlement=tactical_survival_settlement,
            paced_tactical_settlement=paced_tactical_settlement,
            survival_economy_settlement=survival_economy_settlement,
        )

    def batch(
        self,
        *,
        zero_actor_baseline=False,
        actor_baseline_scrap=None,
        elapsed_actor=False,
        clear_settlement=False,
        bout_settlement=False,
        survival_settlement=False,
        paced_survival_settlement=False,
        critic_paced_survival_settlement=False,
        macro_prog_survival_settlement=False,
        macro_paced_survival_settlement=False,
        tactical_survival_settlement=False,
        paced_tactical_settlement=False,
        survival_economy_settlement=False,
    ):
        if self.active or not self.train:
            raise ValueError("targets require complete training episodes")
        fixed = self._validate_settlement_options(
            zero_actor_baseline=zero_actor_baseline,
            actor_baseline_scrap=actor_baseline_scrap,
            elapsed_actor=elapsed_actor,
            clear_settlement=clear_settlement,
            bout_settlement=bout_settlement,
            survival_settlement=survival_settlement,
            paced_survival_settlement=paced_survival_settlement,
            critic_paced_survival_settlement=critic_paced_survival_settlement,
            macro_prog_survival_settlement=macro_prog_survival_settlement,
            macro_paced_survival_settlement=macro_paced_survival_settlement,
            tactical_survival_settlement=tactical_survival_settlement,
            paced_tactical_settlement=paced_tactical_settlement,
            survival_economy_settlement=survival_economy_settlement,
        )
        n = len(self.frames)
        rewards, target_a, target_b = (torch.empty(n, dtype=torch.float32) for _ in range(3))
        gain = torch.empty(n, dtype=torch.float64)
        combat = torch.empty(n, dtype=torch.bool)
        critic_weighted = (
            critic_paced_survival_settlement
            or macro_prog_survival_settlement
            or macro_paced_survival_settlement
            or tactical_survival_settlement
            or paced_tactical_settlement
            or survival_economy_settlement
        )
        sample_weights = torch.empty(n, dtype=torch.float32) if paced_survival_settlement else None
        critic_weights = torch.empty(n, dtype=torch.float32) if critic_weighted else None
        for tr in self.traces.values():
            if critic_weighted:
                adv, ta, tb, c_weights = _critic_weighted_episode_chains(
                    tr,
                    macro_prog=macro_prog_survival_settlement,
                    macro_paced=macro_paced_survival_settlement,
                    tactical=tactical_survival_settlement,
                    paced_tactical=paced_tactical_settlement,
                    survival_economy=survival_economy_settlement,
                )
                tr_combat = tr.state_combat
                critic_weights[tr.rows] = torch.tensor(c_weights, dtype=torch.float32)
            elif paced_survival_settlement:
                adv, ta, tb, weights = _paced_survival_episode_chains(tr)
                tr_combat = tr.state_combat
                sample_weights[tr.rows] = torch.tensor(weights, dtype=torch.float32)
            elif survival_settlement:
                adv, ta, tb = _survival_episode_chains(tr)
                tr_combat = tr.state_combat
            elif bout_settlement:
                adv, ta, tb = _bout_episode_chains(tr)
                tr_combat = tr.state_combat
            else:
                adv, ta, tb = _legacy_episode_chains(
                    tr, clear_settlement=clear_settlement, fixed=fixed, elapsed_actor=elapsed_actor
                )
                tr_combat = tr.combat
            combat[tr.rows] = torch.tensor(tr_combat, dtype=torch.bool)
            for dest, values in ((rewards, tr.rewards), (gain, adv), (target_a, ta), (target_b, tb)):
                dest[tr.rows] = torch.tensor(values, dtype=dest.dtype)
        schema = self.net.schema
        packed_seen = PackedSeen(self.frames, schema)
        survival_family = survival_settlement or paced_survival_settlement or critic_weighted
        if bout_settlement or survival_family:
            chunk = ppo.DEFAULT_PACKED_MOVE_CHUNK
            mask_parts = [
                self.net.state_combat_mask(packed_seen.take(slice(start, start + chunk)))
                for start in range(0, n, chunk)
            ]
            frame_combat = torch.cat(mask_parts) if mask_parts else torch.empty(0, dtype=torch.bool)
            if not torch.equal(frame_combat, combat):
                raise ValueError("packed frame state_combat_mask disagrees with trajectory state_combat")
        macro_weight = None
        if (
            macro_paced_survival_settlement
            or tactical_survival_settlement
            or paced_tactical_settlement
            or survival_economy_settlement
        ):
            sample_weights, critic_weights, macro_weight = _balance_macro_state_weights(combat, critic_weights)
        gain, diagnostics = _standardize(gain, combat, weights=sample_weights)
        if critic_weighted:
            w_all = critic_weights.to(dtype=torch.float64)
            diagnostics["critic_effective_combat_weight"] = float(w_all[combat].sum().item())
            diagnostics["critic_effective_macro_weight"] = float(w_all[~combat].sum().item())
        if macro_weight is not None:
            diagnostics["macro_state_weight"] = float(macro_weight)
        if survival_family:
            commits = (t.state_strategic_commit for t in self.traces.values())
            diagnostics["bouts"] = sum(len(t.survival_bouts) for t in self.traces.values())
            diagnostics["macro_segments"] = sum(len(t.macro_segments) for t in self.traces.values())
        elif bout_settlement:
            commits = (t.state_strategic_commit for t in self.traces.values())
            diagnostics["bouts"] = sum(len(t.bouts) for t in self.traces.values())
        else:
            commits = (t.strategic_commit if clear_settlement else t.macro_commit for t in self.traces.values())
        diagnostics["macro_commits"] = sum(sum(c) for c in commits)
        return FullGameBatch(
            packed_seen,
            PackedHidden(self.frames, schema),
            torch.tensor(self.picks),
            torch.tensor(self.logs),
            rewards,
            gain,
            target_a,
            target_b,
            len(self.results),
            sum(r["win"] for r in self.results),
            0,
            sum(sum(t.frames) for t in self.traces.values()),
            tuple(len(t.rewards) for t in self.traces.values()),
            None,
            None,
            sample_weights=sample_weights,
            critic_weights=critic_weights,
            diagnostics=diagnostics,
        )


def _resolve_settlement_options(
    net,
    *,
    train,
    zero_actor_baseline,
    actor_baseline_scrap,
    elapsed_actor,
    clear_settlement,
    bout_settlement,
    survival_settlement,
    paced_survival_settlement=False,
    critic_paced_survival_settlement=False,
    macro_prog_survival_settlement=False,
    macro_paced_survival_settlement=False,
    tactical_survival_settlement=False,
    paced_tactical_settlement=False,
    survival_economy_settlement=False,
):
    split_flags = (
        ("survival economy settlement", survival_economy_settlement),
        ("paced tactical settlement", paced_tactical_settlement),
        ("tactical survival settlement", tactical_survival_settlement),
        ("macro paced survival settlement", macro_paced_survival_settlement),
        ("macro prog survival settlement", macro_prog_survival_settlement),
        ("critic paced survival settlement", critic_paced_survival_settlement),
        ("paced survival settlement", paced_survival_settlement),
        ("survival settlement", survival_settlement),
        ("bout settlement", bout_settlement),
    )
    for name, flag in split_flags:
        if type(flag) is not bool:
            raise ValueError(f"{name} requires a boolean")
    for idx, (name, flag) in enumerate(split_flags):
        if flag:
            others = [other for j, (_, other) in enumerate(split_flags) if j != idx]
            if (
                zero_actor_baseline is not False
                or actor_baseline_scrap is not None
                or elapsed_actor is not False
                or clear_settlement is not False
                or any(other is not False for other in others)
            ):
                raise ValueError(
                    f"{name} cannot be combined with another actor baseline, elapsed actor or settlement flag"
                )
            if not train:
                raise ValueError(f"{name} requires training")
            if getattr(net, "split_critic", False) is not True:
                raise ValueError(f"{name} requires a split-critic network")
            if name == "survival economy settlement" and getattr(net, "survival_economy", False) is not True:
                raise ValueError("survival economy settlement requires a survival-economy network")
            return None
    fixed = fixed_actor_baseline(
        zero_actor_baseline,
        actor_baseline_scrap,
        elapsed_actor=elapsed_actor,
        clear_settlement=clear_settlement,
    )
    if fixed is not None and not train:
        raise ValueError("fixed actor baseline requires training")
    return fixed


def _episode_ef_rewards(tr):
    if not tr.rewards or len(tr.state_combat) != len(tr.rewards):
        raise ValueError("inconsistent full-game trajectory")
    validate_survival_bouts(tr.survival_bouts, tr.state_combat)
    validate_macro_segments(tr.macro_segments, tr.state_combat)
    if len(tr.equipment) != len(tr.rewards) or len(tr.fuel) != len(tr.rewards):
        raise ValueError("inconsistent equipment or fuel trajectory length")
    if START_VALUE + sum(round(r * 2000) for r in tr.rewards[:-1]) != natural(tr.terminal_ship_value):
        raise ValueError("terminal ship value differs from episode rewards")
    term_equip = natural(tr.terminal_equipment)
    term_non_vital = natural(tr.terminal_non_vital)
    term_fuel = natural(tr.terminal_fuel)
    term_ef = term_equip + 3 * term_fuel
    if term_equip > term_non_vital or term_ef > term_non_vital or natural(tr.terminal_ship_value) - term_non_vital < 2:
        raise ValueError("invalid terminal ship breakdown")
    if tr.outcome == "defeat":
        if tr.terminal_crew_count is None:
            raise ValueError("defeat requires terminal crew count")
        term_crew = natural(tr.terminal_crew_count)
        if tr.terminal_crew_hp is not None:
            validate_crew_hp_pair(term_crew, tr.terminal_crew_hp)
        bad_death = (not tr.state_combat[-1]) or (term_crew == 0)
    else:
        bad_death = False
    equip_fuel = [natural(e) + 3 * natural(f) for e, f in zip(tr.equipment, tr.fuel, strict=True)]
    return equip_fuel_step_rewards(equip_fuel, term_ef, tr.outcome, bad_death=bad_death)


def _bout_episode_chains(tr):
    validate_bouts(tr.bouts, tr.state_combat)
    if len(tr.equipment) != len(tr.rewards):
        raise ValueError("inconsistent equipment trajectory length")
    if START_VALUE + sum(round(r * 2000) for r in tr.rewards[:-1]) != natural(tr.terminal_ship_value):
        raise ValueError("terminal ship value differs from episode rewards")
    if natural(tr.terminal_equipment) > natural(tr.terminal_non_vital) or (
        natural(tr.terminal_ship_value) - natural(tr.terminal_non_vital) < 2
    ):
        raise ValueError("invalid terminal ship breakdown")
    equip_rewards = equip_step_rewards(tr.equipment, tr.terminal_equipment, tr.outcome)
    _, ta = bout_chains(tr.bouts, equip_rewards, tr.a, tr.state_combat, tr.state_strategic_commit)
    adv, tb = bout_chains(tr.bouts, equip_rewards, tr.b, tr.state_combat, tr.state_strategic_commit)
    return adv, ta, tb


def _legacy_episode_chains(tr, *, clear_settlement, fixed, elapsed_actor):
    _, ta = two_chain(tr.rewards, tr.a, tr.combat, tr.frames, tr.macro_commit)
    adv, tb = two_chain(tr.rewards, tr.b, tr.combat, tr.frames, tr.macro_commit)
    if clear_settlement:
        term_r = clear_terminal_reward(
            tr.terminal_ship_value,
            non_vital=tr.terminal_non_vital,
            equipment=tr.terminal_equipment,
            outcome=tr.outcome,
        )
        actor_rewards = [*tr.rewards[:-1], term_r]
        if tr.outcome == "victory":
            settled = 2000
        elif tr.outcome == "defeat":
            settled = min(tr.terminal_non_vital, CLEAR_DEFEAT_CAP) - START_VALUE
        else:
            settled = min(IMMUTABLE_START_VALUE, tr.terminal_equipment) - START_VALUE
        if (
            START_VALUE + sum(round(r * 2000) for r in tr.rewards[:-1]) != natural(tr.terminal_ship_value)
            or any(abs(r * 2000 - round(r * 2000)) > 1e-9 for r in actor_rewards)
            or sum(round(r * 2000) for r in actor_rewards) != settled
        ):
            raise ValueError("clear-settlement actor rewards do not settle to the outcome")
        adv, _ = two_chain(
            actor_rewards,
            [0.0] * len(actor_rewards),
            tr.combat,
            tr.frames,
            tr.strategic_commit,
            clear_clock=True,
        )
    elif fixed is not None:
        # Every pick has a pre-state estimate, including the last. Only the bootstrap is terminal.
        adv, _ = two_chain(
            tr.rewards,
            [fixed] * len(tr.rewards),
            tr.combat,
            tr.frames,
            tr.macro_commit,
            elapsed_actor=elapsed_actor,
        )
    return adv, ta, tb


def _survival_episode_chains(tr):
    ef_rewards = _episode_ef_rewards(tr)
    _, ta = survival_chains(tr.survival_bouts, tr.macro_segments, ef_rewards, tr.a, tr.state_combat)
    adv, tb = survival_chains(tr.survival_bouts, tr.macro_segments, ef_rewards, tr.b, tr.state_combat)
    return adv, ta, tb


def _paced_survival_episode_chains(tr):
    ef_rewards = _episode_ef_rewards(tr)
    validate_survival_bout_o2(tr.survival_bout_o2, tr.survival_bouts)
    if len(tr.frames) != len(tr.rewards) or len(tr.accepted) != len(tr.rewards):
        raise ValueError("inconsistent frame or accepted trajectory length")
    _, ta = paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rewards,
        tr.a,
        tr.state_combat,
        tr.frames,
        tr.accepted,
    )
    adv, tb = paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rewards,
        tr.b,
        tr.state_combat,
        tr.frames,
        tr.accepted,
    )
    weights = pause_zero_weights(tr.frames, tr.state_combat)
    return adv, ta, tb, weights


def _critic_paced_survival_episode_chains(tr):
    ef_rewards = _episode_ef_rewards(tr)
    validate_survival_bout_o2(tr.survival_bout_o2, tr.survival_bouts)
    if (
        len(tr.frames) != len(tr.rewards)
        or not isinstance(tr.ends_pause, list)
        or len(tr.ends_pause) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.ends_pause)
    ):
        raise ValueError("inconsistent frame or ends_pause trajectory")
    _, ta = critic_paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rewards,
        tr.a,
        tr.state_combat,
        tr.ends_pause,
    )
    adv, tb = critic_paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rewards,
        tr.b,
        tr.state_combat,
        tr.ends_pause,
    )
    weights = pause_zero_weights(tr.frames, tr.state_combat)
    return adv, ta, tb, weights


def _validated_monotonic_credit(seq, terminal_val, expected_len, label):
    if len(seq) != expected_len:
        raise ValueError(f"inconsistent {label} trajectory length")
    term = natural(terminal_val)
    vals = [natural(c) for c in seq]
    if vals[0] != 0 or any(b < a for a, b in pairwise(vals)) or vals[-1] != term:
        raise ValueError(f"invalid {label} trajectory")
    return vals, term


def _episode_ef_rc_rewards(
    tr, *, scale=MACRO_ECON_SCALE, include_crew_credit=False, include_survival_economy_credits=False
):
    use_crew_credit = include_crew_credit or include_survival_economy_credits
    if not tr.rewards or len(tr.state_combat) != len(tr.rewards):
        raise ValueError("inconsistent full-game trajectory")
    if use_crew_credit:
        _validate_tactical_bouts(tr.survival_bouts, tr.state_combat)
    else:
        validate_survival_bouts(tr.survival_bouts, tr.state_combat)
    validate_macro_segments(tr.macro_segments, tr.state_combat)
    if (
        len(tr.equipment) != len(tr.rewards)
        or len(tr.fuel) != len(tr.rewards)
        or len(tr.repair_credit) != len(tr.rewards)
    ):
        raise ValueError("inconsistent equipment, fuel or repair_credit trajectory length")
    if START_VALUE + sum(round(r * 2000) for r in tr.rewards[:-1]) != natural(tr.terminal_ship_value):
        raise ValueError("terminal ship value differs from episode rewards")
    term_equip = natural(tr.terminal_equipment)
    term_non_vital = natural(tr.terminal_non_vital)
    term_fuel = natural(tr.terminal_fuel)
    term_ef = term_equip + 3 * term_fuel
    if term_equip > term_non_vital or term_ef > term_non_vital or natural(tr.terminal_ship_value) - term_non_vital < 2:
        raise ValueError("invalid terminal ship breakdown")
    rc_seq, term_rc = _validated_monotonic_credit(
        tr.repair_credit, tr.terminal_repair_credit, len(tr.rewards), "repair_credit"
    )
    if use_crew_credit:
        cc_seq, term_cc = _validated_monotonic_credit(
            tr.crew_credit, tr.terminal_crew_credit, len(tr.rewards), "crew_credit"
        )
        if include_survival_economy_credits:
            mc_seq, term_mc = _validated_monotonic_credit(
                tr.missile_credit, tr.terminal_missile_credit, len(tr.rewards), "missile_credit"
            )
            sbc_seq, term_sbc = _validated_monotonic_credit(
                tr.shield_bubble_credit, tr.terminal_shield_bubble_credit, len(tr.rewards), "shield_bubble_credit"
            )
            term_ef_rc = term_ef + term_rc + term_cc + term_mc + term_sbc
            ef_rc = [
                natural(e) + 3 * natural(f) + rc + cc + mc + sbc
                for e, f, rc, cc, mc, sbc in zip(tr.equipment, tr.fuel, rc_seq, cc_seq, mc_seq, sbc_seq, strict=True)
            ]
        else:
            term_ef_rc = term_ef + term_rc + term_cc
            ef_rc = [
                natural(e) + 3 * natural(f) + rc + cc
                for e, f, rc, cc in zip(tr.equipment, tr.fuel, rc_seq, cc_seq, strict=True)
            ]
    else:
        term_ef_rc = term_ef + term_rc
        ef_rc = [natural(e) + 3 * natural(f) + c for e, f, c in zip(tr.equipment, tr.fuel, rc_seq, strict=True)]
    return equip_fuel_repair_step_rewards(
        ef_rc, terminal_ef_rc=term_ef_rc, terminal_ef=term_ef, outcome=tr.outcome, scale=scale
    )


def _macro_prog_survival_episode_chains(tr):
    ef_rc_rewards = _episode_ef_rc_rewards(tr)
    validate_survival_bout_o2(tr.survival_bout_o2, tr.survival_bouts)
    if (
        len(tr.frames) != len(tr.rewards)
        or not isinstance(tr.ends_pause, list)
        or len(tr.ends_pause) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.ends_pause)
    ):
        raise ValueError("inconsistent frame or ends_pause trajectory")
    if type(tr.max_sector) is not int or not 1 <= tr.max_sector <= 8:
        raise ValueError("invalid max_sector on trajectory")
    _, ta = macro_prog_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.a,
        tr.state_combat,
        tr.ends_pause,
    )
    adv, tb = macro_prog_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.b,
        tr.state_combat,
        tr.ends_pause,
    )
    weights = combat_only_pause_zero_weights(tr.frames, tr.state_combat)
    return adv, ta, tb, weights


def _macro_paced_survival_episode_chains(tr):
    ef_rc_rewards = _episode_ef_rc_rewards(tr, scale=MACRO_PACED_ECON_SCALE)
    validate_survival_bout_o2(tr.survival_bout_o2, tr.survival_bouts)
    if (
        len(tr.frames) != len(tr.rewards)
        or not isinstance(tr.ends_pause, list)
        or len(tr.ends_pause) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.ends_pause)
        or not isinstance(tr.accepted, list)
        or len(tr.accepted) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.accepted)
        or not isinstance(tr.act_names, list)
        or len(tr.act_names) != len(tr.rewards)
        or any(type(name) is not str or not name for name in tr.act_names)
    ):
        raise ValueError("inconsistent frame, ends_pause, accepted or act_names trajectory")
    if type(tr.max_sector) is not int or not 1 <= tr.max_sector <= 8:
        raise ValueError("invalid max_sector on trajectory")
    _, ta = macro_paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.a,
        tr.state_combat,
        tr.ends_pause,
        tr.act_names,
        tr.accepted,
    )
    adv, tb = macro_paced_survival_chains(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.b,
        tr.state_combat,
        tr.ends_pause,
        tr.act_names,
        tr.accepted,
    )
    weights = combat_only_pause_zero_weights(tr.frames, tr.state_combat)
    return adv, ta, tb, weights


def _tactical_survival_episode_chains(tr, *, paced=False, survival_economy=False):
    ef_rc_rewards = _episode_ef_rc_rewards(
        tr,
        scale=MACRO_PACED_ECON_SCALE,
        include_crew_credit=True,
        include_survival_economy_credits=survival_economy,
    )
    validate_survival_bout_o2(tr.survival_bout_o2, tr.survival_bouts)
    if (
        len(tr.frames) != len(tr.rewards)
        or not isinstance(tr.ends_pause, list)
        or len(tr.ends_pause) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.ends_pause)
        or not isinstance(tr.accepted, list)
        or len(tr.accepted) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.accepted)
        or not isinstance(tr.act_names, list)
        or len(tr.act_names) != len(tr.rewards)
        or any(type(name) is not str or not name for name in tr.act_names)
        or not isinstance(tr.unready_flags, list)
        or len(tr.unready_flags) != len(tr.rewards)
        or any(type(flag) is not bool for flag in tr.unready_flags)
        or not isinstance(tr.combat_snapshots, list)
        or len(tr.combat_snapshots) != len(tr.rewards)
    ):
        raise ValueError("inconsistent frame, ends_pause, accepted, act_names, unready_flags or combat_snapshots")
    if type(tr.max_sector) is not int or not 1 <= tr.max_sector <= 8:
        raise ValueError("invalid max_sector on trajectory")
    chain_fn = (
        survival_economy_chains if survival_economy else (paced_tactical_chains if paced else tactical_survival_chains)
    )
    _, ta = chain_fn(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.a,
        tr.state_combat,
        tr.frames,
        tr.ends_pause,
        tr.act_names,
        tr.accepted,
        tr.unready_flags,
        tr.combat_snapshots,
    )
    adv, tb = chain_fn(
        tr.survival_bouts,
        tr.survival_bout_o2,
        tr.macro_segments,
        ef_rc_rewards,
        tr.max_sector,
        tr.b,
        tr.state_combat,
        tr.frames,
        tr.ends_pause,
        tr.act_names,
        tr.accepted,
        tr.unready_flags,
        tr.combat_snapshots,
    )
    if survival_economy:
        weights = macro_seg_inv_weights(tr.frames, tr.state_combat, tr.macro_segments)
    else:
        weights = combat_only_pause_zero_weights(tr.frames, tr.state_combat)
    return adv, ta, tb, weights


def _critic_weighted_episode_chains(
    tr, *, macro_prog, macro_paced, tactical=False, paced_tactical=False, survival_economy=False
):
    if survival_economy:
        return _tactical_survival_episode_chains(tr, survival_economy=True)
    if paced_tactical:
        return _tactical_survival_episode_chains(tr, paced=True)
    if tactical:
        return _tactical_survival_episode_chains(tr, paced=False)
    if macro_paced:
        return _macro_paced_survival_episode_chains(tr)
    if macro_prog:
        return _macro_prog_survival_episode_chains(tr)
    return _critic_paced_survival_episode_chains(tr)


def _balance_macro_state_weights(combat, critic_weights):
    n = len(combat)
    n_combat = int(combat.sum().item())
    n_macro = int((~combat).sum().item())
    macro_weight = min(1.0, n_combat / max(1, n_macro)) if n_combat > 0 else 1.0
    macro_fill = torch.full((n,), macro_weight, dtype=torch.float32)
    sample_weights = torch.where(combat, torch.ones(n, dtype=torch.float32), macro_fill)
    balanced_critic = torch.where(combat, critic_weights, critic_weights * macro_fill)
    return sample_weights, balanced_critic, macro_weight


def collect_update(
    net,
    episodes,
    draws,
    *,
    decisions,
    episode_limit,
    timers,
    on_wave,
    update=None,
    temperature=1.0,
    zero_actor_baseline=False,
    actor_baseline_scrap=None,
    elapsed_actor=False,
    clear_settlement=False,
    bout_settlement=False,
    survival_settlement=False,
    paced_survival_settlement=False,
    critic_paced_survival_settlement=False,
    macro_prog_survival_settlement=False,
    macro_paced_survival_settlement=False,
    tactical_survival_settlement=False,
    paced_tactical_settlement=False,
    survival_economy_settlement=False,
):
    _resolve_settlement_options(
        net,
        train=update is not None,
        zero_actor_baseline=zero_actor_baseline,
        actor_baseline_scrap=actor_baseline_scrap,
        elapsed_actor=elapsed_actor,
        clear_settlement=clear_settlement,
        bout_settlement=bout_settlement,
        survival_settlement=survival_settlement,
        paced_survival_settlement=paced_survival_settlement,
        critic_paced_survival_settlement=critic_paced_survival_settlement,
        macro_prog_survival_settlement=macro_prog_survival_settlement,
        macro_paced_survival_settlement=macro_paced_survival_settlement,
        tactical_survival_settlement=tactical_survival_settlement,
        paced_tactical_settlement=paced_tactical_settlement,
        survival_economy_settlement=survival_economy_settlement,
    )
    episodes = list(episodes)
    if not episodes:
        raise ValueError("a full-game cohort needs at least one episode")
    with ExitStack() as resources:
        for ep in episodes:
            resources.enter_context(ep)
        store = FrameFile(resources.enter_context(TemporaryFile())) if update else None
        collector = Collector(
            net, draws, train=update is not None, temperature=temperature, timers=timers, frames=store
        )
        collector.start(episodes)
        while collector.active:
            n, rows = collector.wave(decisions, episode_limit)
            on_wave(n, rows)
        if update:
            batch = collector.batch(
                zero_actor_baseline=zero_actor_baseline,
                actor_baseline_scrap=actor_baseline_scrap,
                elapsed_actor=elapsed_actor,
                clear_settlement=clear_settlement,
                bout_settlement=bout_settlement,
                survival_settlement=survival_settlement,
                paced_survival_settlement=paced_survival_settlement,
                critic_paced_survival_settlement=critic_paced_survival_settlement,
                macro_prog_survival_settlement=macro_prog_survival_settlement,
                macro_paced_survival_settlement=macro_paced_survival_settlement,
                tactical_survival_settlement=tactical_survival_settlement,
                paced_tactical_settlement=paced_tactical_settlement,
                survival_economy_settlement=survival_economy_settlement,
            )
            start = time.perf_counter()
            update(batch)
            timers["ppo_update"] += time.perf_counter() - start
        return collector.results
