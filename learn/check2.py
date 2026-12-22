"""Game-free machinery for a paired comparison on common single-fight starts."""

import copy
import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Integral
from time import perf_counter
from typing import Protocol, TypedDict

import numpy as np
import torch

from learn import ppo
from learn.layout import Frame
from learn.model import Hidden, PackedHidden, PackedSeen, Seen, hide, see, spread


class Info(TypedDict, total=False):
    sim_frames: int
    win: bool | None
    reason: str


class Episode(Protocol):
    def reset(self) -> Frame | tuple[Frame | None, Info] | None: ...
    def step(self, pick: int) -> tuple[Frame | None, float, Info]: ...


class InsufficientDecisionsError(ValueError):
    """The scheduled starts ended before supplying the fixed decision budget."""


def _count(value, minimum):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum


def _reset(episode):
    return _start_info(episode.reset())


def _start_info(start):
    return start if isinstance(start, tuple) else (start, {})


@contextmanager
def _pending_workers(episodes):
    try:
        yield
    except BaseException:
        for episode in episodes:
            close = getattr(episode, "close", None)
            if close is not None:
                close()
        raise


def _reset_all(episodes):
    if all(hasattr(e, "send_reset") and hasattr(e, "recv_reset") for e in episodes):
        with _pending_workers(episodes):
            for e in episodes:
                e.send_reset()
            starts = [e.recv_reset() for e in episodes]
        return [_start_info(start) for start in starts]
    return [_reset(e) for e in episodes]


def _step_round(episodes, turns, picks):
    if all(hasattr(episodes[i], "send_step") and hasattr(episodes[i], "recv_step") for i in turns):
        with _pending_workers(episodes):
            for i, pick in zip(turns, picks, strict=True):
                episodes[i].send_step(pick)
            for i in turns:
                yield episodes[i].recv_step()
    else:
        for i, pick in zip(turns, picks, strict=True):
            yield episodes[i].step(pick)


def value_summary(values: torch.Tensor) -> dict[str, float]:
    """Summary statistics of value predictions (finite float64 reductions for per-update and endpoint logging)."""
    flat = values.detach().reshape(-1).to(dtype=torch.float64)
    if not flat.numel() or not torch.isfinite(flat).all():
        raise FloatingPointError("nonfinite value predictions")
    return {
        "v_b_mean": float(flat.mean()),
        "v_b_std": float(flat.std(unbiased=False)),
        "v_b_min": float(flat.min()),
        "v_b_max": float(flat.max()),
        "v_b_abs_mean": float(flat.abs().mean()),
        "v_b_frac_calibrated": float(((flat >= -1.10) & (flat <= 1.10)).to(dtype=torch.float64).mean()),
    }


@dataclass(frozen=True)
class PairedBatch:
    """Rows follow collection order. Each entry of prefix_lengths describes one scheduled start."""

    seen: Seen | PackedSeen
    hidden: Hidden | PackedHidden
    picks: torch.Tensor
    logs: torch.Tensor
    rewards: torch.Tensor
    advantage: torch.Tensor
    target_a: torch.Tensor
    target_b: torch.Tensor
    completed: int
    wins: int
    truncated: int
    sim_frames: int
    prefix_lengths: tuple[int, ...]
    estimate_a_mse: float | None
    estimate_b_mse: float | None
    unstarted: int = 0
    start_reasons: tuple[str, ...] = ()
    v_b_mean: float | None = None
    v_b_std: float | None = None
    v_b_min: float | None = None
    v_b_max: float | None = None
    v_b_abs_mean: float | None = None
    v_b_frac_calibrated: float | None = None
    no_enemy_ship_frames: int = 0
    sample_weights: torch.Tensor | None = None
    critic_weights: torch.Tensor | None = None

    def to(self, device):
        return replace(
            self,
            **{
                name: value.to(device)
                for name, value in vars(self).items()
                if isinstance(value, (Seen, Hidden, PackedSeen, PackedHidden, torch.Tensor))
            },
        )


def _sample(scores, seen, draws, *, normalized=False):
    logs = scores.masked_fill(~seen.offered, float("-inf")) if normalized else spread(scores, seen.offered)[0]
    picks = torch.multinomial(logs.exp().cpu(), 1, generator=draws).to(scores.device)
    return picks.flatten(), logs.gather(1, picks).flatten()


def check_visible_eval_frame(frame):
    """Reject concrete Frames with hidden state and Frame subclasses whose accessors may read hidden.

    Non-Frame proxy objects (such as hidden-read test traps) are left untouched without reading `.hidden`.
    """
    if isinstance(frame, Frame):
        if type(frame) is not Frame:
            raise ValueError(f"evaluation requires plain Frame instances, got subclass {type(frame).__name__}")
        if object.__getattribute__(frame, "hidden") is not None:
            raise ValueError("evaluation received a frame with hidden state")


def _terminal_win(frame, info):
    return frame is None and info.get("win") is True


def time_step_advantages(rewards, values, ends, last, advances, gamma, lam):
    """Single-fight GAE over [time, ...slots]. Only decisions that advance game time decay the trace."""
    if not (math.isfinite(gamma) and math.isfinite(lam)):
        raise ValueError("gamma and lam must be finite")
    if advances.dtype is not torch.bool:
        raise ValueError("advances must be boolean")
    if (
        rewards.ndim == 0
        or not (rewards.shape == values.shape == ends.shape == advances.shape)
        or last.shape != rewards.shape[1:]
    ):
        raise ValueError("inconsistent time-step GAE shapes")
    out = torch.zeros_like(rewards)
    ahead, carried = last, torch.zeros_like(last)
    for t in reversed(range(len(rewards))):
        open_ = 1.0 - ends[t].float()
        step_ahead = torch.where(advances[t], gamma * ahead, ahead)
        delta = rewards[t] + step_ahead * open_ - values[t]
        step_carry = torch.where(advances[t], gamma * lam * open_ * carried, open_ * carried)
        carried = delta + step_carry
        out[t], ahead = carried, values[t]
    return out, out + values


def _prefix_targets(rewards, estimates, terminal, boundary, gamma, lam, advances):
    ends = torch.zeros_like(rewards, dtype=torch.bool)
    ends[-1] = terminal
    return time_step_advantages(rewards, estimates, ends, boundary, advances, gamma, lam)


@torch.no_grad()
def collect_paired_batch(
    net,
    episodes: Sequence[Episode],
    *,
    decisions: int,
    horizon: int,
    draws: torch.Generator,
    gamma=1.0,
    lam=0.95,
    record_v_b=False,
) -> PairedBatch:
    n = len(episodes)
    if not (_count(decisions, 1) and _count(horizon, 1) and 1 <= n <= decisions <= n * horizon):
        raise ValueError("need 1 <= starts <= decisions <= starts * horizon")
    if not (math.isfinite(gamma) and math.isfinite(lam)):
        raise ValueError("gamma and lam must be finite")
    device = ppo._device(net)
    starts = _reset_all(episodes)
    frames = [frame for frame, _ in starts]
    prefixes = [[] for _ in episodes]
    visible, hidden, picked, logged, estimated, graded, rewards = [], [], [], [], [], [], []
    advances = []
    wins = sim_frames = 0
    for _ in range(horizon):
        turns = [i for i, frame in enumerate(frames) if frame is not None][: decisions - len(rewards)]
        if not turns:
            break
        round_frames = [frames[i] for i in turns]
        seen = see(round_frames, net.schema).to(device)
        told = hide(round_frames, net.schema).to(device)
        scores, a, b = net(seen, told)
        picks, logs = _sample(scores, seen, draws, normalized=getattr(net, "two_stage", False))
        visible.append(seen)
        hidden.append(told)
        picked.append(picks)
        logged.append(logs)
        estimated.append(a)
        graded.append(b)
        for i, result in zip(turns, _step_round(episodes, turns, picks.tolist()), strict=True):
            frames[i], reward, info = result
            step_frames = info["sim_frames"]
            if not _count(step_frames, 0):
                raise ValueError("sim_frames must be a nonnegative integer")
            prefixes[i].append(len(rewards))
            rewards.append(reward)
            advances.append(step_frames > 0)
            sim_frames += step_frames
            wins += int(_terminal_win(frames[i], info))
    if len(rewards) != decisions:
        raise InsufficientDecisionsError(f"collected {len(rewards)} of {decisions} decisions from {n} starts")
    r = torch.tensor(rewards, dtype=torch.float32, device=device)
    adv = torch.tensor(advances, dtype=torch.bool, device=device)
    a, b = torch.cat(estimated), torch.cat(graded)
    gain, target_a, target_b = (torch.empty_like(r) for _ in range(3))
    errors_a, errors_b = [], []
    completed = 0
    start_reasons = []
    for rows, frame, (_, start_info) in zip(prefixes, frames, starts, strict=True):
        if not rows:
            if frame is None:
                start_reasons.append(str(start_info.get("reason", "")))
            continue
        terminal = frame is None
        last_a = 0.0 if terminal else ppo.expected(net, frame)
        last_b = 0.0 if terminal else ppo.graded(net, frame)
        prefix = r[rows]
        prefix_advances = adv[rows]
        _, target_a[rows] = _prefix_targets(
            prefix, a[rows], terminal, r.new_tensor(last_a), gamma, lam, prefix_advances
        )
        gain[rows], target_b[rows] = _prefix_targets(
            prefix, b[rows], terminal, r.new_tensor(last_b), gamma, lam, prefix_advances
        )
        if terminal:
            completed += 1
            # lambda=1 with a zero baseline gives each decision's realized discounted return.
            returns, _ = _prefix_targets(
                prefix, torch.zeros_like(prefix), True, r.new_zeros(()), gamma, 1.0, prefix_advances
            )
            errors_a.append((returns - a[rows]).square())
            errors_b.append((returns - b[rows]).square())
    return PairedBatch(
        Seen.join(visible),
        Hidden.join(hidden),
        torch.cat(picked),
        torch.cat(logged),
        r,
        gain,
        target_a,
        target_b,
        completed,
        wins,
        n - completed - len(start_reasons),
        sim_frames,
        tuple(map(len, prefixes)),
        float(torch.cat(errors_a).mean()) if errors_a else None,
        float(torch.cat(errors_b).mean()) if errors_b else None,
        unstarted=len(start_reasons),
        start_reasons=tuple(start_reasons),
        **(value_summary(b) if record_v_b else {}),
    )


def update_paired(
    net,
    optimizers,
    batch: PairedBatch,
    settings: ppo.Settings,
    draws: torch.Generator,
    *,
    grader_draws: torch.Generator | None = None,
    grader_only: bool = False,
) -> dict:
    device = ppo._device(net)
    if (
        batch.picks.device != device
        or getattr(batch.seen, "device", device) != device
        or getattr(batch.hidden, "device", device) != device
        or (torch.is_tensor(batch.sample_weights) and batch.sample_weights.device != device)
        or (torch.is_tensor(batch.critic_weights) and batch.critic_weights.device != device)
    ):
        batch = batch.to(device)
    return ppo.update_targets(
        net,
        optimizers,
        batch,
        settings,
        draws,
        batch.advantage,
        batch.target_a,
        batch.target_b,
        grader_draws=grader_draws,
        diagnostics=True,
        grader_only=grader_only,
    )


@dataclass(frozen=True)
class EpisodeResult:
    win: bool | None
    reason: str
    decisions: int
    sim_frames: int
    reward: float
    estimate_a_mse: float | None


@torch.no_grad()
def evaluate_episode(net, episode: Episode, *, greedy=True, draws=None) -> EpisodeResult:
    """Evaluate to termination using only the visible view (see/best/expected never inspect hidden)."""
    if not greedy and draws is None:
        raise ValueError("sampled evaluation requires a generator")
    if getattr(getattr(episode, "spec", None), "expose_hidden", False):
        raise ValueError("evaluation requires a visible-only episode")
    frame, start_info = _reset(episode)
    if frame is None and start_info.get("win") is False:
        return EpisodeResult(False, start_info["reason"], 0, start_info["sim_frames"], 0.0, None)
    if frame is None:
        raise ValueError("episode ended before first decision")
    estimates, rewards = [], []
    sim_frames = 0
    while frame is not None:
        check_visible_eval_frame(frame)
        estimates.append(ppo.expected(net, frame))
        if greedy:
            pick = ppo.best(net, frame)
        else:
            seen = see([frame], net.schema).to(ppo._device(net))
            pick = int(_sample(net.scores(seen), seen, draws, normalized=getattr(net, "two_stage", False))[0].item())
        frame, reward, info = episode.step(pick)
        step_frames = info.get("sim_frames", 0)
        if not _count(step_frames, 0):
            raise ValueError("sim_frames must be a nonnegative integer")
        rewards.append(reward)
        sim_frames += step_frames
    returns = np.cumsum(rewards[::-1])[::-1]
    return EpisodeResult(
        info.get("win"),
        info.get("reason", ""),
        len(rewards),
        sim_frames,
        sum(rewards),
        float(np.mean(np.square(returns - estimates))),
    )


@dataclass(frozen=True)
class StepTrial:
    seed: int
    first_step_moved: float | None
    accepted_moved: float | None
    shortened: bool
    first_step_shortened: bool
    rolled_back: bool
    steps: int
    share: float | None
    score_delta: float | None
    finite: bool
    wall_s: float
    error: str = ""
    grad_norm_picker: float | None = None
    grad_norm_grader: float | None = None


@dataclass(frozen=True)
class RateResult:
    rate: float
    trials: tuple[StepTrial, ...]
    shortened_count: int
    first_step_shortened_count: int
    passes: bool


@dataclass(frozen=True)
class StepSizeResult:
    selected: float | None
    rates: tuple[RateResult, ...]


@torch.no_grad()
def _scores(net, seen):
    if isinstance(seen, PackedSeen):
        seen = seen.materialize()
    return net.scores(seen)[seen.offered].clone()


def _trial(base, batch, settings, seed):
    net = copy.deepcopy(base)
    batch = batch.to(ppo._device(net))
    started = perf_counter()
    before = _scores(net, batch.seen)
    try:
        report = update_paired(
            net,
            ppo.make_optimizers(net, settings),
            batch,
            settings,
            torch.Generator().manual_seed(seed),
        )
    except FloatingPointError as error:
        return StepTrial(
            seed, None, None, False, False, False, 0, None, None, False, perf_counter() - started, str(error)
        )
    change = float((_scores(net, batch.seen) - before).abs().max())
    finite = (
        all(math.isfinite(v) for v in report.values())
        and math.isfinite(change)
        and all(torch.isfinite(p).all().item() for p in net.parameters())
    )
    return StepTrial(
        seed,
        report["first_step_moved"],
        report["accepted_moved"],
        report["shortened"],
        report["steps"] == 1 and report["shortened"],
        report["rolled_back"],
        report["steps"],
        report["share"],
        change,
        finite,
        perf_counter() - started,
        grad_norm_picker=report["grad_norm_picker"],
        grad_norm_grader=report["grad_norm_grader"],
    )


def _passes_trial(trial, bound):
    return (
        trial.finite
        and not trial.rolled_back
        and trial.score_delta > 0
        and (bound is None or trial.accepted_moved <= bound)
    )


def diagnose_step_size(
    make_case, *, rates=(3e-4, 3e-3), seeds=range(20), settings_template=None, max_shortened=2
) -> StepSizeResult:
    settings = settings_template or ppo.Settings()
    rates, seeds = tuple(rates), tuple(seeds)
    if not rates or any(not math.isfinite(r) or r <= 0 for r in rates) or len(set(rates)) != len(rates):
        raise ValueError("need distinct positive finite learning rates")
    if not seeds or len(set(seeds)) != len(seeds) or not _count(max_shortened, 0):
        raise ValueError("need distinct seeds and a nonnegative shortening budget")
    records = {rate: [] for rate in rates}
    for seed in seeds:
        net, batch = make_case(seed)
        for rate in rates:
            records[rate].append(_trial(net, batch, replace(settings, rate=rate, grader_epochs=0), seed))
    results = []
    for rate, trials in records.items():
        shortened = sum(t.shortened for t in trials)
        first_shortened = sum(t.first_step_shortened for t in trials)
        passes = first_shortened <= max_shortened and all(_passes_trial(t, settings.furthest) for t in trials)
        results.append(RateResult(rate, tuple(trials), shortened, first_shortened, passes))
    return StepSizeResult(max((r.rate for r in results if r.passes), default=None), tuple(results))


@dataclass(frozen=True)
class PairedWinResult:
    rate_a: float
    rate_b: float
    mean_diff: float
    wins_a: int
    wins_b: int
    denominator: int  # per arm
    parents_improved: int
    parents_worse: int
    cells_improved: int
    cells_worse: int
    lower_bound: float
    upper_bound: float
    passes: bool
    conditional_notes: tuple[str, ...]


def _passes_wins(faults_a, faults_b, r, p, min_pairs, min_parents, bounds, delta):
    lower, _upper = bounds
    return faults_a == 0 and faults_b == 0 and r >= min_pairs and p >= min_parents and lower > delta


def evaluate_paired_wins(
    wins_a,
    wins_b,
    *,
    delta=0.0,
    faults_a=0,
    faults_b=0,
    replicates=10_000,
    seed=0,
    confidence=0.95,
    min_pairs=5,
    min_parents=10,
) -> PairedWinResult:
    a, b = np.asarray(wins_a), np.asarray(wins_b)
    if a.shape != b.shape or a.ndim != 3 or not a.size:
        raise ValueError("wins require matching nonempty (replicate, parent, branch) arrays")
    if not all(x.dtype.kind in "buif" and np.isin(x, (0, 1)).all() for x in (a, b)):
        raise ValueError("wins must be binary")
    if not (_count(faults_a, 0) and _count(faults_b, 0) and _count(replicates, 1)):
        raise ValueError("need nonnegative integer fault counts and a positive integer bootstrap count")
    if not (_count(min_pairs, 2) and _count(min_parents, 2)):
        raise ValueError("min_pairs and min_parents must be integers of at least 2")
    if not (math.isfinite(delta) and 0 < confidence < 1):
        raise ValueError("need a finite margin and confidence strictly between zero and one")
    r, p, branches = a.shape
    counts = b.sum(axis=2, dtype=np.int64) - a.sum(axis=2, dtype=np.int64)
    diff = counts / branches
    parents = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    boot = np.empty(replicates)
    for i in range(replicates):
        rows = rng.integers(r, size=r)
        cols = rng.integers(p, size=p)
        boot[i] = diff[np.ix_(rows, cols)].mean()
    lower, upper = map(float, np.quantile(boot, (1 - confidence, confidence)))
    notes = []
    if r == 1:
        notes.append("Conditional on a single trained pair.")
    if p == 1:
        notes.append("Conditional on a single parent encounter.")
    if r < min_pairs:
        notes.append(f"Below minimum design floor: trained pairs {r} < {min_pairs}.")
    if p < min_parents:
        notes.append(f"Below minimum design floor: parents {p} < {min_parents}.")
    passes = _passes_wins(faults_a, faults_b, r, p, min_pairs, min_parents, (lower, upper), delta)
    return PairedWinResult(
        float(a.mean()),
        float(b.mean()),
        float(diff.mean()),
        int(a.sum()),
        int(b.sum()),
        a.size,
        int((parents > 0).sum()),
        int((parents < 0).sum()),
        int((counts > 0).sum()),
        int((counts < 0).sum()),
        lower,
        upper,
        passes,
        tuple(notes),
    )
