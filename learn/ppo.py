"""The learning method: PPO (Schulman et al. 2017) with the advantage estimate of GAE (Schulman et al.
2015) over frames (learn/layout.py).

An environment here is anything with
    reset(seed) -> Frame            start a run from a seed
    step(pick)  -> (Frame, reward)  answer with a candidate's place; the Frame is None when the run ended
    worth                           the worth of the state it is in now (LEARNING.md 6), 0.0 if it has none
A run that ends has ended: at a limit too (the owner's decision: a limit reached is a loss, with what is
left of it shown in the observation), so no value is carried over an end. A value is carried over only
where a collection stops in the middle of a run.

The picks are graded by estimate B (learn/model.py), which reads the hidden part: its advantages
grade the picker. Each estimate learns a target from its own collected values and the rewards. The advantage
from B is the one way from the hidden part to the picker, and it is the one the project allows. Inside an update
the two sides (the picker with estimate A; estimate B's own parts) have each an objective, a cut of the
gradient by its own size, and an optimizer of their own. On a run that does not fault, nothing of B's
but the grades reaches the picker's side, and B's side takes all its steps of an update wherever the
picker's side stops. A learns through the backbone shared with the picker. Their gradients are clipped
jointly, and the picker's movement bound stops or shortens both parts' step. These couplings are intended.
A non-finite target_a or target_b stops the update before either optimizer takes its first step.
A fault is the exception, and is meant: a part of the objective or a gradient of
either side that is not a finite number stops the run there, before either side steps on that batch.
So a fault on B's side, which the hidden part can cause, ends the picker's steps as well.

The reward learned from is the reward plus the gain in worth: r + gamma * worth(after) - worth(before),
with the worth of an ended run taken as 0 (Ng et al. 1999). Over a run, the gains discounted like the
rewards (the gain after decision t times gamma^t) add up to minus the worth at the start, whatever is
picked; without discount (gamma = 1) the plain sum does.

A frame is turned into tensors at the decision it is scored at, and those tensors are what the update
learns from: nothing an environment does to its storage afterwards changes what a pick was made from.

Same seed and settings, same numbers (move_chunk can change floating-point reduction order).
Every draw comes from a generator made from the seed, and `train` refuses to
run unless `pin` has held the thread count and refused operations whose result depends on timing. The
seeds of a collector are used once within that collector. Across jobs and restarts, that no seed is used
twice has to be held by the allocation of seeds (ftlenv/seeds.py), which has no part for training yet.

One update may move the picks of its collection only so far (Settings.furthest): a step of the picker's
side that moves them further is shortened until it does not, and is that side's last step of the update.
After a shortened step the picker's optimizer holds what it holds after the whole step: it has seen that
gradient. A step that no shortening brings within the bound is taken back, weights and optimizer both,
as if it had never been tried. PPO's clip does none of this. It takes away the gradient of a pick whose
ratio has left the range, and cannot shorten the step that took it out.

A number that is not a number is a fault and is not passed on: an update raises when a part of its
objective or the gradient of a side is not finite (a finite loss can have a gradient that is not),
before any step on that batch; `best` raises when a score is not finite; and a measure of movement that
is not finite, of either sign, counts as beyond the bound.

What check 1 found, and why the bound is there. The problem is the one of three picks (probes.Unseen).
Every count is of checkpoints, ten updates apart over 300 updates, at which fewer than 95 of 100 fresh
whole runs were right after the problem had first been solved (scratch traces on this Mac,
at commit 28aa72e, before A's target was separated from B's,
unless said otherwise, not kept in the repository; tests_train holds what is checked on
every run).

- Without the bound a solved problem was unlearned, one of its three states at a time: 27 of 90
  checkpoints over training seeds 0 to 2. Traced update by update on seed 0, on an earlier form of this
  code: once nearly every pick is right, the estimate has learned the reward and the advantage of a
  right pick is near zero, so the only large advantages of a collection are those of its rare wrong
  picks (3 of 128, each -1). Adam divides a gradient by its recent size, so after a quiet stretch those
  three move every weight by as much as the rate allows. Through the embedding of the kind of request,
  the push against "this request in that state" lands on the state in which the same request is the
  right one: its probability fell from 0.997 to 0.205 in one update.
- Controls on the same three seeds, without the bound. Neither estimate taught, so that advantages
  never become small: 0 of 90. No entropy: 47 of 87. Estimate A's loss kept out of the shared parts:
  53 of 89. Advantages centred and scaled within each batch, which makes the near-zero ones large:
  51 of 86. AMSGrad: 4 of 90. Adam's eps at 1e-5: 6 of 90. A third of the rate: 6 of 90. Plain gradient
  descent at a rate of 0.1: 3 of 82.
- With the bound: 0 of 178 over training seeds 0 to 5, and 0 of 180 with advantages centred and scaled.
  The other six problems of picks: 0 of 540 over seeds 0 to 2. An earlier form of the bound, which ended
  the update after the step that went too far and left that step as long as it was, had 2 of 177
  (measured before the two sides of an update were parted).

Not shown: that the game has this at all (whether its advantages become small in this way is untested);
what bound suits it; what the bound costs there (after every step of the picker's side, a pass over the
whole collection and a copy of that side's weights and of what its optimizer holds); whether advantages
should be centred and scaled there. They are not here: the problems are learned without it, and nothing
above is a reason to add it or a reason against it once the bound is there."""

import copy
import hashlib
import math
import os
from dataclasses import dataclass, fields, replace
from itertools import count

import torch

from learn.model import Hidden, PackedSeen, Seen, _flat_entropy_parts, hide, see, spread


@dataclass(frozen=True)
class Settings:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    batches: int = 4
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    rate: float = 3e-3
    largest_step: float = 0.5  # the gradient's norm is cut to this
    steps: int = 16  # decisions collected from each environment between two updates
    # How far one update may move the picks of its collection from where they were when collected (the
    # mean fall of the log-probability of what was picked, an estimate of the KL divergence). A step of
    # the picker's side that moves them further is shortened until it does not, and is that side's last
    # of the update. None: no such bound.
    furthest: float | None = 0.02
    move_chunk: int | None = None
    grader_epochs: int = 0  # extra passes over the collection for estimate B alone
    critic_warmup_updates: int = 0  # initial updates that train estimate B alone without touching the picker
    separate_va_clip: bool = False
    decouple_clip: bool = False
    entropy_pk_detached: bool = False
    micro_chunk: int | None = None
    grader_rate: float | None = None
    macro_grader_rate: float | None = None

    def __post_init__(self):
        if isinstance(self.grader_epochs, bool) or not isinstance(self.grader_epochs, int) or self.grader_epochs < 0:
            raise ValueError("grader_epochs must be a non-negative integer")
        if (
            isinstance(self.critic_warmup_updates, bool)
            or not isinstance(self.critic_warmup_updates, int)
            or self.critic_warmup_updates < 0
        ):
            raise ValueError("critic_warmup_updates must be a non-negative integer")
        if type(self.separate_va_clip) is not bool:
            raise ValueError("separate_va_clip must be a bool")
        if type(self.decouple_clip) is not bool:
            raise ValueError("decouple_clip must be a bool")
        if type(self.entropy_pk_detached) is not bool:
            raise ValueError("entropy_pk_detached must be a bool")
        _positive_chunk(self.move_chunk, "move chunk")
        _positive_chunk(self.micro_chunk, "micro chunk")
        _validate_grader_rate(self.grader_rate, "grader_rate")
        _validate_grader_rate(self.macro_grader_rate, "macro_grader_rate")


def _validate_grader_rate(grader_rate, name="grader_rate"):
    if grader_rate is not None and (
        isinstance(grader_rate, bool)
        or not isinstance(grader_rate, (int, float))
        or not math.isfinite(grader_rate)
        or grader_rate <= 0
    ):
        raise ValueError(f"{name} must be a positive finite float")


def _positive_chunk(chunk, label="move chunk"):
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0):
        raise ValueError(f"{label} must be positive")


def _require_collection(collected):
    if not len(collected.picks) or not collected.rewards.numel():
        raise ValueError("empty collection")


def _validate_row_weights(weights, size, name, *, device=None):
    if (
        not torch.is_tensor(weights)
        or weights.ndim != 1
        or len(weights) != size
        or weights.dtype is torch.bool
        or not weights.is_floating_point()
    ):
        raise ValueError(f"{name} must be a 1-D finite positive float tensor")
    if not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
        raise ValueError(f"{name} must be positive and finite")
    return weights.to(device) if (device is not None and weights.device != device) else weights


def _sample_weights(collected, size, *, device=None):
    weights = getattr(collected, "sample_weights", None)
    if weights is None:
        return None
    return _validate_row_weights(weights, size, "sample_weights", device=device)


def _critic_weights(collected, size, *, device=None):
    weights = getattr(collected, "critic_weights", None)
    if weights is None:
        return _sample_weights(collected, size, device=device)
    return _validate_row_weights(weights, size, "critic_weights", device=device)


def _device(net):
    parameter = next(net.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


def _cuda_flags():
    return (
        (torch.backends.cudnn, "benchmark", False),
        (torch.backends.cudnn, "deterministic", True),
        (torch.backends.cuda.matmul, "allow_tf32", False),
        (torch.backends.cudnn, "allow_tf32", False),
    )


def pin():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    for backend, flag, value in _cuda_flags():
        if hasattr(backend, flag):
            setattr(backend, flag, value)


def pinned(device=None):
    """One thread, and an operation whose result depends on timing is refused: a warning in its place
    (warn_only) is not a refusal."""
    return (
        torch.get_num_threads() == 1
        and torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and (
            device is None
            or torch.device(device).type != "cuda"
            or (
                os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")
                and all(getattr(backend, flag, None) == value for backend, flag, value in _cuda_flags())
            )
        )
    )


def shaped(reward, before, after, ended, gamma):
    """The reward plus the gain in worth. The worth of an ended run is 0."""
    return reward + gamma * (0.0 if ended else after) - before


def advantages(rewards, values, ends, last, gamma, lam):
    """GAE. rewards, values, ends: [T, N], the reward after decision t, the estimate at decision t,
    whether the run ended with decision t. last: [N], the estimate at the decision after the last one
    collected. Returns the advantages and the value targets, both [T, N]."""
    out = torch.zeros_like(rewards)
    ahead, carried = last, torch.zeros_like(last)
    for t in reversed(range(len(rewards))):
        open_ = 1.0 - ends[t].float()
        delta = rewards[t] + gamma * ahead * open_ - values[t]
        carried = delta + gamma * lam * open_ * carried
        out[t], ahead = carried, values[t]
    return out, out + values


def losses(scores, offered, expected, graded, picks, logs, gain, target_a, target_b, settings):
    """The parts of the objective for one batch. "whole" is the picker's side: the picking loss, estimate
    A's loss by its weight, less the entropy by its weight. "grading" is estimate B's side, by itself.

    scores [B, C], expected [B] (estimate A) and graded [B] (estimate B) are the network's outputs now;
    offered [B, C] says which places are candidates; picks and logs [B] are the candidates picked at
    collection and their log-probabilities then; gain [B] is the advantage and each target is for its own estimate."""
    log, entropy = spread(scores, offered)
    ratio = (log.gather(1, picks.unsqueeze(-1)).squeeze(-1) - logs).exp()
    clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
    parts = {
        "picking": -torch.min(ratio * gain, clipped * gain).mean(),
        "expecting": (expected - target_a).pow(2).mean(),
        "grading": (graded - target_b).pow(2).mean(),
        "entropy": entropy.mean(),
    }
    parts["whole"] = (
        parts["picking"] + settings.value_weight * parts["expecting"] - settings.entropy_weight * parts["entropy"]
    )
    return parts


@dataclass(frozen=True)
class Collected:
    """T decisions from each of N environments, flattened in time-major order where 1-dimensional."""

    seen: object
    hidden: object
    picks: torch.Tensor
    logs: torch.Tensor
    expected: torch.Tensor  # estimate A at the decision
    last_expected: torch.Tensor  # estimate A at the collection boundary
    values: torch.Tensor  # estimate B at the decision
    rewards: torch.Tensor  # [T, N]
    ends: torch.Tensor  # [T, N]
    last: torch.Tensor  # [N]
    finished: tuple  # the plain (unshaped) return of every run that ended, in the order they ended

    def to(self, device):
        return replace(self, **{f.name: getattr(self, f.name).to(device) for f in fields(self) if f.name != "finished"})


class Collector:
    """Holds N environments in the middle of their runs. Every run starts from a seed used once."""

    def __init__(self, environments, seed):
        self.environments = environments
        self.seeds = count(seed)
        self.draws = torch.Generator().manual_seed(seed)
        self.frames = [environment.reset(next(self.seeds)) for environment in environments]
        self.returns = [0.0] * len(environments)

    def collect(self, net, steps, gamma):
        schema = net.schema
        device = _device(net)
        seen, hidden, picks, logs, values, rewards, ends, finished = [], [], [], [], [], [], [], []
        estimates = []
        for _ in range(steps):
            seen.append(see(self.frames, schema).to(device))
            hidden.append(hide(self.frames, schema).to(device))
            with torch.no_grad():
                scores, expected, graded = net(seen[-1], hidden[-1])
            log = log_probs(net, scores, seen[-1].offered)
            pick = torch.multinomial(log.exp().cpu(), 1, generator=self.draws).squeeze(-1).to(device)
            picks.append(pick)
            logs.append(log.gather(1, pick.unsqueeze(-1)).squeeze(-1))
            estimates.append(expected)
            values.append(graded)
            reward, end = self._step(pick.tolist(), gamma, finished)
            rewards.append(reward)
            ends.append(end)
        with torch.no_grad():
            _, last_expected, last = net(see(self.frames, schema).to(device), hide(self.frames, schema).to(device))
        return Collected(
            seen=Seen.join(seen),
            hidden=Hidden.join(hidden),
            picks=torch.cat(picks),
            logs=torch.cat(logs),
            expected=torch.cat(estimates),
            last_expected=last_expected,
            values=torch.cat(values),
            rewards=torch.stack(rewards).to(device),
            ends=torch.stack(ends).to(device),
            last=last,
            finished=tuple(finished),
        )

    def _step(self, picks, gamma, finished):
        rewards, ends = [], []
        for place, (environment, pick) in enumerate(zip(self.environments, picks, strict=True)):
            before = environment.worth
            frame, reward = environment.step(pick)
            self.returns[place] += reward
            ended = frame is None
            rewards.append(shaped(reward, before, 0.0 if ended else environment.worth, ended, gamma))
            ends.append(ended)
            if ended:
                finished.append(self.returns[place])
                self.returns[place] = 0.0
                frame = environment.reset(next(self.seeds))
            self.frames[place] = frame
        return torch.tensor(rewards), torch.tensor(ends)


DEFAULT_PACKED_MOVE_CHUNK = 256


def log_probs(net, scores, offered):
    """Exact per-candidate log-probabilities: single normalization for two_stage=True, spread() otherwise."""
    if getattr(net, "two_stage", False):
        return scores.masked_fill(~offered, float("-inf"))
    return spread(scores, offered)[0]


@torch.no_grad()
def moved(net, collected, chunk: int | None = None):
    """Mean fall in the chosen log probability. Reduce all rows together, including a short last chunk."""
    _positive_chunk(chunk)
    _require_collection(collected)

    device = _device(net)
    raw_weights = getattr(collected, "sample_weights", None)
    if (
        collected.picks.device != device
        or getattr(collected.seen, "device", device) != device
        or (torch.is_tensor(raw_weights) and raw_weights.device != device)
    ):
        collected = collected.to(device)
    weights = _sample_weights(collected, len(collected.picks), device=device)

    def falls(seen, picks, logs):
        log = log_probs(net, net.scores(seen), seen.offered)
        return logs - log.gather(1, picks.unsqueeze(-1)).squeeze(-1)

    effective_chunk = DEFAULT_PACKED_MOVE_CHUNK if (chunk is None and isinstance(collected.seen, PackedSeen)) else chunk
    if effective_chunk is None:
        all_falls = falls(collected.seen, collected.picks, collected.logs)
    else:
        rows = (slice(start, start + effective_chunk) for start in range(0, len(collected.picks), effective_chunk))
        all_falls = torch.cat([falls(collected.seen.take(r), collected.picks[r], collected.logs[r]) for r in rows])
    if weights is None:
        return float(all_falls.mean())
    w_d = weights.double()
    return float((w_d * all_falls.double()).sum() / w_d.sum())


HALVINGS = 6  # a step is shortened to no less than 1/64 of itself; past that it is taken back whole


@dataclass(frozen=True)
class Optimizers:
    """One optimizer for each side of the network, so that no state is shared between them."""

    picker: torch.optim.Optimizer
    grader: torch.optim.Optimizer


def optimizers(net, rate, *, grader_rate=None, macro_grader_rate=None):
    _validate_grader_rate(grader_rate, "grader_rate")
    _validate_grader_rate(macro_grader_rate, "macro_grader_rate")
    effective_grader_rate = rate if grader_rate is None else grader_rate
    if macro_grader_rate is not None and hasattr(net, "grader_groups"):
        combat_grd, macro_grd = net.grader_groups()
        if macro_grd:
            grader_opt = torch.optim.Adam(
                [
                    {"params": combat_grd, "lr": effective_grader_rate},
                    {"params": macro_grd, "lr": macro_grader_rate},
                ]
            )
        else:
            grader_opt = torch.optim.Adam(combat_grd, lr=effective_grader_rate)
    else:
        grader_opt = torch.optim.Adam(net.grader(), lr=effective_grader_rate)
    return Optimizers(torch.optim.Adam(net.picker(), lr=rate), grader_opt)


def make_optimizers(net, settings):
    if settings.macro_grader_rate is not None:
        return optimizers(
            net,
            settings.rate,
            grader_rate=settings.grader_rate,
            macro_grader_rate=settings.macro_grader_rate,
        )
    return optimizers(net, settings.rate, grader_rate=settings.grader_rate)


def clip(net, largest):
    """Cuts the gradient of each side to `largest`, each by its own size. Cut by one size together, the
    size of estimate B's gradient, which the hidden part decides, would set the length of the picker's
    step. A gradient that is not a finite number is refused here, before either side steps."""
    return (
        _clip_side("the picker's side", net.picker(), largest),
        _clip_side("estimate B's side", net.grader(), largest),
    )


def _clip_side(name, side, largest):
    size = torch.nn.utils.clip_grad_norm_(side, largest)
    if not torch.isfinite(size):
        raise FloatingPointError(f"the gradient of {name} is not a finite number: its size is {size.item()}")
    return size


def _grad_l2_norm(params):
    total = 0.0
    for parameter in params:
        if parameter.grad is not None:
            grad = parameter.grad.detach()
            if not torch.isfinite(grad).all():
                return float("nan")
            total += float(grad.double().pow(2).sum().item())
    return math.sqrt(total)


def _clip_grader(net, settings):
    largest = settings.largest_step
    if settings.decouple_clip:
        c_grd, m_grd = net.grader_groups()
        gn_c = float(_clip_side("combat estimate B's side", c_grd, largest)) if c_grd else 0.0
        gn_m = float(_clip_side("macro estimate B's side", m_grd, largest)) if m_grd else 0.0
        return math.hypot(gn_c, gn_m), gn_c, gn_m
    gn_grd = float(_clip_side("estimate B's side", net.grader(), largest))
    return gn_grd, None, None


def _clip_step(net, settings, *, picking, diagnostics):
    """Clip grader and picker (jointly, with separate V_A, or fully decoupled) before any optimizer steps."""
    largest = settings.largest_step
    has_groups = hasattr(net, "param_groups")
    if settings.decouple_clip:
        bb, pol, va_p, _ = net.param_groups()
        gn_bb = float(_clip_side("the picker's backbone", bb, largest)) if picking else 0.0
        gn_pol = float(_clip_side("the picker's policy head", pol, largest)) if picking else 0.0
        gn_va = float(_clip_side("estimate A's head", va_p, largest)) if picking else 0.0
        gn_grd, gn_c_grd, gn_m_grd = _clip_grader(net, settings)
        gn_pb = math.hypot(gn_bb, gn_pol)
        return {
            "picker": math.hypot(gn_pb, gn_va),
            "grader": gn_grd,
            "combat_grader": gn_c_grd,
            "macro_grader": gn_m_grd,
            "backbone": gn_bb,
            "policy_head": gn_pol,
            "pol_bb": gn_pb,
            "v_a_head": gn_va,
        }
    if settings.separate_va_clip:
        bb, pol, va_p, grd = net.param_groups()
        gn_bb = _grad_l2_norm(bb) if picking else 0.0
        gn_pol = _grad_l2_norm(pol) if picking else 0.0
        gn_pb = float(_clip_side("the picker's backbone and policy head", [*bb, *pol], largest)) if picking else 0.0
        gn_va = float(_clip_side("estimate A's head", va_p, largest)) if picking else 0.0
        gn_grd = float(_clip_side("estimate B's side", grd, largest))
        gn_picker = math.hypot(gn_pb, gn_va)
        return {
            "picker": gn_picker,
            "grader": gn_grd,
            "backbone": gn_bb,
            "policy_head": gn_pol,
            "pol_bb": gn_pb,
            "v_a_head": gn_va,
        }
    group_norms = {}
    if diagnostics and has_groups and picking:
        bb, pol, va_p, _ = net.param_groups()
        gn_bb, gn_pol, gn_va = _grad_l2_norm(bb), _grad_l2_norm(pol), _grad_l2_norm(va_p)
        group_norms = {
            "backbone": gn_bb,
            "policy_head": gn_pol,
            "pol_bb": math.hypot(gn_bb, gn_pol),
            "v_a_head": gn_va,
        }
    norms = clip(net, largest)
    if norms is None:
        return group_norms
    return {"picker": float(norms[0]), "grader": float(norms[1]), **group_norms}


def _chunk_objective(
    net,
    seen,
    hidden,
    picks,
    logs,
    gain,
    target_a,
    target_b,
    settings,
    *,
    diagnostics=False,
    norm_w=None,
    critic_norm_w=None,
):
    if getattr(net, "two_stage", False):
        pv = net.policy_and_values(seen, hidden)
        ratio = (pv.log_p.gather(1, picks.unsqueeze(-1)).squeeze(-1) - logs).exp()
        clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
        ent_row = pv.h_loss if settings.entropy_pk_detached else pv.h_total
        grade_sq = (pv.graded - target_b).pow(2)
        grading = (
            grade_sq.mean() if critic_norm_w is None else (grade_sq * critic_norm_w.to(dtype=grade_sq.dtype)).sum()
        )
        if norm_w is None:
            ent_loss = ent_row.mean()
            parts = {
                "picking": -torch.min(ratio * gain, clipped * gain).mean(),
                "expecting": (pv.expected - target_a).pow(2).mean(),
                "grading": grading,
                "entropy": pv.h_total.mean(),
            }
            h_kind = float(pv.h_kind.detach().mean().item())
            h_within = float(pv.h_within.detach().mean().item())
        else:
            w = norm_w.to(dtype=ratio.dtype)
            ent_loss = (ent_row * w).sum()
            parts = {
                "picking": -(torch.min(ratio * gain, clipped * gain) * w).sum(),
                "expecting": ((pv.expected - target_a).pow(2) * w).sum(),
                "grading": grading,
                "entropy": (pv.h_total * w).sum(),
            }
            w_d = norm_w.detach().double()
            h_kind = float((pv.h_kind.detach().double() * w_d).sum().item())
            h_within = float((pv.h_within.detach().double() * w_d).sum().item())
        _finite_loss("entropy", ent_loss)
        parts["whole"] = (
            parts["picking"] + settings.value_weight * parts["expecting"] - settings.entropy_weight * ent_loss
        )
        return parts, ratio.detach(), h_kind, h_within
    scores, expected, graded = net(seen, hidden)
    if norm_w is None:
        parts = losses(scores, seen.offered, expected, graded, picks, logs, gain, target_a, target_b, settings)
        if critic_norm_w is not None:
            grade_sq = (graded - target_b).pow(2)
            parts["grading"] = (grade_sq * critic_norm_w.to(dtype=grade_sq.dtype)).sum()
        h_kind = h_within = None
        with torch.no_grad():
            log, h_total = spread(scores, seen.offered)
            ratio = (log.gather(1, picks.unsqueeze(-1)).squeeze(-1) - logs).exp()
            if diagnostics and hasattr(net, "num_kinds") and hasattr(seen, "acts"):
                hk, hw = _flat_entropy_parts(log, h_total, seen.acts, seen.offered, net.num_kinds)
                h_kind, h_within = float(hk.mean().item()), float(hw.mean().item())
        return parts, ratio, h_kind, h_within
    log, h_total = spread(scores, seen.offered)
    ratio = (log.gather(1, picks.unsqueeze(-1)).squeeze(-1) - logs).exp()
    clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
    w = norm_w.to(dtype=ratio.dtype)
    grade_sq = (graded - target_b).pow(2)
    grading = grade_sq.mean() if critic_norm_w is None else (grade_sq * critic_norm_w.to(dtype=grade_sq.dtype)).sum()
    parts = {
        "picking": -(torch.min(ratio * gain, clipped * gain) * w).sum(),
        "expecting": ((expected - target_a).pow(2) * w).sum(),
        "grading": grading,
        "entropy": (h_total * w).sum(),
    }
    parts["whole"] = (
        parts["picking"] + settings.value_weight * parts["expecting"] - settings.entropy_weight * parts["entropy"]
    )
    h_kind = h_within = None
    with torch.no_grad():
        if diagnostics and hasattr(net, "num_kinds") and hasattr(seen, "acts"):
            hk, hw = _flat_entropy_parts(log, h_total, seen.acts, seen.offered, net.num_kinds)
            w_d = norm_w.detach().double()
            h_kind, h_within = float((hk.double() * w_d).sum().item()), float((hw.double() * w_d).sum().item())
    return parts, ratio.detach(), h_kind, h_within


def _accumulate_minibatch(
    net,
    optimizers,
    collected,
    rows,
    advantage,
    target_a,
    target_b,
    settings,
    *,
    picking,
    need_ratio,
    diagnostics=False,
    sample_weights=None,
    critic_weights=None,
):
    device = _device(net)
    total = len(rows)
    chunk = settings.micro_chunk
    slices = [rows] if chunk is None or total <= chunk else [rows[s : s + chunk] for s in range(0, total, chunk)]
    effective_critic_weights = sample_weights if critic_weights is None else critic_weights
    scale_actor = sample_weights is None and len(slices) > 1
    scale_critic = effective_critic_weights is None and len(slices) > 1
    total_w = float(sample_weights[rows].double().sum().item()) if sample_weights is not None else None
    total_critic_w = (
        float(effective_critic_weights[rows].double().sum().item()) if effective_critic_weights is not None else None
    )
    optimizers.picker.zero_grad()
    optimizers.grader.zero_grad()
    acc = {"picking": 0.0, "expecting": 0.0, "grading": 0.0, "entropy": 0.0, "whole": 0.0}
    h_kind_acc = h_within_acc = None
    r_min, r_max, r_sum = float("inf"), float("-inf"), 0.0
    for sub in slices:
        weight = len(sub) / total
        norm_w = (sample_weights[sub].double() / total_w).to(device) if sample_weights is not None else None
        critic_norm_w = (
            (effective_critic_weights[sub].double() / total_critic_w).to(device)
            if effective_critic_weights is not None
            else None
        )
        seen = collected.seen.take(sub)
        if isinstance(seen, Seen) and seen.situation.device != device:
            seen = seen.to(device)
        hidden = collected.hidden.take(sub)
        if isinstance(hidden, Hidden) and hidden.told.device != device:
            hidden = hidden.to(device)
        parts, ratio, h_kind, h_within = _chunk_objective(
            net,
            seen,
            hidden,
            collected.picks[sub].to(device),
            collected.logs[sub].to(device),
            advantage[sub].to(device),
            target_a[sub].to(device),
            target_b[sub].to(device),
            settings,
            diagnostics=diagnostics,
            norm_w=norm_w,
            critic_norm_w=critic_norm_w,
        )
        for name, part in parts.items():
            _finite_loss(name, part)
        (parts["grading"] * weight if scale_critic else parts["grading"]).backward()
        if picking:
            (parts["whole"] * weight if scale_actor else parts["whole"]).backward()
        for name in acc:
            factor = (weight if scale_critic else 1.0) if name == "grading" else (weight if scale_actor else 1.0)
            acc[name] += float(parts[name].detach().item()) * factor
        if h_kind is not None:
            actor_factor = weight if scale_actor else 1.0
            h_kind_acc = (0.0 if h_kind_acc is None else h_kind_acc) + h_kind * actor_factor
            h_within_acc = (0.0 if h_within_acc is None else h_within_acc) + h_within * actor_factor
        if need_ratio:
            r_min = min(r_min, float(ratio.min().item()))
            r_max = max(r_max, float(ratio.max().item()))
            r_sum += float(ratio.double().sum().item())
    if h_kind_acc is not None:
        acc["h_kind"] = h_kind_acc
        acc["h_within"] = h_within_acc
    ratio_stats = (
        {"step1_ratio_min": r_min, "step1_ratio_max": r_max, "step1_ratio_mean": r_sum / total} if need_ratio else None
    )
    return acc, ratio_stats


def _finite_loss(name, part):
    if not torch.isfinite(part):
        raise FloatingPointError(f"the {name} part of the objective is not a finite number: {part.item()}")


def within(net, collected, furthest, chunk=None):
    """Whether the picks of the collection are no further than `furthest` from where they were when
    collected. A measure that is not a finite number, of either sign, is not within."""
    far = moved(net, collected, chunk)
    return math.isfinite(far) and far <= furthest


def _shorten_with_moved(net, optimizer, collected, before, furthest, chunk=None):
    weights, held = before
    picker = net.picker()
    after = [parameter.detach().clone() for parameter in picker]
    with torch.no_grad():
        for halving in range(1, HALVINGS + 1):
            for parameter, old, new in zip(picker, weights, after, strict=True):
                parameter.copy_(old + (new - old) / 2**halving)
            far = moved(net, collected, chunk)
            if math.isfinite(far) and far <= furthest:
                return 1 / 2**halving, far
        for parameter, old in zip(picker, weights, strict=True):
            parameter.copy_(old)
    optimizer.load_state_dict(held)
    return 0.0, None


def shorten(net, optimizer, collected, before, furthest, chunk=None):
    """Halves the step the picker's side just took, from the weights and the optimizer state in `before`,
    until the picks of the collection are within the bound, and returns the share of the step kept. The
    optimizer keeps what it holds after the whole step. A step still beyond the bound at the last halving
    is taken back, weights and optimizer state both, and the share is 0: the weights before it were
    within the bound."""
    if within is _DEFAULT_WITHIN:
        return _shorten_with_moved(net, optimizer, collected, before, furthest, chunk)[0]
    weights, held = before
    picker = net.picker()
    after = [parameter.detach().clone() for parameter in picker]
    with torch.no_grad():
        for halving in range(1, HALVINGS + 1):
            for parameter, old, new in zip(picker, weights, after, strict=True):
                parameter.copy_(old + (new - old) / 2**halving)
            if within(net, collected, furthest, chunk):
                return 1 / 2**halving
        for parameter, old in zip(picker, weights, strict=True):
            parameter.copy_(old)
    optimizer.load_state_dict(held)
    return 0.0


_DEFAULT_WITHIN = within
_DEFAULT_SHORTEN = shorten


def _check_bound(
    net, optimizer, collected, before, settings, step_moved, prev_accepted_moved, use_default_bound, chunk
):
    if use_default_bound:
        if math.isfinite(step_moved) and step_moved <= settings.furthest:
            return 1.0, True, step_moved
        share, shortened_moved = _shorten_with_moved(net, optimizer, collected, before, settings.furthest, chunk)
        return share, False, prev_accepted_moved if share == 0.0 else shortened_moved
    if not within(net, collected, settings.furthest, chunk):
        share = shorten(net, optimizer, collected, before, settings.furthest, chunk)
        return share, False, None
    return 1.0, True, None


def _private_draws(draws):
    digest = hashlib.sha256(draws.get_state().cpu().numpy().tobytes()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))


def update(net, optimizers, collected, settings, draws, *, grader_draws=None, grader_only=False):
    """One PPO update over what was collected. Returns the parts of the objective at its last joint batch, how
    many steps the picker's side took ("steps") and the share of its last step that was kept ("share")."""
    device = _device(net)
    raw_weights = getattr(collected, "sample_weights", None)
    raw_critic_weights = getattr(collected, "critic_weights", None)
    if (
        collected.picks.device != device
        or getattr(collected.seen, "device", device) != device
        or (torch.is_tensor(raw_weights) and raw_weights.device != device)
        or (torch.is_tensor(raw_critic_weights) and raw_critic_weights.device != device)
    ):
        collected = collected.to(device)
    _require_collection(collected)
    _positive_chunk(settings.move_chunk)
    advantage, target_b = advantages(
        collected.rewards,
        collected.values.view_as(collected.rewards),
        collected.ends,
        collected.last,
        settings.gamma,
        settings.lam,
    )
    _, target_a = advantages(
        collected.rewards,
        collected.expected.view_as(collected.rewards),
        collected.ends,
        collected.last_expected,
        settings.gamma,
        settings.lam,
    )
    return update_targets(
        net,
        optimizers,
        collected,
        settings,
        draws,
        advantage.flatten(),
        target_a.flatten(),
        target_b.flatten(),
        grader_draws=grader_draws,
        grader_only=grader_only,
    )


def _validate_update_targets(net, settings, draws, grader_draws, advantage, target_a, target_b, grader_only):
    if type(grader_only) is not bool:
        raise ValueError("grader_only must be a bool")
    if grader_draws is draws:
        raise ValueError("extra grading requires a separate generator")
    if settings.epochs < 1 or settings.batches < 1:
        raise ValueError("epochs and batches must be positive")
    _positive_chunk(settings.move_chunk, "move chunk")
    _positive_chunk(settings.micro_chunk, "micro chunk")
    if settings.entropy_pk_detached and not getattr(net, "two_stage", False):
        raise ValueError("entropy_pk_detached=True requires a two_stage=True model")
    if settings.separate_va_clip and not hasattr(net, "param_groups"):
        raise ValueError("separate_va_clip=True requires a model exposing param_groups()")
    if settings.decouple_clip and not (hasattr(net, "param_groups") and hasattr(net, "grader_groups")):
        raise ValueError("decouple_clip=True requires a model exposing param_groups() and grader_groups()")
    if settings.macro_grader_rate is not None and not (
        hasattr(net, "grader_groups") and getattr(net, "split_critic", False)
    ):
        raise ValueError("macro_grader_rate requires a split-critic model exposing grader_groups()")
    for name, target in (("A", target_a), ("B", target_b)):
        if not torch.isfinite(target).all():
            raise FloatingPointError(f"estimate {name} target is not a finite number")
    if not torch.isfinite(advantage).all():
        raise FloatingPointError("advantage is not a finite number")


def update_targets(
    net,
    optimizers,
    collected,
    settings,
    draws,
    advantage,
    target_a,
    target_b,
    *,
    grader_draws=None,
    diagnostics=False,
    grader_only=False,
):
    """Shared PPO update on flat collection-time targets. Diagnostic gradient norms are from the first joint step."""
    _validate_update_targets(net, settings, draws, grader_draws, advantage, target_a, target_b, grader_only)
    first = {}
    size = len(advantage)
    sample_weights = _sample_weights(collected, size, device=advantage.device)
    critic_weights = _critic_weights(collected, size, device=advantage.device)
    bounded = settings.furthest is not None
    eval_chunk = settings.move_chunk if settings.move_chunk is not None else settings.micro_chunk
    report, steps, share, picking = {}, 0, 1.0, True
    accepted_moved = None
    step1_ratio = None
    clip_counts = {
        "clip_pol_bb_steps": 0,
        "clip_v_a_head_steps": 0,
        "clip_combined_picker_steps": 0,
        "clip_grader_steps": 0,
        "total_picker_steps": 0,
        "total_grader_steps": 0,
    }
    if settings.decouple_clip:
        clip_counts.update(
            clip_backbone_steps=0,
            clip_policy_head_steps=0,
            clip_combat_grader_steps=0,
            clip_macro_grader_steps=0,
        )

    def batches(stream=draws):
        order = torch.randperm(size, generator=stream, device=stream.device).to(advantage.device)
        return order.tensor_split(min(settings.batches, size))

    if grader_only:
        return _grader_only_update(
            net,
            optimizers.grader,
            collected,
            target_b,
            settings,
            batches,
            draws,
            grader_draws,
            critic_weights=critic_weights,
            clip_counts=clip_counts,
            diagnostics=diagnostics,
        )

    for _ in range(settings.epochs):
        for rows in batches():
            acc, ratio_stats = _accumulate_minibatch(
                net,
                optimizers,
                collected,
                rows,
                advantage,
                target_a,
                target_b,
                settings,
                picking=picking,
                need_ratio=diagnostics and step1_ratio is None and picking,
                diagnostics=diagnostics,
                sample_weights=sample_weights,
                critic_weights=critic_weights,
            )
            if ratio_stats is not None:
                step1_ratio = ratio_stats
            norms = _clip_step(net, settings, picking=picking, diagnostics=diagnostics)
            clip_counts["total_grader_steps"] += 1
            if settings.decouple_clip:
                c_clipped = norms["combat_grader"] > settings.largest_step
                m_clipped = norms["macro_grader"] > settings.largest_step
                clip_counts["clip_combat_grader_steps"] += int(c_clipped)
                clip_counts["clip_macro_grader_steps"] += int(m_clipped)
                clip_counts["clip_grader_steps"] += int(c_clipped or m_clipped)
            elif "grader" in norms and norms["grader"] > settings.largest_step:
                clip_counts["clip_grader_steps"] += 1
            optimizers.grader.step()
            if picking:
                clip_counts["total_picker_steps"] += 1
                if settings.decouple_clip:
                    bb_clipped = norms["backbone"] > settings.largest_step
                    pol_clipped = norms["policy_head"] > settings.largest_step
                    clip_counts["clip_backbone_steps"] += int(bb_clipped)
                    clip_counts["clip_policy_head_steps"] += int(pol_clipped)
                    clip_counts["clip_pol_bb_steps"] += int(bb_clipped or pol_clipped)
                    if norms["v_a_head"] > settings.largest_step:
                        clip_counts["clip_v_a_head_steps"] += 1
                else:
                    if not settings.separate_va_clip and "picker" in norms and norms["picker"] > settings.largest_step:
                        clip_counts["clip_combined_picker_steps"] += 1
                    if "pol_bb" in norms and norms["pol_bb"] > settings.largest_step:
                        clip_counts["clip_pol_bb_steps"] += 1
                    if "v_a_head" in norms and norms["v_a_head"] > settings.largest_step:
                        clip_counts["clip_v_a_head_steps"] += 1
                before = None
                if bounded:
                    weights = [parameter.detach().clone() for parameter in net.picker()]
                    before = (weights, copy.deepcopy(optimizers.picker.state_dict()))
                optimizers.picker.step()
                steps += 1
                prev_accepted_moved, accepted_moved = accepted_moved, None
                use_default_bound = within is _DEFAULT_WITHIN and shorten is _DEFAULT_SHORTEN
                step_moved = (
                    moved(net, collected, eval_chunk)
                    if (diagnostics and steps == 1) or (bounded and use_default_bound)
                    else None
                )
                if diagnostics and steps == 1:
                    first = {
                        "first_step_moved": step_moved,
                        "grad_norm_picker": norms["picker"],
                        "grad_norm_grader": norms["grader"],
                    }
                    if "backbone" in norms:
                        first.update(
                            grad_norm_backbone=norms["backbone"],
                            grad_norm_policy_head=norms["policy_head"],
                            grad_norm_pol_bb=norms["pol_bb"],
                            grad_norm_v_a_head=norms["v_a_head"],
                        )
                    if "combat_grader" in norms:
                        first.update(
                            grad_norm_combat_grader=norms["combat_grader"],
                            grad_norm_macro_grader=norms["macro_grader"],
                        )
                if bounded:
                    share, picking, accepted_moved = _check_bound(
                        net,
                        optimizers.picker,
                        collected,
                        before,
                        settings,
                        step_moved,
                        prev_accepted_moved,
                        use_default_bound,
                        eval_chunk,
                    )
                else:
                    accepted_moved = step_moved
            core = {k: acc[k] for k in ("picking", "expecting", "grading", "entropy", "whole")}
            if diagnostics and "h_kind" in acc:
                core["h_kind"] = acc["h_kind"]
                core["h_within"] = acc["h_within"]
            report = core | {"steps": steps, "share": share}
    if settings.grader_epochs:
        stream = grader_draws if grader_draws is not None else _private_draws(draws)
        extra = _grade_extra(net, optimizers.grader, collected, target_b, settings, lambda: batches(stream))
        if extra is not None:
            extra_steps, extra_clips = extra
            clip_counts["total_grader_steps"] += extra_steps
            clip_counts["clip_grader_steps"] += extra_clips
            if settings.decouple_clip:
                clip_counts["clip_combat_grader_steps"] += getattr(extra, "combat_clips", 0)
                clip_counts["clip_macro_grader_steps"] += getattr(extra, "macro_clips", 0)
    if diagnostics:
        report.update(
            first,
            **(step1_ratio or {}),
            **clip_counts,
            accepted_moved=(moved(net, collected, eval_chunk) if accepted_moved is None else accepted_moved),
            shortened=share < 1,
            rolled_back=share == 0,
        )
    return report


class _ExtraGrade(tuple):
    def __new__(cls, steps, clips, combat_clips=0, macro_clips=0):
        obj = super().__new__(cls, (steps, clips))
        obj.combat_clips = combat_clips
        obj.macro_clips = macro_clips
        return obj


def _grade_minibatch(net, optimizer, collected, rows, target_b, settings, *, critic_weights=None):
    device = _device(net)
    chunk = settings.micro_chunk
    total = len(rows)
    slices = [rows] if chunk is None or total <= chunk else [rows[s : s + chunk] for s in range(0, total, chunk)]
    scaled = critic_weights is None and len(slices) > 1
    total_w = float(critic_weights[rows].double().sum().item()) if critic_weights is not None else None
    optimizer.zero_grad()
    loss_acc = 0.0
    for sub in slices:
        seen = collected.seen.take(sub)
        if isinstance(seen, Seen) and seen.situation.device != device:
            seen = seen.to(device)
        hidden = collected.hidden.take(sub)
        if isinstance(hidden, Hidden) and hidden.told.device != device:
            hidden = hidden.to(device)
        graded = net.grade(seen, hidden)
        sq_err = (graded - target_b[sub].to(device)).pow(2)
        if critic_weights is None:
            grading = sq_err.mean()
            _finite_loss("grading", grading)
            weight = len(sub) / total
            (grading * weight if scaled else grading).backward()
            loss_acc += float(grading.detach().item()) * (weight if scaled else 1.0)
        else:
            w = (critic_weights[sub].double() / total_w).to(device=device, dtype=sq_err.dtype)
            grading = (sq_err * w).sum()
            _finite_loss("grading", grading)
            grading.backward()
            loss_acc += float(grading.detach().item())
    grad_norm, c_norm, m_norm = _clip_grader(net, settings)
    optimizer.step()
    return loss_acc, grad_norm, c_norm, m_norm


def _record_grader_clip(clip_counts, settings, grad_norm, c_norm, m_norm):
    clip_counts["total_grader_steps"] += 1
    if settings.decouple_clip:
        c_clipped = c_norm > settings.largest_step
        m_clipped = m_norm > settings.largest_step
        clip_counts["clip_combat_grader_steps"] += int(c_clipped)
        clip_counts["clip_macro_grader_steps"] += int(m_clipped)
        clip_counts["clip_grader_steps"] += int(c_clipped or m_clipped)
    elif grad_norm > settings.largest_step:
        clip_counts["clip_grader_steps"] += 1


def _grader_only_update(
    net,
    optimizer,
    collected,
    target_b,
    settings,
    batches,
    draws,
    grader_draws,
    *,
    critic_weights,
    clip_counts,
    diagnostics,
):
    first_grad_norm = first_c_norm = first_m_norm = None
    last_grading = 0.0
    for _ in range(settings.epochs):
        for rows in batches(draws):
            last_grading, grad_norm, c_norm, m_norm = _grade_minibatch(
                net, optimizer, collected, rows, target_b, settings, critic_weights=critic_weights
            )
            if first_grad_norm is None:
                first_grad_norm, first_c_norm, first_m_norm = grad_norm, c_norm, m_norm
            _record_grader_clip(clip_counts, settings, grad_norm, c_norm, m_norm)
    if settings.grader_epochs:
        stream = grader_draws if grader_draws is not None else _private_draws(draws)
        for _ in range(settings.grader_epochs):
            for rows in batches(stream):
                last_grading, grad_norm, c_norm, m_norm = _grade_minibatch(
                    net, optimizer, collected, rows, target_b, settings, critic_weights=critic_weights
                )
                _record_grader_clip(clip_counts, settings, grad_norm, c_norm, m_norm)
    report = {"grading": last_grading, "steps": 0, "share": 1.0, "warmup": True}
    if diagnostics:
        report.update(
            grad_norm_grader=first_grad_norm,
            **(
                {"grad_norm_combat_grader": first_c_norm, "grad_norm_macro_grader": first_m_norm}
                if settings.decouple_clip
                else {}
            ),
            **clip_counts,
            accepted_moved=0.0,
            shortened=False,
            rolled_back=False,
        )
    return report


def _grade_extra(net, optimizer, collected, target_b, settings, batches):
    critic_weights = _critic_weights(collected, len(target_b), device=target_b.device)
    steps = clips = c_clips = m_clips = 0
    for _ in range(settings.grader_epochs):
        for rows in batches():
            _, grad_norm, c_norm, m_norm = _grade_minibatch(
                net, optimizer, collected, rows, target_b, settings, critic_weights=critic_weights
            )
            steps += 1
            if settings.decouple_clip:
                c_hit = c_norm > settings.largest_step
                m_hit = m_norm > settings.largest_step
                c_clips += int(c_hit)
                m_clips += int(m_hit)
                clips += int(c_hit or m_hit)
            elif grad_norm > settings.largest_step:
                clips += 1
    return _ExtraGrade(steps, clips, c_clips, m_clips) if settings.decouple_clip else (steps, clips)


def train(net, environments, updates, settings=None, seed=0, watch=None):
    """Collects and updates `updates` times; `watch(n)` is called after the n-th update. Returns the plain
    return of every run that ended, in order."""
    if not pinned(_device(net)):
        raise RuntimeError("train needs pin() first: one thread and no operation whose result depends on timing")
    settings = settings or Settings()
    collector = Collector(environments, seed)
    draws = torch.Generator().manual_seed(seed + 1)
    grader_draws = torch.Generator().manual_seed(seed + 2)
    both = make_optimizers(net, settings)
    finished = []
    for n in range(1, updates + 1):
        collected = collector.collect(net, settings.steps, settings.gamma)
        update(
            net,
            both,
            collected,
            settings,
            draws,
            grader_draws=grader_draws,
            grader_only=n <= settings.critic_warmup_updates,
        )
        finished.extend(collected.finished)
        if watch:
            watch(n)
    return finished


def best(net, frame):
    """The place of the candidate the net scores highest. This is what evaluation and play call: it
    reads nothing of the frame's hidden part. A score that is not a finite number is refused: the highest
    of such scores would be a pick made from nothing."""
    with torch.no_grad():
        scores = net.scores(see([frame], net.schema).to(_device(net)))
    if not torch.isfinite(scores).all():
        raise FloatingPointError(f"a score that is not a finite number: {scores.tolist()}")
    return int(scores.argmax(-1))


def sample(net, frame, draws):
    """One visible-only sampled pick from a single frame using `draws`. Reads nothing of the frame's
    hidden part and refuses any non-finite offered score."""
    if not isinstance(draws, torch.Generator):
        raise ValueError("sampled evaluation requires a torch.Generator")
    with torch.no_grad():
        seen = see([frame], net.schema).to(_device(net))
        scores = net.scores(seen)
        if not torch.isfinite(scores[seen.offered]).all():
            raise FloatingPointError(f"a score that is not a finite number: {scores.tolist()}")
        logs = log_probs(net, scores, seen.offered)
        probs = logs.exp()
    if not torch.isfinite(probs).all():
        raise FloatingPointError(f"non-finite sampled probabilities: {probs.tolist()}")
    return int(torch.multinomial(probs.cpu(), 1, generator=draws).item())


def expected(net, frame):
    """Estimate A at a frame, from what is visible."""
    with torch.no_grad():
        return float(net.expect(see([frame], net.schema).to(_device(net))))


def graded(net, frame):
    """Estimate B at a frame. Training collection only: it reads the hidden part."""
    with torch.no_grad():
        return float(net.grade(see([frame], net.schema).to(_device(net)), hide([frame], net.schema).to(_device(net))))
