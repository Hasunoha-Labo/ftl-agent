"""The network that reads a frame (learn/layout.py). It has three outputs (LEARNING.md 2a, part 3):

- scores: a score per candidate. This is what picks.
- estimate A (`expect`): the value from what is visible. It shares the picker's parts and its learning
  may shape them: it holds nothing hidden.
- estimate B (`grade`): the value from what is visible and the hidden part. It grades the picks in
  training collection and is not called in evaluation or play.

What is kept apart, by the shape of the code and not by care:

- Hidden values reach no score. `see` turns frames into `Seen` and never touches a frame's hidden part;
  `hide` turns the hidden parts into `Hidden`. `Net.scores` and `Net.expect` take `Seen` alone.
- B's learning updates no part the picker uses. B reads the picker's vector of the frame through
  `Net.borrowed`, which cuts the way back, and reads the hidden part with parts of its own (`Net.grader`
  lists them). An update that does not fault keeps the two sides apart in everything it computes
  (learn/ppo.py). So B can be thrown away and rebuilt, its optimizer with it, without the picker
  learning anything again.

A record becomes one vector: its kind, its name, its row of values (each known value compressed with
stateless symlog, and each value paired with its state so that a value that is not visible is told
apart from a zero), and its owner's vector. Records attend to each other without any order, so the
order records are written in carries nothing. A candidate is scored from the vectors of the records it
is about, its kind of request and the whole frame. Told hidden values enter estimate B through the
same stateless symlog transform."""

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from typing import NamedTuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from learn.layout import GLOBAL, KNOWN, NO_RECORD, STATES, UNKNOWN, PackedFrame, Schema, unpack_frame
from learn.repair import (
    all_crew_signals,
    atmosphere_safety_signals,
    dark_clean_airlock_signals,
    economy_guidance_signals,
    fire_vent_signals,
    loot_wait_frame_flags,
    medbay_power_signals,
    o2_broken_flags,
    pre_jump_readiness_hold_flags,
    spare_power_signals,
    survival_economy_crew_signals,
    survival_economy_spare_power_signals,
    tactical_crew_signals,
    waste_guard_signals,
)
from learn.route import (
    exit_routing,
    fleet_gated_routing,
    fleet_safe_routing,
    jump_progress,
    survival_economy_routing,
)

VALID_READOUTS = ("mean", "ship")
ROOM_CHILDREN = ("system", "crew", "destination")
ENEMY_ROOM_CHILDREN = ("enemy_system", "anon_crew", "room_memory", "destination")
LOOT_WAIT_SHIFT = -math.log(32.0)
ACTION_SCORE_BOUND = 2.5
_CPU = torch.device("cpu")

# what a row that is no record, or no candidate, holds
PADDING = {"owners": NO_RECORD, "first": NO_RECORD, "second": NO_RECORD, "present": False, "offered": False}


@dataclass(frozen=True)
class Seen:
    """Frames padded to one size, without their hidden parts. present [B, R] and offered [B, C] say
    which rows are real."""

    situation: torch.Tensor
    kinds: torch.Tensor
    names: torch.Tensor
    owners: torch.Tensor
    values: torch.Tensor
    states: torch.Tensor
    present: torch.Tensor
    acts: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    offered: torch.Tensor
    jump_progress: torch.Tensor
    exit_jump_progress: torch.Tensor
    at_exit: torch.Tensor
    repair_signals: torch.Tensor
    oxygen_signals: torch.Tensor
    survival_signals: torch.Tensor
    atmosphere_signals: torch.Tensor
    dark_visibly_clean_airlock: torch.Tensor
    o2_broken: torch.Tensor
    spare_power_signals: torch.Tensor
    waste_guard_signals: torch.Tensor
    tactical_exit_jump_progress: torch.Tensor
    tactical_at_exit: torch.Tensor
    explore_routing_signals: torch.Tensor
    tactical_repair_signals: torch.Tensor
    tactical_oxygen_signals: torch.Tensor
    tactical_dark_low_hp_move: torch.Tensor
    tactical_o2_broken: torch.Tensor
    fire_vent_signals: torch.Tensor
    medbay_power_signals: torch.Tensor
    pre_jump_hold_flags: torch.Tensor
    fleet_safe_exit_jump_progress: torch.Tensor
    fleet_safe_at_exit: torch.Tensor
    fleet_safe_explore_signals: torch.Tensor
    fleet_avoid_signals: torch.Tensor
    survival_repair_signals: torch.Tensor
    survival_oxygen_signals: torch.Tensor
    survival_dark_low_hp_move: torch.Tensor
    survival_o2_broken: torch.Tensor
    survival_o2_feats: torch.Tensor
    survival_exit_jump_progress: torch.Tensor
    survival_at_exit: torch.Tensor
    survival_explore_signals: torch.Tensor
    survival_fleet_avoid_signals: torch.Tensor
    survival_spare_power_signals: torch.Tensor
    economy_guidance_signals: torch.Tensor
    loot_wait_flags: torch.Tensor

    def to(self, device):
        return Seen(**{name: tensor.to(device) for name, tensor in self.__dict__.items()})

    def take(self, rows):
        return Seen(**{name: tensor[rows] for name, tensor in self.__dict__.items()})

    @staticmethod
    def join(parts):
        """Several batches as one, each padded to the largest."""
        joined = {}
        for field in fields(Seen):
            tensors = [getattr(part, field.name) for part in parts]
            if tensors[0].dim() > 1:
                size = max(tensor.shape[1] for tensor in tensors)
                tensors = [_widened(tensor, size, PADDING.get(field.name, 0)) for tensor in tensors]
            joined[field.name] = torch.cat(tensors)
        return Seen(**joined)


def _widened(tensor, size, fill):
    if tensor.shape[1] == size:
        return tensor
    out = tensor.new_full((tensor.shape[0], size, *tensor.shape[2:]), fill)
    out[:, : tensor.shape[1]] = tensor
    return out


@dataclass(frozen=True)
class Hidden:
    """The hidden part of each frame, and whether the frame had one (told [B])."""

    values: torch.Tensor
    told: torch.Tensor

    def to(self, device):
        return Hidden(self.values.to(device), self.told.to(device))

    def take(self, rows):
        return Hidden(self.values[rows], self.told[rows])

    def __len__(self):
        return len(self.told)

    @staticmethod
    def join(parts):
        return Hidden(torch.cat([part.values for part in parts]), torch.cat([part.told for part in parts]))


def _select_packed(frames, rows):
    if isinstance(rows, slice):
        return frames[rows]
    if torch.is_tensor(rows):
        if rows.dtype is torch.bool:
            return [frame for frame, keep in zip(frames, rows.detach().cpu().tolist(), strict=True) if keep]
        return [frames[index] for index in rows.detach().cpu().tolist()]
    return [frames[index] for index in rows]


@dataclass(frozen=True)
class PackedSeen:
    """Lazy visible-only view over sparse CPU PackedFrames; materializes dense Seen only on take()."""

    frames: tuple[PackedFrame, ...]
    schema: Schema
    device: torch.device = _CPU

    def __len__(self):
        return len(self.frames)

    def to(self, device):
        return PackedSeen(self.frames, self.schema, torch.device(device))

    def take(self, rows):
        chosen = _select_packed(self.frames, rows)
        return see([unpack_frame(frame, include_hidden=False) for frame in chosen], self.schema).to(self.device)

    def materialize(self):
        return self.take(slice(None))


@dataclass(frozen=True)
class PackedHidden:
    """Lazy hidden view over sparse CPU PackedFrames; materializes dense Hidden only on take()."""

    frames: tuple[PackedFrame, ...]
    schema: Schema
    device: torch.device = _CPU

    def __len__(self):
        return len(self.frames)

    def to(self, device):
        return PackedHidden(self.frames, self.schema, torch.device(device))

    def take(self, rows):
        chosen = _select_packed(self.frames, rows)
        return hide([unpack_frame(frame, include_hidden=True) for frame in chosen], self.schema).to(self.device)

    def materialize(self):
        return self.take(slice(None))


def _pad(arrays, size, fill, dtype):
    out = torch.full((len(arrays), size, *arrays[0].shape[1:]), fill, dtype=dtype)
    for row, array in enumerate(arrays):
        out[row, : len(array)] = torch.as_tensor(array)
    return out


def see(frames, schema):
    """Frames -> Seen, in tensors of its own. It reads no frame's hidden part: this is the whole of what
    evaluation and play make of a frame. A frame written under another schema is refused."""
    digest = schema.digest()
    for frame in frames:
        if frame.made != digest:
            raise ValueError(f"a frame written under schema {frame.made} was handed to a reader of schema {digest}")
    records = max(len(frame.kinds) for frame in frames)
    candidates = max(len(frame.acts) for frame in frames)

    def column(name, size, dtype):
        return _pad([getattr(frame, name) for frame in frames], size, PADDING.get(name, 0), dtype)

    def real(name, size):
        return _pad(
            [torch.ones(len(getattr(frame, name)), dtype=torch.bool) for frame in frames], size, False, torch.bool
        )

    repair, oxygen, survival = all_crew_signals(frames, schema, candidates)
    atmosphere = atmosphere_safety_signals(frames, schema, candidates)
    exit_progress, at_exit = exit_routing(frames, schema, candidates)
    dark_clean = dark_clean_airlock_signals(frames, schema, candidates)
    o2_broken = o2_broken_flags(frames, schema)
    spare_power = spare_power_signals(frames, schema, candidates)
    waste_guard = waste_guard_signals(frames, schema, candidates)
    tac_exit_progress, tac_at_exit, explore_sig = fleet_gated_routing(frames, schema, candidates)
    tac_repair, tac_oxygen, tac_dark_low, tac_o2_broken = tactical_crew_signals(frames, schema, candidates)
    fire_vent = fire_vent_signals(frames, schema, candidates)
    medbay_power = medbay_power_signals(frames, schema, candidates)
    pre_jump_flags = pre_jump_readiness_hold_flags(frames, schema)
    fs_exit_progress, fs_at_exit, fs_explore, fleet_avoid = fleet_safe_routing(frames, schema, candidates)
    se_repair, se_oxygen, se_dark_low, se_o2_broken, se_o2_feats = survival_economy_crew_signals(
        frames, schema, candidates
    )
    se_exit_progress, se_at_exit, se_explore, se_fleet_avoid = survival_economy_routing(frames, schema, candidates)
    se_spare_power = survival_economy_spare_power_signals(frames, schema, candidates)
    econ_guidance = economy_guidance_signals(frames, schema, candidates)
    loot_wait = loot_wait_frame_flags(frames, schema)
    return Seen(
        situation=torch.tensor([frame.situation for frame in frames]),
        kinds=column("kinds", records, torch.long),
        names=column("names", records, torch.long),
        owners=column("owners", records, torch.long),
        values=column("values", records, torch.float32),
        states=column("states", records, torch.long),
        present=real("kinds", records),
        acts=column("acts", candidates, torch.long),
        first=column("first", candidates, torch.long),
        second=column("second", candidates, torch.long),
        offered=real("acts", candidates),
        jump_progress=torch.from_numpy(jump_progress(frames, schema, candidates)),
        exit_jump_progress=torch.from_numpy(exit_progress),
        at_exit=torch.from_numpy(at_exit),
        repair_signals=torch.from_numpy(repair),
        oxygen_signals=torch.from_numpy(oxygen),
        survival_signals=torch.from_numpy(survival),
        atmosphere_signals=torch.from_numpy(atmosphere),
        dark_visibly_clean_airlock=torch.from_numpy(dark_clean),
        o2_broken=torch.from_numpy(o2_broken),
        spare_power_signals=torch.from_numpy(spare_power),
        waste_guard_signals=torch.from_numpy(waste_guard),
        tactical_exit_jump_progress=torch.from_numpy(tac_exit_progress),
        tactical_at_exit=torch.from_numpy(tac_at_exit),
        explore_routing_signals=torch.from_numpy(explore_sig),
        tactical_repair_signals=torch.from_numpy(tac_repair),
        tactical_oxygen_signals=torch.from_numpy(tac_oxygen),
        tactical_dark_low_hp_move=torch.from_numpy(tac_dark_low),
        tactical_o2_broken=torch.from_numpy(tac_o2_broken),
        fire_vent_signals=torch.from_numpy(fire_vent),
        medbay_power_signals=torch.from_numpy(medbay_power),
        pre_jump_hold_flags=torch.from_numpy(pre_jump_flags),
        fleet_safe_exit_jump_progress=torch.from_numpy(fs_exit_progress),
        fleet_safe_at_exit=torch.from_numpy(fs_at_exit),
        fleet_safe_explore_signals=torch.from_numpy(fs_explore),
        fleet_avoid_signals=torch.from_numpy(fleet_avoid),
        survival_repair_signals=torch.from_numpy(se_repair),
        survival_oxygen_signals=torch.from_numpy(se_oxygen),
        survival_dark_low_hp_move=torch.from_numpy(se_dark_low),
        survival_o2_broken=torch.from_numpy(se_o2_broken),
        survival_o2_feats=torch.from_numpy(se_o2_feats),
        survival_exit_jump_progress=torch.from_numpy(se_exit_progress),
        survival_at_exit=torch.from_numpy(se_at_exit),
        survival_explore_signals=torch.from_numpy(se_explore),
        survival_fleet_avoid_signals=torch.from_numpy(se_fleet_avoid),
        survival_spare_power_signals=torch.from_numpy(se_spare_power),
        economy_guidance_signals=torch.from_numpy(econ_guidance),
        loot_wait_flags=torch.from_numpy(loot_wait),
    )


def hide(frames, schema):
    """The hidden parts of frames -> Hidden. Only training collection calls this."""
    values = torch.zeros(len(frames), schema.hidden)
    told = torch.zeros(len(frames), dtype=torch.bool)
    for row, frame in enumerate(frames):
        if frame.hidden is not None:
            values[row], told[row] = torch.as_tensor(frame.hidden), True
    return Hidden(values, told)


def symlog(values):
    """Signed log compression: sign(x) * log1p(|x|). Deterministic and stateless."""
    return torch.sign(values) * torch.log1p(values.abs())


def _layers(*sizes):
    layers = []
    for a, b in pairwise(sizes):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def _empty_linear(in_features, out_features):
    return nn.Linear(in_features, out_features, device="meta").to_empty(device="cpu")


def _at(vectors, places):
    """vectors [B, R, W] at places [B, C]; a place that names no record gives zeros."""
    index = places.clamp(min=0).unsqueeze(-1).expand(-1, -1, vectors.shape[-1])
    return vectors.gather(1, index) * (places != NO_RECORD).unsqueeze(-1)


class ParamGroups(NamedTuple):
    """Strictly disjoint partition covering every active parameter of Net."""

    backbone: list[nn.Parameter]
    policy_head: list[nn.Parameter]
    v_a_head: list[nn.Parameter]
    grader: list[nn.Parameter]


class PolicyValues(NamedTuple):
    """Joint policy log-probabilities, entropy decomposition, and value estimates from one read."""

    log_p: torch.Tensor
    h_total: torch.Tensor
    h_kind: torch.Tensor
    h_within: torch.Tensor
    h_loss: torch.Tensor
    expected: torch.Tensor
    graded: torch.Tensor | None


def _validate_architecture(readout, two_stage):
    if readout not in VALID_READOUTS:
        raise ValueError(f"readout must be one of {VALID_READOUTS}, got {readout!r}")
    if type(two_stage) is not bool:
        raise ValueError(f"two_stage must be a bool, got {two_stage!r}")


def _kind_groups(acts, offered, num_kinds):
    if offered.dtype is not torch.bool:
        raise ValueError("offered must be a boolean tensor")
    if acts.shape != offered.shape or acts.ndim != 2:
        raise ValueError("acts and offered must be 2-D tensors with matching shapes")
    if bool(offered.any()) and not bool(((acts[offered] >= 0) & (acts[offered] < num_kinds)).all()):
        raise ValueError("offered action kind index out of range")
    acts_safe = torch.where(offered, acts, torch.zeros_like(acts))
    k_ids = torch.arange(num_kinds, device=acts.device).view(1, num_kinds, 1)
    in_group = offered.unsqueeze(1) & (acts_safe.unsqueeze(1) == k_ids)  # [B, K, C]
    kind_offered = in_group.any(dim=-1)  # [B, K]
    if not bool(kind_offered.any(dim=-1).all()):
        raise ValueError("frame has no offered candidates")
    return acts_safe, in_group, kind_offered


def _within_kind_entropy(cand_logits, in_group, kind_offered, num_kinds):
    group_logits = cand_logits.unsqueeze(1).expand(-1, num_kinds, -1)  # [B, K, C]
    zeros_kc = torch.zeros_like(group_logits)
    active_group = torch.where(kind_offered.unsqueeze(-1), group_logits, zeros_kc)
    safe_group = active_group.masked_fill(kind_offered.unsqueeze(-1) & ~in_group, float("-inf"))
    log_pc_k = torch.log_softmax(safe_group, dim=-1)  # [B, K, C]
    safe_log_pc_k = torch.where(in_group, log_pc_k, zeros_kc)
    pc_k = torch.where(in_group, safe_log_pc_k.exp(), zeros_kc)
    h_group = -(pc_k * safe_log_pc_k).sum(dim=-1)  # [B, K]
    return safe_log_pc_k, h_group


def two_stage_distribution(kind_logits, cand_logits, acts, offered, num_kinds, *, entropy_cand_logits=None):
    """Exact deterministic hierarchical distribution log P(c) = log P(kind(c)) + log P(c | kind(c)).

    Returns (log_p_joint, h_total, h_kind, h_within, h_loss), where:
      - h_total = h_kind + h_within is exact Shannon entropy over offered candidates, and
      - h_loss = h_kind + (pk.detach() * h_group_reg).sum(dim=-1) detaches kind probabilities from the
        within-kind entropy term so kind_head gets no bonus for high-fanout action kinds; when
        entropy_cand_logits is provided (v18 action_score), h_group_reg is computed from those base
        candidate logits so entropy regularizes residuals toward zero rather than opposing domain priors.
    """
    if kind_logits.ndim != 2 or kind_logits.shape[1] != num_kinds:
        raise ValueError(f"kind_logits must have shape [B, {num_kinds}], got {tuple(kind_logits.shape)}")
    if cand_logits.shape != offered.shape or kind_logits.shape[0] != offered.shape[0]:
        raise ValueError("kind_logits, cand_logits, acts, and offered shapes disagree")
    if entropy_cand_logits is not None and entropy_cand_logits.shape != offered.shape:
        raise ValueError("entropy_cand_logits shape disagrees with offered")
    acts_safe, in_group, kind_offered = _kind_groups(acts, offered, num_kinds)

    masked_kl = kind_logits.masked_fill(~kind_offered, float("-inf"))
    log_pk = torch.log_softmax(masked_kl, dim=-1)  # [B, K]
    zeros_k = torch.zeros_like(log_pk)
    safe_log_pk = torch.where(kind_offered, log_pk, zeros_k)
    pk = torch.where(kind_offered, safe_log_pk.exp(), zeros_k)
    h_kind = -(pk * safe_log_pk).sum(dim=-1)  # [B]

    safe_log_pc_k, h_group = _within_kind_entropy(cand_logits, in_group, kind_offered, num_kinds)
    h_within = (pk * h_group).sum(dim=-1)  # [B]
    h_total = h_kind + h_within
    if entropy_cand_logits is None:
        h_loss = h_kind + (pk.detach() * h_group).sum(dim=-1)
    else:
        _, h_group_reg = _within_kind_entropy(entropy_cand_logits, in_group, kind_offered, num_kinds)
        h_loss = torch.where(torch.isfinite(h_within), h_kind + (pk.detach() * h_group_reg).sum(dim=-1), h_within)

    log_pk_c = safe_log_pk.gather(1, acts_safe)  # [B, C]
    log_pc_k_c = safe_log_pc_k.gather(1, acts_safe.unsqueeze(1)).squeeze(1)  # [B, C]
    log_p_joint = (log_pk_c + log_pc_k_c).masked_fill(~offered, float("-inf"))
    return log_p_joint, h_total, h_kind, h_within, h_loss


@torch.no_grad()
def _flat_entropy_parts(log_p, h_total, acts, offered, num_kinds):
    """Exact no-grad decomposition H(C) = H(K) + H(C | K) for a flat policy distribution."""
    _, in_group, kind_offered = _kind_groups(acts, offered, num_kinds)
    lp_d = log_p.detach().double()
    safe_lp = torch.where(offered, lp_d, torch.zeros_like(lp_d))
    probs = torch.where(offered, safe_lp.exp(), torch.zeros_like(safe_lp))
    pk = (probs.unsqueeze(1) * in_group).sum(dim=-1)
    log_pk = torch.where(kind_offered & (pk > 0), pk.clamp(min=1e-300).log(), torch.zeros_like(pk))
    h_kind_d = -(pk * log_pk).sum(dim=-1)
    h_within_d = (h_total.detach().double() - h_kind_d).clamp(min=0.0)
    nonfinite = ~torch.isfinite(h_total.detach())
    if bool(nonfinite.any()):
        nan_d = torch.full_like(h_kind_d, float("nan"))
        h_kind_d = torch.where(nonfinite, nan_d, h_kind_d)
        h_within_d = torch.where(nonfinite, nan_d, h_within_d)
    return h_kind_d.to(dtype=h_total.dtype), h_within_d.to(dtype=h_total.dtype)


class RouteDistance(nn.Linear):
    """Learn a signed weight for progress. Initially multiply relative odds by four per jump saved."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class RepairCrew(nn.Linear):
    """Independent signed log odds of staffing a damaged system and leaving a repair."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias[0], math.log(8))
        nn.init.constant_(self.bias[1], -math.log(8))


class OxygenResponse(nn.Linear):
    """Signed log odds of dispatch, recall during repairs and choosing the pilot given dispatch."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias[0], math.log(8))
        nn.init.constant_(self.bias[1:], -math.log(8))


class CrewSurvival(nn.Linear):
    """Signed log odds for helm protection and medbay healing."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -math.log(8))
        nn.init.constant_(self.bias[0], math.log(8))
        nn.init.constant_(self.bias[3], math.log(8))


class AtmosphereSafety(nn.Linear):
    """Signed log odds for repowering O2, depowering O2 to zero, and gratuitous airlock opens."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -math.log(8))
        nn.init.constant_(self.bias[0], math.log(8))


class ExitSectorMap(nn.Linear):
    """Signed log odds for opening the sector map at a visible exit beacon. Initially +log(4)."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class SparePower(nn.Linear):
    """Signed log odds for unnecessary shields/weapons depower and non-combat combat-core repower."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias[0], -math.log(8))
        nn.init.constant_(self.bias[1], math.log(4))


class WasteGuard(nn.Linear):
    """Signed log odds for buying useless drone parts and dismissing crew when not over full."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -math.log(8))


class FireVent(nn.Linear):
    """Signed log odds for safely venting burning rooms and closing clean airlocks."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class MedbayPower(nn.Linear):
    """Signed log odds for powering up Medbay when injured and depowering idle Medbay in combat."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class PreJumpReadiness(nn.Linear):
    """Signed log odds for jumping or opening maps while the ship has a visible readiness deficit."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -math.log(8))


class ExploreRouting(nn.Linear):
    """Signed log odds for exploring safe unvisited beacons and safe unvisited stores ahead of fleet."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class FleetAvoid(nn.Linear):
    """Signed log odds for jumping into a fleet-occupied beacon when a non-fleet neighbor exists."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, -math.log(8))


class O2RescueKind(nn.Linear):
    """Signed log odds added directly to move kind_logits when broken-O2 dispatch is offered."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias, math.log(4))


class EconomyGuidance(nn.Linear):
    """Signed log odds for shield completion, empty-weapon guard, reactor, store_open, and needed buys."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.constant_(self.bias[0], math.log(4))
        nn.init.constant_(self.bias[1], -math.log(4))
        nn.init.constant_(self.bias[2], math.log(3))
        nn.init.constant_(self.bias[3], math.log(2))
        nn.init.constant_(self.bias[4], math.log(3))


class O2CriticResidual(nn.Linear):
    """Zero-initialized linear residual on visible [o2_down, o2_unocc_down, medbay_down] for combat critics."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class ActionScoreHead(nn.Embedding):
    """Zero-initialized per-action-kind candidate scoring weights; consumes no RNG draws."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)


def _bound(raw, init_bias, cap=1.0):
    """Smoothly bound a head output within init_bias +/- cap, exact at init with unit slope."""
    bias = raw.new_tensor(init_bias) if isinstance(init_bias, (tuple, list)) else init_bias
    limit = raw.new_tensor(cap) if isinstance(cap, (tuple, list)) else cap
    return bias + limit * torch.tanh((raw - bias) / limit)


def _log_mass(logits, group):
    # Only differences are used. Empty groups need identical finite sums even in backward.
    valid = logits.masked_fill(~group, float("-inf"))
    return torch.logsumexp(torch.where(group.any(-1, keepdim=True), valid, 0.0), dim=-1, keepdim=True)


class Net(nn.Module):
    def __init__(
        self,
        schema,
        width=64,
        layers=2,
        heads=4,
        *,
        static_features=0,
        priors=None,
        readout="mean",
        two_stage=False,
    ):
        super().__init__()
        _validate_architecture(readout, two_stage)
        if priors is not None:
            if static_features:
                raise ValueError("provide only one static table")
            priors.verify()
            if (schema.bundle, schema.names) != (priors.bundle_id, priors.capacity):
                raise ValueError("priors differ from schema")
            static_features = priors.width
        elif schema.bundle is not None:
            raise ValueError("schema requires priors")
        if readout == "ship":
            try:
                self.player_ship_kind = schema.kind("player_ship")
                self.enemy_ship_kind = schema.kind("enemy_ship")
            except ValueError as exc:
                raise ValueError("ship readout requires 'player_ship' and 'enemy_ship' record kinds in schema") from exc
            ctx_dim = 3 * width
        else:
            self.player_ship_kind = None
            self.enemy_ship_kind = None
            ctx_dim = width

        self.schema = schema
        self.width, self.layers, self.heads = width, layers, heads
        self.readout = readout
        self.two_stage = two_stage
        self.num_kinds = len(schema.acts)
        self.ctx_dim = ctx_dim
        self.n_frames_no_enemy_ship = 0
        self.matrix_sha256 = priors.matrix_sha256 if priors is not None else None
        self.kind = nn.Embedding(len(schema.kinds), width)
        self.name = nn.Embedding(schema.names, width, padding_idx=0)
        self.row = nn.Linear(schema.slots * STATES, width)
        self.owned = nn.Linear(width, width)
        self.situation = nn.Embedding(schema.situations, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.act = nn.Embedding(len(schema.acts), width)
        self.score = _layers(3 * width + ctx_dim, 2 * width, 1)
        self.expected = _layers(ctx_dim, 2 * width, 1)
        self.told = nn.Linear(schema.hidden, width)
        self.graded = _layers(ctx_dim + width + 1, 2 * width, 1)
        self.kind_head = _layers(ctx_dim, 2 * width, self.num_kinds) if two_stage else None

        self.static_projection = None
        self.room_links = None
        self.route_distance = None
        self.repair_crew = None
        self.center_rooms = False
        self.oxygen_response = None
        self.split_critic = False
        self.expected_macro = None
        self.told_macro = None
        self.graded_macro = None
        self._combat_fields = None
        self.crew_survival = None
        self.atmosphere_safety = None
        self.bounded_safety = False
        self.exit_sector_map = None
        self.burning_sound_id = None
        self.loop_state_kind = None
        self.loop_active_slot = None
        self.bound_cap = 1.0
        self.combat_readiness = False
        self.spare_power = None
        self.waste_guard = None
        self.tactical_routing = False
        self.enemy_room_links = None
        self.fire_vent = None
        self.medbay_power = None
        self.pre_jump_readiness = None
        self.explore_routing = None
        self.fleet_safe_routing = False
        self.fleet_avoid = None
        self.survival_economy = False
        self.o2_rescue_kind = None
        self.economy_guidance = None
        self.v_combat_o2_a = None
        self.v_combat_o2_b = None
        self.loot_wait = False
        self.action_score = False
        self.action_score_head = None
        self.score_bound = None
        self.forward_progress = False
        if static_features:
            table = (
                torch.zeros(schema.names, static_features) if priors is None else torch.from_numpy(priors.matrix.copy())
            )
            self.register_buffer("static_table", table)
            self.static_projection = nn.Linear(static_features, width, bias=False)
            nn.init.zeros_(self.static_projection.weight)

    def add_room_links(self):
        """Add zero reverse projections before creating the optimizer. Consume no random draws."""
        if self.room_links is not None or self.readout != "ship" or not self.two_stage:
            raise ValueError("room links require an unlinked two-stage ship network")
        if not {"player_room", *ROOM_CHILDREN}.issubset(self.schema.kinds):
            raise ValueError("missing room link record kinds")
        self.room_links = nn.ParameterDict(
            (kind, nn.Parameter(self.kind.weight.new_zeros(self.width, self.width))) for kind in ROOM_CHILDREN
        )

    def add_route_distance(self):
        """Attach to a linked two-stage policy before creating the optimizer, with no random draws."""
        if self.room_links is None or self.route_distance is not None:
            raise ValueError("route distance requires room links and can only be added once")
        if "jump" not in self.schema.acts or not {"map", "beacon", "link"}.issubset(self.schema.kinds):
            raise ValueError("missing route distance records")
        weight = self.kind.weight
        self.route_distance = RouteDistance(self.ctx_dim, 1, device=weight.device, dtype=weight.dtype)

    def add_repair_crew(self):
        """Add the crew policy head without drawing from the initialization stream."""
        if self.route_distance is None or self.repair_crew is not None:
            raise ValueError("repair crew requires route distance and can only be added once")
        if "move" not in self.schema.acts:
            raise ValueError("missing crew move action")
        weight = self.kind.weight
        self.repair_crew = RepairCrew(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)

    def add_center_rooms(self):
        """Redistribute the common system message over all our rooms without adding weights."""
        if self.repair_crew is None or self.center_rooms:
            raise ValueError("center rooms requires repair crew and can only be added once")
        self.center_rooms = True

    def add_oxygen_response(self):
        """Attach the oxygen policy head without consuming initialization draws."""
        if not self.center_rooms or self.oxygen_response is not None:
            raise ValueError("oxygen response requires center rooms and can only be added once")
        if "return_stations" not in self.schema.acts:
            raise ValueError("missing return stations action")
        weight = self.kind.weight
        self.oxygen_response = OxygenResponse(self.ctx_dim, 3, device=weight.device, dtype=weight.dtype)

    def _resolve_combat_fields(self):
        if self.readout != "ship":
            raise ValueError("state_combat_mask requires ship readout")
        if self._combat_fields is not None:
            return self._combat_fields
        ps_fields = self.schema.fields[self.player_ship_kind]
        es_fields = self.schema.fields[self.enemy_ship_kind]
        try:
            indices = (
                ps_fields.index("jumping"),
                ps_fields.index("intruder_alert"),
                es_fields.index("hostile"),
                es_fields.index("destroyed"),
            )
        except ValueError as exc:
            raise ValueError("missing ship combat fields in schema") from exc
        self._combat_fields = indices
        return indices

    def state_combat_mask(self, seen) -> torch.Tensor:
        jump_idx, intruder_idx, hostile_idx, destroyed_idx = self._resolve_combat_fields()
        ps_mask = seen.present & (seen.kinds == self.player_ship_kind)
        es_mask = seen.present & (seen.kinds == self.enemy_ship_kind)
        ps_counts = ps_mask.sum(dim=1)
        es_counts = es_mask.sum(dim=1)
        if not bool((ps_counts == 1).all()):
            raise ValueError(f"ship readout requires exactly 1 player_ship per frame, got {ps_counts.tolist()}")
        if not bool((es_counts <= 1).all()):
            raise ValueError(f"ship readout requires at most 1 enemy_ship per frame, got {es_counts.tolist()}")
        ps_known = (seen.states[..., jump_idx] == KNOWN) & (seen.states[..., intruder_idx] == KNOWN)
        ps_bool = ((seen.values[..., jump_idx] == 0.0) | (seen.values[..., jump_idx] == 1.0)) & (
            (seen.values[..., intruder_idx] == 0.0) | (seen.values[..., intruder_idx] == 1.0)
        )
        if not bool((ps_known & ps_bool)[ps_mask].all()):
            raise ValueError("player_ship combat flags must be KNOWN booleans")
        if bool(es_mask.any()):
            es_known = (seen.states[..., hostile_idx] == KNOWN) & (seen.states[..., destroyed_idx] == KNOWN)
            es_bool = ((seen.values[..., hostile_idx] == 0.0) | (seen.values[..., hostile_idx] == 1.0)) & (
                (seen.values[..., destroyed_idx] == 0.0) | (seen.values[..., destroyed_idx] == 1.0)
            )
            if not bool((es_known & es_bool)[es_mask].all()):
                raise ValueError("enemy_ship combat flags must be KNOWN booleans")
        p_jumping = (ps_mask & (seen.values[..., jump_idx] != 0)).any(dim=1)
        p_intruder = (ps_mask & (seen.values[..., intruder_idx] != 0)).any(dim=1)
        e_hostile = (es_mask & (seen.values[..., hostile_idx] != 0)).any(dim=1)
        e_destroyed = (es_mask & (seen.values[..., destroyed_idx] != 0)).any(dim=1)
        return (~p_jumping) & ((e_hostile & ~e_destroyed) | p_intruder)

    def add_split_critic(self):
        """Split A and B into zero-initialized combat and macro heads without consuming RNG draws."""
        if self.oxygen_response is None or self.split_critic:
            raise ValueError("split critic requires oxygen response and can only be added once")
        self._resolve_combat_fields()
        gen = torch.Generator().manual_seed(0x53504C54)
        expected_macro = nn.Sequential(
            _empty_linear(self.ctx_dim, 2 * self.width),
            nn.ReLU(),
            _empty_linear(2 * self.width, 1),
        )
        told_macro = _empty_linear(self.schema.hidden, self.width)
        graded_macro = nn.Sequential(
            _empty_linear(self.ctx_dim + self.width + 1, 2 * self.width),
            nn.ReLU(),
            _empty_linear(2 * self.width, 1),
        )
        with torch.no_grad():
            for first in (expected_macro[0], told_macro, graded_macro[0]):
                nn.init.kaiming_uniform_(first.weight, a=math.sqrt(5), generator=gen)
                nn.init.zeros_(first.bias)
            weight = self.kind.weight
            self.expected_macro = expected_macro.to(device=weight.device, dtype=weight.dtype)
            self.told_macro = told_macro.to(device=weight.device, dtype=weight.dtype)
            self.graded_macro = graded_macro.to(device=weight.device, dtype=weight.dtype)
            for head in (self.expected, self.expected_macro, self.graded, self.graded_macro):
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
        self.split_critic = True

    def add_crew_survival(self):
        """Attach the crew survival policy head without consuming initialization draws."""
        if not self.split_critic or self.crew_survival is not None:
            raise ValueError("crew survival requires split critic and can only be added once")
        if "save_stations" not in self.schema.acts:
            raise ValueError("missing save stations action")
        weight = self.kind.weight
        self.crew_survival = CrewSurvival(self.ctx_dim, 6, device=weight.device, dtype=weight.dtype)

    def add_atmosphere_safety(self):
        """Attach the atmosphere safety policy head without consuming initialization draws."""
        if self.crew_survival is None or self.atmosphere_safety is not None:
            raise ValueError("atmosphere safety requires crew survival and can only be added once")
        if not {"power_up", "power_down", "airlock_open", "open_all"}.issubset(self.schema.acts):
            raise ValueError("missing atmosphere safety actions")
        weight = self.kind.weight
        self.atmosphere_safety = AtmosphereSafety(self.ctx_dim, 3, device=weight.device, dtype=weight.dtype)

    def add_bounded_safety(self, priors=None, *, burning_sound_id=None):
        """Bound safety/routing heads with tanh(cap=1.0), add exit routing and dark-room airlock guard."""
        if self.atmosphere_safety is None or not self.two_stage or self.bounded_safety:
            raise ValueError("bounded safety requires atmosphere safety and can only be added once")
        if priors is not None:
            try:
                resolved = int(priors.lookup("sound", "burning"))
            except KeyError as exc:
                raise ValueError("priors missing sound label 'burning'") from exc
            if burning_sound_id is not None and (type(burning_sound_id) is not int or burning_sound_id != resolved):
                raise ValueError(f"burning_sound_id {burning_sound_id!r} disagrees with priors ({resolved})")
        else:
            if type(burning_sound_id) is not int or burning_sound_id < 0:
                raise ValueError("bounded safety requires priors or a nonnegative integer burning_sound_id")
            resolved = burning_sound_id
        if "loop_state" not in self.schema.kinds:
            raise ValueError("missing loop_state record kind")
        loop_state_kind = self.schema.kind("loop_state")
        if "active" not in self.schema.fields[loop_state_kind]:
            raise ValueError("missing loop_state active field")
        if not {"jump", "open_sector_map"}.issubset(self.schema.acts):
            raise ValueError("missing bounded safety actions")
        weight = self.kind.weight
        self.exit_sector_map = ExitSectorMap(self.ctx_dim, 1, device=weight.device, dtype=weight.dtype)
        self.bounded_safety = True
        self.burning_sound_id = resolved
        self.loop_state_kind = loop_state_kind
        self.loop_active_slot = self.schema.fields[loop_state_kind].index("active")
        self.bound_cap = 1.0

    def add_combat_readiness(self):
        """Attach v13 combat-readiness heads, combat-gated exit routing, and full O2-broken recall protection."""
        if not self.bounded_safety or self.combat_readiness:
            raise ValueError("combat readiness requires bounded safety and can only be added once")
        required = {
            "power_up",
            "power_down",
            "weapon_power_on",
            "weapon_power_off",
            "buy",
            "dismiss",
            "return_stations",
        }
        if not required.issubset(self.schema.acts):
            raise ValueError("missing combat readiness actions")
        self._resolve_combat_fields()
        weight = self.kind.weight
        self.spare_power = SparePower(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)
        self.waste_guard = WasteGuard(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)
        self.combat_readiness = True

    def add_tactical_routing(self):
        """Attach v14 enemy room links, critic LeakyReLU, clean macro grader input, and 4 bounded tactical heads."""
        if not self.combat_readiness or self.tactical_routing:
            raise ValueError("tactical routing requires combat readiness and can only be added once")
        required_kinds = {"enemy_room", *ENEMY_ROOM_CHILDREN, "door", "airlock", "beacon", "link", "map"}
        if not required_kinds.issubset(self.schema.kinds):
            raise ValueError("missing tactical routing record kinds")
        required_acts = {
            "airlock_open",
            "airlock_close",
            "door",
            "close_all",
            "open_map",
            "jump",
            "open_sector_map",
            "power_up",
            "power_down",
            "weapon_power_on",
        }
        if not required_acts.issubset(self.schema.acts):
            raise ValueError("missing tactical routing actions")
        weight = self.kind.weight
        self.enemy_room_links = nn.ParameterDict(
            (kind, nn.Parameter(weight.new_zeros(self.width, self.width))) for kind in ENEMY_ROOM_CHILDREN
        )
        self.fire_vent = FireVent(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)
        self.medbay_power = MedbayPower(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)
        self.pre_jump_readiness = PreJumpReadiness(self.ctx_dim, 1, device=weight.device, dtype=weight.dtype)
        self.explore_routing = ExploreRouting(self.ctx_dim, 2, device=weight.device, dtype=weight.dtype)
        for critic_head in (self.expected, self.expected_macro, self.graded, self.graded_macro):
            if not isinstance(critic_head[1], nn.ReLU):
                raise ValueError("unexpected critic activation layer")
            critic_head[1] = nn.LeakyReLU(0.01)
        self.tactical_routing = True

    def add_fleet_safe_routing(self):
        """Attach v15 fleet_avoid head, re-centered explore/readiness biases, and clean macro grader inputs."""
        if not self.tactical_routing or self.fleet_safe_routing:
            raise ValueError("fleet safe routing requires tactical routing and can only be added once")
        weight = self.kind.weight
        self.fleet_avoid = FleetAvoid(self.ctx_dim, 1, device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            nn.init.constant_(self.pre_jump_readiness.bias, -math.log(4))
            nn.init.constant_(self.explore_routing.bias[0], math.log(2))
            nn.init.constant_(self.explore_routing.bias[1], math.log(4))
        self.fleet_safe_routing = True

    def add_survival_economy(self):
        """Attach v16 O2-rescue, economy-guidance, and O2-aware combat critic heads without RNG draws."""
        if not self.fleet_safe_routing or self.survival_economy:
            raise ValueError("survival economy requires fleet safe routing and can only be added once")
        if not {"upgrade", "upgrade_reactor", "store_open", "buy", "buy_confirm"}.issubset(self.schema.acts):
            raise ValueError("missing survival economy actions")
        if not {"store_item", "weapon"}.issubset(self.schema.kinds):
            raise ValueError("missing survival economy record kinds")
        weight = self.kind.weight
        self.o2_rescue_kind = O2RescueKind(self.ctx_dim, 1, device=weight.device, dtype=weight.dtype)
        self.economy_guidance = EconomyGuidance(self.ctx_dim, 5, device=weight.device, dtype=weight.dtype)
        self.v_combat_o2_a = O2CriticResidual(3, 1, device=weight.device, dtype=weight.dtype)
        self.v_combat_o2_b = O2CriticResidual(3, 1, device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            nn.init.constant_(self.explore_routing.bias[0], math.log(3))
            nn.init.constant_(self.explore_routing.bias[1], math.log(4))
        self.survival_economy = True

    def add_forward_progress(self):
        """Use unscaled forward jump progress with the v16 routing heads and gates."""
        if not self.survival_economy or self.loot_wait or self.action_score or self.forward_progress:
            raise ValueError("forward progress requires survival economy v16 and can only be added once")
        self.forward_progress = True

    def add_loot_wait(self):
        """Enable v17 fixed -log(32) post-kill map-open/departure shift without adding parameters or RNG draws."""
        if self.forward_progress:
            raise ValueError("loot wait is incompatible with forward progress")
        if not self.survival_economy or self.loot_wait:
            raise ValueError("loot wait requires survival economy and can only be added once")
        required_acts = {"open_map", "open_sector_map", "jump", "next_sector"}
        if not required_acts.issubset(self.schema.acts):
            raise ValueError("missing loot wait actions")
        required_kinds = {
            GLOBAL,
            "player_ship",
            "enemy_ship",
            "player_room",
            "system",
            "crew",
            "projectile",
            "dialog",
            "option",
            "map",
            "beacon",
            "loop_state",
        }
        if not required_kinds.issubset(self.schema.kinds):
            raise ValueError("missing loot wait record kinds")
        self.loot_wait = True

    def add_action_score(self):
        """Replace shared candidate output with zero-init per-kind bounded scoring, with no RNG draws."""
        if self.forward_progress:
            raise ValueError("action score is incompatible with forward progress")
        if not self.survival_economy or self.action_score:
            raise ValueError("action score requires survival economy and can only be added once")
        if (
            not isinstance(self.score, nn.Sequential)
            or len(self.score) != 3
            or not isinstance(self.score[0], nn.Linear)
            or not isinstance(self.score[1], nn.ReLU)
            or not isinstance(self.score[2], nn.Linear)
        ):
            raise ValueError("unexpected candidate score layer")
        weight = self.kind.weight
        self.score = nn.Sequential(self.score[0], self.score[1])
        self.action_score_head = ActionScoreHead(
            self.num_kinds, 2 * self.width, device=weight.device, dtype=weight.dtype
        )
        self.action_score = True
        self.score_bound = ACTION_SCORE_BOUND

    def param_groups(self) -> ParamGroups:
        """Strictly disjoint 4-part partition (backbone, policy_head, v_a_head, grader) of all parameters."""

        def collect(*modules):
            return [p for mod in modules if mod is not None for p in mod.parameters()]

        backbone = collect(
            self.kind,
            self.name,
            self.row,
            self.owned,
            self.situation,
            self.encoder,
            self.static_projection,
            self.room_links,
            self.enemy_room_links,
        )
        policy_head = collect(
            self.act,
            self.score,
            self.action_score_head,
            self.kind_head,
            self.route_distance,
            self.repair_crew,
            self.oxygen_response,
            self.crew_survival,
            self.atmosphere_safety,
            self.exit_sector_map,
            self.spare_power,
            self.waste_guard,
            self.fire_vent,
            self.medbay_power,
            self.pre_jump_readiness,
            self.explore_routing,
            self.fleet_avoid,
            self.o2_rescue_kind,
            self.economy_guidance,
        )
        v_a_head = collect(self.expected, self.expected_macro, self.v_combat_o2_a)
        grader = collect(self.told, self.graded, self.v_combat_o2_b, self.told_macro, self.graded_macro)
        return ParamGroups(backbone=backbone, policy_head=policy_head, v_a_head=v_a_head, grader=grader)

    def grader_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Split estimate B parameters into (combat_grader, macro_grader) when split_critic, else (grader, [])."""
        combat = [*self.told.parameters(), *self.graded.parameters()]
        if self.v_combat_o2_b is not None:
            combat.extend(self.v_combat_o2_b.parameters())
        if self.split_critic:
            return combat, [*self.told_macro.parameters(), *self.graded_macro.parameters()]
        return combat, []

    def reset_no_enemy_ship_count(self) -> int:
        """Return and reset the count of frames processed with zero enemy_ship records under readout='ship'."""
        count = self.n_frames_no_enemy_ship
        self.n_frames_no_enemy_ship = 0
        return count

    def grader(self):
        """The parts that are estimate B's own. Every other part is the picker's (estimate A's with it)."""
        return self.param_groups().grader

    def picker(self):
        own = {id(parameter) for parameter in self.grader()}
        return [parameter for parameter in self.parameters() if id(parameter) not in own]

    def _encode(self, x, pad_mask):
        if not torch.is_grad_enabled() or not x.requires_grad:
            return self.encoder(x, src_key_padding_mask=pad_mask)
        for layer in self.encoder.layers:
            x = activation_checkpoint(
                layer, x, src_mask=None, src_key_padding_mask=pad_mask, is_causal=False, use_reentrant=False
            )
        return self.encoder.norm(x) if self.encoder.norm is not None else x

    def _link_rooms(self, seen, own, records):
        """Sum visible child embeddings by player room before attention, once per relation."""
        room = seen.present & (seen.kinds == self.schema.kind("player_room"))
        owner = seen.owners.clamp_min(0)
        linked = seen.present & (seen.owners >= 0) & room.gather(1, owner)
        index = owner.unsqueeze(-1).expand_as(own)
        system = None
        for kind, weight in self.room_links.items():
            member = linked & (seen.kinds == self.schema.kind(kind))
            children = own.masked_fill(~member.unsqueeze(-1), 0)
            totals = torch.zeros_like(own).scatter_add_(1, index, children)
            message = nn.functional.linear(totals, weight)
            records = records + message
            if self.center_rooms and kind == "system":
                equipped = torch.zeros_like(owner).scatter_add_(1, owner, member.long()) > 0
                system = message, equipped
        if system is None:
            return records
        # Keep the sum and the differences between equipped rooms. Count distinct
        # rooms, not child records. Use structure even when projections start at zero.
        message, equipped = system
        mass = message.sum(1, keepdim=True)
        linked_count = equipped.sum(1, keepdim=True).unsqueeze(-1)
        room_count = room.sum(1, keepdim=True).unsqueeze(-1)
        common = equipped.unsqueeze(-1) * (mass / linked_count.clamp_min(1))
        even = room.unsqueeze(-1) * (mass / room_count.clamp_min(1))
        change = (linked_count > 0) & (linked_count < room_count)
        return torch.where(change, records - common + even, records)

    def _link_enemy_rooms(self, seen, own, records):
        """Sum visible child embeddings by enemy room before attention, centering enemy_system messages."""
        room = seen.present & (seen.kinds == self.schema.kind("enemy_room"))
        owner = seen.owners.clamp_min(0)
        linked = seen.present & (seen.owners >= 0) & room.gather(1, owner)
        index = owner.unsqueeze(-1).expand_as(own)
        system = None
        for kind, weight in self.enemy_room_links.items():
            member = linked & (seen.kinds == self.schema.kind(kind))
            children = own.masked_fill(~member.unsqueeze(-1), 0)
            totals = torch.zeros_like(own).scatter_add_(1, index, children)
            message = nn.functional.linear(totals, weight)
            records = records + message
            if kind == "enemy_system":
                equipped = torch.zeros_like(owner).scatter_add_(1, owner, member.long()) > 0
                system = message, equipped
        if system is None:
            return records
        message, equipped = system
        mass = message.sum(1, keepdim=True)
        linked_count = equipped.sum(1, keepdim=True).unsqueeze(-1)
        room_count = room.sum(1, keepdim=True).unsqueeze(-1)
        common = equipped.unsqueeze(-1) * (mass / linked_count.clamp_min(1))
        even = room.unsqueeze(-1) * (mass / room_count.clamp_min(1))
        change = (linked_count > 0) & (linked_count < room_count)
        return torch.where(change, records - common + even, records)

    def read(self, seen):
        """Seen -> one vector per record [B, R, W] and frame context [B, ctx_dim]."""
        known = seen.states == KNOWN
        values = symlog(torch.where(known, seen.values, 0.0))
        row = torch.cat([values, (seen.states == UNKNOWN).float(), known.float()], dim=-1)
        own = self.kind(seen.kinds) + self.name(seen.names) + self.row(row)
        if self.static_projection is not None:
            own = own + self.static_projection(self.static_table[seen.names])
        records = own + self.owned(_at(own, seen.owners))
        if self.room_links is not None:
            records = self._link_rooms(seen, own, records)
        if self.enemy_room_links is not None:
            records = self._link_enemy_rooms(seen, own, records)
        records = self._encode(records, ~seen.present)
        if self.readout == "ship":
            ps_mask = seen.present & (seen.kinds == self.player_ship_kind)
            es_mask = seen.present & (seen.kinds == self.enemy_ship_kind)
            ps_counts = ps_mask.sum(dim=1)
            es_counts = es_mask.sum(dim=1)
            if not bool((ps_counts == 1).all()):
                raise ValueError(f"ship readout requires exactly 1 player_ship per frame, got {ps_counts.tolist()}")
            if not bool((es_counts <= 1).all()):
                raise ValueError(f"ship readout requires at most 1 enemy_ship per frame, got {es_counts.tolist()}")
            n_no_es = int((es_counts == 0).sum().item())
            if n_no_es:
                self.n_frames_no_enemy_ship += n_no_es
            ps_vec = (records * ps_mask.unsqueeze(-1)).sum(dim=1)
            # When es_counts[i] == 0, es_mask[i] is all False -> exact all-zero vector.
            es_vec = (records * es_mask.unsqueeze(-1)).sum(dim=1)
            whole = torch.cat([ps_vec, es_vec, self.situation(seen.situation)], dim=-1)
        else:
            present = seen.present.unsqueeze(-1)
            whole = (records * present).sum(1) / present.sum(1) + self.situation(seen.situation)
        return records, whole

    def _cand_logits(self, seen, records, whole):
        every = whole.unsqueeze(1).expand(-1, seen.acts.shape[1], -1)
        about = [_at(records, seen.first), _at(records, seen.second), self.act(seen.acts), every]
        if self.action_score:
            h = self.score(torch.cat(about, dim=-1))
            acts_safe, in_group, _ = _kind_groups(seen.acts, seen.offered, self.num_kinds)
            raw = (h * self.action_score_head(acts_safe)).sum(dim=-1)
            safe_raw = torch.where(seen.offered, raw, torch.zeros_like(raw))
            group_counts = in_group.sum(dim=-1).clamp_min(1)
            group_means = (in_group * safe_raw.unsqueeze(1)).sum(dim=-1) / group_counts
            cand_means = group_means.gather(1, acts_safe)
            centered = torch.where(seen.offered, raw - cand_means, torch.zeros_like(raw))
            bounded = self.score_bound * torch.tanh(centered / self.score_bound)
            return bounded.masked_fill(~seen.offered, float("-inf"))
        scores = self.score(torch.cat(about, dim=-1)).squeeze(-1)
        if self.route_distance is not None and not self.bounded_safety:
            scores = scores + self.route_distance(whole) * seen.jump_progress
        return scores.masked_fill(~seen.offered, float("-inf"))

    def _shift_acts(self, seen, cand_logits, kind_logits, shifted, kinds, act_names):
        for act_name in act_names:
            act_id = self.schema.act(act_name)
            mask = seen.offered & (seen.acts == act_id)
            delta = _log_mass(shifted, mask) - _log_mass(cand_logits, mask)
            kind_logits = kind_logits + delta * (kinds == act_id)
        return shifted, kind_logits

    def _tactical_routing_step(
        self, seen, cand_logits, kind_logits, whole, kinds, combat_mask, non_combat, pre_jump_hold
    ):
        cap = self.bound_cap
        log4, log8 = math.log(4), math.log(8)
        dtype = seen.exit_jump_progress.dtype
        if self.survival_economy:
            routing_active = non_combat
            # Both features use _fleet_safe_route. Only v16's positive Explore progress is scaled by 0.25.
            progress = seen.fleet_safe_exit_jump_progress if self.forward_progress else seen.survival_exit_jump_progress
            exit_progress = progress * routing_active.unsqueeze(-1)
            at_exit = seen.survival_at_exit * routing_active
            explore_sig = seen.survival_explore_signals * routing_active.unsqueeze(-1).unsqueeze(-1)
            fleet_avoid_sig = seen.survival_fleet_avoid_signals * routing_active.unsqueeze(-1)
            exp_bias, exp_cap = (math.log(3), log4), (0.5 * cap, cap)
        elif self.fleet_safe_routing:
            routing_active = non_combat
            exit_progress = seen.fleet_safe_exit_jump_progress * routing_active.unsqueeze(-1)
            at_exit = seen.fleet_safe_at_exit * routing_active
            explore_sig = seen.fleet_safe_explore_signals * routing_active.unsqueeze(-1).unsqueeze(-1)
            fleet_avoid_sig = seen.fleet_avoid_signals * routing_active.unsqueeze(-1)
            exp_bias, exp_cap = (math.log(2), log4), (0.5 * cap, cap)
        else:
            routing_active = (~combat_mask & ~pre_jump_hold).to(dtype=dtype)
            exit_progress = seen.tactical_exit_jump_progress * routing_active.unsqueeze(-1)
            at_exit = seen.tactical_at_exit * routing_active
            explore_sig = seen.explore_routing_signals * routing_active.unsqueeze(-1).unsqueeze(-1)
            fleet_avoid_sig = None
            exp_bias, exp_cap = (log4, log4), cap

        w_route = _bound(self.route_distance(whole), log4, cap)
        cand_logits, kind_logits = self._shift_acts(
            seen, cand_logits, kind_logits, cand_logits + w_route * exit_progress, kinds, ("jump",)
        )
        w_exit_map = _bound(self.exit_sector_map(whole), log4, cap)
        kind_logits = kind_logits + w_exit_map * at_exit.unsqueeze(-1) * (kinds == self.schema.act("open_sector_map"))
        w_exp = _bound(self.explore_routing(whole), exp_bias, exp_cap).unsqueeze(1)
        cand_logits, kind_logits = self._shift_acts(
            seen, cand_logits, kind_logits, cand_logits + (w_exp * explore_sig).sum(dim=-1), kinds, ("jump",)
        )
        if self.fleet_safe_routing:
            w_fleet = _bound(self.fleet_avoid(whole), -log8, cap)
            cand_logits, kind_logits = self._shift_acts(
                seen, cand_logits, kind_logits, cand_logits + w_fleet * fleet_avoid_sig, kinds, ("jump",)
            )
        return cand_logits, kind_logits

    def _tactical_crew_step(self, seen, cand_logits, kind_logits, whole, kinds, burning_on, *, defer_pilot=False):
        cap = self.bound_cap
        log4, log8 = math.log(4), math.log(8)
        dtype = seen.exit_jump_progress.dtype
        move = self.schema.act("move")
        moves = seen.offered & (seen.acts == move)
        if self.survival_economy:
            keep_dispatch = (~(seen.survival_dark_low_hp_move.bool() & burning_on)).to(dtype=dtype)
            rep_0 = seen.survival_repair_signals[..., 0] * keep_dispatch
            rep_1 = seen.survival_repair_signals[..., 1]
            send_raw, hold, pilot_raw = seen.survival_oxygen_signals.unbind(dim=-1)
            o2_broken_flag = seen.survival_o2_broken
        else:
            keep_dispatch = (~(seen.tactical_dark_low_hp_move.bool() & burning_on)).to(dtype=dtype)
            rep_0 = seen.tactical_repair_signals[..., 0] * keep_dispatch
            rep_1 = seen.tactical_repair_signals[..., 1]
            send_raw, hold, pilot_raw = seen.tactical_oxygen_signals.unbind(dim=-1)
            o2_broken_flag = seen.tactical_o2_broken
        repair_sig = torch.stack([rep_0, rep_1], dim=-1)
        weights = _bound(self.repair_crew(whole), (log8, -log8), cap).unsqueeze(1)
        shifted = cand_logits + (weights * repair_sig).sum(dim=-1)

        send = send_raw * keep_dispatch
        n_dispatch = (moves & send.bool()).sum(dim=-1, keepdim=True)
        pilot = pilot_raw * send * (n_dispatch >= 2).to(dtype=dtype)
        boost, recall, relief = _bound(self.oxygen_response(whole), (log8, -log8, -log8), cap).split(1, dim=-1)
        shifted = shifted + send * boost
        ret_act = self.schema.act("return_stations")
        o2_ret_offered = o2_broken_flag.bool().unsqueeze(-1) & (seen.acts == ret_act)
        pending = ((hold.bool() | o2_ret_offered) & seen.offered).any(-1, keepdim=True)
        kind_logits = kind_logits + recall * pending * (kinds == ret_act)

        staff_h, abandon_h, save_h, retreat_m, leave_m, recall_m = seen.survival_signals.unbind(dim=-1)
        w_staff, w_abandon, w_save, w_retreat, w_leave, w_recall = _bound(
            self.crew_survival(whole), (log8, -log8, -log8, log8, -log8, -log8), cap
        ).split(1, dim=-1)
        shifted = shifted + staff_h * w_staff + abandon_h * w_abandon + retreat_m * w_retreat + leave_m * w_leave
        save_bad = (save_h.bool() & seen.offered).any(-1, keepdim=True)
        recall_bad = (recall_m.bool() & seen.offered).any(-1, keepdim=True)
        kind_logits = kind_logits + w_save * save_bad * (kinds == self.schema.act("save_stations"))
        kind_logits = kind_logits + w_recall * recall_bad * (kinds == ret_act)

        delta = _log_mass(shifted, moves) - _log_mass(cand_logits, moves)
        kind_logits = kind_logits + delta * (kinds == move)
        if self.survival_economy:
            w_o2_kind = _bound(self.o2_rescue_kind(whole), log4, cap)
            kind_logits = kind_logits + w_o2_kind * (moves & send.bool()).any(-1, keepdim=True) * (kinds == move)
        dispatch = moves & send.bool()
        if defer_pilot:
            return shifted, kind_logits, (dispatch, pilot, relief, send)
        tilted = shifted + pilot * relief
        correction = _log_mass(shifted, dispatch) - _log_mass(tilted, dispatch)
        cand_logits = tilted + send * correction
        return cand_logits, kind_logits

    def _policy_tactical(self, seen, cand_logits, kind_logits, whole):
        cap = self.bound_cap
        log4, log8 = math.log(4), math.log(8)
        kinds = torch.arange(self.num_kinds, device=kind_logits.device)
        dtype = seen.exit_jump_progress.dtype
        base_cand_logits = cand_logits if self.action_score else None
        if self.action_score:
            cand_logits = torch.zeros_like(base_cand_logits)

        combat_mask = self.state_combat_mask(seen)
        non_combat = (~combat_mask).to(dtype=dtype)
        burning_loop = (
            seen.present
            & (seen.kinds == self.loop_state_kind)
            & (seen.names == self.burning_sound_id)
            & (seen.states[..., self.loop_active_slot] == KNOWN)
        )
        burning_off = (burning_loop & (seen.values[..., self.loop_active_slot] == 0.0)).any(dim=1, keepdim=True)
        burning_on = (burning_loop & (seen.values[..., self.loop_active_slot] == 1.0)).any(dim=1, keepdim=True)
        pre_jump_hold = (
            seen.pre_jump_hold_flags[:, 0].bool() | (seen.pre_jump_hold_flags[:, 1].bool() & burning_on.squeeze(-1))
        ) & (~combat_mask)

        cand_logits, kind_logits = self._tactical_routing_step(
            seen, cand_logits, kind_logits, whole, kinds, combat_mask, non_combat, pre_jump_hold
        )
        pilot_tilt = None
        if self.action_score:
            cand_logits, kind_logits, pilot_tilt = self._tactical_crew_step(
                seen, cand_logits, kind_logits, whole, kinds, burning_on, defer_pilot=True
            )
        else:
            cand_logits, kind_logits = self._tactical_crew_step(
                seen, cand_logits, kind_logits, whole, kinds, burning_on
            )

        repower_o2, depower_o2, grat_air = seen.atmosphere_signals.unbind(dim=-1)
        grat_air = torch.maximum(grat_air, seen.dark_visibly_clean_airlock * burning_off.to(grat_air.dtype))
        w_repower, w_depower, w_grat = _bound(self.atmosphere_safety(whole), (log8, -log8, -log8), cap).split(1, dim=-1)
        cand_logits, kind_logits = self._shift_acts(
            seen,
            cand_logits,
            kind_logits,
            cand_logits + repower_o2 * w_repower + depower_o2 * w_depower + grat_air * w_grat,
            kinds,
            ("power_up", "power_down", "airlock_open", "open_all"),
        )

        sp_sig = seen.survival_spare_power_signals if self.survival_economy else seen.spare_power_signals
        unnec_dep, repower_core = sp_sig.unbind(dim=-1)
        nc = non_combat.unsqueeze(-1)
        wpo_id = self.schema.act("weapon_power_off")
        unnec_dep = torch.where(seen.acts == wpo_id, unnec_dep * nc, unnec_dep)
        repower_core = repower_core * nc
        w_dep, w_rep = _bound(self.spare_power(whole), (-log8, log4), cap).split(1, dim=-1)
        cand_logits, kind_logits = self._shift_acts(
            seen,
            cand_logits,
            kind_logits,
            cand_logits + unnec_dep * w_dep + repower_core * w_rep,
            kinds,
            ("power_up", "power_down", "weapon_power_on", "weapon_power_off"),
        )

        dp_buy, dis_norm = seen.waste_guard_signals.unbind(dim=-1)
        w_dp, w_dis = _bound(self.waste_guard(whole), (-log8, -log8), cap).split(1, dim=-1)
        cand_logits, kind_logits = self._shift_acts(
            seen,
            cand_logits,
            kind_logits,
            cand_logits + dp_buy * w_dp + dis_norm * w_dis,
            kinds,
            ("buy", "dismiss"),
        )

        vent_fire, close_air_raw = seen.fire_vent_signals.unbind(dim=-1)
        close_air = close_air_raw * burning_off.to(close_air_raw.dtype)
        w_vf, w_ca = _bound(self.fire_vent(whole), (log4, log4), cap).split(1, dim=-1)
        cand_logits, kind_logits = self._shift_acts(
            seen,
            cand_logits,
            kind_logits,
            cand_logits + vent_fire * w_vf + close_air * w_ca,
            kinds,
            ("airlock_open", "door", "airlock_close", "close_all"),
        )

        med_up, med_down_raw = seen.medbay_power_signals.unbind(dim=-1)
        med_down = med_down_raw * combat_mask.unsqueeze(-1).to(med_down_raw.dtype)
        w_mu, w_md = _bound(self.medbay_power(whole), (log4, log4), cap).split(1, dim=-1)
        cand_logits, kind_logits = self._shift_acts(
            seen,
            cand_logits,
            kind_logits,
            cand_logits + med_up * w_mu + med_down * w_md,
            kinds,
            ("power_up", "power_down"),
        )

        if self.fleet_safe_routing:
            pjr_acts = (seen.acts == self.schema.act("jump")) | (seen.acts == self.schema.act("open_sector_map"))
            pjr_sig = (pre_jump_hold.unsqueeze(-1) & pjr_acts).to(dtype=cand_logits.dtype)
            w_pjr = _bound(self.pre_jump_readiness(whole), -log4, cap)
            cand_logits, kind_logits = self._shift_acts(
                seen,
                cand_logits,
                kind_logits,
                cand_logits + pjr_sig * w_pjr,
                kinds,
                ("jump", "open_sector_map"),
            )
        else:
            pjr_acts = (
                (seen.acts == self.schema.act("open_map"))
                | (seen.acts == self.schema.act("jump"))
                | (seen.acts == self.schema.act("open_sector_map"))
            )
            pjr_sig = (pre_jump_hold.unsqueeze(-1) & pjr_acts).to(dtype=cand_logits.dtype)
            w_pjr = _bound(self.pre_jump_readiness(whole), -log8, cap)
            cand_logits, kind_logits = self._shift_acts(
                seen,
                cand_logits,
                kind_logits,
                cand_logits + pjr_sig * w_pjr,
                kinds,
                ("open_map", "jump", "open_sector_map"),
            )

        if self.survival_economy:
            econ_sig = seen.economy_guidance_signals * non_combat.unsqueeze(-1).unsqueeze(-1)
            w_econ = _bound(
                self.economy_guidance(whole),
                (log4, -log4, math.log(3), math.log(2), math.log(3)),
                (cap, cap, 0.5 * cap, 0.5 * cap, 0.5 * cap),
            ).unsqueeze(1)
            cand_logits, kind_logits = self._shift_acts(
                seen,
                cand_logits,
                kind_logits,
                cand_logits + (w_econ * econ_sig).sum(dim=-1),
                kinds,
                ("upgrade", "upgrade_reactor", "store_open", "buy", "buy_confirm"),
            )
        if self.action_score:
            dispatch, pilot, relief, send = pilot_tilt
            bonus = torch.where(seen.offered, cand_logits, torch.zeros_like(cand_logits))
            cand_logits = base_cand_logits + bonus
            tilted = cand_logits + pilot * relief
            correction = _log_mass(cand_logits, dispatch) - _log_mass(tilted, dispatch)
            cand_logits = tilted + send * correction
        if self.loot_wait:
            burning_rows = seen.present & (seen.kinds == self.loop_state_kind) & (seen.names == self.burning_sound_id)
            loot_burning_off = (burning_rows.sum(dim=1) == 1) & burning_off.squeeze(-1)
            open_hold = (seen.loot_wait_flags[:, 0] > 0.5) & loot_burning_off
            dep_hold = (seen.loot_wait_flags[:, 1] > 0.5) & loot_burning_off
            open_map_id = self.schema.act("open_map")
            open_sector_map_id = self.schema.act("open_sector_map")
            jump_id = self.schema.act("jump")
            next_sector_id = self.schema.act("next_sector")
            open_acts = (seen.acts == open_map_id) | (seen.acts == open_sector_map_id)
            dep_acts = (seen.acts == jump_id) | (seen.acts == next_sector_id)
            target_cands = (open_hold.unsqueeze(-1) & open_acts) | (dep_hold.unsqueeze(-1) & dep_acts)
            apply_row = (seen.offered & target_cands).any(dim=-1) & (seen.offered & ~target_cands).any(dim=-1)
            shift_kinds = (
                (apply_row & open_hold).unsqueeze(-1) & ((kinds == open_map_id) | (kinds == open_sector_map_id))
            ) | ((apply_row & dep_hold).unsqueeze(-1) & ((kinds == jump_id) | (kinds == next_sector_id)))
            kind_logits = kind_logits + shift_kinds.to(dtype=kind_logits.dtype) * LOOT_WAIT_SHIFT
        return two_stage_distribution(
            kind_logits,
            cand_logits,
            seen.acts,
            seen.offered,
            self.num_kinds,
            entropy_cand_logits=base_cand_logits,
        )

    def _policy_bounded(self, seen, cand_logits, kind_logits, whole):
        if self.tactical_routing:
            return self._policy_tactical(seen, cand_logits, kind_logits, whole)
        cap = self.bound_cap
        log4, log8 = math.log(4), math.log(8)
        kinds = torch.arange(self.num_kinds, device=kind_logits.device)

        if self.combat_readiness:
            non_combat = (~self.state_combat_mask(seen)).to(dtype=seen.exit_jump_progress.dtype)
            exit_progress = seen.exit_jump_progress * non_combat.unsqueeze(-1)
            at_exit = seen.at_exit * non_combat
        else:
            non_combat = None
            exit_progress = seen.exit_jump_progress
            at_exit = seen.at_exit

        jump_id = self.schema.act("jump")
        w_route = _bound(self.route_distance(whole), log4, cap)
        shifted_jump = cand_logits + w_route * exit_progress
        jumps = seen.offered & (seen.acts == jump_id)
        delta_jump = _log_mass(shifted_jump, jumps) - _log_mass(cand_logits, jumps)
        kind_logits = kind_logits + delta_jump * (kinds == jump_id)
        cand_logits = shifted_jump

        open_sector_map_id = self.schema.act("open_sector_map")
        w_exit_map = _bound(self.exit_sector_map(whole), log4, cap)
        kind_logits = kind_logits + w_exit_map * at_exit.unsqueeze(-1) * (kinds == open_sector_map_id)

        move = self.schema.act("move")
        moves = seen.offered & (seen.acts == move)
        weights = _bound(self.repair_crew(whole), (log8, -log8), cap).unsqueeze(1)
        shifted = cand_logits + (weights * seen.repair_signals).sum(dim=-1)

        send, hold, pilot = seen.oxygen_signals.unbind(dim=-1)
        boost, recall, relief = _bound(self.oxygen_response(whole), (log8, -log8, -log8), cap).split(1, dim=-1)
        shifted = shifted + send * boost
        ret_act = self.schema.act("return_stations")
        if self.combat_readiness:
            o2_ret_offered = seen.o2_broken.bool().unsqueeze(-1) & (seen.acts == ret_act)
            pending = ((hold.bool() | o2_ret_offered) & seen.offered).any(-1, keepdim=True)
        else:
            pending = (hold.bool() & seen.offered).any(-1, keepdim=True)
        kind_logits = kind_logits + recall * pending * (kinds == ret_act)

        staff_h, abandon_h, save_h, retreat_m, leave_m, recall_m = seen.survival_signals.unbind(dim=-1)
        w_staff, w_abandon, w_save, w_retreat, w_leave, w_recall = _bound(
            self.crew_survival(whole), (log8, -log8, -log8, log8, -log8, -log8), cap
        ).split(1, dim=-1)
        shifted = shifted + staff_h * w_staff + abandon_h * w_abandon + retreat_m * w_retreat + leave_m * w_leave
        save_bad = (save_h.bool() & seen.offered).any(-1, keepdim=True)
        recall_bad = (recall_m.bool() & seen.offered).any(-1, keepdim=True)
        kind_logits = kind_logits + w_save * save_bad * (kinds == self.schema.act("save_stations"))
        kind_logits = kind_logits + w_recall * recall_bad * (kinds == ret_act)

        delta = _log_mass(shifted, moves) - _log_mass(cand_logits, moves)
        kind_logits = kind_logits + delta * (kinds == move)

        dispatch = moves & send.bool()
        tilted = shifted + pilot * relief
        correction = _log_mass(shifted, dispatch) - _log_mass(tilted, dispatch)
        cand_logits = tilted + send * correction

        repower_o2, depower_o2, grat_air = seen.atmosphere_signals.unbind(dim=-1)
        burning_off = (
            seen.present
            & (seen.kinds == self.loop_state_kind)
            & (seen.names == self.burning_sound_id)
            & (seen.states[..., self.loop_active_slot] == KNOWN)
            & (seen.values[..., self.loop_active_slot] == 0.0)
        ).any(dim=1, keepdim=True)
        grat_air = torch.maximum(grat_air, seen.dark_visibly_clean_airlock * burning_off.to(grat_air.dtype))
        w_repower, w_depower, w_grat = _bound(self.atmosphere_safety(whole), (log8, -log8, -log8), cap).split(1, dim=-1)
        shifted_atm = cand_logits + repower_o2 * w_repower + depower_o2 * w_depower + grat_air * w_grat
        for act_name in ("power_up", "power_down", "airlock_open", "open_all"):
            act_id = self.schema.act(act_name)
            mask = seen.offered & (seen.acts == act_id)
            atm_delta = _log_mass(shifted_atm, mask) - _log_mass(cand_logits, mask)
            kind_logits = kind_logits + atm_delta * (kinds == act_id)
        cand_logits = shifted_atm

        if self.combat_readiness:
            unnec_dep, repower_core = seen.spare_power_signals.unbind(dim=-1)
            nc = non_combat.unsqueeze(-1)
            wpo_id = self.schema.act("weapon_power_off")
            unnec_dep = torch.where(seen.acts == wpo_id, unnec_dep * nc, unnec_dep)
            repower_core = repower_core * nc
            w_dep, w_rep = _bound(self.spare_power(whole), (-log8, log4), cap).split(1, dim=-1)
            shifted_sp = cand_logits + unnec_dep * w_dep + repower_core * w_rep
            for act_name in ("power_up", "power_down", "weapon_power_on", "weapon_power_off"):
                act_id = self.schema.act(act_name)
                mask = seen.offered & (seen.acts == act_id)
                sp_delta = _log_mass(shifted_sp, mask) - _log_mass(cand_logits, mask)
                kind_logits = kind_logits + sp_delta * (kinds == act_id)
            cand_logits = shifted_sp

            dp_buy, dis_norm = seen.waste_guard_signals.unbind(dim=-1)
            w_dp, w_dis = _bound(self.waste_guard(whole), (-log8, -log8), cap).split(1, dim=-1)
            shifted_wg = cand_logits + dp_buy * w_dp + dis_norm * w_dis
            for act_name in ("buy", "dismiss"):
                act_id = self.schema.act(act_name)
                mask = seen.offered & (seen.acts == act_id)
                wg_delta = _log_mass(shifted_wg, mask) - _log_mass(cand_logits, mask)
                kind_logits = kind_logits + wg_delta * (kinds == act_id)
            cand_logits = shifted_wg

        return two_stage_distribution(kind_logits, cand_logits, seen.acts, seen.offered, self.num_kinds)

    def _policy(self, seen, records, whole):
        cand_logits = self._cand_logits(seen, records, whole)
        kind_logits = self.kind_head(whole)
        if self.bounded_safety:
            return self._policy_bounded(seen, cand_logits, kind_logits, whole)
        if self.repair_crew is not None:
            move = self.schema.act("move")
            moves = seen.offered & (seen.acts == move)
            kinds = torch.arange(self.num_kinds, device=kind_logits.device)
            weights = self.repair_crew(whole).unsqueeze(1)
            shifted = cand_logits + (weights * seen.repair_signals).sum(dim=-1)
            if self.oxygen_response is not None:
                send, hold, pilot = seen.oxygen_signals.unbind(dim=-1)
                boost, recall, relief = self.oxygen_response(whole).split(1, dim=-1)
                shifted = shifted + send * boost
                pending = (hold.bool() & seen.offered).any(-1, keepdim=True)
                kind_logits = kind_logits + recall * pending * (kinds == self.schema.act("return_stations"))
            if self.crew_survival is not None:
                staff_h, abandon_h, save_h, retreat_m, leave_m, recall_m = seen.survival_signals.unbind(dim=-1)
                w_staff, w_abandon, w_save, w_retreat, w_leave, w_recall = self.crew_survival(whole).split(1, dim=-1)
                shifted = (
                    shifted + staff_h * w_staff + abandon_h * w_abandon + retreat_m * w_retreat + leave_m * w_leave
                )
                save_bad = (save_h.bool() & seen.offered).any(-1, keepdim=True)
                recall_bad = (recall_m.bool() & seen.offered).any(-1, keepdim=True)
                kind_logits = kind_logits + w_save * save_bad * (kinds == self.schema.act("save_stations"))
                kind_logits = kind_logits + w_recall * recall_bad * (kinds == self.schema.act("return_stations"))

            # Within-move softmax divides out the change in total weight. Put that
            # factor on the move kind so the odds shift holds against every action.
            delta = _log_mass(shifted, moves) - _log_mass(cand_logits, moves)
            kind_logits = kind_logits + delta * (kinds == move)
            cand_logits = shifted
            if self.oxygen_response is not None:
                # Reallocate only the dispatch mass. The pilot weight cannot change
                # either the dispatch odds or the total probability of moving.
                dispatch = moves & send.bool()
                tilted = shifted + pilot * relief
                correction = _log_mass(shifted, dispatch) - _log_mass(tilted, dispatch)
                cand_logits = tilted + send * correction
            if self.atmosphere_safety is not None:
                repower_o2, depower_o2, grat_air = seen.atmosphere_signals.unbind(dim=-1)
                w_repower, w_depower, w_grat = self.atmosphere_safety(whole).split(1, dim=-1)
                shifted_atm = cand_logits + repower_o2 * w_repower + depower_o2 * w_depower + grat_air * w_grat
                for act_name in ("power_up", "power_down", "airlock_open", "open_all"):
                    act_id = self.schema.act(act_name)
                    mask = seen.offered & (seen.acts == act_id)
                    atm_delta = _log_mass(shifted_atm, mask) - _log_mass(cand_logits, mask)
                    kind_logits = kind_logits + atm_delta * (kinds == act_id)
                cand_logits = shifted_atm
        return two_stage_distribution(kind_logits, cand_logits, seen.acts, seen.offered, self.num_kinds)

    def _scores(self, seen, records, whole):
        if self.two_stage:
            return self._policy(seen, records, whole)[0]
        return self._cand_logits(seen, records, whole)

    @staticmethod
    def borrowed(whole):
        """The picker's vector of a frame as estimate B reads it: the values, with no way back for B's
        learning."""
        return whole.detach()

    def _expect(self, whole):
        return self.expected(whole).squeeze(-1)

    def _expect_split(self, whole, combat, o2_feats=None):
        out = whole.new_zeros(len(whole))
        if bool(combat.any()):
            combat_val = self.expected(whole).squeeze(-1)
            if self.survival_economy:
                if o2_feats is None:
                    raise ValueError("survival economy requires survival_o2_feats for _expect_split")
                combat_val = combat_val + self.v_combat_o2_a(o2_feats).squeeze(-1)
            out = torch.where(combat, combat_val, out)
        if bool((~combat).any()):
            out = torch.where(combat, out, self.expected_macro(whole).squeeze(-1))
        return out

    def _grade(self, whole, hidden):
        told = hidden.told.unsqueeze(-1)
        values = symlog(torch.where(told, hidden.values, 0.0))
        told_of = self.told(values) * told
        return self.graded(torch.cat([self.borrowed(whole), told_of, told], dim=-1)).squeeze(-1)

    def _grade_split(self, whole, hidden, combat, o2_feats=None):
        told = hidden.told.unsqueeze(-1)
        borrowed = self.borrowed(whole)
        out = borrowed.new_zeros(len(borrowed))
        has_combat = bool(combat.any())
        has_macro = bool((~combat).any())
        values = symlog(torch.where(told, hidden.values, 0.0)) if (has_combat or not self.fleet_safe_routing) else None
        if has_combat:
            told_c = self.told(values) * told
            combat_val = self.graded(torch.cat([borrowed, told_c, told], dim=-1)).squeeze(-1)
            if self.survival_economy:
                if o2_feats is None:
                    raise ValueError("survival economy requires survival_o2_feats for _grade_split")
                combat_val = combat_val + self.v_combat_o2_b(o2_feats).squeeze(-1)
            out = torch.where(combat, combat_val, out)
        if has_macro:
            borrowed_m = borrowed
            if self.tactical_routing and not self.survival_economy and self.readout == "ship":
                borrowed_m = borrowed.clone()
                borrowed_m[:, self.width : 2 * self.width] = 0.0
            if self.fleet_safe_routing:
                told_m = borrowed_m.new_zeros((len(borrowed_m), self.width))
                told_in_m = torch.zeros_like(told)
            else:
                told_m = self.told_macro(values) * told
                told_in_m = told
            out = torch.where(
                combat, out, self.graded_macro(torch.cat([borrowed_m, told_m, told_in_m], dim=-1)).squeeze(-1)
            )
        return out

    def policy_and_values(self, seen, hidden=None) -> PolicyValues:
        """Single read returning exact joint log-probabilities, entropy terms (including h_loss), A, and B."""
        records, whole = self.read(seen)
        if self.two_stage:
            log_p, h_total, h_kind, h_within, h_loss = self._policy(seen, records, whole)
        else:
            log_p, h_total = spread(self._scores(seen, records, whole), seen.offered)
            h_kind, h_within = _flat_entropy_parts(log_p, h_total, seen.acts, seen.offered, self.num_kinds)
            h_loss = h_total
        if self.split_critic:
            combat = self.state_combat_mask(seen)
            o2_feats = seen.survival_o2_feats
            expected = self._expect_split(whole, combat, o2_feats)
            graded = None if hidden is None else self._grade_split(whole, hidden, combat, o2_feats)
        else:
            expected = self._expect(whole)
            graded = None if hidden is None else self._grade(whole, hidden)
        return PolicyValues(log_p, h_total, h_kind, h_within, h_loss, expected, graded)

    def scores(self, seen):
        """A score per candidate [B, C] (exact joint log-prob when two_stage=True); unoffered rows are -inf."""
        return self._scores(seen, *self.read(seen))

    def expect(self, seen):
        """Estimate A [B]: the value from what is visible."""
        whole = self.read(seen)[1]
        if self.split_critic:
            return self._expect_split(whole, self.state_combat_mask(seen), seen.survival_o2_feats)
        return self._expect(whole)

    def grade(self, seen, hidden):
        """Estimate B [B]: the value from what is visible and the hidden part."""
        whole = self.read(seen)[1]
        if self.split_critic:
            return self._grade_split(whole, hidden, self.state_combat_mask(seen), seen.survival_o2_feats)
        return self._grade(whole, hidden)

    def forward(self, seen, hidden):
        """Scores, estimate A and estimate B from one reading of the frames."""
        records, whole = self.read(seen)
        if self.split_critic:
            combat = self.state_combat_mask(seen)
            o2_feats = seen.survival_o2_feats
            return (
                self._scores(seen, records, whole),
                self._expect_split(whole, combat, o2_feats),
                self._grade_split(whole, hidden, combat, o2_feats),
            )
        return self._scores(seen, records, whole), self._expect(whole), self._grade(whole, hidden)


def spread(scores, offered):
    """Scores -> log-probabilities and the entropy of each row. offered [B, C] says which places are
    candidates: a place that is none has probability zero and adds nothing to the entropy. It is the mask
    that says so and not the score: a candidate whose score is minus infinity or not a number makes the
    entropy of its frame not a number."""
    logs = torch.log_softmax(scores.masked_fill(~offered, float("-inf")), dim=-1)
    held = torch.where(offered, logs, torch.zeros_like(logs))
    return logs, -(held.exp() * held).sum(-1)


def _table_hash(net):
    if net.static_projection is None:
        return None
    table = net.static_table.detach().cpu().numpy().astype("<f4", copy=False)
    return hashlib.sha256(table.tobytes()).hexdigest()


LEGACY_CHECKPOINT_VERSION = 2  # 2: stateless symlog scaling (readout="mean", two_stage=False only)
CHECKPOINT_VERSION = 3  # 3: explicit readout and two_stage architecture metadata
ROOM_LINK_VERSION = 4  # Only linked networks use this format. Legacy saves stay byte-compatible.
ROUTE_DISTANCE_VERSION = 5  # Linked networks with a learned coefficient for jump progress.
REPAIR_CREW_VERSION = 6  # Route networks with learned crew repair preferences.
CENTER_ROOMS_VERSION = 7  # Repair networks with centered system-to-room messages.
OXYGEN_RESPONSE_VERSION = 8  # Centered networks with learned oxygen repair preferences.
SPLIT_CRITIC_VERSION = 9  # Oxygen networks with zero-initialized combat and macro value heads.
CREW_SURVIVAL_VERSION = 10  # Split-critic networks with learned helm and medbay crew survival preferences.
ATMOSPHERE_SAFETY_VERSION = 11  # Crew-survival networks with learned O2 power and airlock safety preferences.
BOUNDED_SAFETY_VERSION = 12  # Atmosphere-safety networks with bounded heads, exit routing, and dark-room airlocks.
COMBAT_READINESS_VERSION = 13  # Bounded-safety networks with combat-gated routing, O2 hold, spare-power & waste guards.
TACTICAL_ROUTING_VERSION = 14  # Combat-readiness networks with enemy links, LeakyReLU critics, & 4 tactical heads.
FLEET_SAFE_ROUTING_VERSION = 15  # Tactical-routing networks with fleet-safe routing, fleet_avoid, & clean macro B.
SURVIVAL_ECONOMY_VERSION = 16  # Fleet-safe networks with O2 revival, balanced explore, economy guidance, & V_macro_B.
LOOT_WAIT_VERSION = 17  # Survival-economy networks with fixed -log(32) post-kill map-open/departure hold.
ACTION_SCORE_VERSION = (
    18  # Survival-economy networks with per-kind bounded candidate scoring decoupled from kind deltas.
)
FORWARD_PROGRESS_VERSION = 19  # Survival-economy networks with full forward progress in Explore.


def checkpoint(net):
    digest = _table_hash(net)
    if net.schema.bundle is not None and digest != net.matrix_sha256:
        raise ValueError("static table changed since construction")
    version = ROOM_LINK_VERSION if net.room_links is not None else CHECKPOINT_VERSION
    if net.route_distance is not None:
        version = ROUTE_DISTANCE_VERSION
    if net.repair_crew is not None:
        version = REPAIR_CREW_VERSION
    if net.center_rooms:
        version = CENTER_ROOMS_VERSION
    if net.oxygen_response is not None:
        version = OXYGEN_RESPONSE_VERSION
    if net.split_critic:
        version = SPLIT_CRITIC_VERSION
    if net.crew_survival is not None:
        version = CREW_SURVIVAL_VERSION
    if net.atmosphere_safety is not None:
        version = ATMOSPHERE_SAFETY_VERSION
    if net.bounded_safety:
        version = BOUNDED_SAFETY_VERSION
    if net.combat_readiness:
        version = COMBAT_READINESS_VERSION
    if net.tactical_routing:
        version = TACTICAL_ROUTING_VERSION
    if net.fleet_safe_routing:
        version = FLEET_SAFE_ROUTING_VERSION
    if net.survival_economy:
        version = SURVIVAL_ECONOMY_VERSION
    if net.loot_wait:
        version = LOOT_WAIT_VERSION
    if net.action_score:
        version = ACTION_SCORE_VERSION
    if net.forward_progress is not False:
        if version != SURVIVAL_ECONOMY_VERSION or net.forward_progress is not True:
            raise ValueError("invalid forward progress configuration")
        version = FORWARD_PROGRESS_VERSION
    return {
        "version": version,
        **({"room_links": True} if net.room_links is not None else {}),
        **({"route_distance": True} if net.route_distance is not None else {}),
        **({"repair_crew": True} if net.repair_crew is not None else {}),
        **({"center_rooms": True} if net.center_rooms else {}),
        **({"oxygen_response": True} if net.oxygen_response is not None else {}),
        **({"split_critic": True} if net.split_critic else {}),
        **({"crew_survival": True} if net.crew_survival is not None else {}),
        **({"atmosphere_safety": True} if net.atmosphere_safety is not None else {}),
        **({"bounded_safety": True, "burning_sound_id": net.burning_sound_id} if net.bounded_safety else {}),
        **({"combat_readiness": True} if net.combat_readiness else {}),
        **({"tactical_routing": True} if net.tactical_routing else {}),
        **({"fleet_safe_routing": True} if net.fleet_safe_routing else {}),
        **({"survival_economy": True} if net.survival_economy else {}),
        **({"loot_wait": True} if net.loot_wait else {}),
        **({"action_score": True, "score_bound": net.score_bound} if net.action_score else {}),
        **({"forward_progress": True} if net.forward_progress else {}),
        "schema_digest": net.schema.digest(),
        "bundle_id": net.schema.bundle,
        "matrix_sha256": digest,
        "names": net.schema.names,
        "static_features": 0 if net.static_projection is None else net.static_projection.in_features,
        "width": net.width,
        "layers": net.layers,
        "heads": net.heads,
        "readout": net.readout,
        "two_stage": net.two_stage,
        "state_dict": deepcopy(net.state_dict()),
    }


_FEATURE_VERSIONS = (
    (ROOM_LINK_VERSION, "room_links", "room links"),
    (ROUTE_DISTANCE_VERSION, "route_distance", "route distance"),
    (REPAIR_CREW_VERSION, "repair_crew", "repair crew"),
    (CENTER_ROOMS_VERSION, "center_rooms", "center rooms"),
    (OXYGEN_RESPONSE_VERSION, "oxygen_response", "oxygen response"),
    (SPLIT_CRITIC_VERSION, "split_critic", "split critic"),
    (CREW_SURVIVAL_VERSION, "crew_survival", "crew survival"),
    (ATMOSPHERE_SAFETY_VERSION, "atmosphere_safety", "atmosphere safety"),
)


def _parse_checkpoint_features(payload, version):
    forward_progress = version == FORWARD_PROGRESS_VERSION
    if ("forward_progress" in payload) != forward_progress or (
        forward_progress and payload["forward_progress"] is not True
    ):
        raise ValueError("checkpoint schema mismatch: forward progress")
    action_score = version == ACTION_SCORE_VERSION
    if (
        ("action_score" in payload) != action_score
        or ("score_bound" in payload) != action_score
        or (
            action_score
            and (
                payload["action_score"] is not True
                or type(payload["score_bound"]) is not float
                or payload["score_bound"] != ACTION_SCORE_BOUND
            )
        )
    ):
        raise ValueError("checkpoint schema mismatch: action score")
    if action_score:
        if "loot_wait" in payload and payload["loot_wait"] is not True:
            raise ValueError("checkpoint schema mismatch: loot wait")
        loot_wait = payload.get("loot_wait") is True
    else:
        loot_wait = version == LOOT_WAIT_VERSION
        if ("loot_wait" in payload) != loot_wait or (loot_wait and payload["loot_wait"] is not True):
            raise ValueError("checkpoint schema mismatch: loot wait")
    survival_econ = version == SURVIVAL_ECONOMY_VERSION or loot_wait or action_score or forward_progress
    if ("survival_economy" in payload) != survival_econ or (survival_econ and payload["survival_economy"] is not True):
        raise ValueError("checkpoint schema mismatch: survival economy")
    fleet_safe = version == FLEET_SAFE_ROUTING_VERSION or survival_econ
    if ("fleet_safe_routing" in payload) != fleet_safe or (fleet_safe and payload["fleet_safe_routing"] is not True):
        raise ValueError("checkpoint schema mismatch: fleet safe routing")
    tactical = version == TACTICAL_ROUTING_VERSION or fleet_safe
    if ("tactical_routing" in payload) != tactical or (tactical and payload["tactical_routing"] is not True):
        raise ValueError("checkpoint schema mismatch: tactical routing")
    combat_ready = version == COMBAT_READINESS_VERSION or tactical
    if ("combat_readiness" in payload) != combat_ready or (combat_ready and payload["combat_readiness"] is not True):
        raise ValueError("checkpoint schema mismatch: combat readiness")
    bounded = version == BOUNDED_SAFETY_VERSION or combat_ready
    if (
        ("bounded_safety" in payload) != bounded
        or ("burning_sound_id" in payload) != bounded
        or (
            bounded
            and (
                payload["bounded_safety"] is not True
                or type(payload["burning_sound_id"]) is not int
                or payload["burning_sound_id"] < 0
            )
        )
    ):
        raise ValueError("checkpoint schema mismatch: bounded safety")
    enabled = {
        "forward_progress": forward_progress,
        "action_score": action_score,
        "loot_wait": loot_wait,
        "survival_economy": survival_econ,
        "fleet_safe_routing": fleet_safe,
        "tactical_routing": tactical,
        "combat_readiness": combat_ready,
        "bounded_safety": bounded,
    }
    active = bounded
    for feat_version, key, label in reversed(_FEATURE_VERSIONS):
        active = version == feat_version or active
        if (key in payload) != active or (active and payload[key] is not True):
            raise ValueError(f"checkpoint schema mismatch: {label}")
        enabled[key] = active
    return enabled


def _matches_parent_bundle(payload, schema, priors):
    return (
        priors is not None
        and priors.bundle_id == schema.bundle
        and priors.capacity == schema.names
        and priors.parent_bundle_id is not None
        and payload["bundle_id"] == priors.parent_bundle_id
        and payload["names"] == schema.names
        and payload["schema_digest"] == replace(schema, bundle=payload["bundle_id"]).digest()
        and all(entry["active"] for entry in priors.manifest["vocab"])
    )


def restore(payload, schema, *, priors=None):
    required = {
        "version",
        "schema_digest",
        "bundle_id",
        "matrix_sha256",
        "names",
        "static_features",
        "width",
        "layers",
        "heads",
        "state_dict",
    }
    if not required.issubset(payload):
        raise ValueError("missing checkpoint metadata")
    version = payload["version"]
    versions = (
        LEGACY_CHECKPOINT_VERSION,
        CHECKPOINT_VERSION,
        *(v for v, _, _ in _FEATURE_VERSIONS),
        BOUNDED_SAFETY_VERSION,
        COMBAT_READINESS_VERSION,
        TACTICAL_ROUTING_VERSION,
        FLEET_SAFE_ROUTING_VERSION,
        SURVIVAL_ECONOMY_VERSION,
        LOOT_WAIT_VERSION,
        ACTION_SCORE_VERSION,
        FORWARD_PROGRESS_VERSION,
    )
    if type(version) is not int or version not in versions:
        raise ValueError("checkpoint schema mismatch")
    enabled = _parse_checkpoint_features(payload, version)
    if version != LEGACY_CHECKPOINT_VERSION:
        if not {"readout", "two_stage"}.issubset(payload):
            raise ValueError("missing checkpoint metadata")
        readout, two_stage = payload["readout"], payload["two_stage"]
        _validate_architecture(readout, two_stage)
    else:
        if "readout" in payload or "two_stage" in payload:
            raise ValueError("unexpected architecture metadata in legacy v2 checkpoint")
        readout, two_stage = "mean", False
    if priors is not None:
        priors.verify()
    exact_schema = (payload["schema_digest"], payload["bundle_id"], payload["names"]) == (
        schema.digest(),
        schema.bundle,
        schema.names,
    )
    parent_schema = not exact_schema and _matches_parent_bundle(payload, schema, priors)
    if not exact_schema and not parent_schema:
        raise ValueError("checkpoint schema mismatch")
    features = payload["static_features"]
    if priors is not None and (
        (priors.matrix_sha256, priors.width) != (payload["matrix_sha256"], features)
        or (priors.bundle_id != payload["bundle_id"] and not parent_schema)
    ):
        raise ValueError("checkpoint priors mismatch")
    net = Net(
        schema,
        payload["width"],
        payload["layers"],
        payload["heads"],
        static_features=features if priors is None else 0,
        priors=priors,
        readout=readout,
        two_stage=two_stage,
    )
    for key, add in (
        ("room_links", net.add_room_links),
        ("route_distance", net.add_route_distance),
        ("repair_crew", net.add_repair_crew),
        ("center_rooms", net.add_center_rooms),
        ("oxygen_response", net.add_oxygen_response),
        ("split_critic", net.add_split_critic),
        ("crew_survival", net.add_crew_survival),
        ("atmosphere_safety", net.add_atmosphere_safety),
    ):
        if enabled[key]:
            add()
    if enabled["bounded_safety"]:
        net.add_bounded_safety(priors=priors, burning_sound_id=payload["burning_sound_id"])
    if enabled["combat_readiness"]:
        net.add_combat_readiness()
    if enabled["tactical_routing"]:
        net.add_tactical_routing()
    if enabled["fleet_safe_routing"]:
        net.add_fleet_safe_routing()
    if enabled["survival_economy"]:
        net.add_survival_economy()
    if enabled["loot_wait"]:
        net.add_loot_wait()
    if enabled["action_score"]:
        net.add_action_score()
    if enabled["forward_progress"]:
        net.add_forward_progress()
    net.load_state_dict(payload["state_dict"], strict=True)
    _verify_restored_table(net, payload["matrix_sha256"])
    if version >= SURVIVAL_ECONOMY_VERSION:
        for name, param in net.named_parameters():
            if not torch.isfinite(param).all():
                raise ValueError(f"nonfinite restored parameter {name}")
    return net


def _verify_restored_table(net, digest):
    if _table_hash(net) != digest:
        raise ValueError("restored static table hash mismatch")


def save_checkpoint(net, path):
    torch.save(checkpoint(net), path)


def load_checkpoint(path, schema, *, priors=None):
    return restore(torch.load(path, map_location="cpu", weights_only=True), schema, priors=priors)
