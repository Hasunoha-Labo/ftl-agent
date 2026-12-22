"""Collect single-fight training batches (fixed decision budgets or complete on-policy fight waves)."""

import math
from contextlib import AbstractContextManager
from dataclasses import dataclass, field

import torch

from learn import check2, ppo
from learn.layout import PackedFrame, pack_frame, unpack_frame
from learn.model import Hidden, PackedHidden, PackedSeen, Seen, hide, see

__all__ = ["PackedFrame", "PersistentCollector", "Slot", "WholeFightCollector", "pack_frame", "unpack_frame"]


@dataclass
class Slot:
    episode: object = None
    frame: object = None
    history: list = field(default_factory=list)


class PersistentCollector(AbstractContextManager):
    def __init__(
        self, make_episode, seeds, workers, draws, *, on_episode_done, on_episode_fault=None, max_unstarted=100
    ):
        self.make_episode = make_episode
        self.seeds = iter(seeds)
        self.draws = draws
        self.slots = [Slot() for _ in range(workers)]
        self.on_episode_done = on_episode_done
        self.on_episode_fault = on_episode_fault
        self.max_unstarted = max_unstarted

    def __exit__(self, *_):
        for slot in self.slots:
            if slot.episode is not None:
                slot.episode.close()
                slot.episode = None

    def _finish(self, slot):
        slot.episode.close()
        self.on_episode_done(slot.episode.spec)
        slot.episode = None

    def _fault_close(self, slots):
        for slot in slots:
            if slot.episode is not None:
                episode, slot.episode = slot.episode, None
                episode.close()
                if self.on_episode_fault is not None:
                    self.on_episode_fault(episode.spec)

    def _fill(self, reasons):
        unstarted = 0
        while missing := [s for s in self.slots if s.frame is None]:
            for slot in missing:
                seed = next(self.seeds, None)
                if seed is None:
                    raise ValueError("training seed slice exhausted")
                slot.episode = self.make_episode(seed)
            try:
                started = check2._reset_all([s.episode for s in missing])
            except BaseException:
                self._fault_close(missing)
                raise
            for slot, (frame, info) in zip(missing, started, strict=True):
                slot.frame = frame
                if frame is None:
                    self._finish(slot)
                    reasons.append(str(info.get("reason", "")))
                    unstarted += 1
                    if unstarted > self.max_unstarted:
                        raise ValueError("too many unstarted fights")

    @torch.no_grad()
    def collect(self, net, decisions, gamma=1.0, lam=0.95, *, record_v_b=False):
        workers = len(self.slots)
        if decisions < workers or decisions % workers:
            raise ValueError("decision budget must contain whole worker rounds")
        if not (math.isfinite(gamma) and math.isfinite(lam)):
            raise ValueError("gamma and lam must be finite")
        device = ppo._device(net)
        no_es_before = getattr(net, "n_frames_no_enemy_ship", 0)
        visible, hidden, picked, logged, guesses, grades = [], [], [], [], [], []
        rewards, ends, advances, reasons, errors = [], [], [], [], []
        lengths = [0] * workers
        prefixes = []
        completed = wins = sim_frames = 0
        for _ in range(decisions // workers):
            self._fill(reasons)
            frames = [s.frame for s in self.slots]
            seen = see(frames, net.schema).to(device)
            told = hide(frames, net.schema).to(device)
            scores, a, b = net(seen, told)
            if not all(torch.isfinite(t).all() for t in (scores[seen.offered], a, b)):
                raise FloatingPointError("nonfinite collection prediction")
            picks, logs = check2._sample(scores, seen, self.draws, normalized=getattr(net, "two_stage", False))
            visible.append(seen)
            hidden.append(told)
            picked.append(picks)
            logged.append(logs)
            guesses.append(a)
            grades.append(b)
            episodes = [s.episode for s in self.slots]
            try:
                stepped = list(check2._step_round(episodes, range(workers), picks.tolist()))
            except BaseException:
                self._fault_close(self.slots)
                raise
            for i, (frame, reward, info) in enumerate(stepped):
                step_frames = info["sim_frames"]
                if not check2._count(step_frames, 0):
                    raise ValueError("sim_frames must be a nonnegative integer")
                slot = self.slots[i]
                slot.frame = frame
                rewards.append(reward)
                advances.append(step_frames > 0)
                ends.append(frame is None)
                lengths[i] += 1
                sim_frames += step_frames
                slot.history.append((float(a[i]), float(b[i]), reward, step_frames > 0))
                if frame is None:
                    self._finish(slot)
                    completed += 1
                    wins += int(check2._terminal_win(frame, info))
                    prefixes.append(lengths[i])
                    lengths[i] = 0
                    realized = 0.0
                    for pred_a, pred_b, r_step, step_advanced in reversed(slot.history):
                        realized = r_step + (gamma if step_advanced else 1.0) * realized
                        errors.append(((realized - pred_a) ** 2, (realized - pred_b) ** 2))
                    slot.history.clear()
        no_es_delta = getattr(net, "n_frames_no_enemy_ship", 0) - no_es_before
        r = torch.tensor(rewards, dtype=torch.float32, device=device).reshape(-1, workers)
        terminal = torch.tensor(ends, device=device).reshape_as(r)
        advanced = torch.tensor(advances, dtype=torch.bool, device=device).reshape_as(r)

        def targets(estimates, predict):
            last = r.new_tensor([0.0 if s.frame is None else predict(net, s.frame) for s in self.slots])
            return check2.time_step_advantages(r, torch.stack(estimates), terminal, last, advanced, gamma, lam)

        _, target_a = targets(guesses, ppo.expected)
        advantage, target_b = targets(grades, ppo.graded)
        return check2.PairedBatch(
            Seen.join(visible),
            Hidden.join(hidden),
            torch.cat(picked),
            torch.cat(logged),
            r.flatten(),
            advantage.flatten(),
            target_a.flatten(),
            target_b.flatten(),
            completed,
            wins,
            sum(n > 0 for n in lengths),
            sim_frames,
            tuple(prefixes + [n for n in lengths if n]),
            sum(a for a, _ in errors) / len(errors) if errors else None,
            sum(b for _, b in errors) / len(errors) if errors else None,
            len(reasons),
            tuple(reasons),
            no_enemy_ship_frames=no_es_delta,
            **(check2.value_summary(torch.cat(grades)) if record_v_b else {}),
        )


@dataclass
class _WaveSlot:
    episode: object
    frame: object
    packed: list[PackedFrame] = field(default_factory=list)
    picks: list[int] = field(default_factory=list)
    logs: list[float] = field(default_factory=list)
    a: list[float] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    advances: list[bool] = field(default_factory=list)


class WholeFightCollector(AbstractContextManager):
    """Collect waves of complete, non-truncated on-policy fights packed sparsely on CPU.

    Every seed is verified unique within the collector's lifetime. Unstarted resets (frame is None)
    are closed, counted, and skipped without assigning any reward or consuming the wave's fight quota.
    Advancing-only GAE (learn.check2.time_step_advantages) is computed independently per finished fight
    with terminal boundary 0.0 and estimate A using strictly its own predictions (never estimate B).
    """

    def __init__(
        self,
        make_episode,
        seeds,
        workers,
        draws,
        *,
        on_episode_done,
        on_episode_fault=None,
        max_unstarted=100,
        require_terminal_reward_only=True,
    ):
        if not check2._count(workers, 1):
            raise ValueError("workers must be a positive integer")
        if not check2._count(max_unstarted, 0):
            raise ValueError("max_unstarted must be a nonnegative integer")
        if type(require_terminal_reward_only) is not bool:
            raise ValueError("require_terminal_reward_only must be a bool")
        self.make_episode = make_episode
        self.seeds = iter(seeds)
        self.used_seeds: set[int] = set()
        self.workers = workers
        self.draws = draws
        self.on_episode_done = on_episode_done
        self.on_episode_fault = on_episode_fault
        self.max_unstarted = max_unstarted
        self.require_terminal_reward_only = require_terminal_reward_only
        self._open: list[object] = []

    def __exit__(self, *_):
        self._close_open(fault=False)

    def _close_open(self, *, fault):
        while self._open:
            episode = self._open.pop()
            episode.close()
            if fault and self.on_episode_fault is not None:
                self.on_episode_fault(episode.spec)

    def _finish_episode(self, episode):
        if episode in self._open:
            self._open.remove(episode)
        episode.close()
        self.on_episode_done(episode.spec)

    def _next_seed(self):
        seed = next(self.seeds, None)
        if seed is None:
            raise ValueError("training seed slice exhausted")
        if seed in self.used_seeds:
            raise ValueError(f"duplicate training seed {seed!r}")
        self.used_seeds.add(seed)
        return seed

    def _launch_up_to(self, active, target_new, reasons, unstarted):
        launched = 0
        while launched < target_new:
            batch_n = target_new - launched
            pending = []
            for _ in range(batch_n):
                episode = self.make_episode(self._next_seed())
                self._open.append(episode)
                pending.append(episode)
            try:
                started = check2._reset_all(pending)
            except BaseException:
                self._close_open(fault=True)
                raise
            for episode, (frame, info) in zip(pending, started, strict=True):
                if frame is None:
                    self._finish_episode(episode)
                    reasons.append(str(info.get("reason", "")))
                    unstarted += 1
                    if unstarted > self.max_unstarted:
                        self._close_open(fault=False)
                        raise ValueError("too many unstarted fights")
                else:
                    active.append(_WaveSlot(episode=episode, frame=frame))
                    launched += 1
        return launched, unstarted

    @torch.no_grad()
    def collect(self, net, fights, gamma=1.0, lam=0.95, *, record_v_b=False) -> check2.PairedBatch:
        if not check2._count(fights, 1):
            raise ValueError("fights must be a positive integer")
        if not (math.isfinite(gamma) and math.isfinite(lam)):
            raise ValueError("gamma and lam must be finite")
        device = ppo._device(net)
        no_es_before = getattr(net, "n_frames_no_enemy_ship", 0)
        active: list[_WaveSlot] = []
        finished: list[_WaveSlot] = []
        reasons: list[str] = []
        launched_total = unstarted = wins = sim_frames = 0
        try:
            while len(finished) < fights:
                need = min(self.workers - len(active), fights - launched_total)
                if need > 0:
                    added, unstarted = self._launch_up_to(active, need, reasons, unstarted)
                    launched_total += added
                round_frames = [slot.frame for slot in active]
                seen = see(round_frames, net.schema).to(device)
                told = hide(round_frames, net.schema).to(device)
                scores, a, b = net(seen, told)
                if not all(torch.isfinite(t).all() for t in (scores[seen.offered], a, b)):
                    raise FloatingPointError("nonfinite collection prediction")
                picks, logs = check2._sample(scores, seen, self.draws, normalized=getattr(net, "two_stage", False))
                picks_list = picks.tolist()
                logs_list = logs.tolist()
                a_list = a.tolist()
                b_list = b.tolist()
                packed_round = [pack_frame(frame) for frame in round_frames]
                del seen, told, scores, a, b, picks, logs
                episodes = [slot.episode for slot in active]
                try:
                    stepped = list(check2._step_round(episodes, range(len(active)), picks_list))
                except BaseException:
                    self._close_open(fault=True)
                    raise
                continuing = []
                for slot, packed_fr, pick, log_p, va, vb, (next_frame, reward, info) in zip(
                    active, packed_round, picks_list, logs_list, a_list, b_list, stepped, strict=True
                ):
                    step_frames = info["sim_frames"]
                    if not check2._count(step_frames, 0):
                        raise ValueError("sim_frames must be a nonnegative integer")
                    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
                        raise ValueError(f"reward must be finite, got {reward!r}")
                    if next_frame is not None and self.require_terminal_reward_only and reward != 0.0:
                        raise ValueError(f"whole-fight collector requires zero intermediate reward, got {reward!r}")
                    slot.packed.append(packed_fr)
                    slot.picks.append(int(pick))
                    slot.logs.append(float(log_p))
                    slot.a.append(float(va))
                    slot.b.append(float(vb))
                    slot.rewards.append(float(reward))
                    slot.advances.append(step_frames > 0)
                    slot.frame = next_frame
                    sim_frames += step_frames
                    if next_frame is None:
                        self._finish_episode(slot.episode)
                        wins += int(check2._terminal_win(next_frame, info))
                        finished.append(slot)
                    else:
                        continuing.append(slot)
                active = continuing
        except BaseException:
            self._close_open(fault=False)
            raise

        no_es_delta = getattr(net, "n_frames_no_enemy_ship", 0) - no_es_before
        return _assemble_wave_batch(
            finished,
            net.schema,
            device,
            gamma,
            lam,
            wins=wins,
            sim_frames=sim_frames,
            reasons=reasons,
            no_enemy_ship_frames=no_es_delta,
            record_v_b=record_v_b,
        )


def _assemble_wave_batch(
    finished, schema, device, gamma, lam, *, wins, sim_frames, reasons, no_enemy_ship_frames, record_v_b
):
    packed_all: list[PackedFrame] = []
    picks_all: list[int] = []
    logs_all: list[float] = []
    rewards_parts, gain_parts, target_a_parts, target_b_parts, grades_parts = [], [], [], [], []
    errors_a, errors_b = [], []
    prefixes = []
    zero = torch.zeros((), dtype=torch.float32)
    for slot in finished:
        length = len(slot.rewards)
        prefixes.append(length)
        r_t = torch.tensor(slot.rewards, dtype=torch.float32)
        a_t = torch.tensor(slot.a, dtype=torch.float32)
        b_t = torch.tensor(slot.b, dtype=torch.float32)
        adv_t = torch.tensor(slot.advances, dtype=torch.bool)
        ends_t = torch.zeros(length, dtype=torch.bool)
        ends_t[-1] = True
        _, ta_t = check2.time_step_advantages(r_t, a_t, ends_t, zero, adv_t, gamma, lam)
        gain_t, tb_t = check2.time_step_advantages(r_t, b_t, ends_t, zero, adv_t, gamma, lam)
        returns_t, _ = check2.time_step_advantages(r_t, torch.zeros_like(r_t), ends_t, zero, adv_t, gamma, 1.0)
        errors_a.append((returns_t - a_t).square())
        errors_b.append((returns_t - b_t).square())
        packed_all.extend(slot.packed)
        picks_all.extend(slot.picks)
        logs_all.extend(slot.logs)
        rewards_parts.append(r_t)
        gain_parts.append(gain_t)
        target_a_parts.append(ta_t)
        target_b_parts.append(tb_t)
        grades_parts.append(b_t)
    packed_tuple = tuple(packed_all)
    grades_cat = torch.cat(grades_parts)
    return check2.PairedBatch(
        PackedSeen(packed_tuple, schema, device),
        PackedHidden(packed_tuple, schema, device),
        torch.tensor(picks_all, dtype=torch.long, device=device),
        torch.tensor(logs_all, dtype=torch.float32, device=device),
        torch.cat(rewards_parts).to(device),
        torch.cat(gain_parts).to(device),
        torch.cat(target_a_parts).to(device),
        torch.cat(target_b_parts).to(device),
        completed=len(finished),
        wins=wins,
        truncated=0,
        sim_frames=sim_frames,
        prefix_lengths=tuple(prefixes),
        estimate_a_mse=float(torch.cat(errors_a).mean()),
        estimate_b_mse=float(torch.cat(errors_b).mean()),
        unstarted=len(reasons),
        start_reasons=tuple(reasons),
        no_enemy_ship_frames=no_enemy_ship_frames,
        **(check2.value_summary(grades_cat) if record_v_b else {}),
    )
