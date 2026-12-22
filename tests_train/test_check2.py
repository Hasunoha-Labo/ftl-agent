"""Check 2 on synthetic encounters with known scheduling, returns and win counts."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
import test_bridge
import torch
from test_model import NoHidden
from test_ppo import assert_paired_updates

from learn import check2, ppo, probes
from learn.model import Net

bridge_episodes = test_bridge.episode


class Fight:
    def __init__(self, schema, number, length, visits, *, guarded=False):
        self.number = number
        frame = probes.Choice(schema).reset(number)
        self.frame = NoHidden(frame) if guarded else frame
        self.length = length
        self.visits = visits
        self.resets = self.steps = 0

    def reset(self):
        self.resets += 1
        return self.frame, {}

    def step(self, _pick):
        self.visits.append(self.number)
        self.steps += 1
        terminal = self.steps == self.length
        return (
            None if terminal else self.frame,
            float(self.number + self.steps),
            {"sim_frames": self.steps, "win": terminal and self.number != 0, "reason": "end" if terminal else ""},
        )


def case(schema, decisions=7, horizon=4):
    net = Net(schema, width=16, layers=1, heads=2)
    visits = []
    episodes = [Fight(schema, i, length, visits) for i, length in enumerate((1, 2, 4))]
    batch = check2.collect_paired_batch(
        net, episodes, decisions=decisions, horizon=horizon, draws=torch.Generator().manual_seed(5), gamma=0.8, lam=0.7
    )
    assert all(e.resets == 1 for e in episodes)
    assert visits == [0, 1, 2, 1, 2, 2, 2][:decisions]
    return net, batch, episodes


@pytest.mark.parametrize("decisions", [3, 5, 7])
def test_prefixes(schema, decisions):
    net, batch, episodes = case(schema, decisions)
    rows_by_start = [[0], [1, 3], [2, 4, 5, 6]]
    errors = [[], []]
    lengths = []
    for episode, scheduled in zip(episodes, rows_by_start, strict=True):
        rows = [r for r in scheduled if r < decisions]
        lengths.append(len(rows))
        terminal = len(rows) == episode.length
        rewards = torch.arange(1, len(rows) + 1, dtype=torch.float32) + episode.number
        assert torch.equal(batch.rewards[rows], rewards)
        ends = torch.zeros(len(rows), dtype=torch.bool)
        ends[-1] = terminal
        for i, (estimate, target) in enumerate(((ppo.expected, batch.target_a), (ppo.graded, batch.target_b))):
            value = estimate(net, episode.frame)
            gain, correct = ppo.advantages(
                rewards, torch.full_like(rewards, value), ends, torch.tensor(0.0 if terminal else value), 0.8, 0.7
            )
            assert torch.allclose(target[rows], correct, atol=2e-6), "incorrect prefix target"
            if i == 1:
                torch.testing.assert_close(batch.advantage[rows], gain)
            if terminal:
                for start in range(len(rows)):
                    realized = sum(0.8**j * float(r) for j, r in enumerate(rewards[start:]))
                    errors[i].append((realized - value) ** 2)
    assert batch.prefix_lengths == tuple(lengths)
    assert batch.sim_frames == sum(n * (n + 1) // 2 for n in lengths)
    assert batch.unstarted == 0 and batch.start_reasons == ()
    assert batch.completed == sum(e.steps == e.length for e in episodes)
    assert batch.truncated == len(episodes) - batch.completed
    assert batch.wins == batch.completed - 1
    assert batch.estimate_a_mse == pytest.approx(np.mean(errors[0]))
    assert batch.estimate_b_mse == pytest.approx(np.mean(errors[1]))


def test_shortage_and_fault(schema):
    episode = Fight(schema, 0, 1, [])
    net = Net(schema)

    def collect():
        return check2.collect_paired_batch(net, [episode], decisions=2, horizon=2, draws=torch.Generator())

    with pytest.raises(check2.InsufficientDecisionsError, match="1 of 2"):
        collect()
    error = RuntimeError("environment fault")

    def fault(*_):
        raise error

    episode.step = fault
    with pytest.raises(RuntimeError) as raised:
        collect()
    assert raised.value is error
    episode.reset = fault
    with pytest.raises(RuntimeError) as raised:
        collect()
    assert raised.value is error


def test_horizon_cuts_each_start(schema):
    net = Net(schema)
    episodes = [Fight(schema, 0, 3, []) for _ in range(2)]
    batch = check2.collect_paired_batch(net, episodes, decisions=4, horizon=2, draws=torch.Generator())
    assert batch.prefix_lengths == (2, 2)
    assert batch.completed == 0 and batch.truncated == 2
    assert batch.estimate_a_mse is batch.estimate_b_mse is None


def test_paired_picker_across_updates(schema):
    net, batch, _ = case(schema)
    assert_paired_updates(net, batch, check2.update_paired, private=True)


@pytest.mark.parametrize("greedy", [True, False])
def test_visible_evaluation(schema, monkeypatch, greedy):
    net = Net(schema)
    monkeypatch.setattr(net, "grade", lambda *_: pytest.fail("held-out evaluator graded"))
    frame = probes.Choice(schema).reset(1)
    want = 1
    # Score candidate 1 decisively above candidate 0 on the visible frame (logit gap = width).
    with torch.no_grad():
        net.act.weight.zero_()
        net.act.weight[frame.acts[want]].fill_(1.0)
        net.score[0].weight.zero_()
        net.score[0].bias.zero_()
        net.score[0].weight[0, 2 * net.width : 3 * net.width].fill_(1.0)
        net.score[2].weight.zero_()
        net.score[2].bias.zero_()
        net.score[2].weight[0, 0] = 1.0
        assert int(net.scores(check2.see([frame], schema)).argmax(-1)) == want

    class PickFight:
        def __init__(self):
            self.steps = 0
            self.picks = []

        def reset(self):
            return NoHidden(frame), {}

        def step(self, pick):
            self.picks.append(pick)
            self.steps += 1
            terminal = self.steps == 2
            good = pick == want
            return (
                None if terminal else NoHidden(frame),
                1.0 if good else 0.0,
                {"sim_frames": self.steps, "win": terminal and all(p == want for p in self.picks), "reason": "end"},
            )

    fight = PickFight()
    report = check2.evaluate_episode(net, fight, greedy=greedy, draws=torch.Generator().manual_seed(0))
    assert (report.decisions, report.sim_frames) == (2, 3)
    assert fight.picks == [want, want], "evaluation must follow model picks"
    assert report.win is True and report.reward == 2.0 and report.reason == "end"


def test_rate_selection(schema):
    seen = []

    def make(seed):
        seen.append(seed)
        net, batch, _ = case(schema)
        return net, batch

    result = check2.diagnose_step_size(
        make, seeds=[1, 2], settings_template=ppo.Settings(epochs=1, batches=1, furthest=None, grader_epochs=3)
    )
    assert seen == [1, 2]
    assert result.selected == 3e-3
    for rate in result.rates:
        assert rate.passes and rate.shortened_count == 0
        for trial in rate.trials:
            assert trial.finite and trial.score_delta > 0
            assert trial.steps == 1 and trial.share == 1
            assert trial.first_step_moved == trial.accepted_moved
            assert not trial.rolled_back


def test_zero_signal(schema):
    net, batch, _ = case(schema)
    batch = replace(batch, advantage=torch.zeros_like(batch.advantage))
    template = ppo.Settings(value_weight=0.0, entropy_weight=0.0)
    result = check2.diagnose_step_size(lambda _: (net, batch), seeds=[3], settings_template=template)
    assert all(rate.trials[0].score_delta == 0 and rate.trials[0].finite for rate in result.rates)
    assert result.selected is None, "zero signal accepted"


def test_paired_wins_faults():
    a = np.zeros((5, 10, 4))
    assert check2.evaluate_paired_wins(a, 1 - a, replicates=32).passes
    for faults in ({"faults_b": 1}, {"faults_a": 1}):
        report = check2.evaluate_paired_wins(a, 1 - a, replicates=32, **faults)
        assert report.lower_bound == 1 and not report.passes, "fault ignored"


def test_win_counts_and_bounds():
    tiny = np.zeros((1, 1, 4))
    report = check2.evaluate_paired_wins(tiny, tiny, replicates=12)
    assert report.mean_diff == report.lower_bound == report.upper_bound == 0 and not report.passes
    assert len(report.conditional_notes) == 4
    # A 1x1x4 design cannot pass even with 100% wins.
    undersized = check2.evaluate_paired_wins(tiny, 1 - tiny, replicates=12, delta=0.2)
    assert undersized.lower_bound == 1.0 and not undersized.passes, "undersized design must not pass"
    assert (undersized.wins_b, undersized.wins_a, undersized.denominator) == (4, 0, 4)

    # Below either floor individually cannot pass.
    assert not check2.evaluate_paired_wins(np.zeros((4, 10, 2)), np.ones((4, 10, 2)), replicates=12).passes
    assert not check2.evaluate_paired_wins(np.zeros((5, 9, 2)), np.ones((5, 9, 2)), replicates=12).passes

    # Meeting the floor passes cleanly when lower > delta.
    full = np.zeros((5, 10, 4))
    passing = check2.evaluate_paired_wins(full, 1 - full, replicates=32, delta=0.2)
    assert passing.passes and passing.lower_bound > 0.2 and not passing.conditional_notes
    assert (passing.wins_b, passing.wins_a, passing.denominator) == (200, 0, 200)

    # Higher pre-run floors passed explicitly are enforced.
    below_pairs = check2.evaluate_paired_wins(full, 1 - full, replicates=32, delta=0.2, min_pairs=6)
    assert not below_pairs.passes and any("trained pairs 5 < 6" in note for note in below_pairs.conditional_notes)
    below_parents = check2.evaluate_paired_wins(full, 1 - full, replicates=32, delta=0.2, min_parents=11)
    assert not below_parents.passes and any("parents 10 < 11" in note for note in below_parents.conditional_notes)

    # Lower <= delta < upper must NOT pass (catches testing upper instead of lower).
    a = np.zeros((5, 10, 4))
    b = np.zeros((5, 10, 4))
    b[:3, :, :] = 1
    a[3:, :, :] = 1
    straddle = check2.evaluate_paired_wins(a, b, delta=0.0, replicates=2048, seed=7)
    assert straddle.lower_bound <= 0.0 < straddle.upper_bound
    assert not straddle.passes, "upper bound must not trigger a pass"


def test_resampling_both_axes():
    a = np.zeros((3, 4, 18))
    b = a.copy()
    b[0] = 1
    b[:, 0] = 1
    a[2, 3] = 1
    report = check2.evaluate_paired_wins(a, b, replicates=4096, seed=9)
    assert report == check2.evaluate_paired_wins(a, b, replicates=4096, seed=9)
    assert (report.cells_improved, report.cells_worse, report.parents_improved, report.parents_worse) == (6, 1, 3, 0)
    rng = np.random.default_rng(9)
    diff = (b - a).mean(axis=2)
    boot = [diff[np.ix_(rng.choice(3, 3), rng.choice(4, 4))].mean() for _ in range(4096)]
    assert (report.lower_bound, report.upper_bound) == pytest.approx(np.quantile(boot, [0.05, 0.95]))
    naive = rng.choice((b - a).flatten(), size=(4096, a.size)).mean(axis=1)
    assert report.upper_bound - report.lower_bound > 2 * (np.quantile(naive, 0.95) - np.quantile(naive, 0.05))


@pytest.mark.parametrize("invalid", [np.empty((1, 0, 1)), np.full((1, 1, 1), 0.5), [[1]]])
def test_invalid_wins(invalid):
    with pytest.raises(ValueError):
        check2.evaluate_paired_wins(invalid, invalid)
    with pytest.raises(ValueError):
        check2.evaluate_paired_wins(np.ones((1, 1, 2)), np.ones((1, 1, 1)))


@pytest.mark.parametrize(
    "options",
    [
        {"decisions": 1},
        {"decisions": 7},
        {"horizon": 0},
        {"gamma": float("nan")},
        {"lam": float("inf")},
    ],
)
def test_invalid_budget_before_reset(schema, options):
    episodes = [Fight(schema, 0, 3, []) for _ in range(2)]
    with pytest.raises(ValueError):
        check2.collect_paired_batch(
            Net(schema), episodes, draws=torch.Generator(), **({"decisions": 2, "horizon": 3} | options)
        )
    assert all(e.resets == 0 for e in episodes)


@pytest.mark.parametrize(
    "options",
    [
        {"faults_a": -1},
        {"faults_b": 0.5},
        {"faults_b": True},
        {"confidence": 1},
        {"confidence": 0},
        {"replicates": 0},
        {"min_pairs": 1},
        {"min_parents": 1},
        {"min_pairs": True},
        {"min_parents": 2.5},
    ],
)
def test_invalid_win_criteria(options):
    wins = [[[0]]]
    with pytest.raises(ValueError):
        check2.evaluate_paired_wins(wins, wins, **options)


def test_nonfinite_diagnostic_seed_fails_whole_rate(schema):
    base, batch, _ = case(schema)

    def make(seed):
        return base, replace(batch, target_b=torch.full_like(batch.target_b, float("nan"))) if seed else batch

    result = check2.diagnose_step_size(make, rates=[3e-4], seeds=[0, 1])
    good, bad = result.rates[0].trials
    assert good.finite and not bad.finite and "target" in bad.error
    assert not result.rates[0].passes and result.selected is None


def test_step_size_counts_only_first_step_shortening(schema, monkeypatch):
    net, batch, _ = case(schema)
    reports = {
        3e-4: {
            "first_step_moved": 0.005,
            "accepted_moved": 0.018,
            "shortened": True,
            "rolled_back": False,
            "steps": 3,
            "share": 0.5,
            "grad_norm_picker": 0.1,
            "grad_norm_grader": 0.1,
        },
        3e-3: {
            "first_step_moved": 0.05,
            "accepted_moved": 0.015,
            "shortened": True,
            "rolled_back": False,
            "steps": 1,
            "share": 0.25,
            "grad_norm_picker": 0.2,
            "grad_norm_grader": 0.1,
        },
    }

    def fake_update(model, _opt, _batch, settings, _draws):
        with torch.no_grad():
            next(iter(model.picker())).add_(1e-3)
        return dict(reports[settings.rate])

    monkeypatch.setattr(check2, "update_paired", fake_update)
    result = check2.diagnose_step_size(
        lambda _: (net, batch),
        rates=(3e-4, 3e-3),
        seeds=[0],
        settings_template=ppo.Settings(furthest=0.02),
        max_shortened=0,
    )
    slow, fast = result.rates
    assert slow.shortened_count == 1 and slow.first_step_shortened_count == 0 and slow.passes
    assert fast.shortened_count == 1 and fast.first_step_shortened_count == 1 and not fast.passes
    assert result.selected == 3e-4


def test_evaluate_episode_rejects_empty_and_negative_sim_frames(schema):
    class Empty:
        def reset(self):
            return None

    with pytest.raises(ValueError, match="before first decision"):
        check2.evaluate_episode(Net(schema), Empty())

    class BadFrames(Fight):
        def step(self, pick):
            frame, reward, info = super().step(pick)
            return frame, reward, info | {"sim_frames": -1}

    with pytest.raises(ValueError, match="sim_frames"):
        check2.evaluate_episode(Net(schema), BadFrames(schema, 0, 1, []))
    with pytest.raises(ValueError, match="sim_frames"):
        check2.collect_paired_batch(
            Net(schema), [BadFrames(schema, 0, 1, [])], decisions=1, horizon=1, draws=torch.Generator()
        )


def test_nonterminal_win_flag_not_counted(schema):
    class PrematureWin(Fight):
        def step(self, pick):
            frame, reward, info = super().step(pick)
            return frame, reward, info | {"win": frame is not None}

    batch = check2.collect_paired_batch(
        Net(schema), [PrematureWin(schema, 0, 2, [])], decisions=2, horizon=2, draws=torch.Generator()
    )
    assert batch.completed == 1
    assert batch.wins == 0, "nonterminal win flag must not be counted"


def test_trial_rejects_rollback_and_overshoot(schema, monkeypatch):
    net, batch, _ = case(schema)
    cases = {
        3e-4: {
            "first_step_moved": 0.05,
            "accepted_moved": 0.0,
            "shortened": True,
            "rolled_back": True,
            "steps": 1,
            "share": 0.0,
            "grad_norm_picker": 0.1,
            "grad_norm_grader": 0.1,
        },
        3e-3: {
            "first_step_moved": 0.01,
            "accepted_moved": 0.03,
            "shortened": False,
            "rolled_back": False,
            "steps": 2,
            "share": 1.0,
            "grad_norm_picker": 0.1,
            "grad_norm_grader": 0.1,
        },
    }

    def fake_update(model, _opt, _batch, settings, _draws):
        with torch.no_grad():
            next(iter(model.picker())).add_(1e-3)
        return dict(cases[settings.rate])

    monkeypatch.setattr(check2, "update_paired", fake_update)
    result = check2.diagnose_step_size(
        lambda _: (net, batch),
        rates=(3e-4, 3e-3),
        seeds=[0],
        settings_template=ppo.Settings(furthest=0.02),
        max_shortened=1,
    )
    rolled, over = result.rates
    assert not rolled.passes, "rolled-back trial must fail"
    assert not over.passes, "overshoot past bound must fail"
    assert result.selected is None


def test_bridge_rounds(bridge_episodes, monkeypatch):
    from types import SimpleNamespace

    from test_bridge import net_for

    episodes = [bridge_episodes(i, expose_hidden=True, max_decisions=2) for i in range(30, 34)]
    net = net_for(episodes[0])
    intervals = []
    for episode in episodes:
        receive = episode.recv_step

        def record(receive=receive):
            result = receive()
            intervals.append(result[2]["interval"])
            return result

        monkeypatch.setattr(episode, "recv_step", record)

    def collect(starts):
        return check2.collect_paired_batch(net, starts, decisions=8, horizon=2, draws=torch.Generator().manual_seed(11))

    sequential = collect([SimpleNamespace(reset=e.reset, step=e.step) for e in episodes])
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(intervals))
    intervals.clear()
    parallel = collect(episodes)
    for i in (0, 4):
        assert max(a for a, _ in intervals[i : i + 4]) < min(b for _, b in intervals[i : i + 4])
    for key, left in vars(sequential).items():
        right = getattr(parallel, key)
        if isinstance(left, torch.Tensor):
            assert left.numpy().tobytes() == right.numpy().tobytes()
        elif key in ("seen", "hidden"):
            assert all(
                value.numpy().tobytes() == getattr(right, k).numpy().tobytes() for k, value in vars(left).items()
            )
        else:
            assert left == right


def test_unstarted(bridge_episodes):
    episodes = [bridge_episodes(seed, expose_hidden=True, max_prelude_decisions=0) for seed in (52, 1)]
    batch = check2.collect_paired_batch(
        test_bridge.net_for(episodes[0]), episodes, decisions=2, horizon=2, draws=torch.Generator()
    )
    assert (batch.unstarted, batch.completed, batch.truncated) == (1, 0, 1)
    assert batch.start_reasons == ("no_fight:prelude_limit",)
    assert batch.prefix_lengths == (0, 2)
