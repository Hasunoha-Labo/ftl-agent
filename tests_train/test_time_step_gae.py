"""Known single-fight returns, with the clock and both value estimates scripted independently."""

import pytest
import torch

from learn import check2, ppo
from learn.check2_collect import PersistentCollector
from learn.layout import Builder
from learn.model import Net


class Estimates(torch.nn.Module):
    def __init__(self, schema):
        super().__init__()
        self.schema = schema

    def expect(self, seen):
        return seen.values[:, 0, 0]

    def grade(self, _seen, hidden):
        return hidden.values[:, 0]

    def forward(self, seen, hidden):
        return seen.acts.float(), self.expect(seen), self.grade(seen, hidden)


class Fight:
    def __init__(self, schema, frames, rewards, a=None, b=None):
        self.spec = None
        self.steps = list(zip(frames, rewards, strict=True))
        self.states = []
        for guess, grade in zip(
            [0] * len(frames) if a is None else a, [0] * len(frames) if b is None else b, strict=True
        ):
            builder = Builder(schema)
            builder.record(schema.kinds[0], [guess])
            for act in schema.acts[:2]:
                builder.candidate(act)
            builder.hide([grade] + [0] * (schema.hidden - 1))
            self.states.append(builder.frame())
        assert len(self.states) == len(self.steps)
        self.i = 0

    def reset(self):
        self.i = 0
        return self.states[0]

    def step(self, _pick):
        frames, reward = self.steps[self.i]
        self.i += 1
        frame = self.states[self.i] if self.i < len(self.steps) else None
        return frame, reward, {"sim_frames": frames, "win": frame is None}

    def close(self):
        pass


def stream(episodes, workers):
    return PersistentCollector(
        episodes.__getitem__, range(len(episodes)), workers, torch.Generator(), on_episode_done=lambda _: None
    )


def collect(path, net, episodes, decisions, gamma, lam, *, workers=1):
    if path == "paired":
        return check2.collect_paired_batch(
            net,
            episodes,
            horizon=max(len(e.steps) for e in episodes),
            decisions=decisions,
            draws=torch.Generator(),
            gamma=gamma,
            lam=lam,
        )
    with stream(episodes, workers) as collector:
        return collector.collect(net, decisions, gamma, lam)


def exact(actual, expected):
    assert torch.equal(actual, actual.new_tensor(expected)), f"incorrect time-step result: {actual} != {expected}"


@pytest.mark.parametrize("path", ["direct", "paired", "persistent"])
@pytest.mark.parametrize(
    ("gamma", "lam", "rewards", "target_a", "target_b", "gain", "realized"),
    [
        (1.0, 0.95, [0, 0, 0, 1], [0.9375] * 3 + [1], [1.0625] * 3 + [1], [1.5625, 0.5625, 0.0625, -1.25], 1.0),
        (0.5, 0.5, [0, 0, 2, 4], [2.9375] * 3 + [4], [3.5625] * 3 + [4], [4.0625, 3.0625, 2.5625, 1.75], 4.0),
    ],
)
def test_mixed_returns(schema, path, gamma, lam, rewards, target_a, target_b, gain, realized):
    a = [1.0, 0.0, -0.5, -0.25]
    b = [-0.5, 0.5, 1.0, 2.25]
    frames = [0, 0, 7, 0]
    if path == "direct":
        for values, target in ((a, target_a), (b, target_b)):
            advantage, result = check2.time_step_advantages(
                torch.tensor(rewards).float(),
                torch.tensor(values),
                torch.tensor([False] * 3 + [True]),
                torch.tensor(7.0),
                torch.tensor(frames) > 0,
                gamma,
                lam,
            )
            exact(advantage, [v - baseline for v, baseline in zip(target, values, strict=True)])
            exact(result, target)
        return
    batch = collect(path, Estimates(schema), [Fight(schema, frames, rewards, a, b)], 4, gamma, lam)
    exact(batch.target_a, target_a)
    exact(batch.target_b, target_b)
    exact(batch.advantage, gain)
    assert batch.estimate_a_mse == sum((realized - v) ** 2 for v in a) / 4
    assert batch.estimate_b_mse == sum((realized - v) ** 2 for v in b) / 4


@pytest.mark.parametrize("path", ["paired", "persistent"])
@pytest.mark.parametrize(("gamma", "lam"), [(1.0, 0.95), (0.8, 0.7)])
def test_advancing_matches_ppo_exactly(schema, path, gamma, lam):
    rng = torch.Generator().manual_seed(571)
    rewards, a, b = torch.randn(3, 37, generator=rng)
    episode = Fight(schema, [9] * len(rewards), rewards.tolist(), a.tolist(), b.tolist())
    batch = collect(path, Estimates(schema), [episode], len(rewards), gamma, lam)
    ends = torch.zeros_like(rewards, dtype=torch.bool)
    ends[-1] = True
    for values, actual in ((a, batch.target_a), (b, batch.target_b)):
        gain, target = ppo.advantages(rewards, values, ends, torch.tensor(0.0), gamma, lam)
        assert torch.equal(actual, target)
        if values is b:
            assert torch.equal(batch.advantage, gain)


@pytest.mark.parametrize("path", ["paired", "persistent"])
@pytest.mark.parametrize("pauses", [2, 64])
@pytest.mark.parametrize("terminal_frames", [0, 9])
def test_pauses_through_terminal(schema, path, pauses, terminal_frames):
    length = pauses + 1
    a = [(-1) ** i * i / 8 for i in range(length)]
    b = [1 - v for v in a]
    episode = Fight(schema, [0] * pauses + [terminal_frames], [0] * pauses + [0.75], a, b)
    batch = collect(path, Estimates(schema), [episode], length, 0.8, 0.7)
    exact(batch.target_a, [0.75] * length)
    exact(batch.target_b, [0.75] * length)
    exact(batch.advantage, [0.75 - v for v in b])


@pytest.mark.parametrize("path", ["paired", "persistent"])
def test_cut_during_pause(schema, path):
    a = [2, 3, 0, 4, 1, 2]
    b = [1, 2, 3, -2, 2, 3]
    episode = Fight(schema, [3, 0, 0, 0, 0, 0], [0] * 5 + [8], a, b)
    net = Estimates(schema)
    if path == "paired":
        first = collect(path, net, [episode], 3, 0.5, 0.5)
    else:
        with stream([episode], 1) as collector:
            first = collector.collect(net, 3, 0.5, 0.5)
            second = collector.collect(net, 3, 0.5, 0.5)
        assert second.completed == 1
        exact(second.target_a, [8, 8, 8])
        exact(second.target_b, [8, 8, 8])
        exact(second.advantage, [10, 6, 5])
        for values, error in ((a, second.estimate_a_mse), (b, second.estimate_b_mse)):
            realized = [4, 8, 8, 8, 8, 8]
            assert error == sum((r - v) ** 2 for r, v in zip(realized, values, strict=True)) / 6
    exact(first.target_a, [1.75, 4, 4])
    exact(first.target_b, [0, -2, -2])
    exact(first.advantage, [-1, -4, -5])
    assert first.truncated == 1 and first.estimate_a_mse is first.estimate_b_mse is None


@pytest.mark.parametrize("path", ["paired", "persistent"])
def test_worker_clocks(schema, path):
    episodes = [Fight(schema, [0, 2, 0], [0, 0, 8]), Fight(schema, [3, 0, 0, 1], [0, 0, 0, 4])]
    expected = [2, 1, 2, 4, 8, 4, 4]
    if path == "persistent":
        # The first slot ended while paused. Its replacement earns 16 in the last round.
        episodes.append(Fight(schema, [2], [16]))
        expected.insert(-1, 16)
    batch = collect(path, Estimates(schema), episodes, len(expected), 0.5, 0.5, workers=2)
    for actual in (batch.target_a, batch.target_b, batch.advantage):
        exact(actual, expected)
    realized = [4, 4, 8, 2, 4, 4, 4] + ([16] if path == "persistent" else [])
    mse = sum(r * r for r in realized) / len(realized)
    assert batch.estimate_a_mse == pytest.approx(mse)
    assert batch.estimate_b_mse == pytest.approx(mse)


@pytest.mark.parametrize("path", ["paired", "persistent"])
def test_only_grader_sees_hidden(schema, path):
    net = Net(schema, width=16, layers=1, heads=2)

    def run(hidden):
        episode = Fight(schema, [0, 4, 0, 0], [0, 0, 0, 1], [0, 1, 2, 3], hidden)
        return collect(path, net, [episode], 4, 0.8, 0.7)

    base, changed = run([1] * 4), run([-5] * 4)
    for name in ("target_a", "picks", "logs"):
        assert torch.equal(getattr(base, name), getattr(changed, name)), f"hidden changed {name}"
    assert base.estimate_a_mse == changed.estimate_a_mse
    assert not torch.equal(base.advantage, changed.advantage)
    assert not torch.equal(base.target_b, changed.target_b)
    assert base.estimate_b_mse != changed.estimate_b_mse


@pytest.mark.parametrize("path", ["paired", "persistent"])
@pytest.mark.parametrize("frames", [True, -1])
def test_invalid_step_frames(schema, path, frames):
    with pytest.raises(ValueError, match="sim_frames"):
        collect(path, Estimates(schema), [Fight(schema, [frames], [0])], 1, 1.0, 0.95)


@pytest.mark.parametrize("path", ["direct", "paired", "persistent"])
@pytest.mark.parametrize(("gamma", "lam"), [(float("nan"), 0.95), (1.0, float("inf"))])
def test_nonfinite_before_collection(schema, path, gamma, lam):
    episode = Fight(schema, [1], [0])
    with pytest.raises(ValueError, match="finite"):
        if path == "direct":
            r = torch.zeros(1)
            check2.time_step_advantages(r, r, r.bool(), r[0], r.bool(), gamma, lam)
        else:
            collect(path, Estimates(schema), [episode], 1, gamma, lam)
    assert episode.i == 0


def test_empty_and_invalid_inputs():
    rewards = torch.empty(0, 2)
    args = [rewards, rewards, rewards.bool(), torch.ones(2), rewards.bool()]
    advantage, target = check2.time_step_advantages(*args, 1.0, 0.95)
    assert torch.equal(advantage, rewards) and torch.equal(target, rewards)
    for index, bad in enumerate((rewards.T, rewards.T, rewards.T, torch.ones(1, 2), rewards.T.bool())):
        with pytest.raises(ValueError, match="shapes"):
            check2.time_step_advantages(*args[:index], bad, *args[index + 1 :], 1.0, 0.95)
    with pytest.raises(ValueError, match="boolean"):
        check2.time_step_advantages(*args[:4], rewards, 1.0, 0.95)
