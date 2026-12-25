"""The arithmetic of the learning method against numbers worked out by hand (the advantages, one real
update, how far an update has moved the picks), what a collection keeps (rewards shaped at the discount
it is given, each seed once, the frame as it was at the decision), and that the same command gives the
same numbers twice."""

import copy
import dataclasses
import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from test_probes import number

from learn import ppo, probes
from learn.layout import Builder
from learn.model import Net


def test_advantages_against_numbers_worked_out_by_hand():
    # one environment, three decisions; the run ends with the second, and the third opens a new run
    rewards = torch.tensor([[1.0], [0.0], [2.0]])
    values = torch.tensor([[0.5], [0.4], [0.3]])
    ends = torch.tensor([[False], [True], [False]])
    advantage, target = ppo.advantages(rewards, values, ends, last=torch.tensor([0.2]), gamma=0.9, lam=0.8)
    # t=2: 2 + 0.9*0.2 - 0.3 = 1.88
    # t=1: 0 - 0.4 = -0.4 (the run ended: nothing is carried over the end)
    # t=0: 1 + 0.9*0.4 - 0.5 = 0.86, plus 0.9*0.8*(-0.4) = 0.572
    assert advantage.flatten().tolist() == pytest.approx([0.572, -0.4, 1.88])
    assert target.flatten().tolist() == pytest.approx([1.072, 0.0, 2.18])


def test_environments_are_kept_apart_in_the_advantages():
    rewards = torch.tensor([[1.0, 5.0], [1.0, 5.0]])
    values = torch.zeros(2, 2)
    ends = torch.tensor([[False, True], [True, True]])
    advantage, _ = ppo.advantages(rewards, values, ends, last=torch.tensor([9.0, 9.0]), gamma=1.0, lam=1.0)
    assert advantage.tolist() == [[2.0, 5.0], [1.0, 5.0]]


@pytest.mark.parametrize("gamma", [1.0, 0.9])
def test_the_discounted_gains_in_worth_add_up_to_minus_the_worth_at_the_start(gamma):
    dice = np.random.default_rng(0)
    for _ in range(20):
        length = int(dice.integers(1, 9))
        rewards = dice.normal(size=length)
        worths = dice.normal(size=length)  # of the state before each decision
        total = sum(
            gamma**t
            * ppo.shaped(rewards[t], worths[t], worths[t + 1] if t + 1 < length else 123.0, t + 1 == length, gamma)
            for t in range(length)
        )
        assert total == pytest.approx(sum(gamma**t * rewards[t] for t in range(length)) - worths[0])


class Table(torch.nn.Module):
    """Stands in for the network in an update: four decisions of two candidates whose scores and both
    estimates are numbers looked up by row, so that what one update does to each can be worked out by hand."""

    def __init__(self, first=0.0, size=4):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([[first, 0.0]] * size))
        self.a = torch.nn.Parameter(torch.zeros(size))
        self.b = torch.nn.Parameter(torch.zeros(size))

    def forward(self, seen, _hidden):
        return self.logits[seen.rows], self.a[seen.rows], self.b[seen.rows]

    def grade(self, seen, _hidden):
        return self.b[seen.rows]

    def scores(self, seen):
        return self.logits[seen.rows]

    def picker(self):
        return [self.logits, self.a]

    def grader(self):
        return [self.b]


class Rows:
    """Stands in for what was seen: four decisions with both candidates offered at each. Taking rows of
    it keeps which rows they are."""

    def __init__(self, rows=None):
        self.rows = torch.arange(4) if rows is None else rows
        self.offered = torch.ones(len(self.rows), 2, dtype=torch.bool)

    def take(self, rows):
        return Rows(self.rows[rows])


def four(logs, rewards):
    """Four decisions that each ended a run, the first candidate picked at each, every estimate zero when
    collected: the advantage and the value target of each decision are its reward."""
    return ppo.Collected(
        seen=Rows(),
        hidden=Rows(),
        picks=torch.zeros(4, dtype=torch.long),
        logs=logs,
        expected=torch.zeros(4),
        last_expected=torch.zeros(4),
        values=torch.zeros(4),
        rewards=torch.tensor([rewards]),
        ends=torch.ones(1, 4, dtype=torch.bool),
        last=torch.zeros(4),
        finished=(),
    )


def both(net, make, **settings):
    """An optimizer of one kind for each side of the net."""
    return ppo.Optimizers(make(net.picker(), **settings), make(net.grader(), **settings))


def one_step(net, collected, **settings):
    """One update of one batch that moves nothing: the report, with the gradients left on the net."""
    settings = {"epochs": 1, "batches": 1, "largest_step": 1e9, "furthest": None} | settings
    still = both(net, torch.optim.SGD, lr=0.0)
    return ppo.update(net, still, collected, ppo.Settings(**settings), torch.Generator().manual_seed(1))


RATIOS = torch.tensor([1.4, 0.6, 0.6, 1.4])


def test_one_update_against_numbers_worked_out_by_hand():
    """Clip 0.2, value weight 0.5, entropy weight 0.01. Both candidates stand at probability 1/2 now; the
    picks were collected at probabilities 0.5/1.4 and 0.5/0.6, so the ratios are 1.4, 0.6, 0.6, 1.4, and
    the advantages are 1, 1, -1, -1.

    min(ratio * advantage, clipped ratio * advantage) is 1.2, 0.6, -0.8, -1.4: the first is held at the
    upper edge and the third at the lower, the second and the fourth are not held. Their mean is -0.1, so
    the picking loss is 0.1. (Without the clip it would be 1.4, 0.6, -0.6, -1.4 and the loss 0.)

    Only the two that are not held pull on the scores: d ratio / d score = ratio * (1 - 1/2), and the loss
    is minus the mean, so the gradients are -0.6 * 0.5 / 4 = -0.075 and 1.4 * 0.5 / 4 = 0.175. The entropy
    is at its largest and pulls nowhere. Each estimate is 0 against targets 1, 1, -1, -1: loss 1.
    Estimate A's loss is in the picker's objective at half its weight, gradient 0.5 * 2 * (0 - target) / 4;
    estimate B's is an objective of its own, gradient 2 * (0 - target) / 4."""
    net = Table()
    report = one_step(net, four((0.5 / RATIOS).log(), [1.0, 1.0, -1.0, -1.0]))
    assert report["picking"] == pytest.approx(0.1, abs=1e-6)
    assert report["expecting"] == pytest.approx(1.0, abs=1e-6)
    assert report["grading"] == pytest.approx(1.0, abs=1e-6)
    assert report["entropy"] == pytest.approx(math.log(2), abs=1e-6)
    assert report["whole"] == pytest.approx(0.1 + 0.5 * 1.0 - 0.01 * math.log(2), abs=1e-6)
    assert (report["steps"], report["share"]) == (1, 1.0)
    assert net.logits.grad[:, 0].tolist() == pytest.approx([0.0, -0.075, 0.0, 0.175], abs=1e-6)
    assert net.logits.grad[:, 1].tolist() == pytest.approx([0.0, 0.075, 0.0, -0.175], abs=1e-6)
    assert net.a.grad.tolist() == pytest.approx([-0.25, -0.25, 0.25, 0.25], abs=1e-6)
    assert net.b.grad.tolist() == pytest.approx([-0.5, -0.5, 0.5, 0.5], abs=1e-6)


def test_each_side_is_cut_by_its_own_size():
    """The same update with the gradient cut to 0.1. The picker's side holds the gradients of the scores
    and of estimate A: their size is sqrt(2 * (0.075^2 + 0.175^2) + 4 * 0.25^2) = sqrt(0.3225). Estimate
    B's side holds four of 0.5: size 1. Each side is brought to 0.1 by its own size, so the largest
    gradient of a score is 0.175 * 0.1 / sqrt(0.3225), whatever the size of B's."""
    net = Table()
    one_step(net, four((0.5 / RATIOS).log(), [1.0, 1.0, -1.0, -1.0]), largest_step=0.1)
    picker = torch.cat([net.logits.grad.flatten(), net.a.grad])
    assert picker.norm().item() == pytest.approx(0.1, rel=1e-4)
    assert net.b.grad.norm().item() == pytest.approx(0.1, rel=1e-4)
    assert net.logits.grad[3, 0].item() == pytest.approx(0.175 * 0.1 / math.sqrt(0.3225), rel=1e-4)
    assert net.b.grad.tolist() == pytest.approx([-0.05, -0.05, 0.05, 0.05], rel=1e-4)


def test_the_entropy_pulls_the_scores_together_in_an_update():
    """Advantages and targets all zero, so nothing but the entropy pulls. The first candidate stands at
    probability p = 3/4. d entropy / d its score = -p (1 - p) ln(p / (1 - p)); the objective holds minus
    0.01 times the mean entropy, so the gradient on that score is 0.01 * (3/16) * ln 3 / 4: a step
    against it lowers the score of the likelier candidate."""
    net = Table(first=math.log(3))
    report = one_step(net, four(torch.zeros(4), [0.0, 0.0, 0.0, 0.0]))
    pull = 0.01 * 0.75 * 0.25 * math.log(3) / 4
    assert report["picking"] == pytest.approx(0.0, abs=1e-9)
    assert net.logits.grad[:, 0].tolist() == pytest.approx([pull] * 4, rel=1e-5)
    assert net.logits.grad[:, 1].tolist() == pytest.approx([-pull] * 4, rel=1e-5)


def test_an_update_refuses_an_objective_that_is_not_a_number():
    net = Table()
    with torch.no_grad():
        net.logits[2, 0] = float("nan")
    with pytest.raises(FloatingPointError, match="not a finite number"):
        one_step(net, four(torch.zeros(4), [1.0, 1.0, 1.0, 1.0]))
    net = Table()
    with torch.no_grad():
        net.b[1] = float("inf")
    with pytest.raises(FloatingPointError, match="grading"):
        one_step(net, four(torch.zeros(4), [1.0, 1.0, 1.0, 1.0]))
    net = Table()
    with torch.no_grad():
        net.logits[:, 1] = float("-inf")  # a candidate that is offered, and not the one picked
    with pytest.raises(FloatingPointError, match="entropy"):
        one_step(net, four(torch.zeros(4), [1.0, 1.0, 1.0, 1.0]))


def blown(schema):
    """A net and a collection on which estimate B's loss is a finite number, 1e20, and its gradient is
    not: B's last weight is 1e10, the hidden values are 1e30, and their product with the error is past
    what a number of this width holds."""
    net = Net(schema, width=16, layers=1, heads=2)
    collected = ppo.Collector([probes.Constant(schema)], 31).collect(net, 4, 0.99)
    hidden = collected.hidden
    hidden = dataclasses.replace(hidden, values=torch.full_like(hidden.values, 1e30), told=torch.ones_like(hidden.told))
    with torch.no_grad():
        for parameter in net.grader():
            parameter.zero_()
        net.told.bias[0] = 1.0
        net.graded[0].weight[0, 16] = 1.0
        net.graded[-1].weight[0, 0] = 1e10
    return net, dataclasses.replace(collected, hidden=hidden)


def test_an_update_refuses_a_gradient_that_is_not_a_number_before_either_side_steps(schema):
    net, collected = blown(schema)
    settings = ppo.Settings(epochs=1, batches=1, furthest=None)
    with torch.no_grad():
        scores, expected, graded = net(collected.seen, collected.hidden)
        nothing = torch.zeros(4)
        offered, picks, logs = collected.seen.offered, collected.picks, collected.logs
        parts = ppo.losses(scores, offered, expected, graded, picks, logs, nothing, nothing, nothing, settings)
    assert parts["grading"].item() == pytest.approx(1e20, rel=1e-3)  # the objective itself is a number
    before = [parameter.detach().clone() for parameter in net.parameters()]
    optimizers = ppo.optimizers(net, settings.rate)
    with pytest.raises(FloatingPointError, match="gradient of estimate B's side"):
        ppo.update(net, optimizers, collected, settings, torch.Generator().manual_seed(123))
    assert all(torch.equal(now, was) for now, was in zip(net.parameters(), before, strict=True))
    assert held(optimizers.picker) == {}
    assert held(optimizers.grader) == {}


def test_an_update_refuses_a_candidate_whose_score_is_minus_infinity(schema, monkeypatch):
    """Every decision of a real collection, with the candidates not picked scored minus infinity: they
    are candidates all the same, and the objective has no number for them."""
    net = Net(schema, width=16, layers=1, heads=2)
    collected = ppo.Collector([probes.Choice(schema)], 31).collect(net, 4, 0.99)
    picked = torch.zeros_like(collected.seen.offered).scatter_(1, collected.picks[:, None], True)
    scores = Net._scores
    monkeypatch.setattr(torch, "randperm", lambda size, **_: torch.arange(size))  # rows in their order
    monkeypatch.setattr(
        Net,
        "_scores",
        lambda self, seen, records, whole: scores(self, seen, records, whole).masked_fill(~picked, -math.inf),
    )
    settings = ppo.Settings(epochs=1, batches=1, furthest=None)
    with pytest.raises(FloatingPointError, match="entropy"):
        ppo.update(net, ppo.optimizers(net, settings.rate), collected, settings, torch.Generator().manual_seed(123))


def test_how_far_the_picks_have_moved_and_the_end_of_the_pickers_steps_when_too_far():
    net = Table(first=-math.log(3))  # the candidate picked stands at 1/4 now
    collected = four(torch.full((4,), 0.5).log(), [1.0, 1.0, 1.0, 1.0])  # and stood at 1/2 when picked
    assert ppo.moved(net, collected) == pytest.approx(math.log(2), rel=1e-6)
    assert ppo.within(net, collected, 1.0)  # ln 2 is not further than 1
    assert not ppo.within(net, collected, 0.5)
    with torch.no_grad():
        net.logits[0, 0] = float("nan")
    assert math.isnan(ppo.moved(net, collected))
    assert not ppo.within(net, collected, 1e9)  # a measure that is not a number is not within any bound
    for sign in (1.0, -1.0):  # nor is one without end, whichever way
        endless = four(torch.full((4,), sign * math.inf), [1.0, 1.0, 1.0, 1.0])
        assert ppo.moved(Table(), endless) == sign * math.inf
        assert not ppo.within(Table(), endless, 1e9)
    net = Table(first=-math.log(3))

    def steps(furthest):
        settings = ppo.Settings(epochs=2, batches=2, furthest=furthest)
        still = both(net, torch.optim.SGD, lr=0.0)
        return ppo.update(net, still, collected, settings, torch.Generator().manual_seed(1))["steps"]

    assert steps(None) == 4
    assert steps(1.0) == 4
    assert steps(0.5) == 1  # the picker's side stops after its first step


def held(optimizer):
    """What an optimizer holds for each of its parameters, as plain numbers."""
    state = optimizer.state_dict()["state"]
    return {
        place: {name: torch.as_tensor(value).tolist() for name, value in entry.items()}
        for place, entry in state.items()
    }


def stepped(make, furthest, rate):
    """One update of one batch from even scores, every pick with advantage -1 and every reward -1."""
    collected = four(torch.full((4,), 0.5).log(), [-1.0, -1.0, -1.0, -1.0])
    net = Table()
    optimizers = both(net, make, lr=rate)
    settings = ppo.Settings(epochs=1, batches=1, largest_step=1e9, furthest=furthest)
    report = ppo.update(net, optimizers, collected, settings, torch.Generator().manual_seed(1))
    return net, optimizers, report, collected


def test_a_step_that_moves_the_picks_too_far_is_shortened_to_the_longest_that_does_not():
    """One step of plain gradient descent at a rate of 4 from even scores, every pick with advantage -1.
    The gradient on a score picked is 1 * (1 - 1/2) / 4 = 0.125, so the whole step takes it down by 0.5
    and the other up by 0.5: the pick falls from 1/2 to 1 / (1 + e) = 0.269, a fall of 0.62 in its
    logarithm. Halved five times the scores are 1/32 apart and the fall is 0.0157, within the bound of
    0.02; halved four times it is 0.0317, too far. So the picker's weights lie 1/32 of the way along the
    line from where they were to the whole step. Estimate B's weights are not the picker's: its step is
    whole (gradient 2 * (0 + 1) / 4 = 0.5, times the rate)."""
    whole, _, report, collected = stepped(torch.optim.SGD, None, 4.0)
    assert report["share"] == 1.0
    assert whole.logits[0].tolist() == pytest.approx([-0.5, 0.5])
    assert whole.a.tolist() == pytest.approx([-1.0] * 4)
    assert ppo.moved(whole, collected) == pytest.approx(math.log(0.5 * (1 + math.e)), rel=1e-5)
    net, _, report, _ = stepped(torch.optim.SGD, 0.02, 4.0)
    assert (report["steps"], report["share"]) == (1, 1 / 32)
    assert ppo.moved(net, collected) == pytest.approx(0.0157, abs=1e-4)
    assert torch.allclose(net.logits, whole.logits / 32)
    assert torch.allclose(net.a, whole.a / 32)
    assert net.b.tolist() == pytest.approx([-2.0] * 4)
    with torch.no_grad():
        net.logits.copy_(whole.logits / 16)
    assert ppo.moved(net, collected) == pytest.approx(0.0317, abs=1e-4)
    # a bound nothing so short can keep: the step is taken back whole
    net, _, report, _ = stepped(torch.optim.SGD, 1e-9, 4.0)
    assert (report["steps"], report["share"]) == (1, 0.0)
    assert torch.equal(net.logits, torch.zeros(4, 2))
    assert torch.equal(net.a, torch.zeros(4))
    assert net.b.tolist() == pytest.approx([-2.0] * 4)


def test_what_adam_holds_after_a_step_shortened_and_after_a_step_taken_back():
    """The same step with Adam at a rate of 0.5. Adam's first step moves every weight by the rate against
    the sign of its gradient: the scores go to -0.5 and 0.5 as above, estimate A's weights (gradient
    0.5 * 2 * (0 + 1) / 4 = 0.25) to -0.5, estimate B's (its own optimizer) to -0.5. After that step Adam
    holds, for a gradient g: the count 1, the mean 0.1 * g and the mean of squares 0.001 * g * g.

    Shortened: the weights lie 1/32 of the way, and Adam holds what it holds after the whole step.
    Taken back: the weights and Adam are as before the step. Adam held nothing then, holds nothing now,
    and a further step on gradients of zero moves no weight."""
    whole, optimizers, _, _ = stepped(torch.optim.Adam, None, 0.5)
    assert whole.logits[0].tolist() == pytest.approx([-0.5, 0.5], rel=1e-5)
    assert whole.a.tolist() == pytest.approx([-0.5] * 4, rel=1e-5)
    after_whole = held(optimizers.picker)
    assert after_whole[0]["step"] == 1.0
    assert after_whole[0]["exp_avg"][0] == pytest.approx([0.0125, -0.0125])
    assert after_whole[0]["exp_avg_sq"][0] == pytest.approx([1.5625e-5, 1.5625e-5])
    assert after_whole[1]["exp_avg"] == pytest.approx([0.025] * 4)

    net, optimizers, report, _ = stepped(torch.optim.Adam, 0.02, 0.5)
    assert report["share"] == 1 / 32
    assert torch.allclose(net.logits, whole.logits / 32)
    assert torch.allclose(net.a, whole.a / 32)
    assert held(optimizers.picker) == after_whole
    assert net.b.tolist() == pytest.approx([-0.5] * 4, rel=1e-5)

    net, optimizers, report, _ = stepped(torch.optim.Adam, 1e-9, 0.5)
    assert report["share"] == 0.0
    assert held(optimizers.picker) == {}
    assert net.b.tolist() == pytest.approx([-0.5] * 4, rel=1e-5)
    for parameter in net.picker():
        parameter.grad = torch.zeros_like(parameter)
    optimizers.picker.step()
    assert torch.equal(net.logits, torch.zeros(4, 2))
    assert torch.equal(net.a, torch.zeros(4))


def test_a_step_taken_back_leaves_adam_as_an_earlier_step_left_it():
    """Two updates. The first has no bound and its step stands. The second has a bound nothing can keep:
    its step is taken back, and the weights and everything Adam holds are those the first update left."""
    collected = four(torch.full((4,), 0.5).log(), [-1.0, -1.0, -1.0, -1.0])
    net = Table()
    optimizers = both(net, torch.optim.Adam, lr=0.5)
    draws = torch.Generator().manual_seed(1)
    free = ppo.Settings(epochs=1, batches=1, largest_step=1e9, furthest=None)
    ppo.update(net, optimizers, collected, free, draws)
    weights = [parameter.detach().clone() for parameter in net.picker()]
    before = held(optimizers.picker)
    assert before[0]["step"] == 1.0
    report = ppo.update(net, optimizers, collected, dataclasses.replace(free, furthest=1e-9), draws)
    assert report["share"] == 0.0
    assert weights
    assert all(torch.equal(now, was) for now, was in zip(net.picker(), weights, strict=True))
    assert held(optimizers.picker) == before
    assert held(optimizers.grader)[0]["step"] == 2.0  # estimate B's side took both its steps


@pytest.mark.parametrize("defaults", [False, True])
def test_the_hidden_part_of_an_update_changes_nothing_on_the_pickers_side(schema, defaults):
    """Two real updates from the same weights, the same decisions, the same grades handed in and the same
    draws. Change the hidden input and B values while holding B advantages fixed. Every weight
    of the picker's side and everything its optimizer holds come out bit for bit the same."""
    torch.manual_seed(23)
    base = Net(schema, width=16, layers=1, heads=2)

    class ToldChoice(probes.Choice):
        def begin(self):
            frame = super().begin()
            return dataclasses.replace(frame, hidden=self.dice.standard_normal(schema.hidden).astype("float32"))

    # At 16 draws the movement estimate can stop the picker on its first step.
    # Collect 128 real draws with independent starts, keeping the ordinary initial policy.
    environments = [problem(schema) for _ in range(8) for problem in (ToldChoice, probes.Secret)]
    collected = ppo.Collector(environments, 23).collect(base, 8, 0.99)
    hidden = collected.hidden
    assert (hidden.told & (collected.seen.offered.sum(1) >= 2)).any()
    if defaults:
        settings = ppo.Settings()
        assert collected.ends.any()
        values = torch.randn_like(collected.values) * 100
        last = torch.randn_like(collected.last)
    else:
        settings = ppo.Settings(gamma=1.0, lam=0.0)
        collected = dataclasses.replace(
            collected,
            values=torch.zeros_like(collected.values),
            last=torch.zeros_like(collected.last),
            ends=torch.zeros_like(collected.ends),
        )
        last = torch.tensor([2.0, 16.0]).repeat(len(environments) // 2)
        values = last.repeat(collected.rewards.shape[0])
    other = dataclasses.replace(
        collected, values=values, last=last, hidden=dataclasses.replace(hidden, values=hidden.values * 100000)
    )
    advantages = ppo.advantages
    gain, _ = advantages(
        collected.rewards,
        collected.values.view_as(collected.rewards),
        collected.ends,
        collected.last,
        settings.gamma,
        settings.lam,
    )

    def updated(collection):
        net = copy.deepcopy(base)
        optimizers = ppo.optimizers(net, settings.rate)
        inputs = []
        losses = ppo.losses

        def recording(*args):
            inputs.append(torch.stack(args[-4:-2]).contiguous().view(torch.uint8))
            return losses(*args)

        with pytest.MonkeyPatch.context() as patch:
            if defaults:

                def fixed_gain(rewards, values, ends, last, gamma, lam):
                    advantage, target = advantages(rewards, values, ends, last, gamma, lam)
                    return (gain if last is collection.last else advantage), target

                patch.setattr(ppo, "advantages", fixed_gain)
            patch.setattr(ppo, "losses", recording)
            report = ppo.update(net, optimizers, collection, settings, torch.Generator().manual_seed(24))
        return net, optimizers, report, torch.cat(inputs, dim=1)

    (first, one, told, inputs), (second, two, told_other, other_inputs) = updated(collected), updated(other)
    assert torch.equal(inputs, other_inputs), "B advantage and A target must match bit for bit"
    assert all(torch.equal(a, b) for a, b in zip(first.picker(), second.picker(), strict=True)), (
        "changing hidden inputs changed picker weights"
    )
    for left, right in zip(one.picker.state.values(), two.picker.state.values(), strict=True):
        for key in left:
            assert torch.equal(left[key].reshape(-1).view(torch.uint8), right[key].reshape(-1).view(torch.uint8))
    assert told["steps"] > 1
    assert math.isfinite(told["grading"])
    assert math.isfinite(told_other["grading"])
    assert told["grading"] != told_other["grading"]  # the change did reach estimate B
    assert len(first.grader()) > 0
    assert all(not torch.equal(a, b) for a, b in zip(first.grader(), second.grader(), strict=True))
    assert all(torch.isfinite(parameter).all() for net in (first, second) for parameter in net.parameters())
    assert len(first.picker()) > 0
    assert held(one.picker) == held(two.picker)
    assert len(held(one.picker)) == len(first.picker())
    assert (told["picking"], told["expecting"], told["steps"], told["share"]) == (
        told_other["picking"],
        told_other["expecting"],
        told_other["steps"],
        told_other["share"],
    )


class Logged(probes.Worth):
    """Worth, keeping the seed and the worth at the start of each run, and every plain reward."""

    def __init__(self, schema, starts, rewards):
        super().__init__(schema)
        self.starts, self.rewards = starts, rewards

    def reset(self, seed):
        frame = super().reset(seed)
        self.starts.append((seed, self.worth))
        return frame

    def step(self, pick):
        frame, reward = super().step(pick)
        self.rewards.append(reward)
        return frame, reward


@pytest.mark.parametrize("gamma", [0.5, 1.0])
def test_a_collection_shapes_rewards_at_the_discount_it_is_given(schema, gamma):
    starts, plain = [], []
    collector = ppo.Collector([Logged(schema, starts, plain)], seed=43)
    collected = collector.collect(Net(schema, width=16, layers=1, heads=2), steps=3, gamma=gamma)  # one run of Worth
    assert collected.ends[:, 0].tolist() == [False, False, True]
    assert collected.finished == (sum(plain),)
    shaped = sum(gamma**t * reward for t, reward in enumerate(collected.rewards[:, 0].tolist()))
    assert shaped == pytest.approx(sum(gamma**t * reward for t, reward in enumerate(plain)) - starts[0][1], abs=1e-5)
    assert collected.seen.kinds.shape[0] == 3
    assert not collected.hidden.told.any()


def test_no_seed_starts_two_runs_of_a_collector(schema):
    starts = []
    environments = [Logged(schema, starts, []) for _ in range(3)]
    collector = ppo.Collector(environments, seed=500)
    net = Net(schema, width=16, layers=1, heads=2)
    first = collector.collect(net, steps=6, gamma=0.9)
    second = collector.collect(net, steps=6, gamma=0.9)
    seeds = [seed for seed, _ in starts]
    assert len(first.finished) == len(second.finished) == 3 * 6 // 3  # every run of Worth is three decisions long
    assert seeds == list(range(500, 500 + 3 + 12))  # three at the start, then one after each run that ended


class Reusing(probes.Probe):
    """A producer that hands over the same arrays at every decision and writes the next decision into
    them: 1, 2, 3 and so on, in the visible value and in the hidden part."""

    def begin(self):
        builder = Builder(self.schema)
        builder.record(self.kinds[0], [1.0])
        builder.candidate(self.acts[0])
        builder.hide([1.0] * self.schema.hidden)
        self.frame = builder.frame()
        return self.frame

    def step(self, _pick):
        self.frame.values[0, 0] += 1
        self.frame.hidden[:] += 1
        return self.frame, 0.0


def test_a_collection_keeps_each_frame_as_it_was_at_the_decision(schema):
    collector = ppo.Collector([Reusing(schema)], seed=100)
    collected = collector.collect(Net(schema, width=16, layers=1, heads=2), steps=3, gamma=0.9)
    assert collected.seen.values[:, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert collected.hidden.values[:, 0].tolist() == [1.0, 2.0, 3.0]


def test_training_refuses_to_start_unless_pinned(schema):
    net = Net(schema, width=16, layers=1, heads=2)
    torch.use_deterministic_algorithms(False)
    try:
        with pytest.raises(RuntimeError, match=r"pin\(\)"):
            ppo.train(net, [probes.Constant(schema)], updates=1)
    finally:
        ppo.pin()
    torch.set_num_threads(2)
    try:
        with pytest.raises(RuntimeError, match=r"pin\(\)"):
            ppo.train(net, [probes.Constant(schema)], updates=1)
    finally:
        ppo.pin()
    torch.use_deterministic_algorithms(True, warn_only=True)  # a warning in place of a refusal
    try:
        with pytest.raises(RuntimeError, match=r"pin\(\)"):
            ppo.train(net, [probes.Constant(schema)], updates=1)
    finally:
        ppo.pin()
    assert ppo.pinned()
    assert ppo.train(net, [probes.Constant(schema)], updates=1) == [1.0] * 16


def mixed(schema):
    """Problems of different shapes, one of them with a hidden part, learned from in one collection."""
    return [probes.Pointed(schema), probes.Unseen(schema), probes.Secret(schema), probes.Worth(schema)]


def weights(schema, seed, grader_epochs=0):
    torch.manual_seed(seed)
    net = Net(schema, width=16, layers=1, heads=2)
    finished = ppo.train(net, mixed(schema), updates=3, seed=seed, settings=ppo.Settings(grader_epochs=grader_epochs))
    return torch.cat([p.detach().flatten() for p in net.parameters()]), finished


@pytest.mark.parametrize("grader_epochs", [0, 3])
def test_the_same_seed_gives_the_same_numbers_twice(schema, grader_epochs):
    first, finished = weights(schema, 7, grader_epochs)
    second, finished_again = weights(schema, 7, grader_epochs)
    other, _ = weights(schema, 8, grader_epochs)
    assert torch.equal(first, second)
    assert finished == finished_again
    assert not torch.equal(first, other)


ONE_RUN = """
import hashlib, torch
from learn import layout, ppo
from test_ppo import weights
ppo.pin()
numbers, finished = weights(layout.schema(), 7)
print(hashlib.sha256(numbers.numpy().tobytes()).hexdigest(), sum(finished))
"""


def test_two_processes_give_the_same_numbers(schema):
    def run(hash_seed):
        # where this process finds learn, ftlenv and this file; another order of every set and dict
        settings = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONHASHSEED": hash_seed}
        done = subprocess.run(
            [sys.executable, "-c", ONE_RUN], capture_output=True, text=True, check=False, env=settings
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    numbers, finished = weights(schema, 7)
    here = f"{hashlib.sha256(numbers.numpy().tobytes()).hexdigest()} {sum(finished)}\n"
    assert run("1") == here
    assert run("4") == here


def test_independent_bootstraps_in_update():
    net = Table()
    batch = four(torch.zeros(4), [1.0] * 4)
    batch = dataclasses.replace(batch, ends=~batch.ends, last_expected=batch.last + 4, last=batch.last + 8)
    # One transition, gamma=1/2: reward + half of 4 or 8 gives targets 3 and 5.
    report = one_step(net, batch, gamma=0.5)
    assert number(report["expecting"], "A loss") == 9.0, "A must learn target 3"
    assert number(report["grading"], "B loss") == 25.0, "B must learn target 5"


def test_collector_keeps_public_values(schema):
    net = Net(schema, width=16, layers=1, heads=2)
    collector = ppo.Collector([probes.Worth(schema), probes.Worth(schema)], 19)
    collected = collector.collect(net, 3, 1.0)
    with torch.no_grad():
        for step in range(3):
            seen = collected.seen.take(slice(2 * step, 2 * step + 2))
            expected = net.expect(seen)
            assert not torch.equal(seen.values[0], seen.values[1])
            assert expected[0] != expected[1]
            for env in range(2):
                assert torch.equal(collected.expected[2 * step + env], expected[env])
        last = net.expect(ppo.see(collector.frames, schema))
        assert last[0] != last[1]
        for env in range(2):
            assert torch.equal(collected.last_expected[env], last[env]), "A bootstrap must equal its public estimate"
    assert not torch.equal(collected.expected, collected.values)
    assert not torch.equal(collected.last_expected, collected.last)


def test_multistep_update_targets(monkeypatch):
    # env 0: rewards 1,0,2; run ends with decision 1; decision 2 open. env 1: rewards 0,1,0, no end.
    # gamma .9 lam .8 ; g*l = .72
    rewards = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
    ends = torch.tensor([[False, False], [True, False], [False, False]])
    a = torch.tensor([[0.5, 0.1], [0.4, 0.2], [0.3, 0.3]])
    a_last = torch.tensor([0.2, 0.4])
    b = torch.tensor([[1.0, -1.0], [2.0, 0.0], [3.0, 1.0]])
    b_last = torch.tensor([-1.0, 2.0])
    # A, env 0: t2: 2+.18-.3=1.88 -> target 2.18 ; t1: 0-.4=-.4 -> 0 ; t0: 1+.36-.5=.86 +.72*-.4=.572 -> 1.072
    # A, env 1: t2: 0+.36-.3=.06 -> .36 ; t1: 1+.27-.2=1.07+.72*.06=1.1132 -> 1.3132
    # t0: 0+.18-.1=.08+.72*1.1132=.881504 -> .981504
    want_a = [1.072, 0.981504, 0.0, 1.3132, 2.18, 0.36]
    # B, env 0: t2: 2-.9-3=-1.9 -> 1.1 ; t1: -2 -> 0 ; t0: 1+1.8-1=1.8+.72*-2=.36 -> 1.36
    # B, env 1: t2: 1.8-1=.8 -> 1.8 ; t1: 1+.9-0=1.9+.576=2.476 -> 2.476 ; t0: 0+0+1=1+.72*2.476=2.78272 -> 1.78272
    want_gain = [0.36, 2.78272, -2.0, 2.476, -1.9, 0.8]
    want_b = [1.36, 1.78272, 0.0, 2.476, 1.1, 1.8]
    c = ppo.Collected(
        seen=Rows(torch.arange(6)),
        hidden=Rows(torch.arange(6)),
        picks=torch.zeros(6, dtype=torch.long),
        logs=torch.full((6,), 0.5).log(),
        expected=a.flatten(),
        last_expected=a_last,
        values=b.flatten(),
        rewards=rewards,
        ends=ends,
        last=b_last,
        finished=(),
    )
    got = []
    real = ppo.losses

    def record(*args):
        got.append(args[6:9])
        return real(*args)

    monkeypatch.setattr(ppo, "losses", record)
    monkeypatch.setattr(torch, "randperm", lambda size, **_: torch.arange(size))
    net = Table(size=6)
    ppo.update(
        net,
        both(net, torch.optim.SGD, lr=0.0),
        c,
        ppo.Settings(gamma=0.9, lam=0.8, epochs=1, batches=1, furthest=None),
        torch.Generator(),
    )
    gain, ta, tb = got[0]
    assert gain.tolist() == pytest.approx(want_gain, abs=1e-6)
    assert ta.tolist() == pytest.approx(want_a, abs=1e-6)
    assert tb.tolist() == pytest.approx(want_b, abs=1e-6)
    assert not any(x.requires_grad for x in (gain, ta, tb))


def test_move_chunk_is_positive_and_reaches_bound_check(monkeypatch):
    net = Table()
    batch = four(torch.zeros(4), [1.0] * 4)
    with pytest.raises(ValueError, match="move chunk must be positive"):
        ppo.Settings(move_chunk=0)
    with pytest.raises(ValueError, match="move chunk must be positive"):
        ppo.moved(net, batch, -1)
    chunks = []
    monkeypatch.setattr(ppo, "within", lambda _net, _batch, _bound, chunk=None: chunks.append(chunk) is None)
    ppo.update(net, both(net, torch.optim.Adam), batch, ppo.Settings(move_chunk=3), torch.Generator())
    assert chunks and set(chunks) == {3}


@pytest.mark.parametrize("field", ["picks", "rewards"])
def test_empty_collection_refused(field):
    net = Table()
    batch = four(torch.zeros(4), [1.0] * 4)
    batch = dataclasses.replace(batch, **{field: getattr(batch, field)[:0]})
    with pytest.raises(ValueError, match="empty collection"):
        ppo.moved(net, batch)
    with pytest.raises(ValueError, match="empty collection"):
        ppo.update(net, both(net, torch.optim.Adam), batch, ppo.Settings(), torch.Generator())


@pytest.mark.parametrize(("field", "name"), [("expected", "A"), ("values", "B")])
def test_all_targets_checked_before_first_step(field, name, monkeypatch):
    net = Table()
    before = copy.deepcopy(net.state_dict())
    batch = four(torch.zeros(4), [1.0] * 4)
    getattr(batch, field)[-1] = math.inf
    monkeypatch.setattr(torch, "randperm", lambda size, **_: torch.arange(size))
    with pytest.raises(FloatingPointError, match=f"estimate {name} target"):
        ppo.update(net, both(net, torch.optim.Adam), batch, ppo.Settings(), torch.Generator())
    assert all(torch.equal(value, before[key]) for key, value in net.state_dict().items())


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_grader_epochs(bad):
    with pytest.raises(ValueError, match="grader_epochs"):
        ppo.Settings(grader_epochs=bad)


def test_extra_grader_epochs_by_hand():
    rewards = [1.0, -2.0, 4.0, -8.0]
    collected = four(torch.full((4,), 0.5).log(), rewards)

    def run(extra):
        net = Table()
        opt = ppo.Optimizers(torch.optim.Adam(net.picker()), torch.optim.SGD(net.grader(), lr=0.5))
        steps = []
        opt.grader.register_step_post_hook(lambda *_: steps.append(1))
        settings = ppo.Settings(epochs=1, batches=2, largest_step=100, furthest=None, grader_epochs=extra)
        report = ppo.update(net, opt, collected, settings, torch.Generator().manual_seed(17))
        assert len(steps) == 2 * (1 + extra), "wrong number of grader steps"
        # Two rows per batch: MSE gradient = b - reward. Each epoch halves the remaining error.
        assert net.b.tolist() == [r * (1 - 0.5 ** (1 + extra)) for r in rewards]
        return net.logits.tolist(), net.a.tolist(), held(opt.picker), report

    assert run(0) == run(3)


def test_extra_grader_epochs_hold_to_estimate_b_target():
    batch = four(torch.full((4,), 0.5).log(), [0.0, 2.0, 4.0, 6.0])
    batch.ends.fill_(False)
    batch.expected.fill_(3)
    batch.last_expected.fill_(-4)
    batch.last.fill_(2)
    # At gamma=1 the one-step targets are reward+2 for B and reward-4 for A.
    target = torch.tensor([2.0, 4.0, 6.0, 8.0])

    def run(extra):
        net = Table()
        opt = ppo.Optimizers(torch.optim.Adam(net.picker()), torch.optim.SGD(net.grader(), lr=0.5))
        settings = ppo.Settings(gamma=1.0, epochs=1, batches=2, largest_step=100, furthest=None, grader_epochs=extra)
        ppo.update(net, opt, batch, settings, torch.Generator().manual_seed(17))
        # Two rows per batch and rate 1/2 halve each row's error once per epoch.
        assert torch.equal(net.b, target * (1 - 0.5 ** (1 + extra))), "extra grading must learn estimate B's target"
        state = opt.picker.state_dict()
        tensors = [net.logits, net.a, *(v for entry in state["state"].values() for v in entry.values())]
        return state["param_groups"], [t.detach().numpy().tobytes() for t in tensors]

    assert run(0) == run(3)


def test_extra_grader_epochs_leave_the_real_picker_untouched(schema):
    torch.manual_seed(9)
    base = Net(schema, width=16, layers=1, heads=2)
    collected = ppo.Collector(mixed(schema), 31).collect(base, 4, 0.99)
    hidden = collected.hidden
    changed = dataclasses.replace(collected, hidden=dataclasses.replace(hidden, values=hidden.values + 100))

    def run(extra, batch):
        net = copy.deepcopy(base)
        opt = ppo.optimizers(net, 0.001)
        settings = ppo.Settings(epochs=1, batches=2, furthest=None, grader_epochs=extra)
        ppo.update(net, opt, batch, settings, torch.Generator().manual_seed(3))
        assert all(opt.grader.state[p]["step"].item() == 2 * (1 + extra) for p in net.grader())
        return net, opt.picker.state_dict()

    first, state = run(0, collected)
    trained, normal_state = run(3, collected)
    perturbed, changed_state = run(3, changed)
    for net, after in ((trained, normal_state), (perturbed, changed_state)):
        assert state["param_groups"] == after["param_groups"]
        assert state["state"].keys() == after["state"].keys()
        for i, values in state["state"].items():
            assert values.keys() == after["state"][i].keys()
            for name, value in values.items():
                assert torch.equal(
                    value.reshape(-1).view(torch.uint8), after["state"][i][name].reshape(-1).view(torch.uint8)
                )
        for old, new in zip(first.picker(), net.picker(), strict=True):
            assert torch.equal(old.view(torch.uint8), new.view(torch.uint8)), "extra grading changed picker weights"
            assert torch.equal(old.grad.view(torch.uint8), new.grad.view(torch.uint8)), (
                "extra grading changed picker gradients"
            )
        reference = first if net is trained else trained
        assert any(not torch.equal(a, b) for a, b in zip(reference.grader(), net.grader(), strict=True))


def test_extra_grader_step_clips_a_finite_gradient():
    net = Table()
    one_step(net, four(torch.zeros(4), [8.0] * 4), largest_step=0.125, grader_epochs=1)
    assert net.b.grad.norm().item() == pytest.approx(0.125)


@pytest.mark.parametrize("fault", ["loss", "gradient"])
def test_extra_grader_fault_precedes_step(monkeypatch, fault):
    collected = four(torch.full((4,), 0.5).log(), [1.0] * 4)
    settings = ppo.Settings(epochs=1, batches=1, furthest=None)
    reference = Table()
    expected = ppo.optimizers(reference, settings.rate)
    ppo.update(reference, expected, collected, settings, torch.Generator().manual_seed(7))
    net = Table()
    opt = ppo.optimizers(net, settings.rate)
    grade = net.grade

    def broken(seen, hidden):
        result = grade(seen, hidden)
        if fault == "loss":
            return result * math.inf
        result.register_hook(lambda grad: torch.full_like(grad, math.nan))
        return result

    monkeypatch.setattr(net, "grade", broken)
    message = "grading part" if fault == "loss" else "gradient of estimate B"
    with pytest.raises(FloatingPointError, match=message):
        ppo.update(
            net, opt, collected, dataclasses.replace(settings, grader_epochs=3), torch.Generator().manual_seed(7)
        )
    assert torch.equal(reference.b, net.b)
    assert held(expected.grader) == held(opt.grader)


def assert_paired_updates(base, batch, update, *, private=False):
    arms = []
    for extra in (0, 3):
        net = copy.deepcopy(base)
        settings = ppo.Settings(epochs=2, batches=2, grader_epochs=extra, furthest=None)
        arms.append((net, ppo.optimizers(net, settings.rate), settings, torch.Generator().manual_seed(17)))
    grader_streams = [torch.Generator().manual_seed(19) if private else None for _ in arms]
    for _ in range(2):
        for (net, opt, settings, draws), stream in zip(arms, grader_streams, strict=True):
            update(net, opt, batch, settings, draws, grader_draws=stream)
        (a, oa, _, da), (b, ob, _, db) = arms
        assert torch.equal(da.get_state(), db.get_state()), "joint shuffle advanced"
        for x, y in zip(a.picker(), b.picker(), strict=True):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for key, value in oa.picker.state[x].items():
                assert torch.equal(
                    value.reshape(-1).view(torch.uint8), ob.picker.state[y][key].reshape(-1).view(torch.uint8)
                )
        assert any(not torch.equal(x, y) for x, y in zip(a.grader(), b.grader(), strict=True))


def test_two_updates_share_only_joint_shuffle():
    batch = four(torch.full((4,), 0.5).log(), [1.0, -1.0, 2.0, 3.0])
    assert_paired_updates(Table(), batch, ppo.update)


def test_collection_moves_to_meta(schema):
    batch = ppo.Collector([probes.Constant(schema)], 1).collect(Net(schema), 1, 1.0)
    meta = batch.to("meta")
    assert meta.finished is batch.finished
    for name, value in vars(meta).items():
        if name in {"seen", "hidden"}:
            assert all(t.device.type == "meta" for t in vars(value).values())
        elif name != "finished":
            assert value.device.type == "meta"


def test_cuda_pin_requires_workspace_and_backend_settings(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert ppo.pinned("cpu")
    assert not ppo.pinned("cuda")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for backend, flag, value in (
        (torch.backends.cudnn, "benchmark", False),
        (torch.backends.cudnn, "deterministic", True),
        (torch.backends.cuda.matmul, "allow_tf32", False),
        (torch.backends.cudnn, "allow_tf32", False),
    ):
        setattr(backend, flag, not value)
        assert not ppo.pinned("cuda")
        ppo.pin()
        assert getattr(backend, flag) == value
        assert ppo.pinned("cuda")


def test_moved_dedup_matches_naive_and_skips_redundant_passes(schema, monkeypatch):
    ppo.pin()
    torch.manual_seed(11)
    base = Net(schema, width=16, layers=2, heads=2)
    collected = ppo.Collector([probes.Choice(schema) for _ in range(4)], 5).collect(base, 4, 0.99)
    advantage, target_b = ppo.advantages(
        collected.rewards,
        collected.values.view_as(collected.rewards),
        collected.ends,
        collected.last,
        0.99,
        0.95,
    )
    _, target_a = ppo.advantages(
        collected.rewards,
        collected.expected.view_as(collected.rewards),
        collected.ends,
        collected.last_expected,
        0.99,
        0.95,
    )
    adv, ta, tb = advantage.flatten(), target_a.flatten(), target_b.flatten()

    orig_moved = ppo.moved
    orig_within = ppo.within

    def naive_within(*args, **kwargs):
        return orig_within(*args, **kwargs)

    def run_variant(settings, *, naive):
        calls = [0]

        def counting_moved(*args, **kwargs):
            calls[0] += 1
            return orig_moved(*args, **kwargs)

        net = copy.deepcopy(base)
        opt = ppo.optimizers(net, settings.rate)
        with monkeypatch.context() as mp:
            mp.setattr(ppo, "moved", counting_moved)
            if naive:
                mp.setattr(ppo, "within", naive_within)
            rep = ppo.update_targets(
                net, opt, collected, settings, torch.Generator().manual_seed(23), adv, ta, tb, diagnostics=True
            )
        return net, opt, rep, calls[0]

    # Measure step-1 and step-2 movement first so we can construct exact shortened and step-2-rollback bounds.
    _, _, probe_s1, _ = run_variant(ppo.Settings(epochs=1, batches=4, rate=1e-2, furthest=None), naive=True)
    _, _, probe_s2, _ = run_variant(ppo.Settings(epochs=2, batches=2, rate=1e-2, furthest=None), naive=True)
    step1_far = probe_s1["first_step_moved"]
    assert step1_far > 0

    cases = [
        (ppo.Settings(epochs=2, batches=2, rate=1e-3, furthest=1.0), 2, False, False),
        (ppo.Settings(epochs=2, batches=2, rate=1e-3, furthest=1.0, grader_epochs=2), 2, False, False),
        (ppo.Settings(epochs=2, batches=2, rate=1e-2, furthest=step1_far * 0.5), 2, True, False),
        (ppo.Settings(epochs=2, batches=2, rate=1e-2, furthest=1e-12), 1, True, True),
        (ppo.Settings(epochs=2, batches=2, rate=1e-3, furthest=None), 0, False, False),
    ]
    if probe_s2["accepted_moved"] > step1_far > 0:
        # Step 1 accepted, later step exceeds bound and rolls back or shortens.
        cases.append((ppo.Settings(epochs=2, batches=2, rate=1e-2, furthest=step1_far + 1e-9), 2, True, None))

    for settings, expected_saved, want_short, want_rb in cases:
        net_d, opt_d, rep_d, calls_d = run_variant(settings, naive=False)
        net_n, opt_n, rep_n, calls_n = run_variant(settings, naive=True)
        assert calls_n - calls_d == expected_saved, (settings, calls_n, calls_d)
        assert rep_d == rep_n, (settings, rep_d, rep_n)
        assert rep_d["shortened"] is want_short
        if want_rb is not None:
            assert rep_d["rolled_back"] is want_rb
        for p_d, p_n in zip(net_d.parameters(), net_n.parameters(), strict=True):
            assert torch.equal(p_d, p_n)
        assert held(opt_d.picker) == held(opt_n.picker)
        assert held(opt_d.grader) == held(opt_n.grader)

    # Single unbounded step reuses first_step_moved for accepted_moved (1 call instead of 2).
    net_1, _, rep_1, calls_1 = run_variant(ppo.Settings(epochs=1, batches=1, rate=1e-3, furthest=None), naive=False)
    assert calls_1 == 1
    assert rep_1["accepted_moved"] == rep_1["first_step_moved"] == orig_moved(net_1, collected)

    # Explicit step-2 rollback case: force step 2 to exceed a tiny bound while step 1 is accepted.
    forced_calls = [0]
    step_seen = [0]

    def forced_moved(*_args, **_kwargs):
        forced_calls[0] += 1
        step_seen[0] += 1
        return 0.005 if step_seen[0] == 1 else 10.0

    def run_step2_rb(*, naive):
        forced_calls[0] = 0
        step_seen[0] = 0
        net = copy.deepcopy(base)
        opt = ppo.optimizers(net, 1e-3)
        settings = ppo.Settings(epochs=1, batches=2, rate=1e-3, furthest=0.02)
        with monkeypatch.context() as mp:
            mp.setattr(ppo, "moved", forced_moved)
            if naive:
                # Naive calls moved twice on step 1, 1 + 6 times on step 2, and once at end (0.005).
                def naive_moved(*_args, **_kwargs):
                    forced_calls[0] += 1
                    idx = forced_calls[0]
                    if idx in (1, 2, 10):
                        return 0.005
                    return 10.0

                mp.setattr(ppo, "moved", naive_moved)
                mp.setattr(ppo, "within", naive_within)
            rep = ppo.update_targets(
                net, opt, collected, settings, torch.Generator().manual_seed(23), adv, ta, tb, diagnostics=True
            )
        return net, rep, forced_calls[0]

    net_rb_d, rep_rb_d, calls_rb_d = run_step2_rb(naive=False)
    net_rb_n, rep_rb_n, calls_rb_n = run_step2_rb(naive=True)
    assert rep_rb_d["steps"] == 2 and rep_rb_d["rolled_back"] is True and rep_rb_d["accepted_moved"] == 0.005
    assert rep_rb_d == rep_rb_n
    assert calls_rb_n - calls_rb_d == 2
    for p_d, p_n in zip(net_rb_d.parameters(), net_rb_n.parameters(), strict=True):
        assert torch.equal(p_d, p_n)


def test_grader_rate_validation_and_independent_optimizer_step(schema):
    for bad in (0, 0.0, -3e-4, math.nan, math.inf, -math.inf, True, False, "3e-4"):
        with pytest.raises(ValueError, match="grader_rate"):
            ppo.Settings(grader_rate=bad)
        with pytest.raises(ValueError, match="grader_rate"):
            ppo.optimizers(Table(), 3e-5, grader_rate=bad)

    default_settings = ppo.Settings(rate=3e-5)
    assert default_settings.grader_rate is None
    default_opt = ppo.optimizers(Table(), default_settings.rate, grader_rate=default_settings.grader_rate)
    assert default_opt.picker.param_groups[0]["lr"] == 3e-5
    assert default_opt.grader.param_groups[0]["lr"] == 3e-5

    split_settings = ppo.Settings(rate=3e-5, grader_rate=3e-4, epochs=1, batches=1, largest_step=1e9, furthest=None)
    assert split_settings.grader_rate == 3e-4
    collected = four(torch.full((4,), 0.5).log(), [-1.0, -1.0, -1.0, -1.0])
    net = Table()
    opt = ppo.optimizers(net, split_settings.rate, grader_rate=split_settings.grader_rate)
    assert opt.picker.param_groups[0]["lr"] == 3e-5
    assert opt.grader.param_groups[0]["lr"] == 3e-4
    ppo.update(net, opt, collected, split_settings, torch.Generator().manual_seed(1))
    assert net.logits[0].tolist() == pytest.approx([-3e-5, 3e-5], rel=1e-5)
    assert net.a.tolist() == pytest.approx([-3e-5] * 4, rel=1e-5)
    assert net.b.tolist() == pytest.approx([-3e-4] * 4, rel=1e-5)

    ppo.pin()
    torch.manual_seed(17)
    net1 = Net(schema, width=16, layers=1, heads=2)
    net2 = copy.deepcopy(net1)
    r1 = ppo.train(net1, mixed(schema), updates=2, seed=17, settings=ppo.Settings(rate=3e-5, grader_rate=3e-4))
    r2 = ppo.train(net2, mixed(schema), updates=2, seed=17, settings=ppo.Settings(rate=3e-5))
    assert r1 == r2
    assert any(not torch.equal(a, b) for a, b in zip(net1.grader(), net2.grader(), strict=True))

    from learn import check2

    seen_lrs = []
    orig_optimizers = ppo.optimizers

    def spy_optimizers(n, r, *, grader_rate=None):
        seen_lrs.append((r, grader_rate))
        return orig_optimizers(n, r, grader_rate=grader_rate)

    batch_1 = ppo.Collector([probes.Choice(schema)], 5).collect(net1, 2, 1.0)
    paired = check2.PairedBatch(
        batch_1.seen,
        batch_1.hidden,
        batch_1.picks,
        batch_1.logs,
        batch_1.rewards.flatten(),
        torch.ones_like(batch_1.logs),
        torch.zeros_like(batch_1.logs),
        torch.ones_like(batch_1.logs),
        1,
        1,
        0,
        0,
        (2,),
        0.0,
        0.0,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ppo, "optimizers", spy_optimizers)
        check2._trial(net1, paired, ppo.Settings(rate=3e-5, grader_rate=3e-4, epochs=1, batches=1), 0)
    assert seen_lrs == [(3e-5, 3e-4)]


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, "3"])
def test_invalid_critic_warmup_updates(bad):
    with pytest.raises(ValueError, match="critic_warmup_updates"):
        ppo.Settings(critic_warmup_updates=bad)


def test_weighted_moved_and_sample_weights_validation():
    from types import SimpleNamespace

    # Row-wise falls: row 0 has p=1/4 vs old 1/2 (fall=ln 2); rows 1..3 have p=1/2 vs old 1/2 (fall=0).
    net = Table()
    with torch.no_grad():
        net.logits[0, 0] = -math.log(3)
    base = four(torch.full((4,), 0.5).log(), [1.0, 1.0, 1.0, 1.0])
    weights = torch.tensor([1.0, 0.25, 0.25, 0.25])  # total_w = 1.75
    weighted = SimpleNamespace(**vars(base), sample_weights=weights)
    expected_moved = math.log(2) / 1.75
    assert ppo.moved(net, weighted) == pytest.approx(expected_moved, rel=1e-6)
    assert ppo.moved(net, weighted, chunk=2) == pytest.approx(expected_moved, rel=1e-6)
    assert ppo.within(net, weighted, expected_moved + 1e-4)
    assert not ppo.within(net, weighted, expected_moved - 1e-4)

    # NaN and +/-inf falls propagate through weighted moved().
    nan_net = copy.deepcopy(net)
    with torch.no_grad():
        nan_net.logits[2, 0] = float("nan")
    assert math.isnan(ppo.moved(nan_net, weighted))
    assert not ppo.within(nan_net, weighted, 1e9)
    for sign in (1.0, -1.0):
        inf_batch = SimpleNamespace(**vars(four(torch.full((4,), sign * math.inf), [1.0] * 4)), sample_weights=weights)
        assert ppo.moved(Table(), inf_batch) == sign * math.inf
        assert not ppo.within(Table(), inf_batch, 1e9)

    # Strict sample_weights validation before any step.
    for bad in (
        torch.tensor([1.0, 0.0, 1.0, 1.0]),
        torch.tensor([1.0, -0.5, 1.0, 1.0]),
        torch.tensor([1.0, float("nan"), 1.0, 1.0]),
        torch.tensor([1.0, float("inf"), 1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.ones(2, 2),
        torch.tensor([True, True, True, True]),
        torch.tensor([1, 1, 1, 1]),
        [1.0, 1.0, 1.0, 1.0],
    ):
        bad_batch = SimpleNamespace(**vars(base), sample_weights=bad)
        with pytest.raises(ValueError, match="sample_weights"):
            ppo.moved(net, bad_batch)
        with pytest.raises(ValueError, match="sample_weights"):
            ppo.update(
                net, both(net, torch.optim.SGD, lr=0.0), bad_batch, ppo.Settings(epochs=1, batches=1), torch.Generator()
            )


def test_weighted_ppo_by_hand_and_micro_chunk_equivalence(schema):
    from types import SimpleNamespace

    # 1. Flat Table: exact hand-worked weighted losses and gradients with weights [1.0, 0.25, 0.5, 0.25] (sum = 2.0).
    w = torch.tensor([1.0, 0.25, 0.5, 0.25])
    net = Table()
    base = four((0.5 / RATIOS).log(), [1.0, 1.0, -1.0, -1.0])
    weighted = SimpleNamespace(**vars(base), sample_weights=w)
    # Unclipped/clipped min(ratio*adv, clipped*adv): [1.2, 0.6, -0.8, -1.4].
    # Weighted mean = -(1.0*1.2 + 0.25*0.6 + 0.5*(-0.8) + 0.25*(-1.4)) / 2.0 = -(1.2 + 0.15 - 0.4 - 0.35) / 2 = -0.3.
    rep_full = one_step(net, weighted, micro_chunk=None)
    assert rep_full["picking"] == pytest.approx(-0.3, abs=1e-6)
    assert rep_full["expecting"] == pytest.approx(1.0, abs=1e-6)
    assert rep_full["grading"] == pytest.approx(1.0, abs=1e-6)
    assert rep_full["entropy"] == pytest.approx(math.log(2), abs=1e-6)
    # Gradients on active rows: row 1 (w=0.25/2, ratio=0.6, adv=+1 -> -0.6*0.5*0.125=-0.0375),
    # row 3 (w=0.25/2, ratio=1.4, adv=-1 -> +1.4*0.5*0.125=+0.0875).
    assert net.logits.grad[:, 0].tolist() == pytest.approx([0.0, -0.0375, 0.0, 0.0875], abs=1e-6)
    assert net.a.grad.tolist() == pytest.approx([-0.5, -0.125, 0.25, 0.125], abs=1e-6)
    assert net.b.grad.tolist() == pytest.approx([-1.0, -0.25, 0.5, 0.25], abs=1e-6)

    # Exact micro_chunk=2 equivalence on Table!
    net_mc = Table()
    rep_mc = one_step(net_mc, weighted, micro_chunk=2)
    for k in ("picking", "expecting", "grading", "entropy", "whole"):
        assert rep_mc[k] == pytest.approx(rep_full[k], abs=1e-6)
    torch.testing.assert_close(net_mc.logits.grad, net.logits.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(net_mc.a.grad, net.a.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(net_mc.b.grad, net.b.grad, atol=1e-6, rtol=1e-6)

    # 2. Real two_stage=True Net with separate_va_clip, entropy_pk_detached:
    #    exact 1-step gradient equivalence (SGD lr=0) AND multi-step Adam equivalence across micro_chunk=None vs 3.
    ppo.pin()
    torch.manual_seed(41)
    ts_net = Net(schema, width=16, layers=1, heads=2, two_stage=True)
    collected = ppo.Collector(mixed(schema), 13).collect(ts_net, 3, 1.0)
    n = len(collected.picks)
    sample_w = torch.tensor([1.0 if i % 3 == 0 else 1.0 / 3.0 for i in range(n)], dtype=torch.float32)
    w_batch = SimpleNamespace(**vars(collected), sample_weights=sample_w)
    adv = torch.linspace(-1.5, 1.5, n)
    ta = torch.linspace(-0.5, 0.8, n)
    tb = torch.linspace(-0.6, 0.9, n)

    def one_ts_grad(micro_chunk):
        m = copy.deepcopy(ts_net)
        opt = both(m, torch.optim.SGD, lr=0.0)
        st = ppo.Settings(
            entropy_weight=0.001,
            epochs=1,
            batches=1,
            largest_step=1e9,
            furthest=None,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=micro_chunk,
        )
        rep = ppo.update_targets(m, opt, w_batch, st, torch.Generator().manual_seed(77), adv, ta, tb, diagnostics=True)
        return m, rep

    g_full, rg_full = one_ts_grad(None)
    g_chunk, rg_chunk = one_ts_grad(3)
    for k in ("picking", "expecting", "grading", "entropy", "whole", "h_kind", "h_within"):
        assert rg_chunk[k] == pytest.approx(rg_full[k], abs=1e-6)
    for p1, p2 in zip(g_full.parameters(), g_chunk.parameters(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    def run_ts(micro_chunk):
        m = copy.deepcopy(ts_net)
        opt = ppo.optimizers(m, 1e-4, grader_rate=3e-4)
        st = ppo.Settings(
            rate=1e-4,
            grader_rate=3e-4,
            entropy_weight=0.001,
            epochs=2,
            batches=2,
            grader_epochs=2,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=micro_chunk,
        )
        rep = ppo.update_targets(m, opt, w_batch, st, torch.Generator().manual_seed(77), adv, ta, tb, diagnostics=True)
        return m, rep

    m_full, r_full = run_ts(None)
    m_chunk, r_chunk = run_ts(3)
    for k in ("picking", "expecting", "grading", "entropy", "whole", "h_kind", "h_within", "accepted_moved"):
        assert r_chunk[k] == pytest.approx(r_full[k], abs=1e-5)
    for p1, p2 in zip(m_full.parameters(), m_chunk.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-4, rtol=1e-3)
    # Non-uniform weights genuinely differ from unweighted update.
    m_unw = copy.deepcopy(ts_net)
    ppo.update_targets(
        m_unw,
        ppo.optimizers(m_unw, 1e-4, grader_rate=3e-4),
        collected,
        ppo.Settings(
            rate=1e-4,
            grader_rate=3e-4,
            entropy_weight=0.001,
            epochs=2,
            batches=2,
            grader_epochs=2,
            separate_va_clip=True,
            entropy_pk_detached=True,
        ),
        torch.Generator().manual_seed(77),
        adv,
        ta,
        tb,
        diagnostics=True,
    )
    assert any(not torch.allclose(a, b) for a, b in zip(m_full.parameters(), m_unw.parameters(), strict=True))


def test_grader_only_warmup_preserves_picker_and_trains_grader(schema):
    from learn import check2

    ppo.pin()
    torch.manual_seed(101)
    base = Net(schema, width=16, layers=1, heads=2, two_stage=True)
    collected = ppo.Collector(mixed(schema), 19).collect(base, 4, 1.0)
    n = len(collected.picks)
    sample_w = torch.tensor([1.0 if i % 4 == 0 else 0.25 for i in range(n)], dtype=torch.float32)
    paired = check2.PairedBatch(
        collected.seen,
        collected.hidden,
        collected.picks,
        collected.logs,
        collected.rewards.flatten(),
        torch.linspace(-1.0, 1.0, n),
        torch.linspace(-0.4, 0.4, n),
        torch.linspace(-0.5, 0.7, n),
        1,
        0,
        0,
        0,
        (n,),
        None,
        None,
        sample_weights=sample_w,
    )
    settings = ppo.Settings(
        rate=1e-4,
        grader_rate=3e-4,
        entropy_weight=0.001,
        epochs=2,
        batches=2,
        grader_epochs=3,
        critic_warmup_updates=3,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=4,
    )

    net = copy.deepcopy(base)
    opt = ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate)
    picker_before = [p.detach().clone() for p in net.picker()]
    grader_before = [p.detach().clone() for p in net.grader()]
    draws_warmup = torch.Generator().manual_seed(55)
    draws_ref = torch.Generator().manual_seed(55)

    report = check2.update_paired(net, opt, paired, settings, draws_warmup, grader_only=True)
    assert report["warmup"] is True
    assert report["steps"] == 0 and report["share"] == 1.0
    assert report["total_picker_steps"] == 0
    assert report["total_grader_steps"] == 2 * (2 + 3) == 10
    assert 0 <= report["clip_grader_steps"] <= 10
    assert report["accepted_moved"] == 0.0
    assert report["shortened"] is False and report["rolled_back"] is False
    assert all(math.isfinite(v) for v in report.values())

    # Picker weights, grads, and optimizer state are 100% untouched bit-for-bit!
    for p_now, p_was in zip(net.picker(), picker_before, strict=True):
        assert torch.equal(p_now.view(torch.uint8), p_was.view(torch.uint8))
        assert p_now.grad is None
    assert held(opt.picker) == {}

    # Grader weights & optimizer took all 10 steps and moved!
    assert any(not torch.equal(a, b) for a, b in zip(net.grader(), grader_before, strict=True))
    assert all(opt.grader.state[p]["step"].item() == 10.0 for p in net.grader())

    # draws advanced deterministically (same number of randperm calls as normal settings.epochs passes).
    for _ in range(settings.epochs):
        torch.randperm(n, generator=draws_ref)
    assert torch.equal(draws_warmup.get_state(), draws_ref.get_state())

    # Micro-chunk equivalence under grader_only=True with sample_weights!
    net_full = copy.deepcopy(base)
    opt_full = ppo.optimizers(net_full, settings.rate, grader_rate=settings.grader_rate)
    rep_full = check2.update_paired(
        net_full,
        opt_full,
        paired,
        dataclasses.replace(settings, micro_chunk=None),
        torch.Generator().manual_seed(55),
        grader_only=True,
    )
    assert rep_full["grading"] == pytest.approx(report["grading"], abs=1e-5)
    for p1, p2 in zip(net.grader(), net_full.grader(), strict=True):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    # Rejects non-bool grader_only and non-finite targets BEFORE any grader step.
    with pytest.raises(ValueError, match="grader_only"):
        ppo.update_targets(
            net,
            opt,
            paired,
            settings,
            torch.Generator(),
            paired.advantage,
            paired.target_a,
            paired.target_b,
            grader_only=1,
        )
    before_bad = [p.detach().clone() for p in net.grader()]
    bad_tb = paired.target_b.clone()
    bad_tb[0] = float("nan")
    with pytest.raises(FloatingPointError, match="estimate B target"):
        ppo.update_targets(
            net, opt, paired, settings, torch.Generator(), paired.advantage, paired.target_a, bad_tb, grader_only=True
        )
    assert all(torch.equal(a, b) for a, b in zip(net.grader(), before_bad, strict=True))

    # Joint update with grader_epochs counts both joint and extra grader steps identically to warmup.
    net_joint = copy.deepcopy(base)
    opt_joint = ppo.optimizers(net_joint, settings.rate, grader_rate=settings.grader_rate)
    rep_joint = check2.update_paired(
        net_joint, opt_joint, paired, settings, torch.Generator().manual_seed(55), grader_only=False
    )
    assert rep_joint["total_grader_steps"] == 2 * (2 + 3) == 10
    assert 0 <= rep_joint["clip_grader_steps"] <= 10

    # Non-tensor sample_weights raises ValueError (not AttributeError) in check2.update_paired.
    bad_paired = dataclasses.replace(paired, sample_weights=[1.0] * n)
    with pytest.raises(ValueError, match="sample_weights"):
        check2.update_paired(net_joint, opt_joint, bad_paired, settings, torch.Generator().manual_seed(55))


def test_train_honors_critic_warmup_updates(schema):
    ppo.pin()
    torch.manual_seed(7)
    base = Net(schema, width=16, layers=1, heads=2)
    picker_init = [p.detach().clone() for p in base.picker()]
    grader_init = [p.detach().clone() for p in base.grader()]
    warmup_settings = ppo.Settings(steps=4, epochs=1, batches=1, grader_epochs=1, critic_warmup_updates=2)

    net_warm = copy.deepcopy(base)
    ppo.train(net_warm, [probes.Unseen(schema)], updates=2, settings=warmup_settings, seed=0)
    for now, was in zip(net_warm.picker(), picker_init, strict=True):
        assert torch.equal(now.view(torch.uint8), was.view(torch.uint8))
    assert any(not torch.equal(a, b) for a, b in zip(net_warm.grader(), grader_init, strict=True))

    net_post = copy.deepcopy(base)
    ppo.train(net_post, [probes.Unseen(schema)], updates=3, settings=warmup_settings, seed=0)
    assert any(not torch.equal(a, b) for a, b in zip(net_post.picker(), picker_init, strict=True))


def test_critic_weights_validation_and_to_device(schema):
    from types import SimpleNamespace

    from learn import check2

    base = four(torch.full((4,), 0.5).log(), [1.0, 1.0, 1.0, 1.0])
    net = Table()

    # PairedBatch.to() preserves None, moves tensors (including to meta device), and leaves non-tensors for validation.
    collected_real = ppo.Collector(mixed(schema), 5).collect(Net(schema, width=16, layers=1, heads=2), 2, 1.0)
    n = len(collected_real.picks)
    cw_real = torch.full((n,), 0.5, dtype=torch.float32)
    paired_none = check2.PairedBatch(
        collected_real.seen,
        collected_real.hidden,
        collected_real.picks,
        collected_real.logs,
        collected_real.rewards.flatten(),
        torch.ones(n),
        torch.zeros(n),
        torch.ones(n),
        1,
        0,
        0,
        0,
        (n,),
        None,
        None,
    )
    assert paired_none.critic_weights is None
    assert paired_none.to(torch.device("meta")).critic_weights is None
    paired = dataclasses.replace(paired_none, critic_weights=cw_real)
    assert torch.equal(paired.to(torch.device("cpu")).critic_weights, cw_real)
    assert paired.to(torch.device("meta")).critic_weights.device.type == "meta"
    bad_paired_to = dataclasses.replace(paired_none, critic_weights=[1.0] * n)
    assert bad_paired_to.to(torch.device("meta")).critic_weights == [1.0] * n

    # Strict critic_weights validation before any step in update, update_targets (joint & grader_only), update_paired.
    bad_values = (
        torch.tensor([1.0, 0.0, 1.0, 1.0]),
        torch.tensor([1.0, -0.5, 1.0, 1.0]),
        torch.tensor([1.0, float("nan"), 1.0, 1.0]),
        torch.tensor([1.0, float("inf"), 1.0, 1.0]),
        torch.tensor([1.0, -float("inf"), 1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.ones(2, 2),
        torch.tensor([True, True, True, True]),
        torch.tensor([1, 1, 1, 1]),
        [1.0, 1.0, 1.0, 1.0],
    )
    for bad in bad_values:
        bad_batch = SimpleNamespace(**vars(base), critic_weights=bad)
        for grader_only in (False, True):
            with pytest.raises(ValueError, match="critic_weights"):
                ppo.update(
                    net,
                    both(net, torch.optim.SGD, lr=0.0),
                    bad_batch,
                    ppo.Settings(epochs=1, batches=1),
                    torch.Generator(),
                    grader_only=grader_only,
                )
    bad_paired = dataclasses.replace(paired, critic_weights=[1.0] * n)
    net_real = Net(schema, width=16, layers=1, heads=2)
    with pytest.raises(ValueError, match="critic_weights"):
        check2.update_paired(
            net_real,
            ppo.optimizers(net_real, 1e-4),
            bad_paired,
            ppo.Settings(epochs=1, batches=1),
            torch.Generator().manual_seed(0),
        )


def test_critic_weights_decouples_actor_moved_and_micro_chunks(schema):
    from types import SimpleNamespace

    # 1. Flat Table by hand: sample_weights=None, critic_weights=[1.0, 0.25, 0.5, 0.25] (sum=2.0).
    cw = torch.tensor([1.0, 0.25, 0.5, 0.25])
    base = four((0.5 / RATIOS).log(), [1.0, 1.0, -1.0, -1.0])
    critic_only = SimpleNamespace(**vars(base), critic_weights=cw)

    # moved() MUST ignore critic_weights completely when sample_weights is None.
    moved_net = Table()
    with torch.no_grad():
        moved_net.logits[0, 0] = -math.log(3)
    skewed_cw = SimpleNamespace(
        **vars(four(torch.full((4,), 0.5).log(), [1.0] * 4)),
        critic_weights=torch.tensor([100.0, 0.01, 0.01, 0.01]),
    )
    assert ppo.moved(moved_net, skewed_cw) == pytest.approx(math.log(2) / 4.0, rel=1e-6)
    assert ppo.moved(moved_net, skewed_cw, chunk=2) == pytest.approx(math.log(2) / 4.0, rel=1e-6)

    net_unw = Table()
    rep_unw = one_step(net_unw, base, micro_chunk=None)
    net_cw = Table()
    rep_cw = one_step(net_cw, critic_only, micro_chunk=None)
    # Actor losses & gradients match unweighted bit-for-bit; grader matches critic_weights!
    for k in ("picking", "expecting", "entropy", "whole"):
        assert rep_cw[k] == pytest.approx(rep_unw[k], abs=1e-6)
    torch.testing.assert_close(net_cw.logits.grad, net_unw.logits.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(net_cw.a.grad, net_unw.a.grad, atol=1e-6, rtol=1e-6)
    assert net_cw.b.grad.tolist() == pytest.approx([-1.0, -0.25, 0.5, 0.25], abs=1e-6)
    assert not torch.allclose(net_cw.b.grad, net_unw.b.grad)

    # Mixed micro-chunk equivalence on Table (scale_actor=True, scale_critic=False).
    for mc in (2, 3):
        net_mc = Table()
        rep_mc = one_step(net_mc, critic_only, micro_chunk=mc)
        for k in ("picking", "expecting", "grading", "entropy", "whole"):
            assert rep_mc[k] == pytest.approx(rep_cw[k], abs=1e-6)
        torch.testing.assert_close(net_mc.logits.grad, net_cw.logits.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(net_mc.a.grad, net_cw.a.grad, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(net_mc.b.grad, net_cw.b.grad, atol=1e-6, rtol=1e-6)

    # 2. Real two_stage=True Net with separate_va_clip, entropy_pk_detached across micro_chunk=None, 3, 7.
    ppo.pin()
    torch.manual_seed(61)
    ts_net = Net(schema, width=16, layers=1, heads=2, two_stage=True)
    collected = ppo.Collector(mixed(schema), 29).collect(ts_net, 4, 1.0)
    n = len(collected.picks)
    assert n > 7
    cw_ts = torch.tensor([1.0 if i % 4 == 0 else 0.2 for i in range(n)], dtype=torch.float32)
    sw_ts = torch.tensor([0.5 if i % 2 == 0 else 1.5 for i in range(n)], dtype=torch.float32)
    cw_batch = SimpleNamespace(**vars(collected), critic_weights=cw_ts)
    sw_only_batch = SimpleNamespace(**vars(collected), sample_weights=cw_ts)
    both_batch = SimpleNamespace(**vars(collected), sample_weights=sw_ts, critic_weights=cw_ts)
    adv = torch.linspace(-1.5, 1.5, n)
    ta = torch.linspace(-0.5, 0.8, n)
    tb = torch.linspace(-0.6, 0.9, n)

    def one_grad(batch, micro_chunk):
        m = copy.deepcopy(ts_net)
        opt = both(m, torch.optim.SGD, lr=0.0)
        st = ppo.Settings(
            entropy_weight=0.01,
            epochs=1,
            batches=1,
            largest_step=1e9,
            furthest=None,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=micro_chunk,
        )
        rep = ppo.update_targets(m, opt, batch, st, torch.Generator().manual_seed(77), adv, ta, tb, diagnostics=True)
        return m, rep

    g_unw, r_unw = one_grad(collected, None)
    g_sw_cw, r_sw_cw = one_grad(sw_only_batch, None)
    g_cw_full, r_cw_full = one_grad(cw_batch, None)

    # Picker grads match unweighted; grader grads match sample_weights=cw_ts!
    for p1, p2 in zip(g_cw_full.picker(), g_unw.picker(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)
    for p1, p2 in zip(g_cw_full.grader(), g_sw_cw.grader(), strict=True):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)
    assert any(
        not torch.allclose(p1.grad, p2.grad)
        for p1, p2 in zip(g_cw_full.grader(), g_unw.grader(), strict=True)
        if p1.grad is not None
    )
    assert r_cw_full["grading"] == pytest.approx(r_sw_cw["grading"], abs=1e-6)
    for k in ("picking", "expecting", "entropy", "whole", "h_kind", "h_within"):
        assert r_cw_full[k] == pytest.approx(r_unw[k], abs=1e-6)

    # Exact chunk-invariance across micro_chunk=None vs 3 vs 7 for critic-only AND dual weights!
    for mc in (3, 7):
        g_mc, r_mc = one_grad(cw_batch, mc)
        for k in ("picking", "expecting", "grading", "entropy", "whole", "h_kind", "h_within"):
            assert r_mc[k] == pytest.approx(r_cw_full[k], abs=1e-6)
        for p1, p2 in zip(g_cw_full.parameters(), g_mc.parameters(), strict=True):
            if p1.grad is not None or p2.grad is not None:
                torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    g_both_full, r_both_full = one_grad(both_batch, None)
    for mc in (3, 7):
        g_both_mc, r_both_mc = one_grad(both_batch, mc)
        for k in ("picking", "expecting", "grading", "entropy", "whole", "h_kind", "h_within"):
            assert r_both_mc[k] == pytest.approx(r_both_full[k], abs=1e-6)
        for p1, p2 in zip(g_both_full.parameters(), g_both_mc.parameters(), strict=True):
            if p1.grad is not None or p2.grad is not None:
                torch.testing.assert_close(p1.grad, p2.grad, atol=1e-6, rtol=1e-5)

    # Multi-step Adam equivalence across micro_chunk=None vs 3 vs 7, plus unweighted moved() invariance.
    def run_adam(batch, micro_chunk):
        m = copy.deepcopy(ts_net)
        opt = ppo.optimizers(m, 1e-4, grader_rate=3e-4)
        st = ppo.Settings(
            rate=1e-4,
            grader_rate=3e-4,
            entropy_weight=0.01,
            epochs=2,
            batches=2,
            grader_epochs=2,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=micro_chunk,
        )
        rep = ppo.update_targets(m, opt, batch, st, torch.Generator().manual_seed(77), adv, ta, tb, diagnostics=True)
        return m, rep

    m_full, rep_full = run_adam(cw_batch, None)
    assert rep_full["accepted_moved"] == pytest.approx(ppo.moved(m_full, collected), abs=1e-7)
    for mc in (3, 7):
        m_mc, rep_mc = run_adam(cw_batch, mc)
        for k in ("picking", "expecting", "grading", "entropy", "whole", "h_kind", "h_within", "accepted_moved"):
            assert rep_mc[k] == pytest.approx(rep_full[k], abs=1e-5)
        for p1, p2 in zip(m_full.parameters(), m_mc.parameters(), strict=True):
            torch.testing.assert_close(p1, p2, atol=1e-4, rtol=1e-3)


def test_critic_weights_fallback_warmup_and_grade_extra(schema):
    import inspect

    from learn import check2

    # _grade_extra keeps its exact 6-arg signature for test_teeth monkeypatch compatibility.
    assert list(inspect.signature(ppo._grade_extra).parameters) == [
        "net",
        "optimizer",
        "collected",
        "target_b",
        "settings",
        "batches",
    ]

    ppo.pin()
    torch.manual_seed(131)
    base = Net(schema, width=16, layers=1, heads=2, two_stage=True)
    collected = ppo.Collector(mixed(schema), 37).collect(base, 4, 1.0)
    n = len(collected.picks)
    cw = torch.tensor([1.0 if i % 4 == 0 else 0.25 for i in range(n)], dtype=torch.float32)

    def make_paired(*, sample_weights=None, critic_weights=None):
        return check2.PairedBatch(
            collected.seen,
            collected.hidden,
            collected.picks,
            collected.logs,
            collected.rewards.flatten(),
            torch.linspace(-1.0, 1.0, n),
            torch.linspace(-0.4, 0.4, n),
            torch.linspace(-0.5, 0.7, n),
            1,
            0,
            0,
            0,
            (n,),
            None,
            None,
            sample_weights=sample_weights,
            critic_weights=critic_weights,
        )

    settings = ppo.Settings(
        rate=1e-4,
        grader_rate=3e-4,
        entropy_weight=0.01,
        epochs=4,
        batches=4,
        grader_epochs=2,
        critic_warmup_updates=3,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=3,
    )

    # 1. Warmup (grader_only=True) with sample_weights=None, critic_weights=cw:
    #    exact total_grader_steps = (4 + 2) * 4 = 24, picker untouched, chunk-invariant across None / 3 / 7!
    paired_cw = make_paired(sample_weights=None, critic_weights=cw)
    paired_unw = make_paired(sample_weights=None, critic_weights=None)
    paired_sw_fallback = make_paired(sample_weights=cw, critic_weights=None)
    paired_both_same = make_paired(sample_weights=cw, critic_weights=cw)

    net_w3 = copy.deepcopy(base)
    opt_w3 = ppo.optimizers(net_w3, settings.rate, grader_rate=settings.grader_rate)
    picker_before = [p.detach().clone() for p in net_w3.picker()]
    rep_w3 = check2.update_paired(
        net_w3, opt_w3, paired_cw, settings, torch.Generator().manual_seed(91), grader_only=True
    )
    assert rep_w3["warmup"] is True
    assert rep_w3["total_picker_steps"] == 0
    assert rep_w3["total_grader_steps"] == (4 + 2) * 4 == 24
    for p_now, p_was in zip(net_w3.picker(), picker_before, strict=True):
        assert torch.equal(p_now.view(torch.uint8), p_was.view(torch.uint8))
    assert held(opt_w3.picker) == {}
    assert all(opt_w3.grader.state[p]["step"].item() == 24.0 for p in net_w3.grader())

    for mc in (None, 7):
        net_mc = copy.deepcopy(base)
        rep_mc = check2.update_paired(
            net_mc,
            ppo.optimizers(net_mc, settings.rate, grader_rate=settings.grader_rate),
            paired_cw,
            dataclasses.replace(settings, micro_chunk=mc),
            torch.Generator().manual_seed(91),
            grader_only=True,
        )
        assert rep_mc["total_grader_steps"] == 24
        assert rep_mc["grading"] == pytest.approx(rep_w3["grading"], abs=1e-5)
        for p1, p2 in zip(net_w3.grader(), net_mc.grader(), strict=True):
            torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

    # Warmup with critic_weights=cw differs from unweighted warmup!
    net_w_unw = copy.deepcopy(base)
    check2.update_paired(
        net_w_unw,
        ppo.optimizers(net_w_unw, settings.rate, grader_rate=settings.grader_rate),
        paired_unw,
        settings,
        torch.Generator().manual_seed(91),
        grader_only=True,
    )
    assert any(not torch.allclose(a, b) for a, b in zip(net_w3.grader(), net_w_unw.grader(), strict=True))

    # 2. Fallback: sample_weights=cw, critic_weights=None matches sample_weights=cw, critic_weights=cw bit-for-bit!
    for grader_only in (True, False):
        net_fb = copy.deepcopy(base)
        net_ex = copy.deepcopy(base)
        rep_fb = check2.update_paired(
            net_fb,
            ppo.optimizers(net_fb, settings.rate, grader_rate=settings.grader_rate),
            paired_sw_fallback,
            settings,
            torch.Generator().manual_seed(91),
            grader_only=grader_only,
        )
        rep_ex = check2.update_paired(
            net_ex,
            ppo.optimizers(net_ex, settings.rate, grader_rate=settings.grader_rate),
            paired_both_same,
            settings,
            torch.Generator().manual_seed(91),
            grader_only=grader_only,
        )
        assert rep_fb == rep_ex
        for p1, p2 in zip(net_fb.parameters(), net_ex.parameters(), strict=True):
            assert torch.equal(p1, p2)

    # 3. Joint update (grader_only=False) reports total_grader_steps == 24 and _grade_extra uses critic_weights!
    net_joint_cw = copy.deepcopy(base)
    rep_joint_cw = check2.update_paired(
        net_joint_cw,
        ppo.optimizers(net_joint_cw, settings.rate, grader_rate=settings.grader_rate),
        paired_cw,
        settings,
        torch.Generator().manual_seed(91),
        grader_only=False,
    )
    assert rep_joint_cw["total_grader_steps"] == (4 + 2) * 4 == 24

    # Direct _grade_extra call uses critic_weights (differs from unweighted, matches sample_weights fallback).
    net_ex_cw = copy.deepcopy(base)
    net_ex_unw = copy.deepcopy(base)
    net_ex_fb = copy.deepcopy(base)
    for m, batch in ((net_ex_cw, paired_cw), (net_ex_unw, paired_unw), (net_ex_fb, paired_sw_fallback)):
        g = torch.Generator().manual_seed(7)
        steps, _ = ppo._grade_extra(
            m,
            ppo.optimizers(m, settings.rate, grader_rate=settings.grader_rate).grader,
            batch,
            batch.target_b,
            settings,
            lambda g=g: torch.randperm(n, generator=g).tensor_split(settings.batches),
        )
        assert steps == settings.grader_epochs * settings.batches == 8
    for p1, p2 in zip(net_ex_cw.grader(), net_ex_fb.grader(), strict=True):
        assert torch.equal(p1, p2)
    assert any(not torch.allclose(a, b) for a, b in zip(net_ex_cw.grader(), net_ex_unw.grader(), strict=True))


def test_decouple_clip_validation_independent_groups_and_diagnostics():
    from ftlenv import visible
    from test_fullgame import synthetic_bundle

    from learn import check2, encode, model
    from tests.test_visible import ship, situated

    # 1. Settings validation and model-method requirement.
    for bad in (1, 0, "yes", None):
        with pytest.raises(ValueError, match="decouple_clip must be a bool"):
            ppo.Settings(decouple_clip=bad)
    base_tab = four(torch.full((4,), 0.5).log(), [1.0, 1.0, 1.0, 1.0])
    tab = Table()
    with pytest.raises(ValueError, match="param_groups\\(\\) and grader_groups\\(\\)"):
        ppo.update(
            tab,
            both(tab, torch.optim.SGD, lr=0.0),
            base_tab,
            ppo.Settings(epochs=1, batches=1, decouple_clip=True),
            torch.Generator(),
        )

    # 2. Direct _clip_step independence on a split-critic v14 Net:
    #    huge backbone grad MUST NOT shrink small policy_head or v_a_head grads,
    #    and huge combat_grader grad MUST NOT shrink small macro_grader grad!
    ppo.pin()
    torch.manual_seed(1402)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()

    largest = 0.5

    def seed_synthetic_grads(model_net):
        g_bb, g_pol, g_va, _ = model_net.param_groups()
        g_c, g_m = model_net.grader_groups()
        for p in model_net.parameters():
            p.grad = torch.zeros_like(p)
        g_bb[0].grad.view(-1)[0] = 5.0  # 10x largest
        g_pol[0].grad.view(-1)[0] = 0.2  # < largest (should stay untouched under decouple_clip!)
        g_va[0].grad.view(-1)[0] = 0.15  # < largest
        g_c[0].grad.view(-1)[0] = 4.0  # 8x largest
        g_m[0].grad.view(-1)[0] = 0.25  # < largest (should stay untouched under decouple_clip!)

    net_dec = copy.deepcopy(net)
    seed_synthetic_grads(net_dec)
    norms_dec = ppo._clip_step(
        net_dec,
        ppo.Settings(largest_step=largest, separate_va_clip=True, decouple_clip=True),
        picking=True,
        diagnostics=True,
    )
    assert norms_dec["backbone"] == pytest.approx(5.0, abs=1e-5)
    assert norms_dec["policy_head"] == pytest.approx(0.2, abs=1e-5)
    assert norms_dec["v_a_head"] == pytest.approx(0.15, abs=1e-5)
    assert norms_dec["combat_grader"] == pytest.approx(4.0, abs=1e-5)
    assert norms_dec["macro_grader"] == pytest.approx(0.25, abs=1e-5)
    bb_d, pol_d, va_d, _ = net_dec.param_groups()
    c_d, m_d = net_dec.grader_groups()
    assert float(bb_d[0].grad.view(-1)[0]) == pytest.approx(0.5, abs=1e-5)
    assert float(pol_d[0].grad.view(-1)[0]) == pytest.approx(0.2, abs=1e-5)  # 0 starvation!
    assert float(va_d[0].grad.view(-1)[0]) == pytest.approx(0.15, abs=1e-5)
    assert float(c_d[0].grad.view(-1)[0]) == pytest.approx(0.5, abs=1e-5)
    assert float(m_d[0].grad.view(-1)[0]) == pytest.approx(0.25, abs=1e-5)  # 0 starvation!

    # Contrast with decouple_clip=False (separate_va_clip=True): policy_head and macro_grader are starved!
    net_old = copy.deepcopy(net)
    seed_synthetic_grads(net_old)
    ppo._clip_step(
        net_old,
        ppo.Settings(largest_step=largest, separate_va_clip=True, decouple_clip=False),
        picking=True,
        diagnostics=True,
    )
    _, pol_o, _, _ = net_old.param_groups()
    _, m_o = net_old.grader_groups()
    assert float(pol_o[0].grad.view(-1)[0]) < 0.025
    assert float(m_o[0].grad.view(-1)[0]) < 0.04

    # Non-finite gradient in macro_grader raises FloatingPointError.
    net_nan = copy.deepcopy(net)
    seed_synthetic_grads(net_nan)
    net_nan.grader_groups()[1][0].grad.view(-1)[0] = float("nan")
    with pytest.raises(FloatingPointError, match="macro estimate B"):
        ppo._clip_step(net_nan, ppo.Settings(largest_step=largest, decouple_clip=True), picking=True, diagnostics=True)

    # 3. End-to-end joint, extra grader epochs, and warmup on mixed combat+macro frames.
    obs_cb = visible.mask(situated(enemy=ship(name="Box")))
    obs_cb["enemy"]["hostile"] = True
    obs_cb["enemy"]["destroyed"] = False
    obs_nc = copy.deepcopy(obs_cb)
    obs_nc["enemy"] = None
    f_cb = dataclasses.replace(
        encode.encode_decision(
            obs_cb,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    f_nc = dataclasses.replace(
        encode.encode_decision(
            obs_nc,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.zeros(27, dtype=np.float32),
    )
    frames = [f_cb, f_nc, f_cb, f_nc]
    seen = model.see(frames, ftl_schema)
    hidden = model.hide(frames, ftl_schema)
    with torch.no_grad():
        scores, _, _ = net(seen, hidden)
    picks = torch.tensor([0, 1, 0, 1])
    logs = scores.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    paired = check2.PairedBatch(
        seen,
        hidden,
        picks,
        logs,
        torch.zeros(4),
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
        torch.tensor([5.0, -5.0, 5.0, -5.0]),
        torch.tensor([50.0, 0.2, 50.0, 0.2]),
        1,
        0,
        0,
        0,
        (4,),
        None,
        None,
    )
    dec_settings = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        epochs=2,
        batches=2,
        grader_epochs=1,
        largest_step=0.5,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )

    # Joint update + extra grader epoch reports all decoupled clip counters & norms!
    net_joint = copy.deepcopy(net)
    rep_j = check2.update_paired(
        net_joint,
        ppo.optimizers(net_joint, dec_settings.rate, grader_rate=dec_settings.grader_rate),
        paired,
        dec_settings,
        torch.Generator().manual_seed(11),
        grader_only=False,
    )
    assert rep_j["total_grader_steps"] == (2 + 1) * 2 == 6
    for key in (
        "clip_backbone_steps",
        "clip_policy_head_steps",
        "clip_combat_grader_steps",
        "clip_macro_grader_steps",
        "grad_norm_combat_grader",
        "grad_norm_macro_grader",
    ):
        assert key in rep_j and math.isfinite(rep_j[key])
    assert rep_j["clip_combined_picker_steps"] == 0

    # Warmup (grader_only=True) also clips combat_grader and macro_grader independently & preserves picker weights!
    net_warm = copy.deepcopy(net)
    picker_before = [p.detach().clone() for p in net_warm.picker()]
    rep_w = check2.update_paired(
        net_warm,
        ppo.optimizers(net_warm, dec_settings.rate, grader_rate=dec_settings.grader_rate),
        paired,
        dec_settings,
        torch.Generator().manual_seed(11),
        grader_only=True,
    )
    assert rep_w["warmup"] is True and rep_w["total_grader_steps"] == 6
    assert "clip_combat_grader_steps" in rep_w and "clip_macro_grader_steps" in rep_w
    assert "grad_norm_combat_grader" in rep_w and "grad_norm_macro_grader" in rep_w
    for p_now, p_was in zip(net_warm.picker(), picker_before, strict=True):
        assert torch.equal(p_now, p_was)

    # Verify _grade_minibatch decoupled clipping directly: huge combat target_b leaves macro_grader unclipped!
    net_gm_dec = copy.deepcopy(net)
    net_gm_old = copy.deepcopy(net)
    with torch.no_grad():
        for m in (net_gm_dec, net_gm_old):
            for h in (m.graded, m.graded_macro):
                h[-1].weight.fill_(0.05)
        pred_b = net_gm_dec.grade(seen, hidden)
    rows = torch.arange(4)
    tb_skew = pred_b.clone()
    tb_skew[0] += 500.0
    tb_skew[2] += 500.0
    tb_skew[1] += 0.05
    tb_skew[3] += 0.05
    opt_dec = torch.optim.SGD(net_gm_dec.grader(), lr=0.0)
    opt_old = torch.optim.SGD(net_gm_old.grader(), lr=0.0)
    _, _, cn, mn = ppo._grade_minibatch(
        net_gm_dec, opt_dec, paired, rows, tb_skew, dataclasses.replace(dec_settings, largest_step=0.5)
    )
    ppo._grade_minibatch(
        net_gm_old,
        opt_old,
        paired,
        rows,
        tb_skew,
        dataclasses.replace(dec_settings, decouple_clip=False, largest_step=0.5),
    )
    assert cn > 0.5 and 0.0 < mn < 0.5
    m_norm_dec = ppo._grad_l2_norm(net_gm_dec.grader_groups()[1])
    m_norm_old = ppo._grad_l2_norm(net_gm_old.grader_groups()[1])
    assert m_norm_dec == pytest.approx(mn, rel=1e-4)
    assert m_norm_old < m_norm_dec * 0.1


def test_macro_grader_rate_validation_param_groups_and_decoupled_update():
    from ftlenv import visible
    from test_fullgame import synthetic_bundle

    from learn import check2, check2_runner, encode, model
    from tests.test_visible import ship, situated

    # 1. Validation rejects non-positive, non-finite, bool, and non-numeric macro_grader_rate.
    for bad in (0, 0.0, -5e-5, math.nan, math.inf, -math.inf, True, False, "5e-5"):
        with pytest.raises(ValueError, match="macro_grader_rate"):
            ppo.Settings(macro_grader_rate=bad)
        with pytest.raises(ValueError, match="macro_grader_rate"):
            ppo.optimizers(Table(), 1e-4, grader_rate=1.5e-4, macro_grader_rate=bad)

    # Default None preserves backward-compatible check2_runner serialization (stripped when None).
    assert ppo.Settings().macro_grader_rate is None
    assert "macro_grader_rate" not in check2_runner._serialized_settings(check2_runner.Check2Config.production())

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    torch.manual_seed(1515)
    plain_net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    net.add_fleet_safe_routing()

    # Non-split net falls back to single param group in make_optimizers, and is rejected by update_targets.
    b9_settings = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        macro_grader_rate=5e-5,
        epochs=2,
        batches=2,
        grader_epochs=1,
        largest_step=0.5,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )
    plain_opt = ppo.make_optimizers(plain_net, b9_settings)
    assert len(plain_opt.grader.param_groups) == 1 and plain_opt.grader.param_groups[0]["lr"] == 1.5e-4
    with pytest.raises(ValueError, match="macro_grader_rate requires a split-critic"):
        ppo.update_targets(
            plain_net,
            plain_opt,
            None,
            b9_settings,
            torch.Generator(),
            torch.zeros(2),
            torch.zeros(2),
            torch.zeros(2),
        )

    # Split-critic v15 net gets 2 disjoint param groups in optimizers.grader (combat 1.5e-4 vs macro 5e-5)!
    opt = ppo.make_optimizers(net, b9_settings)
    assert opt.picker.param_groups[0]["lr"] == 1e-4
    assert len(opt.grader.param_groups) == 2
    assert opt.grader.param_groups[0]["lr"] == 1.5e-4
    assert opt.grader.param_groups[1]["lr"] == 5e-5
    c_grd, m_grd = net.grader_groups()
    assert {id(p) for p in opt.grader.param_groups[0]["params"]} == {id(p) for p in c_grd}
    assert {id(p) for p in opt.grader.param_groups[1]["params"]} == {id(p) for p in m_grd}
    # When macro_grader_rate is None, single group is preserved.
    legacy_opt = ppo.make_optimizers(net, dataclasses.replace(b9_settings, macro_grader_rate=None))
    assert len(legacy_opt.grader.param_groups) == 1 and legacy_opt.grader.param_groups[0]["lr"] == 1.5e-4

    # Both combat and macro graders update cleanly under decouple_clip=True (joint + warmup).
    obs_cb = visible.mask(situated(enemy=ship(name="Box")))
    obs_cb["enemy"]["hostile"] = True
    obs_cb["enemy"]["destroyed"] = False
    obs_nc = copy.deepcopy(obs_cb)
    obs_nc["enemy"] = None
    f_cb = dataclasses.replace(
        encode.encode_decision(
            obs_cb,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    f_nc = dataclasses.replace(
        encode.encode_decision(
            obs_nc,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    frames = [f_cb, f_nc, f_cb, f_nc]
    seen = model.see(frames, ftl_schema)
    hidden = model.hide(frames, ftl_schema)
    with torch.no_grad():
        scores, _, _ = net(seen, hidden)
    picks = torch.tensor([0, 1, 0, 1])
    logs = scores.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    paired = check2.PairedBatch(
        seen,
        hidden,
        picks,
        logs,
        torch.zeros(4),
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
        torch.tensor([0.5, -0.5, 0.5, -0.5]),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        1,
        0,
        0,
        0,
        (4,),
        None,
        None,
    )
    # Single-step exact Adam LR verification: output bias moves by +/- lr (1.5e-4 for combat, 5e-5 for macro)!
    net_1 = copy.deepcopy(net)
    s_1 = dataclasses.replace(b9_settings, epochs=1, batches=1, grader_epochs=0)
    b_c_before = net_1.graded[-1].bias.detach().clone()
    b_m_before = net_1.graded_macro[-1].bias.detach().clone()
    check2.update_paired(
        net_1, ppo.make_optimizers(net_1, s_1), paired, s_1, torch.Generator().manual_seed(7), grader_only=True
    )
    assert float((net_1.graded[-1].bias - b_c_before).abs().item()) == pytest.approx(1.5e-4, rel=1e-3)
    assert float((net_1.graded_macro[-1].bias - b_m_before).abs().item()) == pytest.approx(5e-5, rel=1e-3)

    # Full joint update with extra grader epoch updates both groups & stays finite.
    net_j = copy.deepcopy(net)
    c_before = [p.detach().clone() for p in net_j.graded.parameters()]
    m_before = [p.detach().clone() for p in net_j.graded_macro.parameters()]
    rep = check2.update_paired(
        net_j,
        ppo.make_optimizers(net_j, b9_settings),
        paired,
        b9_settings,
        torch.Generator().manual_seed(11),
        grader_only=False,
    )
    assert rep["total_grader_steps"] == 6
    assert any(not torch.equal(a, b) for a, b in zip(net_j.graded.parameters(), c_before, strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(net_j.graded_macro.parameters(), m_before, strict=True))
    assert all(torch.isfinite(p).all() for p in net_j.parameters())


def test_v16_survival_economy_optimizer_groups_lrs_and_decoupled_update():
    from ftlenv import visible
    from test_fullgame import synthetic_bundle

    from learn import check2, check2_runner, encode, model
    from tests.test_visible import ship, situated

    # check2_runner._serialized_settings() remains bit-identical with no unexpected fields.
    ser = check2_runner._serialized_settings(check2_runner.Check2Config.production())
    assert "macro_grader_rate" not in ser and "decouple_clip" not in ser

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    torch.manual_seed(1616)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    net.add_fleet_safe_routing()
    net.add_survival_economy()

    b10_settings = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        macro_grader_rate=1e-4,
        epochs=2,
        batches=2,
        grader_epochs=1,
        largest_step=0.5,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )
    opt = ppo.make_optimizers(net, b10_settings)
    assert opt.picker.param_groups[0]["lr"] == 1e-4
    assert len(opt.grader.param_groups) == 2
    assert opt.grader.param_groups[0]["lr"] == 1.5e-4
    assert opt.grader.param_groups[1]["lr"] == 1e-4
    picker_ids = {id(p) for p in opt.picker.param_groups[0]["params"]}
    c_grd_ids = {id(p) for p in opt.grader.param_groups[0]["params"]}
    m_grd_ids = {id(p) for p in opt.grader.param_groups[1]["params"]}
    assert {id(p) for p in net.v_combat_o2_a.parameters()} <= picker_ids
    assert {id(p) for p in net.o2_rescue_kind.parameters()} <= picker_ids
    assert {id(p) for p in net.economy_guidance.parameters()} <= picker_ids
    assert {id(p) for p in net.v_combat_o2_b.parameters()} <= c_grd_ids
    assert c_grd_ids.isdisjoint(m_grd_ids) and picker_ids.isdisjoint(c_grd_ids | m_grd_ids)

    obs_cb = visible.mask(situated(enemy=ship(name="Box")))
    obs_cb["enemy"]["hostile"] = True
    obs_cb["enemy"]["destroyed"] = False
    base_sys = obs_cb["player"]["systems"][0]
    obs_cb["player"]["systems"].append(
        dict(base_sys, id=2, name="oxygen", room=1, health=0, max_health=1, power=0, effective_power=0)
    )
    obs_cb["player"]["systems"].append(
        dict(base_sys, id=5, name="medbay", room=0, health=0, max_health=1, power=0, effective_power=0)
    )
    for c in obs_cb["player"]["crew"]:
        c["room"] = 0
    obs_nc = copy.deepcopy(obs_cb)
    obs_nc["enemy"] = None
    f_cb = dataclasses.replace(
        encode.encode_decision(
            obs_cb,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    f_nc = dataclasses.replace(
        encode.encode_decision(
            obs_nc,
            [{"type": "advance_event"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    frames = [f_cb, f_nc, f_cb, f_nc]
    seen = model.see(frames, ftl_schema)
    hidden = model.hide(frames, ftl_schema)
    with torch.no_grad():
        scores, _, _ = net(seen, hidden)
    picks = torch.tensor([0, 1, 0, 1])
    logs = scores.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    paired = check2.PairedBatch(
        seen,
        hidden,
        picks,
        logs,
        torch.zeros(4),
        torch.tensor([1.0, -1.0, 1.0, -1.0]),
        torch.tensor([0.5, -0.5, 0.5, -0.5]),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        1,
        0,
        0,
        0,
        (4,),
        None,
        None,
    )

    # Single-step warmup: v_combat_o2_b updates at 1.5e-4, graded_macro at 1e-4, v_combat_o2_a untouched!
    net_w = copy.deepcopy(net)
    s_1 = dataclasses.replace(b10_settings, epochs=1, batches=1, grader_epochs=0)
    a_o2_before = net_w.v_combat_o2_a.bias.detach().clone()
    b_o2_before = net_w.v_combat_o2_b.bias.detach().clone()
    b_m_before = net_w.graded_macro[-1].bias.detach().clone()
    check2.update_paired(
        net_w, ppo.make_optimizers(net_w, s_1), paired, s_1, torch.Generator().manual_seed(7), grader_only=True
    )
    assert torch.equal(net_w.v_combat_o2_a.bias, a_o2_before)
    assert float((net_w.v_combat_o2_b.bias - b_o2_before).abs().item()) == pytest.approx(1.5e-4, rel=1e-3)
    assert float((net_w.graded_macro[-1].bias - b_m_before).abs().item()) == pytest.approx(1e-4, rel=1e-3)

    # Joint update moves both v_combat_o2_a and v_combat_o2_b cleanly and keeps all params finite.
    net_j = copy.deepcopy(net)
    a_o2_j = net_j.v_combat_o2_a.weight.detach().clone()
    b_o2_j = net_j.v_combat_o2_b.weight.detach().clone()
    rep = check2.update_paired(
        net_j, ppo.make_optimizers(net_j, b10_settings), paired, b10_settings, torch.Generator().manual_seed(11)
    )
    assert rep["total_grader_steps"] == 6
    assert not torch.equal(net_j.v_combat_o2_a.weight, a_o2_j)
    assert not torch.equal(net_j.v_combat_o2_b.weight, b_o2_j)
    assert all(torch.isfinite(p).all() for p in net_j.parameters())


def test_v17_loot_wait_ppo_recomputation_gradients_and_update():
    from ftlenv import visible
    from test_fullgame import synthetic_bundle

    from learn import check2, encode, model
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    torch.manual_seed(1717)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    net.add_fleet_safe_routing()
    net.add_survival_economy()
    net_v16 = copy.deepcopy(net)
    net.add_loot_wait()

    def make_obs(*, active=True, map_open=False):
        obs = visible.mask(situated(enemy=ship(name="Box", crew=[])))
        obs["enemy"]["destroyed"] = active
        obs["enemy"]["hostile"] = True
        obs["player"]["jumping"] = False
        obs["player"]["intruder_alert"] = False
        obs["player"]["hull"] = 20
        obs["player"]["oxygen"] = 100
        base_sys = obs["player"]["systems"][0]
        obs["player"]["systems"].append(
            dict(base_sys, id=2, name="oxygen", room=1, health=1, max_health=1, power=1, effective_power=1)
        )
        for member in obs["player"]["crew"]:
            member.update(ship=0, controllable=True, drone=False, health_bar=30)
        for room in obs["player"]["rooms"]:
            room.update(visible=True, fires=0)
        obs["hazards"] = dict.fromkeys(visible.HAZARDS, False)
        obs["projectiles"] = []
        obs["event"] = None
        obs["can"]["choose"] = False
        obs["limits"] = {"requests": 100, "beacon": 50000, "run": 600000}
        obs["loops"] = dict.fromkeys(visible.SOUND_LOOPS, False)
        obs["map"].update(open=map_open, choosing_sector=False)
        if map_open:
            obs["map"]["here"] = 0
            obs["map"]["locations"] = [
                {
                    "id": 0,
                    "x": 100,
                    "y": 100,
                    "links": [1],
                    "visited": True,
                    "exit": False,
                    "nebula": False,
                    "fleet": False,
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                },
                {
                    "id": 1,
                    "x": 200,
                    "y": 100,
                    "links": [0],
                    "visited": False,
                    "exit": True,
                    "nebula": False,
                    "fleet": False,
                    "boss": False,
                    "store": False,
                    "distress": False,
                    "quest": False,
                },
            ]
        else:
            obs["map"]["here"] = None
            obs["map"]["locations"] = None
        return obs

    f_closed = dataclasses.replace(
        encode.encode_decision(
            make_obs(active=True, map_open=False),
            [{"type": "open_map"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    f_open = dataclasses.replace(
        encode.encode_decision(
            make_obs(active=True, map_open=True),
            [{"type": "jump", "beacon": 1}, {"type": "close_windows"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    f_combat = dataclasses.replace(
        encode.encode_decision(
            make_obs(active=False, map_open=False),
            [{"type": "open_map"}, {"type": "advance_short"}],
            bundle,
            schema=ftl_schema,
            directional_airlocks=True,
        ).frame,
        hidden=np.ones(27, dtype=np.float32),
    )
    frames = [f_closed, f_open, f_combat, f_closed]
    seen = model.see(frames, ftl_schema)
    hidden = model.hide(frames, ftl_schema)
    assert seen.loot_wait_flags.tolist() == [[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]]

    # Recomputation consistency: policy_and_values() matches scores() AND matches independent -log(32) shift from v16!
    pv = net.policy_and_values(seen, hidden)
    with torch.no_grad():
        scores_only = net.scores(seen)
        v16_log_p = net_v16.scores(seen)
        v16_probs = v16_log_p.exp()
    assert torch.equal(pv.log_p.detach(), scores_only)
    for active_row in (0, 1, 3):
        p0, p1 = v16_probs[active_row, 0], v16_probs[active_row, 1]
        denom = p0 / 32.0 + p1
        expected_probs = torch.stack((p0 / 32.0 / denom, p1 / denom))
        torch.testing.assert_close(pv.log_p[active_row, :2].detach().exp(), expected_probs, atol=1e-6, rtol=0.0)
        assert float(pv.log_p[active_row, 0].detach().item()) < float(v16_log_p[active_row, 0].item()) - 1.0
    assert torch.equal(pv.log_p[2].detach(), v16_log_p[2])
    loss = -(pv.log_p[0, 0] + pv.log_p[1, 1] + 0.01 * pv.h_loss[:2].sum())
    grad_kh = torch.autograd.grad(loss, net.kind_head[-1].bias)[0]
    assert torch.isfinite(grad_kh).all() and float(grad_kh.abs().sum().item()) > 0.0

    # Full paired PPO update (single-epoch & multi-epoch) has exact zero pre-update KL and finite updated weights.
    picks = torch.tensor([0, 1, 1, 0])
    old_logs = scores_only.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
    assert torch.equal(pv.log_p.detach().gather(1, picks.unsqueeze(-1)).squeeze(-1), old_logs)
    paired = check2.PairedBatch(
        seen,
        hidden,
        picks,
        old_logs,
        torch.zeros(4),
        torch.tensor([1.0, -0.5, 0.75, -1.0]),
        torch.tensor([0.5, -0.25, 0.5, -0.5]),
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        1,
        0,
        0,
        0,
        (4,),
        None,
        None,
    )
    assert ppo.moved(net, paired) == 0.0
    assert abs(ppo.moved(net_v16, paired)) > 0.1
    settings_1 = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        macro_grader_rate=1e-4,
        epochs=1,
        batches=1,
        grader_epochs=1,
        largest_step=0.5,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )
    net_1 = copy.deepcopy(net)
    kh_before_1 = net_1.kind_head[-1].bias.detach().clone()
    rep_1 = check2.update_paired(
        net_1, ppo.make_optimizers(net_1, settings_1), paired, settings_1, torch.Generator().manual_seed(17)
    )
    assert rep_1["total_grader_steps"] == 2
    assert math.isfinite(rep_1["first_step_moved"])
    assert not torch.equal(net_1.kind_head[-1].bias, kh_before_1)
    assert all(torch.isfinite(p).all() for p in net_1.parameters())

    settings = ppo.Settings(
        rate=1e-4,
        grader_rate=1.5e-4,
        macro_grader_rate=1e-4,
        epochs=2,
        batches=2,
        grader_epochs=1,
        largest_step=0.5,
        separate_va_clip=True,
        decouple_clip=True,
        entropy_pk_detached=True,
    )
    kh_before = net.kind_head[-1].bias.detach().clone()
    rep = check2.update_paired(
        net, ppo.make_optimizers(net, settings), paired, settings, torch.Generator().manual_seed(17)
    )
    assert rep["total_grader_steps"] == 6
    assert math.isfinite(rep["first_step_moved"])
    assert not torch.equal(net.kind_head[-1].bias, kh_before)
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_v18_action_score_paired_ppo_update_and_gradient_isolation():
    from ftlenv import visible
    from test_fullgame import synthetic_bundle
    from test_model import _add_v12_stack

    from learn import check2, encode, model
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)

    def make_v18(with_loot_wait=False):
        torch.manual_seed(1818)
        net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        _add_v12_stack(net, bundle)
        net.add_combat_readiness()
        net.add_tactical_routing()
        net.add_fleet_safe_routing()
        net.add_survival_economy()
        if with_loot_wait:
            net.add_loot_wait()
        net.add_action_score()
        return net

    obs_econ = visible.mask(situated())
    obs_econ["player"]["scrap"] = 120
    sys_ids = [s["id"] for s in obs_econ["player"]["systems"]]
    offers_econ = [
        {"type": "upgrade", "system": sys_ids[0]},
        {"type": "upgrade", "system": sys_ids[1]},
        {"type": "power", "system": sys_ids[0], "level": obs_econ["player"]["systems"][0]["power"] + 1},
        {"type": "power", "system": sys_ids[1], "level": obs_econ["player"]["systems"][1]["power"] + 1},
        {"type": "close_windows"},
    ]
    f_econ = dataclasses.replace(
        encode.encode_decision(obs_econ, offers_econ, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.ones(27, dtype=np.float32),
    )

    obs_o2 = visible.mask(situated(enemy=ship(name="Box")))
    obs_o2["enemy"]["hostile"] = True
    obs_o2["enemy"]["destroyed"] = False
    base_sys = obs_o2["player"]["systems"][0]
    o2_room = obs_o2["player"]["rooms"][-1]["id"]
    other_room = obs_o2["player"]["rooms"][0]["id"]
    obs_o2["player"]["rooms"][-1]["oxygen"] = 80
    obs_o2["player"]["rooms"][0]["oxygen"] = 80
    obs_o2["player"]["systems"][0]["name"] = "pilot"
    obs_o2["player"]["systems"][0]["room"] = other_room
    obs_o2["player"]["systems"].append(
        dict(
            base_sys,
            id=2,
            name="oxygen",
            room=o2_room,
            health=0,
            max_health=1,
            power=0,
            effective_power=0,
            functioning=False,
        )
    )
    obs_o2["player"]["crew"] = obs_o2["player"]["crew"][:2]
    for idx, member in enumerate(obs_o2["player"]["crew"]):
        member["room"] = other_room
        member["health"] = 100
        member["manning"] = idx == 0
    e_rooms = [r["id"] for r in obs_o2["enemy"]["rooms"]]
    offers_o2 = [
        {"type": "move", "crew": 0, "room": o2_room},
        {"type": "move", "crew": 1, "room": o2_room},
        {"type": "move", "crew": 1, "room": other_room},
        {"type": "aim", "slot": 0, "room": e_rooms[0], "autofire": False},
        {"type": "aim", "slot": 0, "room": e_rooms[-1], "autofire": False},
    ]
    f_o2 = dataclasses.replace(
        encode.encode_decision(obs_o2, offers_o2, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.ones(27, dtype=np.float32),
    )

    # Batch picks ONLY power_up (row 0, 2) and aim (row 1, 3): upgrade and move are NEVER picked.
    frames = [f_econ, f_o2, f_econ, f_o2]
    seen = model.see(frames, ftl_schema)
    hidden = model.hide(frames, ftl_schema)
    pu_id = ftl_schema.act("power_up")
    up_id = ftl_schema.act("upgrade")
    mv_id = ftl_schema.act("move")
    aim_id = ftl_schema.act("aim")
    close_id = ftl_schema.act("close")
    pu_idx = int(torch.where(seen.offered[0] & (seen.acts[0] == pu_id))[0][0])
    aim_idx = int(torch.where(seen.offered[1] & (seen.acts[1] == aim_id))[0][0])
    picks = torch.tensor([pu_idx, aim_idx, pu_idx, aim_idx])

    for with_lw in (False, True):
        net = make_v18(with_loot_wait=with_lw)
        with torch.no_grad():
            scores_only = net.scores(seen)
        pv = net.policy_and_values(seen, hidden)
        assert torch.equal(pv.log_p.detach(), scores_only)
        old_logs = scores_only.gather(1, picks.unsqueeze(-1)).squeeze(-1).detach()
        paired = check2.PairedBatch(
            seen,
            hidden,
            picks,
            old_logs,
            torch.zeros(4),
            torch.tensor([-1.0, 1.0, -0.5, 0.75]),
            torch.tensor([-0.5, 0.5, -0.25, 0.5]),
            torch.tensor([1.0, 1.0, 1.0, 1.0]),
            1,
            0,
            0,
            0,
            (4,),
            None,
            None,
        )
        assert ppo.moved(net, paired) == 0.0
        settings = ppo.Settings(
            rate=1e-4,
            grader_rate=1.5e-4,
            macro_grader_rate=1e-4,
            epochs=2,
            batches=2,
            grader_epochs=1,
            largest_step=0.5,
            separate_va_clip=True,
            decouple_clip=True,
            entropy_pk_detached=True,
        )
        score0_before = net.score[0].weight.detach().clone()
        rep = check2.update_paired(
            net, ppo.make_optimizers(net, settings), paired, settings, torch.Generator().manual_seed(18)
        )
        assert rep["total_grader_steps"] == 6
        assert math.isfinite(rep["first_step_moved"])
        assert all(torch.isfinite(p).all() for p in net.parameters())
        # Picked multi-candidate kinds updated; unpicked/singleton kinds remain untouched at exact 0!
        w = net.action_score_head.weight.detach()
        assert float(w[pu_id].abs().sum().item()) > 0.0
        assert float(w[aim_id].abs().sum().item()) > 0.0
        assert float(w[up_id].abs().max().item()) == 0.0
        assert float(w[mv_id].abs().max().item()) == 0.0
        assert float(w[close_id].abs().max().item()) == 0.0
        # Shared candidate trunk score[0] also updates on multi-step PPO once action_score_head moves off 0.
        assert not torch.equal(net.score[0].weight, score0_before)
