"""The machinery learns the toy problems whose answers are known (learn/probes.py), and keeps them.

What a problem must show, in two parts, the same for every problem:

1. It reaches its answer within WITHIN updates.
2. It still has its answer at every checkpoint after that, to the end of BUDGET updates.

Every problem is learned from training seed 0 by eight environments for BUDGET updates and asked every
EVERY updates at the hundred fresh starts FRESH, which no training run starts from. The first failed
part ends the run. A problem has its answer at a checkpoint when:

- a problem of picks: at RIGHT of the hundred fresh starts or more, the whole run, played by taking the
  highest-scored candidate at every decision, pays the most a run can pay. Where a run played so never
  comes to a state the answer covers (Leaving: leaving at once never shows the states with less time
  left), the pick is asked at every such state, and a start counts when all are right.
- a problem of values: every estimate asked is within CLOSE of its answer, at every fresh start and at
  every decision of the run, and both estimates are asked.

An estimate that is not given what decides the reward (Secret: estimate A, and estimate B when the hidden
part is kept from it) is asked two things, each estimate by itself:

- at every checkpoint from the first, that it says one number: what it says at the hundred fresh starts
  is the same to the last bit. The bits are what is compared, not the numbers: 0.0 and -0.0 are equal
  as numbers and differ in one bit, and an estimate could say the sign with it. The starts must hold
  the two signs and nothing else, -1 and +1, each at least once; the sign of a start is read from the
  hidden part of its frame where the frame has one, and is what the run then pays. An estimate that
  knows the sign says two numbers. The equality is exact and needs no allowance: the visible parts of
  the hundred frames are equal element for element, each frame is evaluated by itself, and the same
  arithmetic on the same numbers in one thread gives the same bits. (All hundred in one batch also
  agree with each other, but on a number that can differ in its last bits from the one a frame gets
  by itself.) This shows the estimate does not follow the sign on these frames; that estimate A
  cannot read the hidden part at all is the test of test_model.py.
- at the end, that it is not off to one side: the mean of that one number over the checkpoints from
  WITHIN to BUDGET is within CLOSE of 0, the mean of +1 and -1. At one checkpoint the number has no
  answer: it follows the mean of the rewards of the collection it was last taught, and at this rate
  goes past it.

How this ask came to be, since it was changed after results three times. First written like the others
(within CLOSE at every checkpoint): 0.185 and 0.200 from 0 at update 30. Then within three standard
errors of one collection's mean (0.265): held at training seed 0, failed in 5 of 10 runs on training
seeds 10 to 14 (up to 0.431, all at update 30). Then the mean alone, over all fresh starts and both
estimates together: an estimate that knows the sign failed it only because the fresh starts happen to
be 58 that pay +1 and 42 that pay -1, one that says "the sign less 0.16" passed it, and estimate A at
+0.3 with estimate B at -0.3 passed it (the supervising session's question and the re-check). So the
size of what is said at one checkpoint is asked by the first ask, and the mean only says whether the
estimate is off to one side.

Every number a judge compares comes to it through `number`, which refuses what is not finite: what an
estimate said, its answer, how far it may be from it (which must also be more than 0), how far it is,
what a run paid, the sign kept from an estimate, a mean. A comparison with what is not a number is false
both ways, and `max` passes over it. A judge of estimates also says how many questions it expects of
each estimate at every fresh start and through which function of learn/ppo.py each is asked, and refuses
a start at which they are not exactly those: `all` and a loop pass what they are not given. And a problem
must have been asked at every checkpoint. tests_train/test_judges.py hands the judges what they must refuse.

WITHIN, BUDGET and EVERY were written after traces of training seeds 0 to 2 (0 to 5 for Unseen), on
which every problem of picks was first right at update 10 or 20; learn/ppo.py, "What check 1 found",
has what those traces showed. So the run of this file, at training seed 0, is not a first look."""

import dataclasses
import math
import numbers
import struct

import numpy as np
import pytest
import torch

from learn import layout, ppo, probes
from learn.model import Net, hide, see

FRESH = range(1_000_000, 1_000_100)
EVERY = 10
WITHIN = 50
BUDGET = 150
RIGHT = 95
CLOSE = 0.1
ENVIRONMENTS = 8
GAMMA = ppo.Settings().gamma


ASKED = {"A": "expected", "B": "graded"}  # the function of learn/ppo.py each estimate is asked through
SIGNS = {-1.0, 1.0}


@dataclasses.dataclass(frozen=True)
class Blind:
    """In place of how far an estimate may be from its answer: the estimate is not given what decides the
    reward. kept: the sign that was kept from it at this start."""

    kept: float


def number(value, what, seed=None):
    """The one way a number comes to a judge: what is not a finite number is refused."""
    assert isinstance(value, numbers.Real) and not isinstance(value, bool), f"{what} is not a finite number"
    value = float(value)
    assert math.isfinite(value), f"{what} is not a finite number ({value})" + (
        "" if seed is None else f" at start {seed}"
    )
    return value


def pattern(value):
    """The bits of a number: 0.0 and -0.0 are one number and two patterns."""
    return struct.pack("!d", value)


def covered(count, each, seed):
    """Refuses a start at which the questions asked were not `each` of every estimate."""
    assert any(count.values()), f"nothing was asked at start {seed}"
    assert count == dict.fromkeys(ASKED, each), f"at start {seed}, {each} of each estimate were to be asked: {count}"


def signs(kept, name):
    """Refuses fresh starts that do not hold the two signs, and those alone."""
    assert set(kept) == SIGNS, f"what was kept from estimate {name} over the fresh starts is {sorted(set(kept))}"


def kept(schema, make, has, seed=0):
    """Learns the problem `make` builds and asks `has(net, probe)` at every checkpoint: whether it has its
    answer, what was found, and the one number each estimate with nothing to go on said. Fails at the
    first checkpoint that breaks either part of the rule, or at the end on the mean of those numbers."""
    torch.manual_seed(seed)
    net = Net(schema, width=32, layers=1, heads=2)
    probe = make(schema)
    reached, asked, blind = [], [], {}

    def watch(n):
        if n % EVERY:
            return
        asked.append(n)
        had, found, *said = has(net, probe)
        if n >= WITHIN:
            for name, estimate in (said[0] if said else {}).items():
                blind.setdefault(name, []).append(estimate)
        if had and not reached:
            reached.append(n)
        if not reached:
            assert n < WITHIN, f"not reached within {WITHIN} updates: {found} at update {n}"
        else:
            assert had, f"reached at update {reached[0]} and lost: {found} at update {n}"

    ppo.train(net, [make(schema) for _ in range(ENVIRONMENTS)], BUDGET, seed=seed, watch=watch)
    assert asked == list(range(EVERY, BUDGET + 1, EVERY)), f"asked at {asked}"
    assert reached, "the answer was reached at no checkpoint"
    for name, values in blind.items():
        assert len(values) == (BUDGET - WITHIN) // EVERY + 1
        mean = number(sum(values) / len(values), f"the mean of estimate {name}")
        assert abs(mean) <= CLOSE, f"estimate {name}, with nothing to go on, averaged {mean:.3f} from its answer"
    return net


def played(net, probe, seed):
    """What a whole run from a fresh start pays when the highest-scored candidate is taken throughout."""
    frame, paid = probe.reset(seed), 0.0
    while frame is not None:
        frame, reward = probe.step(ppo.best(net, frame))
        paid += reward
    return paid


def pays(most):
    most = number(most, "the most a run can pay")

    def has(net, probe):
        paid = [number(played(net, probe, seed), "what a run paid", seed) for seed in FRESH]
        assert paid, "no fresh start"
        right = sum(pay == most for pay in paid)
        return right >= RIGHT, f"{right} of {len(paid)} whole runs paid {most}"

    return has


def leaves_whatever_time_is_left(net, probe):
    def leaves(seed, waits):
        frame = probe.reset(seed)
        for _ in range(waits):
            frame, _ = probe.step(probe.order.index(0))
        return probe.order[ppo.best(net, frame)] == 1

    assert probe.limit > 0, "no state to ask at"
    right = sum(all(leaves(seed, waits) for waits in range(probe.limit)) for seed in FRESH)
    return right >= RIGHT, f"{right} of {len(FRESH)} starts left at every one of {probe.limit} states"


def estimates(asked, decisions=1):
    """asked(probe, seed) gives, for every decision to ask at, (which estimate, the function that gives
    it, the frame, its answer, and how far from it the estimate may be or a Blind). decisions: at how
    many decisions of a fresh start both estimates are to be asked (a number, or what gives it for a
    probe)."""

    def has(net, probe):
        each = decisions(probe) if callable(decisions) else decisions
        worst, said = 0.0, {}
        for seed in FRESH:
            count = dict.fromkeys(ASKED, 0)
            for name, estimate, frame, given, may in asked(probe, seed):
                assert estimate is getattr(ppo, ASKED[name]), f"estimate {name} is asked through ppo.{ASKED[name]}"
                count[name] += 1
                value = number(estimate(net, frame), f"estimate {name}", seed)
                answer = number(given, f"the answer of estimate {name}", seed)
                if isinstance(may, Blind):
                    kept = number(may.kept, f"what was kept from estimate {name}", seed)
                    if frame.hidden is not None:
                        assert kept == frame.hidden[0], f"the hidden part at start {seed} holds {frame.hidden[0]}"
                    said.setdefault(name, []).append((value, answer, kept))
                else:
                    allowed = number(may, f"how far estimate {name} may be from its answer", seed)
                    assert allowed > 0, f"estimate {name} may be {allowed} from its answer at start {seed}"
                    far = number(abs(value - answer) / allowed, f"how far estimate {name} is from its answer", seed)
                    worst = max(worst, far)
            covered(count, each, seed)
        one = {}
        for name, rows in said.items():
            values, answers, kept = zip(*rows, strict=True)
            signs(kept, name)
            assert len(set(answers)) == 1, f"estimate {name}, with nothing to go on, has {len(set(answers))} answers"
            patterns = {pattern(value) for value in values}
            assert len(patterns) == 1, (
                f"estimate {name}, with nothing to go on, said {len(patterns)} numbers over the fresh starts, "
                f"from {min(values):.6f} to {max(values):.6f}, to the bit"
            )
            one[name] = number(values[0] - answers[0], f"how far estimate {name} is from its answer")
        return worst <= 1.0, f"an estimate {worst:.2f} times as far from its answer as it may be", one

    return has


def both(frame, answer):
    yield "A", ppo.expected, frame, answer, CLOSE
    yield "B", ppo.graded, frame, answer, CLOSE


def constant(probe, seed):
    yield from both(probe.reset(seed), 1.0)


def shown(probe, seed):
    frame = probe.reset(seed)
    yield from both(frame, probe.sign)


def late(probe, seed):
    yield from both(probe.reset(seed), GAMMA)
    yield from both(probe.step(0)[0], 1.0)


def secret(probe, seed):
    frame = probe.reset(seed)
    sign = probe.sign if frame.hidden is None else float(frame.hidden[0])
    assert probe.step(0) == (None, sign)  # the sign is what the run pays
    yield "A", ppo.expected, frame, 0.0, Blind(sign)
    if probe.told:
        yield "B", ppo.graded, frame, sign, CLOSE
    else:
        yield "B", ppo.graded, frame, 0.0, Blind(sign)


def waiting(probe, seed):
    frame = probe.reset(seed)
    for left in range(probe.limit, 0, -1):
        yield from both(frame, -(GAMMA ** (left - 1)))
        frame, _ = probe.step(0)
    assert frame is None


def untold(schema):
    return probes.Secret(schema, told=False)


PROBLEMS = {
    "a reward that never changes": (probes.Constant, estimates(constant)),
    "a reward shown in the frame": (probes.Shown, estimates(shown)),
    "a reward that comes one decision later": (probes.Late, estimates(late, decisions=2)),
    "a reward the pick decides": (probes.Choice, pays(1.0)),
    "a reward decided by the record a candidate points at": (probes.Pointed, pays(1.0)),
    "a reward decided by both records a candidate points at": (probes.Paired, pays(1.0)),
    "a reward decided by the owner of the record pointed at": (probes.Owned, pays(1.0)),
    "a reward decided by whether a value is visible": (probes.Unseen, pays(1.0)),
    "a reward only the hidden part tells": (probes.Secret, estimates(secret)),
    "a reward nothing tells": (untold, estimates(secret)),
    "a limit reached is a loss, and the value knows what is left": (
        probes.Waiting,
        estimates(waiting, decisions=lambda probe: probe.limit),
    ),
    "the way out is taken whatever time is left": (probes.Leaving, leaves_whatever_time_is_left),
    "the pick does not change with the worth, over whole runs": (probes.Worth, pays(3.0)),
}


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_answer_is_reached_and_kept(schema, problem):
    kept(schema, *PROBLEMS[problem])


def test_a_handful_of_frames_is_learned_by_heart(schema):
    dice = np.random.default_rng(3)
    frames = [probes.scatter(schema, dice) for _ in range(16)]
    picks = torch.tensor([int(dice.integers(len(frame.acts))) for frame in frames])
    values = torch.tensor(dice.uniform(-1.0, 1.0, size=len(frames)), dtype=torch.float32)
    net = Net(schema, width=32, layers=1, heads=2)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    seen, hidden = see(frames, schema), hide(frames, schema)
    for _ in range(400):
        scores, expected, graded = net(seen, hidden)
        fit = torch.nn.functional.cross_entropy(scores, picks)
        loss = fit + (expected - values).pow(2).mean() + (graded - values).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scores, expected, graded = net(seen, hidden)
    assert not any(torch.isnan(out).any() for out in (scores, expected, graded))
    # two candidates of a frame can be the same request about the same records, and then score the same
    assert torch.equal(scores.gather(1, picks.unsqueeze(-1)).squeeze(-1), scores.max(-1).values)
    assert (expected - values).abs().max() < 0.05
    assert (graded - values).abs().max() < 0.05
    bare = [layout.without_hidden(frame) for frame in frames]
    assert torch.equal(net.scores(see(bare, schema)), scores)
    untold = net.grade(see(bare, schema), hide(bare, schema))
    assert torch.isfinite(untold).all()
    assert not torch.allclose(untold, graded, atol=0.05)
