"""The judges of test_probes.py, handed estimates and questions made up for them: what a judge must
refuse, and that it passes what is right. Nothing is learned here: `ppo.train` is replaced by a schedule
that only calls the checkpoints, and the estimates by functions that say what the test wants said."""

import math

import pytest
import test_probes
from test_probes import Blind, both, constant, estimates, kept, secret, untold

from learn import ppo, probes

NAN, INF = math.nan, math.inf


def schedule(_net, _environments, updates, seed, watch):
    assert seed == 0
    for update in range(1, updates + 1):
        watch(update)


def judged(schema, patch, make, ask, decisions=1, **said):
    """The verdict of `kept` on the problem `make` builds, asked by `ask`, with `said` (expected=...,
    graded=...) in place of the estimates."""
    patch.setattr(ppo, "train", schedule)
    for name, estimate in said.items():
        patch.setattr(ppo, name, estimate)
    return kept(schema, make, estimates(ask, decisions))


def says(number):
    return lambda _net, _frame: number


def the_sign(_net, frame):
    return float(frame.hidden[0])


def test_right_estimates_pass(schema, monkeypatch):
    judged(schema, monkeypatch, probes.Constant, constant, expected=says(1.0), graded=says(1.0))
    judged(schema, monkeypatch, probes.Secret, secret, expected=says(0.03), graded=the_sign)
    judged(schema, monkeypatch, untold, secret, expected=says(-0.05), graded=says(0.05))


def test_the_sign_of_a_zero_is_a_second_number(schema, monkeypatch):
    """0.0 where the run pays +1 and -0.0 where it pays -1: equal as numbers, their mean 0, and the sign
    of every start is in them."""

    def zero_signed(_net, frame):
        return math.copysign(0.0, frame.hidden[0])

    assert zero_signed(None, probes.Secret(schema).reset(1)) == 0.0
    with pytest.raises(AssertionError, match="said 2 numbers"):
        judged(schema, monkeypatch, probes.Secret, secret, expected=zero_signed, graded=the_sign)


def test_what_is_kept_from_an_estimate_is_the_two_signs_and_nothing_else(schema, monkeypatch):
    def relabelled(label):
        def ask(probe, seed):
            for name, estimate, frame, answer, allowed in secret(probe, seed):
                yield (
                    name,
                    estimate,
                    frame,
                    answer,
                    Blind(label(allowed.kept)) if isinstance(allowed, Blind) else allowed,
                )

        return ask

    for label, found in (
        (
            lambda sign: 0.0 if sign < 0 else 1.0,
            "kept from estimate A over the fresh starts",
        ),  # two values, not the signs
        (lambda _sign: 1.0, "kept from estimate A over the fresh starts"),  # one sign alone
        (lambda sign: sign * 2, "kept from estimate A over the fresh starts"),
        (lambda _sign: NAN, "not a finite number"),
    ):
        with pytest.raises(AssertionError, match=found):
            judged(schema, monkeypatch, untold, relabelled(label), expected=says(0.0), graded=says(0.0))
    # where the frame has a hidden part, the sign is read from it: a label that is not what it holds is refused
    with pytest.raises(AssertionError, match="the hidden part at start"):
        judged(schema, monkeypatch, probes.Secret, relabelled(lambda sign: -sign), expected=says(0.0), graded=the_sign)
    # and fresh starts that all pay the same hold one sign
    positive = [seed for seed in test_probes.FRESH if probes.Secret(schema).reset(seed).hidden[0] > 0]
    monkeypatch.setattr(test_probes, "FRESH", positive)
    with pytest.raises(AssertionError, match="kept from estimate A over the fresh starts"):
        judged(schema, monkeypatch, probes.Secret, secret, expected=says(0.0), graded=the_sign)


def test_a_judge_refuses_what_is_not_a_number(schema, monkeypatch):
    def asked(answer, allowed):
        return lambda probe, seed: ((*row[:3], answer, allowed) for row in both(probe.reset(seed), 1.0))

    wrong = {"expected": says(500.0), "graded": says(-500.0)}
    with pytest.raises(AssertionError, match="not reached within"):  # the control: wrong estimates do not pass
        judged(schema, monkeypatch, probes.Constant, constant, **wrong)
    for answer, allowed, found in (
        (NAN, 0.1, "the answer of estimate A is not a finite number"),
        (INF, 0.1, "the answer of estimate A is not a finite number"),
        (1.0, NAN, "how far estimate A may be from its answer is not a finite number"),
        (1.0, INF, "how far estimate A may be from its answer is not a finite number"),
        (1.0, 0.0, "estimate A may be 0.0 from its answer"),
        (1.0, -0.1, "estimate A may be -0.1 from its answer"),
        (True, 0.1, "the answer of estimate A is not a finite number"),
        ("1", 0.1, "the answer of estimate A is not a finite number"),
    ):
        with pytest.raises(AssertionError, match=found):
            judged(schema, monkeypatch, probes.Constant, asked(answer, allowed), **wrong)
    for expected, graded, found in (
        (says(NAN), says(1.0), "estimate A is not a finite number"),
        (says(1.0), says(NAN), "estimate B is not a finite number"),
        (says(1.0), says(-INF), "estimate B is not a finite number"),
    ):
        with pytest.raises(AssertionError, match=found):
            judged(schema, monkeypatch, probes.Constant, constant, expected=expected, graded=graded)
    with pytest.raises(AssertionError, match="the most a run can pay is not a finite number"):
        test_probes.pays(NAN)
    paid = iter([NAN] + [1.0] * 99)
    monkeypatch.setattr(test_probes, "played", lambda _net, _probe, _seed: next(paid))
    with pytest.raises(AssertionError, match="what a run paid is not a finite number"):
        test_probes.pays(1.0)(None, None)


def test_a_judge_refuses_a_start_at_which_a_question_is_missing(schema, monkeypatch):
    right = {"expected": says(1.0), "graded": says(1.0)}

    def only(name):
        return lambda probe, seed: (row for row in constant(probe, seed) if row[0] == name)

    def twice(probe, seed):
        yield from constant(probe, seed)
        yield from constant(probe, seed)

    for ask, decisions, found in (
        (only("B"), 1, "1 of each estimate were to be asked"),  # estimate A never asked
        (only("A"), 1, "1 of each estimate were to be asked"),
        (constant, 2, "2 of each estimate were to be asked"),  # a decision not asked at
        (twice, 1, "1 of each estimate were to be asked"),
        (lambda _probe, _seed: (), 1, "nothing was asked"),
    ):
        with pytest.raises(AssertionError, match=found):
            judged(schema, monkeypatch, probes.Constant, ask, decisions, **right)

    def through_the_other(probe, seed):  # estimate B's number under estimate A's name
        frame = probe.reset(seed)
        yield "A", ppo.graded, frame, 1.0, test_probes.CLOSE
        yield "B", ppo.graded, frame, 1.0, test_probes.CLOSE

    with pytest.raises(AssertionError, match=r"estimate A is asked through ppo\.expected"):
        judged(schema, monkeypatch, probes.Constant, through_the_other, **right)
    monkeypatch.setattr(ppo, "train", lambda *_, **__: [])  # a training that calls no checkpoint
    with pytest.raises(AssertionError, match="asked at"):
        kept(schema, probes.Constant, estimates(constant))


def test_kept_rejects_losing_a_solved_problem(schema, monkeypatch):
    paid = iter([1.0] * 100 + [1.0] * 94 + [0.0] * 6)
    monkeypatch.setattr(ppo, "train", schedule)
    monkeypatch.setattr(test_probes, "played", lambda *_: next(paid))
    with pytest.raises(AssertionError, match=r"reached at update 10 and lost: 94 of 100 .* at update 20"):
        kept(schema, probes.Unseen, test_probes.pays(1))
