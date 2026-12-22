"""Each check fails when the part of the machinery it is meant for is broken: a check that passes
whatever is done to the machinery checks nothing. Every entry of BROKEN breaks one part, runs the check
meant for it and expects the failure named. The two tests after it hand the judges of test_probes.py a
policy that is right at the first decision only; tests_train/test_judges.py hands them what else they
must refuse, and its tests are among the checks broken here."""

import dataclasses
import functools
import itertools
import math

import pytest
import test_bench_model
import test_bridge
import test_check2
import test_encode
import test_judges
import test_layout
import test_model
import test_ppo
import test_probes
import test_time_step_gae
import torch

from learn import check2, encode, layout, model, ppo, probes
from learn.layout import KNOWN, NO_RECORD, UNKNOWN
from learn.model import Net, Seen

bridge_episodes = test_bridge.episode


READ, SCORES, GRADE, SEE = Net.read, Net._scores, Net._grade, model.see
ADVANTAGES, LOSSES, SHAPED, BEST, SETTINGS = ppo.advantages, ppo.losses, ppo.shaped, ppo.best, ppo.Settings
COLLECTED = ppo.Collected
DIGEST, RECORD = layout._digest, layout.Builder.record
FAILS = (AssertionError, pytest.fail.Exception)  # an assertion that does not hold, or a refusal that did not come


def unknown_as_zero(self, seen):
    return READ(self, dataclasses.replace(seen, states=seen.states.masked_fill(seen.states == UNKNOWN, KNOWN)))


def no_owner(self, seen):
    return READ(self, dataclasses.replace(seen, owners=torch.full_like(seen.owners, NO_RECORD)))


def no_first(self, seen, records, whole):
    return SCORES(self, dataclasses.replace(seen, first=torch.full_like(seen.first, NO_RECORD)), records, whole)


def no_second(self, seen, records, whole):
    return SCORES(self, dataclasses.replace(seen, second=torch.full_like(seen.second, NO_RECORD)), records, whole)


def no_hidden(self, whole, hidden):
    return GRADE(self, whole, dataclasses.replace(hidden, told=torch.zeros_like(hidden.told)))


def raw_visible(self, seen):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "symlog", lambda values: values)
        return READ(self, seen)


def raw_hidden(self, whole, hidden):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model, "symlog", lambda values: values)
        return GRADE(self, whole, hidden)


def over_the_end(rewards, values, ends, last, gamma, lam):
    return ADVANTAGES(rewards, values, torch.zeros_like(ends), last, gamma, lam)


def no_clip(*outputs, settings):
    return LOSSES(*outputs, dataclasses.replace(settings, clip=1e9))


def no_entropy(*outputs, settings):
    return LOSSES(*outputs, dataclasses.replace(settings, entropy_weight=0.0))


def rescaled(*outputs, gain, target_a, target_b, settings):
    gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    return LOSSES(*outputs, gain, target_a, target_b, settings)


def last_named(broken, *names):
    """`broken`, called as ppo.losses is called (by place), with its last arguments handed over by name."""
    return lambda *given: broken(*given[: -len(names)], **dict(zip(names, given[-len(names) :], strict=True)))


def undiscounted(reward, before, after, ended, _gamma):
    return SHAPED(reward, before, after, ended, 1.0)


def seeds_again(seed):
    return itertools.cycle(range(seed, seed + 4))


def stashing(self, whole, hidden):
    self.stashed = (hidden.values[:, 0] * hidden.told).detach()
    return GRADE(self, whole, hidden)


def reading_the_stash(self, seen, records, whole):
    scores = SCORES(self, seen, records, whole)
    stashed = getattr(self, "stashed", None)
    if stashed is None or len(stashed) != len(scores):
        return scores
    return scores + stashed.unsqueeze(1) * torch.arange(scores.shape[1])


SAMPLE = ppo.sample


def reading_the_hidden_part(net, frame):
    model.hide([frame], net.schema)
    return BEST(net, frame)


def reading_the_hidden_part_sampled(net, frame, draws):
    model.hide([frame], net.schema)
    return SAMPLE(net, frame, draws)


def any_schema(frames, schema):
    return SEE([dataclasses.replace(frame, made=schema.digest()) for frame in frames], schema)


def without_fields(schema):
    return DIGEST(dataclasses.replace(schema, fields=()))


MOVED = ppo.moved


def unweighted_chunks(net, collected, chunk=None):
    if chunk is None:
        return MOVED(net, collected)
    means = []
    for start in range(0, len(collected.picks), chunk):
        rows = slice(start, start + chunk)
        part = dataclasses.replace(
            collected, seen=collected.seen.take(rows), picks=collected.picks[rows], logs=collected.logs[rows]
        )
        means.append(MOVED(net, part))
    return sum(means) / len(means)


def one_size(net, largest):
    torch.nn.utils.clip_grad_norm_(list(net.parameters()), largest)


def cut_unlooked(net, largest):
    """Each side cut by its own size, and no look at whether that size is a number."""
    for side in (net.picker(), net.grader()):
        torch.nn.utils.clip_grad_norm_(side, largest)


def by_the_score(scores, _offered):
    """What is no candidate told by its score of minus infinity, not by the mask."""
    logs = torch.log_softmax(scores, dim=-1)
    offered = ~torch.isneginf(logs)
    held = torch.where(offered, logs, torch.zeros_like(logs))
    return logs, -(held.exp() * offered * held).sum(-1)


def looked_at_before_stored(self, kind, values=(), name=0, owner=NO_RECORD):
    """A value looked at as it is handed over, not as the row holds it."""
    for value in values:
        if value is not None and value is not ... and not math.isfinite(value):
            raise ValueError(f"{value} is not a value")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(layout.math, "isfinite", lambda _value: True)
        return RECORD(self, kind, values, name, owner)


def zero_signed(_net, frame):
    return math.copysign(0.0, frame.hidden[0])


def as_numbers(value):
    return value  # 0.0 and -0.0 are equal, and one in a set


def pinned_or_warned(_device=None):
    return torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled()


def no_number(_net, _frame):
    return float("nan")


def sign_less_its_mean(_net, frame):
    return float(frame.hidden[0]) - 0.16  # the fresh starts are 58 that pay +1 and 42 that pay -1


def sign_shown(self):
    """Secret, with the sign also written where it is visible."""
    self.sign = float(self.dice.choice((-1.0, 1.0)))
    builder = layout.Builder(self.schema)
    builder.record(self.kinds[0], [self.sign])
    builder.candidate(self.acts[0])
    builder.hide([self.sign] + [0.0] * (self.schema.hidden - 1))
    return builder.frame()


def several(*changes):
    return lambda patch: [patch.setattr(owner, name, broken) for owner, name, broken in changes]


def read_late(patch):
    """What a collection keeps is read from the frames only when the collection is over."""
    handed = []

    def remember(frames, schema):
        handed.append(list(frames))
        return SEE(frames, schema)

    def join(parts):
        return SEE([frame for frames in handed[: len(parts)] for frame in frames], layout.schema())

    patch.setattr(ppo, "see", remember)
    patch.setattr(Seen, "join", staticmethod(join))


def one(owner, name, broken):
    return lambda patch: patch.setattr(owner, name, broken)


def movement_net(schema, seed, shift):
    torch.manual_seed(seed)
    net = Net(schema, width=32, layers=1, heads=2)
    if shift:
        with torch.no_grad():
            for weight in net.parameters():
                weight.add_(shift)
    return net


EXPECTED_FURTHEST = 0.02


def check_movement(net, collected):
    assert SETTINGS().furthest == EXPECTED_FURTHEST
    movement = MOVED(net, collected)
    assert math.isfinite(movement) and movement <= EXPECTED_FURTHEST, (
        f"full collection movement {movement} exceeds {EXPECTED_FURTHEST}"
    )


def movement_bound(schema, patch, seed=0, shift=0.0):
    del patch  # Callers install the fault before handing over the collection check.
    net = movement_net(schema, seed, shift)
    settings = ppo.Settings()
    frames = [probes.Choice(schema).reset(0)] * 16
    seen, hidden = model.see(frames, schema), model.hide(frames, schema)
    with torch.no_grad():
        scores, expected, values = net(seen, hidden)
        logs, _ = model.spread(scores, seen.offered)
    pushed = int(scores[0].argmin())
    # The first minibatch rewards one pick. The other three hold the opposite pick with zero advantage.
    first = torch.randperm(len(frames), generator=torch.Generator().manual_seed(0))[:4]
    picks = torch.full((len(frames),), 1 - pushed)
    picks[first] = pushed
    rewards = values.clone()
    rewards[first] += 10
    collected = ppo.Collected(
        seen=seen,
        hidden=hidden,
        picks=picks,
        logs=logs.gather(1, picks[:, None]).squeeze(1),
        expected=expected,
        last_expected=torch.zeros_like(expected),
        values=values,
        rewards=rewards[None, :],
        ends=torch.ones_like(rewards[None, :], dtype=torch.bool),
        last=torch.zeros_like(values),
        finished=tuple(rewards.tolist()),
    )
    ppo.update(net, ppo.optimizers(net, settings.rate), collected, settings, torch.Generator().manual_seed(0))
    check_movement(net, collected)


def test_one_update_stays_within_movement_bound(schema, monkeypatch):
    movement_bound(schema, monkeypatch)


def test_full_collection_stays_within_movement_bound(schema, monkeypatch):
    net = movement_net(schema, seed=0, shift=0.0)
    update = ppo.update

    def checked(net, optimizers, collected, settings, draws, **streams):
        report = update(net, optimizers, collected, settings, draws, **streams)
        check_movement(net, collected)
        return report

    monkeypatch.setattr(ppo, "update", checked)
    ppo.train(net, [probes.Unseen(schema) for _ in range(test_probes.ENVIRONMENTS)], 20, seed=0)


def minibatch_bound(patch):
    within, take = ppo.within, Seen.take
    rows = None

    def remember(seen, indices):
        nonlocal rows
        rows = indices
        return take(seen, indices)

    def subset(net, collected, bound, chunk):
        part = dataclasses.replace(
            collected, seen=take(collected.seen, rows), picks=collected.picks[rows], logs=collected.logs[rows]
        )
        return within(net, part, bound, chunk)

    patch.setattr(Seen, "take", remember)
    patch.setattr(ppo, "within", subset)


def late_bound(patch):
    within = ppo.within
    previous = None

    def delayed(net, collected, bound, chunk):
        nonlocal previous
        inside = within(net, collected, bound, chunk)
        if not inside and previous is not collected:
            previous = collected
            return True
        return inside

    patch.setattr(ppo, "within", delayed)


def problem(name):
    return lambda schema, _patch: test_probes.kept(schema, *test_probes.PROBLEMS[name])


def with_net(check, *more):
    return lambda schema, _patch: check(schema, Net(schema, width=32, layers=2, heads=2), *more)


def plain(check, *more):
    return lambda schema, _patch: check(schema, *more)


NOT_REACHED = "not reached within"
TWO_NUMBERS, OFF_TO_ONE_SIDE, NO_NUMBER = "said 2 numbers", "with nothing to go on, averaged", "is not a finite number"
KNOWN_VALUES = (
    "a reward that never changes",
    "a reward shown in the frame",
    "a reward that comes one decision later",
    "a reward only the hidden part tells",
    "a reward nothing tells",
    "a limit reached is a loss, and the value knows what is left",
)

# what is broken: how, the check meant for it, and what its failure says (None: any failure of the check)
GRADE_EXTRA = ppo._grade_extra


def teach_a(net, optimizer, collected, _target, settings, batches):
    _, target_a = ADVANTAGES(
        collected.rewards,
        collected.expected.view_as(collected.rewards),
        collected.ends,
        collected.last_expected,
        settings.gamma,
        settings.lam,
    )
    GRADE_EXTRA(net, optimizer, collected, target_a.flatten(), settings, batches)


VARIANT = encode.variant
SITUATION = encode.situation


def accept_beam(kind, args, index):
    if kind == "aim" and "to_room" in args:
        index = dataclasses.replace(index, aim_pending=(args["slot"], args["room"]))
    return VARIANT(kind, args, index)


def drones_as_empty(patch):
    consume = encode.Writer.consume

    def broken(self, form, obj, *args, **kwargs):
        if "drones" in obj and obj["drones"] is None and form.get("drones") in ("*drone", "*enemy_drone"):
            obj = obj | {"drones": []}
        return consume(self, form, obj, *args, **kwargs)

    patch.setattr(encode.Writer, "consume", broken)


def nested_unknown_as_inapplicable(patch):
    consume = encode.Writer.consume

    def broken(self, form, obj, values, *args, **kwargs):
        consume(self, form, obj, values, *args, **kwargs)
        for key, codec in form.items():
            if obj[key] is None and isinstance(codec, dict):
                values.update({key + "." + child: ... for child in encode.flat(codec)})

    patch.setattr(encode.Writer, "consume", broken)


def reset_cloak_start(patch):
    step = encode.step_history

    def broken(*args):
        h = step(*args)
        return dataclasses.replace(h, cloak_started_cs=h.cs) if h.prev_cloaked is True else h

    patch.setattr(encode, "step_history", broken)


def swapped_power(kind, args, index):
    act = VARIANT(kind, args, index)
    return {"power_up": "power_down", "power_down": "power_up"}.get(act, act)


def drop_tag(patch, omitted):
    resolve = encode.FrozenBundle.resolve_text

    def broken(bundle, ns, text):
        row, tags = resolve(bundle, ns, text)
        return row, tuple(tag for tag in tags if tag != omitted)

    patch.setattr(encode.FrozenBundle, "resolve_text", broken)


def leak_next_prefix(rewards, estimates, _terminal, boundary, gamma, lam, advances):
    # A different start contributes its first value beyond this prefix.
    return check2.time_step_advantages(
        rewards, estimates, torch.zeros_like(rewards, dtype=torch.bool), boundary + 1, advances, gamma, lam
    )


def fixed_gae_clock(patch, *, advanced):
    original = check2.time_step_advantages

    def broken(rewards, values, ends, last, advances, gamma, lam):
        return original(rewards, values, ends, last, torch.full_like(advances, advanced), gamma, lam)

    patch.setattr(check2, "time_step_advantages", broken)


def swap_worker_clocks(patch):
    step = check2._step_round

    def broken(*args):
        results = list(step(*args))
        for (frame, reward, info), (_, _, wrong) in zip(results, reversed(results), strict=True):
            yield frame, reward, info | {"sim_frames": wrong["sim_frames"]}

    patch.setattr(check2, "_step_round", broken)


def hidden_in_estimate_a(patch):
    forward = Net.forward

    def broken(net, seen, hidden):
        scores, a, b = forward(net, seen, hidden)
        return scores, a + b, b

    patch.setattr(Net, "forward", broken)


def disregard_faults(patch):
    evaluate = check2.evaluate_paired_wins
    patch.setattr(check2, "evaluate_paired_wins", lambda a, b, **kw: evaluate(a, b, **(kw | {"faults_b": 0})))


BROKEN = {
    "paired evaluation ignores design floor": (
        one(
            check2,
            "_passes_wins",
            lambda fa, fb, _r, _p, _mpairs, _mparents, bounds, delta: fa == 0 and fb == 0 and bounds[0] > delta,
        ),
        lambda _s, _p: test_check2.test_win_counts_and_bounds(),
        "undersized design must not pass",
    ),
    "paired evaluation tests upper bound instead of lower": (
        one(
            check2,
            "_passes_wins",
            lambda fa, fb, r, p, mpairs, mparents, bounds, delta: (
                fa == 0 and fb == 0 and r >= mpairs and p >= mparents and bounds[1] > delta
            ),
        ),
        lambda _s, _p: test_check2.test_win_counts_and_bounds(),
        "upper bound must not trigger a pass",
    ),
    "step-size diagnostic accepts rolled-back trial": (
        one(
            check2,
            "_passes_trial",
            lambda trial, bound: (
                trial.finite and trial.score_delta > 0 and (bound is None or trial.accepted_moved <= bound)
            ),
        ),
        test_check2.test_trial_rejects_rollback_and_overshoot,
        "rolled-back trial must fail",
    ),
    "step-size diagnostic accepts movement past bound": (
        one(
            check2,
            "_passes_trial",
            lambda trial, _bound: trial.finite and not trial.rolled_back and trial.score_delta > 0,
        ),
        test_check2.test_trial_rejects_rollback_and_overshoot,
        "overshoot past bound must fail",
    ),
    "paired batch counts nonterminal win flag": (
        one(check2, "_terminal_win", lambda _frame, info: info.get("win") is True),
        plain(test_check2.test_nonterminal_win_flag_not_counted),
        "nonterminal win flag must not be counted",
    ),
    "greedy evaluation ignores model picks": (
        one(ppo, "best", lambda _net, _frame: 0),
        lambda schema, patch: test_check2.test_visible_evaluation(schema, patch, True),
        "evaluation must follow model picks",
    ),
    "paired GAE leaks across episode boundary": (
        one(check2, "_prefix_targets", leak_next_prefix),
        plain(test_check2.test_prefixes, 7),
        "incorrect prefix target",
    ),
    "step-size diagnostic accepts zero-signal batch": (
        one(check2, "_passes_trial", lambda trial, bound: trial.finite and trial.accepted_moved <= bound),
        plain(test_check2.test_zero_signal),
        "zero signal accepted",
    ),
    "paired evaluation ignores environment faults": (
        disregard_faults,
        lambda _s, _p: test_check2.test_paired_wins_faults(),
        "fault ignored",
    ),
    "extra grading advances shared shuffle stream": (
        one(ppo, "_private_draws", lambda draws: draws),
        lambda _s, _p: test_ppo.test_two_updates_share_only_joint_shuffle(),
        "joint shuffle advanced",
    ),
    "tip flag omitted": (
        lambda p: drop_tag(p, "tip"),
        lambda _s, _p: test_encode.test_dialog_suffix_flags(),
        "has_tip",
    ),
    "unknown nested fields marked inapplicable": (
        nested_unknown_as_inapplicable,
        lambda _s, _p: test_encode.test_nested_unknown(),
        "ability.ready",
    ),
    "power directions swapped": (
        one(encode, "variant", swapped_power),
        lambda _s, _p: test_encode.test_power_direction(),
        "target 7",
    ),
    "cloak onset reset while cloaked": (
        reset_cloak_start,
        lambda _s, _p: test_encode.test_cloak_transitions(),
        "assert",
    ),
    "distraction flag omitted": (
        lambda p: drop_tag(p, "distraction"),
        lambda _s, _p: test_encode.test_dialog_suffix_flags(),
        "distraction_buoys",
    ),
    "absent limit axes marked inapplicable": (
        nested_unknown_as_inapplicable,
        lambda _s, _p: test_encode.test_limits_and_gates(),
        "limits.requests",
    ),
    **{
        f"map ignores {flag}": (
            one(encode, "situation", lambda obs, flag=flag: SITUATION(obs | {"map": obs["map"] | {flag: False}})),
            lambda _s, _p: test_encode.test_map_situation(),
            flag,
        )
        for flag in ("open", "choosing_sector")
    },
    **{
        f"beam completes {error}": (
            one(encode, "variant", accept_beam),
            lambda _s, _p, pending=pending, error=error: test_encode.test_invalid_beam_completion(
                pending, 0, 0, 1, error
            ),
            "DID NOT RAISE",
        )
        for pending, error in ((None, "two-stage"), ((0, 1), "does not match"))
    },
    "encoder ignores unknown observation key": (
        one(encode, "keys", lambda *_: None),
        lambda _schema, _patch: test_encode.test_unknown_root(),
        "DID NOT RAISE",
    ),
    "encoder treats missing drone list as empty": (
        drones_as_empty,
        lambda _schema, _patch: test_encode.test_empty_and_unknown(),
        "assert",
    ),
    "encoder drops beam autofire distinction": (
        one(encode, "variant", lambda *args: VARIANT(*args).removesuffix("_autofire")),
        lambda _s, _p: test_encode.test_beam_end_act(),
        "assert",
    ),
    "bundle id left out of schema digest": (
        one(layout, "_digest", lambda s: DIGEST(dataclasses.replace(s, bundle=None))),
        plain(test_layout.test_bundle_changes_schema_digest),
        "bundle must change schema digest",
    ),
    "checkpoint load skips restored static table hash check": (
        one(model, "_verify_restored_table", lambda *_: None),
        lambda _schema, _patch: test_model.test_checkpoint_rejects_substituted_buffer(),
        "DID NOT RAISE",
    ),
    "extra grading taught A's target": (
        one(ppo, "_grade_extra", teach_a),
        lambda _schema, _patch: test_ppo.test_extra_grader_epochs_hold_to_estimate_b_target(),
        "extra grading must learn estimate B's target",
    ),
    "extra grading skipped": (
        one(ppo, "Settings", lambda **kw: SETTINGS(**(kw | {"grader_epochs": 0}))),
        lambda _schema, _patch: test_ppo.test_extra_grader_epochs_by_hand(),
        "wrong number of grader steps",
    ),
    "extra grading also backpropagates through estimate A": (
        one(Net, "grade", lambda self, seen, hidden: self._grade(self.read(seen)[1], hidden) + self.expect(seen)),
        plain(test_ppo.test_extra_grader_epochs_leave_the_real_picker_untouched),
        "extra grading changed picker gradients",
    ),
    "negative grader epochs accepted": (
        one(ppo.Settings, "__post_init__", lambda _self: None),
        lambda _schema, _patch: test_ppo.test_invalid_grader_epochs(-1),
        "DID NOT RAISE",
    ),
    "short last chunk given the weight of a full chunk": (
        one(ppo, "moved", unweighted_chunks),
        lambda _schema, _patch: test_bench_model.test_short_final_chunk_counts_each_decision_once(),
        "four rows must have equal weight",
    ),
    "estimate A taught B's target": (
        one(
            ppo,
            "losses",
            last_named(
                lambda *args, _target_a, target_b, settings: LOSSES(*args, target_b, target_b, settings),
                "_target_a",
                "target_b",
                "settings",
            ),
        ),
        lambda _schema, _patch: test_ppo.test_independent_bootstraps_in_update(),
        "A must learn target 3",
    ),
    "estimate A bootstrapped from B": (
        one(ppo, "Collected", lambda **fields: dataclasses.replace(COLLECTED(**fields), last_expected=fields["last"])),
        plain(test_ppo.test_collector_keeps_public_values),
        "A bootstrap must equal its public estimate",
    ),
    "a value not visible read as a zero": (
        one(Net, "read", unknown_as_zero),
        problem("a reward decided by whether a value is visible"),
        NOT_REACHED,
    ),
    "the owner of a record ignored": (
        one(Net, "read", no_owner),
        problem("a reward decided by the owner of the record pointed at"),
        NOT_REACHED,
    ),
    "the first record of a candidate ignored": (
        one(Net, "_scores", no_first),
        problem("a reward decided by the record a candidate points at"),
        NOT_REACHED,
    ),
    "the second record of a candidate ignored": (
        one(Net, "_scores", no_second),
        problem("a reward decided by both records a candidate points at"),
        NOT_REACHED,
    ),
    "the hidden part kept from estimate B": (
        one(Net, "_grade", no_hidden),
        problem("a reward only the hidden part tells"),
        NOT_REACHED,
    ),
    "an estimate with nothing to go on taught rewards one too high": (
        one(ppo, "shaped", lambda reward, before, after, ended, gamma: SHAPED(reward, before, after, ended, gamma) + 1),
        problem("a reward nothing tells"),
        OFF_TO_ONE_SIDE,
    ),
    "the sign written where estimate A can see it": (
        one(probes.Secret, "begin", sign_shown),
        problem("a reward only the hidden part tells"),
        TWO_NUMBERS,
    ),
    "an estimate that says the sign less its mean over the fresh starts": (
        one(ppo, "expected", sign_less_its_mean),
        problem("a reward only the hidden part tells"),
        TWO_NUMBERS,
    ),
    "estimate A too high and estimate B too low by as much": (
        several((ppo, "expected", lambda _net, _frame: 0.3), (ppo, "graded", lambda _net, _frame: -0.3)),
        problem("a reward nothing tells"),
        "estimate A, " + OFF_TO_ONE_SIDE,
    ),
    "a value carried over the end of a run, at a limit": (
        one(ppo, "advantages", over_the_end),
        problem("a limit reached is a loss, and the value knows what is left"),
        NOT_REACHED,
    ),
    "a value carried over the end of a run": (
        one(ppo, "advantages", over_the_end),
        problem("a reward that comes one decision later"),
        NOT_REACHED,
    ),
    "no end to an update that moves the picks too far": (
        one(ppo, "Settings", functools.partial(SETTINGS, furthest=None)),
        movement_bound,
        "full collection movement",
    ),
    "bound measured on the current minibatch": (minibatch_bound, movement_bound, "full collection movement"),
    "bound enforced one minibatch late": (late_bound, movement_bound, "full collection movement"),
    "advantages rescaled within a batch, in one update": (
        one(ppo, "losses", last_named(rescaled, "gain", "target_a", "target_b", "settings")),
        lambda _schema, _patch: test_ppo.test_one_update_against_numbers_worked_out_by_hand(),
        None,
    ),
    "a step that moves the picks too far left as long as it is": (
        one(ppo, "shorten", lambda *_: 1.0),
        lambda _schema, _patch: (
            test_ppo.test_a_step_that_moves_the_picks_too_far_is_shortened_to_the_longest_that_does_not()
        ),
        None,
    ),
    "what Adam holds left as it stood after a step taken back, from nothing held": (
        one(torch.optim.Adam, "load_state_dict", lambda _self, _state: None),
        lambda _schema, _patch: test_ppo.test_what_adam_holds_after_a_step_shortened_and_after_a_step_taken_back(),
        None,
    ),
    "what Adam holds left as it stood after a step taken back, after an earlier step": (
        one(torch.optim.Adam, "load_state_dict", lambda _self, _state: None),
        lambda _schema, _patch: test_ppo.test_a_step_taken_back_leaves_adam_as_an_earlier_step_left_it(),
        None,
    ),
    "the gradients of both sides cut by one size, in a real update": (
        one(ppo, "clip", one_size),
        plain(test_ppo.test_the_hidden_part_of_an_update_changes_nothing_on_the_pickers_side, False),
        None,
    ),
    "the gradients of both sides cut by one size, by hand": (
        one(ppo, "clip", one_size),
        lambda _schema, _patch: test_ppo.test_each_side_is_cut_by_its_own_size(),
        None,
    ),
    "the picking loss without its clip": (
        one(ppo, "losses", last_named(no_clip, "settings")),
        lambda _schema, _patch: test_ppo.test_one_update_against_numbers_worked_out_by_hand(),
        None,
    ),
    "the objective without the entropy": (
        one(ppo, "losses", last_named(no_entropy, "settings")),
        lambda _schema, _patch: test_ppo.test_the_entropy_pulls_the_scores_together_in_an_update(),
        None,
    ),
    "rewards shaped without the discount in a collection": (
        one(ppo, "shaped", undiscounted),
        plain(test_ppo.test_a_collection_shapes_rewards_at_the_discount_it_is_given, 0.5),
        None,
    ),
    "seeds handed out again": (
        one(ppo, "count", seeds_again),
        plain(test_ppo.test_no_seed_starts_two_runs_of_a_collector),
        None,
    ),
    "frames read after the environments have stepped": (
        read_late,
        plain(test_ppo.test_a_collection_keeps_each_frame_as_it_was_at_the_decision),
        None,
    ),
    "a warning in place of a refusal taken for pinned": (
        one(ppo, "pinned", pinned_or_warned),
        plain(test_ppo.test_training_refuses_to_start_unless_pinned),
        "DID NOT RAISE",
    ),
    "training started without the threads and the operations pinned": (
        one(ppo, "pinned", lambda _device=None: True),
        plain(test_ppo.test_training_refuses_to_start_unless_pinned),
        "DID NOT RAISE",
    ),
    "estimate B's learning let into the picker's parts": (
        one(Net, "borrowed", staticmethod(lambda whole: whole)),
        with_net(test_model.test_estimate_bs_learning_changes_no_part_the_picker_uses),
        None,
    ),
    "hidden values kept where a score reads them, in training mode": (
        lambda patch: (patch.setattr(Net, "_grade", stashing), patch.setattr(Net, "_scores", reading_the_stash)),
        with_net(test_model.test_grading_other_frames_leaves_no_trace_in_the_scores, True),
        None,
    ),
    "hidden values kept where a score reads them, in evaluation mode": (
        lambda patch: (patch.setattr(Net, "_grade", stashing), patch.setattr(Net, "_scores", reading_the_stash)),
        with_net(test_model.test_grading_other_frames_leaves_no_trace_in_the_scores, False),
        None,
    ),
    "the hidden part read at evaluation": (
        one(ppo, "best", reading_the_hidden_part),
        with_net(test_model.test_evaluation_reads_nothing_of_the_hidden_part),
        "hidden part of a frame was read",
    ),
    "the hidden part read at sampled evaluation": (
        one(ppo, "sample", reading_the_hidden_part_sampled),
        with_net(test_model.test_sampled_evaluation_reads_nothing_of_the_hidden_part),
        "hidden part of a frame was read",
    ),
    "a frame of another schema read all the same": (
        lambda patch: [patch.setattr(module, "see", any_schema) for module in (model, ppo, test_model)],
        with_net(test_model.test_a_frame_written_under_another_schema_is_refused),
        "DID NOT RAISE",
    ),
    "the fields of a kind left out of the digest, their order changed": (
        one(layout, "_digest", without_fields),
        lambda schema, patch: test_layout.test_one_change_of_a_kinds_columns_changes_the_digest(
            schema, patch, "system", test_layout.stands_reversed
        ),
        None,
    ),
    "the fields of a kind left out of the digest, one added to a narrower kind": (
        one(layout, "_digest", without_fields),
        lambda schema, patch: test_layout.test_one_change_of_a_kinds_columns_changes_the_digest(
            schema, patch, None, test_layout.stand_added
        ),
        None,
    ),
}


BROKEN |= {
    "a gradient that is not a number stepped with": (
        one(ppo, "clip", cut_unlooked),
        plain(test_ppo.test_an_update_refuses_a_gradient_that_is_not_a_number_before_either_side_steps),
        "DID NOT RAISE",
    ),
    "a measure of movement without end counted as within the bound": (
        one(ppo, "within", lambda net, collected, furthest, chunk=None: ppo.moved(net, collected, chunk) <= furthest),
        lambda _schema, _patch: (
            test_ppo.test_how_far_the_picks_have_moved_and_the_end_of_the_pickers_steps_when_too_far()
        ),
        None,
    ),
    "a candidate scored minus infinity taken for no candidate, in a real update": (
        one(ppo, "spread", by_the_score),
        test_ppo.test_an_update_refuses_a_candidate_whose_score_is_minus_infinity,
        "DID NOT RAISE",
    ),
    "a candidate scored minus infinity taken for no candidate, by hand": (
        one(test_model, "spread", by_the_score),
        with_net(test_model.test_a_score_that_is_not_a_number_is_not_passed_on),
        None,
    ),
    "a value too large for its row stored all the same": (
        one(layout.Builder, "record", looked_at_before_stored),
        plain(test_layout.test_the_builder_refuses_what_the_schema_does_not_hold),
        "DID NOT RAISE",
    ),
    "the hidden sign said in the sign of a zero": (
        one(ppo, "expected", zero_signed),
        problem("a reward only the hidden part tells"),
        TWO_NUMBERS,
    ),
    "what an estimate said compared as numbers, not to the bit": (
        one(test_probes, "pattern", as_numbers),
        test_judges.test_the_sign_of_a_zero_is_a_second_number,
        "DID NOT RAISE",
    ),
    "two values kept from an estimate taken for the two signs": (
        one(test_probes, "signs", lambda kept, _name: len(set(kept)) > 1 or pytest.fail("one value")),
        test_judges.test_what_is_kept_from_an_estimate_is_the_two_signs_and_nothing_else,
        "DID NOT RAISE",
    ),
    "the numbers of a judge taken unlooked": (
        one(test_probes, "number", lambda value, _what, _seed=None: float(value)),
        test_judges.test_a_judge_refuses_what_is_not_a_number,
        "DID NOT RAISE",
    ),
    "a judge content with any question asked": (
        one(test_probes, "covered", lambda count, _each, seed: any(count.values()) or pytest.fail(f"none at {seed}")),
        test_judges.test_a_judge_refuses_a_start_at_which_a_question_is_missing,
        "DID NOT RAISE",
    ),
    "input scaling bypassed altogether": (
        one(model, "symlog", lambda values: values),
        lambda _schema, _patch: test_model.test_realistic_input_scales_keep_init_outputs_and_stream_bounded(),
        "encoder input norm",
    ),
    "visible values fed to row without symlog": (
        one(Net, "read", raw_visible),
        lambda _schema, _patch: test_model.test_realistic_input_scales_keep_init_outputs_and_stream_bounded(),
        "encoder input norm",
    ),
    "hidden values fed to told without symlog": (
        one(Net, "_grade", raw_hidden),
        lambda _schema, _patch: test_model.test_realistic_input_scales_keep_init_outputs_and_stream_bounded(),
        "estimate B",
    ),
}

BROKEN |= {
    f"estimates that are not numbers: {name}": (
        several((ppo, "expected", no_number), (ppo, "graded", no_number)),
        problem(name),
        NO_NUMBER,
    )
    for name in KNOWN_VALUES
}


for path in ("paired", "persistent"):
    BROKEN |= {
        f"{path}: {defect}": (break_clock, plain(test_time_step_gae.test_worker_clocks, path), "incorrect time-step")
        for defect, break_clock in (
            ("decay on a paused decision", functools.partial(fixed_gae_clock, advanced=True)),
            ("skip decay on an advancing decision", functools.partial(fixed_gae_clock, advanced=False)),
            ("use another worker's sim_frames", swap_worker_clocks),
        )
    }
    BROKEN[f"{path}: hidden value reaches estimate A"] = (
        hidden_in_estimate_a,
        plain(test_time_step_gae.test_only_grader_sees_hidden, path),
        "hidden changed target_a",
    )


@pytest.mark.parametrize("what", BROKEN)
def test_the_check_fails_when_its_part_is_broken(what, schema, monkeypatch):
    broken, check, says = BROKEN[what]
    broken(monkeypatch)
    with pytest.raises(FAILS, match=says):
        check(schema, monkeypatch)


def test_whole_runs_are_judged_not_the_first_decision(schema, monkeypatch):
    """Right at the first decision of a run of Worth and wrong at the two after: -1 of the 3 a run can pay."""
    worth = probes.Worth(schema)
    monkeypatch.setattr(ppo, "best", lambda _net, _frame: worth.order.index(0 if worth.left == 3 else 1))
    assert test_probes.played(None, worth, test_probes.FRESH[0]) == -1.0
    assert test_probes.pays(3.0)(None, worth) == (False, "0 of 100 whole runs paid 3.0")


def test_every_state_of_the_time_left_is_judged(schema, monkeypatch):
    """Leaving at once, and waiting from every state with less time left: whole runs pay the most, since
    they never come to those states, and the judge of Leaving asks at them."""
    leaving = probes.Leaving(schema)

    def at_once(_net, _frame):
        return leaving.order.index(1 if leaving.left == leaving.limit else 0)

    monkeypatch.setattr(ppo, "best", at_once)
    assert test_probes.pays(1.0)(None, leaving)[0]
    assert test_probes.leaves_whatever_time_is_left(None, leaving) == (
        False,
        "0 of 100 starts left at every one of 4 states",
    )


@pytest.mark.parametrize("defect", ["simultaneous", "leak", "fault", "history"])
def test_fight_bridge_teeth(defect, bridge_episodes, monkeypatch):
    from learn import bridge, fight

    if defect == "simultaneous":
        judge = fight.adjudicate_fight
        monkeypatch.setattr(fight, "adjudicate_fight", lambda how, **kw: judge(how, **(kw | {"player_dead": False})))
        with pytest.raises(AssertionError):
            test_bridge.test_outcomes("destroyed", True)
    elif defect == "history":
        monkeypatch.setattr(encode, "chosen_triple", lambda *_: None)
        with pytest.raises(AssertionError):
            test_bridge.test_orders(bridge_episodes, "aim", "advance_short")
    else:
        receive = bridge.BridgeEpisode._readline

        def broken(self):
            msg = receive(self)
            if defect == "leak":
                msg["hidden"] = None
            elif msg["type"] == "fault":
                return {
                    "type": "done",
                    "sim_frames": 0,
                    "info": {},
                    "win": False,
                    "obs": None,
                    "reward": 0.0,
                    "reason": "gotaway",
                }
            return msg

        monkeypatch.setattr(bridge.BridgeEpisode, "_readline", broken)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            if defect == "leak":
                test_bridge.test_bad_hidden(bridge_episodes, 10, "HiddenLeak")
            else:
                test_bridge.test_worker_fault(bridge_episodes, 21, "GameCrashed", False, monkeypatch)


def test_settlement_check_needs_the_forced_choice(monkeypatch, tmp_path):
    from learn import _worker

    monkeypatch.setattr(_worker.Fight, "forced_choice", lambda _self: None)
    with pytest.raises(ValueError, match="hostility_ended"):
        test_bridge.test_settlement(True, [True], True, "surrendered", [0, 0], 100, tmp_path)


def test_reset_freeze_check_rejects_a_scored_loss(monkeypatch, bridge_episodes):
    from learn import bridge

    receive = bridge.BridgeEpisode._readline

    def scored(self):
        msg = receive(self)
        if msg["type"] == "fault" and msg["error"] == "GameFrozen":
            return {
                "type": "done",
                "reward": None,
                "info": {},
                "reason": "no_fight:prelude_limit",
                "win": False,
                "sim_frames": 0,
                "obs": None,
            }
        return msg

    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", scored)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_bridge.test_worker_fault(bridge_episodes, 60, "GameFrozen", False, monkeypatch)


def test_unstarted_check_rejects_counting_empty_starts(monkeypatch, bridge_episodes):
    batch = check2.PairedBatch

    def completed(*args, **kw):
        result = batch(*args, **kw)
        return dataclasses.replace(result, completed=result.completed + result.unstarted, unstarted=0)

    monkeypatch.setattr(check2, "PairedBatch", completed)
    with pytest.raises(AssertionError):
        test_check2.test_unstarted(bridge_episodes)


def test_stall_check_needs_refusals(monkeypatch):
    from ftlenv import runner

    request = runner.one_request
    monkeypatch.setattr(runner, "one_request", lambda *args: request(*args)._replace(progressed=True))
    with pytest.raises(AssertionError):
        test_bridge.test_stall_resets_on_progress()


def test_death_check_distinguishes_crew_loss(monkeypatch):
    from learn import _worker

    judge = _worker._adjudicate_fight
    monkeypatch.setattr(
        _worker, "_adjudicate_fight", lambda how, **kw: judge(how, **(kw | {"death_reason": "ship_lost"}))
    )
    with pytest.raises(AssertionError):
        test_bridge.test_death_reason()


def test_manifest_check_needs_worker_authorization(monkeypatch):
    from learn import _worker

    monkeypatch.setattr(_worker, "_validate_seed_authorization", lambda *_: None)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_bridge.test_no_counted_seed_without_manifest(10001)


def test_roll_check_needs_unrolled(monkeypatch, tmp_path):
    from ftlenv import runner

    monkeypatch.setattr(runner, "unrolled", lambda *_: None)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_bridge.test_missing_roll_rejects_score(tmp_path, monkeypatch)


def test_parent_check_needs_digest(monkeypatch, tmp_path):
    from learn import _worker

    course = _worker.branch_course

    def unpinned(spec, *args, **kwargs):
        return course(
            spec | {"branch": spec["branch"] | {"expected_parent_whole": None}},
            *args,
            **(kwargs | {"require_manifest_mark": False}),
        )

    monkeypatch.setattr(_worker, "branch_course", unpinned)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_bridge.test_refuse_modified_parent(tmp_path, monkeypatch)


def test_block_check_needs_other_manifests(tmp_path, monkeypatch):
    from learn import launcher
    from tests import test_launcher

    validate = launcher.validate_launch
    monkeypatch.setattr(launcher, "validate_launch", lambda *args, **kw: validate(*args, **(kw | {"runs_dir": None})))
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_launcher.test_block_claim(tmp_path)


def test_manifest_edit_check_needs_digest(tmp_path, monkeypatch, bridge_episodes):
    from learn import bridge

    worker_spec = bridge.BridgeEpisode._worker_spec
    monkeypatch.setattr(
        bridge.BridgeEpisode, "_worker_spec", lambda self: worker_spec(self) | {"manifest_sha256": None}
    )
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_bridge.test_counted_episode(bridge_episodes, tmp_path, 10001)


def test_launch_guards_bite_when_bypassed(tmp_path, monkeypatch):
    from learn import _worker, launcher
    from tests import test_launcher

    with monkeypatch.context() as patch:
        patch.setattr(launcher, "check_expose_hidden", lambda *_: None)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            test_launcher.test_refuse_before_write_and_hidden_and_duplicate_guards(tmp_path / "l7")
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "_build_branch_plan", lambda *_, **__: None)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            test_launcher.test_refuse_before_write_and_hidden_and_duplicate_guards(tmp_path / "l1")
    with monkeypatch.context() as patch:
        patch.setattr(launcher, "check_no_existing_output", lambda *_: None)
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            test_launcher.test_refuse_before_write_and_hidden_and_duplicate_guards(tmp_path / "k3_2")
    stated = launcher.validate_launch("t", [10001], git="abc", question="q", decides="w", direction="higher", stop="1")
    folder, _ = launcher.claim_run(tmp_path / "w1", "t", [10001], bot="policy", git="abc", stated=stated)
    rec = folder / "10001.jsonl.gz"
    bad_spec = test_bridge.fight.FightSpec(
        10001, difficulty=0, advanced=False, bot="policy", record_path=str(rec)
    ).to_dict()
    with pytest.raises(ValueError, match="manifest difficulty mismatch"):
        _worker.real_backend(bad_spec, test_bridge.Game())
    with monkeypatch.context() as patch:
        patch.setattr(_worker, "check_manifest_conditions", lambda *_: None)
        with (
            pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"),
            pytest.raises(ValueError, match="manifest difficulty mismatch"),
        ):
            _worker.real_backend(bad_spec, test_bridge.Game()).close()
    rec.write_bytes(b"existing-fault")
    good_spec = test_bridge.fight.FightSpec(10001, bot="policy", record_path=str(rec)).to_dict()
    with pytest.raises(ValueError, match="record already exists"):
        _worker.real_backend(good_spec, test_bridge.Game())
    with monkeypatch.context() as patch:
        patch.setattr(_worker, "check_no_existing_output", lambda *_: None)
        with (
            pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"),
            pytest.raises(ValueError, match="record already exists"),
        ):
            _worker.real_backend(good_spec, test_bridge.Game()).close()


@pytest.mark.parametrize(
    ("defect", "reason", "forgery"),
    [
        *(("timeout_or_jump guard", r, -0.75) for r in test_bridge._worker.TIMEOUT_OR_JUMP),
        ("jump guard", "jumped_away", 0.0),
        ("unstarted guard", "no_fight:prelude_limit", -0.75),
        ("unstarted guard", "no_fight:prelude_limit", -1.0),
        ("escape guard", "gotaway", -0.1),
        ("escape guard", "gotaway", 0.1),
        ("win guard", "destroyed", -1),
        ("type guard", "destroyed", True),
        ("finite guard", "destroyed", float("nan")),
    ],
)
def test_reward_wire_teeth(bridge_episodes, monkeypatch, defect, reason, forgery):
    from learn import bridge

    if reason.startswith("no_fight:"):
        original = bridge.check_unstarted

        def broken_unstarted(name, win, reward):
            if name != reason:
                original(name, win, reward)

        monkeypatch.setattr(bridge, "check_unstarted", broken_unstarted)
    else:
        original = bridge.check_reward

        def broken(name, win, reward, surrender_wins):
            if name != reason:
                original(name, win, reward, surrender_wins)

        monkeypatch.setattr(bridge, "check_reward", broken)
    with pytest.raises(pytest.fail.Exception, match=f"accepted forged {reason} reward") as failure:
        test_bridge.test_refuse_forged_wire_reward(bridge_episodes, monkeypatch, reason, forgery)
    assert 'pytest.fail(f"accepted forged {reason} reward {forged!r}")' in str(failure.traceback[-2].statement), defect


@pytest.mark.parametrize(
    "defect",
    ["partial timeout", "raw reward", "inverted win", "unclamped repair", "default hull", "undestroyed negative hull"],
)
def test_reward_worker_teeth(bridge_episodes, monkeypatch, tmp_path, defect):
    from learn import bridge

    old, new = {
        "partial timeout": ('"timeout_or_jump": -1.0', '"timeout_or_jump": -0.75'),
        "raw reward": ("self.runner.mask(self.raw)", "self.raw"),
        "inverted win": ("1.0 - 0.5 * damage", "-1.0 + 0.5 * damage"),
        "unclamped repair": ("max(0, initial - end)", "initial - end"),
        "default hull": ('ship.get("max_hull")', '(ship.get("max_hull") or 30)'),
        "undestroyed negative hull": ('ship.get("destroyed") is not True', "False"),
    }[defect]
    assert bridge._SOURCE.count(old) == 1
    monkeypatch.setattr(bridge, "_SOURCE", bridge._SOURCE.replace(old, new))
    if defect == "raw reward":
        with pytest.raises(pytest.fail.Exception, match="reward read hidden enemy evasion"):
            test_bridge.test_worker_reward_view_refuses_hidden_read(bridge_episodes, monkeypatch, tmp_path)
    elif defect == "default hull":
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            test_bridge.test_hull_read_fault(
                bridge_episodes, monkeypatch, tmp_path, "start", "enemy", {"max_hull": None}
            )
    elif defect == "undestroyed negative hull":
        with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
            test_bridge.test_hull_read_fault(bridge_episodes, monkeypatch, tmp_path, "terminal", "enemy", {"hull": -2})
    else:
        # Isolate the worker formula from the second, independent guard on the wire.
        monkeypatch.setattr(bridge, "check_reward", lambda *_: None)
        if defect == "partial timeout":
            with pytest.raises(AssertionError, match="terminal reward after enemy damage"):
                test_bridge.test_flat_reward_after_damage(bridge_episodes, monkeypatch, "decision_limit", tmp_path)
        else:
            with pytest.raises(AssertionError, match="terminal hull reward"):
                test_bridge.test_visible_hull_reward(bridge_episodes, monkeypatch, "dead_crew", "player", 12, 24, 1.0)
