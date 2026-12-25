"""What the network must hold whatever its weights are: the hidden part reaches no score by any route,
estimate B's learning changes no part the picker uses, evaluation reads nothing hidden, padding and
order change nothing, and a value that is not visible is not read as a zero."""

import copy
import dataclasses
import hashlib
import math

import numpy as np
import pytest
import torch
from test_priors import objects

from learn import layout, model, ppo, probes
from learn.layout import KNOWN, NO_RECORD, NOT_APPLICABLE, UNKNOWN
from learn.model import Hidden, Net, Seen, hide, see, spread
from learn.priors import build_from_objects


@pytest.fixture
def net(schema):
    return Net(schema, width=32, layers=2, heads=2)


def frames(schema, count, seed=0, hidden=True):
    dice = np.random.default_rng(seed)
    return [probes.scatter(schema, dice, hidden) for _ in range(count)]


def test_the_hidden_part_reaches_no_score(schema, net):
    told = frames(schema, 12)
    seen, hidden = see(told, schema), hide(told, schema)
    bare = [layout.without_hidden(frame) for frame in told]
    nothing = hide(bare, schema)
    assert all(torch.equal(getattr(seen, f.name), getattr(see(bare, schema), f.name)) for f in dataclasses.fields(seen))
    assert hidden.told.all()
    assert not nothing.told.any()
    values = hidden.values.clone().requires_grad_()
    scores, expected, graded = net(seen, dataclasses.replace(hidden, values=values))
    finite = torch.isfinite(scores)
    for visible_only in (scores[finite].sum(), expected.sum()):
        assert torch.autograd.grad(visible_only, values, retain_graph=True, allow_unused=True)[0] is None
    assert torch.autograd.grad(graded.sum(), values)[0].abs().sum() > 0
    assert torch.equal(net.scores(seen), net(seen, nothing)[0])
    told, untold = net.grade(seen, hidden), net.grade(seen, nothing)
    assert torch.isfinite(told).all()
    assert torch.isfinite(untold).all()
    assert not torch.allclose(told, untold)


@pytest.mark.parametrize("training", [True, False])
def test_grading_other_frames_leaves_no_trace_in_the_scores(schema, net, training):
    """Scores bit for bit the same before and after estimate B has read hidden values, whatever they
    were: nothing B is given is kept anywhere a score could read it."""
    net.train(training)
    seen = see(frames(schema, 12, seed=1), schema)
    others = frames(schema, 12, seed=2)
    with torch.no_grad():
        before, expected = net.scores(seen), net.expect(seen)
        for scale in (1.0, -50.0, 1e6):
            other = hide(others, schema)
            net.grade(see(others, schema), dataclasses.replace(other, values=other.values * scale))
            net(seen, dataclasses.replace(other, values=other.values * scale))
            assert torch.equal(net.scores(seen), before)
            assert torch.equal(net.expect(seen), expected)


def test_scoring_and_estimate_a_take_no_hidden_argument(net):
    with pytest.raises(TypeError):
        net.scores(None, None)
    with pytest.raises(TypeError):
        net.expect(None, None)


def test_estimate_bs_learning_changes_no_part_the_picker_uses(schema, net):
    several = frames(schema, 12)
    seen, hidden = see(several, schema), hide(several, schema)
    picker = [parameter.detach().clone() for parameter in net.picker()]
    grader = [parameter.detach().clone() for parameter in net.grader()]
    optimizer = torch.optim.Adam(net.parameters(), lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        (net.grade(seen, hidden) - 1.0).pow(2).mean().backward()
        optimizer.step()
    assert picker
    assert grader
    assert all(torch.isfinite(parameter).all() for parameter in net.parameters())
    assert all(torch.equal(now, was) for now, was in zip(net.picker(), picker, strict=True))
    assert all(not torch.equal(now, was) for now, was in zip(net.grader(), grader, strict=True))
    # and the two lists are the whole network, with nothing in both
    assert len(net.picker()) + len(net.grader()) == len(list(net.parameters()))
    # estimate A is the picker's: its learning does change the shared parts
    optimizer.zero_grad()
    (net.expect(seen) - 1.0).pow(2).mean().backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in net.encoder.parameters())


class NoHidden:
    """A frame whose hidden part cannot be touched: any reading of it raises."""

    def __init__(self, frame):
        self._frame = frame

    def __getattr__(self, name):
        if name == "hidden":
            raise AssertionError("the hidden part of a frame was read")
        return getattr(self._frame, name)


def test_evaluation_reads_nothing_of_the_hidden_part(schema, net):
    for frame in frames(schema, 6):
        guarded = NoHidden(frame)
        assert ppo.best(net, guarded) == ppo.best(net, frame)
        assert ppo.expected(net, guarded) == ppo.expected(net, frame)
        with pytest.raises(AssertionError, match="hidden part"):
            ppo.graded(net, guarded)


def test_sampled_evaluation_reads_nothing_of_the_hidden_part(schema, net):
    for i, frame in enumerate(frames(schema, 6)):
        guarded = NoHidden(frame)
        pick_guarded = ppo.sample(net, guarded, torch.Generator().manual_seed(100 + i))
        pick_plain = ppo.sample(net, frame, torch.Generator().manual_seed(100 + i))
        assert pick_guarded == pick_plain
        assert 0 <= pick_guarded < len(frame.acts)
    with pytest.raises(ValueError, match="Generator"):
        ppo.sample(net, frames(schema, 1)[0], None)
    bad = copy.deepcopy(net)
    with torch.no_grad():
        bad.score[-1].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="not a finite number"):
        ppo.sample(bad, frames(schema, 1)[0], torch.Generator().manual_seed(0))


def test_a_frame_written_under_another_schema_is_refused(schema, net):
    other = dataclasses.replace(schema, kinds=tuple(reversed(schema.kinds)), fields=tuple(reversed(schema.fields)))
    assert (len(other.kinds), other.slots) == (len(schema.kinds), schema.slots)  # the same widths
    frame = probes.Pointed(other).reset(0)
    with pytest.raises(ValueError, match="written under schema"):
        see([frame], schema)
    with pytest.raises(ValueError, match="written under schema"):
        ppo.best(net, frame)


def test_padding_changes_nothing(schema, net):
    several = frames(schema, 10)
    together, expected, graded = net(see(several, schema), hide(several, schema))
    for row, frame in enumerate(several):
        alone, a, b = net(see([frame], schema), hide([frame], schema))
        count = len(frame.acts)
        assert torch.allclose(together[row, :count], alone[0], atol=1e-5)
        assert torch.isneginf(together[row, count:]).all()
        assert torch.allclose(expected[row], a[0], atol=1e-5)
        assert torch.allclose(graded[row], b[0], atol=1e-5)


def test_batches_joined_are_the_frames_batched_together(schema):
    several = frames(schema, 9)
    parts = [several[:2], several[2:3], several[3:]]
    joined = Seen.join([see(part, schema) for part in parts])
    whole = see(several, schema)
    assert all(torch.equal(getattr(joined, f.name), getattr(whole, f.name)) for f in dataclasses.fields(whole))
    hidden = Hidden.join([hide(part, schema) for part in parts])
    assert torch.equal(hidden.values, hide(several, schema).values)
    assert torch.equal(hidden.told, hide(several, schema).told)


def shuffled(frame, dice):
    """The same frame with its records and its candidates written in another order."""
    records = dice.permutation(len(frame.kinds))
    candidates = dice.permutation(len(frame.acts))
    new = np.empty(len(records) + 1, np.int64)  # old place -> new place; the last entry serves NO_RECORD
    new[records] = np.arange(len(records))
    new[NO_RECORD] = NO_RECORD
    moved = dataclasses.replace(
        frame,
        **{name: getattr(frame, name)[records] for name in ("kinds", "names", "values", "states")},
        owners=new[frame.owners[records]],
        acts=frame.acts[candidates],
        first=new[frame.first[candidates]],
        second=new[frame.second[candidates]],
    )
    return moved, candidates


def test_the_order_of_records_and_candidates_carries_nothing(schema, net):
    dice = np.random.default_rng(1)
    for frame in frames(schema, 10, seed=2):
        moved, candidates = shuffled(frame, dice)
        scores, _, value = net(see([frame], schema), hide([frame], schema))
        again, _, value_again = net(see([moved], schema), hide([moved], schema))
        assert torch.allclose(scores[0, candidates], again[0], atol=1e-5)
        assert torch.allclose(value, value_again, atol=1e-5)


def test_a_value_not_visible_is_not_read_as_zero(schema, net):
    def one(state):
        builder = layout.Builder(schema)
        builder.record(schema.kinds[0], [state])
        builder.candidate(schema.acts[0])
        frame = builder.frame()
        return net.expect(see([frame], schema)), int(frame.states[0, 0])

    (zero, a), (unseen, b), (absent, c) = one(0.0), one(None), one(...)
    assert (a, b, c) == (KNOWN, UNKNOWN, NOT_APPLICABLE)
    assert all(torch.isfinite(value).all() for value in (zero, unseen, absent))
    assert not torch.allclose(zero, unseen)
    assert not torch.allclose(zero, absent)
    assert not torch.allclose(unseen, absent)


def test_a_row_that_is_no_candidate_has_no_probability():
    """It is the mask that says which places are candidates, whatever score stands at the others."""
    scores = torch.tensor([[0.3, 0.3, 0.3, float("-inf")], [1.0, 7.0, float("nan"), float("-inf")]])
    offered = torch.tensor([[True, True, True, False], [True, False, False, False]])
    logs, entropy = spread(scores, offered)
    assert torch.allclose(logs.exp().sum(-1), torch.ones(2))
    assert logs.exp()[0, 3] == 0
    assert entropy.tolist() == pytest.approx([math.log(3), 0.0])
    assert torch.isfinite(entropy).all()


def test_a_score_that_is_not_a_number_is_not_passed_on(schema, net):
    """A row that is no candidate scores minus infinity and adds nothing. A score that is not a number is
    not such a row: the entropy of its frame is not a number either, and no pick is made from it."""
    scores = torch.tensor([[0.3, float("nan"), float("-inf")], [0.3, 0.3, float("-inf")]])
    offered = torch.tensor([[True, True, False], [True, True, False]])
    _, entropy = spread(scores, offered)
    assert math.isnan(entropy[0])
    assert entropy[1].item() == pytest.approx(math.log(2))
    # nor is a candidate scored minus infinity: with the place offered it is a candidate, not padding
    _, entropy = spread(torch.tensor([[0.0, float("-inf")]]), torch.tensor([[True, True]]))
    assert math.isnan(entropy[0])
    frame = frames(schema, 1)[0]
    assert ppo.best(net, frame) in range(len(frame.acts))
    with torch.no_grad():
        net.score[-1].bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="not a finite number"):
        ppo.best(net, frame)


def test_input_batches_move_every_field(schema):
    source = frames(schema, 3)
    for batch in (see(source, schema), hide(source, schema)):
        moved = batch.to("meta")
        assert moved is not batch
        for field in dataclasses.fields(batch):
            original, copy = getattr(batch, field.name), getattr(moved, field.name)
            assert original.device.type == "cpu" and copy.device.type == "meta"
            assert original.shape == copy.shape and original.dtype == copy.dtype


def test_public_static_projection_belongs_to_picker(schema):
    net = Net(schema, width=16, layers=1, static_features=32)
    weight = net.static_projection.weight
    assert torch.count_nonzero(weight) == 0
    assert id(weight) in {id(p) for p in net.picker()}
    assert id(weight) not in {id(p) for p in net.grader()}
    seen = see(frames(schema, 4), schema)
    net.static_table.normal_()
    net.scores(seen)[seen.offered].sum().backward()
    assert weight.grad.abs().sum() > 0


def test_static_features_preserve_initial_parameters_and_draws(schema):
    # Sizes layout.schema() gave at 28aa72e (visible.VERSION == 11: 9 kinds, 9 acts, 25 slots; defaults 8/4096/8).
    pinned = layout.Schema(
        kinds=tuple(f"kind{i}" for i in range(9)),
        fields=((),) * 9,
        acts=tuple(f"act{i}" for i in range(9)),
        slots=25,
        situations=8,
        names=4096,
        hidden=8,
    )
    torch.manual_seed(19)
    pinned_net = Net(pinned)
    assert not any(name.startswith("static_") for name in pinned_net.state_dict())
    # Ordered parameter names and the next eight CPU generator draws at 28aa72e, seed 19.
    names = "\n".join(dict(pinned_net.named_parameters())).encode()
    assert hashlib.sha256(names).hexdigest() == "b8b3044a574fce02a00f9c608f5db5ba2c00bf46c5e0b0e76f63bf3603b0c3f5"
    assert torch.randint(0, 1000000, (8,)).tolist() == [62823, 7066, 22399, 97275, 32147, 906049, 133407, 847180]

    torch.manual_seed(19)
    baseline = Net(schema, static_features=0)
    baseline_draws = torch.randint(0, 1000000, (8,)).tolist()
    torch.manual_seed(19)
    plain = Net(schema)
    assert not any(name.startswith("static_") for name in plain.state_dict())
    assert "\n".join(dict(plain.named_parameters())).encode() == names
    assert torch.randint(0, 1000000, (8,)).tolist() == baseline_draws
    torch.manual_seed(19)
    extended = Net(schema, static_features=3)
    assert extended.static_projection.bias is None
    assert not torch.count_nonzero(extended.static_projection.weight)
    for net in (plain, extended):
        common = [(name, p) for name, p in net.named_parameters() if not name.startswith("static_")]
        for (key, weight), (actual, value) in zip(baseline.named_parameters(), common, strict=True):
            assert key == actual and torch.equal(weight, value)


def test_static_table_saved_and_addressed_by_record_name(schema):
    net = Net(schema, static_features=1)
    net.static_table[:, 0] = torch.arange(schema.names)
    assert "static_table" in net.state_dict()
    restored = Net(schema, static_features=1)
    restored.load_state_dict(net.state_dict())
    seen = see(frames(schema, 4), schema)
    seen = dataclasses.replace(seen, names=(seen.kinds + 1) % schema.names)
    inputs = []
    restored.static_projection.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    restored.read(seen)
    assert torch.equal(inputs[0].squeeze(-1), seen.names.float())

    # Isolate each record's own input from owner and attention mixing.
    rows = []
    restored.encoder.register_forward_pre_hook(lambda _, args: rows.append(args[0].detach()))
    with torch.no_grad():
        restored.owned.weight.zero_()
        restored.read(seen)
        restored.static_projection.weight.fill_(1)
        restored.read(seen)
    assert seen.names.unique().numel() > 1
    torch.testing.assert_close(rows[1] - rows[0], seen.names.unsqueeze(-1).float().expand_as(rows[0]))


def bound_model():
    priors = build_from_objects(objects(), capacity=16)
    schema = layout.schema(names=16, bundle=priors.bundle_id)
    return Net(schema, width=16, layers=1, heads=2, priors=priors), priors


def test_verified_table_survives_update_and_checkpoint(tmp_path):
    net, priors = bound_model()
    schema = net.schema
    assert net.static_table.data_ptr() != priors.matrix.ctypes.data
    assert net.static_table.numpy().tobytes() == priors.matrix.tobytes()
    weight = net.static_projection.weight
    assert not weight.count_nonzero() and id(weight) in {id(p) for p in net.picker()}
    assert id(weight) not in {id(p) for p in net.grader()}
    settings = ppo.Settings(epochs=1, batches=1, furthest=None)
    batch = ppo.Collector([probes.Choice(schema)], 11).collect(net, 2, settings.gamma)
    batch.seen.names.fill_(priors.lookup("weapon", "Pebble"))
    ppo.update(net, ppo.optimizers(net, settings.rate), batch, settings, torch.Generator())
    assert net.static_table.numpy().tobytes() == priors.matrix.tobytes()
    assert weight.count_nonzero()
    path = tmp_path / "weights.pt"
    model.save_checkpoint(net, path)
    restored = model.load_checkpoint(path, schema, priors=priors)
    assert torch.equal(restored.scores(batch.seen), net.scores(batch.seen))
    for key, tensor in net.state_dict().items():
        assert torch.equal(restored.state_dict()[key], tensor)


def test_checkpoint_version_refuses_raw_input_v1_payload():
    net, priors = bound_model()
    payload = model.checkpoint(net)
    assert model.CHECKPOINT_VERSION == 3 and payload["version"] == 3
    for bad_version in (1, True, 0, 4):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(payload | {"version": bad_version}, net.schema, priors=priors)
    with pytest.raises(ValueError, match="legacy v2"):
        model.restore(payload | {"version": 2}, net.schema, priors=priors)
    legacy_v2 = {k: v for k, v in payload.items() if k not in ("readout", "two_stage")} | {"version": 2}
    restored = model.restore(legacy_v2, net.schema, priors=priors)
    assert restored.readout == "mean" and restored.two_stage is False


def test_checkpoint_rejects_substituted_buffer():
    net, priors = bound_model()
    payload = model.checkpoint(net)
    payload["state_dict"]["static_table"][1, 0] += 1
    with pytest.raises(ValueError, match="restored static table hash mismatch"):
        model.restore(payload, net.schema, priors=priors)


def test_checkpoint_requires_metadata_schema_priors_and_all_weights():
    net, priors = bound_model()
    payload = model.checkpoint(net)
    schema = net.schema
    for key in payload:
        with pytest.raises(ValueError, match="metadata"):
            model.restore({k: v for k, v in payload.items() if k != key}, schema, priors=priors)
    other = build_from_objects(objects(), capacity=16, ae=False)
    with pytest.raises(ValueError, match="priors"):
        model.restore(payload, schema, priors=other)
    with pytest.raises(ValueError, match="priors"):
        model.restore(payload, schema)
    for key, value in (("bundle_id", other.bundle_id), ("schema_digest", "x"), ("names", 9), ("matrix_sha256", "bad")):
        with pytest.raises(ValueError):
            model.restore(payload | {key: value}, schema, priors=priors)
    with pytest.raises(ValueError, match="schema"):
        model.restore(payload, dataclasses.replace(schema, hidden=23), priors=priors)
    for changed in (dataclasses.replace(schema, names=17), dataclasses.replace(schema, bundle=other.bundle_id)):
        with pytest.raises(ValueError, match="schema"):
            Net(changed, priors=priors)
    with pytest.raises(ValueError, match="one static table"):
        Net(schema, static_features=3, priors=priors)
    damaged = priors.matrix.copy()
    damaged[0, 0] = 7
    damaged.flags.writeable = False
    with pytest.raises(ValueError, match="matrix contents"):
        Net(schema, priors=dataclasses.replace(priors, matrix=damaged))
    del payload["state_dict"]["static_table"]
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(payload, schema, priors=priors)


def test_encoder_activation_checkpointing_is_bit_exact(schema, monkeypatch):
    ppo.pin()
    torch.manual_seed(7)
    ckpt_net = Net(schema, width=32, layers=4, heads=4)
    plain_net = copy.deepcopy(ckpt_net)
    monkeypatch.setattr(plain_net, "_encode", lambda x, pad_mask: plain_net.encoder(x, src_key_padding_mask=pad_mask))

    batch_frames = frames(schema, 6)
    seen = see(batch_frames, schema)
    hidden = hide(batch_frames, schema)

    calls = []
    real_checkpoint = model.activation_checkpoint

    def spy_checkpoint(*args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return real_checkpoint(*args, **kwargs)

    monkeypatch.setattr(model, "activation_checkpoint", spy_checkpoint)

    # No-grad path bypasses checkpointing completely.
    with torch.no_grad():
        sc_ng_ckpt = ckpt_net.scores(seen)
        sc_ng_plain = plain_net.scores(seen)
    assert calls == []
    assert torch.equal(sc_ng_ckpt, sc_ng_plain)

    # Grad-enabled path checkpoints every encoder layer with use_reentrant=False and matches bit-for-bit.
    rng_before = torch.get_rng_state()
    sc_c, ex_c, gr_c = ckpt_net(seen, hidden)
    (sc_c[seen.offered].sum() + ex_c.sum() + gr_c.sum()).backward()
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert calls == [False, False, False, False]

    sc_p, ex_p, gr_p = plain_net(seen, hidden)
    (sc_p[seen.offered].sum() + ex_p.sum() + gr_p.sum()).backward()

    assert torch.equal(sc_c, sc_p) and torch.equal(ex_c, ex_p) and torch.equal(gr_c, gr_p)
    for (name_c, param_c), (name_p, param_p) in zip(
        ckpt_net.named_parameters(), plain_net.named_parameters(), strict=True
    ):
        assert name_c == name_p
        assert param_c.grad is not None and param_p.grad is not None
        assert torch.equal(param_c.grad, param_p.grad), f"grad mismatch on {name_c}"


def test_symlog_compresses_ranges_and_keeps_unseen_and_untold_masked(schema, net):
    values = torch.tensor([-1e6, -927.0, -895.0, -1.0, 0.0, 0.02, 1.0, 25.0, 100.0, 300.0, 1000.0, 53759.0, 647744.0])
    scaled = model.symlog(values)
    assert scaled[values == 0.0].item() == 0.0
    assert torch.equal(model.symlog(-values), -scaled)
    assert (scaled[1:] > scaled[:-1]).all()
    assert scaled[-1].item() == pytest.approx(math.log1p(647744.0), rel=1e-6)
    assert scaled[1].item() == pytest.approx(-math.log1p(927.0), rel=1e-6)
    assert scaled[9].item() == pytest.approx(math.log1p(300.0), rel=1e-6)

    # Non-KNOWN visible slots and untold hidden rows stay masked even if raw storage holds huge or non-finite values.
    builder = layout.Builder(schema)
    builder.record(schema.kinds[0], [0.0, None, ...])
    builder.candidate(schema.acts[0])
    seen_clean = see([builder.frame()], schema)
    corrupted_vals = seen_clean.values.clone()
    corrupted_vals[seen_clean.states != KNOWN] = torch.tensor(
        [1e6 if i % 2 == 0 else float("nan") for i in range(int((seen_clean.states != KNOWN).sum()))]
    )
    seen_corrupted = dataclasses.replace(seen_clean, values=corrupted_vals)
    with torch.no_grad():
        rec_clean, whole_clean = net.read(seen_clean)
        rec_corr, whole_corr = net.read(seen_corrupted)
    assert torch.isfinite(rec_corr).all() and torch.isfinite(whole_corr).all()
    assert torch.equal(rec_clean, rec_corr) and torch.equal(whole_clean, whole_corr)

    bare = [layout.without_hidden(frame) for frame in frames(schema, 4)]
    seen_bare = see(bare, schema)
    hidden_clean = hide(bare, schema)
    hidden_corrupted = dataclasses.replace(hidden_clean, values=torch.full_like(hidden_clean.values, float("nan")))
    with torch.no_grad():
        grade_clean = net.grade(seen_bare, hidden_clean)
        grade_corr = net.grade(seen_bare, hidden_corrupted)
    assert torch.isfinite(grade_corr).all()
    assert torch.equal(grade_clean, grade_corr)


def test_realistic_input_scales_keep_init_outputs_and_stream_bounded():
    """At measured FTL input scales (visible up to 647,744 / -927; hidden up to 300 / 100), initial
    estimate A and B stay bounded near zero and the encoder residual stream is not swamped."""
    realistic = layout.Schema(
        kinds=("global", "ship", "system", "weapon"),
        fields=((), (), (), ()),
        acts=("wait", "fire"),
        slots=25,
        situations=8,
        names=64,
        hidden=26,
    )
    builder = layout.Builder(realistic)
    top = builder.record("global", [647744.0, 53759.0, 1000.0, -895.0, -927.0, 400.0, 100.0, 30.0, None, ...])
    ship = builder.record("ship", [30.0, 100.0, 25.0, 20.0, 15.0, 4.0, 3.0, 2.0, 1.0, 0.0], owner=top)
    builder.record("system", [8.0, 4.0, 4.0, 100.0, 0.0, 0.0], owner=ship)
    weapon = builder.record("weapon", [12.0, 12.0, 2.0, 3.0, 1.0, 0.0], owner=ship)
    builder.candidate("wait")
    builder.candidate("fire", first=weapon, second=ship)
    builder.hide(
        (300.0, 100.0, 100.0, 25.0, 20.0, 15.0, 10.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.02, -1.0) + (0.0,) * 10
    )
    frame = builder.frame()
    seen, hidden = see([frame], realistic), hide([frame], realistic)

    estimates_a, estimates_b = [], []
    max_global_norm = max_child_norm = 0.0
    min_residual_ratio = float("inf")
    for seed in range(16):
        torch.manual_seed(seed)
        net = Net(realistic, width=128, layers=4, heads=4)
        captured = {}
        h_in = net.encoder.register_forward_pre_hook(
            lambda _, args, store=captured: store.setdefault("in", args[0].detach())
        )
        h_l0 = net.encoder.layers[0].register_forward_hook(
            lambda _, __, out, store=captured: store.setdefault("l0", out.detach())
        )
        try:
            with torch.no_grad():
                scores, a, b = net(seen, hidden)
        finally:
            h_in.remove()
            h_l0.remove()
        assert torch.isfinite(scores[seen.offered]).all()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        inp, l0 = captured["in"][0], captured["l0"][0]
        global_norm = float(inp[top].norm())
        child_norm = float(inp[ship].norm())
        delta_ratio = float((l0[top] - inp[top]).norm() / global_norm)
        max_global_norm = max(max_global_norm, global_norm)
        max_child_norm = max(max_child_norm, child_norm)
        min_residual_ratio = min(min_residual_ratio, delta_ratio)
        estimates_a.append(float(a.item()))
        estimates_b.append(float(b.item()))

    a_t, b_t = torch.tensor(estimates_a), torch.tensor(estimates_b)
    assert max_global_norm < 50.0 and max_child_norm < 50.0, (
        f"encoder input norm too large: global={max_global_norm:.2f}, child={max_child_norm:.2f}"
    )
    assert min_residual_ratio > 0.05, f"encoder residual ratio collapsed: {min_residual_ratio:.6f}"
    assert a_t.abs().max().item() < 1.5 and a_t.std().item() < 0.6, (
        f"estimate A out of initial bound: max={a_t.abs().max().item():.3f}, std={a_t.std().item():.3f}"
    )
    assert b_t.abs().max().item() < 1.5 and b_t.std().item() < 0.6, (
        f"estimate B out of initial bound: max={b_t.abs().max().item():.3f}, std={b_t.std().item():.3f}"
    )


def test_split_critic_zero_rng_init_zero_outputs_checkpoint_and_hidden_isolation(tmp_path):
    from ftlenv import candidates, visible
    from test_bridge import state as fight_state

    from learn import encode, fullgame_value
    from learn import priors as priors_mod
    from tests.test_visible import situated

    ppo.pin()
    tables = objects()
    base_raw = situated()
    base_obs = visible.mask(base_raw)
    for ns, items in (
        ("player_ships", [base_obs["player"]["name"]]),
        ("enemy_ships", ["Box"]),
        ("items", ["fuel", "missiles", "drones"]),
        ("crew", ["human"]),
    ):
        tables[ns].update({k: {"cost": 45} for k in items})
    tables["systems"].update({k: {"cost": 100, "startPower": 2} for k in ("system0", "system3")})
    for ns, key, cost in (
        ("weapons", "LASER_BURST_2", 200),
        ("weapons", "MISSILES_1", 20),
        ("augments", "SCRAP_COLLECTOR", 18),
    ):
        tables[ns][key] = {"cost": cost}
    tables["sectors"]["sectors"].update({s["type"]: {} for s in (base_obs["map"]["sectors"] or ()) if s["type"]})
    bundle = build_from_objects(tables, sounds=priors_mod.sound_labels(), capacity=256)
    ftl_schema = encode.schema(bundle, hidden=27)

    # Toy schemas without full ship combat fields keep working until add_split_critic / state_combat_mask.
    toy_ship_schema = layout.Schema(
        kinds=(
            "global",
            "player_ship",
            "enemy_ship",
            "player_room",
            "system",
            "crew",
            "destination",
            "map",
            "beacon",
            "link",
        ),
        fields=((), (), (), (), (), (), (), (), (), ()),
        acts=("wait", "jump", "move", "return_stations"),
        slots=4,
        situations=8,
        names=16,
        hidden=4,
    )
    toy_net = Net(toy_ship_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    toy_net.add_room_links()
    toy_net.add_route_distance()
    toy_net.add_repair_crew()
    toy_net.add_center_rooms()
    toy_net.add_oxygen_response()
    with pytest.raises(ValueError, match="missing ship combat fields"):
        toy_net.add_split_critic()
    with pytest.raises(ValueError, match="requires ship readout"):
        Net(toy_ship_schema, width=16, layers=1, heads=2, readout="mean").state_combat_mask(None)

    torch.manual_seed(2026)
    v8_net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    with pytest.raises(ValueError, match="requires oxygen response"):
        v8_net.add_split_critic()
    v8_net.add_oxygen_response()

    # Build 6 frames covering peaceful, non-hostile ship, destroyed ship, hostile ship, boarders-only, and jumping.
    encoded_frames = []
    expected_combat = []
    for idx, (has_enemy, hostile, destroyed, intruder, jumping) in enumerate(
        (
            (False, False, False, False, False),
            (True, False, False, False, False),
            (True, True, True, False, False),
            (True, True, False, False, False),
            (False, False, False, True, False),
            (True, True, False, True, True),
        )
    ):
        raw = copy.deepcopy(base_raw)
        if has_enemy:
            raw["enemy"] = copy.deepcopy(fight_state(3)["enemy"])
            raw["enemy"]["hostile"] = hostile
            raw["enemy"]["destroyed"] = destroyed
        obs = visible.mask(raw)
        obs["player"]["intruder_alert"] = intruder
        obs["player"]["jumping"] = jumping
        expected_combat.append(fullgame_value.state_combat(obs))
        offers = candidates.candidates(obs) or [{"type": "advance_short"}]
        fr = encode.encode_decision(obs, offers, bundle, schema=ftl_schema).frame
        hidden_vec = np.linspace(-2.0, 3.0, ftl_schema.hidden, dtype=np.float32) * (idx + 1)
        hidden_vec[0] = float(has_enemy)
        encoded_frames.append(dataclasses.replace(fr, hidden=hidden_vec))

    assert expected_combat == [False, False, False, True, True, False]
    seen = see(encoded_frames, ftl_schema)
    hidden = hide(encoded_frames, ftl_schema)

    scores_before = v8_net.scores(seen).detach().clone()
    rng_before = torch.get_rng_state()
    v8_net.add_split_critic()
    assert torch.equal(torch.get_rng_state(), rng_before), "add_split_critic must consume zero global RNG draws"
    with pytest.raises(ValueError, match="only be added once"):
        v8_net.add_split_critic()

    assert v8_net.split_critic is True
    assert v8_net.state_combat_mask(seen).tolist() == expected_combat
    assert torch.equal(v8_net.scores(seen), scores_before), "add_split_critic must leave picker scores bit-identical"

    # NaN in non-ship records never poisons state_combat_mask; UNKNOWN or non-boolean ship flags raise ValueError.
    non_ship = seen.present & (seen.kinds != v8_net.player_ship_kind) & (seen.kinds != v8_net.enemy_ship_kind)
    poisoned_vals = seen.values.clone()
    poisoned_vals[non_ship] = float("nan")
    assert v8_net.state_combat_mask(dataclasses.replace(seen, values=poisoned_vals)).tolist() == expected_combat

    jump_idx, _, hostile_idx, _ = v8_net._resolve_combat_fields()
    bad_ps_states = seen.states.clone()
    bad_ps_states[seen.present & (seen.kinds == v8_net.player_ship_kind), jump_idx] = UNKNOWN
    with pytest.raises(ValueError, match="player_ship combat flags"):
        v8_net.state_combat_mask(dataclasses.replace(seen, states=bad_ps_states))

    bad_es_vals = seen.values.clone()
    bad_es_vals[seen.present & (seen.kinds == v8_net.enemy_ship_kind), hostile_idx] = 2.0
    with pytest.raises(ValueError, match="enemy_ship combat flags"):
        v8_net.state_combat_mask(dataclasses.replace(seen, values=bad_es_vals))

    # Exact 0.0 initial outputs across all entry points on both combat and macro frames.
    zeros = torch.zeros(len(encoded_frames))
    with torch.no_grad():
        assert torch.equal(v8_net.expect(seen), zeros)
        assert torch.equal(v8_net.grade(seen, hidden), zeros)
        pv = v8_net.policy_and_values(seen, hidden)
        assert torch.equal(pv.log_p, scores_before)
        assert torch.equal(pv.expected, zeros) and torch.equal(pv.graded, zeros)
        sc_fwd, ex_fwd, gr_fwd = v8_net(seen, hidden)
        assert torch.equal(sc_fwd, scores_before)
        assert torch.equal(ex_fwd, zeros) and torch.equal(gr_fwd, zeros)

    # Disjoint and complete 4-part parameter partition.
    groups = v8_net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    all_ids = {id(p) for p in v8_net.parameters()}
    assert set().union(*ids_by_group) == all_ids
    assert sum(len(g) for g in groups) == len(list(v8_net.parameters()))
    assert {id(p) for p in v8_net.expected_macro.parameters()} <= {id(p) for p in groups.v_a_head}
    assert {id(p) for p in (*v8_net.told_macro.parameters(), *v8_net.graded_macro.parameters())} <= {
        id(p) for p in groups.grader
    }

    # Checkpoint v9 metadata & tamper rejection.
    ckpt_v9 = model.checkpoint(v8_net)
    assert ckpt_v9["version"] == model.SPLIT_CRITIC_VERSION == 9
    assert ckpt_v9["split_critic"] is True
    for bad in (
        {"version": 8},
        {"split_critic": False},
        {"split_critic": 1},
        {"oxygen_response": False},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(ckpt_v9 | bad, ftl_schema, priors=bundle)
    with pytest.raises(ValueError, match="split critic"):
        model.restore({k: v for k, v in ckpt_v9.items() if k != "split_critic"}, ftl_schema, priors=bundle)

    # Multiple PPO updates at picker rate=3e-5 and grader_rate=3e-4: changing hidden state and target_b
    # moves both combat and macro grader heads while keeping picker weights, optimizer state, scores,
    # and expect bit-identical.
    packed_a = tuple(layout.pack_frame(f) for f in encoded_frames)
    packed_b = tuple(layout.pack_frame(dataclasses.replace(f, hidden=f.hidden * -50.0 + 17.0)) for f in encoded_frames)
    picks = torch.zeros(len(encoded_frames), dtype=torch.long)
    init_logs = scores_before[:, 0].detach()
    fixed_adv = torch.tensor([-0.8, 0.4, -0.2, 1.1, -0.9, 0.5])
    fixed_ta = torch.tensor([-0.3, 0.2, 0.1, 0.85, -1.0, 0.4])
    tb_1 = torch.tensor([-0.4, 0.3, 0.05, 0.9, -1.0, 0.35])
    tb_2 = torch.tensor([12.0, -9.0, 7.5, -4.0, 8.0, -11.0])
    settings = ppo.Settings(
        rate=3e-5,
        grader_rate=3e-4,
        epochs=2,
        batches=2,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=3,
    )

    def run_arm(packed, target_b):
        arm_net = copy.deepcopy(v8_net)
        arm_opt = ppo.optimizers(arm_net, settings.rate, grader_rate=settings.grader_rate)
        assert arm_opt.picker.param_groups[0]["lr"] == 3e-5
        assert arm_opt.grader.param_groups[0]["lr"] == 3e-4
        batch = types_batch(packed, ftl_schema, picks, init_logs)
        gen = torch.Generator().manual_seed(99)
        for _ in range(3):
            ppo.update_targets(arm_net, arm_opt, batch, settings, gen, fixed_adv, fixed_ta, target_b)
        return arm_net, arm_opt

    def types_batch(packed, sch, p_t, l_t):
        return ppo.Collected(
            seen=model.PackedSeen(packed, sch),
            hidden=model.PackedHidden(packed, sch),
            picks=p_t,
            logs=l_t,
            expected=torch.zeros(len(packed)),
            last_expected=torch.zeros(1),
            values=torch.zeros(len(packed)),
            rewards=torch.zeros(len(packed), 1),
            ends=torch.ones(len(packed), 1, dtype=torch.bool),
            last=torch.zeros(1),
            finished=(),
        )

    net_1, opt_1 = run_arm(packed_a, tb_1)
    net_2, opt_2 = run_arm(packed_b, tb_2)
    for p1, p2 in zip(net_1.picker(), net_2.picker(), strict=True):
        assert torch.equal(p1.view(torch.uint8), p2.view(torch.uint8))
        for k, v1 in opt_1.picker.state[p1].items():
            v2 = opt_2.picker.state[p2][k]
            assert torch.equal(v1.reshape(-1).view(torch.uint8), v2.reshape(-1).view(torch.uint8))
    with torch.no_grad():
        assert torch.equal(net_1.scores(seen), net_2.scores(seen))
        assert torch.equal(net_1.expect(seen), net_2.expect(seen))
        assert (net_1.expect(seen)[expected_combat].abs() > 0).all()
        assert (net_1.expect(seen)[[not c for c in expected_combat]].abs() > 0).all()
        g1_a = net_1.grade(seen, hidden)
        g1_b = net_1.grade(seen, dataclasses.replace(hidden, values=hidden.values * -50.0 + 17.0))
        g2_a = net_2.grade(seen, hidden)
        assert (g1_a.abs() > 0).all()
        assert not torch.allclose(g1_a, g1_b)
        assert not torch.allclose(g1_a, g2_a)

    ckpt_path = tmp_path / "split_v9.pt"
    model.save_checkpoint(net_1, ckpt_path)
    restored = model.load_checkpoint(ckpt_path, ftl_schema, priors=bundle)
    assert restored.split_critic is True
    with torch.no_grad():
        assert torch.equal(restored.scores(seen), net_1.scores(seen))
        assert torch.equal(restored.expect(seen), net_1.expect(seen))
        assert torch.equal(restored.grade(seen, hidden), net_1.grade(seen, hidden))


def test_v11_atmosphere_safety_param_groups_and_seen_meta():
    from test_fullgame import synthetic_bundle

    from learn import encode

    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()

    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    assert sum(len(g) for g in groups) == len(list(net.parameters()))
    assert {id(p) for p in net.atmosphere_safety.parameters()} <= {id(p) for p in groups.policy_head}
    assert {id(p) for p in net.picker()} | {id(p) for p in net.grader()} == {id(p) for p in net.parameters()}

    ckpt = model.checkpoint(net)
    assert ckpt["version"] == model.ATMOSPHERE_SAFETY_VERSION == 11
    assert ckpt["atmosphere_safety"] is True
    assert "bounded_safety" not in ckpt and "burning_sound_id" not in ckpt
    restored = model.restore(ckpt, ftl_schema, priors=bundle)
    assert restored.atmosphere_safety is not None and restored.bounded_safety is False
    for k, v in net.state_dict().items():
        assert torch.equal(restored.state_dict()[k], v)


def test_v12_bounded_safety_param_groups_and_no_priors_restore():
    from test_fullgame import synthetic_bundle

    from learn import encode

    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    digest_before = ftl_schema.digest()
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()

    rng = torch.random.get_rng_state()
    net.add_bounded_safety(priors=bundle)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ftl_schema.digest() == digest_before
    assert net.bounded_safety is True
    assert net.burning_sound_id == bundle.lookup("sound", "burning")
    assert net.bound_cap == 1.0

    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    assert sum(len(g) for g in groups) == len(list(net.parameters()))
    assert {id(p) for p in net.exit_sector_map.parameters()} <= {id(p) for p in groups.policy_head}
    assert {id(p) for p in net.picker()} | {id(p) for p in net.grader()} == {id(p) for p in net.parameters()}

    ckpt = model.checkpoint(net)
    assert ckpt["version"] == model.BOUNDED_SAFETY_VERSION == 12
    assert ckpt["bounded_safety"] is True
    assert ckpt["burning_sound_id"] == bundle.lookup("sound", "burning")
    restored = model.restore(ckpt, ftl_schema, priors=bundle)
    assert restored.bounded_safety is True and restored.burning_sound_id == net.burning_sound_id
    for k, v in net.state_dict().items():
        assert torch.equal(restored.state_dict()[k], v)

    # Restore without priors using explicit burning_sound_id on a bundle-less schema.
    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    plain_net = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    plain_net.add_room_links()
    plain_net.add_route_distance()
    plain_net.add_repair_crew()
    plain_net.add_center_rooms()
    plain_net.add_oxygen_response()
    plain_net.add_split_critic()
    plain_net.add_crew_survival()
    plain_net.add_atmosphere_safety()
    plain_net.add_bounded_safety(burning_sound_id=7)
    plain_ckpt = model.checkpoint(plain_net)
    plain_restored = model.restore(plain_ckpt, plain_schema)
    assert plain_restored.bounded_safety is True and plain_restored.burning_sound_id == 7
    for k, v in plain_net.state_dict().items():
        assert torch.equal(plain_restored.state_dict()[k], v)


def test_v13_combat_readiness_param_groups_and_no_priors_restore():
    from test_fullgame import synthetic_bundle

    from learn import encode

    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    digest_before = ftl_schema.digest()
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()
    net.add_bounded_safety(priors=bundle)

    rng = torch.random.get_rng_state()
    net.add_combat_readiness()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ftl_schema.digest() == digest_before
    assert net.combat_readiness is True
    assert net.spare_power is not None and net.waste_guard is not None

    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    assert sum(len(g) for g in groups) == len(list(net.parameters()))
    pol_ids = {id(p) for p in groups.policy_head}
    assert {id(p) for p in net.spare_power.parameters()} <= pol_ids
    assert {id(p) for p in net.waste_guard.parameters()} <= pol_ids
    assert {id(p) for p in net.picker()} | {id(p) for p in net.grader()} == {id(p) for p in net.parameters()}

    ckpt = model.checkpoint(net)
    assert ckpt["version"] == model.COMBAT_READINESS_VERSION == 13
    assert ckpt["combat_readiness"] is True and ckpt["bounded_safety"] is True
    assert ckpt["burning_sound_id"] == bundle.lookup("sound", "burning")
    restored = model.restore(ckpt, ftl_schema, priors=bundle)
    assert restored.combat_readiness is True and restored.bounded_safety is True
    assert restored.burning_sound_id == net.burning_sound_id
    for k, v in net.state_dict().items():
        assert torch.equal(restored.state_dict()[k], v)

    # Restore without priors using explicit burning_sound_id on a bundle-less schema.
    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    plain_net = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    plain_net.add_room_links()
    plain_net.add_route_distance()
    plain_net.add_repair_crew()
    plain_net.add_center_rooms()
    plain_net.add_oxygen_response()
    plain_net.add_split_critic()
    plain_net.add_crew_survival()
    plain_net.add_atmosphere_safety()
    plain_net.add_bounded_safety(burning_sound_id=7)
    plain_net.add_combat_readiness()
    plain_ckpt = model.checkpoint(plain_net)
    assert plain_ckpt["version"] == 13 and plain_ckpt["combat_readiness"] is True
    plain_restored = model.restore(plain_ckpt, plain_schema)
    assert plain_restored.combat_readiness is True and plain_restored.burning_sound_id == 7
    for k, v in plain_net.state_dict().items():
        assert torch.equal(plain_restored.state_dict()[k], v)


def _lineage_tables():
    from ftlenv import visible

    from tests.test_visible import situated

    tables = objects()
    obs = visible.mask(situated())
    for ns, items in (
        ("player_ships", [obs["player"]["name"]]),
        ("enemy_ships", ["Box"]),
        ("items", ["fuel", "missiles", "drones"]),
        ("crew", ["human"]),
    ):
        tables[ns].update({k: {"cost": 45} for k in items})
    tables["systems"].update({k: {"cost": 100, "startPower": 2} for k in ("system0", "system3", "doors")})
    for ns, key, cost in (
        ("weapons", "LASER_BURST_2", 200),
        ("weapons", "MISSILES_1", 20),
        ("augments", "SCRAP_COLLECTOR", 18),
    ):
        tables[ns][key] = {"cost": cost}
    tables["sectors"]["sectors"].update({s["type"]: {} for s in (obs["map"]["sectors"] or ()) if s["type"]})
    return tables


def _add_v12_stack(net, priors):
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()
    net.add_bounded_safety(priors=priors)


def test_parent_bundle_lineage_restore_base_v12_and_v13():
    from ftlenv import candidates, visible

    from learn import encode
    from learn import priors as priors_mod
    from tests.test_visible import situated

    ppo.pin()
    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child_tables["text_en"].update(no_time="Silver lantern", intruder_energy="Quartz beacon")
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    assert child.parent_bundle_id == parent.bundle_id
    assert child.matrix_sha256 == parent.matrix_sha256
    assert child.lookup("sound", "burning") == parent.lookup("sound", "burning")

    parent_schema = encode.schema(parent, hidden=27)
    child_schema = encode.schema(child, hidden=27)

    obs = visible.mask(situated())
    offers = candidates.candidates(obs) or [{"type": "advance_short"}]
    hidden_vec = np.linspace(-1.5, 2.0, 27, dtype=np.float32)
    parent_frame = dataclasses.replace(
        encode.encode_decision(obs, offers, parent, schema=parent_schema).frame,
        hidden=hidden_vec,
    )
    child_frame = dataclasses.replace(
        encode.encode_decision(obs, offers, child, schema=child_schema).frame,
        hidden=hidden_vec,
    )
    parent_seen, parent_hidden = see([parent_frame], parent_schema), hide([parent_frame], parent_schema)
    child_seen, child_hidden = see([child_frame], child_schema), hide([child_frame], child_schema)

    def assert_identical(orig_net, restored_net):
        assert restored_net.schema == child_schema
        assert restored_net.matrix_sha256 == child.matrix_sha256
        assert torch.equal(restored_net.static_table, orig_net.static_table)
        for key, tensor in orig_net.state_dict().items():
            assert torch.equal(restored_net.state_dict()[key], tensor), key
        with torch.no_grad():
            orig_pv = orig_net.policy_and_values(parent_seen, parent_hidden)
            rest_pv = restored_net.policy_and_values(child_seen, child_hidden)
            for orig_out, rest_out in zip(orig_pv, rest_pv, strict=True):
                assert torch.equal(orig_out, rest_out)

    # Base (v3) checkpoint restores cleanly from parent bundle into append-only child bundle.
    torch.manual_seed(101)
    base_net = Net(parent_schema, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    with torch.no_grad():
        base_net.static_projection.weight.fill_(0.25)
    base_restored = model.restore(model.checkpoint(base_net), child_schema, priors=child)
    assert_identical(base_net, base_restored)

    # v12 bounded_safety checkpoint restores cleanly and upgrades to v13 identically.
    torch.manual_seed(102)
    v12_net = Net(parent_schema, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(v12_net, parent)
    v12_restored = model.restore(model.checkpoint(v12_net), child_schema, priors=child)
    assert v12_restored.bounded_safety is True
    assert v12_restored.burning_sound_id == child.lookup("sound", "burning")
    assert_identical(v12_net, v12_restored)

    # v13 combat_readiness checkpoint restores cleanly into append-only child bundle.
    v12_net.add_combat_readiness()
    v12_restored.add_combat_readiness()
    assert_identical(v12_net, v12_restored)
    v13_restored = model.restore(model.checkpoint(v12_net), child_schema, priors=child)
    assert v13_restored.combat_readiness is True and v13_restored.bounded_safety is True
    assert_identical(v12_net, v13_restored)

    # Automatic two-pass legacy-v1 -> v2 child bundle also restores historical v1 checkpoints cleanly.
    auto_v2 = build_from_objects(child_tables, sounds=sounds, capacity=256)
    auto_v2_schema = encode.schema(auto_v2, hidden=27)
    assert auto_v2.parent_bundle_id is not None
    v1_payload = model.checkpoint(v12_net) | {
        "bundle_id": auto_v2.parent_bundle_id,
        "schema_digest": dataclasses.replace(auto_v2_schema, bundle=auto_v2.parent_bundle_id).digest(),
    }
    auto_restored = model.restore(v1_payload, auto_v2_schema, priors=auto_v2)
    assert auto_restored.schema == auto_v2_schema
    assert auto_restored.combat_readiness is True
    for key, tensor in v12_net.state_dict().items():
        assert torch.equal(auto_restored.state_dict()[key], tensor), key


def test_parent_bundle_lineage_rejects_invalid_cases():
    from learn import encode
    from learn import priors as priors_mod

    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    parent_schema = encode.schema(parent, hidden=27)

    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child_tables["text_en"].update(no_time="Silver lantern")
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    child_schema = encode.schema(child, hidden=27)

    torch.manual_seed(103)
    net = Net(parent_schema, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(net, parent)
    payload = model.checkpoint(net)

    # 1. Forged / unrelated bundle_id (even with matching forged schema_digest).
    forged_id = "0" * 64
    forged_payload = payload | {
        "bundle_id": forged_id,
        "schema_digest": dataclasses.replace(child_schema, bundle=forged_id).digest(),
    }
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(forged_payload, child_schema, priors=child)

    # 2. Changed matrix_sha256 in child bundle (nonzero static features added).
    mutated_tables = copy.deepcopy(child_tables)
    mutated_tables["weapons"]["AmberBeam"] = {"damage": 3, "type": "BEAM"}
    mutated_child = build_from_objects(mutated_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    assert mutated_child.matrix_sha256 != parent.matrix_sha256
    mutated_schema = encode.schema(mutated_child, hidden=27)
    with pytest.raises(ValueError, match="priors mismatch"):
        model.restore(payload, mutated_schema, priors=mutated_child)

    # 3. Retired vocab entry (active=False), even when matrix_sha256 is unchanged.
    retired_tables = copy.deepcopy(parent_tables)
    retired_tables["events"]["events"]["left"]["text"] = None
    retired_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    retired_child = build_from_objects(retired_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    assert retired_child.matrix_sha256 == parent.matrix_sha256
    assert any(not entry["active"] for entry in retired_child.manifest["vocab"])
    retired_schema = encode.schema(retired_child, hidden=27)
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, retired_schema, priors=retired_child)

    # 4. Changed schema.fields or schema.hidden.
    changed_fields = (child_schema.fields[0] + ("extra_field",), *child_schema.fields[1:])
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, dataclasses.replace(child_schema, fields=changed_fields), priors=child)
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, dataclasses.replace(child_schema, hidden=28), priors=child)

    # 5. Mismatched (schema.bundle, priors.bundle_id), missing priors, or capacity mismatch.
    with pytest.raises(ValueError, match="priors mismatch"):
        model.restore(payload, parent_schema, priors=child)
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, child_schema, priors=parent)
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, child_schema, priors=None)
    bigger_child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=260)
    bigger_schema = encode.schema(bigger_child, hidden=27)
    with pytest.raises(ValueError, match="schema mismatch"):
        model.restore(payload, bigger_schema, priors=bigger_child)

    # 6. Tampered priors fails verify() immediately before lineage check.
    damaged = child.matrix.copy()
    damaged[0, 0] = 1.0
    damaged.flags.writeable = False
    with pytest.raises(ValueError, match="matrix contents"):
        model.restore(payload, child_schema, priors=dataclasses.replace(child, matrix=damaged))


def test_v14_tactical_routing_enemy_links_leaky_relu_macro_mask_groups_and_lineage():
    from ftlenv import candidates, visible
    from test_fullgame import synthetic_bundle

    from learn import encode
    from learn import priors as priors_mod
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    digest_before = ftl_schema.digest()

    torch.manual_seed(1401)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net, bundle)
    with pytest.raises(ValueError, match="requires combat readiness"):
        net.add_tactical_routing()
    net.add_combat_readiness()
    for head in (net.expected, net.expected_macro, net.graded, net.graded_macro):
        assert isinstance(head[1], torch.nn.ReLU)

    # Non-split grader_groups vs split grader_groups.
    plain_net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    c_plain, m_plain = plain_net.grader_groups()
    assert m_plain == [] and {id(p) for p in c_plain} == {id(p) for p in plain_net.grader()}

    # Zero RNG draws, schema digest untouched, single attachment.
    rng = torch.random.get_rng_state()
    net.add_tactical_routing()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ftl_schema.digest() == digest_before
    assert net.tactical_routing is True
    assert set(net.enemy_room_links) == set(model.ENEMY_ROOM_CHILDREN)
    assert all(torch.equal(p, torch.zeros_like(p)) for p in net.enemy_room_links.values())
    with pytest.raises(ValueError, match="only be added once"):
        net.add_tactical_routing()

    # Critic LeakyReLU(0.01) replaces ReLU with exact same state_dict keys and non-zero negative slope.
    for head in (net.expected, net.expected_macro, net.graded, net.graded_macro):
        assert isinstance(head[1], torch.nn.LeakyReLU)
        assert head[1].negative_slope == pytest.approx(0.01)
    probe_in = torch.tensor([-2.0, 3.0], requires_grad=True)
    probe_out = net.graded[1](probe_in)
    assert probe_out.tolist() == pytest.approx([-0.02, 3.0])
    probe_out.sum().backward()
    assert probe_in.grad.tolist() == pytest.approx([0.01, 1.0])

    # param_groups and grader_groups strict disjointness & full coverage.
    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    bb_ids = {id(p) for p in groups.backbone}
    pol_ids = {id(p) for p in groups.policy_head}
    assert {id(p) for p in net.enemy_room_links.parameters()} <= bb_ids
    for head in (net.fire_vent, net.medbay_power, net.pre_jump_readiness, net.explore_routing):
        assert {id(p) for p in head.parameters()} <= pol_ids
    c_grd, m_grd = net.grader_groups()
    assert {id(p) for p in c_grd}.isdisjoint({id(p) for p in m_grd})
    assert {id(p) for p in c_grd} | {id(p) for p in m_grd} == {id(p) for p in net.grader()}
    assert {id(p) for p in c_grd} == {id(p) for p in (*net.told.parameters(), *net.graded.parameters())}
    assert {id(p) for p in m_grd} == {id(p) for p in (*net.told_macro.parameters(), *net.graded_macro.parameters())}

    # Enemy room links + enemy_system centering math & permutation invariance on a combat frame.
    obs_cb = visible.mask(situated(enemy=ship(name="Box")))
    obs_cb["enemy"]["hostile"] = True
    obs_cb["enemy"]["destroyed"] = False
    obs_cb["enemy"]["rooms"] = [
        {
            "id": 0,
            "x": 0,
            "y": 0,
            "w": 35,
            "h": 35,
            "system": 0,
            "visible": True,
            "oxygen": 26,
            "fires": 0,
            "breaches": 0,
        },
        {
            "id": 1,
            "x": 35,
            "y": 0,
            "w": 35,
            "h": 35,
            "system": 3,
            "visible": True,
            "oxygen": 26,
            "fires": 0,
            "breaches": 0,
        },
        {
            "id": 2,
            "x": 70,
            "y": 0,
            "w": 35,
            "h": 35,
            "system": None,
            "visible": True,
            "oxygen": 26,
            "fires": 0,
            "breaches": 0,
        },
    ]
    obs_cb["enemy"]["systems"] = [
        {
            "id": 0,
            "room": 0,
            "power": 2,
            "capacity": 2,
            "name": "system0",
            "condition": "ok",
            "ioned": False,
            "hacked": False,
        },
        {
            "id": 3,
            "room": 1,
            "power": 2,
            "capacity": 2,
            "name": "system3",
            "condition": "damaged",
            "ioned": False,
            "hacked": False,
        },
    ]
    offers_cb = [{"type": "advance_event"}]
    f_cb = dataclasses.replace(
        encode.encode_decision(obs_cb, offers_cb, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    seen_cb = see([f_cb], ftl_schema)

    with torch.no_grad():
        net.enemy_room_links["enemy_system"].copy_(torch.eye(16))
        own = torch.randn(1, seen_cb.kinds.shape[1], 16)
        base_rec = torch.zeros_like(own)
        linked = net._link_enemy_rooms(seen_cb, own, base_rec)
        er_kind = ftl_schema.kind("enemy_room")
        es_kind = ftl_schema.kind("enemy_system")
        er_rows = [r for r in range(len(f_cb.kinds)) if f_cb.kinds[r] == er_kind]
        es_rows = [r for r in range(len(f_cb.kinds)) if f_cb.kinds[r] == es_kind]
        assert len(er_rows) == 3 and len(es_rows) == 2
        # Total enemy_system message sum across all 3 enemy rooms equals sum of the 2 enemy_system embeddings!
        torch.testing.assert_close(linked[0, er_rows].sum(dim=0), own[0, es_rows].sum(dim=0), atol=1e-5, rtol=1e-5)
        # Difference between the 2 equipped enemy rooms is preserved exactly!
        owner0, owner1 = int(f_cb.owners[es_rows[0]]), int(f_cb.owners[es_rows[1]])
        torch.testing.assert_close(
            linked[0, owner0] - linked[0, owner1], own[0, es_rows[0]] - own[0, es_rows[1]], atol=1e-5, rtol=1e-5
        )
        # Empty enemy room receives even = mass / 3 (distinct from both equipped rooms)!
        empty_er = next(r for r in er_rows if r not in (owner0, owner1))
        torch.testing.assert_close(linked[0, empty_er], own[0, es_rows].sum(dim=0) / 3.0, atol=1e-5, rtol=1e-5)

        # Record permutation invariance of read() with non-zero enemy_room_links.
        prng = np.random.default_rng(1414)
        rec_perm = prng.permutation(len(f_cb.kinds))
        inv = np.empty_like(rec_perm)
        inv[rec_perm] = np.arange(len(rec_perm))
        remap = lambda refs: np.where(refs >= 0, inv[np.maximum(refs, 0)], refs)  # noqa: E731 - local test helper
        f_perm = dataclasses.replace(
            f_cb,
            kinds=f_cb.kinds[rec_perm],
            names=f_cb.names[rec_perm],
            owners=remap(f_cb.owners[rec_perm]),
            values=f_cb.values[rec_perm],
            states=f_cb.states[rec_perm],
            first=remap(f_cb.first),
            second=remap(f_cb.second),
        )
        _, whole_orig = net.read(seen_cb)
        _, whole_perm = net.read(see([f_perm], ftl_schema))
        torch.testing.assert_close(whole_perm, whole_orig, atol=1e-5, rtol=1e-5)

    # Clean V_macro_B input: es_vec zeroed on macro frames, active on combat frames, told_macro still active!
    with torch.no_grad():
        for head in (net.graded, net.graded_macro):
            head[-1].weight.fill_(0.5)
            head[-1].bias.fill_(0.1)
    obs_macro_dead = copy.deepcopy(obs_cb)
    obs_macro_dead["enemy"]["destroyed"] = True
    f_macro = dataclasses.replace(
        encode.encode_decision(obs_macro_dead, offers_cb, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    seen_pair = see([f_cb, f_macro], ftl_schema)
    hidden_pair = hide([f_cb, f_macro], ftl_schema)
    _, whole_pair = net.read(seen_pair)
    whole_es_perturbed = whole_pair.clone()
    whole_es_perturbed[:, net.width : 2 * net.width] += 10.0
    combat_flags = net.state_combat_mask(seen_pair)
    assert combat_flags.tolist() == [True, False]
    with torch.no_grad():
        g_orig = net._grade_split(whole_pair, hidden_pair, combat_flags)
        g_pert = net._grade_split(whole_es_perturbed, hidden_pair, combat_flags)
        # Macro frame [1] is 100% invariant to es_vec perturbation; combat frame [0] changes!
        assert torch.equal(g_orig[1], g_pert[1])
        assert not torch.equal(g_orig[0], g_pert[0])
        # Hidden values still reach V_macro_B through told_macro!
        g_neg_h = net._grade_split(
            whole_pair, dataclasses.replace(hidden_pair, values=-hidden_pair.values), combat_flags
        )
        assert not torch.equal(g_orig[1], g_neg_h[1])

    # Checkpoint v14 roundtrip with priors, bundle-less, and parent-bundle lineage restore.
    ckpt_v14 = model.checkpoint(net)
    assert ckpt_v14["version"] == model.TACTICAL_ROUTING_VERSION == 14
    assert ckpt_v14["tactical_routing"] is True and ckpt_v14["combat_readiness"] is True
    restored_v14 = model.restore(ckpt_v14, ftl_schema, priors=bundle)
    assert restored_v14.tactical_routing is True
    for k, v in net.state_dict().items():
        assert torch.equal(restored_v14.state_dict()[k], v)

    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    pnet = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    for fn in (
        pnet.add_room_links,
        pnet.add_route_distance,
        pnet.add_repair_crew,
        pnet.add_center_rooms,
        pnet.add_oxygen_response,
        pnet.add_split_critic,
        pnet.add_crew_survival,
        pnet.add_atmosphere_safety,
    ):
        fn()
    pnet.add_bounded_safety(burning_sound_id=7)
    pnet.add_combat_readiness()
    pnet.add_tactical_routing()
    p_rest = model.restore(model.checkpoint(pnet), plain_schema)
    assert p_rest.tactical_routing is True and p_rest.burning_sound_id == 7

    # Parent-bundle lineage restore for v14.
    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    p_sch, c_sch = encode.schema(parent, hidden=27), encode.schema(child, hidden=27)
    parent_v14 = Net(p_sch, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(parent_v14, parent)
    parent_v14.add_combat_readiness()
    parent_v14.add_tactical_routing()
    child_v14 = model.restore(model.checkpoint(parent_v14), c_sch, priors=child)
    assert child_v14.tactical_routing is True and child_v14.schema == c_sch
    for k, v in parent_v14.state_dict().items():
        assert torch.equal(child_v14.state_dict()[k], v)
    obs_lin = visible.mask(situated())
    offers_lin = candidates.candidates(obs_lin) or [{"type": "advance_short"}]
    f_p = encode.encode_decision(obs_lin, offers_lin, parent, schema=p_sch).frame
    f_c = encode.encode_decision(obs_lin, offers_lin, child, schema=c_sch).frame
    with torch.no_grad():
        assert torch.equal(parent_v14.scores(see([f_p], p_sch)), child_v14.scores(see([f_c], c_sch)))


def test_v15_fleet_safe_routing_groups_zero_rng_macro_b_hidden_zeroing_and_lineage():
    from ftlenv import candidates, visible
    from test_fullgame import synthetic_bundle

    from learn import encode
    from learn import priors as priors_mod
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    digest_before = ftl_schema.digest()

    # Verify bundle-less fullgame schema digest is untouched (strict zero-schema-change invariant).
    base_schema = encode.schema(None, hidden=27)
    assert base_schema.digest() == "433dae4fbc6b2d473d3aebbf318f3a3a5680a3cf2f59a8c1d1cf2dde902ecaeb"

    torch.manual_seed(1501)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net, bundle)
    net.add_combat_readiness()
    with pytest.raises(ValueError, match="requires tactical routing"):
        net.add_fleet_safe_routing()
    net.add_tactical_routing()

    # Zero RNG draws, schema digest untouched, single attachment, exact re-centered biases.
    rng = torch.random.get_rng_state()
    net.add_fleet_safe_routing()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ftl_schema.digest() == digest_before
    assert net.fleet_safe_routing is True
    assert torch.equal(net.fleet_avoid.weight, torch.zeros_like(net.fleet_avoid.weight))
    assert net.fleet_avoid.bias.tolist() == pytest.approx([-math.log(8)])
    assert net.pre_jump_readiness.bias.tolist() == pytest.approx([-math.log(4)])
    assert net.explore_routing.bias.tolist() == pytest.approx([math.log(2), math.log(4)])
    with pytest.raises(ValueError, match="only be added once"):
        net.add_fleet_safe_routing()

    # param_groups and grader_groups strict disjointness & full coverage (fleet_avoid in policy_head).
    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    pol_ids = {id(p) for p in groups.policy_head}
    assert {id(p) for p in net.fleet_avoid.parameters()} <= pol_ids
    c_grd, m_grd = net.grader_groups()
    assert {id(p) for p in c_grd}.isdisjoint({id(p) for p in m_grd})
    assert {id(p) for p in c_grd} | {id(p) for p in m_grd} == {id(p) for p in net.grader()}

    # V_macro_B zeroes BOTH es_vec AND told_m/told on ~combat while preserving full hidden -> V_combat_B on combat!
    with torch.no_grad():
        for head in (net.graded, net.graded_macro):
            head[-1].weight.fill_(0.5)
            head[-1].bias.fill_(0.1)
    obs_cb = visible.mask(situated(enemy=ship(name="Box")))
    obs_cb["enemy"]["hostile"] = True
    obs_cb["enemy"]["destroyed"] = False
    obs_macro_dead = copy.deepcopy(obs_cb)
    obs_macro_dead["enemy"]["destroyed"] = True
    offers = [{"type": "advance_event"}]
    f_cb = dataclasses.replace(
        encode.encode_decision(obs_cb, offers, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    f_macro = dataclasses.replace(
        encode.encode_decision(obs_macro_dead, offers, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    seen_pair = see([f_cb, f_macro], ftl_schema)
    hidden_pair = hide([f_cb, f_macro], ftl_schema)
    _, whole_pair = net.read(seen_pair)
    combat_flags = net.state_combat_mask(seen_pair)
    assert combat_flags.tolist() == [True, False]

    whole_es_pert = whole_pair.clone()
    whole_es_pert[:, net.width : 2 * net.width] += 10.0
    whole_ps_pert = whole_pair.clone()
    whole_ps_pert[:, : net.width] += 10.0
    hidden_neg = dataclasses.replace(hidden_pair, values=-hidden_pair.values)
    hidden_untold = dataclasses.replace(hidden_pair, told=torch.zeros_like(hidden_pair.told))
    with torch.no_grad():
        g_orig = net._grade_split(whole_pair, hidden_pair, combat_flags)
        g_es = net._grade_split(whole_es_pert, hidden_pair, combat_flags)
        g_ps = net._grade_split(whole_ps_pert, hidden_pair, combat_flags)
        g_neg = net._grade_split(whole_pair, hidden_neg, combat_flags)
        g_untold = net._grade_split(whole_pair, hidden_untold, combat_flags)
        # Macro frame [1]: invariant to es_vec, hidden.values, AND hidden.told, while sensitive to ps_vec!
        assert torch.equal(g_orig[1], g_es[1])
        assert torch.equal(g_orig[1], g_neg[1])
        assert torch.equal(g_orig[1], g_untold[1])
        assert not torch.equal(g_orig[1], g_ps[1])
        # Combat frame [0]: sensitive to es_vec, hidden.values, AND hidden.told!
        assert not torch.equal(g_orig[0], g_es[0])
        assert not torch.equal(g_orig[0], g_neg[0])
        assert not torch.equal(g_orig[0], g_untold[0])

    # Structural told_macro isolation (Finding 4a): v15 NEVER calls self.told_macro on ~combat frames!
    def _forbid_told_macro(*_args):
        raise AssertionError("told_macro must not be invoked in v15")

    hook = net.told_macro.register_forward_pre_hook(_forbid_told_macro)
    try:
        with torch.no_grad():
            g_hook_mixed = net._grade_split(whole_pair, hidden_pair, combat_flags)
            assert torch.equal(g_hook_mixed, g_orig)
            seen_macro_only = see([f_macro], ftl_schema)
            hidden_nan = model.Hidden(
                values=torch.full((1, 27), float("nan")),
                told=torch.tensor([True]),
            )
            g_macro_nan = net.grade(seen_macro_only, hidden_nan)
            assert torch.isfinite(g_macro_nan).all()
            assert torch.equal(g_macro_nan[0], g_orig[1])
    finally:
        hook.remove()

    # Checkpoint v15 roundtrip preserves trained non-default biases (priors, bundle-less, parent-bundle)!
    with torch.no_grad():
        net.pre_jump_readiness.bias.fill_(-1.1)
        net.explore_routing.bias.copy_(torch.tensor([0.85, 1.55]))
        net.fleet_avoid.bias.fill_(-1.9)
    ckpt_v15 = model.checkpoint(net)
    assert ckpt_v15["version"] == model.FLEET_SAFE_ROUTING_VERSION == 15
    assert ckpt_v15["fleet_safe_routing"] is True and ckpt_v15["tactical_routing"] is True
    restored_v15 = model.restore(ckpt_v15, ftl_schema, priors=bundle)
    assert restored_v15.fleet_safe_routing is True
    for k, v in net.state_dict().items():
        assert torch.equal(restored_v15.state_dict()[k], v)

    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    pnet = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    for fn in (
        pnet.add_room_links,
        pnet.add_route_distance,
        pnet.add_repair_crew,
        pnet.add_center_rooms,
        pnet.add_oxygen_response,
        pnet.add_split_critic,
        pnet.add_crew_survival,
        pnet.add_atmosphere_safety,
    ):
        fn()
    pnet.add_bounded_safety(burning_sound_id=7)
    pnet.add_combat_readiness()
    pnet.add_tactical_routing()
    pnet.add_fleet_safe_routing()
    p_rest = model.restore(model.checkpoint(pnet), plain_schema)
    assert p_rest.fleet_safe_routing is True and p_rest.burning_sound_id == 7

    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    p_sch, c_sch = encode.schema(parent, hidden=27), encode.schema(child, hidden=27)
    parent_v15 = Net(p_sch, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(parent_v15, parent)
    parent_v15.add_combat_readiness()
    parent_v15.add_tactical_routing()
    parent_v15.add_fleet_safe_routing()
    child_v15 = model.restore(model.checkpoint(parent_v15), c_sch, priors=child)
    assert child_v15.fleet_safe_routing is True and child_v15.schema == c_sch
    for k, v in parent_v15.state_dict().items():
        assert torch.equal(child_v15.state_dict()[k], v)
    obs_lin = visible.mask(situated())
    offers_lin = candidates.candidates(obs_lin) or [{"type": "advance_short"}]
    f_p = encode.encode_decision(obs_lin, offers_lin, parent, schema=p_sch).frame
    f_c = encode.encode_decision(obs_lin, offers_lin, child, schema=c_sch).frame
    with torch.no_grad():
        assert torch.equal(parent_v15.scores(see([f_p], p_sch)), child_v15.scores(see([f_c], c_sch)))


def test_v16_survival_economy_groups_zero_rng_critics_macro_b_borrowed_and_lineage():
    from ftlenv import candidates, visible
    from test_fullgame import synthetic_bundle

    from learn import encode
    from learn import priors as priors_mod
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)
    digest_before = ftl_schema.digest()

    # Bundle-less fullgame schema digest untouched (strict zero-schema-change invariant).
    base_schema = encode.schema(None, hidden=27)
    assert base_schema.digest() == "433dae4fbc6b2d473d3aebbf318f3a3a5680a3cf2f59a8c1d1cf2dde902ecaeb"

    torch.manual_seed(1601)
    net = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net, bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    with pytest.raises(ValueError, match="requires fleet safe routing"):
        net.add_survival_economy()
    net.add_fleet_safe_routing()
    v15_ckpt = model.checkpoint(net)

    # Zero RNG draws, schema digest untouched, single attachment, exact init biases!
    rng = torch.random.get_rng_state()
    net.add_survival_economy()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert ftl_schema.digest() == digest_before
    assert net.survival_economy is True
    assert torch.equal(net.o2_rescue_kind.weight, torch.zeros_like(net.o2_rescue_kind.weight))
    assert net.o2_rescue_kind.bias.tolist() == pytest.approx([math.log(4)])
    assert torch.equal(net.economy_guidance.weight, torch.zeros_like(net.economy_guidance.weight))
    assert net.economy_guidance.bias.tolist() == pytest.approx(
        [math.log(4), -math.log(4), math.log(3), math.log(2), math.log(3)]
    )
    assert torch.equal(net.v_combat_o2_a.weight, torch.zeros_like(net.v_combat_o2_a.weight))
    assert torch.equal(net.v_combat_o2_a.bias, torch.zeros_like(net.v_combat_o2_a.bias))
    assert torch.equal(net.v_combat_o2_b.weight, torch.zeros_like(net.v_combat_o2_b.weight))
    assert torch.equal(net.v_combat_o2_b.bias, torch.zeros_like(net.v_combat_o2_b.bias))
    assert net.explore_routing.bias.tolist() == pytest.approx([math.log(3), math.log(4)])
    with pytest.raises(ValueError, match="only be added once"):
        net.add_survival_economy()

    # param_groups and grader_groups strict disjointness & full coverage!
    groups = net.param_groups()
    ids_by_group = [{id(p) for p in g} for g in groups]
    for i, left in enumerate(ids_by_group):
        for right in ids_by_group[i + 1 :]:
            assert left.isdisjoint(right)
    assert set().union(*ids_by_group) == {id(p) for p in net.parameters()}
    pol_ids = {id(p) for p in groups.policy_head}
    va_ids = {id(p) for p in groups.v_a_head}
    assert {id(p) for p in net.o2_rescue_kind.parameters()} <= pol_ids
    assert {id(p) for p in net.economy_guidance.parameters()} <= pol_ids
    assert {id(p) for p in net.v_combat_o2_a.parameters()} <= va_ids
    c_grd, m_grd = net.grader_groups()
    assert {id(p) for p in c_grd}.isdisjoint({id(p) for p in m_grd})
    assert {id(p) for p in c_grd} | {id(p) for p in m_grd} == {id(p) for p in net.grader()}
    assert {id(p) for p in net.v_combat_o2_b.parameters()} <= {id(p) for p in c_grd}

    # Build combat (O2 broken & unoccupied, Medbay broken) + macro (destroyed enemy) pair!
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
    obs_macro_dead = copy.deepcopy(obs_cb)
    obs_macro_dead["enemy"]["destroyed"] = True
    offers = [{"type": "advance_event"}]
    f_cb = dataclasses.replace(
        encode.encode_decision(obs_cb, offers, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    f_macro = dataclasses.replace(
        encode.encode_decision(obs_macro_dead, offers, bundle, schema=ftl_schema, directional_airlocks=True).frame,
        hidden=np.linspace(-1.0, 1.0, 27, dtype=np.float32),
    )
    seen_pair = see([f_cb, f_macro], ftl_schema)
    hidden_pair = hide([f_cb, f_macro], ftl_schema)
    assert seen_pair.survival_o2_feats.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]

    # V_macro_B in v16: keeps told_macro structurally uncalled & zeroed on ~combat, AND does NOT zero borrowed es_vec!
    with torch.no_grad():
        for head in (net.expected, net.expected_macro, net.graded, net.graded_macro):
            head[-1].weight.fill_(0.5)
            head[-1].bias.fill_(0.1)
    _, whole_pair = net.read(seen_pair)
    combat_flags = net.state_combat_mask(seen_pair)
    assert combat_flags.tolist() == [True, False]
    whole_es_pert = whole_pair.clone()
    whole_es_pert[:, net.width : 2 * net.width] += 10.0
    hidden_neg = dataclasses.replace(hidden_pair, values=-hidden_pair.values)
    hidden_untold = dataclasses.replace(hidden_pair, told=torch.zeros_like(hidden_pair.told))
    with torch.no_grad():
        g_orig = net._grade_split(whole_pair, hidden_pair, combat_flags, seen_pair.survival_o2_feats)
        g_es = net._grade_split(whole_es_pert, hidden_pair, combat_flags, seen_pair.survival_o2_feats)
        g_neg = net._grade_split(whole_pair, hidden_neg, combat_flags, seen_pair.survival_o2_feats)
        g_untold = net._grade_split(whole_pair, hidden_untold, combat_flags, seen_pair.survival_o2_feats)
        # Macro row [1]: invariant to hidden.values and hidden.told, BUT sensitive to es_vec (matching V_macro_A)!
        assert torch.equal(g_orig[1], g_neg[1])
        assert torch.equal(g_orig[1], g_untold[1])
        assert not torch.equal(g_orig[1], g_es[1])
        # Combat row [0]: sensitive to es_vec, hidden.values, and hidden.told!
        assert not torch.equal(g_orig[0], g_es[0])
        assert not torch.equal(g_orig[0], g_neg[0])
        assert not torch.equal(g_orig[0], g_untold[0])

    # Structural told_macro isolation still holds in v16!
    def _forbid_told_macro(*_args):
        raise AssertionError("told_macro must not be invoked in v16")

    hook = net.told_macro.register_forward_pre_hook(_forbid_told_macro)
    try:
        with torch.no_grad():
            g_hook = net._grade_split(whole_pair, hidden_pair, combat_flags, seen_pair.survival_o2_feats)
            assert torch.equal(g_hook, g_orig)
            seen_macro_only = see([f_macro], ftl_schema)
            hidden_nan = model.Hidden(values=torch.full((1, 27), float("nan")), told=torch.tensor([True]))
            g_macro_nan = net.grade(seen_macro_only, hidden_nan)
            assert torch.isfinite(g_macro_nan).all()
            assert torch.equal(g_macro_nan[0], g_orig[1])
    finally:
        hook.remove()

    # v_combat_o2_a and v_combat_o2_b affect ONLY combat rows, and all 4 helper APIs agree bit-for-bit!
    with torch.no_grad():
        s0, ea0, gb0 = net(seen_pair, hidden_pair)
        net.v_combat_o2_a.weight.copy_(torch.tensor([[-0.2, -0.3, -0.1]]))
        net.v_combat_o2_a.bias.fill_(0.05)
        net.v_combat_o2_b.weight.copy_(torch.tensor([[-0.4, -0.5, -0.2]]))
        net.v_combat_o2_b.bias.fill_(-0.05)
        s1, ea1, gb1 = net(seen_pair, hidden_pair)
        pv = net.policy_and_values(seen_pair, hidden_pair)
        assert torch.equal(s1, s0) and torch.equal(pv.log_p, s1)
        assert torch.equal(pv.expected, ea1) and torch.equal(net.expect(seen_pair), ea1)
        assert torch.equal(pv.graded, gb1) and torch.equal(net.grade(seen_pair, hidden_pair), gb1)
        assert float((ea1[0] - ea0[0]).item()) == pytest.approx(-0.55, abs=1e-6)
        assert torch.equal(ea1[1], ea0[1])  # Macro row untouched by v_combat_o2_a!
        assert float((gb1[0] - gb0[0]).item()) == pytest.approx(-1.15, abs=1e-6)
        assert torch.equal(gb1[1], gb0[1])  # Macro row untouched by v_combat_o2_b!

    # Macro-only backward produces ZERO/None gradients on v_combat_o2_a and v_combat_o2_b!
    seen_macro_only = see([f_macro], ftl_schema)
    hidden_macro_only = hide([f_macro], ftl_schema)
    net.zero_grad()
    pv_m = net.policy_and_values(seen_macro_only, hidden_macro_only)
    (pv_m.expected.sum() + pv_m.graded.sum()).backward()
    assert all(p.grad is None for p in net.v_combat_o2_a.parameters())
    assert all(p.grad is None for p in net.v_combat_o2_b.parameters())

    # Checkpoint v16 roundtrip preserves trained non-default weights (priors, bundle-less, parent-bundle) & v15 intact!
    with torch.no_grad():
        net.o2_rescue_kind.bias.fill_(1.75)
        net.economy_guidance.bias.copy_(torch.tensor([1.2, -1.1, 0.9, 0.5, 1.3]))
        net.explore_routing.bias.copy_(torch.tensor([1.25, 1.65]))
    ckpt_v16 = model.checkpoint(net)
    assert ckpt_v16["version"] == model.SURVIVAL_ECONOMY_VERSION == 16
    assert ckpt_v16["survival_economy"] is True and ckpt_v16["fleet_safe_routing"] is True
    restored_v16 = model.restore(ckpt_v16, ftl_schema, priors=bundle)
    assert restored_v16.survival_economy is True
    for k, v in net.state_dict().items():
        assert torch.equal(restored_v16.state_dict()[k], v)
    restored_v15 = model.restore(v15_ckpt, ftl_schema, priors=bundle)
    assert restored_v15.fleet_safe_routing is True and restored_v15.survival_economy is False

    # v16 restore() rejects nonfinite (NaN/Inf) weights/biases!
    for bad_key, bad_val in (("v_combat_o2_b.weight", float("nan")), ("o2_rescue_kind.bias", float("inf"))):
        bad_sd = {k: v.clone() for k, v in ckpt_v16["state_dict"].items()}
        bad_sd[bad_key].reshape(-1)[0] = bad_val
        with pytest.raises(ValueError, match="nonfinite restored parameter"):
            model.restore(ckpt_v16 | {"state_dict": bad_sd}, ftl_schema, priors=bundle)

    # buy_confirm missing from schema is rejected immediately at add_survival_economy()!
    trim_bc = layout.Schema(
        kinds=ftl_schema.kinds,
        fields=ftl_schema.fields,
        acts=tuple(a for a in ftl_schema.acts if a != "buy_confirm"),
        slots=ftl_schema.slots,
        situations=ftl_schema.situations,
        names=ftl_schema.names,
        hidden=ftl_schema.hidden,
        bundle=ftl_schema.bundle,
    )
    tnet_bc = Net(trim_bc, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(tnet_bc, bundle)
    tnet_bc.add_combat_readiness()
    tnet_bc.add_tactical_routing()
    tnet_bc.add_fleet_safe_routing()
    with pytest.raises(ValueError, match="missing survival economy actions"):
        tnet_bc.add_survival_economy()

    # buy_confirm vs buy_decline shift in Net (real encoded candidates for system store item)!
    obs_sys_buy = visible.mask(situated())
    obs_sys_buy["player"]["scrap"] = 100
    obs_sys_buy["shop"] = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 1,
        "sell": [],
        "items": [
            {
                "id": 31,
                "kind": "system",
                "page": 0,
                "name": "doors",
                "system": 8,
                "price": 60,
                "free": None,
                "left": 1,
                "available": True,
            }
        ],
    }
    bc_offers = [
        {"type": "buy", "item": 31},
        {"type": "buy", "item": 31, "confirm": True},
        {"type": "buy", "item": 31, "confirm": False},
    ]
    f_bc = encode.encode_decision(obs_sys_buy, bc_offers, bundle, schema=ftl_schema, directional_airlocks=True).frame
    seen_bc = see([f_bc], ftl_schema)
    assert seen_bc.economy_guidance_signals[0, :, 4].tolist() == [1.0, 1.0, 0.0]
    with torch.no_grad():
        s_bc_15 = restored_v15.scores(seen_bc)
        fresh_v16 = model.restore(v15_ckpt, ftl_schema, priors=bundle)
        fresh_v16.add_survival_economy()
        s_bc_16 = fresh_v16.scores(seen_bc)
    torch.testing.assert_close(
        (s_bc_16[0, 0] - s_bc_16[0, 2]) - (s_bc_15[0, 0] - s_bc_15[0, 2]), torch.tensor(math.log(3))
    )
    torch.testing.assert_close(
        (s_bc_16[0, 1] - s_bc_16[0, 2]) - (s_bc_15[0, 1] - s_bc_15[0, 2]), torch.tensor(math.log(3))
    )

    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    pnet = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    for fn in (
        pnet.add_room_links,
        pnet.add_route_distance,
        pnet.add_repair_crew,
        pnet.add_center_rooms,
        pnet.add_oxygen_response,
        pnet.add_split_critic,
        pnet.add_crew_survival,
        pnet.add_atmosphere_safety,
    ):
        fn()
    pnet.add_bounded_safety(burning_sound_id=7)
    pnet.add_combat_readiness()
    pnet.add_tactical_routing()
    pnet.add_fleet_safe_routing()
    pnet.add_survival_economy()
    p_rest = model.restore(model.checkpoint(pnet), plain_schema)
    assert p_rest.survival_economy is True and p_rest.burning_sound_id == 7

    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    p_sch, c_sch = encode.schema(parent, hidden=27), encode.schema(child, hidden=27)
    parent_v16 = Net(p_sch, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(parent_v16, parent)
    parent_v16.add_combat_readiness()
    parent_v16.add_tactical_routing()
    parent_v16.add_fleet_safe_routing()
    parent_v16.add_survival_economy()
    child_v16 = model.restore(model.checkpoint(parent_v16), c_sch, priors=child)
    assert child_v16.survival_economy is True and child_v16.schema == c_sch
    for k, v in parent_v16.state_dict().items():
        assert torch.equal(child_v16.state_dict()[k], v)
    obs_lin = visible.mask(situated())
    offers_lin = candidates.candidates(obs_lin) or [{"type": "advance_short"}]
    f_p = encode.encode_decision(obs_lin, offers_lin, parent, schema=p_sch).frame
    f_c = encode.encode_decision(obs_lin, offers_lin, child, schema=c_sch).frame
    with torch.no_grad():
        assert torch.equal(parent_v16.scores(see([f_p], p_sch)), child_v16.scores(see([f_c], c_sch)))


def test_v17_loot_wait_checkpoint_compatibility_and_zero_extra_params():
    from ftlenv import candidates, visible
    from test_fullgame import synthetic_bundle

    from learn import encode, layout, ppo
    from learn import priors as priors_mod
    from learn.priors import build_from_objects
    from tests.test_visible import situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)

    # Identical init RNG & weights between v16 and v17!
    torch.manual_seed(1717)
    net16 = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net16, bundle)
    net16.add_combat_readiness()
    net16.add_tactical_routing()
    net16.add_fleet_safe_routing()
    with pytest.raises(ValueError, match="loot wait requires survival economy"):
        net16.add_loot_wait()
    net16.add_survival_economy()
    v16_ckpt = model.checkpoint(net16)
    assert v16_ckpt["version"] == model.SURVIVAL_ECONOMY_VERSION == 16
    assert "loot_wait" not in v16_ckpt

    torch.manual_seed(1717)
    net17 = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net17, bundle)
    net17.add_combat_readiness()
    net17.add_tactical_routing()
    net17.add_fleet_safe_routing()
    net17.add_survival_economy()
    rng_before = torch.random.get_rng_state()
    net17.add_loot_wait()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="can only be added once"):
        net17.add_loot_wait()

    # Exact parameter/buffer/state_dict equality with v16 (zero added weights!).
    assert list(net17.state_dict().keys()) == list(net16.state_dict().keys())
    assert [n for n, _ in net17.named_parameters()] == [n for n, _ in net16.named_parameters()]
    assert [n for n, _ in net17.named_buffers()] == [n for n, _ in net16.named_buffers()]
    for k, v in net16.state_dict().items():
        assert torch.equal(net17.state_dict()[k], v)
    pg16, pg17 = net16.param_groups(), net17.param_groups()
    assert [len(g) for g in pg17] == [len(g) for g in pg16]

    # v17 checkpoint save/restore + tamper rejections + backward v16 restore.
    v17_ckpt = model.checkpoint(net17)
    assert v17_ckpt["version"] == model.LOOT_WAIT_VERSION == 17
    assert v17_ckpt["loot_wait"] is True and v17_ckpt["survival_economy"] is True
    r17 = model.restore(v17_ckpt, ftl_schema, priors=bundle)
    assert r17.loot_wait is True and r17.survival_economy is True
    for k, v in net17.state_dict().items():
        assert torch.equal(r17.state_dict()[k], v)
    r16 = model.restore(v16_ckpt, ftl_schema, priors=bundle)
    assert r16.survival_economy is True and r16.loot_wait is False

    for bad in (
        v16_ckpt | {"loot_wait": True},
        v16_ckpt | {"version": 17},
        v17_ckpt | {"version": 16},
        v17_ckpt | {"loot_wait": False},
        v17_ckpt | {"loot_wait": 1},
        {k: v for k, v in v17_ckpt.items() if k != "loot_wait"},
        {k: v for k, v in v17_ckpt.items() if k != "survival_economy"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, ftl_schema, priors=bundle)

    # Nonfinite parameter rejection on v17 restore.
    bad_sd = {k: v.clone() for k, v in v17_ckpt["state_dict"].items()}
    bad_sd["v_combat_o2_a.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite restored parameter"):
        model.restore(v17_ckpt | {"state_dict": bad_sd}, ftl_schema, priors=bundle)

    # Missing required action / record kind rejected at add_loot_wait().
    trim_act = layout.Schema(
        kinds=ftl_schema.kinds,
        fields=ftl_schema.fields,
        acts=tuple(a for a in ftl_schema.acts if a != "next_sector"),
        slots=ftl_schema.slots,
        situations=ftl_schema.situations,
        names=ftl_schema.names,
        hidden=ftl_schema.hidden,
        bundle=ftl_schema.bundle,
    )
    t_act = Net(trim_act, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(t_act, bundle)
    t_act.add_combat_readiness()
    t_act.add_tactical_routing()
    t_act.add_fleet_safe_routing()
    t_act.add_survival_economy()
    with pytest.raises(ValueError, match="missing loot wait actions"):
        t_act.add_loot_wait()

    keep_idx = [i for i, k in enumerate(ftl_schema.kinds) if k != "projectile"]
    trim_kind = layout.Schema(
        kinds=tuple(ftl_schema.kinds[i] for i in keep_idx),
        fields=tuple(ftl_schema.fields[i] for i in keep_idx),
        acts=ftl_schema.acts,
        slots=ftl_schema.slots,
        situations=ftl_schema.situations,
        names=ftl_schema.names,
        hidden=ftl_schema.hidden,
        bundle=ftl_schema.bundle,
    )
    t_kind = Net(trim_kind, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(t_kind, bundle)
    t_kind.add_combat_readiness()
    t_kind.add_tactical_routing()
    t_kind.add_fleet_safe_routing()
    t_kind.add_survival_economy()
    with pytest.raises(ValueError, match="missing loot wait record kinds"):
        t_kind.add_loot_wait()

    # Plain schema (no priors) and parent->child bundle lineage compatibility on v17!
    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    pnet = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    for fn in (
        pnet.add_room_links,
        pnet.add_route_distance,
        pnet.add_repair_crew,
        pnet.add_center_rooms,
        pnet.add_oxygen_response,
        pnet.add_split_critic,
        pnet.add_crew_survival,
        pnet.add_atmosphere_safety,
    ):
        fn()
    pnet.add_bounded_safety(burning_sound_id=7)
    pnet.add_combat_readiness()
    pnet.add_tactical_routing()
    pnet.add_fleet_safe_routing()
    pnet.add_survival_economy()
    pnet.add_loot_wait()
    p_rest = model.restore(model.checkpoint(pnet), plain_schema)
    assert p_rest.loot_wait is True and p_rest.burning_sound_id == 7

    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    p_sch, c_sch = encode.schema(parent, hidden=27), encode.schema(child, hidden=27)
    parent_v17 = Net(p_sch, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(parent_v17, parent)
    parent_v17.add_combat_readiness()
    parent_v17.add_tactical_routing()
    parent_v17.add_fleet_safe_routing()
    parent_v17.add_survival_economy()
    parent_v17.add_loot_wait()
    child_v17 = model.restore(model.checkpoint(parent_v17), c_sch, priors=child)
    assert child_v17.loot_wait is True and child_v17.schema == c_sch
    obs_lin = visible.mask(situated())
    offers_lin = candidates.candidates(obs_lin) or [{"type": "advance_short"}]
    f_p = encode.encode_decision(obs_lin, offers_lin, parent, schema=p_sch).frame
    f_c = encode.encode_decision(obs_lin, offers_lin, child, schema=c_sch).frame
    with torch.no_grad():
        assert torch.equal(parent_v17.scores(see([f_p], p_sch)), child_v17.scores(see([f_c], c_sch)))


def test_v18_action_score_checkpoint_isolation_bounds_and_orthogonality():
    from ftlenv import candidates, visible
    from test_fullgame import synthetic_bundle

    from learn import encode, ppo
    from learn import priors as priors_mod
    from learn.priors import build_from_objects
    from tests.test_visible import ship, situated

    ppo.pin()
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    ftl_schema = encode.schema(bundle, hidden=27)

    # Prerequisite check + zero RNG draws + zero dead params.
    torch.manual_seed(1818)
    net16 = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net16, bundle)
    net16.add_combat_readiness()
    net16.add_tactical_routing()
    net16.add_fleet_safe_routing()
    with pytest.raises(ValueError, match="action score requires survival economy"):
        net16.add_action_score()
    net16.add_survival_economy()
    v16_ckpt = model.checkpoint(net16)
    assert "action_score" not in v16_ckpt and "score_bound" not in v16_ckpt

    torch.manual_seed(1818)
    net18 = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net18, bundle)
    net18.add_combat_readiness()
    net18.add_tactical_routing()
    net18.add_fleet_safe_routing()
    net18.add_survival_economy()
    rng_before = torch.random.get_rng_state()
    net18.add_action_score()
    assert torch.equal(rng_before, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="can only be added once"):
        net18.add_action_score()

    assert net18.action_score is True and net18.loot_wait is False
    assert net18.score_bound == model.ACTION_SCORE_BOUND == 2.5
    assert "score.2.weight" not in net18.state_dict() and "score.2.bias" not in net18.state_dict()
    assert "action_score_head.weight" in net18.state_dict()
    assert net18.action_score_head.weight.shape == (net18.num_kinds, 2 * net18.width)
    assert torch.equal(net18.action_score_head.weight, torch.zeros_like(net18.action_score_head.weight))
    for k, v in net16.state_dict().items():
        if not k.startswith("score.2."):
            assert torch.equal(net18.state_dict()[k], v)

    # Disjoint param_groups covering 100% of parameters with action_score_head in policy_head.
    pg = net18.param_groups()
    all_pg_ids = [id(p) for g in pg for p in g]
    all_param_ids = [id(p) for _, p in net18.named_parameters()]
    assert len(all_pg_ids) == len(set(all_pg_ids)) == len(all_param_ids)
    assert set(all_pg_ids) == set(all_param_ids)
    assert id(net18.action_score_head.weight) in {id(p) for p in pg.policy_head}

    # Orthogonal composition with v17 (--loot-wait) in EITHER call order gives bit-identical models.
    torch.manual_seed(1818)
    net18_ab = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net18_ab, bundle)
    net18_ab.add_combat_readiness()
    net18_ab.add_tactical_routing()
    net18_ab.add_fleet_safe_routing()
    net18_ab.add_survival_economy()
    net18_ab.add_action_score()
    net18_ab.add_loot_wait()

    torch.manual_seed(1818)
    net18_ba = Net(ftl_schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    _add_v12_stack(net18_ba, bundle)
    net18_ba.add_combat_readiness()
    net18_ba.add_tactical_routing()
    net18_ba.add_fleet_safe_routing()
    net18_ba.add_survival_economy()
    net18_ba.add_loot_wait()
    net18_ba.add_action_score()

    assert list(net18_ab.state_dict().keys()) == list(net18_ba.state_dict().keys())
    for k, v in net18_ab.state_dict().items():
        assert torch.equal(net18_ba.state_dict()[k], v)

    # Build two real encoded frames:
    #   Row 0: non-combat frame offering multiple upgrades + multiple power_ups + singleton close_windows.
    #   Row 1: O2-broken combat frame offering multiple moves (2 O2 dispatch + non-O2 moves) + multiple aims.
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
    f_econ = encode.encode_decision(obs_econ, offers_econ, bundle, schema=ftl_schema, directional_airlocks=True).frame

    obs_o2 = visible.mask(situated(enemy=ship(name="Box")))
    obs_o2["enemy"]["hostile"] = True
    obs_o2["enemy"]["destroyed"] = False
    base_sys = obs_o2["player"]["systems"][0]
    o2_room = obs_o2["player"]["rooms"][-1]["id"]
    other_room = obs_o2["player"]["rooms"][0]["id"]
    obs_o2["player"]["rooms"][-1]["oxygen"] = 80
    obs_o2["player"]["rooms"][0]["oxygen"] = 80
    obs_o2["player"]["systems"][0]["id"] = 6
    obs_o2["player"]["systems"][0]["name"] = "pilot"
    obs_o2["player"]["systems"][0]["room"] = other_room
    obs_o2["player"]["systems"][0]["manned"] = 1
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
    f_o2 = encode.encode_decision(obs_o2, offers_o2, bundle, schema=ftl_schema, directional_airlocks=True).frame
    seen = see([f_econ, f_o2], ftl_schema)
    assert int(seen.survival_oxygen_signals[1, 0, 0].item()) == 1
    assert int(seen.survival_oxygen_signals[1, 1, 0].item()) == 1
    assert int(seen.survival_oxygen_signals[1, 2, 0].item()) == 0
    assert int(seen.survival_oxygen_signals[1, 0, 2].item()) == 1  # crew 0 is pilot -> exercises pilot relief!

    # Step-0 cand_logits == 0 on offered and -inf on padded; matches v16 with zeroed score.2 bit-for-bit.
    net16_zero = copy.deepcopy(net16)
    with torch.no_grad():
        net16_zero.score[2].weight.zero_()
        net16_zero.score[2].bias.zero_()
        rec18, whole18 = net18.read(seen)
        cl0 = net18._cand_logits(seen, rec18, whole18)
        assert torch.equal(cl0[seen.offered], torch.zeros_like(cl0[seen.offered]))
        assert bool(torch.isneginf(cl0[~seen.offered]).all())
        torch.testing.assert_close(net18.scores(seen), net16_zero.scores(seen), atol=1e-6, rtol=0.0)
        assert torch.equal(net18_ab.scores(seen), net18_ba.scores(seen))

    # Exact cross-kind gradient isolation (power_up -> upgrade == 0; aim -> move == 0).
    up_id = ftl_schema.act("upgrade")
    pu_id = ftl_schema.act("power_up")
    mv_id = ftl_schema.act("move")
    aim_id = ftl_schema.act("aim")
    close_id = ftl_schema.act("close")

    net18.zero_grad()
    lp = net18.scores(seen)
    pu_pos = int(torch.where(seen.offered[0] & (seen.acts[0] == pu_id))[0][0])
    lp[0, pu_pos].backward()
    assert float(net18.action_score_head.weight.grad[pu_id].abs().sum().item()) > 0.0
    assert float(net18.action_score_head.weight.grad[up_id].abs().max().item()) == 0.0
    assert float(net18.action_score_head.weight.grad[mv_id].abs().max().item()) == 0.0

    net18.zero_grad()
    lp = net18.scores(seen)
    aim_pos = int(torch.where(seen.offered[1] & (seen.acts[1] == aim_id))[0][0])
    (-lp[1, aim_pos]).backward()
    assert float(net18.action_score_head.weight.grad[aim_id].abs().sum().item()) > 0.0
    assert float(net18.action_score_head.weight.grad[mv_id].abs().max().item()) == 0.0
    assert float(net18.action_score_head.weight.grad[up_id].abs().max().item()) == 0.0

    # Residual entropy regularization: zero gradient to action_score_head at step 0 (no prior erosion),
    # nonzero pull toward 0 once action_score_head moves off 0, exact Shannon h_total, and NaN propagation.
    net18.zero_grad()
    pv0 = net18.policy_and_values(seen)
    probs0 = torch.where(seen.offered, pv0.log_p.detach().exp(), torch.zeros_like(pv0.log_p))
    safe_lp0 = torch.where(seen.offered, pv0.log_p.detach(), torch.zeros_like(pv0.log_p))
    torch.testing.assert_close(pv0.h_total.detach(), -(probs0 * safe_lp0).sum(dim=-1), atol=1e-6, rtol=0.0)
    pv0.h_loss.sum().backward()
    assert float(net18.action_score_head.weight.grad.abs().max().item()) == 0.0

    bad_cand = torch.zeros_like(seen.acts, dtype=torch.float32)
    bad_cand[0, 0] = float("-inf")
    _, bad_ht, _, _, bad_hl = model.two_stage_distribution(
        torch.zeros((2, net18.num_kinds)),
        bad_cand,
        seen.acts,
        seen.offered,
        net18.num_kinds,
        entropy_cand_logits=torch.zeros_like(bad_cand),
    )
    assert torch.isnan(bad_ht[0]) and torch.isnan(bad_hl[0])
    assert torch.isfinite(bad_ht[1]) and torch.isfinite(bad_hl[1])

    # Under huge random weights: strict (-2.5, +2.5) bound, singleton kind == 0, finite-diff exactness,
    # and pilot relief preserves total dispatch probability within move.
    with torch.no_grad():
        gen = torch.Generator().manual_seed(42)
        net18.action_score_head.weight.copy_(torch.randn(net18.action_score_head.weight.shape, generator=gen) * 100.0)
        rec_big, whole_big = net18.read(seen)
        cl_big = net18._cand_logits(seen, rec_big, whole_big)
        assert bool((cl_big[seen.offered].abs() <= model.ACTION_SCORE_BOUND).all())
        assert bool(torch.isneginf(cl_big[~seen.offered]).all())
        close_pos = int(torch.where(seen.offered[0] & (seen.acts[0] == close_id))[0][0])
        assert cl_big[0, close_pos].item() == 0.0

        # Pilot relief invariance: varying oxygen_response.bias[2] keeps total dispatch prob & P(move) fixed.
        net18.action_score_head.weight.mul_(0.003)
        lp_before = net18.scores(seen)
        p_disp_before = lp_before[1, :2].exp().sum().item()
        p_mv_before = lp_before[1, :3].exp().sum().item()
        old_relief = net18.oxygen_response.bias[2].item()
        net18.oxygen_response.bias[2].fill_(old_relief + 1.5)
        lp_after = net18.scores(seen)
        p_disp_after = lp_after[1, :2].exp().sum().item()
        p_mv_after = lp_after[1, :3].exp().sum().item()
        net18.oxygen_response.bias[2].fill_(old_relief)
        assert p_disp_after == pytest.approx(p_disp_before, abs=1e-6)
        assert p_mv_after == pytest.approx(p_mv_before, abs=1e-6)

    # Once action_score_head is nonzero, h_loss actively regularizes offered multi-candidate kinds back toward 0.
    net18.zero_grad()
    net18.policy_and_values(seen).h_loss.sum().backward()
    assert float(net18.action_score_head.weight.grad[up_id].abs().sum().item()) > 0.0
    assert float(net18.action_score_head.weight.grad[mv_id].abs().sum().item()) > 0.0
    assert float(net18.action_score_head.weight.grad[close_id].abs().max().item()) == 0.0

    # Exact autograd vs central finite difference in float64.
    net18_d = copy.deepcopy(net18).double()
    seen_d = model.Seen(
        **{
            f.name: (
                getattr(seen, f.name).double() if getattr(seen, f.name).is_floating_point() else getattr(seen, f.name)
            )
            for f in model.fields(model.Seen)
        }
    )
    net18_d.zero_grad()
    lp_d = net18_d.scores(seen_d)
    (lp_d[0, 0] + lp_d[1, 0]).backward()
    for kid in (up_id, mv_id):
        ag = net18_d.action_score_head.weight.grad[kid, 0].item()
        eps = 1e-6
        with torch.no_grad():
            net18_d.action_score_head.weight[kid, 0] += eps
            fp = (net18_d.scores(seen_d)[0, 0] + net18_d.scores(seen_d)[1, 0]).item()
            net18_d.action_score_head.weight[kid, 0] -= 2 * eps
            fm = (net18_d.scores(seen_d)[0, 0] + net18_d.scores(seen_d)[1, 0]).item()
            net18_d.action_score_head.weight[kid, 0] += eps
        assert ag == pytest.approx((fp - fm) / (2 * eps), abs=1e-7)

    # Checkpoint save/restore for v18 (loot_wait=False) and v18 (loot_wait=True) + tamper rejections.
    v18_ckpt = model.checkpoint(net18)
    assert v18_ckpt["version"] == model.ACTION_SCORE_VERSION == 18
    assert v18_ckpt["action_score"] is True and v18_ckpt["score_bound"] == 2.5
    assert "loot_wait" not in v18_ckpt and v18_ckpt["survival_economy"] is True
    r18 = model.restore(v18_ckpt, ftl_schema, priors=bundle)
    assert r18.action_score is True and r18.loot_wait is False and r18.score_bound == 2.5
    assert torch.equal(r18.scores(seen), net18.scores(seen))

    v18_lw_ckpt = model.checkpoint(net18_ab)
    assert v18_lw_ckpt["version"] == model.ACTION_SCORE_VERSION == 18
    assert (
        v18_lw_ckpt["action_score"] is True and v18_lw_ckpt["loot_wait"] is True and v18_lw_ckpt["score_bound"] == 2.5
    )
    r18_lw = model.restore(v18_lw_ckpt, ftl_schema, priors=bundle)
    assert r18_lw.action_score is True and r18_lw.loot_wait is True and r18_lw.score_bound == 2.5
    assert torch.equal(r18_lw.scores(seen), net18_ab.scores(seen))

    # v16 & v17 still restore cleanly alongside v18.
    r16 = model.restore(v16_ckpt, ftl_schema, priors=bundle)
    assert r16.survival_economy is True and r16.action_score is False and r16.loot_wait is False

    for bad in (
        v16_ckpt | {"action_score": True},
        v16_ckpt | {"score_bound": 2.5},
        v16_ckpt | {"version": 18},
        v18_ckpt | {"version": 16},
        v18_ckpt | {"version": 17},
        v18_ckpt | {"action_score": False},
        v18_ckpt | {"action_score": 1},
        {k: v for k, v in v18_ckpt.items() if k != "action_score"},
        {k: v for k, v in v18_ckpt.items() if k != "score_bound"},
        v18_ckpt | {"score_bound": 2},
        v18_ckpt | {"score_bound": 3.0},
        v18_ckpt | {"score_bound": True},
        v18_ckpt | {"score_bound": float("nan")},
        v18_ckpt | {"loot_wait": False},
        v18_ckpt | {"loot_wait": 1},
        {k: v for k, v in v18_ckpt.items() if k != "survival_economy"},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(bad, ftl_schema, priors=bundle)

    bad_sd = {k: v.clone() for k, v in v18_ckpt["state_dict"].items()}
    bad_sd["action_score_head.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite restored parameter"):
        model.restore(v18_ckpt | {"state_dict": bad_sd}, ftl_schema, priors=bundle)

    # Plain schema (no priors) and parent->child bundle lineage compatibility for v18.
    plain_schema = encode.schema(None, hidden=27, names=bundle.capacity)
    pnet = Net(plain_schema, width=16, layers=1, heads=2, readout="ship", two_stage=True)
    for fn in (
        pnet.add_room_links,
        pnet.add_route_distance,
        pnet.add_repair_crew,
        pnet.add_center_rooms,
        pnet.add_oxygen_response,
        pnet.add_split_critic,
        pnet.add_crew_survival,
        pnet.add_atmosphere_safety,
    ):
        fn()
    pnet.add_bounded_safety(burning_sound_id=7)
    pnet.add_combat_readiness()
    pnet.add_tactical_routing()
    pnet.add_fleet_safe_routing()
    pnet.add_survival_economy()
    pnet.add_action_score()
    p_rest = model.restore(model.checkpoint(pnet), plain_schema)
    assert p_rest.action_score is True and p_rest.loot_wait is False and p_rest.score_bound == 2.5

    sounds = priors_mod.sound_labels()
    parent_tables = _lineage_tables()
    parent = build_from_objects(parent_tables, sounds=sounds, capacity=256)
    child_tables = copy.deepcopy(parent_tables)
    child_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": {"en": "Cedar clone"}}]
    child = build_from_objects(child_tables, sounds=sounds, parent_manifest=parent.manifest, capacity=256)
    p_sch, c_sch = encode.schema(parent, hidden=27), encode.schema(child, hidden=27)
    parent_v18 = Net(p_sch, width=16, layers=1, heads=2, priors=parent, readout="ship", two_stage=True)
    _add_v12_stack(parent_v18, parent)
    parent_v18.add_combat_readiness()
    parent_v18.add_tactical_routing()
    parent_v18.add_fleet_safe_routing()
    parent_v18.add_survival_economy()
    parent_v18.add_action_score()
    child_v18 = model.restore(model.checkpoint(parent_v18), c_sch, priors=child)
    assert child_v18.action_score is True and child_v18.loot_wait is False and child_v18.schema == c_sch
    obs_lin = visible.mask(situated())
    offers_lin = candidates.candidates(obs_lin) or [{"type": "advance_short"}]
    f_p = encode.encode_decision(obs_lin, offers_lin, parent, schema=p_sch).frame
    f_c = encode.encode_decision(obs_lin, offers_lin, child, schema=c_sch).frame
    with torch.no_grad():
        assert torch.equal(parent_v18.scores(see([f_p], p_sch)), child_v18.scores(see([f_c], c_sch)))
