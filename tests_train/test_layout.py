"""The layout follows the observation mask, names its schema by everything a reader must agree on, keeps
the three states of a value apart, and refuses what the schema does not hold."""

import dataclasses

import numpy as np
import pytest
from ftlenv import env, visible

from learn import layout
from learn.layout import KNOWN, NOT_APPLICABLE, UNKNOWN, Builder
from tests.test_visible import situated


def test_the_schema_is_read_from_the_mask(schema):
    assert schema.kinds == (layout.GLOBAL, *visible.TABLES)
    assert schema.fields == ((), *(layout.fields(table) for table in visible.TABLES.values()))
    assert schema.acts[: len(visible.ACTIONS + visible.GEAR)] == visible.ACTIONS + visible.GEAR
    assert schema.slots == max(len(layout.fields(table)) for table in visible.TABLES.values())


def test_every_environment_request_has_a_candidate_kind(schema):
    # FTLEnv.do dispatches through this registry. Direction and button variants have
    # their own names in the mask. The remaining requests use the dispatch name.
    variants = {
        "move": ("move", "move_aboard"),
        "power": ("power_up", "power_down"),
        "weapon_power": ("weapon_power_on", "weapon_power_off"),
        "drone_power": ("drone_power_on", "drone_power_off"),
        "all_doors": ("open_all", "close_all"),
        "close_windows": ("close",),
    }
    names = [name for kind in env.frame.OPERATIONS for name in variants.get(kind, (kind,))]
    names += visible.PICKS  # no operation of the frame: the loop that asks holds them (runner.Asking)
    # (`advance` is the one word of `can` for the three advances of 0.25 s and more, each an act of its own)
    assert visible.mask(situated())["can"].keys() - {"advance"} <= set(schema.acts)
    assert len(set(schema.acts)) == len(schema.acts)
    assert sorted(schema.acts) == sorted(names)


def test_a_field_that_is_fields_counts_once_per_field_inside():
    option = visible.TABLES["option"]
    names = layout.fields(option)
    assert "rewards" not in names
    assert [n for n in names if n.startswith("rewards.")] == [f"rewards.{r}" for r in visible.REWARDS]


def narrower():
    """The name of a table that is not the widest, and the table."""
    widest = max(len(layout.fields(table)) for table in visible.TABLES.values())
    return next((name, table) for name, table in visible.TABLES.items() if len(layout.fields(table)) < widest - 1)


def stands_reversed(table):
    return dataclasses.replace(table, stands=dict(reversed(table.stands.items())))


def stand_renamed(table):
    first, *rest = table.stands.items()
    return dataclasses.replace(table, stands=dict([(first[0] + "_renamed", first[1]), *rest]))


def stand_added(table):
    return dataclasses.replace(table, stands={**table.stands, "a_new_value": "added by this test"})


def inner_reversed(table):
    return dataclasses.replace(table, inside={name: tuple(reversed(inner)) for name, inner in table.inside.items()})


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("system", stands_reversed),  # the same columns in another order
        ("system", stand_renamed),  # one column under another name
        (None, stand_added),  # one more column on a table that is not the widest: no width changes
        ("option", inner_reversed),  # the fields inside a field in another order
    ],
)
def test_one_change_of_a_kinds_columns_changes_the_digest(schema, monkeypatch, kind, change):
    kind = kind or narrower()[0]
    changed = change(visible.TABLES[kind])
    assert layout.fields(changed) != layout.fields(visible.TABLES[kind])
    monkeypatch.setattr(visible, "TABLES", {**visible.TABLES, kind: changed})
    other = layout.schema()
    assert (other.kinds, other.acts, other.slots) == (schema.kinds, schema.acts, schema.slots)
    assert other.digest() != schema.digest()


def test_a_new_kind_a_new_request_and_another_order_of_kinds_each_change_the_digest(schema, monkeypatch):
    name, table = narrower()
    with monkeypatch.context() as patch:
        patch.setattr(visible, "TABLES", {**visible.TABLES, "a_new_kind": table})
        assert layout.schema().kinds == (*schema.kinds, "a_new_kind")
        assert layout.schema().digest() != schema.digest()
    for group, offset in (("ACTIONS", len(visible.ACTIONS)), ("GEAR", len(visible.ACTIONS + visible.GEAR))):
        with monkeypatch.context() as patch:
            patch.setattr(visible, group, (*getattr(visible, group), "a_new_request"))
            assert layout.schema().acts == (*schema.acts[:offset], "a_new_request", *schema.acts[offset:])
            assert layout.schema().digest() != schema.digest()
    with monkeypatch.context() as patch:
        patch.setattr(visible, "TABLES", dict(reversed(visible.TABLES.items())))
        assert sorted(layout.schema().kinds) == sorted(schema.kinds)
        assert layout.schema().digest() != schema.digest()
    assert layout.schema().digest() == schema.digest()
    assert name in schema.kinds


def test_a_value_has_one_of_three_states_and_unknown_is_not_zero(schema):
    builder = Builder(schema)
    builder.record(schema.kinds[0], [0.0, None, ..., 2.5])
    builder.candidate(schema.acts[0])
    frame = builder.frame()
    assert frame.states[0, :4].tolist() == [KNOWN, UNKNOWN, NOT_APPLICABLE, KNOWN]
    assert frame.states[0, 4:].tolist() == [NOT_APPLICABLE] * (schema.slots - 4)
    assert frame.values[0, :4].tolist() == [0.0, 0.0, 0.0, 2.5]
    assert frame.hidden is None
    assert frame.made == schema.digest()


def test_a_candidate_is_a_request_and_two_records_and_has_no_values_of_its_own(schema):
    builder = Builder(schema)
    place = builder.record(schema.kinds[0])
    with pytest.raises(TypeError):
        builder.candidate(schema.acts[0], place, place, [0.0])
    builder.candidate(schema.acts[0], place)
    assert {f.name for f in dataclasses.fields(builder.frame())} == {
        *("made", "situation", "kinds", "names", "owners", "values", "states"),
        *("acts", "first", "second", "hidden"),
    }


def test_the_builder_refuses_what_the_schema_does_not_hold(schema):
    builder = Builder(schema)
    with pytest.raises(ValueError, match="slots"):
        builder.record(schema.kinds[0], [0.0] * (schema.slots + 1))
    with pytest.raises(ValueError, match="not in tuple"):
        builder.record("no such kind")
    with pytest.raises(ValueError, match="owner"):
        builder.record(schema.kinds[0], owner=0)
    with pytest.raises(ValueError, match="vocabulary"):
        builder.record(schema.kinds[0], name=schema.names)
    with pytest.raises(ValueError, match="at least one"):
        builder.frame()
    place = builder.record(schema.kinds[0])
    with pytest.raises(ValueError, match="reference"):
        builder.candidate(schema.acts[0], first=place + 1)
    with pytest.raises(ValueError, match="hidden part"):
        builder.hide([0.0] * (schema.hidden + 1))
    # a value that could not be read is None, not one of these; the last is a number, and too large to be stored
    for no_value in (float("nan"), float("inf"), 1e100):
        with pytest.raises(ValueError, match="not a value"):
            builder.record(schema.kinds[0], [0.0, no_value])
        with pytest.raises(ValueError, match="not a value"):
            builder.hide([no_value] * schema.hidden)
    with pytest.raises(ValueError, match="situation"):
        Builder(schema, situation=schema.situations)


def test_the_hidden_part_is_taken_off_whole(schema):
    builder = Builder(schema)
    builder.record(schema.kinds[0], [1.0])
    builder.candidate(schema.acts[0])
    builder.hide(np.arange(schema.hidden))
    frame = builder.frame()
    bare = layout.without_hidden(frame)
    assert frame.hidden is not None
    assert bare.hidden is None
    assert all(
        np.array_equal(getattr(bare, f.name), getattr(frame, f.name))
        for f in dataclasses.fields(frame)
        if f.name != "hidden"
    )


def test_bundle_changes_schema_digest(schema):
    one, two = (layout.schema(bundle=c * 64) for c in "ab")
    assert one.digest() != two.digest(), "bundle must change schema digest"
    assert schema.digest() != one.digest()
    assert len(one.digest()) == 64


def test_the_candidates_are_listed_in_the_order_the_acts_are_numbered_by():
    """The environment lists what can be asked (ftlenv/candidates.py) in the order this schema numbers the acts."""
    from ftlenv import candidates

    assert layout.schema().acts == candidates.ORDER
