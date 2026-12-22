"""The layout: how one decision is laid out as numbers (LEARNING.md 2).

One decision is one frame in three parts, and a fourth that only the value estimate reads:

- the head: what kind of situation it is;
- one record per thing: its kind, which thing it is (a number in a vocabulary that only grows), the
  record that owns it, and a row of values;
- one row per candidate: the kind of request and up to two records it is about. A candidate has no
  values of its own: what a request is about is said by the records it points at;
- the hidden part: values the mask withholds. It is written in training collection only (None
  everywhere else), and nothing that picks a candidate takes it (learn/model.py).

Every value has one of three states, kept apart from the value itself: the thing has no such value, the
value is not visible now, or it has a value. A value that is not visible is never written as zero.

The kinds of thing, the fields of each kind in their order, and the request names in can are read from the
observation mask (ftlenv.visible) when a schema is asked for, and are not copied here: a change of the
mask changes the schema and its digest. A frame carries the digest of the schema it was written under, and
a reader made under another schema refuses it (learn/model.py): the same widths can hide other meanings.

A kind's number is its place among the mask's tables, so putting the tables in another order moves the
numbers (and changes the digest). A numbering that only grows comes with the generated table of values.
The list of values itself, with what each value means, belongs to the writer that turns the result of
mask() into a frame; that writer comes when the mask has settled."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from functools import cache

import numpy as np
from ftlenv import visible

NOT_APPLICABLE, UNKNOWN, KNOWN = 0, 1, 2
STATES = 3
NO_RECORD = -1  # a candidate's reference, or a record's owner, that names no record
GLOBAL = "global"  # the one record that stands for the run itself (what belongs to no other thing)


@dataclass(frozen=True)
class Schema:
    """What a frame and a model must agree on.

    kinds: the kinds of record, by number. fields: for each kind, in the same order, the names of the
    values of its row in their order (the record of the run itself has none named yet). acts: the kinds
    of request, by number. slots: values in a record's row, the widest kind's. situations: how many kinds
    of situation the head tells apart. names: the capacity of the vocabulary (number 0 says "no name").
    hidden: the width of the hidden part."""

    kinds: tuple
    fields: tuple
    acts: tuple
    slots: int
    situations: int
    names: int
    hidden: int
    bundle: str | None = None

    def kind(self, name):
        return self.kinds.index(name)

    def act(self, name):
        return self.acts.index(name)

    def digest(self):
        """The full digest of this schema: a model and a frame made under different schemas do not meet."""
        return _digest(self)


@cache
def _digest(schema):
    body = {"version": 1, "schema": asdict(schema)}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def fields(table):
    """Every value an entry of a mask table gives, in the table's own order: what the thing is, then how
    it stands, with a field that is fields itself counted once per field inside."""
    names = []
    for name in (*table.what, *table.stands):
        inside = table.inside.get(name)
        names.extend(f"{name}.{inner}" for inner in inside) if inside else names.append(name)
    return tuple(names)


def schema(situations=8, names=4096, hidden=8, *, bundle=None):
    """The schema the mask gives now. The three sizes the mask does not decide are arguments."""
    tables = visible.TABLES
    rows = tuple(fields(table) for table in tables.values())
    return Schema(
        kinds=(GLOBAL, *tables),
        fields=((), *rows),
        # can names distinguish directions (e.g. power_up/down). Some player requests
        # have their own gate or share one. The dispatch registry is checked in test_layout.
        # ACTIONS includes both move (on our ship) and move_aboard (on the other ship).
        acts=(
            *visible.ACTIONS,
            *visible.GEAR,
            *visible.STORE_ACTIONS,
            "airlock",
            "upgrade",
            "upgrade_reactor",
            "open_map",
            "advance_frame",
            "advance_short",
            "advance_medium",
            "advance_event",
            "cloak",
            "battery",
            *visible.TELEPORT,
            *visible.HACKING,
            *visible.MIND,
            "open_leave_crew",
            "leave_crew",
            # a beam's aim as two picks: the two that send the game nothing, held by the loop that asks
            # (ftlenv/runner.py, Asking); the completion is the aim itself
            *visible.PICKS,
            "open_sector_map",
        ),
        slots=max(len(row) for row in rows),
        situations=situations,
        names=names,
        hidden=hidden,
        bundle=bundle,
    )


@dataclass(frozen=True)
class Frame:
    """One decision. R records, C candidates (C >= 1: a decision without a choice is not a decision).

    made: the digest of the schema it was written under. situation: int. kinds, names, owners: int64 [R].
    values: float32 [R, slots]. states: int8 [R, slots]. acts, first, second: int64 [C]. hidden: float32
    [hidden] or None.

    Whoever is handed a frame may keep it: the arrays of a frame are not written to again. A producer that
    reuses its storage copies before it hands a frame over (learn/ppo.py turns a frame into tensors of its
    own at the decision, so nothing later can change what a pick was made from)."""

    made: str
    situation: int
    kinds: np.ndarray
    names: np.ndarray
    owners: np.ndarray
    values: np.ndarray
    states: np.ndarray
    acts: np.ndarray
    first: np.ndarray
    second: np.ndarray
    hidden: np.ndarray | None = None


class Builder:
    """Writes one frame, one thing and one candidate at a time, and refuses what the schema does not hold."""

    def __init__(self, schema, situation=0):
        if not 0 <= situation < schema.situations:
            raise ValueError(f"situation {situation} is outside the schema's {schema.situations}")
        self.schema = schema
        self.situation = situation
        self.records = []
        self.candidates = []
        self.hidden = None

    def record(self, kind, values=(), name=0, owner=NO_RECORD):
        """Adds a record and returns its place. values: one entry per slot from the first, each a number,
        None for a value that is not visible now, or ... for a value the thing does not have. Slots past
        the entries given are values the thing does not have."""
        schema = self.schema
        if len(values) > schema.slots:
            raise ValueError(f"{len(values)} values for {schema.slots} slots")
        if not 0 <= name < schema.names:
            raise ValueError(f"name {name} is outside the vocabulary of {schema.names}")
        if not NO_RECORD <= owner < len(self.records):
            raise ValueError(f"owner {owner} is not a record written before this one")
        row = np.zeros(schema.slots, np.float32)
        states = np.full(schema.slots, NOT_APPLICABLE, np.int8)
        for slot, value in enumerate(values):
            if value is None:
                states[slot] = UNKNOWN
            elif value is not ...:
                with np.errstate(over="ignore"):
                    row[slot] = value
                if not math.isfinite(row[slot]):  # what is stored: a number too large for the row is not one
                    raise ValueError(f"{value} is not a value: one that could not be read is None")
                states[slot] = KNOWN
        self.records.append((schema.kind(kind), name, owner, row, states))
        return len(self.records) - 1

    def candidate(self, act, first=NO_RECORD, second=NO_RECORD):
        """Adds a candidate and returns its place: the number an environment is answered with."""
        for reference in (first, second):
            if not NO_RECORD <= reference < len(self.records):
                raise ValueError(f"reference {reference} is not a record of this frame")
        self.candidates.append((self.schema.act(act), first, second))
        return len(self.candidates) - 1

    def hide(self, values):
        """The hidden part. Only a training collection calls this."""
        with np.errstate(over="ignore"):
            values = np.asarray(values, np.float32)
        if values.shape != (self.schema.hidden,):
            raise ValueError(f"the hidden part is {self.schema.hidden} wide, not {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("the hidden part holds what is not a value")
        self.hidden = values

    def frame(self):
        if not self.records or not self.candidates:
            raise ValueError("a frame needs at least one record and one candidate")
        kinds, names, owners, values, states = zip(*self.records, strict=True)
        acts, first, second = zip(*self.candidates, strict=True)
        return Frame(
            made=self.schema.digest(),
            situation=self.situation,
            kinds=np.array(kinds, np.int64),
            names=np.array(names, np.int64),
            owners=np.array(owners, np.int64),
            values=np.stack(values),
            states=np.stack(states),
            acts=np.array(acts, np.int64),
            first=np.array(first, np.int64),
            second=np.array(second, np.int64),
            hidden=self.hidden,
        )


def without_hidden(frame):
    """The frame as evaluation and play get it."""
    return Frame(**{**frame.__dict__, "hidden": None})


@dataclass(frozen=True, slots=True)
class PackedFrame:
    """Lossless bit-exact sparse CPU copy of a Frame (preserves IEEE-754 float32 bits and index widths)."""

    made: str
    situation: int
    shape: tuple[int, int]
    kinds: np.ndarray
    names: np.ndarray
    owners: np.ndarray
    v_idx: np.ndarray
    v_val: np.ndarray
    s_idx: np.ndarray
    s_val: np.ndarray
    acts: np.ndarray
    first: np.ndarray
    second: np.ndarray
    hidden: np.ndarray | None = None


def _narrow_int(array):
    arr = np.asarray(array, dtype=np.int64)
    if arr.size == 0:
        return arr.astype(np.int16)
    low, high = int(arr.min()), int(arr.max())
    if low >= -32_768 and high <= 32_767:
        return arr.astype(np.int16, copy=True)
    if low >= -2_147_483_648 and high <= 2_147_483_647:
        return arr.astype(np.int32, copy=True)
    return arr.copy()


def _pack_indices(indices, total):
    return indices.astype(np.uint32 if total <= 0xFFFF_FFFF else np.int64)


def pack_frame(frame: Frame) -> PackedFrame:
    """Pack a Frame sparsely on CPU without losing any float32 bit (including -0.0) or integer index."""
    values = np.ascontiguousarray(frame.values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"frame.values must be 2-D, got shape {values.shape}")
    states_raw = np.asarray(frame.states)
    if states_raw.shape != values.shape:
        raise ValueError(f"frame.states shape {states_raw.shape} differs from values shape {values.shape}")
    if states_raw.size and (int(states_raw.min()) < -128 or int(states_raw.max()) > 127):
        raise ValueError("frame.states values outside int8 range")
    states = np.ascontiguousarray(states_raw, dtype=np.int8)
    n_rec, n_slots = values.shape
    total = n_rec * n_slots
    v_flat = values.reshape(-1)
    s_flat = states.reshape(-1)
    v_idx = np.flatnonzero(v_flat.view(np.uint32) != 0)
    s_idx = np.flatnonzero(s_flat != 0)
    return PackedFrame(
        made=frame.made,
        situation=int(frame.situation),
        shape=(int(n_rec), int(n_slots)),
        kinds=_narrow_int(frame.kinds),
        names=_narrow_int(frame.names),
        owners=_narrow_int(frame.owners),
        v_idx=_pack_indices(v_idx, total),
        v_val=v_flat[v_idx].copy(),
        s_idx=_pack_indices(s_idx, total),
        s_val=s_flat[s_idx].copy(),
        acts=_narrow_int(frame.acts),
        first=_narrow_int(frame.first),
        second=_narrow_int(frame.second),
        hidden=None if frame.hidden is None else np.ascontiguousarray(frame.hidden, dtype=np.float32).copy(),
    )


def unpack_frame(packed: PackedFrame, *, include_hidden: bool = True) -> Frame:
    """Restore a Frame bit-for-bit from a PackedFrame. Set include_hidden=False for visible-only reads."""
    n_rec, n_slots = packed.shape
    values = np.zeros(n_rec * n_slots, dtype=np.float32)
    if packed.v_idx.size:
        values[packed.v_idx] = packed.v_val
    states = np.zeros(n_rec * n_slots, dtype=np.int8)
    if packed.s_idx.size:
        states[packed.s_idx] = packed.s_val
    hidden = None if (not include_hidden or packed.hidden is None) else packed.hidden.copy()
    return Frame(
        made=packed.made,
        situation=packed.situation,
        kinds=packed.kinds.astype(np.int64, copy=True),
        names=packed.names.astype(np.int64, copy=True),
        owners=packed.owners.astype(np.int64, copy=True),
        values=values.reshape(n_rec, n_slots),
        states=states.reshape(n_rec, n_slots),
        acts=packed.acts.astype(np.int64, copy=True),
        first=packed.first.astype(np.int64, copy=True),
        second=packed.second.astype(np.int64, copy=True),
        hidden=hidden,
    )
