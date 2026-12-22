"""Toy problems with known answers, for checking the learning machinery before it meets the game
(LEARNING.md 6, check 1). Each is so small that the right value and the right pick can be worked out by
hand; a machinery that does not find them is wrong somewhere, and each problem needs one more part of it
to be right than the one before (after Andy Jones, "Debugging RL, Without the Agonizing Pain").

They speak the layout the game will speak (learn/layout.py) and run no game. Kinds of record and of
request are taken from the schema by place, not by name: the names belong to the mask and change with it."""

import numpy as np

from learn.layout import NO_RECORD, Builder


class Probe:
    """reset(seed) -> Frame; step(pick) -> (Frame or None, reward); worth: of the state it is in."""

    worth = 0.0

    def __init__(self, schema):
        self.schema = schema
        self.kinds = schema.kinds
        self.acts = schema.acts

    def reset(self, seed):
        self.dice = np.random.default_rng(seed)
        return self.begin()

    def one(self, *values):
        """A frame of one record and one candidate."""
        builder = Builder(self.schema)
        builder.record(self.kinds[0], values)
        builder.candidate(self.acts[0])
        return builder.frame()


class Constant(Probe):
    """One decision, one candidate, reward 1. The value is 1."""

    def begin(self):
        return self.one()

    def step(self, _pick):
        return None, 1.0


class Shown(Probe):
    """One decision; a value on the record is +1 or -1 and is the reward. The value is what is shown."""

    def begin(self):
        self.sign = float(self.dice.choice((-1.0, 1.0)))
        return self.one(self.sign)

    def step(self, _pick):
        return None, self.sign


class Late(Probe):
    """Two decisions, reward 0 then 1; the record says which decision it is. The value is 1 at the
    second and gamma at the first."""

    def begin(self):
        self.second = False
        return self.one(0.0)

    def step(self, _pick):
        if self.second:
            return None, 1.0
        self.second = True
        return self.one(1.0), 0.0


class Choice(Probe):
    """One decision, two candidates in an order that changes; the first kind of request pays 1, the
    second -1. The pick is the first kind."""

    def begin(self):
        builder = Builder(self.schema)
        builder.record(self.kinds[0])
        self.order = [int(i) for i in self.dice.permutation(2)]
        for kind in self.order:
            builder.candidate(self.acts[kind])
        return builder.frame()

    def step(self, pick):
        return None, 1.0 if self.order[pick] == 0 else -1.0


class Pointed(Probe):
    """One decision; two to six things, one of them marked; a candidate for each thing. The marked
    thing's candidate pays 1, the others 0. Nothing but the record a candidate points at tells them
    apart, and the number of things changes from decision to decision."""

    def begin(self):
        count = int(self.dice.integers(2, 7))
        self.marked = int(self.dice.integers(count))
        builder = Builder(self.schema)
        for place in range(count):
            builder.candidate(self.acts[0], first=builder.record(self.kinds[1], [float(place == self.marked)]))
        return builder.frame()

    def step(self, pick):
        return None, float(pick == self.marked)


class Paired(Probe):
    """One decision; things of two kinds, one marked in each; a candidate for every pair. Each marked
    thing of the pair pays a half. The pick is the pair of the two marked things."""

    def begin(self):
        builder = Builder(self.schema)
        groups = []
        for kind in (self.kinds[1], self.kinds[2]):
            count = int(self.dice.integers(2, 4))
            marked = int(self.dice.integers(count))
            groups.append([(builder.record(kind, [float(place == marked)]), place == marked) for place in range(count)])
        self.pays = []
        for first, a in groups[0]:
            for second, b in groups[1]:
                builder.candidate(self.acts[0], first=first, second=second)
                self.pays.append((a + b) / 2)
        return builder.frame()

    def step(self, pick):
        return None, self.pays[pick]


class Owned(Probe):
    """One decision; two to four owners, one marked, each owning one unmarked thing; a candidate for each
    owned thing. The thing of the marked owner pays 1. Only the owner's record tells them apart."""

    def begin(self):
        count = int(self.dice.integers(2, 5))
        self.marked = int(self.dice.integers(count))
        builder = Builder(self.schema)
        owners = [builder.record(self.kinds[1], [float(place == self.marked)]) for place in range(count)]
        self.order = [int(i) for i in self.dice.permutation(count)]
        for place in self.order:
            builder.candidate(self.acts[0], first=builder.record(self.kinds[2], owner=owners[place]))
        return builder.frame()

    def step(self, pick):
        return None, float(self.order[pick] == self.marked)


class Unseen(Probe):
    """One decision; one value that is a zero, or not visible, or not a value the thing has; three
    candidates in an order that changes. The request whose place matches the state pays 1. A machinery
    that reads "not visible" as zero cannot tell the first two apart."""

    def begin(self):
        self.state = int(self.dice.integers(3))
        builder = Builder(self.schema)
        builder.record(self.kinds[0], [(0.0, None, ...)[self.state]])
        self.order = [int(i) for i in self.dice.permutation(3)]
        for kind in self.order:
            builder.candidate(self.acts[kind])
        return builder.frame()

    def step(self, pick):
        return None, float(self.order[pick] == self.state)


class Secret(Probe):
    """One decision, one candidate; the reward is +1 or -1 and only the hidden part says which. With the
    hidden part the value is the reward; without it the value is 0."""

    def __init__(self, schema, told=True):
        super().__init__(schema)
        self.told = told

    def begin(self):
        self.sign = float(self.dice.choice((-1.0, 1.0)))
        builder = Builder(self.schema)
        builder.record(self.kinds[0])
        builder.candidate(self.acts[0])
        if self.told:
            builder.hide([self.sign] + [0.0] * (self.schema.hidden - 1))
        return builder.frame()

    def step(self, _pick):
        return None, self.sign


class Waiting(Probe):
    """A limit: nothing can be done but wait, and after `limit` waits the run ends as a loss (-1). The
    record shows how many waits are left. With k waits left the value is -gamma^(k-1)."""

    def __init__(self, schema, limit=4):
        super().__init__(schema)
        self.limit = limit

    def begin(self):
        self.left = self.limit
        return self.one(self.left / self.limit)

    def step(self, _pick):
        self.left -= 1
        return (None, -1.0) if self.left == 0 else (self.one(self.left / self.limit), 0.0)


class Leaving(Probe):
    """A limit with a way out: wait (nothing happens) or leave (the run ends, 1). At the limit the run
    ends as a loss (-1). The pick is to leave."""

    def __init__(self, schema, limit=4):
        super().__init__(schema)
        self.limit = limit

    def begin(self):
        self.left = self.limit
        return self.show()

    def show(self):
        builder = Builder(self.schema)
        builder.record(self.kinds[0], [self.left / self.limit])
        self.order = [int(i) for i in self.dice.permutation(2)]
        for kind in self.order:
            builder.candidate(self.acts[kind])
        return builder.frame()

    def step(self, pick):
        if self.order[pick] == 1:
            return None, 1.0
        self.left -= 1
        return (None, -1.0) if self.left == 0 else (self.show(), 0.0)


class Worth(Probe):
    """Three decisions like Choice, each paying 1 for the first kind of request and -1 for the second,
    in a state whose worth is drawn anew at every decision and shown on the record. The pick does not
    change with the worth: over a run the gains in worth, discounted like the rewards, add up to minus
    the worth at the start whatever is picked."""

    def begin(self):
        self.left = 3
        return self.show()

    def show(self):
        self.worth = float(self.dice.uniform(-2.0, 2.0))
        builder = Builder(self.schema)
        builder.record(self.kinds[0], [self.worth])
        self.order = [int(i) for i in self.dice.permutation(2)]
        for kind in self.order:
            builder.candidate(self.acts[kind])
        return builder.frame()

    def step(self, pick):
        reward = 1.0 if self.order[pick] == 0 else -1.0
        self.left -= 1
        return (None, reward) if self.left == 0 else (self.show(), reward)


def scatter(schema, dice, hidden=True):
    """A frame of random size and content: every part of the layout in use, nothing meant by it."""
    builder = Builder(schema, situation=int(dice.integers(schema.situations)))
    records = int(dice.integers(1, 8))
    for place in range(records):
        values = [(float(dice.normal()), None, ...)[int(dice.integers(3))] for _ in range(schema.slots)]
        builder.record(
            schema.kinds[int(dice.integers(len(schema.kinds)))],
            values,
            name=int(dice.integers(16)),
            owner=int(dice.integers(NO_RECORD, place)) if place else NO_RECORD,
        )
    for _ in range(int(dice.integers(1, 7))):
        builder.candidate(
            schema.acts[int(dice.integers(len(schema.acts)))],
            first=int(dice.integers(NO_RECORD, records)),
            second=int(dice.integers(NO_RECORD, records)),
        )
    if hidden:
        builder.hide(dice.normal(size=schema.hidden))
    return builder.frame()
