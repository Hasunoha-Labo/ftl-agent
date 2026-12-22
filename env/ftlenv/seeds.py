"""What each seed may be used for, on the current numbering of the vanilla backend.

The owner's allocation (2026-11-29). A number keeps its kind across difficulty and Advanced Edition.
The number that counts is the one a run really starts from: the seed plus the salt.
  looking       runs are read to find faults and losses; results there support no claim
  scoring       only the score is taken, to compare candidates; reusable
  confirmation  one claim checks itself once on fresh numbers: one block per claim, the rest of it unused
  milestone     milestone claims, kept until then: one block per claim
  learning      the starts a training plays from (owner, 2026-12-01): a number is used once within one training,
                which the training keeps itself; census records which training a run was collected for
"""

KINDS = (  # kind, first, last, block size (None: no blocks)
    ("looking", 1, 1_000, None),
    ("scoring", 10_001, 12_000, None),
    ("confirmation", 100_001, 200_000, 1_000),
    ("milestone", 1_000_001, 1_010_000, 2_000),
    ("learning", 10_000_001, 1_000_000_000, None),
)
CRITERION = ("question", "decides", "direction", "stop")  # stated before the run, all or none


def kind(number):
    """-> (kind, block) for an allocated number, block being (first, last) of its block or None;
    None for a number that is not allocated."""
    for name, first, last, size in KINDS:
        if first <= number <= last:
            if size is None:
                return name, None
            start = first + (number - first) // size * size
            return name, (start, start + size - 1)
    return None


def refuse_unless_looking(numbers):
    """For the tools that play seeds outside census (gate, bench, startcheck, film): looking
    numbers only. Returns a refusal message, or None."""
    for number in numbers:
        found = (kind(number) or ("unallocated",))[0]
        if found != "looking":
            return f"only looking seeds (1-1000) may be played here; {number} is {found}"
    return None
