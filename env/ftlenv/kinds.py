"""What kind of run a record is, and the one way its lines are opened. A record is NAME/SEED.jsonl.gz as
runner.play writes it (the first line, then decisions and the fight record, the summary last), and census
writes the same summary into NAME/summary.jsonl.

    play      a run of play: nothing but a player's inputs, from the start to its end
    fixture   a test tool wrote something into the game
    replay    the requests of a recorded run, played again (scripts/replay.py)
    null      a branch that wrote back the number its parent had there
    once      a branch with a number of its own, which replaced the parent's once: the game sets its generator again
              from the seeds it has stored, as in the parent (kept seeds)
    mixed     a branch with a number of its own, which replaced the parent's and from there on is mixed into every seed
              the generator is set from (ftlenv/resets.py)
    mixed_null  a branch that wrote back the parent's number and mixes the resets with what leaves every seed as it is

What a run is, its first line says and its summary says again. Neither is believed alone: where they say
different things of one run (or say it wrongly), Disagrees is raised and nothing is counted of it. So it is where
the summary tells what became of mixed resets ("resets") and the kind is one that mixes none. A record cut short has
no summary, and its first line alone says what it is. The formats before FIRST said it on either line.

Whoever opens a record opens it here (rows) and names the kinds it takes: what is not named is refused
(NotTaken). Only runner.py opens one for writing. The rule records-are-opened-by-kind (rules/) and the test
beside it hold every script to this.
"""

import gzip
import json
import zlib
from collections import Counter
from typing import NamedTuple

PLAY, FIXTURE, REPLAY, NULL, ONCE = "play", "fixture", "replay", "null", "once"
MIXED, MIXED_NULL = "mixed", "mixed_null"
KINDS = (PLAY, FIXTURE, REPLAY, NULL, ONCE, MIXED, MIXED_NULL)
BRANCHES = (NULL, ONCE, MIXED, MIXED_NULL)
NULLS = (NULL, MIXED_NULL)  # with the parent's own number: held to the parent to its last line
MIXING = (MIXED, MIXED_NULL)  # into every reset: their mark has "mix", the key
# the first record format whose first line says it in every case, so that both lines must agree
FIRST = 10
ABSENT = object()


class Disagrees(ValueError):
    """The places where a record says what kind of run it is say different things, or say no kind there is."""


class NotTaken(ValueError):
    """A run of a kind the reader did not name."""


class Kind(NamedTuple):
    name: str
    mark: dict | None  # of a replay or a branch what its mark holds, of a fixture what the tool wrote


def _of_mark(mark, where):
    if mark is ABSENT:
        return Kind(PLAY, None)
    if not isinstance(mark, dict):
        raise Disagrees(f"{where}: {mark!r:.80} is no mark of a run")
    for name in (REPLAY, "branch"):
        if name in mark:
            if len(mark) > 1 or not isinstance(mark[name], dict):
                raise Disagrees(f"{where}: a {name} with {sorted(set(mark) - {name})} beside it, or no dict")
            if mark[name].get("kind") not in (None, *((REPLAY,) if name == REPLAY else BRANCHES)):
                raise Disagrees(f"{where}: {mark[name]['kind']!r:.80} is no kind of {name}")
            if (mark[name].get("kind") in MIXING) != ("mix" in mark[name]):
                raise Disagrees(f"{where}: kind {mark[name].get('kind')!r} with mix {mark[name].get('mix')!r}")
            if name == REPLAY:
                return Kind(REPLAY, mark[name])
            # a record from before the kind was on the line: the index says it
            said = mark[name].get("kind") or (NULL if mark[name].get("index") is None else ONCE)
            return Kind(said, mark[name])
    return Kind(FIXTURE, mark)


def of(first, *summaries):
    """-> the Kind. first: the record's first line (parsed; a line of a format from before, which had none,
    gives nothing); summaries: what each place that holds the run's summary says (none: cut short)."""
    for where, line in (("the first line", first), *(("the summary", summary) for summary in summaries)):
        if not isinstance(line, dict | None):
            raise Disagrees(f"{where}: {line!r:.80} is no line of a record")
    head = first if first and ("record" in first or "fixture" in first) and "raw" not in first else None
    told = [("the first line", (head or {}).get("fixture", ABSENT) if head else ABSENT)]
    told += [("the summary", summary.get("fixture", ABSENT)) for summary in summaries]
    written = (head or {}).get("record", {})
    if not isinstance(written, dict):
        raise Disagrees(f"the first line: {written!r:.80} is no record's")
    number = written.get("format")
    if type(number) is int and number >= FIRST:
        said = told
    else:
        said = [(where, mark) for where, mark in told if mark is not ABSENT] or told[:1]
    kinds = [_of_mark(mark, where) for where, mark in said]
    for kind, (where, _) in zip(kinds, said, strict=True):
        if kind != kinds[0]:
            marks = [(at, "no mark" if mark is ABSENT else mark) for at, mark in said]
            raise Disagrees(f"{said[0][0]} says {kinds[0].name}, {where} says {kind.name}: {marks!r:.200}")
    if kinds[0].name not in MIXING and any("resets" in summary for summary in summaries):
        raise Disagrees(f"a {kinds[0].name} run mixes no resets, and its summary tells what became of mixed ones")
    return kinds[0]


def _lines(path):
    """The record's lines, the text, one by one. A body that is damaged is an OSError (gzip.BadGzipFile) as a damaged
    header or check sum is: gzip lets zlib's own error through, which is none of those a reader expects of a file."""
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        try:
            yield from lines
        except zlib.error as error:
            raise gzip.BadGzipFile(f"{path}: its body is damaged ({error})") from error


def first_line(path):
    """The first line of a record as it is on the disk, the text."""
    return next(_lines(path), "")


def ends(path):
    """-> (the record's first line, its summary), parsed, each None where the record has none. The whole file
    is read, and those two lines of it parsed."""
    first = last = None
    for line in _lines(path):
        first = line if first is None else first
        last = line
    if first is None:
        return None, None
    row = json.loads(last)
    return json.loads(first), row.get("summary") if isinstance(row, dict) else None


def start(path):
    """-> (the record's first line or None, its first decision's line or None), read no further, without
    what keeps it from being read whole: a record cut off before it has a decision has none."""
    first = None
    try:
        for line in _lines(path):
            row = json.loads(line)
            first = row if first is None else first
            if not isinstance(row, dict):
                break
            if "raw" in row:
                return first, row
            if not ("record" in row or "fixture" in row):
                break
    except (OSError, EOFError, ValueError):
        pass
    return first, None


def of_record(path):
    """-> the Kind of a record. Disagrees when its first line and its summary do. A record that cannot be read
    whole has no summary to agree with: its first line alone says."""
    try:
        first, summary = ends(path)
    except (OSError, EOFError, ValueError):
        first, summary = start(path)[0], None
        if first is None:
            raise
    return of(first, *([] if summary is None else [summary]))


def rows(path, take=(PLAY,)):
    """The record's lines, parsed, in order, one by one. take: the kinds the reader takes; a run of another is
    NotTaken before its first line, and one whose first line and summary differ is Disagrees. A record that
    cannot be read whole raises where it breaks: OSError (a damaged file), EOFError (a cut one) or ValueError."""
    kind = of_record(path)
    if kind.name not in take:
        raise NotTaken(f"{path}: a {kind.name} run is not among those taken ({', '.join(take)})")
    for line in _lines(path):
        yield json.loads(line)


def count(kinds):
    """How many of each kind, as text: "16 play, 2 once". None among them: whose kind is not known."""
    found = Counter("whose first line and summary differ" if kind is None else kind.name for kind in kinds)
    return ", ".join(f"{found[name]} {name}" for name in (*KINDS, *sorted(set(found) - set(KINDS))) if found[name])


def told(path):
    """-> the Kind of a record, None where it cannot be known: its two lines differ, or it has not even one."""
    try:
        return of_record(path)
    except (Disagrees, OSError, EOFError, ValueError):
        return None


def summary_file(folder):
    """Where census writes the summary of each of a folder's runs, one line each."""
    return folder / "summary.jsonl"


def summaries(folder):
    """The lines of census's summary file, each with the Kind of its run: what that line and the first line of
    the run's record say together, None where they differ (nothing is counted of such a run). A run without
    a record has its line alone. -> [(summary, Kind or None)]; no file: None."""
    path = summary_file(folder)
    if not path.exists():
        return None
    out = []
    for text in path.read_text(encoding="utf-8").splitlines():
        summary = json.loads(text)
        record = folder / f"{summary['seed']}.jsonl.gz"
        first = closing = None
        if record.exists():
            try:
                first, closing = ends(record)
            except EOFError:
                first = start(record)[0]
        try:
            kind = of(first, summary, *([closing] if closing else []))
            if record.exists() and not closing and kind.name == PLAY:
                kind = None
        except Disagrees:
            kind = None
        out.append((summary, kind))
    return out
