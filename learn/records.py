"""Read recorded runs (FOLDER/SEED.jsonl.gz, written by ftlenv.runner) for analysis. Reads only.

A record is one JSON object per line: a header, then decisions (the raw state the bot was shown the
masked form of, its actions and their results) mixed with event and fight lines, and the summary last.
A run's raw states are large, so a record is read as a stream and never held whole."""

import collections
import json
from pathlib import Path

from ftlenv import kinds

HARD = 2
ENDED = ("defeat", "victory")  # the game reached an ending; anything else is a fault or a stuck bot
OLDEST_FORMAT = 10


MARKED = "marked: a test tool wrote into the game, or it was played in a used process"


def lines(path, take=(kinds.PLAY,)):
    """The lines of a run of play's record as objects, in order. A run of a kind not taken, and one whose first
    line and summary say two things, is refused (ftlenv/kinds.py)."""
    return kinds.rows(path, take)


def summary(path):
    """-> (record format, the summary, the first raw state, whether any of its lines or its summary is marked: a test
    tool wrote into its game, or it began in a process that had played), the first three None when it lacks them."""
    form, last, first, marked = None, None, None, False
    for item in lines(path, (kinds.PLAY, kinds.FIXTURE)):
        marked = marked or "fixture" in item or "fixture" in (item.get("summary") or ())
        if "record" in item:
            form = item["record"].get("format")
        elif "summary" in item:
            last = item["summary"]
        elif first is None and "raw" in item:
            first = item["raw"]
    return form, last, first, marked


def says_fixture(path):
    """Whether its first line or its summary, each by itself, marks a record as a test fixture."""
    first, last = kinds.ends(path)
    told = [(first,), *([] if last is None else [(None, last)])]
    return any(kinds.of(*line).name == kinds.FIXTURE for line in told)


def marked_beside(folder):
    """The records of a folder that its summary.jsonl, beside them, says are marked. A row names its record by its
    seed, so this covers the records named by their seed; one with a name of its own is known by its own lines."""
    path = kinds.summary_file(Path(folder))
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    return {Path(folder) / f"{row['seed']}.jsonl.gz" for row in rows if "fixture" in row}


def why_not(form, last, first, marked):
    """Why a record is left out of the analysis, or None. The conditions: the current record format,
    Hard with Advanced Edition, a bot that saw only the observation, and a game that reached an ending;
    and no mark on any of its lines: a marked run is no run of play."""
    if marked:
        return MARKED
    if last is None or first is None:
        return "no summary or no decision"
    if form is None or form < OLDEST_FORMAT:
        return "older record format"
    if first.get("difficulty") != HARD or first.get("advanced_edition") is not True:
        return "not Hard with Advanced Edition"
    if last.get("cheat") is not False:
        return "the bot read hidden state"
    if last.get("outcome") not in ENDED:
        return "no game ending (" + str(last.get("outcome")) + ")"
    return None


def select(root, folders):
    """The records to analyse, in folder order then seed order -> (list of (path, summary), counts of
    what was left out and why). The same bot on the same seed in a later folder is a repeat of the same
    run and is left out: counting it twice would count one map twice."""
    chosen, left_out, seen = [], collections.Counter(), set()
    for folder in folders:
        paths = sorted(Path(root, folder).glob("*.jsonl.gz"), key=lambda p: p.name)
        beside = marked_beside(Path(root, folder))
        if not paths:
            left_out["folder holds no record: " + folder] += 1
        for path in paths:
            try:
                form, last, first, marked = summary(path)
            except kinds.NotTaken:
                left_out["no run of play of its own (a replay or a branch)"] += 1
                continue
            except kinds.Disagrees:
                left_out[MARKED if says_fixture(path) else "its first line and its summary say two kinds of run"] += 1
                continue
            except (EOFError, OSError, ValueError):
                left_out["unreadable record"] += 1
                continue
            reason = why_not(form, last, first, marked or path in beside)
            if reason is None and (last["bot"], last["seed"]) in seen:
                reason = "repeat of a bot and seed already taken"
            if reason is not None:
                left_out[reason] += 1
                continue
            seen.add((last["bot"], last["seed"]))
            chosen.append((path, last))
    return chosen, left_out


def decisions(path):
    """The record's decision lines, in order."""
    return (item for item in lines(path) if "raw" in item)
