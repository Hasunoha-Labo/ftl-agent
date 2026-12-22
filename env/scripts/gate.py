"""The behaviour gate. Run inside the container after any change to the environment:

    python3 /env/scripts/gate.py [--seeds 1-12] [--record]

It plays the baseline bot, and the test bots of the one-at-a-time loop (ONE_AT_A_TIME), on fixed seeds and
fails (exit code 1) unless
  1. the game binary is the pinned one,
  2. every run ends without an environment fault,
  3. every run reproduces the stored golden run: every line of its record whole, key for key, a
     missing key and a null told apart, and every value by its type as well, but for the values of the
     fields of EXCLUDED (each with its reason: a number, in its place, in both or in neither). What
     differs is reported by what it is of: raw state and actions, what the bot was given (the digest
     of the visible observation, "seen", and the observations at the boundaries of an advance; a change
     in the mask alone changes them), the answers to its requests, the fight record (ftlenv/events.py),
     the fight result lines (ftlenv/fightlog.py), and everything else of the lines (the rest of a
     decision's line, the first line, the summary, each line's kind and number in order, so that a line
     moved is a difference). A difference in one does not hide a difference in another. A golden run
     without a fight record, in another format than this code reads (its first line names it), cut short,
     or without "seen", fails,
  4. every seed played again right after, in a fresh process, gives the same by the same comparison,
     also in the order of the keys of every object of every line, and the second play has no
     environment fault either,
     What each decision's bot was given is besides what today's mask gives of the run's own state and sounds
     (own_seen_difference). The observations at the boundaries of an advance cannot be: the states they were made of are
     not recorded, so they are held to the golden run and to the second play only,
  5. simple invariants hold on every recorded state,
  6. every kind of line the fight record can write (events.KINDS, and within a kind the acts, the systems that switch,
     who changes what an AI asks for, ...: lines_possible) is in at least one of the runs that nothing was written into
     (a fixture of EXTRA), but those named with the reason in NOT_MET; and none of those is. Not checked where not every
     golden run is played (--seeds, --no-extra).
The first differing decision and the fields that differ are printed.

Golden runs live outside the repository (they contain the game's text). --record replaces them, on
purpose, after a change that is meant to alter behaviour. It installs nothing unless every check
above but the comparison with the old golden runs passes for every seed, and nothing where an old
golden run had a kind of line (fight record, fight result lines, ...) the new one has none of; the
number of lines of each kind, old and new, is printed where it changed. Then it installs all of them
at once at the end (each file written beside the old one and renamed over it).

--added NAME,... is for the run just before such a re-recording, after fields were added to the raw state or
to a decision's line (and passed to the bot) on purpose. A key of one of those names is set aside only where
the golden run has nothing at that place (no key, or None); everything else is compared as usual. What the
bot was given is checked twice: the mask of today, applied to the golden run's own states and with the added
names set aside where they are None and its version number allowed to be any earlier one (adding a field
bumps it, in the summary too), must still give the stored "seen"; and it must give the new states the same
as the golden ones, apart from the added names. The fight record is compared in full. It shows that
everything recorded before reproduces; it never passes the gate, and never records: the golden runs are
re-recorded after it.
"""

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vanilla"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlenv import env as E
from ftlenv import events, kinds, seeds
from ftlenv.bots import BOTS
from ftlenv.bots.simple import SimpleBot
from ftlenv.events import FORMAT
from ftlenv.game import GAME_SHA256, result_name
from ftlenv.runner import ONE_REQUEST_LIMITS, limits, play
from ftlenv.visible import VERSION, ObservationError, digest, mask
from rosterfixture import RosterEnv
from vgame import FILES, VanillaEnv

# golden runs beyond --seeds, each a case by its name (the golden run's file name) under its own conditions: its
# seed (the name, where that is a number), start options for the game (as census --difficulty and --advanced give
# them), the coverage aid (census --cheat), the bot with its arguments, and what is written into the game
# (rosterfixture.py), so that kinds the ordinary seeds never reach are guarded too. A run that is written to is marked
# on its first line and in its summary as any such run (runner.play): it is compared here, and counted nowhere
EXTRA = {
    "315": {},  # leaving a fight by our own jump, bombs, a surrender (e3-final-cases 315)
    "352": {},  # the sun's hull damage at a beacon (e3-final-cases 352)
    # Hard, Advanced Edition, under the coverage aid, to the flagship's last stage and the victory:
    # artillery, the flagship's stages, anti-ship battery shots, beams, shots met by shots, a death effect, a getaway
    # (e4-boss 685)
    "685": {"start": {"difficulty": 2, "advanced": True}, "cheat": True},
    # the same with the aid's hits 4 game seconds apart, so that the flagship lives long enough for its surges:
    # its barrage, the surge's drones, its super shield (e5-fix2 680)
    "680": {"start": {"difficulty": 2, "advanced": True}, "cheat": True, "boost": {"enemy_interval": 4}},
    # fixtures (vanilla/lua/boost.lua: breaches, and the ends of cloak and mind control, that ordinary play does not
    # bring about): the AI's orders to its doors, boarders called back, what a hack ends (e5-h6 615)
    "615": {
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "boost": {"enemy_interval": 2, "breach_interval": 2, "stop": "hack"},
    },
    # fixture: cloak and mind control ended by damage, a hack by its drone's end, the drones a shot met (e5-h4 684)
    "684": {
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "boost": {"enemy_interval": 10, "breach_interval": 3, "stop": "damage"},
    },
    # fixture: cloak, hack and mind control ended by their ship's escape (e5-t1 619)
    "619": {
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "boost": {"enemy_interval": 3, "stop": "jump"},
    },
    # fixture: members under mind control that are killed and put out of the game; a burst cut short by a jump (e5-s2
    # 621)
    "621": {
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "boost": {"enemy_interval": 10, "stop": "lose"},
    },
    # fixture: the flagship left as it fires its barrage: its shots wait in a ship that is gone (e5-y3 617)
    "617": {
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "boost": {"enemy_interval": 1, "stop": "barrage"},
    },
    # an AI that gives its mind control up itself (e5-n4c 681)
    "681": {"start": {"difficulty": 2, "advanced": True}, "cheat": True},
    # an enemy's stalemate clock (e5-n3 633)
    "633": {"start": {"difficulty": 2, "advanced": True}},
    # a hack ended as its ship, the enemy, jumps away (e5-ps-a 956)
    "956": {"start": {"difficulty": 2, "advanced": True}},
    # a member under mind control that dies (e5-o977b 977)
    "977": {"start": {"difficulty": 2, "advanced": True}, "bot": "upgrade-driver-v3"},
    # the player's own orders to the crew (e5-h5 616)
    "616": {"start": {"difficulty": 2, "advanced": True}, "bot": "crew-driver-v1"},
    # a ninth member of an event's: the crew screen held open, a member dismissed from it; then the stations saved, and
    # the crew sent back to them
    "684-full-ship": {
        "seed": 684,
        "start": {"difficulty": 2, "advanced": True},
        "cheat": True,
        "bot": "roster-driver-v3",
        "bot_options": {"after_full": True, "keep": 8},
    },
    # fixture, written into the game: a Crystal's lockdowns, and no fuel: the distress switch, both ways, with the waits
    # after it; dismissals by the key
    "303-crystal": {
        "seed": 303,
        "start": {"difficulty": 2, "advanced": True},
        "bot": "roster-driver-v3",
        "fixture": {"crew": ["crystal"], "fuel": 0},
    },
}
# what no golden run has, and why. A line a run comes to have is taken off here (the gate fails until it is)
NOT_MET = {
    "act battery": "waits for the player's operation; the AI's (ShipAI::OnLoop, 0x5e126e) cannot be: no enemy ship in "
    "the game's data has a backup battery, and a ship gets no system its blueprint lacks (ShipManager::AddSystem, "
    "0x4c410d)",
    "switch battery": "the same",
    "act stop_hack by new_target": "waits for the player's hacking: the AI orders none while its hack is on "
    "(CombatAI::OnLoop, 0x5dbe4a), and 0x642796 stops one for another",
    "act mind_release by none_held": "cannot be: 0x643eda is reached with an empty list alone (0x643c74), whose last "
    "member has its own line (mind_lost) before it",
    "act mind_lost by dead": "waits for a clone bay on the player's ship (the store's operation): a death has its "
    "animation first (dying, 0x643ba6); CrewMember::Kill has none, and its ship's loop has put the member out of the "
    "game by the system's next unless it waits to be cloned (fixtures: e5-s2; AddSystem in e5-y5 and the mark alone in "
    "e5-y6 end in environment faults)",
    "act mind_lost by not_controlled": "waits for the player's mind control: the mark is cleared outside the holder by "
    "SetOutOfGame, Kill and CrewMember::OnLoop's death (each another end first) and by another ship's MindSystem",
}
# and those of the one-at-a-time loop (runner.one_request), with every observation an advance looked at: the
# seeds of advance_event reach every stop and every listed change that 32 such runs reached (adv11-one-a), an
# entry that fired being named in an answer; those of advance_medium, the kind no listed change stops, are two;
# that of advance_frame, in a fight fifteen of them and one advance_medium, has every way one of them ends
# (its frame, an event, the end of the game)
HARD = {"start": {"difficulty": 2, "advanced": True}, "boundaries": True, "limits": ONE_REQUEST_LIMITS}
ONE_AT_A_TIME = [
    *((seed, {**HARD, "bot": "one-request-event"}) for seed in (959, 973, 980)),
    *((seed, {**HARD, "bot": "one-request-medium"}) for seed in (951, 954)),
    (952, {**HARD, "bot": "one-request-frame"}),
]
# the one list of what is not compared, by line kind and place, with why. Of these the value alone is left
# out (compared): the field is compared as one that is there, and must be a number. Nothing else is: the
# bridge's loop counter (raw.tick, raw.last_arrival) was once, and reproduces: a process is told what to
# do by commands alone and its loops run only for them (main.lua, before_loop).
CLOCK = "seconds of the wall clock, another number in every play"
EXCLUDED = {
    ("decision", ".step.wall"): CLOCK,
    ("summary", ".summary.wall"): CLOCK,
    ("summary", ".summary.launch_wall"): CLOCK,
    ("summary", ".summary.step_wall"): CLOCK,
    ("summary", ".summary.combat_wall"): CLOCK,
}
# what two runs of the same seed under different conditions of the process may differ in (film.py and
# startcheck.py compare such runs; the gate's own comparison leaves none of it out)
SKIP = {"tick", "last_arrival", "wall", "rng_trace"}
# the fields of a decision's line that are compared by themselves (record_differences); every other is compared as
# one of the line's
APART = ("raw", "heard", "actions", "seen", "results")
GAME = FILES / "FTL.amd64"
GOLDEN = Path("/env/golden/vanilla")


def clean(value, skip=frozenset(SKIP)):
    if isinstance(value, dict):
        return {key: clean(item, skip) for key, item in value.items() if key not in skip}
    if isinstance(value, list):
        return [clean(item, skip) for item in value]
    return value


def set_aside(new, old, names):
    """`new` without the keys of these names that `old` does not have at the same place (no key, or
    None). Lists are walked element by element where both have the same length; elsewhere nothing is
    set aside, so that the difference shows."""
    if isinstance(new, dict) and isinstance(old, dict):
        return {
            key: set_aside(value, old.get(key), names)
            for key, value in new.items()
            if not (key in names and old.get(key) is None)
        }
    if isinstance(new, list) and isinstance(old, list) and len(new) == len(old):
        return [set_aside(a, b, names) for a, b in zip(new, old, strict=True)]
    return new


def decisions(path, skip=frozenset()):
    """-> one dict per decision: raw (the state, without the keys of `skip`), state (as recorded, for the mask),
    heard (its other input, or None), actions, seen (digest of what the bot was given, or None), answers; has: which
    of APART the line has."""
    return [
        {
            "n": row["n"],
            "has": [name for name in APART if name in row],
            "raw": clean(row["raw"], skip) if skip else row["raw"],
            "state": row["raw"],
            "heard": row.get("heard"),
            "actions": row.get("actions"),
            "seen": row.get("seen"),
            "answers": row.get("results"),
        }
        for row in rows_of(path)
        if line_kind(row)[0] == "decision"
    ]


def differences(a, b, path=""):
    """The places where two values differ: a key only one has is a difference, and so is a value of
    another type (null, true and 1 are three values)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            place
            for key in sorted(set(a) | set(b))
            for place in (differences(a[key], b[key], f"{path}.{key}") if key in a and key in b else [f"{path}.{key}"])
        ]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for index, (x, y) in enumerate(zip(a, b, strict=True)) for d in differences(x, y, f"{path}[{index}]")]
    return [] if type(a) is type(b) and a == b else [path]


# what stands for the value of a field of EXCLUDED: nothing a line can carry (JSON has no such value)
TAKEN = ...
ABSENT = object()


def is_clock(value):
    return type(value) in (int, float) and math.isfinite(value)


def misplaced(row):
    """A field of EXCLUDED that is no number where it stands in this line: None, or the first."""
    kind = line_kind(row)[0]
    for of, place in EXCLUDED:
        at = row if of == kind else {}
        for name in place.strip(".").split("."):
            at = at.get(name, ABSENT) if isinstance(at, dict) else ABSENT
        if of == kind and at is not ABSENT and not is_clock(at):
            return f"{place} is {at!r:.60}, not a number"
    return None


def misplaced_clocks(path):
    """The first such field of a record: None, or where."""
    for index, row in enumerate(rows_of(path)):
        wrong = misplaced(row)
        if wrong:
            return f"line {index + 1}: {wrong}"
    return None


def compared(kind, row):
    """A line with TAKEN for the numbers of the fields of EXCLUDED."""
    row = dict(row)
    for of, place in EXCLUDED:
        if of != kind:
            continue
        *way, last = place.strip(".").split(".")
        at = row
        for name in way:
            if not isinstance(at.get(name), dict):
                break
            at[name] = dict(at[name])
            at = at[name]
        else:
            if is_clock(at.get(last)):
                at[last] = TAKEN
    return row


def first_difference(a, b, added=frozenset()):
    """Raw state, what was heard and actions: None if the two runs agree at every decision, else where they first
    part. With `added`, those keys are set aside in `a` where `b` has nothing (set_aside)."""
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        fields = differences(set_aside(x["raw"], y["raw"], added) if added else x["raw"], y["raw"])
        if fields:
            return f"decision {index}: {len(fields)} fields, e.g. {fields[:4]}"
        if differences(x["heard"], y["heard"]) and not ("heard" in added and y["heard"] is None):
            return f"decision {index}: what was heard"
        if differences(x["actions"], y["actions"]):
            return f"decision {index}: the actions"
        if [name for name in x["has"] if name in y["has"] or name not in added] != y["has"]:
            return f"decision {index}: the line has {x['has']} against {y['has']}"
    if len(a) != len(b):
        return f"length: {len(a)} decisions against {len(b)}"
    return None


def line_order_difference(x, y):
    for part in dict.fromkeys([*x, *y]):
        if part not in x or part not in y or repr(x[part]) != repr(y[part]):
            return f"the text of the {part}"
    if list(x) != list(y):
        return "the order of its fields"
    return None


def first_order_difference(a, b):
    """None if the lines of two runs' records are the same texts, the order of the keys of every object
    included (EXCLUDED aside), else the first line that is not. Two processes given the same must write
    the same: the order is the one the game's Lua walks its tables in, and results are texts of it."""
    texts = ([compared(line_kind(row)[0], row) for row in rows_of(path)] for path in (a, b))
    for index, (x, y) in enumerate(zip(*texts, strict=False)):
        if why := line_order_difference(x, y):
            return f"line {index + 1}: {why}"
    return None


def seen_difference(a, b):
    """What the bot was given, at every decision: None if the same everywhere, else how many differ and
    the first. A run without "seen" is a difference."""
    if any(row["seen"] is None for row in (*a, *b)):
        return 'a run without "seen" (re-record: just golden)'
    differ = [index for index, (x, y) in enumerate(zip(a, b, strict=False)) if x["seen"] != y["seen"]]
    if not differ:
        return None
    return f"{len(differ)} decisions (first {differ[0]}: {a[differ[0]]['seen']} against {b[differ[0]]['seen']})"


def own_seen_difference(run):
    """What a run says the bot was given is what the mask gives its own states and sounds: None, or where not."""
    for index, row in enumerate(run):
        try:
            given = digest(mask(row["state"], row["heard"]))
        except ObservationError as error:
            return f"decision {index}: {error}"
        if row["seen"] != given:
            return f"decision {index}: seen is {row['seen']!r:.40}, and the mask gives its state {given}"
    return None


def added_seen_difference(a, b, added):
    """With `added`: what the bot was given, apart from the added names. None, or where it parts.
    Two things are checked at every decision: today's mask on the golden state, with the added names
    set aside where they are None and with any version number up to today's, still gives the stored
    digest (the mask changed nothing else); and
    today's mask gives the new state what it gives the golden one, apart from the added names."""
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        old = mask(y["state"], y["heard"])
        before = set_aside(old, old, added)
        # adding a field bumps the mask's version: the stored digest may be of an earlier one
        if not any(digest(dict(before, version=v)) == y["seen"] for v in range(old["version"], 0, -1)):
            return f"decision {index}: the mask gives the golden state more than the added names"
        fields = differences(set_aside(mask(x["state"], x["heard"]), old, added), before)
        if fields:
            return f"decision {index}: what the bot was given, {len(fields)} fields, e.g. {fields[:4]}"
    return None


def looked_at_difference(path, other, added=frozenset()):
    """None if the observations at the boundaries of every advance are the same, else where they first part;
    with `added`, apart from the added names (set_aside) and the mask's version number."""
    for new, old in zip(*(lines_of(one, "boundaries") for one in (path, other)), strict=False):
        pair = new, old
        if added:
            without = clean(old, {"version"})
            pair = [set_aside(clean(row, {"version"}), without, added) for row in (new, old)]
        fields = differences(*pair)
        if fields:
            return f"the boundaries of decision {old['of']}: {len(fields)} fields, e.g. {fields[:4]}"
    return None


def rows_of(path):
    """Only the named fixture case and its repeat take fixture records; ordinary cases take runs of play."""
    name = path.name.removeprefix("again-").removesuffix(".jsonl.gz")
    take = (kinds.FIXTURE,) if "fixture" in EXTRA.get(name, {}) else (kinds.PLAY,)
    return list(kinds.rows(path, take))


def line_kind(row):
    """What a line of a run's record is, with its number: ("decision", n), ("events", after decision),
    ("fight", number), ("record",) for the format line, ("summary",)."""
    if "raw" in row:
        return ("decision", row["n"])
    if "events" in row:
        return ("events", row["after"])
    if "fight" in row:
        return ("fight", row["fight"]["fight"])
    if "boundaries" in row:
        return ("boundaries", row["of"])
    if "sounds" in row:
        return ("sounds", row["after"])
    return (next(iter(row)),)


def lines_of(path, kind):
    """The run's lines of one kind, in order, as they are compared."""
    return [compared(kind, row) for row in rows_of(path) if line_kind(row)[0] == kind]


def first_line_difference(a, b, name, without=()):
    """None if two lists of lines are the same but for the fields of `without`, else the first that is
    not. name(line): what it is called."""
    for x, y in zip(a, b, strict=False):
        fields = differences(*({key: row[key] for key in row if key not in without} for row in (x, y)))
        if fields:
            return f"{name(x)}: {len(fields)} fields, e.g. {fields[:4]}"
    if len(a) != len(b):
        return f"length: {len(a)} lines against {len(b)}"
    return None


def with_version_raised(old, new):
    """The golden run's summary line, its mask version the code's where the new run's is and the golden's is an earlier
    one: what adding a field to the mask does (--added)."""
    was, now = (line["summary"].get("mask_version") for line in (old, new))
    if type(was) is type(now) is int and was < now == VERSION:
        return {**old, "summary": {**old["summary"], "mask_version": now}}
    return old


def first_layout_difference(a, b, added=frozenset()):
    """None if the two runs' records have the same lines in the same order (each line's kind and
    number) and the same in every field no other comparison is of, else where they first part."""
    rows_a, rows_b = rows_of(a), rows_of(b)
    for index, (x, y) in enumerate(zip(map(line_kind, rows_a), map(line_kind, rows_b), strict=False)):
        if x != y:
            return f"line {index + 1}: {x} against {y}"
    if len(rows_a) != len(rows_b):
        return f"length: {len(rows_a)} lines against {len(rows_b)}"
    for kind in dict.fromkeys(line_kind(row)[0] for row in rows_a):
        if kind not in ("events", "fight", "boundaries"):
            without = APART if kind == "decision" else ()
            lines, others = lines_of(a, kind), lines_of(b, kind)
            if added and kind == "summary":
                others = [with_version_raised(y, x) for x, y in zip(lines, others, strict=True)]
            found = first_line_difference(lines, others, line_kind, without)
            if found:
                return found
    return None


def record_differences(path, other, added=frozenset()):
    """-> [(what, difference)] for each of the comparisons of two runs' records that found one. Between
    them they compare every field of every line, but for EXCLUDED."""
    run, old = decisions(path), decisions(other)
    results = [[{"n": row["n"], "results": row["answers"]} for row in rows] for rows in (run, old)]
    found = [
        ("state", first_difference(run, old, added)),
        ("given", added_seen_difference(run, old, added) if added else seen_difference(run, old)),
        ("given", looked_at_difference(path, other, added)),
        ("answers", first_line_difference(*results, lambda row: ("decision", row["n"]))),
        ("record", first_line_difference(lines_of(path, "events"), lines_of(other, "events"), line_kind)),
        ("fights", first_line_difference(lines_of(path, "fight"), lines_of(other, "fight"), line_kind)),
        ("layout", first_layout_difference(path, other, added)),
        ("clocks", misplaced_clocks(path) or misplaced_clocks(other)),
    ]
    return [(what, difference) for what, difference in found if difference]


def against_golden(path, stored, added=frozenset()):
    """record_differences, what the new run says the bot was given (the golden run's is held to it, or, with `added`,
    to the mask: added_seen_difference), and that the golden run is one this code reads whole."""
    found = record_differences(path, stored, added)
    if own := own_seen_difference(decisions(path)):
        found.append(("own", own))
    stored_format = events.format_of(rows_of(stored))
    if stored_format != "current":  # its lines are of another kind: what differs in them says nothing more
        found = [item for item in found if item[0] not in ("fights", "layout")]
        found.append(("fights", f"the golden run is {stored_format} (format {FORMAT} is read)"))
    if not lines_of(stored, "events"):
        found = [item for item in found if item[0] != "record"] + [("record", "none stored")]
    return found


WHAT = {
    "state": "raw state or actions",
    "given": "what the bot was given",
    "own": "what the run says the bot was given, against its own states,",
    "answers": "answers to the requests",
    "record": "fight record",
    "fights": "fight result lines",
    "layout": "lines of the record, their other fields or the summary",
    "clocks": "wall clock",
}


def broken_invariants(run):
    problems = []
    for index, row in enumerate(run):
        raw = row["raw"]
        player = raw.get("player")
        if not player:
            continue
        if not 0 <= player["hull"] <= player["max_hull"]:
            problems.append(f"decision {index}: hull {player['hull']} outside 0..{player['max_hull']}")
        reactor = player.get("reactor") or {}
        if reactor and reactor["used"] > reactor["max"]:
            problems.append(f"decision {index}: reactor uses {reactor['used']} of {reactor['max']}")
        if raw.get("errors"):
            problems.append(f"decision {index}: collector errors {raw['errors']}")
    return problems[:3]


def install(new_runs, golden):
    """Put the new golden runs in place, each written beside the old file and renamed over it."""
    golden.mkdir(parents=True, exist_ok=True)
    for path in new_runs:
        part = golden / f".{path.name}.new"
        part.write_bytes(path.read_bytes())
        os.replace(part, golden / path.name)


def kinds_counted(path):
    """How many lines of each kind a run's record has (decision, events, fight, ...)."""
    counts = {}
    for row in rows_of(path):
        kind = line_kind(row)[0]
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def lost_lines(path, stored):
    """Re-recording: the kinds of line (fight record, fight result lines, ...) the old golden run had
    and the new run has none of."""
    if not stored.exists():
        return []
    old, new = kinds_counted(stored), kinds_counted(path)
    return [kind for kind in old if kind != "record" and not new.get(kind)]


def file_of(seed, conditions):
    """A golden run's name: its seed's, after its bot's where that plays the one-at-a-time loop."""
    bot = conditions.get("bot", SimpleBot.name)
    return f"{bot}-{seed}.jsonl.gz" if getattr(BOTS[bot], "one_request", False) else f"{seed}.jsonl.gz"


def played(environment, seed, conditions, path):
    """One run under its conditions, recorded at `path`. -> its summary"""
    bot = BOTS[conditions.get("bot", SimpleBot.name)]
    looked = {"boundaries": True} if conditions.get("boundaries") else {}
    cheat = conditions.get("cheat", False)
    return play(
        environment,
        bot(**conditions.get("bot_options", {})),
        seed,
        log_path=path,
        cheat=cheat,
        **looked,
        **limits(bot, conditions),
    )


# the ways a cloak, a hack and mind control end, by the act and by whom (events.ACT_SITES): each a place of its own in
# the game, with its own hook
ENDINGS = {
    f"act {what} by {by}"
    for what, ways in {
        "cloak": ("expired", "hacked", "not_working", "jump"),
        "stop_hack": ("ai", "ship_destroyed", "jump", "new_target", "drone_destroyed"),
        "mind_release": ("ai", "jump", "hack_ended", "hacked", "expired", "ship_destroyed", "none_held"),
        "mind_lost": ("no_power", "out_of_game", "dying", "dead", "not_controlled"),
    }.items()
    for by in ways
}


def lines_possible():
    """Every kind of line of the fight record, named as lines_written names them."""
    parts = {
        "act": events.ACTS,
        "request": set(events.REQUEST_SITES.values()),
        "dropped": events.DROPS,
        "switch": ("cloaking", "battery", "hacking", "mind"),
        "unit": events.UNIT_LISTS,
        "verdict": events.VERDICTS,
        "intent": events.INTENT_FLAGS,
        "repeats": events.REPEATING,
    }
    return {*events.KINDS.values(), *(f"{kind} {part}" for kind, names in parts.items() for part in names), *ENDINGS}


def lines_written(path):
    """The kinds of line of one run's fight record: each record's kind, and the part of it that tells two apart."""
    part_of = {"act": "what", "request": "by", "dropped": "how", "switch": "system", "unit": "list", "repeats": "of"}
    part_of["verdict"] = "projectile"
    found = set()
    rows = rows_of(path)
    version = events.format_of(rows)
    if version != "current":
        raise ValueError(
            f"{path}: recorded in an earlier format" if version == "earlier" else f"{path}: {version} record"
        )
    for row in rows:
        if "events" not in row:
            continue
        for event in row["events"]:
            fields = events.named(event)
            kind = fields["kind"]
            found.add(kind)
            if kind in part_of:
                found.add(f"{kind} {fields[part_of[kind]]}")
            if kind == "act" and fields["after"] < (fields["before"] if type(fields["before"]) is int else 0):
                found |= {f"act {fields['what']} by {fields['by']}"} & ENDINGS
            if kind == "intent":
                bits = fields["before"] | fields["after"]
                found |= {f"intent {name}" for index, name in enumerate(events.INTENT_FLAGS) if bits >> index & 1}
    return found


def lines_not_covered(paths):
    """What the golden runs' records do not show of what the format can write, beyond NOT_MET; and what of NOT_MET
    they do."""
    found = set().union(*map(lines_written, paths))
    unknown = [f"the record has {name!r}, which lines_possible does not name" for name in found - lines_possible()]
    missing = [f"no golden run has {name!r} (nor does NOT_MET)" for name in lines_possible() - found - NOT_MET.keys()]
    return sorted(unknown + missing + [f"a run has {name!r}: take it off NOT_MET" for name in found & NOT_MET.keys()])


def seed_of(name, conditions):
    return conditions["seed"] if "seed" in conditions else int(name)


def gate_case(environment, name, conditions, work, golden, added, record):
    """Play one case twice under its conditions and compare. -> (its run's path, the line to print,
    failures, differences from its golden run)."""
    failures, against = [], []
    seed = seed_of(name, conditions)
    path = work / file_of(name, conditions)
    name = f"seed {name}" + (f" ({conditions['bot']})" if "bot" in conditions else "")
    summary = played(environment, seed, conditions, path)
    run = decisions(path)
    line = f"{name}{' ' + str(conditions) if conditions else ''}: {result_name(summary)}, {len(run)} decisions"
    if summary["outcome"] == "env_failure":
        failures.append(f"{name}: environment fault {summary.get('failure')}: {summary.get('detail')}")
    for problem in broken_invariants(run):
        failures.append(f"{name}: {problem}")
    if own := own_seen_difference(run):  # also where no golden run is compared, and stops a recording
        failures.append(f"{name}: {WHAT['own']}: {own}")
    stored = golden / path.name
    if stored.exists():
        found = against_golden(path, stored, added)
        line += "".join(f", {WHAT[what].upper()} DIFFERS: {difference}" for what, difference in found)
        line += "" if found else ", matches golden"
        against.extend(f"{name}: {WHAT[what]} differs from golden: {d}" for what, d in found)
        if record:
            lost = lost_lines(path, stored)
            if lost:
                failures.append(f"{name}: the golden run has lines of {lost} and the new run none")
            old, new = kinds_counted(stored), kinds_counted(path)
            if old != new:
                line += f", lines {old} -> {new}"
    else:
        against.append(f"{name}: no golden run stored (record them with just golden)")
    # the same seed again, in a fresh process: must be identical
    again = work / f"again-{path.name}"
    repeat = played(environment, seed, conditions, again)
    if repeat["outcome"] == "env_failure":
        failures.append(f"{name}: environment fault in the repeat {repeat.get('failure')}: {repeat.get('detail')}")
    differ = [f"{WHAT[what]}: {found}" for what, found in record_differences(path, again)]
    difference = differ[0] if differ else first_order_difference(path, again)
    line += ", repeat identical" if difference is None else f", REPEAT DIFFERS at {difference}"
    if difference:
        failures.append(f"{name}: two plays differ at {difference}")
    return path, line, failures, against


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1-12")
    parser.add_argument("--record", action="store_true", help="store these runs as the new golden runs")
    parser.add_argument("--display", type=int, default=76)
    parser.add_argument("--added", default="", help="raw keys added on purpose: set aside where the golden has none")
    parser.add_argument("--no-extra", action="store_true", help="only --seeds, without the golden runs of the tables")
    args = parser.parse_args()
    added = frozenset(name for name in args.added.split(",") if name)
    if added and args.record:
        sys.exit("gate: --added compares, --record records; one at a time")
    first, last = map(int, args.seeds.split("-"))
    runs = [(str(seed), {}) for seed in range(first, last + 1)]
    extras = [*EXTRA.items(), *ONE_AT_A_TIME]
    problem = seeds.refuse_unless_looking([seed_of(*run) for run in runs + extras])
    if not args.no_extra:
        runs += extras
    if problem:
        sys.exit(f"gate: {problem}")
    golden = GOLDEN
    work = Path("/tmp/gate/vanilla")
    work.mkdir(parents=True, exist_ok=True)
    failures = []  # anything that stops the gate, and stops a re-recording
    against = []  # differences from the golden runs: they stop the gate, not a re-recording

    digest_now = hashlib.sha256(GAME.read_bytes()).hexdigest()
    if digest_now != GAME_SHA256:
        failures.append(f"game binary is {digest_now[:16]}..., expected {GAME_SHA256[:16]}...")

    started = time.monotonic()
    new_runs = []
    for key, group in groupby(runs, key=lambda run: json.dumps(run[1], sort_keys=True)):
        conditions = json.loads(key)
        options = conditions.get("start", {}) | ({"boost": conditions["boost"]} if "boost" in conditions else {})
        game = functools.partial(RosterEnv, fixture=conditions["fixture"]) if "fixture" in conditions else VanillaEnv
        environment = game("gate", args.display, mode=E.FAST, **options)
        try:
            for name, _ in group:
                path, line, failed, differs = gate_case(environment, name, conditions, work, golden, added, args.record)
                new_runs.append(path)
                failures += failed
                against += differs
                print(line, flush=True)
        finally:
            environment.close()
    if not args.no_extra and args.seeds == "1-12":
        marked = {f"{name}.jsonl.gz" for name, conditions in runs if "fixture" in conditions}
        failures += lines_not_covered([path for path in new_runs if path.name not in marked])
    print(f"gate: {len(runs)} runs in {time.monotonic() - started:.0f} s")
    for failure in failures:
        print("FAIL", failure)
    for item in against:
        print("NOTE (being re-recorded)" if args.record else "FAIL", item)
    if args.record:
        if failures:
            print(f"gate --record: NOTHING RECORDED ({len(failures)} problems); the golden runs are as they were")
            return 1
        install(new_runs, golden)
        print(f"gate --record: {len(new_runs)} golden runs recorded")
        return 0
    if added:
        if not failures and not against:
            print(f"everything recorded before reproduces without {sorted(added)}: now re-record (just golden)")
        failures.append(f"compared with the added keys {sorted(added)} set aside: this never passes the gate")
    elif against and all("what the bot was given" in item for item in against) and not failures:
        print("only what the bot was given differs: if the mask was changed on purpose, re-record (just golden)")
    failures += against
    print("gate passed" if not failures else f"gate FAILED ({len(failures)} problems)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
