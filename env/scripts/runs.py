"""Which seeds have been used, and which experiments ran, from the run records alone. Reads, never writes.

On the Mac:  just runs [FOLDER ...]     (default: env/runs env/vanilla/runs env/prof env/golden)

A run is a folder of trajectories (NAME/SEED.jsonl.gz, with summary.jsonl and manifest.json when census
made it) or a trajectory lying loose in one of the folders. For every run it prints what the records
hold: when and at which code version it started, the numbering and the numbers it started from, the
conditions read from the game's own first state, the criterion stated at launch, and how the runs
ended. A field a record lacks is printed as
"not recorded"; nothing is filled in from elsewhere.

The numbering is read from the first decision of each trajectory. On the current numbering
(vanilla-2, since commit 999d9c6) the start sets the game's generator to n*K+2 at that decision,
n being the number the run started from (seed + salt; vanilla/lua/main.lua), so n is recovered from
the recorded generator state. A trajectory that does not fit is from an older start: on the vanilla
backend if its state carries "advanced_edition" (only the vanilla bridge reads it), else Hyperspace.
"""

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import kinds, seeds
from ftlenv.game import result_name

ENV = Path(__file__).resolve().parents[1]
K = 0x9E3779B97F4A7C15
INVERSE = pow(K, -1, 1 << 64)
CURRENT = "vanilla-2"
DIFFICULTY = {0: "Easy", 1: "Normal", 2: "Hard"}


def by_seed(path):
    """Named golden cases sort after numbered seeds."""
    stem = path.name.removesuffix(".jsonl.gz")
    return (0, int(stem), stem) if stem.isdigit() else (1, 0, stem)


def numbering(state, path, mark=None):
    """-> (numbering, the number the run started from or None). On an older start the number is the
    state's own seed, or the trajectory's name where census named it after the seed. mark: of a branch
    or replay, which names the number itself (a branch at the first decision has another state there)."""
    if mark:
        return CURRENT, mark["seed"] + mark["salt"]
    number = ((int(state["rng"], 16) - 2) * INVERSE) % (1 << 64) if state.get("rng") else None
    if number is not None and number < 1 << 31:
        return CURRENT, number
    older = "vanilla, an older start" if "advanced_edition" in state else "hyperspace"
    stem = path.name.removesuffix(".jsonl.gz")
    return older, state.get("seed", int(stem) if stem.isdigit() else None)


def seed_range(text):
    """The seeds of a start as its tool wrote them: ranges and single seeds with commas between. Census writes
    one range; a check that plays seeds one by one wrote the others."""
    out = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


def conditions(state):
    difficulty = DIFFICULTY.get(state.get("difficulty"), "difficulty not recorded")
    advanced = {True: "AE on", False: "AE off"}.get(state.get("advanced_edition"), "AE not recorded")
    return f"{difficulty}, {advanced}"


def spans(numbers):
    """[1, 2, 3, 7] -> '1-3, 7'"""
    out, ordered = [], sorted(set(numbers))
    for number in ordered:
        if out and number == out[-1][1] + 1:
            out[-1][1] = number
        else:
            out.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def read_run(name, trajectories, folder=None):
    """Everything the records of one run say, as printable facts."""
    manifest = (
        json.loads((folder / "manifest.json").read_text()) if folder and (folder / "manifest.json").exists() else None
    )
    lines = kinds.summaries(folder) if folder else None
    if lines is None and trajectories:  # no summary file: each trajectory's own closing line
        lines, of = [], {}
        for path in trajectories:
            first, closing = ends(path)
            of[path] = known(first, *([closing] if closing else []))
            if closing:
                lines.append((closing, of[path]))
    else:
        of = {folder / f"{line['seed']}.jsonl.gz": kind for line, kind in lines or ()}
    # (numbering, conditions) -> started numbers, by kind of run, and apart those that are of none (their first
    # line and their summary say two things)
    tables = {what: collections.defaultdict(list) for what in (*TABLES.values(), "disagree")}
    marks = {}  # trajectory -> its Kind (None: of none), for those that are no runs of play
    if folder:
        marks.update({path: kind for path, kind in of.items() if kind is None or kind.name != kinds.PLAY})
    empty = 0
    for path in trajectories:
        first, decision = kinds.start(path)
        kind = of[path] if path in of else known(first)
        if kind is None or kind.name != kinds.PLAY:
            marks[path] = kind
        if decision is None:
            empty += 1
            continue
        mark = kind.mark if kind and kind.name in FOLLOWS else None
        space, number = numbering(decision["raw"], path, mark)
        tables[TABLES[kind.name] if kind else "disagree"][space, conditions(decision["raw"])].append(number)
    found = {"name": name, "manifest": manifest, "lines": lines, "empty": empty, "marks": marks, **tables}
    return {**found, "folder": folder, "trajectories": len(trajectories)}


def known(first, *summaries):
    """The Kind, None where the record's lines say two things."""
    try:
        return kinds.of(first, *summaries)
    except kinds.Disagrees:
        return None


def ends(path):
    """kinds.ends; of a trajectory cut off, what of its first line can be read and no closing line."""
    try:
        return kinds.ends(path)
    except (OSError, EOFError, ValueError):
        return kinds.start(path)[0], None


# the kinds of run (ftlenv/kinds.py), where read_run has the numbers they started from, and how they are called
TABLES = {
    kinds.PLAY: "started",
    kinds.FIXTURE: "fixtures",
    kinds.ONCE: "branches",
    kinds.NULL: "nulls",
    kinds.MIXED: "mixed",
    kinds.MIXED_NULL: "mixed_nulls",
    kinds.REPLAY: "replays",
}
FOLLOWS = {
    kinds.ONCE: "BRANCHES",
    kinds.MIXED: "MIXED BRANCHES",
    kinds.NULL: "NULL BRANCHES",
    kinds.MIXED_NULL: "MIXED NULL BRANCHES",
    kinds.REPLAY: "REPLAYS",
}
CALLED = {"fixtures": "with a TEST FIXTURE"}
CALLED |= {TABLES[kind]: f"that are {name}" for kind, name in FOLLOWS.items()}
CALLED["disagree"] = "whose first line and summary say DIFFERENT KINDS of run"


def follow_lines(run):
    """The branches and replays of a run: of which parent, where they part, with which index."""
    out = []
    for kind, name in FOLLOWS.items():
        groups = collections.defaultdict(list)
        for found in run["marks"].values():
            if found is not None and found.name == kind:
                mark = found.mark
                index = "the parent's own number" if mark.get("index") is None else f"index {mark['index']}"
                groups[mark["parent"], index if kind in kinds.BRANCHES else "written: nothing"].append(mark)
        for (parent, how), marks in sorted(groups.items()):
            where = ", ".join(f"{m['seed']}:{m['at']}" for m in sorted(marks, key=lambda m: m["seed"]))
            other = " (the parent is of other code, as meant)" if any("other_code" in m for m in marks) else ""
            if any(m.get("confirmed") is False for m in marks):
                other += " (the parent's conditions were not confirmed)"
            out.append(f"  {name} of {parent}{other}, {how}, at seed:decision {where}")
    return out


def parted_line(summaries):
    """Of branches: how many are their parents' whole run over again, and what is on the parent's random stream later
    (parting.py; census writes it on the summary's line). None where no line says it."""
    every = [line["parted"] for line in summaries if "parted" in line]
    found = [one for one in every if not one.get("fault")]
    failed = [one["differed"] for one in every if one.get("fault")]
    faults = sum("parted_fault" in line for line in summaries)
    if not every and not faults:
        return None
    never = sum(one["never"] for one in found)
    again = sum(one["stream"]["first"] is not None for one in found)
    told = f"{never} never differed from their parents (no second sample), {again} are on the parent's stream later"
    lacking = len(summaries) - len(every) - faults
    return (
        f"of {len(found)}: {told}"
        + (
            f"; {len(failed)} more ended in an environment fault, {sum(n is not None for n in failed)} of them having "
            "differed before it"
            if failed
            else ""
        )
        + (f"; FAULT: where {faults} parted could not be read" if faults else "")
        + (f"; {lacking} do not say" if lacking else "")
    )


def played_on(manifest):
    """The machines a run's starts say they were played on, as told at launch, with the processor seen there."""
    found = [start.get("machine") for start in manifest["starts"]]
    found = [{"name": m, "cpu": None} if isinstance(m, str) else m for m in found]
    told = [f"{m['name'] or 'name not recorded'} ({m['cpu'] or 'processor not recorded'})" for m in found if m]
    return ", ".join(dict.fromkeys(told + ["not recorded"] * (None in found)))


def describe(run):
    manifest, lines = run["manifest"], run["lines"]
    out = [f"{run['name']}"]
    if manifest:
        first = manifest["starts"][0]
        codes = {start.get("code") for start in manifest["starts"]}
        out[0] += f"  started {first['started']}  git {first['git']}  code {first['code']}"
        if len(manifest["starts"]) > 1:
            out[0] += f"  ({len(manifest['starts'])} starts" + (", under different code)" if len(codes) > 1 else ")")
        out.append(f"  played on: {played_on(manifest)}")
        c = manifest["conditions"]
        boost = f"boost {c['boost']}" if "boost" in c else "no boost options"
        ranges = list(dict.fromkeys(start["seeds"] for start in manifest["starts"]))
        asked = f"seeds {', '.join(ranges)}, salt {c['salt']}, mode {c['mode']}, bot {c['bot']}, cheat {c['cheat']}"
        out.append(f"  asked: {asked}, {boost}")
    else:
        out[0] += "  no manifest: start time, code version, salt and command not recorded"
        if lines:
            bots = {str(line.get("bot", "not recorded")) for line, _ in lines}
            cheats = {str(line.get("cheat", "not recorded")) for line, _ in lines}
            out.append(f"  from the summaries: bot {', '.join(sorted(bots))}, cheat {', '.join(sorted(cheats))}")
    for (space, where), numbers in sorted(run["started"].items(), key=lambda item: item[0]):
        shown = spans(n for n in numbers if n is not None)
        out.append(f"  {len(numbers)} trajectories, {space}, {where}: started from {shown or 'not recorded'}")
    for what, called in CALLED.items():
        for (space, where), numbers in sorted(run[what].items(), key=lambda item: item[0]):
            shown = spans(n for n in numbers if n is not None)
            out.append(
                f"  {len(numbers)} trajectories {called}, {space}, {where}: started from {shown or 'not recorded'}"
            )
    out += follow_lines(run)
    if run["empty"]:
        out.append(f"  {run['empty']} trajectories hold no decision")
    stated = manifest.get("stated") if manifest else None
    if stated and "training" in stated:
        out.append(f"  collected for the training {stated['training']!r}; {stated['kind']} seeds")
    elif stated:
        out.append(
            f"  stated at launch: {stated['question']!r}; decided by {stated['decides']!r}, {stated['direction']} "
            f"is better; {stated['stop']!r}; {stated['kind']} seeds"
            + (f", block {stated['block'][0]}-{stated['block'][1]}" if stated["block"] else "")
        )
    else:
        out.append("  stated before the run: not recorded")
    if not lines:
        out.append("  how the runs ended: not recorded")
    else:
        # what is no run of play is never counted among them (runner.play)
        by_kind = {kind: [line for line, of in lines if of and of.name == kind] for kind in kinds.KINDS}
        if by_kind[kinds.FIXTURE]:
            fixtures = [of.mark for _, of in lines if of and of.name == kinds.FIXTURE]
            out.append(f"  TEST FIXTURE: {len(fixtures)} runs, not counted: {json.dumps(fixtures[0])}")
        for kind, called in FOLLOWS.items():
            if by_kind[kind]:
                ended = collections.Counter(result_name(line) for line in by_kind[kind])
                told = ", ".join(f"{k} {v}" for k, v in ended.most_common())
                out.append(f"  {called}: {ended.total()} runs, not counted among the runs of play: {told}")
            parted = parted_line(by_kind[kind]) if kind in kinds.BRANCHES else None
            if parted:
                out.append(f"  {called} PARTED: {parted}")
        unknown = [line["seed"] for line, of in lines if of is None]
        if unknown:
            out.append(f"  REFUSED: {len(unknown)} runs {CALLED['disagree']}, not counted: {spans(unknown)}")
        lines = by_kind[kinds.PLAY]
        outcomes = collections.Counter(result_name(line) for line in lines)
        asked = {n for start in manifest["starts"] for n in seed_range(start["seeds"])} if manifest else set()
        stems = [path.name.removesuffix(".jsonl.gz") for path in run["marks"] if run["folder"]]
        asked -= {int(stem) for stem in stems if stem.isdigit()}  # (a golden run of a case has its name)
        total = f"/{len(asked)}" if manifest else ""
        own = run["folder"] and kinds.summary_file(run["folder"]).exists()
        where = "" if own else f" (from the last line of {run['trajectories']} trajectories)"
        ended = ", ".join(f"{k} {v}" for k, v in outcomes.most_common())
        out.append(f"  ended{where}: {len(lines)}{total} runs: {ended}" if lines else "  ended: none counted")
    files = run["folder"].glob("*.jsonl") if run["folder"] else ()
    extra = sorted(p.name for p in files if p != kinds.summary_file(run["folder"]))
    if extra:
        out.append(f"  other files, not read: {', '.join(extra)}")
    return out


def collect(folders):
    runs = []
    for top in folders:
        loose = sorted(top.glob("*.jsonl.gz"))
        if loose:
            runs.append(read_run(f"(loose in {top})", loose))
        for folder in sorted(p for p in top.iterdir() if p.is_dir()):
            trajectories = sorted(folder.glob("*.jsonl.gz"))
            if trajectories or (folder / "manifest.json").exists():
                runs.append(read_run(f"{top.name}/{folder.name}", trajectories, folder))
    return runs


def seed_table(runs):
    out = ["== Numbers runs started from, by numbering and conditions"]
    # a run with a test fixture ran its seed too, and is no run of play: listed apart
    used = {what: collections.defaultdict(lambda: collections.defaultdict(list)) for what in ("started", *CALLED)}
    for run in runs:
        for what, table in used.items():
            for (space, where), numbers in run[what].items():
                table[space, where][run["name"]].extend(n for n in numbers if n is not None)
    for what, table in used.items():
        mark = "" if what == "started" else f"{CALLED[what]}, "
        for (space, where), by_run in sorted(table.items()):
            every = [n for numbers in by_run.values() for n in numbers]
            out.append(f"{mark}{space}, {where}: {spans(every)}  ({len(by_run)} runs)")
    current = {
        what: {n for (space, _), by_run in table.items() if space == CURRENT for ns in by_run.values() for n in ns}
        for what, table in used.items()
    }
    out.append(f"== On the current numbering ({CURRENT}), by kind")
    for kind, first, last, _ in seeds.KINDS:
        inside = {what: [n for n in numbers if first <= n <= last] for what, numbers in current.items()}
        told = [f"used {spans(inside['started'])}"] if inside["started"] else []
        told += [f"{CALLED[what].lower()} {spans(inside[what])}" for what in CALLED if inside[what]]
        out.append(f"{kind} {first}-{last}: " + ("; ".join(told) or "none used"))
    outside = [n for numbers in current.values() for n in numbers if seeds.kind(n) is None]
    if outside:
        out.append(f"outside the allocation: {spans(outside)}")
    return out


def main():
    folders = [Path(arg) for arg in sys.argv[1:]] or [ENV / "runs", ENV / "vanilla/runs", ENV / "prof", ENV / "golden"]
    runs = collect([folder for folder in folders if folder.is_dir()])
    print("\n".join(seed_table(runs)))
    print("== Runs")
    for run in runs:
        print("\n".join(describe(run)))


if __name__ == "__main__":
    main()
