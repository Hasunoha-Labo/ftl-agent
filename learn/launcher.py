"""Claim a counted collection before opening its trajectories, and prepare saved fight starts."""

import fcntl
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
from bisect import bisect_left
from pathlib import Path
from tempfile import NamedTemporaryFile

from ftlenv import kinds, runner, seeds
from ftlenv.game import selection_froze

from learn import strict_json
from learn._worker import (
    LIMIT_KEYS,
    SAMPLED_EVAL_BOTS,
    branch_course,
    check_expose_hidden,
    check_manifest_conditions,
    check_no_existing_output,
    check_stated,
    live_fight,
    player_destroyed,
    replay_code,
    seed_spans,
)
from learn.fight import BranchSpec, FightSpec
from learn.fullgame_score import is_fault


def _load_replay():
    scripts = str(Path(runner.__file__).resolve().parents[1] / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module("replay")


def _resolve_limits(limits):
    defaults = {**runner.ONE_REQUEST_LIMITS, **runner.PLAY_LIMITS}
    if limits is None:
        return defaults
    if not isinstance(limits, dict):
        raise ValueError("limits must be a mapping")
    extra = set(limits) - set(LIMIT_KEYS)
    if extra:
        raise ValueError(f"unknown limit keys: {sorted(extra)}")
    resolved = defaults | limits
    for key in ("max_decisions", "stall_limit", "pause_requests"):
        value = resolved[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer, not {value!r}")
    runner.frames_of(resolved["beacon_minutes"], runner.FRAMES_A_MINUTE, "beacon_minutes")
    return resolved


def parse_seeds(text):
    return sorted({seed for span in seed_spans(text) for seed in span})


def format_seeds(numbers):
    numbers = list(numbers)
    if not numbers or any(type(n) is not int or n < 0 for n in numbers):
        raise ValueError("expected non-empty non-negative integer seeds")
    spans = []
    for n in sorted(set(numbers)):
        if spans and n == spans[-1][1] + 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def validate_launch(
    name,
    seeds_list,
    *,
    salt=0,
    training=None,
    question=None,
    decides=None,
    direction=None,
    stop=None,
    git="unknown",
    runs_dir=None,
    expose_hidden=False,
):
    if not isinstance(name, str) or not name.strip() or "/" in name or name.startswith("."):
        raise ValueError("expected a plain run folder name")
    if type(salt) is not int:
        raise ValueError("expected integer salt")
    numbers = list(seeds_list)
    format_seeds(numbers)
    groups = {seeds.kind(s + salt) for s in numbers}
    if None in groups:
        raise ValueError("seed plus salt is not allocated")
    if len(groups) != 1:
        raise ValueError("seeds span more than one kind or block")
    kind, block = groups.pop()
    check_expose_hidden(kind, expose_hidden)
    flags = {"question": question, "decides": decides, "direction": direction, "stop": stop, "training": training}
    stated = {key: value for key, value in flags.items() if value is not None}
    if kind == "looking" and not stated:
        return None
    stated.update(kind=kind, block=list(block) if block else None)
    check_stated(stated, kind, block, git, seeds.CRITERION)
    _check_block_owner(runs_dir, name, stated)
    if kind == "learning":
        if len(numbers) != len(set(numbers)):
            raise ValueError("duplicate learning seed")
        if runs_dir is not None:
            _check_learning_seeds(runs_dir, name, sorted(n + salt for n in numbers))
    return stated


def _check_learning_seeds(runs_dir, name, effective, retry_archives=None):
    for path in Path(runs_dir).glob("*/manifest.json"):
        manifest = json.loads(path.read_text())
        retry = (retry_archives or {}).get(path.parent.name)
        if (
            retry
            and manifest.get("name") == name
            and effective[0] >= retry[1]
            and manifest_digest(path.parent) == retry[0]
            and manifest["conditions"].get("bot") == "ppo-ge0"
            and not manifest["conditions"].get("fullgame")
            and (manifest.get("stated") or {}).get("training") == name
        ):
            # Check 2 alone transfers the unused suffix of its own verified, archived attempt.
            continue
        if path.parent.name == name and not manifest["conditions"].get("fullgame"):
            continue
        salt = manifest["conditions"]["salt"]
        for start in manifest["starts"]:
            for span in seed_spans(start["seeds"]):
                i = bisect_left(effective, span.start + salt)
                if i < len(effective) and effective[i] < span.stop + salt:
                    raise ValueError(f"learning seed {effective[i]} already reserved in {path.parent.name}")


def _check_block_owner(runs_dir, name, stated):
    if stated and stated["block"] and runs_dir is not None:
        for path in Path(runs_dir).glob("*/manifest.json"):
            other = json.loads(path.read_text()).get("stated") or {}
            if (
                path.parent.name != name
                and other.get("block") == stated["block"]
                and any(other.get(k) != stated[k] for k in seeds.CRITERION)
            ):
                raise ValueError(f"block serves another claim in {path.parent.name}")


_DEFAULT = object()


def _build_conditions(
    *,
    bot,
    salt,
    difficulty,
    advanced,
    max_game_hours,
    limits,
    expose_hidden,
    surrender_wins,
    prelude_bot,
    max_prelude_decisions,
    boundaries,
    sounds,
    is_branch,
):
    if not isinstance(bot, str) or not bot.strip():
        raise ValueError("bot must be a non-empty string")
    if type(difficulty) is not int or difficulty not in (0, 1, 2):
        raise ValueError("difficulty must be 0, 1 or 2")
    if type(advanced) is not bool:
        raise ValueError("advanced requires a boolean")
    if type(expose_hidden) is not bool:
        raise ValueError("expose_hidden requires a boolean")
    if type(surrender_wins) is not bool:
        raise ValueError("surrender_wins requires a boolean")
    if type(boundaries) is not bool or type(sounds) is not bool:
        raise ValueError("boundaries and sounds require booleans")
    runner.frames_of(max_game_hours, 60 * runner.FRAMES_A_MINUTE, "max_game_hours")
    resolved_limits = _resolve_limits(limits)
    conditions = {
        "backend": "vanilla",
        "mode": "fast",
        "salt": salt,
        "cheat": False,
        "max_game_hours": max_game_hours,
        "bot": bot,
        "difficulty": difficulty,
        "advanced": advanced,
        "limits": resolved_limits,
        "surrender_wins": surrender_wins,
    }
    if is_branch:
        if prelude_bot is not _DEFAULT or max_prelude_decisions is not _DEFAULT:
            raise ValueError("prelude_bot and max_prelude_decisions are for fresh starts only")
    else:
        resolved_prelude = "one-request-event" if prelude_bot is _DEFAULT else prelude_bot
        resolved_max_prelude = 500 if max_prelude_decisions is _DEFAULT else max_prelude_decisions
        if resolved_prelude is not None and (not isinstance(resolved_prelude, str) or not resolved_prelude.strip()):
            raise ValueError("invalid prelude_bot")
        if type(resolved_max_prelude) is not int or resolved_max_prelude < 0:
            raise ValueError("max_prelude_decisions requires a non-negative integer")
        conditions["prelude_bot"] = resolved_prelude
        conditions["max_prelude_decisions"] = resolved_max_prelude
    if expose_hidden:
        conditions["expose_hidden"] = True
    if boundaries:
        conditions["boundaries"] = True
    if sounds:
        conditions["sounds"] = True
    return conditions, resolved_limits


def _build_branch_plan(
    folder,
    numbers,
    conditions,
    resolved_limits,
    *,
    parent_dir,
    fight_starts,
    branch_index,
    mix,
    other_code,
    expected_parent_wholes,
    code,
):
    if parent_dir is None and fight_starts is None:
        return None
    if parent_dir is None or fight_starts is None:
        raise ValueError("parent_dir and fight_starts must be provided together")
    if not isinstance(fight_starts, dict) or set(fight_starts) != set(numbers):
        raise ValueError("fight_starts must name every claimed seed")
    replay = _load_replay()
    marks = {}
    for seed, at in sorted(fight_starts.items()):
        whole = expected_parent_wholes.get(seed) if expected_parent_wholes is not None else None
        branch = BranchSpec(str(parent_dir), at, branch_index, mix, other_code, whole)
        spec = FightSpec(
            seed,
            salt=conditions["salt"],
            difficulty=conditions["difficulty"],
            advanced=conditions["advanced"],
            max_game_hours=conditions["max_game_hours"],
            expose_hidden=bool(conditions.get("expose_hidden", False)),
            surrender_wins=conditions["surrender_wins"],
            bot=conditions["bot"],
            record_path=str(folder / f"{seed}.jsonl.gz"),
            branch=branch,
            **resolved_limits,
        )
        _, mark = branch_course(
            spec.to_dict(), replay, runner, code, conditions, check_code=True, require_manifest_mark=False
        )
        marks[str(seed)] = mark
    return {"kind": replay.E.BRANCH, "replay_code": replay_code(replay), "marks": marks}


def _merge_resume_conditions(old_conditions, conditions):
    if not isinstance(old_conditions, dict):
        raise ValueError("existing manifest has invalid conditions")
    old_parent = old_conditions.get("parent")
    new_parent = conditions.get("parent")
    if {k: v for k, v in old_conditions.items() if k != "parent"} != {
        k: v for k, v in conditions.items() if k != "parent"
    }:
        raise ValueError("run conditions or stated criterion changed")
    if (old_parent is None) != (new_parent is None):
        raise ValueError("run conditions or stated criterion changed")
    if old_parent is None:
        return conditions
    if (
        not isinstance(old_parent, dict)
        or old_parent.get("kind") != new_parent.get("kind")
        or old_parent.get("replay_code") != new_parent.get("replay_code")
        or not isinstance(old_parent.get("marks"), dict)
    ):
        raise ValueError("run conditions or stated criterion changed")
    merged_marks = dict(old_parent["marks"])
    for key, mark in new_parent["marks"].items():
        if key in merged_marks and merged_marks[key] != mark:
            raise ValueError(f"branch mark changed on resume for seed {key}")
        merged_marks[key] = mark
    return conditions | {"parent": new_parent | {"marks": merged_marks}}


def expected_run(
    runs_dir,
    name,
    seeds_list,
    *,
    bot,
    salt=0,
    difficulty=2,
    advanced=True,
    max_game_hours=3.0,
    limits=None,
    stated=None,
    git="unknown",
    code="unknown",
    draw=None,
    generator_seed=None,
    expose_hidden=False,
    surrender_wins=True,
    prelude_bot=_DEFAULT,
    max_prelude_decisions=_DEFAULT,
    parent_dir=None,
    fight_starts=None,
    branch_index=0,
    mix=True,
    other_code=None,
    expected_parent_wholes=None,
    boundaries=False,
    sounds=False,
    fullgame=False,
    stow_guard=_DEFAULT,
    power_guard=False,
):
    """Derive the launch conditions and criterion from the request and its parent evidence, without claiming it."""
    numbers = list(seeds_list)
    if stated is not None and not isinstance(stated, dict):
        raise ValueError("invalid criterion")
    flags = {k: v for k, v in (stated or {}).items() if k in (*seeds.CRITERION, "training")}
    is_branch = parent_dir is not None or fight_starts is not None
    conditions, resolved_limits = _build_conditions(
        bot=bot,
        salt=salt,
        difficulty=difficulty,
        advanced=advanced,
        max_game_hours=max_game_hours,
        limits=limits,
        expose_hidden=expose_hidden,
        surrender_wins=surrender_wins,
        prelude_bot=prelude_bot,
        max_prelude_decisions=max_prelude_decisions,
        boundaries=boundaries,
        sounds=sounds,
        is_branch=is_branch,
    )
    if stow_guard is _DEFAULT:
        stow_guard = fullgame
    if type(stow_guard) is not bool or (stow_guard and not fullgame):
        raise ValueError("invalid full-game stow_guard")
    if type(power_guard) is not bool or (power_guard and not fullgame):
        raise ValueError("invalid full-game power_guard")
    if fullgame:
        if (
            is_branch
            or difficulty != 2
            or not advanced
            or conditions["prelude_bot"] is not None
            or conditions["max_prelude_decisions"] != 0
            or resolved_limits["pause_requests"] != 100
        ):
            raise ValueError("invalid full-game launch")
        conditions["fullgame"] = True
        if stow_guard:
            conditions["stow_guard"] = True
        if power_guard:
            conditions["power_guard"] = True
    if bot in SAMPLED_EVAL_BOTS:
        if draw is not None or expose_hidden or type(generator_seed) is not int or generator_seed < 0:
            raise ValueError(
                "sampled evaluation arm requires visible-only launch and nonnegative integer generator_seed"
            )
        conditions["bot_options"] = {"sampling": "multinomial", "generator_seed": generator_seed}
    else:
        if generator_seed is not None:
            raise ValueError("generator_seed is for sampled evaluation arms only")
        if draw is not None:
            if bot != "uniform-v2" or type(draw) is not int or draw < 0:
                raise ValueError("invalid uniform reference draw")
            conditions["bot_options"] = {"draw": draw}
    checked = validate_launch(name, numbers, salt=salt, **flags, git=git, expose_hidden=expose_hidden)
    if checked != stated:
        raise ValueError("stated criterion does not match the launch")
    parent_plan = _build_branch_plan(
        Path(runs_dir) / name,
        numbers,
        conditions,
        resolved_limits,
        parent_dir=parent_dir,
        fight_starts=fight_starts,
        branch_index=branch_index,
        mix=mix,
        other_code=other_code,
        expected_parent_wholes=expected_parent_wholes,
        code=code,
    )
    if parent_plan is not None:
        conditions["parent"] = parent_plan
    return conditions, checked


def manifest_for_start(
    name, conditions, stated, seeds_list, *, git, workers, code, machine, command, started, previous=()
):
    start = {
        "started": started,
        "command": command,
        "seeds": format_seeds(seeds_list),
        "workers": workers,
        "code": code,
        "git": git,
        "machine": machine,
    }
    manifest = {"name": name, "conditions": conditions, "starts": [*previous, start]}
    if stated:
        manifest["stated"] = stated
    return manifest


def claim_run(
    runs_dir,
    name,
    seeds_list,
    *,
    git="unknown",
    code="unknown",
    workers=1,
    machine=None,
    command=None,
    retry_archives=None,
    **options,
):
    numbers = list(seeds_list)
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    # Serialize both the block claim across folders and a resume's read/append/write.
    fd = os.open(runs_dir, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        conditions, stated = expected_run(runs_dir, name, numbers, git=git, code=code, **options)
        _check_block_owner(runs_dir, name, stated)
        if stated and stated["kind"] == "learning":
            if retry_archives and (conditions.get("fullgame") or conditions["bot"] != "ppo-ge0"):
                raise ValueError("only Check 2 recovery may transfer unused reservations")
            _check_learning_seeds(runs_dir, name, sorted(n + conditions["salt"] for n in numbers), retry_archives)
        folder = runs_dir / name
        path = folder / "manifest.json"
        for seed in numbers:
            check_no_existing_output(folder / f"{seed}.jsonl.gz", seed, kinds)
        starts = []
        if path.exists():
            old = json.loads(path.read_text())
            starts = old.get("starts")
            if not isinstance(starts, list) or not starts or not isinstance(starts[-1], dict):
                raise ValueError("existing manifest has no valid last start")
            if old.get("stated") != stated:
                raise ValueError("run conditions or stated criterion changed")
            conditions = _merge_resume_conditions(old.get("conditions"), conditions)
            if starts[-1].get("code") != code or starts[-1].get("machine") != machine:
                raise ValueError("run code or machine changed")
        elif folder.exists() and any(folder.iterdir()):
            raise ValueError("run folder is nonempty without a manifest")
        manifest = manifest_for_start(
            name,
            conditions,
            stated,
            numbers,
            git=git,
            workers=workers,
            code=code,
            machine=machine,
            command=sys.argv if command is None else command,
            started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            previous=starts,
        )
        payload = json.dumps(manifest, indent=1)
        folder.mkdir(exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.replace(tmp.name, path)
            directory = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            os.fsync(fd)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return folder, manifest
    finally:
        os.close(fd)


def manifest_digest(run_dir):
    return hashlib.sha256((Path(run_dir) / "manifest.json").read_bytes()).hexdigest()


def _game_outcome(raw):
    if (
        not isinstance(raw, dict)
        or not isinstance(player := raw.get("player"), dict)
        or not isinstance(player.get("name"), str)
        or type(player.get("destroyed")) is not bool
        or type(player.get("hull")) not in (int, float)
        or not isinstance(world := raw.get("map"), dict)
        or type(world.get("sector")) is not int
        or not 0 <= world["sector"] < 8
        or type(raw.get("sim_frames")) is not int
        or raw["sim_frames"] < 0
        or type(raw.get("sim_time")) not in (int, float)
        or not math.isfinite(raw["sim_time"])
        or raw["sim_time"] < 0
        or not isinstance(raw.get("windows"), list)
        or type(raw.get("gameover")) is not bool
        or type(raw.get("victory")) is not bool
    ):
        raise ValueError("invalid full-game player, map, time or ending flags")
    destroyed = player_destroyed(player)
    return runner.ended(raw) or ("defeat" if destroyed else None)


def _check_start(raw, number):
    rng = raw.get("rng")
    if (
        not isinstance(rng, str)
        or not re.fullmatch(r"[0-9a-fA-F]{16}", rng)
        or ((int(rng, 16) - 2) * pow(0x9E3779B97F4A7C15, -1, 1 << 64)) % (1 << 64) != number % (1 << 64)
        or type(raw.get("difficulty")) is not int
        or raw["difficulty"] != 2
        or raw.get("advanced_edition") is not True
        or raw["player"]["name"] != "PLAYER_SHIP_HARD"
        or raw["map"]["sector"] != 0
    ):
        raise ValueError("trajectory does not start at the claimed seed on Hard AE Kestrel A")


def _terminal_outcome(row, state_outcome, clock, decisions, stall_limit):
    if state_outcome:
        return state_outcome
    if limit := clock.over():
        return f"out_of_limit:{limit}"
    refused = row.get("refused")
    if type(refused) is int and stall_limit <= refused <= decisions:
        return "stalled"
    raise ValueError("live terminal state without a time limit or stalled requests")


def fullgame_summary(record_path, *, salt=0, limits=None, max_game_hours=3.0):
    """Stream the complete play record with the same kind rules as kinds.of_record."""
    seed = int(Path(record_path).name.removesuffix(".jsonl.gz"))
    limits = _resolve_limits(limits)
    clock = runner.Asking(beacon_minutes=limits["beacon_minutes"], game_hours=max_game_hours)
    first = closing = ending = None
    decisions = 0
    last_frame = -1
    for line in kinds._lines(record_path):
        row = strict_json.loads(line)
        if not isinstance(row, dict) or not line.endswith("\n") or closing is not None:
            raise ValueError(f"{record_path}: invalid or trailing trajectory row")
        if first is None:
            first = row
            header = row.get("record")
            if (
                not isinstance(header, dict)
                or type(header.get("format")) is not int
                or header["format"] != runner.FORMAT
                or "raw" in row
                or "summary" in row
            ):
                raise ValueError(f"{record_path}: missing full-game trajectory header")
            if kinds.of(first).name != kinds.PLAY:
                raise ValueError(f"{record_path}: expected a run of play")
        elif "record" in row or "fixture" in row:
            raise ValueError(f"{record_path}: unexpected trajectory header or fixture")
        elif "raw" in row or "n" in row:
            if type(row.get("n")) is not int or row["n"] != decisions or ending is not None:
                raise ValueError(f"{record_path}: invalid decision sequence")
            raw = row.get("raw")
            if _game_outcome(raw) is not None or raw["sim_frames"] < last_frame:
                raise ValueError(f"{record_path}: invalid state for a decision")
            last_frame = raw["sim_frames"]
            clock.at(raw, last_frame)
            if decisions == 0:
                _check_start(raw, seed + salt)
            if "freeze" in row:
                if not selection_froze(row["freeze"]):
                    raise ValueError(f"{record_path}: invalid freeze witness")
                ending = runner.FROZE
            decisions += 1
        elif "terminal" in row:
            raw = row["terminal"]
            state_outcome = _game_outcome(raw)
            if ending is not None or not decisions or raw["sim_frames"] < last_frame:
                raise ValueError(f"{record_path}: invalid terminal state")
            clock.at(raw, raw["sim_frames"])
            ending = _terminal_outcome(row, state_outcome, clock, decisions, limits["stall_limit"])
        elif "summary" in row:
            closing = row["summary"]
            if not isinstance(closing, dict) or kinds.of(first, closing).name != kinds.PLAY:
                raise ValueError(f"{record_path}: expected a closing play summary")
        if is_fault(row) or is_fault(closing):
            raise ValueError(f"{record_path}: recorded environment fault")
    if (
        not closing
        or type(closing.get("decisions")) is not int
        or not decisions
        or closing["decisions"] != decisions
        or type(closing.get("seed")) is not int
        or closing["seed"] != seed
        or closing.get("win") is not (ending == "victory")
        or ending is None
        or closing.get("outcome") != ("defeat" if ending == runner.FROZE else ending)
        or closing.get("loss_reason") != (runner.FROZE if ending == runner.FROZE else None)
        or type(closing.get("record_format")) is not int
        or closing["record_format"] != runner.FORMAT
    ):
        raise ValueError(f"{record_path}: missing or inconsistent closing summary")
    return closing


def append_summary(run_dir, record_path, *, expected_manifest_sha256=None):
    run_dir = Path(run_dir)
    if expected_manifest_sha256 is not None and manifest_digest(run_dir) != expected_manifest_sha256:
        raise ValueError("manifest.json was modified after launch")
    manifest_path = run_dir / "manifest.json"
    manifest = strict_json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    if manifest.get("conditions", {}).get("fullgame"):
        conditions = manifest["conditions"]
        summary = fullgame_summary(
            record_path,
            salt=conditions["salt"],
            limits=conditions["limits"],
            max_game_hours=conditions["max_game_hours"],
        )
    else:
        first, summary = kinds.ends(record_path)
        if isinstance(summary, dict):
            kinds.of(first, summary)
    if not isinstance(summary, dict) or type(summary.get("seed")) is not int:
        raise ValueError(f"{record_path}: missing closing summary")
    summary_path = kinds.summary_file(run_dir)
    with summary_path.open("a+", encoding="utf-8") as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        for line in out:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get("seed") == summary["seed"]:
                raise ValueError(f"seed {summary['seed']} already has a summary in {summary_path}")
        out.seek(0, os.SEEK_END)
        out.write(json.dumps(summary) + "\n")
        out.flush()
    return summary


class IneligibleFight(ValueError):
    """A valid parent trajectory lacks the requested starting position."""


def find_fight_starts(parent_dir, seeds_list, *, fight_number=1, require_no_standing_pick=True):
    replay = _load_replay()
    folder = Path(parent_dir).resolve()
    recorded, _, _ = replay.launched(folder)
    starts = {}
    for seed in seeds_list:
        path = folder / f"{seed}.jsonl.gz"
        parent = replay.Parent(path)
        bot = recorded["bot"] if recorded is not None else parent.summary.get("bot")
        if bot not in replay.BOTS or not replay.one_request(bot):
            raise ValueError("parent must use a one-request bot")
        decisions = {}
        at = None
        for row in parent.rows:
            if "raw" in row and type(row.get("n")) is int:
                decisions[row["n"]] = (bool(live_fight(row["raw"], runner)), (row.get("asking") or {}).get("aim"))
            if row.get("fight", {}).get("fight") == fight_number:
                at = row["fight"]["start"].get("decision")
        if type(at) is not int or at not in decisions or not decisions[at][0]:
            raise IneligibleFight(f"{path}: no active fight {fight_number} start")
        if require_no_standing_pick and decisions[at][1] is not None:
            raise IneligibleFight(f"{path}: standing pick at decision {at}")
        starts[seed] = at
    return starts


def make_branch_specs(run_dir, *, seeds_list=None, manifest_sha256=None, code=None):
    """Build branch FightSpecs strictly from the claimed manifest's branch marks."""
    replay = _load_replay()
    run_path = Path(run_dir)
    manifest_file = run_path / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError(f"missing manifest.json in {run_path}")
    raw_manifest = manifest_file.read_bytes()
    digest = hashlib.sha256(raw_manifest).hexdigest()
    if manifest_sha256 is not None and manifest_sha256 != digest:
        raise ValueError("manifest.json was modified after launch")
    manifest = json.loads(raw_manifest.decode("utf-8"))
    conditions = manifest.get("conditions")
    if not isinstance(conditions, dict):
        raise ValueError("manifest conditions missing or invalid")
    parent_info = conditions.get("parent")
    if (
        not isinstance(parent_info, dict)
        or parent_info.get("kind") != replay.E.BRANCH
        or not isinstance(parent_info.get("marks"), dict)
        or not parent_info["marks"]
    ):
        raise ValueError("manifest has no branch marks")
    marks = parent_info["marks"]
    if seeds_list is None:
        ordered = sorted(int(k) for k in marks)
    else:
        ordered = sorted(set(seeds_list))
        missing = [s for s in ordered if str(s) not in marks]
        if missing:
            raise ValueError(f"manifest has no branch mark for seeds {missing}")
    try:
        salt = conditions["salt"]
        limits = conditions["limits"]
        expose_hidden = conditions.get("expose_hidden", False)
        specs = []
        for seed in ordered:
            mark = marks[str(seed)]
            if not isinstance(mark, dict):
                raise ValueError(f"invalid branch mark for seed {seed}")
            found = seeds.kind(seed + salt)
            if found is None:
                raise ValueError(f"seed {seed} starts from {seed + salt}, which is not allocated")
            kind, _ = found
            check_expose_hidden(kind, expose_hidden)
            name = f"{seed}.jsonl.gz"
            record_path = run_path / name
            check_no_existing_output(record_path, seed, kinds)
            mark_kind = mark.get("kind")
            if mark_kind not in (replay.kinds.MIXED, replay.kinds.ONCE):
                raise ValueError(f"invalid branch kind {mark_kind!r} for seed {seed}")
            parent_field = mark.get("parent")
            if not isinstance(parent_field, str) or not parent_field.strip():
                raise ValueError(f"missing parent folder in branch mark for seed {seed}")
            parent_path = Path(parent_field)
            if not parent_path.is_absolute():
                parent_path = replay.ENV / parent_path
            parent_path = parent_path.resolve()
            other = mark.get("other_code")
            other_why = other.get("why") if isinstance(other, dict) else None
            branch = BranchSpec(
                str(parent_path),
                mark["at"],
                mark["index"],
                mark_kind == replay.kinds.MIXED,
                other_why,
                mark["whole"],
            )
            spec = FightSpec(
                seed,
                branch=branch,
                record_path=str(record_path),
                manifest_sha256=digest,
                bot=conditions["bot"],
                salt=salt,
                difficulty=conditions["difficulty"],
                advanced=conditions["advanced"],
                expose_hidden=expose_hidden,
                surrender_wins=conditions["surrender_wins"],
                pause_requests=limits["pause_requests"],
                beacon_minutes=limits["beacon_minutes"],
                max_game_hours=conditions["max_game_hours"],
                max_decisions=limits["max_decisions"],
                stall_limit=limits["stall_limit"],
            )
            check_manifest_conditions(conditions, spec.to_dict(), kind)
            branch_course(spec.to_dict(), replay, runner, code, conditions, check_code=(code is not None))
            specs.append(spec)
        return specs
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid branch manifest in {run_path}: {exc}") from exc
