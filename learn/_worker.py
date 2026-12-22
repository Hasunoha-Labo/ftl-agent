"""Standalone, stdlib-only NDJSON worker. The host streams this file into the container."""

import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import select
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace


def _hidden_enemy_vector(raw):
    if not raw.get("enemy"):
        raise ValueError("missing enemy")
    enemy = raw["enemy"]
    systems = enemy["systems"]
    main = ("shields", "engines", "weapons")
    rooms = {s["name"]: s["room"] for s in systems}
    crew = [c for c in enemy["crew"] if not c["dead"] and c["owner"] != 0 and not c["drone"]]
    live = [w for w in enemy["weapons"] if w["powered"] and w["max_charge"]]
    fractions = [w["charge"] / w["max_charge"] for w in live]
    air = [r["oxygen"] for r in enemy["rooms"] if r.get("oxygen") is not None]
    vector = list(
        map(
            float,
            (
                len(crew),
                sum(c["health"] for c in crew),
                *(sum(bool(c[k]) for c in crew) for k in ("manning", "fighting", "repairing")),
                *(sum(c["room"] == rooms.get(k) for c in crew) for k in main),
                sum(s["power"] for s in systems),
                enemy["evasion"],
                *(sum(s["power"] for s in systems if s["name"] == k) for k in main),
                len(live),
                min((w["max_charge"] - w["charge"] for w in live), default=-1),
                max(fractions, default=0),
                sum(fractions) / len(live) if live else 0,
                (enemy.get("shields") or {}).get("charge", -1),
                enemy["missiles"],
                enemy["drone_parts"],
                sum(not d.get("deployed") for d in enemy.get("drones") or []),
                *(sum(r[k] for r in enemy["rooms"]) for k in ("fires", "breaches")),
                min(air, default=-1),
                sum(air) / len(air) if air else -1,
                sum(bool(s["on_fire"]) for s in systems),
            ),
        )
    )
    if len(vector) != 26 or not all(map(math.isfinite, vector)):
        raise ValueError("invalid hidden enemy vector")
    return vector


TIMEOUTS = ("decision_limit", "stalled", "out_of_limit:beacon", "out_of_limit:run")
TIMEOUT_OR_JUMP = (*TIMEOUTS, "jumped_away")
UNSCORED = ("hostility_ended", "enemy_gone", "removed", "run_ended", "game froze")
PRELUDE_REASONS = ("ship_lost", "defeat", *TIMEOUTS, "prelude_limit", "run_ended", "game froze")


def _adjudicate_fight(how, *, player_dead, run_limit=None, death_reason="ship_lost"):
    if player_dead:
        if death_reason not in ("ship_lost", "defeat"):
            raise ValueError(f"invalid death reason {death_reason!r}")
        return death_reason
    if how in ("destroyed", "dead_crew", "surrendered", "gotaway", "ship_lost", "jumped_away", *UNSCORED):
        return how
    if how is None and run_limit in TIMEOUTS:
        return run_limit
    raise ValueError(f"unknown fight outcome {how!r} or limit {run_limit!r}")


def is_prelude_unstarted(reason):
    return (
        isinstance(reason, str)
        and reason.startswith("no_fight:")
        and reason.removeprefix("no_fight:") in PRELUDE_REASONS
    )


def check_unstarted(reason, win, reward):
    if not is_prelude_unstarted(reason) or win is not False or reward is not None:
        raise ValueError(f"invalid unstarted prelude result for {reason!r}: win={win!r}, reward={reward!r}")


def reward_class(reason, surrender_wins):
    if not isinstance(reason, str):
        raise ValueError(f"invalid fight reason {reason!r}")
    if reason in ("destroyed", "dead_crew") or (reason == "surrendered" and surrender_wins):
        return "win"
    if reason in ("ship_lost", "defeat"):
        return "loss"
    if reason == "gotaway":
        return "gotaway"
    if reason in TIMEOUT_OR_JUMP:
        return "timeout_or_jump"
    if reason in (*UNSCORED, "surrendered") or reason.startswith("no_fight:"):
        raise ValueError(f"no single-fight reward for {reason!r}")
    raise ValueError(f"unknown fight outcome {reason!r}")


def valid_reward(value):
    # A signed zero could carry a bit the reward contract never produces.
    return type(value) in (int, float) and -1 <= value <= 1 and (value != 0 or math.copysign(1, value) == 1)


def check_reward(reason, win, reward, surrender_wins):
    kind = reward_class(reason, surrender_wins)
    bounds = {"win": (0.5, 1.0), "loss": (-1.0, -0.5), "timeout_or_jump": (-1.0, -1.0), "gotaway": (0.0, 0.0)}
    low, high = bounds[kind]
    if win is not (kind == "win") or not valid_reward(reward) or not low <= reward <= high:
        raise ValueError(f"invalid terminal fight result for {reason!r}: win={win!r}, reward={reward!r}")


def visible_hull(obs, side):
    ship = obs.get(side)
    if not isinstance(ship, dict):
        raise ValueError(f"missing visible {side} ship")
    hull, maximum = ship.get("hull"), ship.get("max_hull")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (hull, maximum)):
        raise ValueError(f"invalid visible {side} hull: {hull!r}/{maximum!r}")
    if maximum <= 0 or hull > maximum:
        raise ValueError(f"invalid visible {side} hull: {hull!r}/{maximum!r}")
    if hull < 0:
        if ship.get("destroyed") is not True:
            raise ValueError(f"invalid visible {side} hull: {hull!r}/{maximum!r}")
        hull = 0
    return hull, maximum


def hull_reward(kind, start, end_obs):
    side = "player" if kind == "win" else "enemy"
    initial, maximum = start[side]
    end, end_maximum = visible_hull(end_obs, side)
    if end_maximum != maximum:
        raise ValueError(f"visible {side} max_hull changed during fight")
    damage = min(maximum, max(0, initial - end)) / maximum
    return 1.0 - 0.5 * damage if kind == "win" else -1.0 + 0.5 * damage


def seed_spans(text):
    if not isinstance(text, str):
        raise ValueError("invalid seed range")
    for part in text.split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part.strip())
        if not match:
            raise ValueError(f"invalid seed range {part!r}")
        first, last = int(match[1]), int(match[2] or match[1])
        if first > last:
            raise ValueError(f"descending seed range {part!r}")
        yield range(first, last + 1)


def check_stated(stated, kind, block, git, keys):
    def named(value):
        return isinstance(value, str) and bool(value.strip())

    if kind != "looking" and (not named(git) or git.strip() == "unknown" or git.strip().endswith("-dirty")):
        raise ValueError(f"{kind} seeds require committed clean git")
    if kind == "looking" and stated is None:
        return
    if (
        not isinstance(stated, dict)
        or stated.get("kind") != kind
        or stated.get("block") != (list(block) if block else None)
    ):
        raise ValueError("manifest has wrong seed kind or block")
    if kind == "learning":
        if not named(stated.get("training")) or any(key in stated for key in keys):
            raise ValueError("learning requires a named training and no criterion")
    elif (
        "training" in stated
        or not all(named(stated.get(key)) for key in keys)
        or stated["direction"] not in ("higher", "lower", "toward-zero")
    ):
        raise ValueError(f"{kind} requires the full criterion and a valid direction")


LIMIT_KEYS = ("max_decisions", "stall_limit", "pause_requests", "beacon_minutes")
SAMPLED_EVAL_BOTS = ("init-sampled", "ppo-ge0-sampled")


def _same_number(a, b):
    return (
        type(a) in (int, float)
        and type(b) in (int, float)
        and math.isfinite(a)
        and math.isfinite(b)
        and float(a) == float(b)
    )


def check_limits_match(recorded_limits, spec, label="manifest"):
    if not isinstance(recorded_limits, dict):
        raise ValueError(f"{label} limits missing or invalid")
    if set(recorded_limits) != set(LIMIT_KEYS):
        raise ValueError(f"{label} limits keys mismatch: {sorted(recorded_limits)}")
    for key in ("max_decisions", "stall_limit", "pause_requests"):
        value = recorded_limits[key]
        if type(value) is not int or value != spec[key]:
            raise ValueError(f"{label} limit {key} mismatch: {value!r} != {spec[key]!r}")
    if not _same_number(recorded_limits["beacon_minutes"], spec["beacon_minutes"]):
        got, want = recorded_limits["beacon_minutes"], spec["beacon_minutes"]
        raise ValueError(f"{label} limit beacon_minutes mismatch: {got!r} != {want!r}")


def check_expose_hidden(kind, expose_hidden):
    if type(expose_hidden) is not bool:
        raise ValueError("expose_hidden requires a boolean")
    if expose_hidden and kind not in ("looking", "learning"):
        raise ValueError(f"{kind} seeds refuse expose_hidden=True; hidden values are for training collection only")


def replay_code(replay):
    hashed = hashlib.sha256()
    for name in ("replay.py", "gate.py", "parting.py"):
        hashed.update((replay.ENV / "scripts" / name).read_bytes())
    return hashed.hexdigest()[:16]


def _check_branch_manifest_mark(conditions, spec):
    parent_info = conditions.get("parent")
    if (
        not isinstance(parent_info, dict)
        or parent_info.get("kind") != "branch"
        or not isinstance(parent_info.get("marks"), dict)
        or not parent_info["marks"]
    ):
        raise ValueError("manifest has no branch marks for branch spec")
    mark = parent_info["marks"].get(str(spec["seed"]))
    if not isinstance(mark, dict):
        raise ValueError(f"manifest has no branch mark for seed {spec['seed']}")
    branch = spec["branch"]
    want_kind = "mixed" if branch["mix"] else "once"
    if mark.get("kind") not in ("mixed", "once") or mark.get("kind") != want_kind:
        raise ValueError(f"manifest branch kind mismatch: {mark.get('kind')!r} != {want_kind!r}")
    if type(mark.get("at")) is not int or mark["at"] != branch["at"]:
        raise ValueError(f"manifest branch at mismatch: {mark.get('at')!r} != {branch['at']!r}")
    if type(mark.get("index")) is not int or mark["index"] != branch["index"]:
        raise ValueError(f"manifest branch index mismatch: {mark.get('index')!r} != {branch['index']!r}")
    whole = mark.get("whole")
    if not isinstance(whole, str) or len(whole) != 64:
        raise ValueError("manifest branch mark missing valid whole digest")
    if branch.get("expected_parent_whole") is not None and branch["expected_parent_whole"] != whole:
        raise ValueError("manifest branch whole digest mismatch")
    if not isinstance(mark.get("parent"), str) or not mark["parent"].strip():
        raise ValueError("manifest branch mark missing parent")
    if mark.get("seed") != spec["seed"] or mark.get("salt") != spec["salt"]:
        raise ValueError("manifest branch mark seed/salt mismatch")
    other = mark.get("other_code")
    manifest_other = other.get("why") if isinstance(other, dict) else None
    if branch.get("other_code") != manifest_other:
        raise ValueError(f"manifest branch other_code mismatch: {branch.get('other_code')!r} != {manifest_other!r}")


def _check_fresh_manifest_conditions(conditions, spec):
    if conditions.get("parent") is not None:
        raise ValueError("manifest has branch marks; fresh start refused")
    if conditions.get("boundaries") or conditions.get("sounds"):
        raise ValueError("manifest boundaries/sounds are not supported on fresh starts")
    if conditions["prelude_bot"] != spec["prelude_bot"]:
        raise ValueError(f"manifest prelude_bot mismatch: {conditions['prelude_bot']!r} != {spec['prelude_bot']!r}")
    max_prelude = conditions["max_prelude_decisions"]
    if type(max_prelude) is not int or max_prelude != spec["max_prelude_decisions"]:
        raise ValueError(
            f"manifest max_prelude_decisions mismatch: {max_prelude!r} != {spec['max_prelude_decisions']!r}"
        )


def _check_fullgame_guard_conditions(conditions, spec):
    if conditions.get("fullgame", False) is not spec.get("fullgame", False):
        raise ValueError("manifest fullgame mismatch")
    for guard, default in (("stow_guard", None), ("power_guard", False)):
        val = spec.get(guard, default)
        if spec.get("fullgame") and type(val) is not bool:
            raise ValueError(f"invalid full-game {guard}")
        if spec.get(guard):
            if not spec.get("fullgame") or conditions.get(guard) is not True:
                raise ValueError(f"manifest {guard} mismatch")
        elif guard in conditions:
            raise ValueError(f"unexpected manifest {guard}")


def check_manifest_conditions(conditions, spec, kind):
    if not isinstance(conditions, dict):
        raise ValueError("manifest conditions missing or invalid")
    _check_fullgame_guard_conditions(conditions, spec)
    if conditions.get("backend") != "vanilla":
        raise ValueError(f"manifest backend mismatch: {conditions.get('backend')!r}")
    if conditions["mode"] != "fast":
        raise ValueError(f"manifest mode mismatch: {conditions['mode']!r}")
    if conditions["cheat"] is not False:
        raise ValueError(f"manifest cheat mismatch: {conditions['cheat']!r}")
    if conditions.get("boost"):
        raise ValueError("manifest boost is not supported")
    if type(conditions["salt"]) is not int or conditions["salt"] != spec["salt"]:
        raise ValueError(f"manifest salt mismatch: {conditions['salt']!r} != {spec['salt']!r}")
    if type(conditions["difficulty"]) is not int or conditions["difficulty"] != spec["difficulty"]:
        raise ValueError(f"manifest difficulty mismatch: {conditions['difficulty']!r} != {spec['difficulty']!r}")
    if type(conditions["advanced"]) is not bool or conditions["advanced"] != spec["advanced"]:
        raise ValueError(f"manifest advanced mismatch: {conditions['advanced']!r} != {spec['advanced']!r}")
    if not _same_number(conditions["max_game_hours"], spec["max_game_hours"]):
        raise ValueError(
            f"manifest max_game_hours mismatch: {conditions['max_game_hours']!r} != {spec['max_game_hours']!r}"
        )
    check_limits_match(conditions["limits"], spec, "manifest")
    bot = conditions["bot"]
    if not isinstance(bot, str) or not bot.strip():
        raise ValueError("manifest bot missing or invalid")
    if spec.get("bot") != bot:
        raise ValueError(f"manifest bot mismatch: {spec.get('bot')!r} != {bot!r}")
    bot_options = conditions.get("bot_options")
    if bot in SAMPLED_EVAL_BOTS:
        if (
            not isinstance(bot_options, dict)
            or set(bot_options) != {"sampling", "generator_seed"}
            or bot_options["sampling"] != "multinomial"
            or type(bot_options["generator_seed"]) is not int
            or bot_options["generator_seed"] < 0
        ):
            raise ValueError(f"manifest bot_options invalid for sampled arm: {bot_options!r}")
    elif bot_options is not None and (
        bot != "uniform-v2"
        or not isinstance(bot_options, dict)
        or set(bot_options) != {"draw"}
        or type(bot_options["draw"]) is not int
        or bot_options["draw"] < 0
    ):
        raise ValueError(f"manifest bot_options invalid: {bot_options!r}")
    if type(conditions["surrender_wins"]) is not bool or conditions["surrender_wins"] != spec["surrender_wins"]:
        got, want = conditions["surrender_wins"], spec["surrender_wins"]
        raise ValueError(f"manifest surrender_wins mismatch: {got!r} != {want!r}")
    recorded_hidden = conditions.get("expose_hidden", False)
    if type(recorded_hidden) is not bool:
        raise ValueError(f"manifest expose_hidden invalid: {recorded_hidden!r}")
    if recorded_hidden != spec["expose_hidden"]:
        raise ValueError(f"manifest expose_hidden mismatch: {recorded_hidden!r} != {spec['expose_hidden']!r}")
    if bot in SAMPLED_EVAL_BOTS and recorded_hidden:
        raise ValueError("sampled evaluation arm refuses expose_hidden=True")
    check_expose_hidden(kind, recorded_hidden)
    if spec.get("branch") is not None:
        _check_branch_manifest_mark(conditions, spec)
    else:
        _check_fresh_manifest_conditions(conditions, spec)


def check_no_existing_output(record_path, seed, kinds_mod):
    if not record_path:
        return
    path = Path(record_path)
    if path.exists() or path.is_symlink() or path.with_suffix(".started").exists():
        raise ValueError(f"record already exists for seed {seed}: {path}")
    summary_path = kinds_mod.summary_file(path.parent)
    if summary_path.exists():
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get("seed") == seed:
                raise ValueError(f"seed {seed} already has a summary in {summary_path}")


def _validate_seed_authorization(spec, seeds_mod, kinds_mod):
    seed = spec["seed"]
    number = seed + spec["salt"]
    found = seeds_mod.kind(number)
    if found is None:
        raise ValueError(f"seed {seed} starts from {number}, which is not allocated")
    kind, block = found
    check_expose_hidden(kind, spec["expose_hidden"])
    check_no_existing_output(spec.get("record_path"), seed, kinds_mod)
    pinned = spec.get("manifest_sha256")
    if kind == "looking" and pinned is None:
        return None
    path = Path(spec.get("record_path") or "")
    if path.name != f"{seed}.jsonl.gz":
        raise ValueError(f"{kind} requires record_path named {seed}.jsonl.gz")
    try:
        raw_manifest = path.with_name("manifest.json").read_bytes()
        if pinned is not None and hashlib.sha256(raw_manifest).hexdigest() != pinned:
            raise ValueError("manifest.json was modified after launch")
        manifest = json.loads(raw_manifest.decode("utf-8"))
        conditions = manifest["conditions"]
        check_manifest_conditions(conditions, spec, kind)
        starts = manifest["starts"]
        if not isinstance(starts, list) or not starts or not all(isinstance(start, dict) for start in starts):
            raise ValueError("manifest has no starts")
        if len({start.get("code") for start in starts}) != 1:
            raise ValueError("manifest starts have inconsistent code")
        spans = [span for start in starts for span in seed_spans(start["seeds"])]
        if not any(seed in span for span in spans):
            raise ValueError(f"manifest did not launch seed {seed}")
        for start in starts:
            check_stated(manifest.get("stated"), kind, block, start["git"], seeds_mod.CRITERION)
        return conditions
    except (KeyError, TypeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid manifest for {path}: {exc}") from exc


def player_destroyed(player):
    # This reading also adjudicates death when the destroyed flag has not yet been set.
    hull = player["hull"]
    if type(hull) not in (int, float) or not math.isfinite(hull) or (hull < 0 and not player["destroyed"]):
        raise ValueError(f"invalid player hull in death check: {hull!r}")
    return player["destroyed"] or hull <= 0


def live_fight(raw, runner):
    enemy = raw.get("enemy")
    return (
        enemy
        and enemy["hostile"]
        and not enemy["destroyed"]
        and not player_destroyed(raw["player"])
        and runner.ended(raw) is None
    )


def _check_parent_conditions(taken, spec, replay, manifest_conditions=None):
    if taken.get("mode") != "fast":
        raise replay.Refused("parent condition differs: mode")
    if taken.get("cheat") is not False:
        raise replay.Refused("parent condition differs: cheat")
    if taken.get("boost"):
        raise replay.Refused("parent condition differs: boost")
    if type(taken.get("salt")) is not int or taken["salt"] != spec["salt"]:
        raise replay.Refused("parent condition differs: salt")
    difficulty = taken.get("difficulty", 0)
    if type(difficulty) is not int or difficulty != spec["difficulty"]:
        raise replay.Refused("parent condition differs: difficulty")
    advanced = taken.get("advanced", False)
    if type(advanced) is not bool or advanced != spec["advanced"]:
        raise replay.Refused("parent condition differs: advanced")
    if not _same_number(taken.get("max_game_hours"), spec["max_game_hours"]):
        raise replay.Refused("parent condition differs: max_game_hours")
    try:
        check_limits_match(taken.get("limits"), spec, "parent")
    except ValueError as exc:
        raise replay.Refused(f"parent condition differs: {exc}") from exc
    if manifest_conditions is not None:
        m_limits = manifest_conditions.get("limits")
        limits_ok = (
            isinstance(m_limits, dict)
            and set(m_limits) == set(LIMIT_KEYS)
            and _same_number(taken["limits"]["beacon_minutes"], m_limits["beacon_minutes"])
            and all(
                type(m_limits[k]) is int and taken["limits"][k] == m_limits[k]
                for k in ("max_decisions", "stall_limit", "pause_requests")
            )
        )
        if (
            taken.get("mode") != manifest_conditions.get("mode")
            or taken.get("cheat") is not manifest_conditions.get("cheat")
            or type(manifest_conditions.get("salt")) is not int
            or taken.get("salt") != manifest_conditions.get("salt")
            or type(manifest_conditions.get("difficulty")) is not int
            or difficulty != manifest_conditions.get("difficulty")
            or advanced is not manifest_conditions.get("advanced")
            or not _same_number(taken.get("max_game_hours"), manifest_conditions.get("max_game_hours"))
            or bool(taken.get("boundaries", False)) != bool(manifest_conditions.get("boundaries", False))
            or bool(taken.get("sounds", False)) != bool(manifest_conditions.get("sounds", False))
            or not limits_ok
        ):
            raise replay.Refused("parent conditions differ from counted manifest")


def _check_branch_mark_matches_manifest(mark, manifest_conditions, replay):
    parent_info = manifest_conditions.get("parent")
    if (
        not isinstance(parent_info, dict)
        or parent_info.get("kind") != replay.E.BRANCH
        or not isinstance(parent_info.get("marks"), dict)
    ):
        raise replay.Refused("manifest has no branch marks")
    if parent_info.get("replay_code") != replay_code(replay):
        raise replay.Refused("replay code differs from manifest")
    expected = parent_info["marks"].get(str(mark["seed"]))
    if not isinstance(expected, dict):
        raise replay.Refused(f"manifest has no branch mark for seed {mark['seed']}")
    for key in ("parent", "whole", "at", "index", "kind", "number", "digest", "seed", "salt", "bot"):
        if mark.get(key) != expected.get(key):
            raise replay.Refused(f"branch {key} differs from manifest: {mark.get(key)!r} != {expected.get(key)!r}")
    if mark.get("mix") != expected.get("mix"):
        raise replay.Refused("branch mix key differs from manifest")


def branch_course(spec, replay, runner, code, manifest_conditions=None, *, check_code=True, require_manifest_mark=True):
    branch = spec["branch"]
    folder = Path(branch["parent_dir"]).resolve()
    parent = replay.Parent(folder / f"{spec['seed']}.jsonl.gz")
    if Path(spec["record_path"]).resolve() == parent.path.resolve():
        raise replay.Refused("branch record would overwrite parent")
    whole = parent.whole()
    if branch.get("expected_parent_whole") is not None and whole != branch["expected_parent_whole"]:
        raise replay.Refused("parent digest changed")
    recorded, parent_code, started = replay.launched(folder)
    limits = {k: spec[k] for k in LIMIT_KEYS}
    conditions = {k: spec[k] for k in ("salt", "difficulty", "advanced", "max_game_hours")}
    taken = recorded if recorded is not None else dict(conditions, mode="fast", cheat=False, limits=limits)
    bot = recorded["bot"] if recorded is not None else parent.summary.get("bot")
    if bot not in replay.BOTS or not replay.one_request(bot):
        raise replay.Refused("parent must use a one-request bot")
    parent.holds(taken, taken["salt"], bot, started)
    _check_parent_conditions(taken, spec, replay, manifest_conditions)
    at = branch["at"]
    if not 0 <= at < len(parent.places):
        raise replay.Refused(f"no decision {at}")
    if not live_fight(parent.decision(at)["raw"], runner):
        raise replay.Refused("branch decision is not inside an active fight")
    mark = {
        "parent": str(folder.relative_to(replay.ENV) if replay.ENV in folder.parents else folder),
        "parent_code": parent_code,
        "conditions": {k: taken[k] for k in replay.CARRIED if k in taken},
        "conditions_from": "the parent's manifest" if recorded is not None else "this launch",
        "confirmed": recorded is not None,
        "unconfirmed": ["boost"] if taken.get("boost") else [],
        "kind": replay.kinds.MIXED if branch["mix"] else replay.kinds.ONCE,
        "seed": spec["seed"],
        "salt": spec["salt"],
        "bot": bot,
        "at": at,
        "digest": replay.digest(parent.before(at)),
        "whole": whole,
        "follows": False,
        "index": branch["index"],
        "number": replay.number(spec["seed"], spec["salt"], at, branch["index"]),
    }
    if branch["mix"]:
        mark["mix"] = replay.resets.key_of(mark["number"])
        if mark["mix"] == replay.resets.IDENTITY:
            raise replay.Refused("branch key changes no seed")
    if check_code and parent_code != code:
        if not (branch.get("other_code") or "").strip():
            raise replay.Refused("parent code differs: state why with other_code")
        mark["other_code"] = {"running": code, "why": branch["other_code"]}
    if manifest_conditions is not None and require_manifest_mark:
        _check_branch_mark_matches_manifest(mark, manifest_conditions, replay)
    return replay.Course(parent, mark), mark


def real_backend(spec, env=None):
    # /env is the checkout's mounted environment, including the vanilla FTLEnv subclass.
    sys.path.insert(0, "/env")
    from ftlenv import kinds, runner, seeds
    from ftlenv.bars import Bars
    from ftlenv.bots import BOTS
    from ftlenv.env import FAST
    from ftlenv.fightlog import Fights

    manifest_conditions = _validate_seed_authorization(spec, seeds, kinds)
    branch = spec.get("branch")
    bot = BOTS[spec["prelude_bot"]]() if not branch and spec["prelude_bot"] else None
    if bot and not getattr(bot, "one_request", False):
        raise ValueError("prelude_bot must ask one request at a time")
    vanilla = importlib.import_module("vanilla.vgame") if env is None else None
    course = mark = None
    if branch:
        scripts = str(Path(runner.__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        replay = importlib.import_module("replay")
        code = (
            importlib.import_module("census").fingerprint(vanilla.LUA, vanilla.BRIDGE)
            if vanilla
            else getattr(env, "code_fingerprint", None)
        )
        course, mark = branch_course(spec, replay, runner, code, manifest_conditions)
    if vanilla:
        pid = os.getpid()
        env = vanilla.VanillaEnv(
            label=f"check2-{pid}",
            display=10_000 + (pid % 50_000),
            mode=FAST,
            rng_salt=spec["salt"],
            difficulty=spec["difficulty"],
            advanced=spec["advanced"],
        )

    options = None if manifest_conditions is None else manifest_conditions.get("bot_options", {})
    episode = FullGame if spec.get("fullgame") else Fight
    instance = episode(env, spec, runner, bot, Fights(aided=False), course, mark, BOTS, options)
    instance.bars_cls = Bars
    return instance


class Fight:
    decision = refused = idle_frames = passed = 0
    fight = last = log = None

    def __init__(self, env, spec, runner, bot, fights, course, mark, bots, bot_options):
        self.bot_options = bot_options
        self.bots = bots
        self.course, self.mark = course, mark
        self.fixture = self.raw_log = None
        self.ending = self.start_hulls = None
        self.sounds = bool(mark and mark["conditions"].get("sounds"))
        self.env, self.spec, self.runner = env, spec, runner
        self.bot, self.fights = bot, fights
        self.asking = self.budget(getattr(self.bot, "listed", False) if self.bot else self._playing_listed())

    def _playing_listed(self):
        bot_cls = self.bots.get(self.spec.get("bot"))
        return bool(getattr(bot_cls, "listed", False)) if bot_cls is not None else True

    def budget(self, picks):
        return self.runner.Asking(
            self.spec["pause_requests"], self.spec["beacon_minutes"], self.spec["max_game_hours"], picks=picks
        )

    def close(self):
        try:
            if self.log:
                self.log.close()
        finally:
            try:
                if self.fixture is not None or getattr(self.env, "run_open", False):
                    self.env.closed()
            finally:
                self.env.close()

    def doors(self):
        return self.env.doors()

    def summary(self, outcome, **fields):
        return dict(
            seed=self.spec["seed"],
            decisions=self.decision,
            outcome=outcome,
            record_format=self.runner.FORMAT,
            **({"bot": self.spec["bot"]} if self.spec.get("bot") is not None else {}),
            **(
                {"manifest_sha256": self.spec["manifest_sha256"]}
                if self.spec.get("manifest_sha256") is not None
                else {}
            ),
            **({"fixture": self.fixture} if self.fixture is not None else {}),
            **fields,
        )

    def fault(self, error, detail, doors):
        if self.log and not (self.raw_log or self.log).closed:
            summary = self.summary("env_failure", failure=error, detail=detail, doors=doors)
            if self.ending is not None:
                summary["ended_as"] = self.ending
            try:
                self.runner.write(self.log, self.fights, {"summary": summary})
            finally:
                self.log.close()

    def end_observation(self, kind):
        if kind == "loss":
            # Death has precedence over fight outcomes. A simultaneous target change leaves
            # the terminal hull of the original opponent unknown, even if another ship is visible.
            end = self.fight.end
            if self.fights.number != self.fight.number or (end is not None and end["enemy"] != self.fight.enemy):
                raise ValueError("missing visible enemy hull after opponent changed")
        return self.runner.mask(self.raw)

    def finish(self, reason, before):
        if not self.fight:
            reason = f"no_fight:{reason}"
            self.ending = reason
            if not is_prelude_unstarted(reason):
                raise ValueError(f"unknown prelude outcome {reason!r}")
            win = False
            reward = None
            summary_fields = {"win": False}
        else:
            self.ending = reason
            kind = reward_class(reason, self.spec["surrender_wins"])
            win = kind == "win"
            if kind in ("win", "loss"):
                reward = hull_reward(kind, self.start_hulls, self.end_observation(kind))
            else:
                reward = {"timeout_or_jump": -1.0, "gotaway": 0.0}[kind]
            summary_fields = {"win": win, "reward": reward, "reward_version": 2}
        if self.log:
            summary = self.summary(reason, **summary_fields)
            if self.course:
                self.course.close(summary)
                self.runner.hold_resets(self.env, summary, self.since[1])
                self.runner.unsaid(self.env, summary, self.fixture, self.since, self.spec["record_path"])
                missing = self.runner.unrolled(self.env, summary, self.fixture, self.since[1])
                if missing:
                    summary.update(
                        ended_as=summary["outcome"], outcome="env_failure", failure="ReadingFailed", detail=missing
                    )
            if summary["outcome"] == "env_failure":
                summary.pop("win", None)
                summary.pop("reward", None)
                summary.pop("reward_version", None)
            for line in self.fights.finish(summary):
                self.runner.write(self.log, self.fights, line)
            self.runner.write(self.log, self.fights, {"summary": summary})
            self.log.close()
            if summary["outcome"] == "env_failure":
                raise self.runner.GameError(f"{summary.get('failure')}: {summary.get('detail')}")
        return done(win, reward, reason, self.env.frames - before, self.info())

    def info(self):
        return {"decision": self.decision, "fight_number": self.fight.number if self.fight else self.fights.number}

    def observe(self):
        self.env.decision = self.decision
        self.obs, self.seen, self.heard, self.counted = self.runner.given(self.env, self.raw, self.asking)
        self.env.given()

    def act(self, actor, before):
        turn, frozen = self.runner.decided(
            self.runner.one_request,
            self.env,
            actor,
            self.raw,
            self.course or self.runner.Free(),
            self.obs,
            self.seen,
            self.last,
            self.asking,
        )
        if self.log:
            state = self.raw, self.heard, self.seen, self.counted
            self.record_turn(state, turn, frozen)
        else:
            self.fights.add({"raw": self.raw, "n": self.decision})
        self.decision += 1
        if frozen:
            return self.finish(self.runner.FROZE, before)
        self.last = self.runner.answered(turn)
        self.refused = 0 if turn.progressed else self.refused + 1
        self.idle_frames = 0 if turn.progressed else self.idle_frames + turn.passed
        self.passed = turn.passed
        self.raw = self.env.current()
        return None

    def record_turn(self, state, turn, frozen):
        self.runner.record_turn(self.env, self.log, self.fights, self.decision, state, turn, frozen, self.sounds)

    def forced_choice(self):
        event = self.raw.get("event")
        if "choice" not in (self.raw.get("windows") or ()) or not isinstance(event, dict):
            return None
        options = event.get("options")
        if not isinstance(options, list):
            return None
        enabled = [i for i, opt in enumerate(options) if opt.get("enabled", True)]
        return {"type": "choose", "choice": enabled[0]} if len(enabled) == 1 else None

    def handoff(self, raw):
        enemy = raw.get("enemy")
        live = (
            self.fights.open and self.fights.open.end is None and enemy and enemy["hostile"] and not enemy["destroyed"]
        )
        if live and self.fight is None:
            self.fight = self.fights.open
            self.refused = self.idle_frames = 0
            previous, self.asking = self.asking, self.budget(self._playing_listed())
            self.asking.place, self.asking.since = previous.place, previous.since
            self.asking.at(raw, self.env.frames)

    def state(self, before):
        remaining = 8
        while True:
            batch = self.env.take_events()
            if batch:
                line = {"events": batch, "after": self.decision - 1}
                if self.log:
                    self.runner.write(self.log, self.fights, line)
                else:
                    self.fights.add(line)
            self.env.take_sounds()
            raw = self.raw
            self.asking.at(raw, self.env.frames)
            ended = self.runner.ended(raw)
            how = self.fight.how if self.fight and self.fight.end is not None else None
            ship_destroyed = player_destroyed(raw["player"])
            dead = ended == "defeat" or ship_destroyed
            if (
                remaining
                and how == "hostility_ended"
                and self.fight.surrenders
                and not dead
                and not ended
                and (choice := self.forced_choice())
            ):
                self.observe()
                if terminal := self.act(SimpleNamespace(ask=lambda *_, choice=choice: choice), before):
                    return terminal
                remaining = remaining - 1 if self.last["ok"] else 0
                continue
            limit = self.runner.limited(self.decision, self.spec["max_decisions"], self.asking)
            if not (how or ended or dead):
                if not limit:
                    self.handoff(raw)
                if self.refused >= self.spec["stall_limit"] and (
                    self.passed == 0 or self.idle_frames >= self.runner.STALL_FRAMES
                ):
                    return self.finish("stalled", before)
            if how or ended or limit or dead:
                limit_name = (
                    (f"{limit['outcome']}:{limit['limit']}" if "limit" in limit else limit["outcome"])
                    if limit
                    else None
                )
                reason = _adjudicate_fight(
                    how or ("run_ended" if ended else None),
                    player_dead=dead,
                    death_reason="ship_lost" if ship_destroyed else "defeat",
                    run_limit=limit_name,
                )
                return self.finish(reason, before)
            if not self.fight and (not self.bot or self.decision >= self.spec["max_prelude_decisions"]):
                return self.finish("prelude_limit", before)
            self.observe()
            if self.fight:
                return self.policy_state(self.env.frames - before)
            if terminal := self.act(self.bot, before):
                return terminal

    def policy_state(self, frames, **info):
        if self.start_hulls is None:
            self.start_hulls = {side: visible_hull(self.obs, side) for side in ("player", "enemy")}
        return {
            "type": "step",
            "obs": self.obs,
            "offers": self.runner.candidates.candidates(self.obs),
            "hidden": _hidden_enemy_vector(self.raw) if self.spec["expose_hidden"] is True else None,
            "sim_frames": frames,
            "reward": 0.0,
            "info": self.info() | info,
        }

    def branch_start(self):
        runner, course, mark = self.runner, self.course, self.mark
        self.env.fixture = {runner.BRANCH: mark}
        self.env.boundaries = [] if mark["conditions"].get("boundaries") else None
        self.fixture, self.raw_log = runner.begin(self.env, self.spec["record_path"])
        self.since = len(self.env.wrote), len(self.env.rolled)
        self.log = course.holding(self.raw_log)
        self.asking = self.budget(course.listed(SimpleNamespace(listed=self._playing_listed())))
        self.raw = self.env.reset(self.spec["seed"])
        runner.unwritten(self.env, self.fixture)
        runner.record_sounds(self.env, self.log, self.sounds, -1)
        at = mark["at"]
        for n in range(at + 1):
            self.env.decision = n
            course.due(n)
            self.raw, self.obs, self.seen, self.heard, self.counted = runner.taken(
                self.env, self.raw, course, n, self.asking
            )
            if n == at:
                break
            turn, frozen = runner.decided(
                runner.one_request,
                self.env,
                SimpleNamespace(one_request=True),
                self.raw,
                course,
                self.obs,
                self.seen,
                self.last,
                self.asking,
            )
            runner.record_turn(
                self.env,
                self.log,
                self.fights,
                n,
                (self.raw, self.heard, self.seen, self.counted),
                turn,
                frozen,
                self.sounds,
            )
            self.decision = n + 1
            if frozen:
                course.fault(f"game froze before branch point {at}")
            self.last = course.tell(runner.answered(turn))
            self.raw = self.env.current()
        if self.seen != course.rolled_at:
            course.fault("what the bot is given is not what the record's was: the roll shows")
        self.fight = self.fights.open
        if not self.fight or self.fight.end is not None or not live_fight(self.raw, runner):
            course.fault("no live fight open at branch point")
        self.last = None
        return self.policy_state(
            0, branch_at=at, branch_index=mark["index"], branch_kind=mark["kind"], prelude_sim_frames=self.env.frames
        )

    def start(self):
        if self.course:
            return self.branch_start()
        if path := self.spec.get("record_path"):
            self.log = self.runner.open_record(path)
        self.raw = self.env.reset(self.spec["seed"])
        message = self.state(0)
        if message["type"] == "done":
            message["info"]["prelude_sim_frames"] = message["sim_frames"]
        message["sim_frames"] = 0
        return message

    def play_bot(self, bot_name, draw=None):
        if self.spec["expose_hidden"] or bot_name != self.spec["bot"]:
            raise ValueError("reference bot differs from visible-only spec")
        if bot_name not in ("uniform-v2", "one-request-event") or not self.bots[bot_name].one_request:
            raise ValueError("expected a one-request reference bot")
        draws = bool(getattr(self.bots[bot_name], "draws", False))
        if draw is not None and (type(draw) is not int or draw < 0 or not draws):
            raise ValueError("invalid reference draw")
        if self.bot_options is not None:
            if draws and "draw" in self.bot_options:
                if draw != self.bot_options["draw"]:
                    raise ValueError("reference draw differs from manifest")
            else:
                expected_draw = 0 if draws else None
                actual_draw = (0 if draw is None else draw) if draws else draw
                if actual_draw != expected_draw:
                    raise ValueError("reference draw differs from manifest")
        bot = self.bots[bot_name]() if draw is None else self.bots[bot_name](draw=draw)
        before, start = self.env.frames, self.decision
        while True:
            result = self.act(bot, before) or self.state(before)
            if result["type"] == "done":
                result["info"]["fight_decisions"] = self.decision - start
                return result

    def step(self, offer):
        before = self.env.frames
        return self.act(SimpleNamespace(ask=lambda *_: offer), before) or self.state(before)


def _fullgame_hidden(raw):
    if raw.get("enemy") is None:
        return [0.0] * 27
    enemy = raw["enemy"]
    if not isinstance(enemy, dict) or any(
        not isinstance(enemy[key], list) for key in ("crew", "weapons", "drones", "rooms", "systems")
    ):
        raise ValueError("invalid enemy ship")
    if any(type(d["deployed"]) is not bool for d in enemy["drones"]):
        raise ValueError("invalid enemy drone")
    if any(s["name"] == "shields" for s in enemy["systems"]) and not math.isfinite(enemy["shields"]["charge"]):
        raise ValueError("invalid enemy shields")
    return [1.0, *_hidden_enemy_vector(raw)]


CARGO = ("cargo", "over_capacity")
WEAPONS_SYSTEM = 3
DRONES_SYSTEM = 4
_BAR_SYSTEM_FIELDS = (
    "power",
    "capacity",
    "bonus_power",
    "battery_power",
    "max_power",
    "effective_power",
    "ion_locks",
    "hack",
    "subsystem",
)
_BAR_REACTOR_FIELDS = ("used", "max", "battery", "battery_max")
_BAR_WEAPON_FIELDS = ("powered", "missiles", "power", "bonus_power")
_BAR_DRONE_FIELDS = ("powered", "deployed", "destroyed_timer", "power", "bonus_power")


def _strict_int(value):
    return type(value) is int


def _bars_inputs_known(player, sys_id, system):
    if any(system.get(k) is None for k in _BAR_SYSTEM_FIELDS):
        return False
    if "drone_parts" not in player or "missiles" not in player:
        return False
    reactor = player.get("reactor")
    if not isinstance(reactor, dict) or any(reactor.get(k) is None for k in _BAR_REACTOR_FIELDS):
        return False
    if any(
        not isinstance(s, dict) or not _strict_int(s.get("id")) or s.get("battery_power") is None
        for s in player.get("systems") or ()
    ):
        return False
    if sys_id == WEAPONS_SYSTEM:
        items = player.get("weapons")
        return (
            player.get("missiles") is not None
            and isinstance(items, list)
            and all(isinstance(w, dict) and all(w.get(k) is not None for k in _BAR_WEAPON_FIELDS) for w in items)
        )
    if sys_id == DRONES_SYSTEM:
        items = player.get("drones")
        return (
            player.get("drone_parts") is not None
            and isinstance(items, list)
            and all(isinstance(d, dict) and all(d.get(k) is not None for k in _BAR_DRONE_FIELDS) for d in items)
        )
    return True


def _slot_place(items, slot):
    if not _strict_int(slot) or not isinstance(items, list):
        return None
    if 0 <= slot < len(items):
        item = items[slot]
        if not isinstance(item, dict):
            return slot
        item_slot = item.get("slot", slot)
        if _strict_int(item_slot) and item_slot == slot:
            return slot
    return next(
        (
            i
            for i, item in enumerate(items)
            if isinstance(item, dict) and _strict_int(item.get("slot")) and item.get("slot") == slot
        ),
        None,
    )


def power_guard(obs, offers, *, bars_cls=None):
    """Exclude power and armament-on candidates proven impossible by visible bars (0 FP)."""
    if not isinstance(obs, dict) or not isinstance(obs.get("player"), dict):
        return offers
    if not offers:
        return offers
    cls = importlib.import_module("ftlenv.bars").Bars if bars_cls is None else bars_cls
    check_known = bars_cls is None or (cls.__module__ == "ftlenv.bars" and cls.__name__ == "Bars")
    player = obs["player"]
    systems = {s["id"]: s for s in (player.get("systems") or ()) if isinstance(s, dict) and _strict_int(s.get("id"))}

    def drop(offer):
        kind = offer["type"]
        if kind == "power":
            sys_id = offer.get("system")
            if not _strict_int(sys_id):
                return False
            s = systems.get(sys_id)
            if s is None:
                return False
            level, p, bp, bat = offer.get("level"), s.get("power"), s.get("bonus_power"), s.get("battery_power")
            if not (_strict_int(level) and _strict_int(p) and _strict_int(bp) and _strict_int(bat)):
                return False
            cur = p + bp + bat
            if level == cur or (check_known and not _bars_inputs_known(player, sys_id, s)):
                return False
            return cls(player, sys_id).key(level > cur) is False
        if kind in ("weapon_power", "drone_power") and offer.get("on") is True:
            sys_id, key = (WEAPONS_SYSTEM, "weapons") if kind == "weapon_power" else (DRONES_SYSTEM, "drones")
            s = systems.get(sys_id)
            items = player.get(key)
            place = _slot_place(items, offer.get("slot"))
            if s is None or place is None:
                return False
            if isinstance(items[place], dict) and items[place].get("powered") is True:
                return False
            if check_known and not _bars_inputs_known(player, sys_id, s):
                return False
            return cls(player, sys_id).slot(place) is False
        return False

    kept = [offer for offer in offers if not drop(offer)]
    if not kept:
        raise ValueError("power_guard filtered every candidate")
    return kept


def stow_guard(obs, offers):
    """Keep mounted weapons out of cargo while another ship is visible.

    A stowed weapon can retain the old ship as its target across a jump and crash
    the game on reuse. Dragging onto an occupied mount stows the displaced item too.
    """
    if obs["enemy"] is None:
        return offers
    boxes = {box["id"]: box for box in obs["equipment"] or ()}

    def stows(offer):
        if offer["type"] != "equip":
            return False
        source, target = boxes[offer["source"]], boxes[offer["target"]]
        if source["kind"] in CARGO:
            source, target = target, source
        return source["kind"] == source["holds"] == "weapon" and target["kind"] in CARGO

    return [offer for offer in offers if not stows(offer)]


class FullGame(Fight):
    bars_cls = None

    def summary(self, outcome, **fields):
        # contract.check_run reads mask_version to verify each recorded "seen" digest.
        version = self.runner.VISIBLE_VERSION
        return super().summary(outcome, mask_version=version, observation_version=version, **fields)

    def start(self):
        if (
            self.bot
            or self.course
            or self.spec["prelude_bot"] is not None
            or getattr(self.env, "fixture", None) is not None
            or self.spec["difficulty"] != 2
            or self.spec["advanced"] is not True
            or self.spec["pause_requests"] != 100
            or type(self.spec["stow_guard"]) is not bool
            or type(self.spec.get("power_guard", False)) is not bool
        ):
            raise ValueError("invalid full-game start")
        self.rules = importlib.import_module("fullgame_value" if __name__ == "__main__" else "learn.fullgame_value")
        self.voyage = self.rules.Voyage(self.spec["prices"])
        self.bouts = self.rules.BoutTracker()
        self.survival_bouts = self.rules.SurvivalBoutTracker(track_o2=True)
        self.macro_segments = self.rules.MacroSegmentTracker()
        self.record_seconds = 0.0
        self.combat = None
        self.state_combat = None
        if self.spec.get("record_path"):
            # Durable exclusive marker before reset, including a crash before the gzip header.
            marker = Path(self.spec["record_path"]).with_suffix(".started")
            with marker.open("x") as started:
                started.write(str(self.spec["seed"]))
                started.flush()
                os.fsync(started.fileno())
        message = super().start()
        if message["type"] == "step":
            self.bouts.observe(message["obs"], message["info"]["fight_number"])
            self.survival_bouts.observe(message["obs"], message["info"]["fight_number"])
            self.macro_segments.observe(message["obs"], max(1, len(self.voyage.sectors)))
        return message

    def record_turn(self, state, turn, frozen):
        start = time.perf_counter()
        super().record_turn(state, turn, frozen)
        self.record_seconds += time.perf_counter() - start

    def step(self, offer):
        self.combat = self.rules.combat_decision(self.obs, offer)
        self.state_combat = self.rules.state_combat(self.obs)
        self.voyage.choosing(self.obs, offer)
        parts = self.obs["player"]["drone_parts"]
        message = super().step(offer)
        # A frozen selection never produced an answer. Do not reuse the previous one.
        accepted = message.get("reason") != self.runner.FROZE and self.last["ok"]
        spent = message["type"] != "done" and self.obs["player"]["drone_parts"] < parts
        message["info"]["accepted"] = accepted
        message["info"]["macro_commit"] = not self.combat and self.rules.macro_commit(
            offer, accepted, message["sim_frames"], spent_drone_part=spent
        )
        message["info"]["strategic_commit"] = not self.combat and self.rules.strategic_macro_commit(
            offer, accepted, spent_drone_part=spent
        )
        message["info"]["state_combat"] = self.state_combat
        message["info"]["state_strategic_commit"] = not self.state_combat and self.rules.strategic_macro_commit(
            offer, accepted, spent_drone_part=spent
        )
        if message["type"] == "done":
            message["info"]["bouts"] = self.bouts.finish(
                offer,
                accepted,
                message["reason"],
                terminal_player_hull=message["info"]["terminal_player_hull"],
                terminal_enemy_hull=message["info"]["terminal_enemy_hull"],
            )
            message["info"]["survival_bouts"] = self.survival_bouts.finish(
                offer,
                accepted,
                message["reason"],
                terminal_player_hull=message["info"]["terminal_player_hull"],
                terminal_enemy_hull=message["info"]["terminal_enemy_hull"],
                terminal_crew_count=message["info"]["terminal_crew_count"],
                terminal_crew_hp=message["info"]["terminal_crew_hp"],
                terminal_ship_o2=message["info"]["terminal_ship_o2"],
                terminal_o2_down=message["info"]["terminal_o2_down"],
            )
            message["info"]["survival_bout_o2"] = list(self.survival_bouts.bout_o2)
            message["info"]["macro_segments"] = self.macro_segments.finish(
                message["reason"],
                terminal_crew_count=message["info"]["terminal_crew_count"],
                terminal_crew_hp=message["info"]["terminal_crew_hp"],
            )
        else:
            self.bouts.step(offer, accepted, self.obs, message["info"]["fight_number"])
            self.survival_bouts.step(offer, accepted, self.obs, message["info"]["fight_number"])
            self.macro_segments.step(self.obs, max(1, len(self.voyage.sectors)))
        return message

    def state(self, before):
        batch = self.env.take_events()
        if batch:
            line = {"events": batch, "after": self.decision - 1}
            if self.log:
                self.runner.write(self.log, self.fights, line)
            else:
                self.fights.add(line)
        self.env.take_sounds()
        self.asking.at(self.raw, self.env.frames)
        reason = self.runner.ended(self.raw)
        if reason is None and player_destroyed(self.raw["player"]):
            reason = "defeat"
        if reason is None and (limit := self.runner.limited(self.decision, self.spec["max_decisions"], self.asking)):
            if limit["outcome"] != "out_of_limit":
                raise ValueError("full-game decision safety limit reached")
            reason = "out_of_limit:" + limit["limit"]
        if (
            not reason
            and self.refused >= self.spec["stall_limit"]
            and (self.passed == 0 or self.idle_frames >= self.runner.STALL_FRAMES)
        ):
            reason = "stalled"
        if reason:
            return self.finish(reason, before)
        self.observe()
        accepted = self.last is not None and self.last["ok"]
        offers = self.runner.candidates.candidates(self.obs)
        if self.spec["stow_guard"]:
            offers = stow_guard(self.obs, offers)
        if self.spec.get("power_guard", False):
            offers = power_guard(self.obs, offers, bars_cls=self.bars_cls)
        reward = self.voyage.observe(self.obs, accepted=accepted)
        crew_count, crew_hp = self.rules.visible_crew_hp(self.obs)
        return {
            "type": "step",
            "obs": self.obs,
            "offers": offers,
            "hidden": _fullgame_hidden(self.raw) if self.spec["expose_hidden"] else None,
            "sim_frames": self.env.frames - before,
            "reward": reward,
            "info": self.info()
            | {
                "combat": self.combat,
                "ship_value": self.voyage.previous,
                "non_vital": self.voyage.previous_non_vital,
                "equipment_value": self.voyage.previous_equipment,
                "fuel": self.voyage.previous_fuel,
                "repair_credit": self.voyage.repair_credit,
                "crew_credit": self.voyage.crew_credit,
                "missile_credit": self.voyage.missile_credit,
                "shield_bubble_credit": self.voyage.shield_bubble_credit,
                "crew_count": crew_count,
                "crew_hp": crew_hp,
                "accepted": accepted,
            },
        }

    def finish(self, reason, before):
        self.ending = reason
        win = reason == "victory"
        reward = self.rules.shaped(self.voyage.previous, outcome=reason)
        requests_left = self.asking.left()[0]
        self.voyage.observe_pause(requests_left)
        summary = self.summary(
            reason, win=win, faults=0, sectors=self.voyage.sectors, pause_hits=self.voyage.pause_hits
        )
        frozen = reason == self.runner.FROZE
        if frozen:
            summary.update(outcome="defeat", loss_reason=reason)
            terminal_player_hull = None
            terminal_enemy_hull = None
            terminal_crew_count = None
            terminal_crew_hp = None
            terminal_ship_o2 = None
            terminal_o2_down = None
        else:
            term_obs = self.end_observation("terminal")
            terminal_player_hull = max(0, self.rules.signed_int(term_obs["player"]["hull"]))
            term_enemy = term_obs["enemy"]
            terminal_enemy_hull = (
                None
                if term_enemy is None
                else (0 if term_enemy["destroyed"] else max(0, self.rules.signed_int(term_enemy["hull"])))
            )
            terminal_crew_count, terminal_crew_hp = self.rules.visible_crew_hp(term_obs)
            terminal_ship_o2, terminal_o2_down = self.rules.visible_o2_state(term_obs)
        started = time.perf_counter()
        self.runner.record_events(self.env, self.log, self.fights, self.decision - 1, final=not frozen)
        if self.log:
            if not frozen:
                self.runner.write(self.log, self.fights, {"terminal": self.raw, "refused": self.refused})
            for line in self.fights.finish(summary):
                self.runner.write(self.log, self.fights, line)
            self.runner.write(self.log, self.fights, {"summary": summary})
            self.log.close()
            self.record_seconds += time.perf_counter() - started
        return done(
            win,
            reward,
            reason,
            self.env.frames - before,
            self.info()
            | {
                "combat": self.combat,
                "ship_value": self.voyage.previous,
                "non_vital": self.voyage.previous_non_vital,
                "equipment_value": self.voyage.previous_equipment,
                "fuel": self.voyage.previous_fuel,
                "repair_credit": self.voyage.repair_credit,
                "crew_credit": self.voyage.crew_credit,
                "missile_credit": self.voyage.missile_credit,
                "shield_bubble_credit": self.voyage.shield_bubble_credit,
                "terminal_player_hull": terminal_player_hull,
                "terminal_enemy_hull": terminal_enemy_hull,
                "terminal_crew_count": terminal_crew_count,
                "terminal_crew_hp": terminal_crew_hp,
                "terminal_ship_o2": terminal_ship_o2,
                "terminal_o2_down": terminal_o2_down,
                "summary": summary,
                "requests_left": requests_left,
            },
        )


def done(win, reward, reason, frames, info):
    return {
        "type": "done",
        "obs": None,
        "win": win,
        "reward": reward,
        "reason": reason,
        "sim_frames": frames,
        "info": info,
    }


class InvalidPick(ValueError):
    pass


def emit(message):
    sys.stdout.write(json.dumps(message, allow_nan=False) + "\n")
    sys.stdout.flush()


class Disconnected(BaseException):
    """Interrupt a pending game call so the worker can reap its game before exiting."""


def disconnect(_signum, _frame):
    raise Disconnected


def watch_host():
    # docker exec does not forward signals sent to the docker client. Its stdin closes.
    poll = select.poll()
    poll.register(sys.stdin.fileno(), select.POLLHUP | select.POLLERR)
    poll.poll()
    os.kill(os.getpid(), signal.SIGTERM)


def serve():
    signal.signal(signal.SIGTERM, disconnect)
    game = seed = offers = None
    watching = False
    try:
        for line in sys.stdin:
            request = json.loads(line)
            cmd = request["cmd"]
            if cmd == "close":
                break
            began = time.perf_counter()
            if cmd == "start":
                if game is not None:
                    game.close()
                    game = None
                spec = request["spec"]
                seed = spec["seed"]
                factory = real_backend
                if request.get("backend") is not None:
                    module, name = request["backend"].split(":")
                    factory = getattr(importlib.import_module(module), name)
                elif not watching:
                    threading.Thread(target=watch_host, daemon=True).start()
                    watching = True
                game = factory(spec)
                message = game.start()
            elif cmd == "play_bot" and game is not None:
                message = game.play_bot(request["bot"], request.get("draw"))
            elif cmd == "step" and game is not None:
                pick = request["pick"]
                if type(pick) is not int or not 0 <= pick < len(offers):
                    raise InvalidPick(str(pick))
                message = game.step(offers[pick])
            else:
                raise ValueError(f"unexpected command {cmd!r}")
            if spec.get("fullgame"):
                elapsed = time.perf_counter() - began
                message["info"]["trajectory_write_compress"] = game.record_seconds
                message["info"]["worker_game_step"] = elapsed - game.record_seconds
                game.record_seconds = 0.0
            if message["type"] != "step":
                game.close()
                game = None
                emit(message)
                break
            offers = message["offers"]
            emit(message)
    except Disconnected:
        return
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - faults cross the worker boundary
        doors = None
        if game is not None:
            with contextlib.suppress(Exception):  # Keep the original fault even if diagnostics fail.
                doors = game.doors()
            if hasattr(game, "fault"):
                with contextlib.suppress(Exception):  # A failed recorder cannot hide the game fault.
                    game.fault(type(exc).__name__, str(exc), doors)
        emit({"type": "fault", "error": type(exc).__name__, "detail": str(exc), "seed": seed, "doors": doors})
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if game is not None:
            game.close()


if __name__ == "__main__":
    serve()
