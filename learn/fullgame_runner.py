"""Train/evaluate full games: PYTHONPATH=env uv run --group train python -m learn.fullgame_runner --help.

Each cohort gets a fresh game per seed, bounded collection waves and one PPO update
after every episode in it finishes. Stage seconds sum worker or host durations;
the host's tail wait overlaps worker time. Reports use one denominator per cohort set.

Counted runs (learning seeds for train, scoring seeds for eval) need a clean checkout.
--dry-run plays looking seeds alone, for smoke tests and speed measurements: it supports
no claim, may start from uncommitted code, and can be resumed only from a clean checkout.

Airlock labels follow the checkpoint. Old runs use generic labels. To start an experiment
with separate open/close labels, pass --directional-airlocks on a new run (optionally
from untagged initial weights). Use that same flag on the original weights for a baseline,
or evaluate the experiment's initial.pt and checkpoint.pt with the flag omitted.

--room-links starts a new architecture with zero projections from visible systems,
crew and destinations into their own ship's rooms. Start from scratch or supply bare
weights independently verified as untrained. A run checkpoint fixes the architecture
for evaluation and resumption, including the experiment's initial.pt.

--route-distance adds a trainable preference for reducing visible jumps to the exit
to a room-linked network. Enable it on a new training run or a looking --dry-run.

--repair-crew adds two trainable preferences to a route-distance network. Initially
at temperature 1, multiply the odds of a move into an unstaffed damaged system by
eight and divide them by eight for leaving a repair. Both can apply to one move.

--center-rooms redistributes the common system message across all player rooms
in a repair-crew network, preserving the differences between equipped rooms.

--oxygen-response adds three trainable preferences to a centered network. With
oxygen broken, initially favor dispatch, discourage recalls during travel or
repair, and favor someone other than the pilot when choosing whom to send.

--split-critic splits value estimates A and B into zero-initialized combat and
macro heads routed solely by visible state combat. --bout-settlement trains a
split-critic network with per-bout Check-2 combat rewards, Equipment+Clear macro
settlement and a 3e-4 grader learning rate. --survival-settlement trains a
split-critic network with crew-aware per-bout combat rewards (C3b), segment-local
non-combat survival (M5d), Equip+3*Fuel Monte Carlo macro settlement and a 3e-4
grader learning rate.

--crew-survival adds six trainable preferences to a split-critic network:
protecting unmanned Piloting (staffing helm, avoiding abandoning helm or
overwriting stations while unmanned) and Medbay healing (retreating when hurt,
staying while healing, and avoiding recalls during healing).

--atmosphere-safety adds three trainable preferences to a crew-survival network
with --directional-airlocks: repowering unpowered Oxygen, avoiding depowering
Oxygen to zero, and avoiding gratuitous airlock opens or venting open_all.

--paced-survival-settlement trains a split-critic network with C3c bout-end O2
and 0.5 post-bout survival folding, immediate refusal and bounded combat excess
zero-frame pause penalties, PauseInv_zero weighting, entropy 0.001, 4 extra
grader epochs and 3 grader-only warmup updates.

--critic-paced-survival-settlement trains a split-critic network with C3c
bout-end O2 and 0.5 post-bout survival folding, zero refusal penalty, bounded
combat excess pause-streak penalty on non-ends_pause actions, critic-only
PauseInv_zero weighting (uniform actor weights and unweighted moved() KL bound),
entropy 0.01, 2 extra grader epochs and 3 grader-only warmup updates.

--bounded-safety (v12) wraps all safety and routing heads in tanh(cap=1.0)
around their init biases, adds exit-beacon routing (exit_sector_map and
exit-aware jump progress), and enables dark-room visibly-clean airlock guarding
gated by visible burning loop silence. Requires --atmosphere-safety and
--directional-airlocks.

--power-guard excludes power and armament-on candidates proven impossible by
visible bars (zero false positives). Independent run condition like --stow-guard.

--macro-prog-survival-settlement trains a split-critic network with C3c combat
and bounded combat pause-streak penalties, macro progression targets combining
0.5 * segment survival, 1/400 Equip+3*Fuel+repair_credit settlement with
timeout-only forfeit, and 0.35 * (max_sector - sector), plus combat-only
critic PauseInv_zero weighting (macro steps keep weight 1.0).

--combat-readiness (v13) combat-gates exit routing, protects return_stations
whenever oxygen health is 0, and adds bounded SparePower and WasteGuard heads.
Requires --bounded-safety and --directional-airlocks.

--macro-paced-survival-settlement trains a split-critic network with C3c combat
and bounded combat pause-streak penalties, macro progression targets combining
0.5 * segment survival, 1/250 Equip+3*Fuel+repair_credit settlement, 0.20 *
(max_sector - sector), and per-beacon suffix spin penalty, plus state-only
combat/macro batch balancing (sample_weights and critic_weights), entropy 0.005,
grader_epochs 2, critic_warmup_updates 3, and grader_rate 3e-4.

--tactical-routing (v14) adds symmetric enemy_room_links with enemy-system
centering, LeakyReLU critic activations, clean V_macro_B input (zeroing es_vec),
fire-safe/O2-safe repair & oxygen refinement with O2 de-duplication, and 4
bounded visible-only heads (fire_vent, medbay_power, pre_jump_readiness,
explore_routing with fleet-gated routing). Requires --combat-readiness and
--directional-airlocks.

--tactical-survival-settlement trains a split-critic network with survival-ordered
retreat rewards, exact-conserving within-bout combat step decomposition with
time-step GAE, forward/local-only beacon spin penalty with readiness exemptions,
0.10 sector bonus, store crew_credit in 1/250 ef_rc, decoupled gradient clipping
(decouple_clip=True), grader_rate 1.5e-4, grader_epochs 1, critic_warmup_updates 3,
and entropy 0.005.

--fleet-safe-routing (v15) keeps base exit routing and at-exit active in all
non-combat frames (never masked by pre-jump readiness), restricts explore targets
to direct forward/neutral safe unvisited neighbors (cap=0.5 on unvisited channel,
cap=1.0 on store channel), adds bounded fleet_avoid (-log(8)) on fleet-occupied
jumps when a non-fleet neighbor exists, drops open_map from pre_jump_readiness
(re-centered to -log(4)), and zeroes hidden enemy inputs on non-combat V_macro_B.
Requires --tactical-routing and --directional-airlocks.

--paced-tactical-settlement trains a split-critic network with Bout8's combat &
survival settlement plus consecutive combat advance_short spam penalty, map-churn
spin penalty (removing open_map and close from exempt progress acts), restored
0.20 sector bonus, decouple_clip=True, grader_rate 1.5e-4, macro_grader_rate 5e-5,
grader_epochs 1, critic_warmup_updates 3, and entropy 0.005.

--survival-economy (v16) revives broken-O2 repair dispatch (restoring +2*log(8)
dual boost, fixing low-O2 dispatch/leave suppression, adding kind-level
o2_rescue_kind +log(4) and visible O2/Medbay combat critic residuals), balances
Explore jump progress (+0.25 forward with explore_routing re-centered to
(log(3), log(4))), adds bounded 5-channel economy_guidance (shield completion,
empty-weapon guard, reactor, store_open, needed buys), adds storm-safe
non-combat FTL-engine power recovery, and restores full visible borrowed input
to V_macro_B while keeping told_macro structurally uncalled and zeroed.
Requires --fleet-safe-routing and --directional-airlocks.

--survival-economy-settlement trains a v16 survival-economy network with
unshifted within-bout combat targets (O2_STEP_WEIGHT=0.0, preserving the full
O2-broken value gap for v16 combat O2 critic residuals), store missile_credit
and irreversible shield_bubble_credit in 1/250 ef_rc, store_open spin guard,
per-segment capped macro critic weighting (cap 8.0), decouple_clip=True,
grader_rate 1.5e-4, macro_grader_rate 1e-4, grader_epochs 1,
critic_warmup_updates 3, and entropy 0.005. Requires --split-critic and
--survival-economy.

--loot-wait (v17) adds a fixed -log(32) logit shift against opening the map
(open_map, open_sector_map) and departing (jump, next_sector when map is open)
on visibly safe post-kill frames while a destroyed enemy ship is still hostile,
with zero new trainable parameters. Requires --survival-economy and
--directional-airlocks.

--action-score (v18) replaces the shared unbounded candidate scorer output with
a zero-initialized per-action-kind linear head (ActionScoreHead: nn.Embedding(
num_kinds, 2*width)) centered per (frame, action_kind) and smoothly bounded by
2.5*tanh(centered/2.5), decouples Stage-1 kind_logits bonus deltas from base
candidate scores, and regularizes within-kind entropy on base candidate logits
so neither cross-kind policy gradients nor entropy erode domain priors. Requires
--survival-economy and --directional-airlocks; orthogonally composable with
--loot-wait.
"""

import argparse
import fcntl
import gzip
import json
import os
import platform
import re
import subprocess
import zlib
from copy import copy
from dataclasses import asdict
from pathlib import Path

import torch
from ftlenv import kinds, seeds

from learn import check2, encode, launcher, model, ppo, priors, strict_json
from learn.bridge import BridgeEpisode, docker_command
from learn.check2_runner import (
    ROOT,
    _dicts_strictly_equal,
    _strict_field_equal,
    _sync_directory,
    _torch_save_atomic,
    _write_json_atomic,
    default_docker_context,
    episode_sample_generator,
    file_hash,
    machine_name,
    verify_container_mount,
    verify_runs_dir_writable,
)
from learn.fight import FULLGAME_HIDDEN_WIDTH, FullGameSpec
from learn.fullgame_collect import ACTOR_BASELINE_SCRAP, STAGES, check_policy, collect_update
from learn.fullgame_score import is_fault, scorecard


def event(path, kind, **data):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(dict(event=kind, **data), allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def artifact(path, data):
    _write_json_atomic(path, data)
    _sync_directory(path.parent)


def seed_kind(args):
    if args.dry_run:
        return "looking"
    return "learning" if args.mode == "train" else "scoring"


def stated_for(runs_dir, name, numbers, args, git):
    if args.mode == "eval":
        flags = {
            "question": args.question,
            "decides": "Full-game Hard Kestrel A win rate",
            "direction": "higher",
            "stop": f"{args.episodes} {seed_kind(args)} seeds from {args.first}, T={args.temperature}; "
            "halt on any fault",
        }
    elif args.dry_run:
        flags = {}  # Looking seeds reserve nothing and name no training.
    else:
        flags = {"training": args.name}
    return launcher.validate_launch(
        name, numbers, runs_dir=runs_dir, git=git, expose_hidden=args.mode == "train", **flags
    )


def _claim_options(runs, name, numbers, args, git):
    return {
        "fullgame": True,
        "stow_guard": args.stow_guard,
        "power_guard": getattr(args, "power_guard", False),
        "bot": f"fullgame-{args.mode}",
        "expose_hidden": args.mode == "train",
        "prelude_bot": None,
        "max_prelude_decisions": 0,
        "stated": stated_for(runs, name, numbers, args, git),
    }


def _verify_manifest(folder, numbers, args, git, machine):
    # Reconstruct the preregistration without asking to reserve already-claimed learning seeds.
    options = _claim_options(None, folder.name, numbers, args, git)
    conditions, stated = launcher.expected_run(folder.parent, folder.name, numbers, git=git, code=git, **options)
    manifest = strict_json.loads((folder / "manifest.json").read_bytes())
    starts = manifest.get("starts")
    if not isinstance(starts, list) or len(starts) != 1 or not isinstance(starts[0], dict):
        raise ValueError(f"{folder}: invalid manifest start")
    start = starts[0]
    command, started = start.get("command"), start.get("started")
    if (
        not isinstance(started, str)
        or not started
        or not isinstance(command, list)
        or not all(isinstance(arg, str) for arg in command)
    ):
        raise ValueError(f"{folder}: invalid launch metadata")
    expected = launcher.manifest_for_start(
        folder.name,
        conditions,
        stated,
        numbers,
        git=git,
        code=git,
        workers=len(numbers),
        machine=machine,
        command=command,
        started=started,
    )
    if not _dicts_strictly_equal(manifest, expected):
        raise ValueError(f"{folder}: manifest differs from expected launch")


def _intent(args, attempt, first, completed, *, episode_cap=None):
    cap = args.episodes if episode_cap is None else episode_cap
    if type(cap) is not int or cap > args.episodes or (args.mode == "eval" and cap != args.episodes):
        raise ValueError("invalid cohort episode cap")
    count = min(args.workers, cap - completed)
    numbers = list(range(first, first + count))
    kind = seed_kind(args)
    if not numbers or any(seeds.kind(n) != (kind, None) for n in numbers):
        raise ValueError("no remaining cohort in the full-game seed allocation")
    intent = {"name": f"{args.name}-cohort-{attempt}", "attempt": attempt, "seeds": numbers}
    if count < args.workers:
        # Reconstruct a short final cohort at its original size even after an extension.
        intent["episode_cap"] = cap
    return intent


def _verify_files(folder, numbers, *, abandoned):
    records = {folder / f"{seed}.jsonl.gz" for seed in numbers}
    allowed = {record.with_suffix(".started") for record in records}
    started = set(folder.glob("*.started"))
    actual = set(folder.glob("*.jsonl.gz"))
    if (
        not started <= allowed
        or not actual <= records
        or any(record.with_suffix(".started") not in started for record in actual)
        or (not abandoned and (actual != records or started != allowed))
    ):
        raise ValueError(f"{folder}: missing or unexpected trajectory or start marker")
    for seed in numbers:
        marker = folder / f"{seed}.jsonl.started"
        if marker in started and marker.read_bytes() != str(seed).encode():
            raise ValueError(f"{folder}: wrong seed in start marker")


def _cohort_rows(folder, cohort, args):
    path = kinds.summary_file(folder)
    digest = launcher.manifest_digest(folder)
    if digest != cohort["manifest"] or file_hash(path) != cohort["summary_sha256"]:
        raise ValueError(f"changed evidence in {folder}")
    rows = [strict_json.loads(line) for line in path.read_bytes().splitlines()]
    scorecard(rows, cohort["seeds"])
    for row in rows:
        closing = launcher.fullgame_summary(folder / f"{row['seed']}.jsonl.gz")
        if (
            row.get("bot") != f"fullgame-{args.mode}"
            or row.get("manifest_sha256") != digest
            or not _dicts_strictly_equal(row, closing)
        ):
            raise ValueError(f"{folder}: trajectory differs from claimed summary for seed {row['seed']}")
    return rows


def _verified_rows(runs, progress, args, git, machine):
    cohorts, abandoned = progress["cohorts"], progress["abandoned"]
    if args.mode == "eval" and abandoned:
        raise ValueError("scoring cannot abandon a cohort")
    kept = skipped = completed = 0
    first = args.first
    result = []
    for attempt in range(1, len(cohorts) + len(abandoned) + 1):
        was_abandoned = skipped < len(abandoned) and abandoned[skipped].get("attempt") == attempt
        if was_abandoned:
            cohort = abandoned[skipped]
            skipped += 1
        elif kept < len(cohorts):
            cohort = cohorts[kept]
            kept += 1
        else:
            raise ValueError("missing or out-of-order cohort attempt")
        intent = _intent(args, attempt, first, completed, episode_cap=cohort.get("episode_cap"))
        # Earlier completed checkpoints identified their attempt in the name alone.
        actual = {key: cohort.get(key) for key in intent}
        if not was_abandoned and "attempt" not in cohort:
            actual["attempt"] = attempt
        if not _dicts_strictly_equal(actual, intent):
            raise ValueError("cohort attempt, name or seeds differ from expected progression")
        numbers = intent["seeds"]
        folder = runs / intent["name"]
        _verify_manifest(folder, numbers, args, git, machine)
        _verify_files(folder, numbers, abandoned=was_abandoned)
        if was_abandoned:
            _check_interrupt(folder, intent)
        else:
            result.extend(_cohort_rows(folder, cohort, args))
            completed += len(numbers)
        first = numbers[-1] + 1
    counters = {
        "attempt": kept + skipped,
        "completed": completed,
        "next_seed": first,
        "decisions": sum(row["decisions"] for row in result),
    }
    if not _dicts_strictly_equal({k: progress[k] for k in counters}, counters):
        raise ValueError("checkpoint counters differ from verified cohort progression")
    return result


def _check_fault_lines(lines, path):
    for line in lines:
        try:
            row = strict_json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue  # The pending writer can stop inside a JSON line.
        if is_fault(row) or (isinstance(row, dict) and is_fault(row.get("summary"))):
            raise ValueError(f"{path}: recorded environment fault; training halted")


class _RecoveryInput:
    """On retry, feed the damaged gzip block gradually so inflate returns its readable prefix."""

    def __init__(self, source):
        self.source = source
        self.last_read = 0
        self.slow_from = None

    def read(self, size):
        self.last_read = self.source.tell()
        if self.slow_from is not None and self.last_read >= self.slow_from and size > 2:
            size = 1
        return self.source.read(size)


def _check_interrupt(folder, intent):
    """Check both durable copies for faults even if the pending gzip writer died mid-block."""
    path = kinds.summary_file(folder)
    if path.exists():
        with path.open("rb") as lines:
            _check_fault_lines(lines, path)
    damage = (EOFError, gzip.BadGzipFile, zlib.error, UnicodeDecodeError)
    for seed in intent["seeds"]:
        record = folder / f"{seed}.jsonl.gz"
        if not record.exists():
            continue
        with record.open("rb") as source:
            stream = _RecoveryInput(source)
            try:
                _check_fault_lines(kinds._lines(stream), record)
            except damage:
                stream.slow_from = stream.last_read
                source.seek(0)
                try:
                    _check_fault_lines(kinds._lines(stream), record)
                except UnicodeDecodeError as exc:
                    _check_fault_lines(exc.object.splitlines(), record)
                except (EOFError, gzip.BadGzipFile, zlib.error):
                    continue


def _recover(state, runs, intent, progress, args, git, machine):
    path = state / "pending.json"
    if progress["attempt"] and intent["attempt"] == progress["attempt"]:
        # The checkpoint rename committed before its intent was cleared.
        name = f"{args.name}-cohort-{progress['attempt']}"
        last = next(c for c in (*progress["abandoned"], *progress["cohorts"]) if c["name"] == name)
        expected = {"attempt": progress["attempt"], "name": name, "seeds": last["seeds"]}
        if "episode_cap" in last:
            expected["episode_cap"] = last["episode_cap"]
        if not _dicts_strictly_equal(intent, expected):
            raise ValueError("pending intent differs from committed cohort")
        path.unlink()
        return
    if args.mode != "train" or not args.recover_crash:
        raise ValueError("interrupted cohort: scoring cannot skip starts; training requires --recover-crash")
    expected = _intent(args, progress["attempt"] + 1, progress["next_seed"], progress["completed"])
    if not _dicts_strictly_equal(intent, expected):
        raise ValueError("pending intent differs from expected cohort")
    folder = runs / intent["name"]
    if (folder / "manifest.json").exists():
        _check_interrupt(folder, intent)
        _verify_manifest(folder, intent["seeds"], args, git, machine)
        _verify_files(folder, intent["seeds"], abandoned=True)
        progress["abandoned"].append(intent)
        progress.update(next_seed=intent["seeds"][-1] + 1, attempt=intent["attempt"])
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("interrupted cohort has files but no manifest")
    event(state / "events.jsonl", "recovered", **intent)
    _torch_save_atomic(progress, state / "checkpoint.pt")
    _sync_directory(state)
    path.unlink()


def _check_prereq_false(flag_name, prereqs, resuming):
    for field_label, val, msg in prereqs:
        if val is False:
            if resuming:
                raise ValueError(f"resume conditions changed: {field_label}")
            raise ValueError(f"{flag_name} requires {msg}")


def _check_safety_arch_flags(args, resuming, split):
    crew_survival = getattr(args, "crew_survival", None)
    if crew_survival is not None and type(crew_survival) is not bool:
        raise ValueError("--crew-survival requires a boolean")
    if crew_survival is True:
        _check_prereq_false("--crew-survival", (("split critic", split, "--split-critic"),), resuming)
    atmosphere_safety = getattr(args, "atmosphere_safety", None)
    if atmosphere_safety is not None and type(atmosphere_safety) is not bool:
        raise ValueError("--atmosphere-safety requires a boolean")
    if atmosphere_safety is True:
        _check_prereq_false(
            "--atmosphere-safety",
            (
                ("split critic", split, "--crew-survival and --split-critic"),
                ("crew survival", crew_survival, "--crew-survival"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    bounded_safety = getattr(args, "bounded_safety", None)
    if bounded_safety is not None and type(bounded_safety) is not bool:
        raise ValueError("--bounded-safety requires a boolean")
    if bounded_safety is True:
        _check_prereq_false(
            "--bounded-safety",
            (
                ("split critic", split, "--atmosphere-safety, --crew-survival and --split-critic"),
                ("crew survival", crew_survival, "--atmosphere-safety and --crew-survival"),
                ("atmosphere safety", atmosphere_safety, "--atmosphere-safety"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    combat_readiness = getattr(args, "combat_readiness", None)
    if combat_readiness is not None and type(combat_readiness) is not bool:
        raise ValueError("--combat-readiness requires a boolean")
    if combat_readiness is True:
        _check_prereq_false(
            "--combat-readiness",
            (
                (
                    "split critic",
                    split,
                    "--bounded-safety, --atmosphere-safety, --crew-survival and --split-critic",
                ),
                ("crew survival", crew_survival, "--bounded-safety, --atmosphere-safety and --crew-survival"),
                ("atmosphere safety", atmosphere_safety, "--bounded-safety and --atmosphere-safety"),
                ("bounded safety", bounded_safety, "--bounded-safety"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    tactical_routing = getattr(args, "tactical_routing", None)
    if tactical_routing is not None and type(tactical_routing) is not bool:
        raise ValueError("--tactical-routing requires a boolean")
    if tactical_routing is True:
        _check_prereq_false(
            "--tactical-routing",
            (
                (
                    "split critic",
                    split,
                    "--combat-readiness, --bounded-safety, --atmosphere-safety, --crew-survival and --split-critic",
                ),
                (
                    "crew survival",
                    crew_survival,
                    "--combat-readiness, --bounded-safety, --atmosphere-safety and --crew-survival",
                ),
                (
                    "atmosphere safety",
                    atmosphere_safety,
                    "--combat-readiness, --bounded-safety and --atmosphere-safety",
                ),
                ("bounded safety", bounded_safety, "--combat-readiness and --bounded-safety"),
                ("combat readiness", combat_readiness, "--combat-readiness"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    fleet_safe_routing = getattr(args, "fleet_safe_routing", None)
    if fleet_safe_routing is not None and type(fleet_safe_routing) is not bool:
        raise ValueError("--fleet-safe-routing requires a boolean")
    if fleet_safe_routing is True:
        _check_prereq_false(
            "--fleet-safe-routing",
            (
                (
                    "split critic",
                    split,
                    "--tactical-routing, --combat-readiness, --bounded-safety, --atmosphere-safety, "
                    "--crew-survival and --split-critic",
                ),
                (
                    "crew survival",
                    crew_survival,
                    "--tactical-routing, --combat-readiness, --bounded-safety, --atmosphere-safety and --crew-survival",
                ),
                (
                    "atmosphere safety",
                    atmosphere_safety,
                    "--tactical-routing, --combat-readiness, --bounded-safety and --atmosphere-safety",
                ),
                ("bounded safety", bounded_safety, "--tactical-routing, --combat-readiness and --bounded-safety"),
                ("combat readiness", combat_readiness, "--tactical-routing and --combat-readiness"),
                ("tactical routing", tactical_routing, "--tactical-routing"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    survival_economy = getattr(args, "survival_economy", None)
    if survival_economy is not None and type(survival_economy) is not bool:
        raise ValueError("--survival-economy requires a boolean")
    if survival_economy is True:
        _check_prereq_false(
            "--survival-economy",
            (
                (
                    "split critic",
                    split,
                    "--fleet-safe-routing, --tactical-routing, --combat-readiness, --bounded-safety, "
                    "--atmosphere-safety, --crew-survival and --split-critic",
                ),
                (
                    "crew survival",
                    crew_survival,
                    "--fleet-safe-routing, --tactical-routing, --combat-readiness, --bounded-safety, "
                    "--atmosphere-safety and --crew-survival",
                ),
                (
                    "atmosphere safety",
                    atmosphere_safety,
                    "--fleet-safe-routing, --tactical-routing, --combat-readiness, --bounded-safety "
                    "and --atmosphere-safety",
                ),
                (
                    "bounded safety",
                    bounded_safety,
                    "--fleet-safe-routing, --tactical-routing, --combat-readiness and --bounded-safety",
                ),
                (
                    "combat readiness",
                    combat_readiness,
                    "--fleet-safe-routing, --tactical-routing and --combat-readiness",
                ),
                ("tactical routing", tactical_routing, "--fleet-safe-routing and --tactical-routing"),
                ("fleet safe routing", fleet_safe_routing, "--fleet-safe-routing"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    loot_wait = getattr(args, "loot_wait", None)
    if loot_wait is not None and type(loot_wait) is not bool:
        raise ValueError("--loot-wait requires a boolean")
    if loot_wait is True:
        _check_prereq_false(
            "--loot-wait",
            (
                (
                    "split critic",
                    split,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety, --atmosphere-safety, --crew-survival and --split-critic",
                ),
                (
                    "crew survival",
                    crew_survival,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety, --atmosphere-safety and --crew-survival",
                ),
                (
                    "atmosphere safety",
                    atmosphere_safety,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety and --atmosphere-safety",
                ),
                (
                    "bounded safety",
                    bounded_safety,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness "
                    "and --bounded-safety",
                ),
                (
                    "combat readiness",
                    combat_readiness,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing and --combat-readiness",
                ),
                (
                    "tactical routing",
                    tactical_routing,
                    "--survival-economy, --fleet-safe-routing and --tactical-routing",
                ),
                ("fleet safe routing", fleet_safe_routing, "--survival-economy and --fleet-safe-routing"),
                ("survival economy", survival_economy, "--survival-economy"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )
    action_score = getattr(args, "action_score", None)
    if action_score is not None and type(action_score) is not bool:
        raise ValueError("--action-score requires a boolean")
    if action_score is True:
        _check_prereq_false(
            "--action-score",
            (
                (
                    "split critic",
                    split,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety, --atmosphere-safety, --crew-survival and --split-critic",
                ),
                (
                    "crew survival",
                    crew_survival,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety, --atmosphere-safety and --crew-survival",
                ),
                (
                    "atmosphere safety",
                    atmosphere_safety,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness, "
                    "--bounded-safety and --atmosphere-safety",
                ),
                (
                    "bounded safety",
                    bounded_safety,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing, --combat-readiness "
                    "and --bounded-safety",
                ),
                (
                    "combat readiness",
                    combat_readiness,
                    "--survival-economy, --fleet-safe-routing, --tactical-routing and --combat-readiness",
                ),
                (
                    "tactical routing",
                    tactical_routing,
                    "--survival-economy, --fleet-safe-routing and --tactical-routing",
                ),
                ("fleet safe routing", fleet_safe_routing, "--survival-economy and --fleet-safe-routing"),
                ("survival economy", survival_economy, "--survival-economy"),
                ("directional airlocks", args.directional_airlocks, "--directional-airlocks"),
            ),
            resuming,
        )


def _check_split_settlement_flags(args, resuming):
    scrap = args.actor_baseline_scrap
    bout = getattr(args, "bout_settlement", None)
    survival = getattr(args, "survival_settlement", None)
    paced = getattr(args, "paced_survival_settlement", None)
    critic_paced = getattr(args, "critic_paced_survival_settlement", None)
    macro_prog = getattr(args, "macro_prog_survival_settlement", None)
    macro_paced = getattr(args, "macro_paced_survival_settlement", None)
    tactical_surv = getattr(args, "tactical_survival_settlement", None)
    paced_tactical = getattr(args, "paced_tactical_settlement", None)
    survival_econ_settle = getattr(args, "survival_economy_settlement", None)
    split = getattr(args, "split_critic", None)
    survival_econ_arch = getattr(args, "survival_economy", None)
    other_base = (
        args.zero_actor_baseline is not None
        or scrap is not None
        or args.elapsed_actor is not None
        or args.clear_settlement is not None
    )
    settlements = (
        ("bout_settlement", "--bout-settlement", bout),
        ("survival_settlement", "--survival-settlement", survival),
        ("paced_survival_settlement", "--paced-survival-settlement", paced),
        ("critic_paced_survival_settlement", "--critic-paced-survival-settlement", critic_paced),
        ("macro_prog_survival_settlement", "--macro-prog-survival-settlement", macro_prog),
        ("macro_paced_survival_settlement", "--macro-paced-survival-settlement", macro_paced),
        ("tactical_survival_settlement", "--tactical-survival-settlement", tactical_surv),
        ("paced_tactical_settlement", "--paced-tactical-settlement", paced_tactical),
        ("survival_economy_settlement", "--survival-economy-settlement", survival_econ_settle),
    )
    for idx, (key, cli_flag, val) in enumerate(settlements):
        peers = [other for j, (_, _, other) in enumerate(settlements) if j != idx]
        if val is not None and (args.mode != "train" or type(val) is not bool):
            raise ValueError(f"{cli_flag} requires train mode and a boolean")
        if val is not None and (other_base or any(peer is not None for peer in peers)):
            if resuming:
                raise ValueError(f"resume conditions changed: {key.replace('_', ' ')}")
            raise ValueError(
                f"{cli_flag} cannot be combined with another actor baseline, elapsed actor or settlement flag"
            )
        if val is True and split is False:
            if resuming:
                raise ValueError("resume conditions changed: split critic")
            raise ValueError(f"{cli_flag} requires --split-critic")
    if survival_econ_settle is True and survival_econ_arch is False:
        if resuming:
            raise ValueError("resume conditions changed: survival economy")
        raise ValueError("--survival-economy-settlement requires --survival-economy")
    _check_safety_arch_flags(args, resuming, split)


def _check_budget(args):
    resuming = bool(args.resume or args.recover_crash)
    if args.zero_actor_baseline is not None and (args.mode != "train" or type(args.zero_actor_baseline) is not bool):
        raise ValueError("--zero-actor-baseline requires train mode and a boolean")
    scrap = args.actor_baseline_scrap
    if scrap is not None and (args.mode != "train" or type(scrap) is not int or scrap != ACTOR_BASELINE_SCRAP):
        raise ValueError("--actor-baseline-scrap requires 195 in train mode without --[no-]zero-actor-baseline")
    if scrap is not None and args.zero_actor_baseline is not None:
        if resuming:
            raise ValueError("resume conditions changed: actor baseline scrap")
        raise ValueError("--actor-baseline-scrap requires 195 in train mode without --[no-]zero-actor-baseline")
    if args.elapsed_actor is not None and (args.mode != "train" or type(args.elapsed_actor) is not bool):
        raise ValueError("--elapsed-actor requires train mode and a boolean")
    if args.elapsed_actor and (args.zero_actor_baseline is not None or (scrap is None and not resuming)):
        if resuming:
            raise ValueError("resume conditions changed: elapsed actor")
        raise ValueError("--elapsed-actor requires --actor-baseline-scrap 195")
    if args.clear_settlement is not None and (args.mode != "train" or type(args.clear_settlement) is not bool):
        raise ValueError("--clear-settlement requires train mode and a boolean")
    if args.clear_settlement is not None and (
        args.zero_actor_baseline is not None or scrap is not None or args.elapsed_actor is not None
    ):
        if resuming:
            raise ValueError("resume conditions changed: clear settlement")
        raise ValueError(
            "--clear-settlement cannot be combined with --[no-]zero-actor-baseline, "
            "--actor-baseline-scrap or --[no-]elapsed-actor"
        )
    _check_split_settlement_flags(args, resuming)
    target = args.target_decisions
    if target is not None and (args.mode != "train" or type(target) is not int or target < 1):
        raise ValueError("--target-decisions requires train mode and a positive integer")
    kind = seed_kind(args)
    # Each kind is one unbroken range, so its ends bound every seed between them.
    if any(seeds.kind(n) != (kind, None) for n in (args.first, args.first + args.episodes - 1)):
        raise ValueError(f"all effective seeds must be {kind}" + (" with --dry-run" if args.dry_run else ""))


def _actor_config(args, previous=None):
    """Only a continuing run inherits an omitted policy baseline, never incoming weights."""
    resuming = previous is not None and args.mode == "train"
    previous = previous if resuming else {}
    bout = getattr(args, "bout_settlement", None)
    survival = getattr(args, "survival_settlement", None)
    paced = getattr(args, "paced_survival_settlement", None)
    critic_paced = getattr(args, "critic_paced_survival_settlement", None)
    macro_prog = getattr(args, "macro_prog_survival_settlement", None)
    macro_paced = getattr(args, "macro_paced_survival_settlement", None)
    tactical_surv = getattr(args, "tactical_survival_settlement", None)
    paced_tactical = getattr(args, "paced_tactical_settlement", None)
    survival_econ_settle = getattr(args, "survival_economy_settlement", None)
    specified = sum(
        flag is not None
        for flag in (
            args.zero_actor_baseline,
            args.actor_baseline_scrap,
            args.clear_settlement,
            bout,
            survival,
            paced,
            critic_paced,
            macro_prog,
            macro_paced,
            tactical_surv,
            paced_tactical,
            survival_econ_settle,
        )
    )
    if specified > 1 or (
        args.elapsed_actor is not None
        and any(
            flag is not None
            for flag in (
                args.zero_actor_baseline,
                args.clear_settlement,
                bout,
                survival,
                paced,
                critic_paced,
                macro_prog,
                macro_paced,
                tactical_surv,
                paced_tactical,
                survival_econ_settle,
            )
        )
    ):
        if resuming:
            raise ValueError("resume conditions changed: conflicting actor baseline flags")
        raise ValueError("conflicting actor baseline flags")
    inherit = specified == 0
    # Reconstruct canonical fields so that strict resume comparison rejects malformed settings.
    for key, cli_flag, val in (
        ("survival_economy_settlement", "--survival-economy-settlement", survival_econ_settle),
        ("paced_tactical_settlement", "--paced-tactical-settlement", paced_tactical),
        ("tactical_survival_settlement", "--tactical-survival-settlement", tactical_surv),
        ("macro_paced_survival_settlement", "--macro-paced-survival-settlement", macro_paced),
        ("macro_prog_survival_settlement", "--macro-prog-survival-settlement", macro_prog),
        ("critic_paced_survival_settlement", "--critic-paced-survival-settlement", critic_paced),
        ("paced_survival_settlement", "--paced-survival-settlement", paced),
        ("survival_settlement", "--survival-settlement", survival),
        ("bout_settlement", "--bout-settlement", bout),
        ("clear_settlement", "--clear-settlement", args.clear_settlement),
    ):
        if val is True or (inherit and previous.get(key) is True):
            if args.elapsed_actor is not None:
                if resuming:
                    raise ValueError("resume conditions changed: elapsed actor")
                raise ValueError(f"{cli_flag} cannot be combined with --[no-]elapsed-actor")
            return {key: True}
    if args.actor_baseline_scrap is not None or (inherit and "actor_baseline_scrap" in previous):
        config = {"actor_baseline_scrap": ACTOR_BASELINE_SCRAP}
        if args.elapsed_actor is True or (args.elapsed_actor is None and previous.get("elapsed_actor") is True):
            config["elapsed_actor"] = True
        return config
    if args.elapsed_actor is True:
        if resuming:
            raise ValueError("resume conditions changed: elapsed actor")
        raise ValueError("--elapsed-actor requires --actor-baseline-scrap 195")
    if args.zero_actor_baseline is True or (inherit and previous.get("zero_actor_baseline") is True):
        return {"zero_actor_baseline": True}
    return {}


def _resume_args(args, previous, config):
    """Verify evidence and recover pending starts under the original caps first."""
    if _dicts_strictly_equal(previous, config):
        return args
    if args.mode != "train" or not _dicts_strictly_equal(
        previous | {"episodes": args.episodes, "target_decisions": args.target_decisions}, config
    ):
        for key in (
            "zero_actor_baseline",
            "actor_baseline_scrap",
            "elapsed_actor",
            "clear_settlement",
            "bout_settlement",
            "survival_settlement",
            "paced_survival_settlement",
            "critic_paced_survival_settlement",
            "macro_prog_survival_settlement",
            "macro_paced_survival_settlement",
            "tactical_survival_settlement",
            "paced_tactical_settlement",
            "survival_economy_settlement",
        ):
            if not _strict_field_equal(previous.get(key), config.get(key)) or (key in previous) != (key in config):
                raise ValueError(f"resume conditions changed: {key.replace('_', ' ')}")
        raise ValueError("resume conditions changed")
    original = copy(args)
    for key in ("episodes", "target_decisions"):
        old, new = previous[key], config[key]
        if old is None and new is None:
            continue
        if type(old) is not int or type(new) is not int or not 1 <= old <= new:
            raise ValueError("resume conditions changed: training caps may only increase")
        setattr(original, key, old)
    return original


def _directional_airlocks(requested, payload):
    source = payload.get("config", {})
    if not isinstance(source, dict):
        raise ValueError("invalid checkpoint config")
    if "directional_airlocks" not in source:
        if requested and (
            source.get("mode") == "eval"
            or payload.get("decisions")
            or payload.get("completed")
            or "picker" in payload
            or "grader" in payload
        ):
            raise ValueError("cannot change directional airlocks on a legacy run")
        return requested is True
    stored = source["directional_airlocks"]
    if type(stored) is not bool or (requested is not None and requested is not stored):
        raise ValueError("directional airlocks do not match checkpoint config")
    return stored


_BOOL_ARCH_FIELDS = (
    "center_rooms",
    "split_critic",
    "bounded_safety",
    "combat_readiness",
    "tactical_routing",
    "fleet_safe_routing",
    "survival_economy",
    "loot_wait",
    "action_score",
)
_STRICT_CONFIG_ARCH_FIELDS = (
    "repair_crew",
    "center_rooms",
    "oxygen_response",
    "split_critic",
    "crew_survival",
    "atmosphere_safety",
    "bounded_safety",
    "combat_readiness",
    "tactical_routing",
    "fleet_safe_routing",
    "survival_economy",
    "loot_wait",
    "action_score",
)
_ARCH_FIELDS = (
    "room_links",
    "route_distance",
    *_STRICT_CONFIG_ARCH_FIELDS,
)


def _feature_enabled(net, field):
    return getattr(net, field) if field in _BOOL_ARCH_FIELDS else getattr(net, field) is not None


def _check_config_model_feature(source, net, field, *, where="checkpoint"):
    enabled = _feature_enabled(net, field)
    unexpected = field in _STRICT_CONFIG_ARCH_FIELDS and not enabled and field in source
    if source.get(field, False) is not enabled or unexpected:
        raise ValueError(f"{field.replace('_', ' ')} settings differ between {where} config and model")


def _configure_architecture(args, net, payload, config, *, priors=None):
    for field, add in (
        ("room_links", net.add_room_links),
        ("route_distance", net.add_route_distance),
        ("repair_crew", net.add_repair_crew),
        ("center_rooms", net.add_center_rooms),
        ("oxygen_response", net.add_oxygen_response),
        ("split_critic", net.add_split_critic),
        ("crew_survival", net.add_crew_survival),
        ("atmosphere_safety", net.add_atmosphere_safety),
        ("bounded_safety", lambda: net.add_bounded_safety(priors=priors)),
        ("combat_readiness", net.add_combat_readiness),
        ("tactical_routing", net.add_tactical_routing),
        ("fleet_safe_routing", net.add_fleet_safe_routing),
        ("survival_economy", net.add_survival_economy),
        ("loot_wait", net.add_loot_wait),
        ("action_score", net.add_action_score),
    ):
        label = field.replace("_", " ")
        requested = getattr(args, field, None)
        enabled = _feature_enabled(net, field)
        if "config" in payload:
            _check_config_model_feature(payload["config"], net, field, where="checkpoint")
        if requested and not enabled:
            # A run archive is never an architecture conversion source, even at step zero.
            if payload.keys() - {"model", "provenance"}:
                raise ValueError(f"{label} requires a fresh start or bare initial weights")
            if field != "room_links" and args.mode != "train" and not args.dry_run:
                raise ValueError(f"enable {label} only in training or a looking --dry-run")
            add()
        if enabled or requested:
            if requested is False:
                raise ValueError(f"cannot disable {label} on this checkpoint")
            config[field] = True


def _restore_run(original, runs, state, progress, config, *, schema, bundle):
    old = progress["config"]
    if file_hash(state / "initial.pt") != progress["initial_sha256"]:
        raise ValueError("initial checkpoint changed")
    initial_payload = torch.load(state / "initial.pt", map_location="cpu", weights_only=True)
    if (
        not isinstance(initial_payload, dict)
        or not isinstance(initial_payload.get("config"), dict)
        or not isinstance(initial_payload.get("model"), dict)
    ):
        raise ValueError("invalid initial checkpoint")
    initial = initial_payload["config"]
    if initial.get("directional_airlocks") is not old.get("directional_airlocks"):
        raise ValueError("resume conditions changed: directional airlocks")
    for field in (
        "room_links",
        "route_distance",
        "repair_crew",
        "center_rooms",
        "oxygen_response",
        "split_critic",
        "crew_survival",
        "atmosphere_safety",
        "bounded_safety",
        "combat_readiness",
        "tactical_routing",
        "fleet_safe_routing",
        "survival_economy",
        "loot_wait",
        "action_score",
        "stow_guard",
        "power_guard",
        "zero_actor_baseline",
        "actor_baseline_scrap",
        "elapsed_actor",
        "clear_settlement",
        "bout_settlement",
        "survival_settlement",
        "paced_survival_settlement",
        "critic_paced_survival_settlement",
        "macro_prog_survival_settlement",
        "macro_paced_survival_settlement",
        "tactical_survival_settlement",
        "paced_tactical_settlement",
        "survival_economy_settlement",
    ):
        if not _strict_field_equal(initial.get(field), old.get(field)) or (field in initial) != (field in old):
            raise ValueError(f"resume conditions changed: {field.replace('_', ' ')}")
    initial_model = initial_payload["model"]
    progress_model = progress["model"]
    initial_net = model.restore(initial_model, schema, priors=bundle)
    check_policy(initial_net)
    for field in _ARCH_FIELDS:
        _check_config_model_feature(initial, initial_net, field, where="initial checkpoint")
    for key in (
        "version",
        "width",
        "layers",
        "heads",
        "readout",
        "two_stage",
        "burning_sound_id",
        "loot_wait",
        "action_score",
        "score_bound",
    ):
        if not _strict_field_equal(initial_model.get(key), progress_model.get(key)) or (key in initial_model) != (
            key in progress_model
        ):
            raise ValueError(f"resume conditions changed: initial model {key.replace('_', ' ')}")
    verified = _verified_rows(runs, progress, original, config["git"], config["machine"])
    pending = state / "pending.json"
    if pending.exists():
        _recover(
            state, runs, strict_json.loads(pending.read_bytes()), progress, original, config["git"], config["machine"]
        )
    if old != config:
        caps = ("episodes", "target_decisions")
        progress["config"] = config
        (state / "report.json").unlink(missing_ok=True)
        _torch_save_atomic(progress, state / "checkpoint.pt")
        _sync_directory(state)
        event(
            state / "events.jsonl",
            "extend",
            attempt=progress["attempt"],
            old={key: old[key] for key in caps},
            new={key: config[key] for key in caps},
        )
    return verified


def _settings_for(rate, actor_config):
    if actor_config.get("survival_economy_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.005,
            grader_epochs=1,
            critic_warmup_updates=3,
            separate_va_clip=True,
            decouple_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=1.5e-4,
            macro_grader_rate=1e-4,
        )
    if actor_config.get("paced_tactical_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.005,
            grader_epochs=1,
            critic_warmup_updates=3,
            separate_va_clip=True,
            decouple_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=1.5e-4,
            macro_grader_rate=5e-5,
        )
    if actor_config.get("tactical_survival_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.005,
            grader_epochs=1,
            critic_warmup_updates=3,
            separate_va_clip=True,
            decouple_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=1.5e-4,
        )
    if actor_config.get("macro_paced_survival_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.005,
            grader_epochs=2,
            critic_warmup_updates=3,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=3e-4,
        )
    if actor_config.get("critic_paced_survival_settlement") or actor_config.get("macro_prog_survival_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.01,
            grader_epochs=2,
            critic_warmup_updates=3,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=3e-4,
        )
    if actor_config.get("paced_survival_settlement"):
        return ppo.Settings(
            rate=rate,
            gamma=1.0,
            lam=0.95,
            entropy_weight=0.001,
            grader_epochs=4,
            critic_warmup_updates=3,
            separate_va_clip=True,
            entropy_pk_detached=True,
            micro_chunk=64,
            grader_rate=3e-4,
        )
    return ppo.Settings(
        rate=rate,
        gamma=1.0,
        lam=0.95,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
        grader_rate=3e-4 if (actor_config.get("bout_settlement") or actor_config.get("survival_settlement")) else None,
    )


def _require_split_critic(config, net):
    for key in (
        "bout_settlement",
        "survival_settlement",
        "paced_survival_settlement",
        "critic_paced_survival_settlement",
        "macro_prog_survival_settlement",
        "macro_paced_survival_settlement",
        "tactical_survival_settlement",
        "paced_tactical_settlement",
        "survival_economy_settlement",
        "crew_survival",
    ):
        if config.get(key) and not net.split_critic:
            raise ValueError(f"--{key.replace('_', '-')} requires --split-critic")
    if config.get("survival_economy_settlement") and not net.survival_economy:
        raise ValueError("--survival-economy-settlement requires --survival-economy")
    arch_chain = (
        (
            "atmosphere_safety",
            ("--crew-survival", "--split-critic"),
            lambda n: n.split_critic and n.crew_survival is not None,
        ),
        (
            "bounded_safety",
            ("--atmosphere-safety", "--crew-survival", "--split-critic"),
            lambda n: n.split_critic and n.crew_survival is not None and n.atmosphere_safety is not None,
        ),
        (
            "combat_readiness",
            ("--bounded-safety", "--atmosphere-safety", "--crew-survival", "--split-critic"),
            lambda n: (
                n.split_critic and n.crew_survival is not None and n.atmosphere_safety is not None and n.bounded_safety
            ),
        ),
        (
            "tactical_routing",
            ("--combat-readiness", "--bounded-safety", "--atmosphere-safety", "--crew-survival", "--split-critic"),
            lambda n: (
                n.split_critic
                and n.crew_survival is not None
                and n.atmosphere_safety is not None
                and n.bounded_safety
                and n.combat_readiness
            ),
        ),
        (
            "fleet_safe_routing",
            (
                "--tactical-routing",
                "--combat-readiness",
                "--bounded-safety",
                "--atmosphere-safety",
                "--crew-survival",
                "--split-critic",
            ),
            lambda n: (
                n.split_critic
                and n.crew_survival is not None
                and n.atmosphere_safety is not None
                and n.bounded_safety
                and n.combat_readiness
                and n.tactical_routing
            ),
        ),
        (
            "survival_economy",
            (
                "--fleet-safe-routing",
                "--tactical-routing",
                "--combat-readiness",
                "--bounded-safety",
                "--atmosphere-safety",
                "--crew-survival",
                "--split-critic",
            ),
            lambda n: (
                n.split_critic
                and n.crew_survival is not None
                and n.atmosphere_safety is not None
                and n.bounded_safety
                and n.combat_readiness
                and n.tactical_routing
                and n.fleet_safe_routing
            ),
        ),
        (
            "loot_wait",
            (
                "--survival-economy",
                "--fleet-safe-routing",
                "--tactical-routing",
                "--combat-readiness",
                "--bounded-safety",
                "--atmosphere-safety",
                "--crew-survival",
                "--split-critic",
            ),
            lambda n: (
                n.split_critic
                and n.crew_survival is not None
                and n.atmosphere_safety is not None
                and n.bounded_safety
                and n.combat_readiness
                and n.tactical_routing
                and n.fleet_safe_routing
                and n.survival_economy
            ),
        ),
        (
            "action_score",
            (
                "--survival-economy",
                "--fleet-safe-routing",
                "--tactical-routing",
                "--combat-readiness",
                "--bounded-safety",
                "--atmosphere-safety",
                "--crew-survival",
                "--split-critic",
            ),
            lambda n: (
                n.split_critic
                and n.crew_survival is not None
                and n.atmosphere_safety is not None
                and n.bounded_safety
                and n.combat_readiness
                and n.tactical_routing
                and n.fleet_safe_routing
                and n.survival_economy
            ),
        ),
    )
    for key, reqs, ok in arch_chain:
        if config.get(key):
            cli = f"--{key.replace('_', '-')}"
            if not ok(net):
                msg = ", ".join(reqs[:-1]) + f" and {reqs[-1]}"
                raise ValueError(f"{cli} requires {msg}")
            if config.get("directional_airlocks") is not True:
                raise ValueError(f"{cli} requires --directional-airlocks")


def _launch(args, runs, state, git, bundle, command):
    train = args.mode == "train"
    incoming = args.checkpoint
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = _settings_for(args.rate, {})
    config = {
        "name": args.name,
        "mode": args.mode,
        "dry_run": args.dry_run,
        "first": args.first,
        "episodes": args.episodes,
        "target_decisions": args.target_decisions,
        "workers": args.workers,
        "decisions": args.wave_decisions,
        "wave_episodes": args.wave_episodes,
        "bundle": bundle.bundle_id,
        "checkpoint": file_hash(incoming) if incoming else None,
        "temperature": args.temperature,
        "generator": args.generator,
        "settings": asdict(settings),
        "git": git,
        "machine": {"name": machine_name(), "cpu": platform.processor() or platform.machine() or None},
        "question": args.question,
        "device": args.device,
    }
    # This is a run condition, independent of the checkpoint supplying the weights.
    # Before the guard existed, both checkpoints and manifests omitted the key.
    if type(args.stow_guard) is not bool:
        raise ValueError("stow_guard requires a boolean")
    if args.stow_guard:
        config["stow_guard"] = True
    power_guard = getattr(args, "power_guard", False)
    if type(power_guard) is not bool:
        raise ValueError("power_guard requires a boolean")
    if power_guard:
        config["power_guard"] = True
    archive = state / "checkpoint.pt"
    fault_file = state / "fault.json"
    original = None
    if fault_file.exists():
        raise ValueError(f"full-game experiment halted: {fault_file.read_text()}")
    if archive.exists():
        if not (args.resume or args.recover_crash):
            raise ValueError("existing experiment requires --resume")
        progress = torch.load(archive, map_location="cpu", weights_only=True)
        actor = _actor_config(args, progress["config"])
        config.update(actor)
        settings = _settings_for(args.rate, actor)
        config["settings"] = asdict(settings)
        directional = _directional_airlocks(args.directional_airlocks, progress)
        if directional or "directional_airlocks" in progress["config"]:
            config["directional_airlocks"] = directional
        net = model.restore(progress["model"], schema, priors=bundle)
        check_policy(net)
        _configure_architecture(args, net, progress, config, priors=bundle)
        original = _resume_args(args, progress["config"], config)
        _require_split_critic(config, net)
        _check_budget(args)
    else:
        _check_budget(args)
        actor = _actor_config(args)
        config.update(actor)
        settings = _settings_for(args.rate, actor)
        config["settings"] = asdict(settings)
        if args.resume or args.recover_crash or any(p.name != "lock" for p in state.iterdir()):
            raise ValueError("no committed checkpoint for resume")
        torch.manual_seed(args.generator)
        payload = {}
        if incoming:
            payload = torch.load(incoming, map_location="cpu", weights_only=True)
            net = model.restore(payload["model"], schema, priors=bundle)
            check_policy(net)
        else:
            net = model.Net(schema, width=128, layers=4, heads=4, priors=bundle, readout="ship", two_stage=True)
        directional = _directional_airlocks(args.directional_airlocks, payload)
        config["directional_airlocks"] = directional
        _configure_architecture(args, net, payload, config, priors=bundle)
        _require_split_critic(config, net)
        progress = {
            "config": config,
            "model": model.checkpoint(net),
            "next_seed": args.first,
            "cohorts": [],
            "completed": 0,
            "decisions": 0,
            "abandoned": [],
            "attempt": 0,
            "timers": dict.fromkeys(STAGES, 0.0),
        }
        initial = state / "initial.pt"
        _torch_save_atomic(progress, initial)
        progress["initial_sha256"] = file_hash(initial)
        _torch_save_atomic(progress, archive)
        _sync_directory(state)
        event(state / "events.jsonl", "launch", config=config, initial_sha256=progress["initial_sha256"])
    pending = state / "pending.json"
    net.to(args.device)
    optim = ppo.make_optimizers(net, settings) if train else None
    draws = torch.Generator().manual_seed(args.generator)
    shuffle = torch.Generator().manual_seed(args.generator + 1)
    if train and progress["completed"]:
        if not {"picker", "grader", "draws", "shuffle"} <= progress.keys():
            raise ValueError("missing training optimizer or generator state")
        optim.picker.load_state_dict(progress["picker"])
        optim.grader.load_state_dict(progress["grader"])
        draws.set_state(progress["draws"])
        shuffle.set_state(progress["shuffle"])
    verified = (
        _restore_run(original, runs, state, progress, config, schema=schema, bundle=bundle)
        if original is not None
        else []
    )

    def update(batch):
        grader_only = len(progress["cohorts"]) < settings.critic_warmup_updates
        metrics = check2.update_paired(net, optim, batch, settings, shuffle, grader_only=grader_only)
        event(
            state / "events.jsonl",
            "ppo",
            attempt=progress["attempt"] + 1,
            decisions=len(batch.picks),
            metrics=metrics,
            **batch.diagnostics,
        )

    while progress["completed"] < args.episodes and (
        args.target_decisions is None or progress["decisions"] < args.target_decisions
    ):
        attempt = progress["attempt"] + 1
        intent = _intent(args, attempt, progress["next_seed"], progress["completed"])
        name, numbers = intent["name"], intent["seeds"]
        options = _claim_options(runs, name, numbers, args, git)
        artifact(pending, intent)
        folder, _ = launcher.claim_run(
            runs,
            name,
            numbers,
            git=git,
            code=git,
            workers=len(numbers),
            machine=config["machine"],
            **options,
        )
        digest = launcher.manifest_digest(folder)
        event(state / "events.jsonl", "claimed", manifest=digest, **intent)
        episodes = [
            BridgeEpisode(
                FullGameSpec(
                    n,
                    bot=f"fullgame-{args.mode}",
                    record_path=str(folder / f"{n}.jsonl.gz"),
                    manifest_sha256=digest,
                    expose_hidden=train,
                    stow_guard=args.stow_guard,
                    power_guard=power_guard,
                ),
                bundle,
                python_cmd=command,
                schema=schema,
                directional_airlocks=directional,
            )
            for n in numbers
        ]
        timers = dict.fromkeys(STAGES, 0.0)

        def wave(decisions, rows, *, index=attempt, directory=folder, sha=digest, seconds=timers):
            for row in rows:
                stored = launcher.append_summary(
                    directory, directory / f"{row['seed']}.jsonl.gz", expected_manifest_sha256=sha
                )
                if not _dicts_strictly_equal(stored, row):
                    raise ValueError("recorded result differs from worker result")
            event(
                state / "events.jsonl",
                "wave",
                attempt=index,
                decisions=decisions,
                finished=[r["seed"] for r in rows],
                cohort_seconds=seconds,
            )

        try:
            rows = collect_update(
                net,
                episodes,
                draws if train else {n: episode_sample_generator(args.generator, n) for n in numbers},
                decisions=args.wave_decisions,
                episode_limit=args.wave_episodes,
                timers=timers,
                on_wave=wave,
                update=update if train else None,
                temperature=args.temperature,
                zero_actor_baseline=config.get("zero_actor_baseline", False),
                actor_baseline_scrap=config.get("actor_baseline_scrap"),
                elapsed_actor=config.get("elapsed_actor", False),
                clear_settlement=config.get("clear_settlement", False),
                bout_settlement=config.get("bout_settlement", False),
                survival_settlement=config.get("survival_settlement", False),
                paced_survival_settlement=config.get("paced_survival_settlement", False),
                critic_paced_survival_settlement=config.get("critic_paced_survival_settlement", False),
                macro_prog_survival_settlement=config.get("macro_prog_survival_settlement", False),
                macro_paced_survival_settlement=config.get("macro_paced_survival_settlement", False),
                tactical_survival_settlement=config.get("tactical_survival_settlement", False),
                paced_tactical_settlement=config.get("paced_tactical_settlement", False),
                survival_economy_settlement=config.get("survival_economy_settlement", False),
            )
            scorecard(rows, numbers)
        except Exception as exc:
            fault = dict(
                status="fault", faults=1, error=type(exc).__name__, detail=str(exc), dry_run=args.dry_run, **intent
            )
            artifact(fault_file, fault)
            artifact(state / "report.json", fault)
            event(state / "events.jsonl", "fault", **fault)
            raise
        progress["cohorts"].append(
            {
                **intent,
                "manifest": digest,
                "summary_sha256": file_hash(kinds.summary_file(folder)),
            }
        )
        progress["completed"] += len(rows)
        progress["decisions"] += sum(row["decisions"] for row in rows)
        progress.update(next_seed=numbers[-1] + 1, attempt=attempt)
        for stage in STAGES:
            progress["timers"][stage] += timers[stage]
        if train:
            progress.update(
                model=model.checkpoint(net),
                picker=optim.picker.state_dict(),
                grader=optim.grader.state_dict(),
                draws=draws.get_state(),
                shuffle=shuffle.get_state(),
            )
        _torch_save_atomic(progress, archive)
        _sync_directory(state)
        event(state / "events.jsonl", "checkpoint", attempt=attempt, sha256=file_hash(archive), seconds=timers)
        pending.unlink()
    report = {
        "status": "complete",
        "decisions": progress["decisions"],
        "completed_episodes": progress["completed"],
        "initial_sha256": progress["initial_sha256"],
        "config": config,
        "dry_run": args.dry_run,
        "seconds": progress["timers"],
        "abandoned": progress["abandoned"],
        "checkpoint_sha256": file_hash(archive),
    }
    if len(verified) != progress["completed"]:
        verified = _verified_rows(runs, progress, args, git, config["machine"])
    if len(verified) != progress["completed"] or len({row["seed"] for row in verified}) != progress["completed"]:
        raise ValueError("unexpected completed training or evaluation seed count")
    if train and progress["abandoned"]:
        report["completed_training_runs"] = len(verified)
    else:
        report["scorecard"] = scorecard(verified, range(args.first, progress["next_seed"]))
    artifact(state / "report.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--target-decisions", type=int, help="train until this many decisions, finishing the cohort")
    parser.add_argument("--workers", type=int, default=1, help="episodes per frozen-policy cohort")
    parser.add_argument("--wave-decisions", type=int, default=512)
    parser.add_argument("--wave-episodes", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0, choices=(0.5, 1.0))
    parser.add_argument("--rate", type=float, default=1e-4)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument(
        "--zero-actor-baseline",
        action=argparse.BooleanOptionalAction,
        help="train with zero value estimates only for policy advantages (default: off, inherited on resume)",
    )
    baseline.add_argument(
        "--actor-baseline-scrap",
        type=int,
        choices=(ACTOR_BASELINE_SCRAP,),
        help="train with a fixed policy baseline in scrap units (default: learned, inherited on resume)",
    )
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument(
        "--elapsed-actor",
        action="store_true",
        default=None,
        help="discount by simulated time with --actor-baseline-scrap 195 in training (inherited on resume)",
    )
    clock.add_argument("--no-elapsed-actor", dest="elapsed_actor", action="store_false")
    settlement = parser.add_mutually_exclusive_group()
    settlement.add_argument(
        "--clear-settlement",
        action="store_true",
        default=None,
        help="train with clear-only lump-sum refund, timeout floor and strategic macro commits (inherited on resume)",
    )
    settlement.add_argument("--no-clear-settlement", dest="clear_settlement", action="store_false")
    parser.add_argument(
        "--bout-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with state-routed per-bout Check-2 combat, equipment macro settlement and 3e-4 grader rate "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with crew-aware per-bout combat (C3b), segment-local non-combat survival (M5d), "
        "Equip+3*Fuel Monte Carlo macro settlement and 3e-4 grader rate (requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--paced-survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with C3c bout-end O2 and 0.5 post-bout folding, immediate refusal and bounded combat pause "
        "penalties, PauseInv_zero weighting, entropy 0.001, grader_epochs 4 and 3 warmup updates "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--critic-paced-survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with C3c bout-end O2 and 0.5 post-bout folding, zero refusal penalty, bounded combat excess "
        "pause-streak penalty on non-ends_pause actions, critic-only PauseInv_zero weighting, entropy 0.01, "
        "grader_epochs 2 and 3 warmup updates (requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--macro-prog-survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with C3c combat + pause-streak penalty, macro progression targets (0.5*seg_surv + 1/400 "
        "Equip+3*Fuel+repair_credit + 0.35*sector_delta) and combat-only critic PauseInv_zero weighting "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--macro-paced-survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with C3c combat + pause-streak penalty, 1/250 Equip+3*Fuel+repair_credit + 0.20*sector_delta "
        "+ per-beacon suffix spin penalty, state-only combat/macro balancing and entropy 0.005 "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--tactical-survival-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with survival-ordered retreat rewards, exact-conserving within-bout time-step GAE, "
        "forward/local beacon spin penalty with readiness exemptions, 0.10*sector_delta, crew_credit in 1/250 ef_rc, "
        "decouple_clip=True, grader_rate 1.5e-4, grader_epochs 1, critic_warmup_updates 3, and entropy 0.005 "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--paced-tactical-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with Bout8 combat/survival settlement plus consecutive combat advance_short spam penalty, "
        "map-churn spin penalty (open_map/close unexempt), 0.20*sector_delta, decouple_clip=True, "
        "grader_rate 1.5e-4, macro_grader_rate 5e-5, grader_epochs 1, critic_warmup_updates 3, and entropy 0.005 "
        "(requires --split-critic, inherited on resume)",
    )
    parser.add_argument(
        "--survival-economy-settlement",
        action=argparse.BooleanOptionalAction,
        help="train with Bout10 unshifted within-bout combat targets (O2_STEP_WEIGHT=0.0), store missile_credit & "
        "shield_bubble_credit in 1/250 ef_rc, store_open spin guard, per-segment capped macro critic weighting (8.0), "
        "decouple_clip=True, grader_rate 1.5e-4, macro_grader_rate 1e-4, grader_epochs 1, critic_warmup_updates 3, "
        "and entropy 0.005 (requires --split-critic and --survival-economy, inherited on resume)",
    )
    parser.add_argument("--generator", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--question", help="preregistered evaluation question")
    parser.add_argument("--checkpoint", type=Path, help="full-game checkpoint.pt to evaluate or initialize from")
    parser.add_argument(
        "--stow-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exclude weapon stows while another ship is visible (default: on, disable for legacy runs)",
    )
    parser.add_argument(
        "--power-guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="exclude power and armament-on candidates proven impossible by visible bars (default: off)",
    )
    parser.add_argument(
        "--room-links",
        action=argparse.BooleanOptionalAction,
        help="learn visible child-to-room projections (default: inherit checkpoint, otherwise off)",
    )
    parser.add_argument(
        "--route-distance",
        action=argparse.BooleanOptionalAction,
        help="learn a weight for jumps saved on the open map (requires room links, default: inherit or off)",
    )
    parser.add_argument(
        "--repair-crew",
        action=argparse.BooleanOptionalAction,
        help="learn weights for staffing and leaving repairs (requires route distance, default: inherit or off)",
    )
    parser.add_argument(
        "--center-rooms",
        action=argparse.BooleanOptionalAction,
        help="spread the mean system message across own rooms (requires repair crew, default: inherit or off)",
    )
    parser.add_argument(
        "--oxygen-response",
        action=argparse.BooleanOptionalAction,
        help="learn crew preferences for broken oxygen (requires --center-rooms, default: inherit or off)",
    )
    parser.add_argument(
        "--split-critic",
        action=argparse.BooleanOptionalAction,
        help="split A and B into zero-initialized combat and macro heads "
        "(requires --oxygen-response, default: inherit or off)",
    )
    parser.add_argument(
        "--crew-survival",
        action=argparse.BooleanOptionalAction,
        help="learn helm protection and medbay healing crew preferences "
        "(requires --split-critic, default: inherit or off)",
    )
    parser.add_argument(
        "--atmosphere-safety",
        action=argparse.BooleanOptionalAction,
        help="learn O2 power and gratuitous airlock safety preferences "
        "(requires --crew-survival and --directional-airlocks, default: inherit or off)",
    )
    parser.add_argument(
        "--bounded-safety",
        action=argparse.BooleanOptionalAction,
        help="bound safety/routing heads with tanh(cap=1.0), add exit routing and dark-room airlock guard "
        "(requires --atmosphere-safety and --directional-airlocks, default: inherit or off)",
    )
    parser.add_argument(
        "--combat-readiness",
        action=argparse.BooleanOptionalAction,
        help="combat-gate exit routing, protect recall while O2 is broken, and add bounded spare-power and "
        "waste-guard heads (requires --bounded-safety and --directional-airlocks, default: inherit or off)",
    )
    parser.add_argument(
        "--tactical-routing",
        action=argparse.BooleanOptionalAction,
        help="add v14 enemy_room_links with centering, LeakyReLU critics, clean V_macro_B input, fire-safe/O2-safe "
        "repair refinement, and bounded fire_vent, medbay_power, pre_jump_readiness, and explore_routing heads "
        "(requires --combat-readiness and --directional-airlocks, default: inherit or off)",
    )
    parser.add_argument(
        "--fleet-safe-routing",
        action=argparse.BooleanOptionalAction,
        help="add v15 fleet-safe routing (always-active exit routing, direct forward/neutral explore targets with "
        "cap=0.5/1.0, bounded fleet_avoid -log(8), pre_jump_readiness -log(4) without open_map, and zeroed hidden "
        "enemy inputs on non-combat V_macro_B; requires --tactical-routing and --directional-airlocks, "
        "default: inherit or off)",
    )
    parser.add_argument(
        "--survival-economy",
        action=argparse.BooleanOptionalAction,
        help="add v16 survival-economy architecture (broken-O2 dispatch revival with +2*log(8) boost and "
        "o2_rescue_kind +log(4), O2/Medbay combat critic residuals, balanced Explore jump progress with "
        "explore_routing (log(3), log(4)), 5-channel economy_guidance, storm-safe FTL-engine power recovery, "
        "and full visible borrowed V_macro_B; requires --fleet-safe-routing and --directional-airlocks, "
        "default: inherit or off)",
    )
    parser.add_argument(
        "--loot-wait",
        action=argparse.BooleanOptionalAction,
        help="add v17 fixed -log(32) post-kill map-open/departure logit shift on visibly safe frames with zero "
        "new parameters (requires --survival-economy and --directional-airlocks, default: inherit or off)",
    )
    parser.add_argument(
        "--action-score",
        action=argparse.BooleanOptionalAction,
        help="add v18 zero-initialized per-action-kind bounded candidate scoring (2.5*tanh centered per kind) "
        "decoupled from Stage-1 kind deltas (requires --survival-economy and --directional-airlocks, "
        "orthogonally composable with --loot-wait, default: inherit or off)",
    )
    parser.add_argument(
        "--directional-airlocks",
        action=argparse.BooleanOptionalAction,
        help="label individual airlock toggles by visible direction (default: inherit checkpoint, otherwise off)",
    )
    parser.add_argument("--bundle", type=Path, help="verified prior bundle (default: local bundle or extracted tables)")
    parser.add_argument("--container", default=os.environ.get("FTL_CONTAINER", "ftldev"))
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument("--recover-crash", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="looking seeds (1-1000) only: a smoke or speed run that supports no claim",
    )
    args = parser.parse_args(argv)
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name)
        or min(args.workers, args.episodes, args.wave_decisions, args.wave_episodes) < 1
        or args.generator < 0
        or not 0 < args.rate < 1
    ):
        parser.error("invalid experiment name, count, rate or generator")
    if args.mode == "eval" and not (args.question and args.checkpoint):
        parser.error("evaluation requires --question and --checkpoint")
    if args.mode == "train" and args.temperature != 1.0:
        parser.error("training requires T=1.0")
    try:
        _check_budget(args)
    except ValueError as exc:
        parser.error(str(exc))
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
    if dirty and not args.dry_run:
        parser.error("counted seeds require a clean checkout")
    if dirty and (args.resume or args.recover_crash):
        parser.error("resume and crash recovery require a clean checkout: uncommitted code has no identity")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if dirty:
        git += "-dirty"
    context = default_docker_context()
    runs = ROOT / "env" / "runs"
    try:
        verify_container_mount(args.container, context=context, env_dir=ROOT / "env")
        verify_runs_dir_writable(runs)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    ppo.pin()
    bundle_dir = args.bundle or ROOT / priors.DEFAULT_BUNDLE_DIR
    bundle = (
        priors.load_bundle(bundle_dir) if args.bundle or bundle_dir.exists() else priors.build_bundle(ROOT / "data")
    )
    state = runs / ".fullgame" / args.name
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _launch(args, runs, state, git, bundle, docker_command(args.container, context=context))


if __name__ == "__main__":
    main()
