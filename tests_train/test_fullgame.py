"""Full-game contracts from synthetic observations and real worker/host protocol."""

import copy
import gzip
import json
import math
import os
import subprocess
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ftlenv import candidates, kinds, runner, visible
from ftlenv.frame import ActionError
from ftlenv.game import GameFrozen
from test_bridge import Game, state
from test_priors import objects

from learn import _worker, bridge, check2, encode, fullgame_runner, launcher, layout, model, ppo, priors
from learn.fight import FULLGAME_HIDDEN_WIDTH, FullGameSpec
from learn.fullgame_collect import (
    ENDS_PAUSE_ACTS,
    STAGES,
    Collector,
    Trajectory,
    _frame_hull_snapshot,
    _standardize,
    bout_chains,
    collect_update,
    combat_only_pause_zero_weights,
    critic_paced_survival_chains,
    equip_fuel_repair_step_rewards,
    equip_fuel_step_rewards,
    equip_step_rewards,
    fixed_actor_baseline,
    macro_beacon_spin_penalties,
    macro_paced_survival_chains,
    macro_prog_survival_chains,
    macro_seg_inv_weights,
    paced_survival_chains,
    paced_tactical_beacon_spin_penalties,
    paced_tactical_chains,
    pause_zero_weights,
    survival_chains,
    survival_economy_beacon_spin_penalties,
    survival_economy_chains,
    tactical_beacon_spin_penalties,
    tactical_survival_chains,
    two_chain,
)
from learn.fullgame_runner import _recover, stated_for
from learn.fullgame_score import scorecard
from learn.fullgame_value import (
    CLEAR_DEFEAT_CAP,
    COMBAT_SHORT_ADVANCE_ACTS,
    COMBAT_SHORT_ADVANCE_CAP_STEPS,
    COMBAT_SHORT_ADVANCE_FREE,
    COMBAT_SHORT_ADVANCE_STEP,
    CREW_CREDIT_CAP,
    EQUIP_DEFEAT_CAP,
    EQUIP_FUEL_DEFEAT_CAP,
    HEALTH_BAR_MAX,
    IMMUTABLE_START_VALUE,
    MACRO_CRITIC_SEG_CAP,
    MACRO_ECON_SCALE,
    MACRO_PACED_ECON_SCALE,
    MACRO_PACED_SECTOR_BONUS,
    MACRO_PACED_SURVIVAL_WEIGHT,
    MACRO_SECTOR_BONUS,
    MACRO_SPIN_CAP,
    MACRO_SPIN_STEP_PENALTY,
    MACRO_SPIN_THRESHOLD,
    MACRO_SURVIVAL_WEIGHT,
    MACRO_TIMEOUT_PENALTY_SCRAP,
    MACRO_TRUE_PROGRESS_ACTS,
    MACRO_VICTORY_BONUS_SCRAP,
    MISSILE_CREDIT_CAP,
    O2_STEP_WEIGHT,
    OUTCOMES,
    PACED_TACTICAL_PROGRESS_ACTS,
    PACED_TACTICAL_SECTOR_BONUS,
    SHIELD_BUBBLE_CREDIT_STEP,
    START_EQUIP_FUEL,
    START_FUEL,
    START_VALUE,
    SURVIVAL_BOUT_KEYS,
    SURVIVAL_ECONOMY_PROGRESS_ACTS,
    TACTICAL_PROGRESS_ACTS,
    TACTICAL_READINESS_ACTS,
    TACTICAL_SECTOR_BONUS,
    TACTICAL_SPIN_HARD_CAP,
    TIMEOUT_PENALTY_SCRAP,
    BoutTracker,
    MacroSegmentTracker,
    ShipValue,
    SurvivalBoutTracker,
    Voyage,
    bouts_equal,
    clear_terminal_reward,
    combat_decision,
    equip_fuel_repair_terminal_reward,
    equip_fuel_terminal_reward,
    equip_terminal_reward,
    jumped_away_survival_bout_reward,
    macro_commit,
    macro_segments_equal,
    price_table,
    shaped,
    state_combat,
    strategic_macro_commit,
    survival_bout_o2_equal,
    survival_bouts_equal,
    validate_bouts,
    validate_macro_segments,
    validate_survival_bout_o2,
    validate_survival_bouts,
    visible_crew_hp,
    visible_o2_state,
)
from tests.test_fightlog import fightcheck
from tests.test_visible import crew, on_map, situated, with_doors


def kestrel():
    prices = {
        "system": {
            name: {"cost": cost, "startPower": start}
            for name, start, cost in (
                ("pilot", 1, 1),
                ("oxygen", 1, 0),
                ("engines", 2, 1),
                ("weapons", 4, 20),
                ("shields", 2, 125),
                ("sensors", 1, 40),
                ("doors", 1, 60),
                ("medbay", 1, 50),
                ("drones", 2, 60),
            )
        },
        "crew_race": {"human": {"cost": 45}},
        "drone": {"test_drone": {"cost": 50}},
        "augment": {"test_augment": {"cost": 60}},
        "weapon": {"launcher": {"cost": 38}, "laser": {"cost": 80}},
    }
    prices["system"]["weapons"].update({"2": 40, "3": 25})
    prices["system"]["engines"]["2"] = 10
    player = {
        "name": "PLAYER_SHIP_HARD",
        "scrap": 0,
        "fuel": 16,
        "missiles": 8,
        "drone_parts": 2,
        "hull": 30,
        "reactor": {"installed": 8, "max": 12, "battery": 4},
        "crew_waiting": [],
        "crew_between": [],
        "crew": [{"box": i, "name": "twins", "species": "human"} for i in (1, 2, 3)],
        "systems": [
            {"name": k, "capacity": {"weapons": 3, "engines": 2, "shields": 2}.get(k, 1)}
            for k in prices["system"]
            if k != "drones"
        ],
        "weapons": [{"name": k} for k in prices["weapon"]],
        "drones": [],
        "intruder_alert": False,
        "jumping": False,
    }
    obs = {
        "player": player,
        "enemy": None,
        "difficulty": 2,
        "advanced_edition": True,
        "map": {"sector": 0, "here": 0, "secret_sector": False, "open": False, "locations": []},
        "limits": {"requests": 100},
        "equipment": [{"kind": "weapon", "holds": "weapon", "name": k} for k in prices["weapon"]],
    }
    return prices, obs


def test_ship_components_and_visible_history():
    prices, obs = kestrel()
    val = ShipValue(prices)
    player = obs["player"]
    assert val(obs) == 985
    player["crew_waiting"] = [player["crew"].pop()]
    player["crew_between"] = [player["crew"][0]]
    player["crew"][0]["health"] = 1
    player["systems"][0].update(ion_locks=9, power=0, health=0)
    assert val(obs) == 985
    obs["equipment"].extend(
        [
            {"kind": "cargo", "holds": "weapon", "name": "laser"},
            {"kind": "over_augment", "holds": "augment", "name": "test_augment"},
        ]
    )
    assert val(obs) == 1125
    obs["equipment"] = None
    assert val(obs) == 1125
    player["weapons"].pop()
    assert val(obs) == 1045
    player["hull"] = 12
    obs["map"]["sector"] = 2
    before = val(obs)
    obs["map"]["sector"] = 3
    assert val(obs) == before
    obs["equipment"] = []
    assert val(obs) == before - 140


def test_drone_bundle_buy_upgrade_and_sell():
    prices, obs = kestrel()
    player = obs["player"]
    player["scrap"] = 120
    obs["shop"] = {"items": [{"id": 5, "kind": "system", "system": 4, "price": 85, "free": "test_drone"}]}
    val = ShipValue(prices)
    initial = val(obs)
    val.choosing(obs, {"type": "buy", "item": 5, "confirm": False})
    assert val.bundle_offer is None
    val.choosing(obs, {"type": "buy", "item": 5})
    player["scrap"] -= 85
    player["systems"].append({"name": "drones", "capacity": 2})
    player["drones"].append({"name": "test_drone"})
    assert val(obs) == initial
    val.choosing(obs, {"type": "sell"})
    player["scrap"] += 25
    player["drones"].clear()
    assert val(obs) == initial - 25
    prices["system"]["drones"]["3"] = 20
    player["scrap"] -= 20
    player["systems"][-1]["capacity"] += 1
    assert val(obs) == initial - 25


@pytest.mark.parametrize("reason", OUTCOMES)
def test_potential_settles_only_at_run_end(reason):
    changes = [shaped(985, 1085), shaped(1085, 945)]
    assert sum(changes) == pytest.approx(-0.02)
    assert sum(round(r * 2000) for r in [*changes, shaped(945, outcome=reason)]) == 2000 * (reason == "victory")


def test_two_chains_fold_reward_and_keep_pause_trace():
    # Two macros straddling 70 advancing combat orders. Combat reward 2 goes to the earlier macro.
    combat = [False, *([True] * 70), False]
    rewards = [0, 2, *([0] * 69), 1]
    a = [0.5, *([0] * 70), 0.25]
    b = [3, *([0] * 70), 0.75]
    frames = [0, *([1] * 70), 0]
    commits = [not c for c in combat]
    gain, tb = two_chain(rewards, b, combat, frames, commits)
    _, ta = two_chain(rewards, a, combat, frames, commits)
    assert ta[0] == pytest.approx(2 + 0.25 + 0.95 * 0.75)
    assert gain[0] == pytest.approx(2 + 0.75 - 3 + 0.95 * 0.25)
    assert tb[1] == pytest.approx(2 + 0.95**69 * (0.75 + 0.95 * 0.25))
    assert two_chain([0, 1], [0, 0], [True, True], [0, 1], [False, False])[0] == [1, 1]
    assert two_chain([0], [1], [True], [1], [False], bootstrap=3) == ([2], [3])
    assert ta != tb


def test_all_macro_commit_cases():
    committed = {
        "choose",
        "jump",
        "next_sector",
        "wait",
        "dismiss",
        "lockdown",
        "distress_signal",
        "buy",
        "sell",
        "upgrade",
        "upgrade_reactor",
        "open_map",
        "cloak",
        "battery",
        "teleport_target",
        "hacking_target",
        "hacking_pulse",
        "mind_target",
        "mind_target_self",
        "leave_crew",
    }
    paused = {
        "power_up",
        "power_down",
        "aim",
        "move",
        "move_aboard",
        "close",
        "door",
        "open_all",
        "close_all",
        "save_stations",
        "return_stations",
        "weapon_power_on",
        "weapon_power_off",
        "drone_power_on",
        "drone_power_off",
        "hold_fire",
        "aim_self",
        "reorder_weapon",
        "reorder_drone",
        "equip",
        "store_open",
        "airlock",
        "advance_frame",
        "advance_short",
        "advance_medium",
        "advance_event",
        "teleport_send_arm",
        "teleport_return_arm",
        "hacking_arm",
        "mind_arm",
        "mind_disarm",
        "open_leave_crew",
        "aim_first",
        "aim_cancel",
        "open_sector_map",
    }
    assert committed.isdisjoint(paused)
    assert committed | paused == set(candidates.ORDER)
    for act in candidates.ORDER:
        request = {"type": candidates.TYPES.get(act, act)}
        if act == "leave_crew":
            request["leave"] = True
        assert macro_commit(request, True, 0) is (act in committed)
        assert not macro_commit(request, False, 0)
        assert macro_commit(request, False, 1)
    assert macro_commit({"type": "buy", "confirm": True}, True, 0)
    assert not macro_commit({"type": "buy", "confirm": False}, True, 0)
    assert not macro_commit({"type": "leave_crew", "leave": False}, True, 0)
    assert macro_commit({"type": "drone_power", "on": True}, True, 0, spent_drone_part=True)
    with pytest.raises(ValueError, match="unclassified"):
        macro_commit({"type": "new"}, True, 0)


def test_buy_to_jump_decays_only_once_across_a_hundred_paused_orders():
    def gain(pauses):
        actions = ["buy", *(["power_up", "close"] * (pauses // 2)), "jump"]
        commits = [macro_commit({"type": candidates.TYPES.get(a, a)}, True, 0) for a in actions]
        # Return to the same post-buy state. Intermediate V differences must telescope.
        estimates = [2, *([3, -7] * (pauses // 2)), 3]
        rewards = [0.5, *([0] * pauses), 9]
        return two_chain(rewards, estimates, [False] * len(actions), [0] * len(actions), commits)[0][0]

    assert gain(100) == gain(0) == pytest.approx(0.5 + 3 - 2 + 0.95 * (9 - 3))


def test_public_classification_and_no_enemy_hidden():
    _, obs = kestrel()
    assert not combat_decision(obs, {"type": "move"})
    obs["enemy"] = {"hostile": True, "destroyed": False}
    assert combat_decision(obs, {"type": "move"})
    macro = ("jump", "next_sector", "open_map", "open_sector_map", "upgrade", "wait")
    assert all(not combat_decision(obs, {"type": action}) for action in macro)
    assert _worker._fullgame_hidden({}) == [0] * FULLGAME_HIDDEN_WIDTH
    assert _worker._fullgame_hidden(state(3)) == [1, *_worker._hidden_enemy_vector(state(3))]
    for bad in ({}, [], False, {"crew": []}):
        with pytest.raises((KeyError, TypeError, ValueError)):
            _worker._fullgame_hidden({"enemy": bad})


def test_reservation_survives_crash_and_salt_overlap(tmp_path):
    start = 10_000_001
    args = SimpleNamespace(
        mode="train", dry_run=False, name="first", workers=1, episodes=1, recover_crash=True, stow_guard=True
    )
    statement = stated_for(tmp_path, "first-cohort-1", [start], args, "clean")
    options = {
        "git": "clean",
        "code": "clean",
        "machine": "mac",
        "bot": "fullgame-train",
        "stated": statement,
        "expose_hidden": True,
    }
    options.update(fullgame=True, prelude_bot=None, max_prelude_decisions=0)
    folder, _ = launcher.claim_run(tmp_path, "first-cohort-1", [start], **options)
    for name in ("second", "first"):
        with pytest.raises(ValueError, match="already reserved"):
            launcher.claim_run(tmp_path, name, [1], salt=10_000_000, **options)
    with pytest.raises(ValueError, match="already reserved"):
        stated_for(tmp_path, "another", [start], args, "clean")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    intent = {"attempt": 1, "name": folder.name, "seeds": [start]}
    (state_dir / "pending.json").write_text(json.dumps(intent))
    progress = {"attempt": 0, "completed": 0, "abandoned": [], "next_seed": start}
    _recover(state_dir, tmp_path, intent, progress, args, "clean", "mac")
    assert progress == {"attempt": 1, "completed": 0, "abandoned": [intent], "next_seed": start + 1}


def test_scorecard_includes_every_outcome_and_refuses_forgery():
    prices, obs = kestrel()
    trip = Voyage(prices)
    for i in range(8):
        obs["map"]["sector"] = i
        obs["player"]["scrap"] += 1 if i else 0
        trip.observe(obs)
    rows = [
        {
            "seed": i,
            "faults": 0,
            "win": reason == "victory",
            "outcome": reason,
            "decisions": 1000,
            "sectors": trip.sectors[: 8 if reason == "victory" else 1],
            "pause_hits": i,
        }
        for i, reason in enumerate(OUTCOMES)
    ]
    numbers = range(len(rows))
    card = scorecard(rows, numbers)
    assert card["win_rate"] == card["sectors"][-1]["arrival_rate"] == 1 / 6
    assert card["sectors"][0]["reached"] == 6
    assert card["sectors"][-1]["scrap_collected"] == 7
    assert card["sectors"][-1]["beacons_visited"] == 8
    assert card["pause_hit_rate"] == 5 / 6 and card["pause_hits"] == 15
    for forgery in (
        {"win": False},
        {"faults": 1},
        {"fixture": {}},
        {"pause_hits": 11},
        {"seed": 2},
        {"sectors": trip.sectors[:1]},
        {"outcome": "surrendered"},
        {"sectors": [trip.sectors[0] | {"ship_value": math.nan}, *trip.sectors[1:]]},
    ):
        with pytest.raises(ValueError):
            scorecard([rows[0] | forgery, *rows[1:]], numbers)
    with pytest.raises(ValueError, match="missing"):
        scorecard(rows[1:], numbers)


def _kestrel_start(raw):
    raw["player"]["crew"].append(crew(2, 0, 1))
    raw["input"]["crew_boxes"].append({"ship": 0, "id": 2})
    raw["crew_screen"]["counted"] = len(raw["player"]["crew"])
    return raw


class VoyageGame(Game):
    def reset(self, seed):
        self.seed = seed
        self.raw = _kestrel_start(situated(rng=f"{(seed * 0x9E3779B97F4A7C15 + 2) % (1 << 64):016x}"))
        self.events, self.n = [], 0
        return copy.deepcopy(self.raw)

    def final(self):
        self.events.append(["final", self.raw["sim_frames"], 0, 0, None, 0, 30, 8, 2, 16])

    def current(self):
        return copy.deepcopy(self.raw)

    def do(self, action, _shown, _readings):
        self.n += 1
        self.raw["player"]["scrap"] += 2
        if self.n == 1:
            self.raw["enemy"] = state(3)["enemy"]
            if self.seed in (40, 10_001):
                del self.raw["enemy"]["evasion"]  # Training must fault; scoring must never ask for this.

        if self.n == 2:
            self.raw.pop("enemy")
        if self.n == 3:
            self.raw.update(gameover=True, victory=False)
        if action["type"].startswith("advance"):
            self.frames += 1
            self.raw["sim_time"] += 1 / 60


def test_zero_frame_map_toggles_keep_ship_value_and_reward_exact():
    class ChartGame(VoyageGame):
        def do(self, action, _shown, _readings):
            if action["type"] == "close_windows":
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False)
            else:
                on_map(self.raw, choosing=action["type"] == "open_sector_map", next_sector=True)

    spec = FullGameSpec(1, expose_hidden=False).to_dict()
    backend = _worker.real_backend(spec | {"prices": price_table(synthetic_bundle())}, ChartGame())
    try:
        frame = backend.start()
        initial = frame["info"]["ship_value"]
        for act in ("open_map", "open_sector_map", "close_windows"):
            offer = next(o for o in frame["offers"] if o["type"] == act)
            frame = backend.step(offer)
            assert frame["info"]["accepted"] and frame["sim_frames"] == 0
            assert frame["info"]["macro_commit"] is (act == "open_map")
            assert frame["info"]["strategic_commit"] is False
            assert frame["info"]["ship_value"] == initial and frame["reward"] == 0.0
    finally:
        backend.close()


def game_factory(spec):
    return _worker.real_backend(spec, VoyageGame())


def synthetic_bundle(*, doors=False, oxygen=False, medbay=False, shields=False):
    tables = objects()
    obs = visible.mask(situated())
    for ns, items in (
        ("player_ships", [obs["player"]["name"]]),
        ("enemy_ships", ["Box"]),
        ("items", ["fuel", "missiles", "drones"]),
        ("crew", ["human"]),
    ):
        tables[ns].update({k: {"cost": 45} for k in items})
    tables["systems"].update({k: {"cost": 100, "startPower": 2} for k in ("system0", "system3")})
    if oxygen:
        tables["systems"].update({k: {"cost": 100, "startPower": 2} for k in ("pilot", "oxygen")})
    if medbay:
        tables["systems"]["medbay"] = {"cost": 100, "startPower": 2}
    if doors:
        tables["systems"]["doors"] = {"cost": 0, "startPower": 2}  # Keep the same 985-scrap starting value.
    if shields:
        tables["systems"]["shields"] = {
            "cost": 100,
            "startPower": 2,
            "upgrade_cost_to_level": {"3": 20, "4": 30},
        }
    # Synthetic ship has a 30-scrap wallet, 3 crew and 2 systems. Give its three items a total cost of 238.
    for ns, key, cost in (
        ("weapons", "LASER_BURST_2", 200),
        ("weapons", "MISSILES_1", 20),
        ("augments", "SCRAP_COLLECTOR", 18),
    ):
        tables[ns][key] = {"cost": cost}
    tables["sectors"]["sectors"].update({s["type"]: {} for s in (obs["map"]["sectors"] or ()) if s["type"]})
    return priors.build_from_objects(tables, sounds=priors.sound_labels(), capacity=256)


def launch_test_episode(monkeypatch, bundle, seed, *, train, **options):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    return bridge.BridgeEpisode(
        FullGameSpec(seed, expose_hidden=train, **options),
        bundle,
        python_cmd=bridge.local_command(),
        backend="test_fullgame:game_factory",
    )


@pytest.mark.parametrize(("hostile", "destroyed"), [(True, False), (False, False), (False, True)])
def test_stow_guard_filters_only_mount_to_cargo_including_reverse_swaps(hostile, destroyed):
    assert _worker.CARGO == candidates.CARGO
    raw = situated()
    raw["enemy"] = state(3)["enemy"] | {"hostile": hostile, "destroyed": destroyed}
    boxes = raw["equipment"]["boxes"]
    boxes[9].update(id=91, drawn=True, holds="weapon", name="MISSILES_1")
    boxes[3].update(holds="drone", name="test_drone")
    obs = visible.mask(raw)
    offers = candidates.candidates(obs)
    # Mount 0 occupied, 1 and 2 empty. Cargo 7 and overflow 91 occupied, 8 empty.
    blocked = [
        {"type": "equip", "source": source, "target": target}
        for source, target in ((0, 7), (0, 8), (0, 91), (7, 0), (91, 0))
    ]
    assert all(offer in offers for offer in blocked)
    assert {"type": "equip", "source": 3, "target": 8} in offers
    assert _worker.stow_guard(obs, offers) == [offer for offer in offers if offer not in blocked]
    raw.pop("enemy")
    alone = visible.mask(raw)
    assert alone["enemy"] is None
    vanilla = candidates.candidates(alone)
    assert all(offer in vanilla for offer in blocked)
    assert _worker.stow_guard(alone, vanilla) == vanilla


@pytest.mark.parametrize(("train", "guard"), [(True, True), (False, True), (False, False)])
def test_stow_guard_worker_pick_and_record(monkeypatch, tmp_path, train, guard):
    path = tmp_path / "1.jsonl.gz"
    with launch_test_episode(
        monkeypatch, synthetic_bundle(), 1, train=train, stow_guard=guard, record_path=str(path)
    ) as episode:
        episode.reset()
        assert episode._obs["enemy"] is None
        assert episode._last_offers == tuple(candidates.candidates(episode._obs))
        episode.step(0)
        assert episode._obs["enemy"] is not None
        vanilla = candidates.candidates(episode._obs)
        keep = {"type": "equip", "source": 7, "target": 1}
        pick = episode._last_offers.index(keep)
        assert pick == vanilla.index(keep) - (3 if guard else 0)
        episode.step(pick)
        assert episode._last_offers == tuple(candidates.candidates(episode._obs))
        episode.step(0)
    row = next(row for row in kinds.rows(path) if row.get("n") == 1)
    assert row["actions"] == [keep]


def test_worker_bridge_targets_integration(monkeypatch):
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=27)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    settings = ppo.Settings(gamma=1, micro_chunk=64, entropy_pk_detached=True, separate_va_clip=True, epochs=1)
    timers = dict.fromkeys(STAGES, 0.0)
    waves = []
    episode = launch_test_episode(monkeypatch, bundle, 1, train=True)

    def update(batch):
        assert len(batch.picks) == 3 and batch.completed == 1
        assert batch.rewards.tolist() == pytest.approx([0.001, 0.001, -0.002])
        seen = batch.seen.materialize()
        hidden = batch.hidden.materialize()
        assert hidden.values[:, 0].tolist() == [0, 1, 0]
        scores, a, b = net(seen, hidden)
        changed = replace(hidden, values=hidden.values + 42)
        scores2, a2, b2 = net(seen, changed)
        assert torch.equal(scores, scores2) and torch.equal(a, a2) and not torch.equal(b, b2)
        assert np.isfinite(batch.target_a.numpy()).all()
        check2.update_paired(net, ppo.optimizers(net, 1e-4), batch, settings, torch.Generator())

    rows = collect_update(
        net,
        [episode],
        torch.Generator(),
        decisions=1,
        episode_limit=1,
        timers=timers,
        on_wave=lambda n, r: waves.append((n, len(r))),
        update=update,
    )
    assert waves == [(1, 0), (1, 0), (1, 1)] and rows[0]["outcome"] == "defeat"
    assert all(t > 0 for t in timers.values())
    with launch_test_episode(monkeypatch, bundle, 2, train=False) as ep:
        frame, _ = ep.reset()
        assert frame.hidden is None and price_table(bundle)["weapon"]["LASER_BURST_2"]["cost"] == 200
        for forged in (-0.0, math.nan, math.inf, 1.0, False):
            msg = {"reward": forged, "obs": ep._obs, "type": "step", "info": {"ship_value": 985, "accepted": False}}
            with pytest.raises(ValueError):
                ep._fullgame_reply(msg, "reset")


def batch_collector(n):
    return Collector(
        SimpleNamespace(schema=None, readout="ship", two_stage=True),
        None,
        train=True,
        temperature=1.0,
        timers={},
        frames=[None] * n,
    )


def test_separate_cohort_standardization_before_float32_rounding():
    collector = batch_collector(6)
    for i, offset in enumerate((-1, 0, 1)):
        # Three interleaved episodes, one decision per group in each. The terminal
        # macro has raw gain 10 +/- 2; combat has raw gain 1e8 +/- 1 (lost in float32).
        collector.traces[i] = Trajectory(
            rows=[i, i + 3],
            rewards=[0, 10],
            frames=[0, 0],
            combat=[True, False],
            macro_commit=[False, True],
            a=[0, 0],
            b=[10 - 1e8 - offset, -2 * offset],
        )
    batch = collector.batch()
    assert batch.advantage.dtype == torch.float32
    for group in batch.advantage.chunk(2):
        assert group.tolist() == pytest.approx([-math.sqrt(1.5), 0, math.sqrt(1.5)])
        assert group.mean().item() == 0 and group.std(correction=0).item() == pytest.approx(1)
    assert batch.target_a.tolist() == batch.target_b.tolist() == [10] * 6
    assert batch.diagnostics == pytest.approx(
        {
            "combat_decisions": 3,
            "macro_decisions": 3,
            "macro_commits": 3,
            "raw_combat_adv_std": math.sqrt(2 / 3),
            "raw_macro_adv_std": 2 * math.sqrt(2 / 3),
        }
    )


@pytest.mark.parametrize("sizes", [(0, 1), (1, 0), (1, 2), (2, 2)])
def test_degenerate_groups_are_zero(sizes):
    collector = batch_collector(sum(sizes))
    for i in range(sum(sizes)):
        fighting = i < sizes[0]
        collector.traces[i] = Trajectory(
            rows=[i],
            rewards=[1],
            frames=[0],
            combat=[fighting],
            macro_commit=[False],
            a=[0],
            b=[0 if fighting else i * 1e-9],
        )
    batch = collector.batch()
    assert batch.advantage.tolist() == [0] * sum(sizes)
    assert batch.diagnostics["raw_combat_adv_std"] == 0
    assert 0 <= batch.diagnostics["raw_macro_adv_std"] <= 1e-8


def test_collected_targets_keep_a_and_b_separate():
    collector = batch_collector(3)
    trace = Trajectory(
        rows=[0, 1, 2],
        rewards=[0, 0.5, 1],
        frames=[0, 1, 0],
        combat=[False, True, False],
        macro_commit=[True, False, True],
        a=[2, 3, 4],
        b=[-1, -2, -3],
    )
    collector.traces[0] = trace
    collector.results = [{"win": True}]
    before = collector.batch()
    assert before.target_b.tolist() == pytest.approx([0.5 - 3 + 0.95 * 4, 0.5 - 3 + 0.95 * 4, 1])
    assert before.advantage.tolist() == [-1, 0, 1]
    assert before.target_a.tolist() == pytest.approx([0.5 + 4 + 0.95 * (1 - 4), 0.5 + 4 + 0.95 * (1 - 4), 1])
    trace.b = [5, 7, 11]
    after = collector.batch()
    assert torch.equal(before.target_a, after.target_a)
    assert not torch.equal(before.advantage, after.advantage)
    assert not torch.equal(before.target_b, after.target_b)


def test_zero_actor_baseline_keeps_both_value_targets_and_both_clocks():
    collector = batch_collector(6)
    trace = Trajectory(
        rows=list(range(6)),
        rewards=[1, 2, 3, 4, 5, 6],
        frames=[0, 1, 0, 0, 1, 0],
        combat=[False, True, True, False, True, False],
        macro_commit=[True, False, False, False, False, True],
        a=[2, -5, 9, 1, 0, 4],
        b=[4, 7, 1, -3, 9, 3],
    )
    collector.traces[0] = trace
    default = collector.batch()
    zero = collector.batch(zero_actor_baseline=True)
    assert torch.equal(default.advantage, collector.batch(zero_actor_baseline=False).advantage)
    assert not torch.equal(default.advantage, zero.advantage)
    for key in ("rewards", "target_a", "target_b"):
        assert torch.equal(getattr(default, key), getattr(zero, key))
    # Macro folds the intervening combat rewards. Combat decays only where frames passed.
    for phase, rows, raw in (
        ("macro", [0, 3, 5], [1 + 2 + 3 + 0.95 * 15, 15, 6]),
        ("combat", [1, 2, 4], [2 + 0.95 * (12 + 0.95 * 6), 12 + 0.95 * 6, 5 + 0.95 * 6]),
    ):
        std = np.std(raw)
        assert zero.diagnostics[f"raw_{phase}_adv_std"] == pytest.approx(std)
        assert zero.advantage[rows].tolist() == pytest.approx((np.array(raw) - np.mean(raw)) / std)
    trace.a, trace.b = trace.b, trace.a
    swapped = collector.batch(zero_actor_baseline=True)
    assert torch.equal(swapped.advantage, zero.advantage)
    assert torch.equal(swapped.target_a, zero.target_b) and torch.equal(swapped.target_b, zero.target_a)
    assert not torch.equal(zero.target_a, zero.target_b)


def test_fixed_actor_baseline_includes_last_pick_but_not_terminal_bootstrap():
    collector = batch_collector(6)
    trace = Trajectory(
        rows=list(range(6)),
        rewards=[v / 2000 for v in (0, 0, 0, -1, -2, 3)],
        frames=[0, 1, 0, 0, 1, 0],
        combat=[False, True, True, False, True, False],
        macro_commit=[True, False, False, False, False, True],
        a=[2, -5, 9, 1, 0, 4],
        b=[4, 7, 1, -3, 9, 3],
    )
    collector.traces[0] = trace
    learned = collector.batch()
    zero = collector.batch(zero_actor_baseline=True)
    fixed = collector.batch(actor_baseline_scrap=195)
    for field in ("rewards", "target_a", "target_b"):
        assert torch.equal(getattr(learned, field), getattr(fixed, field))
    # In scrap units the constant shifts each suffix by 195, decayed on its own clock.
    end = 3 - 195
    folded = -1 - 2 + end
    for phase, rows, raw in (
        ("macro", [0, 3, 5], [0.95 * folded, folded, end]),
        ("combat", [1, 2, 4], [0.95 * (-3 + 0.95 * end), -3 + 0.95 * end, -2 + 0.95 * end]),
    ):
        assert fixed.diagnostics[f"raw_{phase}_adv_std"] == pytest.approx(np.std(raw) / 2000)
        assert fixed.advantage[rows].tolist() == pytest.approx((np.array(raw) - np.mean(raw)) / np.std(raw))
        assert fixed.advantage[rows[-1]] < 0 < zero.advantage[rows[-1]]
    trace.a, trace.b = trace.b, trace.a
    assert torch.equal(collector.batch(actor_baseline_scrap=195).advantage, fixed.advantage)
    for bad in (True, 0, -1, 194, 195.0):
        with pytest.raises(ValueError, match="actor baseline scrap"):
            collector.batch(actor_baseline_scrap=bad)
    with pytest.raises(ValueError, match="zero baseline"):
        collector.batch(zero_actor_baseline=True, actor_baseline_scrap=195)
    with pytest.raises(ValueError, match="requires training"):
        collect_update(None, [], None, decisions=1, episode_limit=1, timers={}, on_wave=None, actor_baseline_scrap=195)


@pytest.mark.parametrize("combat", [False, True])
@pytest.mark.parametrize("terminal", [False, True])
def test_elapsed_actor_split_preserves_raw_gain(combat, terminal):
    def first(frames):
        n = len(frames)
        rewards = [0.0] * (n - 1) + [12.0]
        if not terminal:
            frames = [*frames, 240]
            rewards.append(7.0)
        return two_chain(
            rewards,
            [195.0] * len(frames),
            [combat] * len(frames),
            frames,
            [not combat and t > 0 for t in frames],
            elapsed_actor=True,
        )[0][0]

    residual = 12 - 195 if terminal else 12 + 0.95**2 * (7 - 195)
    for t in (0, 1, 15, 120, 1200):
        assert first([t]) == pytest.approx(0.95 ** (t / 120) * residual)
    for split in ([1] * 120, [15] * 8, [0, 1, 15, 104]):
        assert first(split) == pytest.approx(first([120]))


def test_elapsed_actor_keeps_macro_folds_and_both_critic_targets():
    collector = batch_collector(6)
    tr = Trajectory(
        rows=list(range(6)),
        rewards=[v / 2000 for v in (1, 2, 3, 4, 5, 6)],
        frames=[0, 1, 120, 15, 0, 120],
        combat=[False, True, False, True, False, True],
        macro_commit=[True, False, True, False, False, False],
        a=[2, -5, 9, 1, 0, 4],
        b=[4, 7, 1, -3, 9, 3],
    )
    collector.traces[0] = tr
    fixed = collector.batch(actor_baseline_scrap=195)
    timed = collector.batch(actor_baseline_scrap=195, elapsed_actor=True)
    assert torch.equal(fixed.advantage, collector.batch(actor_baseline_scrap=195, elapsed_actor=False).advantage)
    assert not torch.equal(fixed.advantage, timed.advantage)
    for field in ("rewards", "target_a", "target_b"):
        assert torch.equal(getattr(fixed, field), getattr(timed, field))
    # In scrap units, terminal combat and the final macro each settle once.
    m4 = 5 + 6 - 195
    m2 = 0.95 * (3 + 4 + m4)
    m0 = 1 + 2 + 0.95 * m2
    c5 = 0.95 * (6 - 195)
    c3 = 0.95 ** (15 / 120) * (4 + 5 + c5)
    c1 = 0.95 ** (1 / 120) * (2 + 0.95 * (3 + c3))
    for phase, rows, raw in (("macro", [0, 2, 4], [m0, m2, m4]), ("combat", [1, 3, 5], [c1, c3, c5])):
        assert timed.diagnostics[f"raw_{phase}_adv_std"] == pytest.approx(np.std(raw) / 2000)
        assert timed.advantage[rows].tolist() == pytest.approx((np.array(raw) - np.mean(raw)) / np.std(raw))
    tr.a, tr.b = tr.b, tr.a
    assert torch.equal(collector.batch(actor_baseline_scrap=195, elapsed_actor=True).advantage, timed.advantage)
    for changes in ({}, {"zero_actor_baseline": True}):
        with pytest.raises(ValueError, match="elapsed actor"):
            collector.batch(elapsed_actor=True, **changes)
    with pytest.raises(ValueError, match="elapsed actor"):
        collector.batch(actor_baseline_scrap=195, elapsed_actor=1)


@pytest.fixture
def local_train(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))

    def local(spec, bundle, **kwargs):
        return bridge.BridgeEpisode(spec, bundle, backend="test_fullgame:game_factory", **kwargs)

    monkeypatch.setattr(fullgame_runner, "BridgeEpisode", local)
    return SimpleNamespace(
        mode="train",
        dry_run=False,
        checkpoint=None,
        stow_guard=True,
        directional_airlocks=None,
        room_links=None,
        route_distance=None,
        repair_crew=None,
        center_rooms=None,
        oxygen_response=None,
        split_critic=None,
        crew_survival=None,
        zero_actor_baseline=None,
        actor_baseline_scrap=None,
        elapsed_actor=None,
        clear_settlement=None,
        bout_settlement=None,
        survival_settlement=None,
        rate=1e-4,
        name="test-run",
        first=10_000_001,
        episodes=1,
        target_decisions=None,
        workers=1,
        wave_decisions=2,
        wave_episodes=1,
        temperature=1.0,
        generator=3,
        question=None,
        device="cpu",
        resume=False,
        recover_crash=False,
    )


def airlock_game_factory(spec):
    class AirlockGame(VoyageGame):
        def reset(self, seed):
            super().reset(seed)
            self.raw = _kestrel_start(with_doors(rng=self.raw["rng"]))
            return self.current()

    return _worker.real_backend(spec, AirlockGame())


def test_airlock_labels_in_training_eval_and_resume(local_train, tmp_path, monkeypatch):
    bundle = synthetic_bundle(doors=True)
    spec = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    net = model.Net(spec, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    weights = tmp_path / "weights.pt"
    torch.save({"model": model.checkpoint(net)}, weights)
    labels = []
    original = encode.encode_decision

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        labels.extend(spec.acts[i] for i in result.frame.acts if spec.acts[i].startswith("airlock"))
        return result

    def local(game, bundle, **kwargs):
        return bridge.BridgeEpisode(game, bundle, backend="test_fullgame:airlock_game_factory", **kwargs)

    monkeypatch.setattr(encode, "encode_decision", observe)
    monkeypatch.setattr(fullgame_runner, "BridgeEpisode", local)

    def launch(name, checkpoint, *, mode="eval", flag=None, resume=False):
        args = SimpleNamespace(
            **(
                vars(local_train)
                | {
                    "mode": mode,
                    "name": name,
                    "first": 1,
                    "dry_run": True,
                    "question": "airlock labels",
                    "checkpoint": checkpoint,
                    "directional_airlocks": flag,
                    "resume": resume,
                }
            )
        )
        state = tmp_path / name
        state.mkdir(exist_ok=True)
        labels.clear()
        fullgame_runner._launch(args, tmp_path / "runs", state, "clean", bundle, bridge.local_command())
        return json.loads((state / "report.json").read_text())["config"]["directional_airlocks"]

    assert launch("legacy", weights) is False and set(labels) == {"airlock"}
    assert launch("before", weights, flag=True) is True and set(labels) == {"airlock_close"}
    assert launch("learn", weights, mode="train", flag=True) is True and set(labels) == {"airlock_close"}
    for file in ("initial.pt", "checkpoint.pt"):
        path = tmp_path / "learn" / file
        assert torch.load(path, weights_only=True)["config"]["directional_airlocks"] is True
        assert launch(path.stem, path) is True and set(labels) == {"airlock_close"}
    assert launch("learn", weights, mode="train", resume=True) is True
    with pytest.raises(ValueError, match="directional airlocks"):
        launch("learn", weights, mode="train", flag=False, resume=True)
    with pytest.raises(ValueError, match="directional airlocks"):
        launch("mismatch", tmp_path / "learn/checkpoint.pt", flag=False)
    archive = tmp_path / "learn/checkpoint.pt"
    trained = torch.load(archive, weights_only=True)
    del trained["config"]["directional_airlocks"]
    torch.save(trained, archive)
    with pytest.raises(ValueError, match="resume conditions changed"):
        launch("learn", weights, mode="train", resume=True)
    with pytest.raises(ValueError, match="legacy run"):
        launch("switch", archive, flag=True)
    assert launch("old", archive) is False and set(labels) == {"airlock"}
    with pytest.raises(ValueError, match="legacy run"):
        fullgame_runner._directional_airlocks(True, {"config": {"mode": "eval"}, "decisions": 0})
    for invalid in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match="directional airlocks"):
            fullgame_runner._directional_airlocks(None, {"config": {"directional_airlocks": invalid}})


def test_room_links_use_visible_player_room_owners_only_and_train_on_picker_side():
    torch.manual_seed(1729)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    builder = layout.Builder(schema)
    target = builder.record("player_room")
    ship = builder.record("player_ship")
    enemy = builder.record("enemy_room")
    system = builder.record("system", [None], owner=target)
    crew = builder.record("crew", owner=target)
    destination = builder.record("destination", owner=target)
    builder.record("crew", owner=enemy)
    builder.record("system", owner=ship)
    builder.record("destination")
    builder.record("enemy_system", owner=target)
    builder.candidate("move", crew, target)
    builder.candidate("advance_short")
    builder.hide([1] * schema.hidden)
    short = builder.frame()
    extra = builder.record("crew", owner=target)
    frames = [short, builder.frame()]
    seen, hidden = model.see(frames, schema), model.hide(frames, schema)
    seen.values[:, system, 0] = float("nan")  # unknown
    seen.kinds[0, extra], seen.owners[0, extra] = schema.kind("crew"), target  # padding
    baseline = net(seen, hidden)
    rng = torch.random.get_rng_state()
    net.add_room_links()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(baseline, net(seen, hidden), strict=True))
    links = set(net.room_links.parameters())
    assert len(links) == 3 and links <= set(net.param_groups().backbone)
    optim = ppo.optimizers(net, 1e-4)
    assert links <= set(optim.picker.param_groups[0]["params"]) and links.isdisjoint(net.grader())
    net.grade(seen, hidden).sum().backward()
    assert all(p.grad is None for p in links)
    net.scores(seen)[:, 0].sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.count_nonzero() for p in links)
    optim.picker.step()
    assert all(p.count_nonzero() and p in optim.picker.state for p in links)
    assert torch.equal(net(seen, hidden)[0], net(seen, replace(hidden, values=-hidden.values))[0])
    with torch.no_grad():
        own = torch.arange(seen.kinds.numel() * net.width).reshape(*seen.kinds.shape, net.width).float()
        for scale, name in enumerate(("system", "crew", "destination"), 1):
            net.room_links[name].copy_(scale * torch.eye(net.width))
        expected = torch.zeros_like(own)
        expected[:, target] = own[:, system] + 2 * own[:, crew] + 3 * own[:, destination]
        expected[1, target] += 2 * own[1, extra]
        assert torch.equal(net._link_rooms(seen, own, torch.zeros_like(own)), expected)
        assert torch.allclose(net.scores(seen)[0], net.scores(model.see([short], schema))[0], atol=1e-5)


def route_map():
    raw = on_map(situated())
    # Directed links with sparse handles. From 0 the distances after jumping are 1, 2, 3 and unknown.
    links = {0: [5, 3, 8, 9], 3: [5], 8: [0], 5: [11], 9: [], 11: [9]}
    template = raw["map"]["locations"][0]
    raw["map"]["locations"] = [dict(template, id=i, links=targets, exit=i == 11) for i, targets in links.items()]
    raw["map"]["sector"] = 6
    return raw


def test_jump_progress_only_uses_links_on_the_current_visible_beacon_page():
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    obs = visible.mask(route_map())
    offers = list(candidates.candidates(obs))
    assert [o.get("beacon") for o in offers] == [5, 3, 8, 9, None]

    def progress(chart):
        frame = encode.encode_decision(obs | {"map": chart}, offers, bundle, schema=schema).frame
        return model.see([frame], schema).jump_progress[0].tolist()

    world = obs["map"]
    assert progress(world) == [1, 0, -1, 0, 0]
    for changes in (
        {"sector": 7},
        {"sector": None},
        {"here": 11},
        {"here": None},
        {"open": False},
        {"choosing_sector": True},
        {"choosing_sector": None},
    ):
        assert progress(world | changes) == [0] * 5
    for handle, changes in ((11, {"exit": None}), (5, {"links": None}), (5, {"links": [777]})):
        locations = [b | changes if b["id"] == handle else b for b in world["locations"]]
        assert progress(world | {"locations": locations}) == [0] * 5


def test_route_distance_changes_only_relative_jump_odds_and_learns_through_ppo():
    torch.manual_seed(1729)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="room links"):
        net.add_route_distance()
    net.add_room_links()
    obs = visible.mask(route_map())
    opened = encode.encode_decision(obs, candidates.candidates(obs), bundle, schema=schema)
    raw = situated()
    raw["map"]["sector"] = obs["map"]["sector"]
    closed = encode.encode_decision(
        visible.mask(raw),
        [{"type": "advance_short"}, {"type": "advance_event"}],
        bundle,
        schema=schema,
        history=opened.history,
    )
    frames = [opened.frame, closed.frame]
    seen = model.see(frames, schema)
    original = net.scores(seen).detach()
    rng = torch.random.get_rng_state()
    net.add_route_distance()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert set(net.route_distance.parameters()) <= set(net.param_groups().policy_head)
    logs = net.scores(seen).detach()
    assert torch.equal(logs[1], original[1]) and logs[0, 4] == original[0, 4]
    odds = logs[0, :4] - original[0, :4]
    torch.testing.assert_close((odds - odds[1]).exp(), torch.tensor([4.0, 1.0, 0.25, 1.0]))
    torch.testing.assert_close(logs[0, :4].exp().sum(), original[0, :4].exp().sum())

    packed = tuple(layout.pack_frame(replace(f, hidden=np.ones(schema.hidden))) for f in frames)
    batch = SimpleNamespace(
        seen=model.PackedSeen(packed, schema),
        hidden=model.PackedHidden(packed, schema),
        picks=torch.tensor([0, 0]),
        logs=logs[:, 0],
        rewards=torch.zeros(2),
    )
    values = net.policy_and_values(batch.seen.materialize(), batch.hidden.materialize())
    assert torch.equal(values.log_p, logs)
    values.graded.sum().backward()
    assert all(p.grad is None for p in net.route_distance.parameters())
    bias = net.route_distance.bias.item()
    settings = ppo.Settings(epochs=1, batches=1, separate_va_clip=True, entropy_pk_detached=True)
    ppo.update_targets(
        net,
        ppo.optimizers(net, 1e-4),
        batch,
        settings,
        torch.Generator(),
        torch.tensor([-1.0, 1.0]),
        torch.zeros(2),
        torch.zeros(2),
    )
    assert net.route_distance.bias.item() < bias and net.route_distance.weight.count_nonzero()
    restored = model.restore(model.checkpoint(net), schema, priors=bundle)
    assert torch.equal(restored.scores(seen), net.scores(seen))


@pytest.mark.parametrize(
    ("routed", "repair", "version"),
    [(False, None, 4), (True, None, 5), (True, True, 6), (True, True, 7), (True, True, 8)],
)
def test_room_links_train_resume_and_evaluate_without_converting_run_checkpoints(
    local_train, tmp_path, routed, repair, version
):
    torch.manual_seed(1729)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    bare = tmp_path / "bare.pt"
    torch.save({"model": model.checkpoint(net), "provenance": {}}, bare)

    center = True if version >= 7 else None
    oxygen = True if version == 8 else None

    def launch(
        name, source, *, mode="train", flag=None, route=None, crew=None, centered=None, response=None, resume=False
    ):
        args = copy.copy(local_train)
        args.name, args.mode, args.checkpoint, args.room_links = name, mode, source, flag
        args.route_distance = route
        args.repair_crew = crew
        args.center_rooms = centered
        args.oxygen_response = response
        args.first, args.dry_run, args.question = 1, True, "room links"
        args.resume, args.episodes = resume, 2 if resume else 1
        state = tmp_path / name
        state.mkdir(exist_ok=True)
        fullgame_runner._launch(args, tmp_path / "runs", state, "clean", bundle, bridge.local_command())
        return torch.load(state / "checkpoint.pt", weights_only=True)

    legacy = launch("legacy", bare)
    assert "room_links" not in legacy["config"] and legacy["model"]["version"] == 3
    with pytest.raises(ValueError, match="bare initial"):
        launch("convert", tmp_path / "legacy/checkpoint.pt", flag=True)
    with pytest.raises(ValueError, match="bare initial"):
        launch("legacy", bare, flag=True, resume=True)
    trained = launch("linked", bare, flag=True, route=routed, crew=repair, centered=center, response=oxygen)
    initial = torch.load(tmp_path / "linked/initial.pt", weights_only=True)
    restored = model.restore(initial["model"], schema, priors=bundle)
    assert all(torch.equal(x, restored.state_dict()[k]) for k, x in net.state_dict().items())
    assert all(p.count_nonzero() == 0 for p in restored.room_links.parameters())
    assert any(
        p.count_nonzero() for p in model.restore(trained["model"], schema, priors=bundle).room_links.parameters()
    )
    with pytest.raises(ValueError, match="cannot disable"):
        launch("linked", bare, flag=False, resume=True)
    with pytest.raises(ValueError):
        launch("linked", bare, route=not routed, resume=True)
    with pytest.raises(ValueError):
        launch("linked", bare, crew=not repair, resume=True)
    with pytest.raises(ValueError, match="center rooms"):
        launch("linked", bare, centered=not center, resume=True)
    with pytest.raises(ValueError, match="oxygen response"):
        launch("linked", bare, response=not oxygen, resume=True)
    resumed = launch("linked", bare, resume=True)
    assert resumed["completed"] == 2
    path = tmp_path / "linked/checkpoint.pt"
    for source in (path, path.with_name("initial.pt")):
        result = launch(source.stem, source, mode="eval")
        assert result["config"]["room_links"] is result["model"]["room_links"] is True
        assert result["model"]["version"] == version
        assert result["config"].get("oxygen_response") is result["model"].get("oxygen_response") is oxygen
        assert result["config"].get("center_rooms") is result["model"].get("center_rooms") is center
        assert result["config"].get("repair_crew") is result["model"].get("repair_crew") is repair
        assert (
            result["config"].get("route_distance")
            is result["model"].get("route_distance")
            is (True if routed else None)
        )
        reference = torch.load(source, weights_only=True)["model"]
        torch.testing.assert_close(result["model"]["state_dict"], reference["state_dict"], rtol=0, atol=0)
    with pytest.raises(ValueError):
        launch("mismatched-flag", path, mode="eval", route=not routed)
    with pytest.raises(ValueError):
        launch("mismatched-crew", path, mode="eval", crew=not repair)
    with pytest.raises(ValueError, match="center rooms"):
        launch("mismatched-center", path, mode="eval", centered=not center)
    with pytest.raises(ValueError, match="oxygen response"):
        launch("mismatched-oxygen", path, mode="eval", response=not oxygen)
    for bad in (
        {"room_links": 1},
        {"room_links": False},
        {"version": 3},
        {"route_distance": 1},
        {"route_distance": False},
        {"repair_crew": 1},
        {"repair_crew": False},
        {"center_rooms": 1},
        {"center_rooms": False},
        {"oxygen_response": 1},
        {"oxygen_response": False},
    ):
        with pytest.raises(ValueError, match="schema mismatch"):
            model.restore(trained["model"] | bad, schema, priors=bundle)
    with pytest.raises(RuntimeError, match="Missing key"):
        model.restore(trained["model"] | {"state_dict": net.state_dict()}, schema, priors=bundle)
    feature = {4: "room_links", 5: "route_distance", 6: "repair_crew", 7: "center_rooms", 8: "oxygen_response"}[version]
    if repair:
        # Even a correctly hashed initial archive must agree with the saved run conditions.
        start = path.with_name("initial.pt")
        del initial["config"][feature]
        torch.save(initial, start)
        resumed["initial_sha256"] = fullgame_runner.file_hash(start)
        torch.save(resumed, path)
        with pytest.raises(ValueError, match="resume conditions changed: " + feature.replace("_", " ")):
            launch("linked", bare, resume=True)
    del resumed["config"][feature]
    torch.save(resumed, path)
    with pytest.raises(ValueError, match="differ between"):
        launch("linked", bare, resume=True)
    with pytest.raises(ValueError, match="differ between"):
        launch("mismatch", path, mode="eval")


@pytest.mark.parametrize(
    ("version", "zero", "scrap", "elapsed", "clear"),
    [
        (3, None, None, None, None),
        (7, None, None, None, None),
        (8, None, None, None, None),
        (8, True, None, None, None),
        (8, None, 195, None, None),
        (8, None, 195, True, None),
        (8, None, None, None, True),
    ],
)
def test_budget_resume_matches_uninterrupted_training(local_train, tmp_path, version, zero, scrap, elapsed, clear):
    bundle = synthetic_bundle()
    runs, state = tmp_path / "runs", tmp_path / "state"
    state.mkdir()
    archive, initial = state / "checkpoint.pt", state / "initial.pt"
    train = vars(local_train) | {
        "workers": 2,
        "episodes": 3,
        "target_decisions": 5,
        "zero_actor_baseline": zero,
        "actor_baseline_scrap": scrap,
        "elapsed_actor": elapsed,
        "clear_settlement": clear,
    }
    if version >= 7:
        train.update(room_links=True, route_distance=True, repair_crew=True, center_rooms=True)
    if version == 8:
        train.update(oxygen_response=True)

    def launch(**changes):
        args = SimpleNamespace(**(train | changes))
        fullgame_runner._launch(args, runs, state, "clean", bundle, bridge.local_command())
        return json.loads((state / "report.json").read_text())

    def events(kind):
        rows = map(json.loads, (state / "events.jsonl").read_text().splitlines())
        return [row for row in rows if row["event"] == kind]

    report = launch()
    assert report["status"] == "complete"
    assert report["completed_episodes"] == report["scorecard"]["total_runs"] == 2
    assert report["decisions"] == 6
    assert report["config"]["settings"]["entropy_weight"] == 0.01
    assert len(events("claimed")) == 1
    sha = fullgame_runner.file_hash(initial)
    assert sha == report["initial_sha256"] == events("launch")[0]["initial_sha256"]
    start = torch.load(initial, weights_only=True)
    assert start["attempt"] == start["decisions"] == 0
    trained = torch.load(archive, weights_only=True)
    assert start["config"] == trained["config"] == report["config"]
    assert report["config"].get("actor_baseline_scrap") == scrap
    assert ("elapsed_actor" in report["config"]) == bool(elapsed)
    assert report["config"].get("elapsed_actor") is elapsed
    assert ("clear_settlement" in report["config"]) == bool(clear)
    assert report["config"].get("clear_settlement") is clear
    if zero:
        assert report["config"]["zero_actor_baseline"] is True
    else:
        assert "zero_actor_baseline" not in report["config"]
    assert any(
        not torch.equal(w, trained["model"]["state_dict"][key]) for key, w in start["model"]["state_dict"].items()
    )
    assert launch(resume=True) == report
    if scrap:
        assert launch(resume=True, elapsed_actor=None) == report
        with pytest.raises(ValueError, match="resume conditions changed"):
            launch(resume=True, elapsed_actor=not elapsed)
    for changes in (
        {"target_decisions": 4},
        {"target_decisions": None},
        {"episodes": 2},
        {"workers": 1},
        {"generator": 4},
        {"rate": 2e-4},
        {
            "zero_actor_baseline": not zero,
            "actor_baseline_scrap": None,
            "elapsed_actor": None,
            "clear_settlement": None,
        },
        {
            "zero_actor_baseline": False if scrap else None,
            "actor_baseline_scrap": None if scrap else 195,
            "elapsed_actor": None,
            "clear_settlement": None,
        },
        {
            "zero_actor_baseline": None,
            "actor_baseline_scrap": None,
            "elapsed_actor": None,
            "clear_settlement": not clear,
        },
    ):
        with pytest.raises(ValueError, match="resume conditions changed"):
            launch(resume=True, **changes)
    with pytest.raises(ValueError, match="must be learning"):
        launch(resume=True, episodes=1_000_000_000)
    assert fullgame_runner.file_hash(archive) == report["checkpoint_sha256"]
    for damage in ({"decisions": 7}, {"decisions": 6.0}):
        torch.save(trained | damage, archive)
        with pytest.raises(ValueError, match="checkpoint counters"):
            launch(resume=True, target_decisions=11)
    torch.save({k: v for k, v in trained.items() if k != "picker"}, archive)
    with pytest.raises(ValueError, match="optimizer"):
        launch(resume=True)
    torch.save(trained, archive)
    assert not events("extend")

    train.update(episodes=5, target_decisions=11)
    report = launch(
        resume=True,
        zero_actor_baseline=None,
        actor_baseline_scrap=None,
        elapsed_actor=None,
        clear_settlement=None,
    )
    assert report["decisions"] == 12 and report["scorecard"]["total_runs"] == 4
    assert fullgame_runner.file_hash(initial) == sha == report["initial_sha256"]
    (extension,) = events("extend")
    assert extension["old"] == {"episodes": 3, "target_decisions": 5}
    assert extension["new"] == {"episodes": 5, "target_decisions": 11}
    assert [n for row in events("claimed") for n in row["seeds"]] == list(
        range(local_train.first, local_train.first + 4)
    )
    assert len(events("ppo")) == 2
    for row in events("ppo"):
        assert row["combat_decisions"] + row["macro_decisions"] == row["decisions"] == 6
        assert 0 <= row["macro_commits"] <= row["macro_decisions"]
        assert row["raw_combat_adv_std"] >= 0 and row["raw_macro_adv_std"] >= 0
    resumed = torch.load(archive, weights_only=True)
    assert resumed["config"] == report["config"]
    assert resumed["model"]["version"] == version
    control = tmp_path / "control"
    control.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**train), tmp_path / "other", control, "clean", bundle, bridge.local_command()
    )
    direct = torch.load(control / "checkpoint.pt", weights_only=True)
    for key in ("shuffle", "draws"):
        assert torch.equal(resumed[key], direct[key])
    for key in ("picker", "grader"):
        torch.testing.assert_close(resumed[key]["state"], direct[key]["state"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["model"]["state_dict"], direct["model"]["state_dict"], rtol=0, atol=0)

    # Hit the episode cap in a short cohort, then grow it and verify the old short cohort again.
    train.update(target_decisions=18)
    assert launch(resume=True)["decisions"] == 15
    train.update(episodes=6)
    assert launch(resume=True)["decisions"] == 18
    assert launch(resume=True)["completed_episodes"] == 6
    assert fullgame_runner.file_hash(initial) == sha
    initial.write_bytes(b"changed")
    with pytest.raises(ValueError, match="initial checkpoint"):
        launch(resume=True)


@pytest.mark.parametrize(
    ("zero", "scrap", "elapsed", "clear"),
    [
        (None, None, None, None),
        (True, None, None, None),
        (None, 195, None, None),
        (None, 195, True, None),
        (None, None, None, True),
    ],
)
def test_extend_recovers_short_pending_cohort_under_old_cap(
    local_train, tmp_path, monkeypatch, zero, scrap, elapsed, clear
):
    bundle = synthetic_bundle()
    state, runs = tmp_path / "state", tmp_path / "runs"
    state.mkdir()
    local_train.workers = 2
    local_train.target_decisions = 2
    local_train.zero_actor_baseline = zero
    local_train.actor_baseline_scrap = scrap
    local_train.elapsed_actor = elapsed
    local_train.clear_settlement = clear

    def launch():
        fullgame_runner._launch(local_train, runs, state, "clean", bundle, bridge.local_command())

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(fullgame_runner, "collect_update", interrupted)
        with pytest.raises(KeyboardInterrupt):
            launch()
    local_train.recover_crash = True
    local_train.episodes = 2
    local_train.target_decisions = 5
    local_train.zero_actor_baseline = not zero
    local_train.actor_baseline_scrap = None
    local_train.elapsed_actor = None
    local_train.clear_settlement = None
    with pytest.raises(ValueError, match="resume conditions changed"):
        launch()
    assert (state / "pending.json").exists()
    local_train.zero_actor_baseline = None
    launch()
    report = json.loads((state / "report.json").read_text())
    assert report["config"].get("zero_actor_baseline") is zero
    assert report["config"].get("actor_baseline_scrap") == scrap
    assert report["config"].get("elapsed_actor") is elapsed
    assert report["config"].get("clear_settlement") is clear
    assert report["abandoned"][0]["seeds"] == [local_train.first]
    assert report["completed_episodes"] == 2 and report["decisions"] == 6
    assert "scorecard" not in report
    progress = torch.load(state / "checkpoint.pt", weights_only=True)
    assert progress["cohorts"][0]["seeds"] == [local_train.first + 1, local_train.first + 2]
    assert progress["next_seed"] == local_train.first + 3


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("zero_actor_baseline", True),
        ("actor_baseline_scrap", 195),
        ("elapsed_actor", True),
        ("clear_settlement", True),
    ],
)
def test_actor_baseline_belongs_only_to_the_training_run(local_train, tmp_path, monkeypatch, key, value):
    bundle = synthetic_bundle()
    settings = []
    batch = Collector.batch

    def observe(collector, **kwargs):
        settings.append(kwargs[key])
        return batch(collector, **kwargs)

    monkeypatch.setattr(Collector, "batch", observe)

    def launch(name, **changes):
        args = SimpleNamespace(**(vars(local_train) | {"name": name, "dry_run": True, "first": 1} | changes))
        state = tmp_path / name
        state.mkdir(exist_ok=True)
        fullgame_runner._launch(args, tmp_path / "runs", state, "clean", bundle, bridge.local_command())
        return torch.load(state / "checkpoint.pt", weights_only=True)

    options = {"actor_baseline_scrap": 195} if key == "elapsed_actor" else {}
    launch("fixed", **options, **{key: value})
    trained = launch("fixed", resume=True, episodes=2)
    archive = tmp_path / "fixed" / "checkpoint.pt"
    evaluation = launch("evaluate", mode="eval", checkpoint=archive, question="synthetic")
    assert key not in evaluation["config"]
    assert evaluation["model"]["version"] == trained["model"]["version"]
    torch.testing.assert_close(evaluation["model"]["state_dict"], trained["model"]["state_dict"], rtol=0, atol=0)
    assert key not in launch("fresh", checkpoint=archive)["config"]
    assert settings == [value, value, False if value is True else None]

    # Neither a malformed flag nor stripping the flag to mimic a legacy run can change the setting.
    for bad in (False, 1, None, 195.0):
        trained["config"][key] = bad
        torch.save(trained, archive)
        with pytest.raises(ValueError, match="resume conditions changed"):
            launch("fixed", resume=True, episodes=2)
    del trained["config"][key]
    torch.save(trained, archive)
    with pytest.raises(ValueError, match="resume conditions changed: " + key.replace("_", " ")):
        launch("fixed", resume=True, episodes=2)


def test_fault_status_halts_extension(local_train, tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    local_train.dry_run, local_train.first = True, 40
    bundle = synthetic_bundle()

    def launch():
        fullgame_runner._launch(local_train, tmp_path / "runs", state, "clean", bundle, bridge.local_command())

    with pytest.raises(bridge.BridgeFault, match="evasion"):
        launch()
    fault = json.loads((state / "fault.json").read_text())
    assert fault["status"] == "fault" and fault["faults"] == 1
    assert fault == json.loads((state / "report.json").read_text())
    local_train.episodes, local_train.recover_crash = 2, True
    with pytest.raises(ValueError, match="experiment halted"):
        launch()


def test_train_checkpoint_eval_resume_and_evidence(local_train, tmp_path):
    from learn import fullgame_runner as run

    bundle = synthetic_bundle()
    train = local_train
    train.stow_guard = False  # Legacy checkpoint. A fresh evaluation chooses its own candidate protocol.
    runs = tmp_path / "runs"
    state = tmp_path / "train"
    state.mkdir()
    run._launch(train, runs, state, "clean", bundle, bridge.local_command())
    report = json.loads((state / "report.json").read_text())
    assert report["scorecard"]["total_runs"] == 1 and report["dry_run"] is report["config"]["dry_run"] is False
    from env.scripts import runs as run_listing

    cohort = runs / "test-run-cohort-1"
    assert "stow_guard" not in report["config"]
    assert "stow_guard" not in json.loads((cohort / "manifest.json").read_text())["conditions"]
    recorded = json.loads((cohort / "manifest.json").read_text())["starts"][0]["machine"]
    assert recorded == report["config"]["machine"] and set(recorded) == {"name", "cpu"}
    listing = run_listing.describe(run_listing.read_run(cohort.name, list(cohort.glob("*.jsonl.gz")), cohort))
    assert f"  played on: {recorded['name']} ({recorded['cpu'] or 'processor not recorded'})" in listing
    train.resume = True
    run._launch(train, runs, state, "clean", bundle, bridge.local_command())

    # A dry run plays looking seeds from uncommitted code, states nothing and is never a counted run.
    dry = SimpleNamespace(
        **(vars(train) | {"dry_run": True, "first": 1, "name": "test-dry", "resume": False, "stow_guard": True})
    )
    smoke = tmp_path / "dry"
    smoke.mkdir()
    run._launch(dry, runs, smoke, "abc-dirty", bundle, bridge.local_command())
    report = json.loads((smoke / "report.json").read_text())
    assert report["scorecard"]["total_runs"] == 1 and report["dry_run"] is report["config"]["dry_run"] is True
    manifest = json.loads((runs / "test-dry-cohort-1" / "manifest.json").read_text())
    assert "stated" not in manifest and manifest["starts"][0]["git"] == "abc-dirty"
    assert manifest["conditions"]["expose_hidden"] is True
    assert report["config"]["stow_guard"] is manifest["conditions"]["stow_guard"] is True
    dry.resume = True
    run._launch(dry, runs, smoke, "abc-dirty", bundle, bridge.local_command())
    for args, folder, git in ((train, state, "clean"), (dry, smoke, "abc-dirty")):
        switched = SimpleNamespace(**(vars(args) | {"stow_guard": not args.stow_guard}))
        with pytest.raises(ValueError, match="resume conditions changed"):
            run._launch(switched, runs, folder, git, bundle, bridge.local_command())
        # The flag alone separates the two: neither state continues as the other kind of run.
        flipped = SimpleNamespace(**(vars(args) | {"dry_run": not args.dry_run}))
        with pytest.raises(ValueError, match="resume conditions changed"):
            run._launch(flipped, runs, folder, git, bundle, bridge.local_command())
    with pytest.raises(ValueError, match="resume conditions changed"):
        # Committing afterwards does not give the uncommitted start an identity.
        run._launch(dry, runs, smoke, "abc", bundle, bridge.local_command())
    for mode, first in (("train", 10_000_001), ("eval", 10_001), ("train", 1_000), ("eval", 0)):
        outside = SimpleNamespace(mode=mode, dry_run=True, name="outside", workers=2, episodes=2)
        with pytest.raises(ValueError, match="no remaining cohort"):
            run._intent(outside, 1, first, 0)
    for mode in ("train", "eval"):
        with pytest.raises(ValueError, match="no remaining cohort"):
            run._intent(SimpleNamespace(mode=mode, dry_run=False, name="outside", workers=1, episodes=1), 1, 1, 0)

    evaluation = SimpleNamespace(
        **(
            vars(train)
            | {
                "mode": "eval",
                "first": 10_001,
                "checkpoint": state / "checkpoint.pt",
                "temperature": 0.5,
                "question": "Synthetic scoring ceremony",
                "resume": False,
                "name": "test-eval",
                "stow_guard": True,
            }
        )
    )
    scoring = tmp_path / "eval"
    scoring.mkdir()
    run._launch(evaluation, runs, scoring, "clean", bundle, bridge.local_command())
    report = json.loads((scoring / "report.json").read_text())
    assert report["scorecard"]["outcomes"]["defeat"]["count"] == 1
    assert report["seconds"]["ppo_update"] == 0
    manifest = json.loads((runs / "test-eval-cohort-1" / "manifest.json").read_text())
    assert report["config"]["stow_guard"] is manifest["conditions"]["stow_guard"] is True
    assert manifest["stated"]["kind"] == "scoring" and "expose_hidden" not in manifest["conditions"]
    evaluation.resume = True
    with pytest.raises(ValueError, match="resume conditions changed"):
        extended = SimpleNamespace(**(vars(evaluation) | {"episodes": 2}))
        run._launch(extended, runs, scoring, "clean", bundle, bridge.local_command())
    baseline = SimpleNamespace(
        **(vars(evaluation) | {"checkpoint": state / "initial.pt", "name": "test-baseline", "resume": False})
    )
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    run._launch(baseline, runs, baseline_dir, "clean", bundle, bridge.local_command())
    assert json.loads((baseline_dir / "report.json").read_text())["config"]["checkpoint"] == run.file_hash(
        baseline.checkpoint
    )
    archive = scoring / "checkpoint.pt"
    original = torch.load(archive, weights_only=True)
    progress = original | {"abandoned": [{"attempt": 2, "seeds": [10002], "name": "test-eval-cohort-2"}]}
    torch.save(progress, archive)
    with pytest.raises(ValueError, match="scoring cannot abandon"):
        run._launch(evaluation, runs, scoring, "clean", bundle, bridge.local_command())
    torch.save(original, archive)
    summary = runs / "test-eval-cohort-1" / "summary.jsonl"
    summary.write_text(summary.read_text().replace('"defeat"', '"victory"'))
    with pytest.raises(ValueError, match="changed evidence"):
        run._launch(evaluation, runs, scoring, "clean", bundle, bridge.local_command())

    # A pending intent must not change a checkpoint whose existing evidence is damaged.
    intent = {"attempt": 2, "name": "test-run-cohort-2", "seeds": [train.first + 1]}
    (runs / intent["name"]).mkdir()
    (runs / intent["name"] / "manifest.json").write_text("{}")
    (state / "pending.json").write_text(json.dumps(intent))
    (runs / "test-run-cohort-1" / f"{train.first}.jsonl.gz").unlink()
    train.resume, train.recover_crash = False, True
    with pytest.raises(ValueError, match="missing or unexpected trajectory"):
        run._launch(train, runs, state, "clean", bundle, bridge.local_command())
    assert not torch.load(state / "checkpoint.pt", weights_only=True)["abandoned"]
    assert (state / "pending.json").is_file()

    archive = state / "checkpoint.pt"
    progress = torch.load(archive, weights_only=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    progress["model"] = model.checkpoint(model.Net(schema, width=16, layers=1, heads=2, priors=bundle))
    torch.save(progress, archive)
    with pytest.raises(ValueError, match="policy architecture"):
        run._launch(train, runs, state, "clean", bundle, bridge.local_command())


def test_faulted_start_is_not_recoverable(tmp_path):
    folder = tmp_path / "claimed-cohort-1"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}")
    intent = {"name": folder.name, "seeds": [10_000_001], "attempt": 1}
    with runner.open_record(folder / "10000001.jsonl.gz") as record:
        record.write(json.dumps({"summary": {"outcome": "env_failure", "seed": 10_000_001}}) + "\n")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    progress = {"attempt": 0, "completed": 0, "next_seed": 10_000_001, "abandoned": []}
    with pytest.raises(ValueError, match="recorded environment fault"):
        args = SimpleNamespace(name="claimed", mode="train", dry_run=False, workers=1, episodes=1, recover_crash=True)
        _recover(state_dir, tmp_path, intent, progress, args, "clean", "mac")
    assert progress["attempt"] == 0


def test_pause_cap_and_cumulative_scrap():
    prices, obs = kestrel()
    voyage = Voyage(prices)
    voyage.observe(obs)
    obs["player"]["scrap"] += 30
    obs["limits"]["requests"] = 0
    voyage.observe(obs)
    assert voyage.pause_hits == 1 and voyage.collected == 30
    voyage.choosing(obs, {"type": "sell"})
    obs["player"]["scrap"] += 25
    voyage.observe(obs)
    assert voyage.pause_hits == 1 and voyage.collected == 30
    voyage.observe_pause(100)
    voyage.observe_pause(0)
    assert voyage.pause_hits == 2


def test_present_malformed_enemy_faults_in_training(monkeypatch):
    with launch_test_episode(monkeypatch, synthetic_bundle(), 40, train=True) as ep:
        ep.reset()
        with pytest.raises(bridge.BridgeFault, match="evasion"):
            ep.step(0)


def test_closed_map_voyage_and_public_action_results():
    prices, obs = kestrel()
    voyage = Voyage(prices)
    world = obs["map"]
    closed = dict.fromkeys(("sector", "here", "locations", "sectors", "current_sector", "fleet")) | {"open": False}
    world.update(closed)
    obs["player"].update(rooms=None, boarders=None)
    obs["enemy"] = {"rooms": None, "crew": None, "hostile": True, "destroyed": False}
    voyage.observe(obs)
    assert voyage.sectors[0]["beacons_visited"] == 1
    # The first chart names the entrance. A refused jump leaves the ship there.
    world.update(open=True, sector=0, here=5, locations=[{"id": 5, "visited": True}, {"id": 7, "visited": False}])
    voyage.observe(obs)
    assert not combat_decision(obs, {"type": "close"})
    voyage.choosing(obs, {"type": "jump", "beacon": 7})
    voyage.observe(obs, accepted=False)
    assert voyage.beacons_visited == 1
    voyage.choosing(obs, {"type": "jump", "beacon": 7})
    world.update(closed)
    voyage.observe(obs)
    assert voyage.beacons_visited == 2
    world.update(open=True, sector=0, here=7, locations=[{"id": n, "visited": True} for n in (5, 6, 7)])
    voyage.observe(obs)
    assert voyage.beacons_visited == 3
    voyage.choosing(obs, {"type": "jump", "beacon": 5})
    world.update(closed)
    voyage.observe(obs)
    assert voyage.beacons_visited == 3
    voyage.choosing(obs, {"type": "next_sector", "sector": 3})
    voyage.observe(obs)
    assert voyage.sectors[-1]["sector"] == 2 and voyage.sectors[-1]["beacons_visited"] == 4
    world.update(open=True, sector=1, here=5, locations=[{"id": 5, "visited": True}])
    voyage.observe(obs)
    assert voyage.beacons_visited == 4
    world["sector"] = 2
    voyage.observe(obs)
    assert voyage.sectors[-1]["beacons_visited"] == 5
    world.update(closed)
    obs["shop"] = {"open": True}
    assert not combat_decision(obs, {"type": "move"})
    assert voyage.observe(obs) == 0


def test_synthetic_bundle_with_v24_closed_map(monkeypatch):
    obs = visible.mask(situated())
    obs["map"].update(sectors=None, locations=None, sector=None, current_sector=None, here=None, fleet=None, open=False)
    obs["player"].update(rooms=None, boarders=None)
    monkeypatch.setattr(visible, "mask", lambda _: obs)
    assert price_table(synthetic_bundle())["weapon"]["LASER_BURST_2"]["cost"] == 200


def write_cohort(tmp_path, args, attempt, seed):
    name = f"{args.name}-cohort-{attempt}"
    folder, _ = launcher.claim_run(
        tmp_path,
        name,
        [seed],
        git="clean",
        code="clean",
        machine="mac",
        **fullgame_runner._claim_options(tmp_path, name, [seed], args, "clean"),
    )
    prices, obs = kestrel()
    voyage = Voyage(prices)
    voyage.observe(obs)
    summary = {
        "seed": seed,
        "outcome": "defeat",
        "win": False,
        "faults": 0,
        "decisions": 1,
        "record_format": runner.FORMAT,
        "pause_hits": 0,
        "sectors": voyage.sectors,
        "bot": f"fullgame-{args.mode}",
        "manifest_sha256": launcher.manifest_digest(folder),
    }
    path = folder / f"{seed}.jsonl.gz"
    header = {"record": {"format": runner.FORMAT}}
    raw = VoyageGame().reset(seed)
    decision = {"raw": raw, "n": 0}
    path.with_suffix(".started").write_text(str(seed))

    def write_record(first=header, turn=decision, closing=summary, terminal=None):
        data = [
            json.dumps(first),
            json.dumps(turn) if isinstance(turn, dict) else turn,
            json.dumps({"terminal": raw | {"gameover": True} if terminal is None else terminal}),
            json.dumps({"summary": closing}),
        ]
        path.write_bytes(gzip.compress(("\n".join(data) + "\n").encode()))

    write_record()
    launcher.append_summary(folder, path)

    return folder, path, summary, write_record


def cohort_reference(folder, seed):
    return {
        "name": folder.name,
        "seeds": [seed],
        "manifest": launcher.manifest_digest(folder),
        "summary_sha256": fullgame_runner.file_hash(kinds.summary_file(folder)),
    }


@pytest.fixture
def cohort_files(tmp_path):
    seed = 10_000_001
    args = SimpleNamespace(
        mode="train", dry_run=False, name="training", first=seed, episodes=1, workers=1, stow_guard=True
    )
    folder, path, summary, write_record = write_cohort(tmp_path, args, 1, seed)

    def verify():
        # Recompute both digests, as if the forgery were already present when checkpointed.
        cohort = cohort_reference(folder, seed)
        progress = {
            "cohorts": [cohort],
            "abandoned": [],
            "attempt": 1,
            "decisions": 1,
            "completed": 1,
            "next_seed": seed + 1,
        }
        return fullgame_runner._verified_rows(tmp_path, progress, args, "clean", "mac")

    assert verify() == [summary]
    return folder, path, summary, write_record, verify


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("difficulty", 1),
        ("advanced", 1),
        ("fullgame", False),
        ("expose_hidden", False),
        ("bot", "other"),
        ("salt", False),
        ("limits", {}),
        ("training", "another"),
        ("seeds", "10000002"),
        ("workers", True),
    ],
)
def test_forged_manifest_with_matching_digests(cohort_files, key, value):
    folder, _, row, write_record, verify = cohort_files
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    fields = (
        manifest["stated"]
        if key == "training"
        else manifest["starts"][0]
        if key in ("seeds", "workers")
        else manifest["conditions"]
    )
    fields[key] = value
    path.write_text(json.dumps(manifest))
    row["manifest_sha256"] = launcher.manifest_digest(folder)
    write_record(closing=row)
    kinds.summary_file(folder).write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="manifest differs"):
        verify()


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "gzip",
        "unclosed",
        "extra_record",
        "extra_marker",
        "different",
        "fixture_head",
        "fixture_summary",
        "fixture_both",
        "fixture_index",
        "nan",
        "infinity",
        "duplicate",
        "bool_int",
        "duplicate_index",
    ],
)
def test_committed_play_evidence_rejects_forgery(cohort_files, damage):
    folder, path, row, write_record, verify = cohort_files
    index = kinds.summary_file(folder)
    if damage == "missing":
        path.unlink()
    elif damage == "gzip":
        path.write_bytes(path.read_bytes()[:-3])
    elif damage == "unclosed":
        path.write_bytes(gzip.compress(b'{"record":{"format":23}}\n'))
    elif damage.startswith("extra"):
        (folder / ("0.jsonl.gz" if damage == "extra_record" else "0.jsonl.started")).touch()
    elif damage == "different":
        write_record(closing=row | {"note": "not in index"})
    elif damage.startswith("fixture"):
        header = {"record": {"format": runner.FORMAT}}
        if damage in ("fixture_head", "fixture_both"):
            header["fixture"] = {}
        closing = row | {"fixture": {}} if damage in ("fixture_summary", "fixture_both") else row
        write_record(first=header, closing=closing)
        index.write_text(json.dumps(row | {"fixture": {}} if damage == "fixture_index" else closing) + "\n")
        if damage != "fixture_index":
            index.unlink()
            with pytest.raises(ValueError):
                launcher.append_summary(folder, path)
            index.write_text(json.dumps(closing) + "\n")
    elif damage in ("nan", "infinity", "duplicate"):
        extra = {"nan": '"x":NaN', "infinity": '"x":Infinity', "duplicate": '"n":0'}[damage]
        write_record(turn='{"raw":{},"n":0,' + extra + "}")
    elif damage == "bool_int":
        row.update(decisions=True)
        write_record(closing=row)
        index.write_text(json.dumps(row) + "\n")
    else:
        index.write_text('{"decisions":1,' + json.dumps(row)[1:] + "\n")
    with pytest.raises((ValueError, EOFError, gzip.BadGzipFile)):
        verify()


def damaged_block(prefix):
    # A sync flush makes a complete, readable prefix. BTYPE=3 is an invalid deflate block immediately after it.
    writer = zlib.compressobj(wbits=31)
    return writer.compress(prefix) + writer.flush(zlib.Z_SYNC_FLUSH) + b"\x07"


@pytest.mark.parametrize(
    "content",
    [
        b"\x1f",
        damaged_block(b'{"n":0}\n'),
        gzip.compress(b'{"n":0}\n{"summary":'),
        gzip.compress(b'{"n":0}\n{"x":"\xe3'),
        gzip.compress(b'{"n":0}\n')[:-4],
    ],
)
def test_partial_pending_record_can_be_abandoned(tmp_path, content):
    (tmp_path / "1.jsonl.gz").write_bytes(content)
    fullgame_runner._check_interrupt(tmp_path, {"seeds": [1]})


@pytest.mark.parametrize(
    "fault",
    [
        b'{"summary":{"outcome":"env_failure"}}\n',
        b'{"type":"fault","error":"ReadingFailed"}\n',
        b'{"summary":{"faults":1}}\n',
        b'{"status":"fault"}\n',
    ],
)
@pytest.mark.parametrize("tail", ["deflate", "json", "utf8", "trailer", "index"])
def test_readable_fault_survives_damaged_pending_tail(tmp_path, fault, tail):
    prefix = b'{"record":{"format":23}}\n' + fault
    blob = {
        "deflate": damaged_block(prefix),
        "json": gzip.compress(prefix + b'{"partial":'),
        "utf8": gzip.compress(prefix + b'{"x":"\xff'),
        "trailer": gzip.compress(prefix)[:-4],
        "index": b"\x1f",
    }[tail]
    (tmp_path / "1.jsonl.gz").write_bytes(blob)
    if tail == "index":
        kinds.summary_file(tmp_path).write_bytes(fault + b'{"partial":')
    with pytest.raises(ValueError, match="recorded environment fault"):
        fullgame_runner._check_interrupt(tmp_path, {"seeds": [1]})


def test_start_marker_and_collector_guards(tmp_path):
    path = tmp_path / "4.jsonl.gz"
    path.with_suffix(".started").touch()
    with pytest.raises(ValueError, match="already exists"):
        _worker.check_no_existing_output(path, 4, kinds)
    for readout, two_stage in (("mean", True), ("ship", False)):
        with pytest.raises(ValueError, match="architecture"):
            Collector(
                SimpleNamespace(readout=readout, two_stage=two_stage), None, train=False, temperature=1.0, timers={}
            )


@pytest.mark.parametrize("boundary", ["bridge", "collector"])
def test_fixture_cannot_finish_collection(monkeypatch, boundary):
    bundle = synthetic_bundle()
    ep = launch_test_episode(monkeypatch, bundle, 1, train=False)
    if boundary == "bridge":
        receive = ep._readline

        def forged_message():
            message = receive()
            if message["type"] == "done":
                message["info"]["summary"]["fixture"] = {}
            return message

        monkeypatch.setattr(ep, "_readline", forged_message)
    else:
        receive = ep.recv_step

        def forged_result():
            frame, reward, info = receive()
            if frame is None:
                info["summary"]["fixture"] = {}
            return frame, reward, info

        monkeypatch.setattr(ep, "recv_step", forged_result)
    net = model.Net(ep._schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises((bridge.BridgeFault, ValueError), match="run of play"):
        collect_update(
            net,
            [ep],
            {1: torch.Generator()},
            decisions=4,
            episode_limit=1,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
        )


@pytest.mark.parametrize("masked", [False, True])
def test_jump_out_damage_and_arrival(masked):
    prices, obs = kestrel()
    voyage = Voyage(prices)
    world = obs["map"]
    world.update(here=5, locations=[{"id": 5, "visited": True}])
    voyage.observe(obs)
    voyage.choosing(obs, {"type": "next_sector", "sector": 1, "arrive": False})
    obs["player"]["jumping"] = True
    world["sector"] = 1
    if masked:
        world.update(sector=None, here=None, locations=None)
    voyage.observe(obs)
    obs["player"]["hull"] = 17
    voyage.observe(obs)
    # Death here would finish the run with just the departure sector.
    assert [row["sector"] for row in voyage.sectors] == [1]
    obs["player"]["jumping"] = False
    if not masked:
        world.update(here=2, locations=[{"id": 2, "visited": True}])
    voyage.observe(obs)
    assert (voyage.sectors[-1]["hull"], voyage.sectors[-1]["beacons_visited"]) == (17, 2)


def test_secret_map_has_distinct_beacon_ids():
    prices, obs = kestrel()
    voyage = Voyage(prices)
    voyage.observe(obs)
    obs["map"]["secret_sector"] = True
    voyage.observe(obs)
    assert voyage.beacons_visited == 2 and len(voyage.sectors) == 1


def test_rejected_drone_bundle_is_discarded():
    prices, obs = kestrel()
    voyage = Voyage(prices)
    voyage.observe(obs)
    obs["shop"] = {"items": [{"id": 1, "kind": "system", "system": 4, "price": 85, "free": "test_drone"}]}
    voyage.choosing(obs, {"type": "buy", "item": 1})
    voyage.observe(obs, accepted=False)
    assert voyage.value.bundle_offer is None


def test_local_parent_sector_arrivals():
    root = Path(__file__).resolve().parents[1]
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=root, text=True).strip()
    for checkout in (root, (root / common).resolve().parent):
        path = checkout / "env/runs/ge0-dry1-parents/1.jsonl.gz"
        if path.is_file():
            break
    else:
        pytest.skip("local ge0-dry1-parents trajectory unavailable")
    voyage = Voyage(price_table(priors.build_bundle(checkout / "data")))
    accepted = False
    for line in kinds._lines(path):
        row = json.loads(line)
        if "raw" in row:
            obs = visible.mask(row["raw"], row["heard"], row["asking"])
            voyage.observe(obs, accepted=accepted)
            voyage.choosing(obs, row["actions"][0])
            accepted = row["results"][0]["ok"]
    assert [s["beacons_visited"] for s in voyage.sectors] == [1, 7, 13]


@pytest.mark.parametrize("freeze", [False, True])
def test_fullgame_record_passes_fightcheck(tmp_path, freeze, monkeypatch):
    class LastShot(VoyageGame):
        def reset(self, seed):
            super().reset(seed)
            player = self.raw["player"]
            for member in player["crew"]:
                member["skills"] = [1] * 6
            for system in player["systems"]:
                system["upgrade_cost"] = 20
            player["reactor"]["upgrade_cost"] = 20
            for box in self.raw["equipment"]["boxes"]:
                if box["kind"] == "drone":
                    box["drawn"] = False
            return self.current()

        def do(self, _action, _shown, _readings):
            frame = self.raw["sim_frames"]
            self.events.extend(
                [
                    ["make", frame, 1, 9, "laser", "weapon", 0, 0, 0],
                    ["fire", frame, 1, 0, 9, 0, 10, 10, 1, "weapon"],
                ]
            )
            if freeze:
                self.end_events()
                raise GameFrozen({"site": "SelectRandomCrew.GetCrewList", "listed": 0, "members": []})
            self.raw["gameover"] = True

        def end_events(self):
            super().final()
            self.events.append(["alive", self.raw["sim_frames"], 1, 9, "space", None])

        def final(self):
            assert not freeze
            self.end_events()

    path = tmp_path / "1.jsonl.gz"
    spec = FullGameSpec(1, record_path=str(path), expose_hidden=False).to_dict()
    game = _worker.real_backend(spec | {"prices": price_table(synthetic_bundle())}, LastShot())
    try:
        frame = game.start()
        done = game.step(frame["offers"][0])
        assert done["reason"] == ("game froze" if freeze else "defeat")
    finally:
        game.close()
    assert kinds.of_record(path).name == kinds.PLAY
    assert fightcheck().check(path) == ("ok", [])
    summary = launcher.fullgame_summary(path)
    assert summary["observation_version"] == summary["mask_version"] == visible.VERSION == 24
    assert summary == done["info"]["summary"]
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "env" / "scripts"))
    from env.scripts import contract

    count, problems, given = contract.check_run(path)
    assert given[contract.CHECKED] == count == 1
    assert not problems
    rows = [json.loads(line) for line in kinds._lines(path)]
    next(row for row in rows if "seen" in row)["seen"] = "tampered"
    path.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))
    assert "given: the bot was not given mask(raw)" in contract.check_run(path)[1]
    assert summary["outcome"] == "defeat"
    assert summary.get("loss_reason") == ("game froze" if freeze else None)
    assert scorecard([summary], [1])["outcomes"][done["reason"]]["count"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "rng",
        "difficulty",
        "ae",
        "ship",
        "empty",
        "map",
        "time",
        "player",
        "terminal",
        "false_win",
        "missing_marker",
        "wrong_marker",
    ],
)
def test_fullgame_record_rejects_false_evidence(cohort_files, change):
    folder, path, summary, write_record, verify = cohort_files
    raw = VoyageGame().reset(summary["seed"])
    terminal = raw | {"gameover": True}
    if change == "rng":
        raw["rng"] = "9e3779b97f4a7c17"
    elif change == "difficulty":
        raw["difficulty"] = 1
    elif change == "ae":
        raw["advanced_edition"] = False
    elif change == "ship":
        raw["player"] = raw["player"] | {"name": "OTHER"}
    elif change == "empty":
        raw = {}
    elif change in ("map", "player", "time"):
        del raw[{"time": "sim_time"}.get(change, change)]
    elif change == "terminal":
        terminal["gameover"] = False
    elif change == "false_win":
        summary.update(win=True, outcome="victory")
        summary["sectors"] = [summary["sectors"][0] | {"sector": i, "beacons_visited": i} for i in range(1, 9)]
        kinds.summary_file(folder).write_text(json.dumps(summary) + "\n")
    elif change == "missing_marker":
        path.with_suffix(".started").unlink()
    else:
        path.with_suffix(".started").write_text("1")
    write_record(turn={"n": 0, "raw": raw}, terminal=terminal)
    with pytest.raises(ValueError):
        verify()


def test_verified_chain_consumes_claimed_interruptions_in_order(tmp_path):
    first = 10_000_001
    args = SimpleNamespace(
        mode="train", dry_run=False, name="chain", first=first, episodes=2, workers=1, stow_guard=True
    )
    first_dir, *_ = write_cohort(tmp_path, args, 1, first)
    interrupted = {"attempt": 2, "seeds": [first + 1], "name": "chain-cohort-2"}
    name, numbers = interrupted["name"], interrupted["seeds"]
    folder, _ = launcher.claim_run(
        tmp_path,
        name,
        numbers,
        git="clean",
        code="clean",
        machine="mac",
        **fullgame_runner._claim_options(tmp_path, name, numbers, args, "clean"),
    )
    third_dir, *_ = write_cohort(tmp_path, args, 3, first + 2)
    kept = [cohort_reference(first_dir, first), cohort_reference(third_dir, first + 2)]
    progress = {
        "cohorts": kept,
        "abandoned": [interrupted],
        "decisions": 2,
        "completed": 2,
        "next_seed": first + 3,
        "attempt": 3,
    }

    def verify(changes):
        return fullgame_runner._verified_rows(tmp_path, progress | changes, args, "clean", "mac")

    assert [row["seed"] for row in verify({})] == [first, first + 2]
    for changes in (
        {"abandoned": [interrupted | {"attempt": 3}]},
        {"abandoned": [interrupted | {"name": first_dir.name}]},
        {"abandoned": [interrupted | {"seeds": [first + 2]}]},
        {"cohorts": [*kept[:1], kept[1] | {"seeds": [first + 1]}]},
        {"cohorts": [*kept[:1], kept[1] | {"seeds": [first + 3]}]},
        {"cohorts": kept[::-1]},
        {"cohorts": [kept[0] | {"attempt": True}, kept[1]]},
        {"next_seed": first + 8},
        {"decisions": 1},
        {"completed": 1},
        {"attempt": 2},
    ):
        with pytest.raises(ValueError, match=r"progression|attempt"):
            verify(changes)
    (folder / f"{first + 1}.jsonl.started").write_text(str(first))
    with pytest.raises(ValueError, match="start marker"):
        verify({})


@pytest.mark.parametrize(("mode", "first"), [("eval", 1), ("eval", 10_000_001), ("train", 10_001)])
def test_verified_rows_checks_mode_allocation(tmp_path, mode, first):
    args = SimpleNamespace(
        mode=mode,
        dry_run=False,
        name="chain",
        first=first,
        episodes=1,
        workers=1,
        question="Q",
        temperature=1.0,
        stow_guard=True,
    )
    cohort = {"name": "chain-cohort-1", "seeds": [first]}
    if first == 1:
        # A looking run can carry the very same evaluation criterion and a genuine trajectory.
        folder, *_ = write_cohort(tmp_path, args, 1, first)
        cohort = cohort_reference(folder, first)
    progress = {
        "cohorts": [cohort],
        "abandoned": [],
        "attempt": 1,
        "decisions": 1,
        "completed": 1,
        "next_seed": first + 1,
    }
    with pytest.raises(ValueError, match="allocation"):
        fullgame_runner._verified_rows(tmp_path, progress, args, "clean", "mac")


def test_unclaimed_crash_reuses_the_same_attempt(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    args = SimpleNamespace(
        mode="train", dry_run=False, name="chain", first=10_000_001, episodes=2, workers=2, recover_crash=True
    )
    progress = {"attempt": 0, "completed": 0, "next_seed": args.first, "abandoned": [], "cohorts": []}
    intent = {"name": "chain-cohort-1", "attempt": 1, "seeds": [args.first, args.first + 1]}
    pending = state / "pending.json"
    pending.write_text(json.dumps(intent))
    for fake in ({"name": "../other"}, {"seeds": [10_001, 10_002]}, {"attempt": 2}):
        with pytest.raises(ValueError, match="pending intent"):
            _recover(state, tmp_path, intent | fake, progress, args, "clean", "mac")
        assert pending.exists()
    _recover(state, tmp_path, intent, progress, args, "clean", "mac")
    assert not pending.exists() and progress["attempt"] == 0 and progress["next_seed"] == args.first


def test_cli_preflight_precedes_seed_claim_and_lock(tmp_path, monkeypatch, capsys):
    run = fullgame_runner
    status = [b" M file"]
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run.subprocess, "check_output", lambda cmd, **_: status[0] if "status" in cmd else "abc")
    monkeypatch.setattr(run, "default_docker_context", lambda: None)
    checked = []
    monkeypatch.setattr(run, "verify_container_mount", lambda *_, **kw: checked.append(kw["env_dir"]))

    def argv(mode, first, *extra, name="preflight", episodes=1):
        scoring = ["--checkpoint", "model", "--question", "Q"] if mode == "eval" else []
        return [mode, "--first", str(first), "--name", name, "--episodes", str(episodes), *scoring, *extra]

    def refused(command, message):
        with pytest.raises(SystemExit):
            run.main(command)
        assert message in capsys.readouterr().err

    # Uncommitted code: no counted seed, no looking seed without the flag, no continuation of anything.
    for mode, first, kind in (("train", 10_000_001, "learning"), ("eval", 10_001, "scoring")):
        refused(argv(mode, first), "counted seeds require a clean checkout")
        refused(argv(mode, first, "--dry-run"), "must be looking with --dry-run")
        refused(argv(mode, 1), f"must be {kind}")
        for flag in ("--resume", "--recover-crash"):
            refused(argv(mode, 1, "--dry-run", flag), "require a clean checkout")
    for first, episodes in ((0, 1), (1_000, 2), (1_001, 1)):
        refused(argv("train", first, "--dry-run", episodes=episodes), "must be looking with --dry-run")
    refused(argv("train", 10_000_001, "--target-decisions", "0"), "--target-decisions")
    refused(argv("eval", 10_001, "--target-decisions", "1"), "--target-decisions")
    refused(argv("eval", 10_001, "--zero-actor-baseline"), "--zero-actor-baseline")
    option = "--actor-baseline-scrap"
    refused(argv("eval", 10_001, option, "195"), option)
    for extra in (["0"], ["196"], ["195.0"], ["195", "--zero-actor-baseline"], ["195", "--no-zero-actor-baseline"]):
        refused(argv("train", 10_000_001, option, *extra), option)
    elapsed = "--elapsed-actor"
    for mode, first in (("train", 10_000_001), ("eval", 10_001)):
        refused(argv(mode, first, elapsed), elapsed)
    refused(argv("train", 10_000_001, "--zero-actor-baseline", elapsed), elapsed)
    refused(argv("train", 10_000_001, option, "195", elapsed, "--no-elapsed-actor"), elapsed)
    refused(argv("eval", 10_001, "--no-elapsed-actor"), elapsed)
    clear = "--clear-settlement"
    refused(argv("eval", 10_001, clear), clear)
    refused(argv("eval", 10_001, "--no-clear-settlement"), clear)
    for flag in (clear, "--no-clear-settlement"):
        for conflict in (
            [clear, "--no-clear-settlement"],
            [flag, "--zero-actor-baseline"],
            [flag, "--no-zero-actor-baseline"],
            [flag, option, "195"],
            [flag, elapsed],
            [flag, "--no-elapsed-actor"],
        ):
            refused(argv("train", 10_000_001, *conflict), clear)
    assert checked == []

    def unwritable(path):
        checked.append(path)
        raise ValueError("unwritable")

    status[0] = b""
    monkeypatch.setattr(run, "verify_runs_dir_writable", unwritable)
    refused(argv("train", 10_000_001), "unwritable")
    assert checked == [tmp_path / "env", tmp_path / "env/runs"]
    assert not (tmp_path / "env/runs").exists()
    monkeypatch.setattr(run, "verify_runs_dir_writable", checked.append)
    monkeypatch.setattr(run.priors, "build_bundle", lambda _: None)

    def launch(args, runs, _state, git, *_):
        name = args.name + "-cohort-1"
        numbers = [args.first]
        options = run._claim_options(runs, name, numbers, args, git)
        folder, _ = launcher.claim_run(runs, name, numbers, git=git, code=git, **options)
        assert args.stow_guard is (args.name != "dry-eval")
        assert args.zero_actor_baseline is (True if args.name == "dry-train" else None)
        assert args.actor_baseline_scrap == (195 if args.name in ("fixed-train", "elapsed-train") else None)
        assert args.elapsed_actor is (True if args.name == "elapsed-train" else None)
        assert args.clear_settlement is (True if args.name == "clear-train" else None)
        spec = FullGameSpec(
            args.first,
            bot=options["bot"],
            expose_hidden=options["expose_hidden"],
            stow_guard=args.stow_guard,
            record_path=str(folder / f"{args.first}.jsonl.gz"),
            manifest_sha256=launcher.manifest_digest(folder),
        )
        conditions = _worker._validate_seed_authorization(spec.to_dict(), run.seeds, kinds)
        assert conditions["fullgame"] and conditions.get("stow_guard", False) is args.stow_guard
        with pytest.raises(ValueError, match="stow_guard"):
            _worker._validate_seed_authorization(
                replace(spec, stow_guard=not args.stow_guard).to_dict(), run.seeds, kinds
            )
        for invalid in (False, 1, None):
            with pytest.raises(ValueError, match="stow_guard"):
                _worker.check_manifest_conditions(conditions | {"stow_guard": invalid}, spec.to_dict(), "looking")
        stated = options["stated"] and options["stated"]["kind"]
        checked.append(
            (
                git,
                args.dry_run,
                stated,
                args.directional_airlocks,
                args.room_links,
                args.route_distance,
                args.repair_crew,
                args.center_rooms,
                args.oxygen_response,
            )
        )

    monkeypatch.setattr(run, "_launch", launch)
    run.main(argv("train", 10_000_004, clear, name="clear-train"))
    run.main(argv("train", 10_000_003, option, "195", elapsed, name="elapsed-train"))
    run.main(argv("train", 10_000_002, option, "195", name="fixed-train"))
    run.main(argv("train", 10_000_001, name="counted-train"))
    assert checked[-1] == ("abc", False, "learning", None, None, None, None, None, None)
    run.main(argv("eval", 10_001, "--stow-guard", name="counted-eval"))
    assert checked[-1] == ("abc", False, "scoring", None, None, None, None, None, None)
    status[0] = b" M file"
    run.main(
        argv(
            "train",
            1,
            "--dry-run",
            "--directional-airlocks",
            "--room-links",
            "--route-distance",
            "--repair-crew",
            "--center-rooms",
            "--oxygen-response",
            "--zero-actor-baseline",
            name="dry-train",
        )
    )
    assert checked[-1] == ("abc-dirty", True, None, True, True, True, True, True, True)
    run.main(
        argv(
            "eval",
            1_000,
            "--dry-run",
            "--no-directional-airlocks",
            "--no-room-links",
            "--no-route-distance",
            "--no-repair-crew",
            "--no-center-rooms",
            "--no-oxygen-response",
            "--no-stow-guard",
            name="dry-eval",
        )
    )
    assert checked[-1] == ("abc-dirty", True, "looking", False, False, False, False, False, False)

    # A manifest rewritten to name uncommitted code is refused by the worker itself.
    folder = tmp_path / "env/runs/counted-train-cohort-1"
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["starts"][0]["git"] = "abc-dirty"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    spec = FullGameSpec(
        10_000_001,
        bot="fullgame-train",
        expose_hidden=True,
        record_path=str(folder / "10000001.jsonl.gz"),
        manifest_sha256=launcher.manifest_digest(folder),
    )
    with pytest.raises(ValueError, match="learning seeds require committed clean git"):
        _worker._validate_seed_authorization(spec.to_dict(), run.seeds, kinds)


def test_counted_kinds_refuse_uncommitted_code(tmp_path):
    criterion = fullgame_runner.seeds.CRITERION
    for kind, number in (
        ("learning", 10_000_001),
        ("scoring", 10_001),
        ("confirmation", 100_001),
        ("milestone", 1_000_001),
    ):
        found, block = fullgame_runner.seeds.kind(number)
        assert found == kind
        stated = {"kind": kind, "block": list(block) if block else None}
        stated |= {"training": "t"} if kind == "learning" else dict.fromkeys(criterion, "higher")
        _worker.check_stated(stated, kind, block, "abc", criterion)
        for git in ("abc-dirty", "-dirty", "unknown", "", None):
            with pytest.raises(ValueError, match=f"{kind} seeds require committed clean git"):
                _worker.check_stated(stated, kind, block, git, criterion)
    _worker.check_stated(None, "looking", None, "abc-dirty", criterion)
    for mode, number in (("train", 10_000_001), ("eval", 10_001)):
        args = SimpleNamespace(
            mode=mode, dry_run=False, name="x", question="Q", episodes=1, first=number, temperature=1.0, stow_guard=True
        )
        options = fullgame_runner._claim_options(None, "x-cohort-1", [number], args, "abc")
        assert options["stated"] == stated_for(tmp_path, "x-cohort-1", [number], args, "abc")
        with pytest.raises(ValueError, match="require committed clean git"):
            stated_for(tmp_path, "x-cohort-1", [number], args, "abc-dirty")
        with pytest.raises(ValueError, match="require committed clean git"):
            launcher.expected_run(tmp_path, "x-cohort-1", [number], git="abc-dirty", code="abc-dirty", **options)


def test_salted_start_and_terminal_outcomes(cohort_files):
    _, path, summary, write_record, _ = cohort_files
    seed = summary["seed"]
    raw = VoyageGame().reset(seed + 7)
    for outcome, terminal in (
        ("victory", raw | {"gameover": True, "victory": True}),
        ("defeat", raw | {"player": raw["player"] | {"hull": 0}}),
        ("out_of_limit:beacon", raw | {"sim_time": raw["sim_time"] + 15 * 60}),
        ("out_of_limit:run", raw | {"sim_time": 3 * 3600}),
    ):
        write_record(
            turn={"n": 0, "raw": raw},
            terminal=terminal,
            closing=summary | {"outcome": outcome, "win": outcome == "victory"},
        )
        assert launcher.fullgame_summary(path, salt=7)["outcome"] == outcome
        with pytest.raises(ValueError, match="claimed seed"):
            launcher.fullgame_summary(path)


@pytest.mark.parametrize("masked", [False, True])
def test_death_during_jump_out_finishes_in_departure_sector(masked, monkeypatch):
    spec = FullGameSpec(1).to_dict() | {"prices": price_table(synthetic_bundle())}
    game = _worker.real_backend(spec, VoyageGame())
    try:
        game.start()
        game.voyage.choosing(game.obs, {"type": "next_sector", "sector": 1, "arrive": False})
        game.last = {"ok": True}
        game.raw["map"]["sector"] = 1
        game.raw["player"].update(jumping=True, hull=17)
        game.raw["jumping"] = True
        game.raw["input"].update(dict.fromkeys(("keys", "clicks", "rclicks"), visible.JUMPING))
        if masked:
            given = runner.given

            def closed_map(*args):
                obs, *rest = given(*args)
                obs["map"].update(sector=None, here=None, locations=None, secret_sector=None)
                return obs, *rest

            monkeypatch.setattr(runner, "given", closed_map)
        assert game.state(0)["type"] == "step"
        game.raw["player"]["hull"] = 0
        done = game.state(0)
        assert done["reason"] == "defeat"
        assert [s["sector"] for s in done["info"]["summary"]["sectors"]] == [1]
    finally:
        game.close()


def test_ship_value_breakdown_and_start_invariants():
    prices, obs = kestrel()
    prices["crew_race"]["engi"] = {"cost": 50}
    prices["system"]["weapons"]["4"] = 50
    val = ShipValue(prices)
    p = obs["player"]

    def check(expected_total, expected_non_vital, expected_equipment):
        fresh = copy.deepcopy(val)
        parts = val.breakdown(obs)
        assert parts == (expected_total, expected_non_vital, expected_equipment)
        assert all(type(x) is int and x >= 0 for x in parts)
        assert fresh(obs) == expected_total
        assert (fresh.stowed, fresh.drone_install) == (val.stowed, val.drone_install)

    check(START_VALUE, 790, IMMUTABLE_START_VALUE)

    # Hull and crew (including clonebay waiting, between-room, dead and deployed crew drones) affect only vital.
    p["hull"] = 17  # -26 vital
    check(959, 790, 678)
    p["crew_waiting"] = [p["crew"].pop()]  # clonebay reservation remains owned crew
    p["crew_between"] = [p["crew"][0]]
    p["crew"].append({"box": None, "id": 99, "species": "engi", "drone": True})
    p["crew"].append({"box": 8, "species": "engi", "dead": True})
    check(959, 790, 678)
    p["crew"].append({"box": 4, "species": "engi"})  # +50 vital
    check(1009, 790, 678)

    # Consumables affect total and non_vital equally while leaving equipment unchanged.
    p["fuel"] -= 5  # -15
    p["missiles"] -= 3  # -18
    p["drone_parts"] += 2  # +16 -> net -17
    check(992, 773, 678)

    # Scrap, reactor, systems, weapons, drones and stowed cargo/augments shift equipment (and non_vital, total).
    p["scrap"] += 40
    p["reactor"]["installed"] = 10  # +20 * 2 = +40
    next(s for s in p["systems"] if s["name"] == "weapons")["capacity"] = 4  # +50
    p["drones"].append({"name": "test_drone"})  # +50
    obs["equipment"].extend(
        [
            {"kind": "cargo", "holds": "weapon", "name": "laser"},  # +80
            {"kind": "over_augment", "holds": "augment", "name": "test_augment"},  # +60
        ]
    )
    check(992 + 320, 773 + 320, 678 + 320)
    obs["equipment"] = None  # hidden equipment screen retains last visible stowed total
    check(1312, 1093, 998)

    # Voyage.observe updates all three values in one pass and refuses forged 985-scrap starts with wrong breakdown.
    _, start_obs = kestrel()
    trip = Voyage(prices)
    assert trip.observe(start_obs) == 0.0
    assert (trip.previous, trip.previous_non_vital, trip.previous_equipment) == (985, 790, 678)
    start_obs["player"]["scrap"] += 85
    start_obs["shop"] = {"items": [{"id": 5, "kind": "system", "system": 4, "price": 85, "free": "test_drone"}]}
    assert trip.observe(start_obs) == pytest.approx(85 / 2000)
    assert (trip.previous, trip.previous_non_vital, trip.previous_equipment) == (1070, 875, 763)
    trip.choosing(start_obs, {"type": "buy", "item": 5})
    start_obs["player"]["scrap"] -= 85
    start_obs["player"]["systems"].append({"name": "drones", "capacity": 2})
    start_obs["player"]["drones"].append({"name": "test_drone"})
    assert trip.observe(start_obs) == 0.0
    assert (trip.previous, trip.previous_non_vital, trip.previous_equipment) == (1070, 875, 763)

    _, base_obs = kestrel()
    forged_crew = copy.deepcopy(base_obs)
    forged_crew["player"]["crew"].pop()
    forged_crew["player"]["scrap"] += 45
    assert ShipValue(prices)(forged_crew) == START_VALUE
    with pytest.raises(ValueError, match="unexpected Hard Kestrel A start"):
        Voyage(prices).observe(forged_crew)
    forged_fuel = copy.deepcopy(base_obs)
    forged_fuel["player"]["fuel"] -= 1
    forged_fuel["player"]["scrap"] += 3
    assert ShipValue(prices).breakdown(forged_fuel)[:2] == (START_VALUE, 790)
    with pytest.raises(ValueError, match="unexpected Hard Kestrel A start"):
        Voyage(prices).observe(forged_fuel)


def test_all_strategic_macro_commit_cases():
    strategic = {
        "choose",
        "jump",
        "next_sector",
        "wait",
        "dismiss",
        "buy",
        "sell",
        "upgrade",
        "upgrade_reactor",
        "leave_crew",
    }
    non_strategic = set(candidates.ORDER) - strategic
    for expected_non_strategic in (
        "advance_frame",
        "advance_short",
        "advance_medium",
        "advance_event",
        "open_map",
        "distress_signal",
        "close",
        "cloak",
        "battery",
        "lockdown",
        "teleport_target",
        "hacking_target",
        "hacking_pulse",
        "mind_target",
        "mind_target_self",
    ):
        assert expected_non_strategic in non_strategic
    for act in candidates.ORDER:
        wire = candidates.TYPES.get(act, act)
        request = {"type": wire}
        if act == "leave_crew":
            request["leave"] = True
        assert strategic_macro_commit(request, True) is (act in strategic)
        assert strategic_macro_commit(request, False) is False
        assert strategic_macro_commit(request, False, spent_drone_part=True) is False
        expected_with_part = act in strategic or wire in ("power", "drone_power")
        assert strategic_macro_commit(request, True, spent_drone_part=True) is expected_with_part
    assert strategic_macro_commit({"type": "buy", "confirm": True}, True) is True
    assert strategic_macro_commit({"type": "buy", "confirm": False}, True) is False
    assert strategic_macro_commit({"type": "leave_crew", "leave": False}, True) is False
    for bad_confirm in (0, 1, "false", []):
        for accepted in (False, True):
            with pytest.raises(ValueError, match="invalid buy confirm flag"):
                strategic_macro_commit({"type": "buy", "confirm": bad_confirm}, accepted)
    for bad in (1, 0, None, "yes"):
        with pytest.raises(ValueError):
            strategic_macro_commit({"type": "jump"}, bad)
        with pytest.raises(ValueError):
            strategic_macro_commit({"type": "power"}, True, spent_drone_part=bad)
        with pytest.raises(ValueError):
            strategic_macro_commit({"type": "leave_crew", "leave": bad}, True)
    with pytest.raises(ValueError, match="unclassified"):
        strategic_macro_commit({"type": "unknown_request"}, True)


def test_clear_clock_combat_partition_invariance_and_peaceful_invariance():
    def combat_first_gain(subdivision, *, followed_by_macro=False):
        n = len(subdivision)
        rewards = [0.0] * (n - 1) + [0.15]
        combat = [True] * n
        commits = [False] * n
        if followed_by_macro:
            subdivision = [*subdivision, 0, 0]
            rewards.extend([0.05, -0.10])
            combat.extend([False, False])
            commits.extend([True, True])
        gains, _ = two_chain(
            rewards,
            [0.0] * len(rewards),
            combat,
            subdivision,
            commits,
            clear_clock=True,
        )
        return gains[0]

    for followed in (False, True):
        single = combat_first_gain([120], followed_by_macro=followed)
        for split in ([1] * 120, [15] * 8, [0, 1, 0, 15, 104, 0], [30, 0, 30, 60]):
            assert abs(combat_first_gain(split, followed_by_macro=followed) - single) <= 1e-12

    # Peaceful O2 waits (60s), Beacon-1 waits (900s), and map/distress toggle loops produce exact 0.0 difference.
    direct, _ = two_chain([0.01, 0.25], [0.0, 0.0], [False, False], [0, 0], [True, True], clear_clock=True)
    for extra_frames in (
        [3600],  # 60s O2 recovery in one advance_event
        [15] * 240,  # 60s O2 recovery in 0.25s steps
        [54_000],  # 900s Beacon-1 wait
        [0] * 40,  # open_map / close_windows / distress_signal toggle loop
        [0, 3600, 0, 0, 54_000, 0],
    ):
        k = len(extra_frames)
        padded, _ = two_chain(
            [0.01, *([0.0] * k), 0.25],
            [0.0] * (k + 2),
            [False] * (k + 2),
            [0, *extra_frames, 0],
            [True, *([False] * k), True],
            clear_clock=True,
        )
        assert padded[0] - direct[0] == 0.0
        assert padded[-1] - direct[-1] == 0.0
        assert all(g - 0.25 == 0.0 for g in padded[1:-1])

    # A combat step followed by a 60s (3600-frame) peaceful wait loses exact 0.0 credit, while
    # 10 intervening non-combat strategic commits (frames=0, commit=True) decay combat credit by 0.95**10.
    waited, _ = two_chain(
        [0.02, 0.0, 0.5], [0.0, 0.0, 0.0], [True, False, False], [15, 3600, 0], [False, False, False], clear_clock=True
    )
    instant, _ = two_chain(
        [0.02, 0.0, 0.5], [0.0, 0.0, 0.0], [True, False, False], [15, 0, 0], [False, False, False], clear_clock=True
    )
    assert waited[0] == instant[0] and waited[0] - instant[0] == 0.0
    assert waited == instant

    base_0, _ = two_chain([0.0, 0.5], [0.0, 0.0], [True, False], [0, 0], [False, False], clear_clock=True)
    ten_0, _ = two_chain(
        [0.0, *([0.0] * 10), 0.5],
        [0.0] * 12,
        [True, *([False] * 10), False],
        [0] * 12,
        [False, *([True] * 10), False],
        clear_clock=True,
    )
    assert ten_0[0] == pytest.approx((0.95**10) * base_0[0], rel=0, abs=1e-15)

    base_15, _ = two_chain([0.0, 0.5], [0.0, 0.0], [True, False], [15, 0], [False, False], clear_clock=True)
    ten_15, _ = two_chain(
        [0.0, *([0.0] * 10), 0.5],
        [0.0] * 12,
        [True, *([False] * 10), False],
        [15, *([0] * 11)],
        [False, *([True] * 10), False],
        clear_clock=True,
    )
    ten_15_peaceful, _ = two_chain(
        [0.0, *([0.0] * 11), 0.5],
        [0.0] * 13,
        [True, *([False] * 12)],
        [15, *([0] * 5), 3600, *([0] * 6)],
        [False, *([True] * 5), False, *([True] * 5), False],
        clear_clock=True,
    )
    assert ten_15[0] == pytest.approx((0.95**10) * base_15[0], rel=0, abs=1e-15)
    assert ten_15_peaceful[0] == ten_15[0] and ten_15_peaceful[0] - ten_15[0] == 0.0


def test_clear_terminal_reward_all_outcomes_and_beacon1_incentive():
    timeouts = ("stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze")
    assert set(timeouts) | {"victory", "defeat"} == set(OUTCOMES)

    # 1. Victory refunds all intermediate shaping to exact +1.0 even above CLEAR_DEFEAT_CAP.
    for before, non_vital, equipment in ((985, 790, 678), (550, 500, 450), (3050, 2900, 2700)):
        steps = [
            shaped(START_VALUE, before),
            clear_terminal_reward(before, non_vital=non_vital, equipment=equipment, outcome="victory"),
        ]
        assert sum(round(r * 2000) for r in steps) == 2000
        assert sum(steps) == pytest.approx(1.0)

    # 2. Normal defeat, depleted-consumables defeat (S=779 < 790), sold-equipment defeat (S < 678), and capped defeat.
    for before, non_vital, equipment, expected_total_scrap in (
        (1100, 950, 838, 950 - START_VALUE),  # normal defeat after losing some consumables/vital
        (1200, 1050, 938, 1050 - START_VALUE),  # defeat with positive net progress (+65/2000)
        (781, 779, 678, 779 - START_VALUE),  # depleted consumables at 1 hull, no crew (S=779 < 790)
        (916, 779, 678, 779 - START_VALUE),  # depleted consumables with full crew (S=779 < 790)
        (550, 500, 450, 500 - START_VALUE),  # sold equipment (S=500 < 678)
        (3050, 2900, 2700, CLEAR_DEFEAT_CAP - START_VALUE),  # high-scrap defeat capped at +1600/2000 = +0.8
    ):
        term_r = clear_terminal_reward(before, non_vital=non_vital, equipment=equipment, outcome="defeat")
        assert term_r < 0.0
        total_units = round(shaped(START_VALUE, before) * 2000) + round(term_r * 2000)
        assert total_units == expected_total_scrap
        for reason in timeouts:
            floor_r = clear_terminal_reward(before, non_vital=non_vital, equipment=equipment, outcome=reason)
            assert floor_r <= term_r < 0.0
            floor_units = round(shaped(START_VALUE, before) * 2000) + round(floor_r * 2000)
            assert floor_units == min(IMMUTABLE_START_VALUE, equipment) - START_VALUE <= -307

    assert CLEAR_DEFEAT_CAP - START_VALUE == 1600

    # 3. Jumping into Fight-1 defeat (-198 scrap) strictly beats Beacon-1 900s timeout (-307 scrap).
    jump_rewards = [
        shaped(985, 982),  # jump spends 1 fuel (-3)
        shaped(982, 924),  # combat hull damage 30 -> 1 (-58)
        clear_terminal_reward(924, non_vital=787, equipment=678, outcome="defeat"),  # remaining vital (-137)
    ]
    timeout_rewards = [
        0.0,  # 900s peaceful wait at Beacon 1
        clear_terminal_reward(985, non_vital=790, equipment=678, outcome="out_of_limit:beacon"),
    ]
    assert sum(round(r * 2000) for r in jump_rewards) == -198
    assert sum(round(r * 2000) for r in timeout_rewards) == -307
    jump_gains, _ = two_chain(
        jump_rewards, [0.0] * 3, [False, True, True], [0, 60, 60], [True, False, False], clear_clock=True
    )
    timeout_gains, _ = two_chain(
        timeout_rewards, [0.0] * 2, [False, False], [54_000, 0], [False, False], clear_clock=True
    )
    assert jump_gains[0] == pytest.approx(-198 / 2000, abs=1e-12)
    assert timeout_gains[0] == pytest.approx(-307 / 2000, abs=1e-12)
    assert jump_gains[0] > timeout_gains[0]


class ClearCohortGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        if seed == 3:
            self.raw["player"]["rooms"].append(dict(self.raw["player"]["rooms"][0], id=2))
        return self.current()

    def do(self, action, _shown, _readings):
        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            # Map toggle (non-strategic), strategic jump (-1 fuel), two combat advances, peaceful O2 wait, victory.
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_short"
                self.frames += 15
                self.raw["sim_time"] += 15 / 60
                p["hull"] -= 4
            elif self.n == 4:
                assert action["type"] == "advance_short"
                self.frames += 105
                self.raw["sim_time"] += 105 / 60
                p["scrap"] += 40
                self.raw.pop("enemy")
                p["rooms"].extend([dict(p["rooms"][0], id=2), dict(p["rooms"][0], id=3)])
            elif self.n == 5:
                assert action["type"] == "advance_medium"
                self.frames += 120
                self.raw["sim_time"] += 2.0
                p["rooms"].append(dict(p["rooms"][0], id=4))
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)
        elif self.seed == 2:
            # Depleted-consumables defeat (S=775 < 790) after a strategic jump and combat.
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_short"
                self.frames += 60
                self.raw["sim_time"] += 1.0
                p["missiles"] -= 2
                p["hull"] = 4
            else:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                self.raw.update(gameover=True, victory=False)
        else:
            # Beacon-1 peaceful wait hitting the 15-minute beacon limit.
            assert action["type"] == "advance_event"
            if self.n == 1:
                self.frames += 1800
                self.raw["sim_time"] += 30.0
            else:
                self.frames += 52_200
                self.raw["sim_time"] += 870.0


def clear_cohort_factory(spec):
    return _worker.real_backend(spec, ClearCohortGame())


def test_clear_settlement_worker_cohort_matches_independent_oracle(monkeypatch):
    torch.manual_seed(20261215)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    class ScriptedNet(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                if (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif (seen.kinds[i] == self.schema.kind("enemy_ship")).any():
                    want = "advance_short"
                else:
                    rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                    want = {2: "open_map", 3: "advance_event", 4: "advance_medium", 5: "open_map"}[rooms]
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = ScriptedNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:clear_cohort_factory",
        )
        for seed in (1, 2, 3)
    ]
    captured = {}
    original_batch = Collector.batch

    def capture_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        result = original_batch(collector, **kwargs)
        captured["batch"] = result
        return result

    monkeypatch.setattr(Collector, "batch", capture_batch)
    settings = ppo.Settings(gamma=1, micro_chunk=64, entropy_pk_detached=True, separate_va_clip=True, epochs=1)
    timers = dict.fromkeys(STAGES, 0.0)
    rows = collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(7),
        decisions=2,
        episode_limit=2,
        timers=timers,
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(net, ppo.optimizers(net, 1e-4), b, settings, torch.Generator()),
        clear_settlement=True,
    )
    assert [r["outcome"] for r in sorted(rows, key=lambda r: r["seed"])] == [
        "victory",
        "defeat",
        "out_of_limit:beacon",
    ]
    traces, batch = captured["traces"], captured["batch"]
    assert (
        traces[1].outcome,
        traces[1].terminal_ship_value,
        traces[1].terminal_non_vital,
        traces[1].terminal_equipment,
    ) == (
        "victory",
        1014,
        827,
        718,
    )
    assert (
        traces[2].outcome,
        traces[2].terminal_ship_value,
        traces[2].terminal_non_vital,
        traces[2].terminal_equipment,
    ) == (
        "defeat",
        918,
        775,
        678,
    )
    assert (
        traces[3].outcome,
        traces[3].terminal_ship_value,
        traces[3].terminal_non_vital,
        traces[3].terminal_equipment,
    ) == (
        "out_of_limit:beacon",
        985,
        790,
        678,
    )

    # Independent hand-calculated oracle for clear-settlement actor gains and strategic commit counts.
    s1_actor = [0.0, -3 / 2000, -8 / 2000, 40 / 2000, 0.0, 1971 / 2000]
    s1_c3 = (0.95 ** (105 / 120)) * (40 + 1971) / 2000
    s1_c2 = (0.95 ** (15 / 120)) * (-8 / 2000 + s1_c3)
    s1_m1 = (-3 + 32 + 0.95 * 1971) / 2000
    s1_expected = [s1_m1, s1_m1, s1_c2, s1_c3, 1971 / 2000, 1971 / 2000]

    s2_actor = [0.0, -3 / 2000, -64 / 2000, -143 / 2000]
    s2_c3 = (0.95 ** (30 / 120)) * (-143 / 2000)
    s2_c2 = (0.95 ** (60 / 120)) * (-64 / 2000 + s2_c3)
    s2_m1 = (-3 - 64 - 143) / 2000
    s2_expected = [s2_m1, s2_m1, s2_c2, s2_c3]

    s3_actor = [0.0, -307 / 2000]
    s3_expected = [-307 / 2000, -307 / 2000]

    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_combat = np.empty(len(batch.picks), dtype=bool)
    for seed, expected_actor, expected_gains in (
        (1, s1_actor, s1_expected),
        (2, s2_actor, s2_expected),
        (3, s3_actor, s3_expected),
    ):
        tr = traces[seed]
        chain_gains, _ = two_chain(
            expected_actor, [0.0] * len(expected_actor), tr.combat, tr.frames, tr.strategic_commit, clear_clock=True
        )
        assert np.max(np.abs(np.array(chain_gains) - np.array(expected_gains))) <= 1e-12
        oracle_raw[tr.rows] = expected_gains
        oracle_combat[tr.rows] = tr.combat
        # Critic targets and batch.rewards remain on standard shaped potential rewards + macro_commit.
        _, expected_ta = two_chain(tr.rewards, tr.a, tr.combat, tr.frames, tr.macro_commit)
        _, expected_tb = two_chain(tr.rewards, tr.b, tr.combat, tr.frames, tr.macro_commit)
        assert batch.rewards[tr.rows].tolist() == pytest.approx(tr.rewards, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(expected_ta, abs=1e-6)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(expected_tb, abs=1e-6)

    assert sum(sum(t.macro_commit) for t in traces.values()) == 8
    assert batch.diagnostics["macro_commits"] == 2
    oracle_adv = np.empty_like(oracle_raw)
    for name, mask in (("combat", oracle_combat), ("macro", ~oracle_combat)):
        group = oracle_raw[mask]
        std = float(np.std(group))
        assert abs(batch.diagnostics[f"raw_{name}_adv_std"] - std) <= 1e-12
        oracle_adv[mask] = (group - np.mean(group)) / std
    assert np.max(np.abs(batch.advantage.numpy().astype(np.float64) - oracle_adv)) <= 1e-6


def test_clear_settlement_forgeries_and_flag_rejections(local_train, tmp_path, monkeypatch):
    # 0. Forged non-boolean strategic_commit on worker step reply is rejected by Collector.round.
    bundle = synthetic_bundle()
    ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
    orig_recv = ep.recv_step

    def forged_recv():
        after, reward, info = orig_recv()
        info["strategic_commit"] = 1
        return after, reward, info

    monkeypatch.setattr(ep, "recv_step", forged_recv)
    small_net = model.Net(ep._schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="invalid strategic commit"):
        collect_update(
            small_net,
            [ep],
            torch.Generator(),
            decisions=1,
            episode_limit=1,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
            update=lambda *_: None,
            clear_settlement=True,
        )
    # 1. Malformed pre-terminal ship states and outcomes in clear_terminal_reward.
    for before, non_vital, equipment, outcome in (
        (790, 790, 678, "defeat"),  # vital == 0 < 2
        (791, 790, 678, "defeat"),  # vital == 1 < 2
        (780, 790, 678, "victory"),  # vital < 0
        (985, 678, 679, "defeat"),  # equipment > non_vital
        (-1, 0, 0, "defeat"),
        (True, 0, 0, "defeat"),
        (985, False, 0, "defeat"),
        (985, 790, True, "defeat"),
        (985.0, 790, 678, "defeat"),
        (985, 790, 678, "surrendered"),
        (985, 790, 678, None),
    ):
        with pytest.raises(ValueError):
            clear_terminal_reward(before, non_vital=non_vital, equipment=equipment, outcome=outcome)

    # 2. Invalid flag combinations in fixed_actor_baseline, two_chain, Collector.batch and collect_update.
    for bad in (1, None, "true"):
        with pytest.raises(ValueError, match="clear settlement"):
            fixed_actor_baseline(False, None, clear_settlement=bad)
        with pytest.raises(ValueError, match="actor clock"):
            two_chain([0.0], [0.0], [False], [0], [False], clear_clock=bad)
    for zero, scrap, elapsed in ((True, None, False), (False, 195, False), (False, None, True), (1, None, False)):
        with pytest.raises(ValueError, match="clear settlement"):
            fixed_actor_baseline(zero, scrap, elapsed_actor=elapsed, clear_settlement=True)
    with pytest.raises(ValueError, match="actor clock"):
        two_chain([0.0], [0.0], [False], [0], [False], elapsed_actor=True, clear_clock=True)
    with pytest.raises(ValueError, match="inconsistent macro commit"):
        two_chain([0.0], [0.0], [True], [15], [True], clear_clock=True)
    with pytest.raises(ValueError, match="requires training"):
        collect_update(None, [], None, decisions=1, episode_limit=1, timers={}, on_wave=None, clear_settlement=True)

    # 3. Forged Trajectory settlement mismatch in Collector.batch(clear_settlement=True).
    collector = batch_collector(2)
    collector.traces[0] = Trajectory(
        rows=[0, 1],
        rewards=[10 / 2000, -10 / 2000],
        frames=[0, 0],
        combat=[False, False],
        macro_commit=[True, True],
        strategic_commit=[True, False],
        a=[0.0, 0.0],
        b=[0.0, 0.0],
        outcome="defeat",
        terminal_ship_value=985,  # Forged: intermediate +10/2000 means pre-terminal ship value was 995, not 985.
        terminal_non_vital=790,
        terminal_equipment=678,
    )
    with pytest.raises(ValueError, match="do not settle"):
        collector.batch(clear_settlement=True)
    collector.traces[0].terminal_ship_value = 995
    collector.traces[0].terminal_non_vital = 994  # vital == 1 < 2
    with pytest.raises(ValueError, match="invalid clear terminal reward"):
        collector.batch(clear_settlement=True)

    # 4. Runner eval rejection and resume mismatch rejections with clear "resume conditions changed: ..." errors.
    bundle = synthetic_bundle()
    runs, state = tmp_path / "runs", tmp_path / "state"
    state.mkdir()

    def launch(folder=state, **changes):
        args = SimpleNamespace(
            **(vars(local_train) | {"dry_run": True, "first": 1, "clear_settlement": True} | changes)
        )
        fullgame_runner._launch(args, runs, folder, "clean", bundle, bridge.local_command())

    launch()
    eval_state = tmp_path / "eval_state"
    eval_state.mkdir()
    with pytest.raises(ValueError, match="--clear-settlement requires train mode"):
        launch(folder=eval_state, name="eval-run", mode="eval", question="Q", checkpoint=state / "checkpoint.pt")
    for mismatch in (
        {"clear_settlement": False},
        {"clear_settlement": None, "zero_actor_baseline": True},
        {"clear_settlement": None, "zero_actor_baseline": False},
        {"clear_settlement": None, "actor_baseline_scrap": 195},
        {"clear_settlement": None, "elapsed_actor": True},
        {"clear_settlement": None, "elapsed_actor": False},
        {"clear_settlement": True, "zero_actor_baseline": True},
        {"clear_settlement": True, "actor_baseline_scrap": 195},
        {"clear_settlement": True, "elapsed_actor": True},
    ):
        with pytest.raises(ValueError, match=r"^resume conditions changed: "):
            launch(resume=True, episodes=2, **mismatch)


@pytest.mark.parametrize("target_kind", ["step", "done"])
@pytest.mark.parametrize(
    ("field", "expected_error"),
    [
        ("non_vital", r"worker (ship value|terminal breakdown) differs from visible episode history"),
        ("equipment_value", r"worker (ship value|terminal breakdown) differs from visible episode history"),
        ("ship_value", r"worker (ship value|terminal breakdown) differs from visible episode history"),
        ("strategic_commit", "worker commit classification differs from visible episode history"),
        ("macro_commit", "worker commit classification differs from visible episode history"),
    ],
)
def test_bridge_shadow_verifier_rejects_hijacked_worker_info_before_collector_and_picker(
    monkeypatch, target_kind, field, expected_error
):
    bundle = synthetic_bundle()
    ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
    net = model.Net(ep._schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    picker_before = [p.detach().clone() for p in net.picker()]
    receive = ep._readline
    real_verify = ep._fullgame_reply
    bridge_errors = []
    seen_step_replies = 0
    collector_received_hijacked = False
    update_called = False

    def mutate(info):
        if field in ("strategic_commit", "macro_commit"):
            info[field] = not info[field]
        else:
            info[field] = info.get(field, 985) + 10

    def hijacked_readline():
        nonlocal seen_step_replies
        message = receive()
        if message["type"] == "step":
            seen_step_replies += 1
        # seen_step_replies == 1 is the initial reset reply; seen_step_replies == 2 is the first step reply.
        if (target_kind == "step" and message["type"] == "step" and seen_step_replies == 2) or (
            target_kind == "done" and message["type"] == "done"
        ):
            mutate(message["info"])
        return message

    def spy_verify(msg, phase):
        try:
            return real_verify(msg, phase)
        except ValueError as exc:
            bridge_errors.append(exc)
            raise

    real_recv_step = ep.recv_step

    def guarded_recv_step():
        nonlocal collector_received_hijacked
        result = real_recv_step()
        if (target_kind == "step" and seen_step_replies >= 2) or (target_kind == "done" and result[0] is None):
            collector_received_hijacked = True
        return result

    def should_not_update(_batch):
        nonlocal update_called
        update_called = True

    monkeypatch.setattr(ep, "_readline", hijacked_readline)
    monkeypatch.setattr(ep, "_fullgame_reply", spy_verify)
    monkeypatch.setattr(ep, "recv_step", guarded_recv_step)

    with pytest.raises(bridge.BridgeFault, match=expected_error) as exc_info:
        collect_update(
            net,
            [ep],
            torch.Generator().manual_seed(3),
            decisions=4,
            episode_limit=1,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
            update=should_not_update,
            clear_settlement=True,
        )
    assert exc_info.value.error == "InvalidReply"
    assert len(bridge_errors) == 1 and exc_info.value.__cause__ is bridge_errors[0]
    assert isinstance(bridge_errors[0], ValueError)
    assert not collector_received_hijacked and not update_called
    assert all(torch.equal(before, after) for before, after in zip(picker_before, net.picker(), strict=True))


def test_bridge_frozen_done_and_direct_collector_terminal_ship_value_forgery(monkeypatch):
    bundle = synthetic_bundle()

    # 1. Genuine GameFrozen terminal step carries accepted=False and passes BridgeEpisode; forging accepted=True fails.
    class FreezeOnFirstStep(VoyageGame):
        def do(self, _action, _shown, _readings):
            raise GameFrozen("frozen choice")

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    spec = FullGameSpec(1, expose_hidden=False).to_dict() | {"prices": price_table(bundle)}
    frozen_game = _worker.real_backend(spec, FreezeOnFirstStep())
    try:
        first = frozen_game.start()
        terminal = frozen_game.step(first["offers"][0])
        assert terminal["type"] == "done" and terminal["reason"] == "game froze"
        assert terminal["info"]["accepted"] is False
        assert terminal["info"]["macro_commit"] is False and terminal["info"]["strategic_commit"] is False
    finally:
        frozen_game.close()

    with launch_test_episode(monkeypatch, bundle, 1, train=False) as ep:
        ep.reset()
        ep._last_offer = ep._last_offers[0]
        ep._prev_drone_parts = ep._obs["player"]["drone_parts"]
        ep._combat = combat_decision(ep._obs, ep._last_offer)
        ep._voyage.choosing(ep._obs, ep._last_offer)
        forged_frozen = copy.deepcopy(terminal)
        forged_frozen["info"]["accepted"] = True
        with pytest.raises(ValueError, match="invalid full-game action result"):
            ep._fullgame_reply(forged_frozen, "step")
        ep._fullgame_reply(copy.deepcopy(terminal), "step")

    # 2. Direct Collector forgery (bypassing BridgeEpisode) where info["ship_value"] disagrees with
    #    START_VALUE + sum(rewards[:-1]), or breakdown violates equipment <= non_vital / ship_value - non_vital >= 2.
    for mutation, expected in (
        (lambda info: info.__setitem__("ship_value", info["ship_value"] + 10), "terminal ship value differs"),
        (lambda info: info.__setitem__("equipment_value", info["non_vital"] + 1), "invalid terminal ship breakdown"),
        (lambda info: info.__setitem__("non_vital", info["ship_value"] - 1), "invalid terminal ship breakdown"),
        (lambda info: info.__setitem__("non_vital", True), "nonnegative integer"),
    ):
        ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
        net = model.Net(ep._schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        picker_before = [p.detach().clone() for p in net.picker()]
        orig_recv = ep.recv_step
        update_called = False

        def forged_terminal_recv(orig=orig_recv, mutate_fn=mutation):
            after, reward, info = orig()
            if after is None:
                mutate_fn(info)
            return after, reward, info

        def no_update(_batch):
            nonlocal update_called
            update_called = True

        monkeypatch.setattr(ep, "recv_step", forged_terminal_recv)
        with pytest.raises(ValueError, match=expected):
            collect_update(
                net,
                [ep],
                torch.Generator().manual_seed(5),
                decisions=4,
                episode_limit=1,
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=no_update,
            )
        assert not update_called
        assert all(torch.equal(before, after) for before, after in zip(picker_before, net.picker(), strict=True))


def _bout_obs(*, p_hull=30, p_max=30, jumping=False, intruder=False, enemy=None):
    return {
        "player": {
            "hull": p_hull,
            "max_hull": p_max,
            "jumping": jumping,
            "intruder_alert": intruder,
        },
        "enemy": enemy,
    }


def _bout_enemy(*, hull=10, max_hull=10, hostile=True, destroyed=False, jumping=False):
    return {
        "hull": hull,
        "max_hull": max_hull,
        "hostile": hostile,
        "destroyed": destroyed,
        "jumping": jumping,
    }


def test_state_combat_and_equip_terminal_reward_algebra():
    assert EQUIP_DEFEAT_CAP == 2278 and TIMEOUT_PENALTY_SCRAP == 307
    peaceful = _bout_obs()
    hostile = _bout_obs(enemy=_bout_enemy())
    boarders = _bout_obs(intruder=True)
    fleeing = _bout_obs(jumping=True, intruder=True, enemy=_bout_enemy())
    surrendered = _bout_obs(enemy=_bout_enemy(hostile=False))
    wreck = _bout_obs(enemy=_bout_enemy(destroyed=True))

    assert not state_combat(peaceful)
    assert state_combat(hostile)
    assert state_combat(boarders)
    assert not state_combat(fleeing)
    assert not state_combat(surrendered)
    assert not state_combat(wreck)

    # state_combat depends strictly on obs alone: even open_map / jump / store_open cannot flip it.
    hostile_with_ui = copy.deepcopy(hostile) | {"map": {"open": True}, "shop": {"open": False}}
    for act in candidates.ORDER:
        req = {"type": candidates.TYPES.get(act, act)}
        assert state_combat(hostile_with_ui) is True
        assert state_combat(peaceful | {"map": {"open": False}}) is False
        assert req["type"]  # action never enters state_combat

    for bad_obs in (
        _bout_obs(jumping=1),
        _bout_obs(intruder=None),
        _bout_obs(enemy=_bout_enemy(hostile=1)),
        _bout_obs(enemy=_bout_enemy(destroyed="no")),
    ):
        with pytest.raises(ValueError, match="boolean"):
            state_combat(bad_obs)

    timeouts = ("stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze")
    for e_seq, expected_defeat_units in (
        ([678, 678, 678], 0),  # spending fuel/missiles leaves equipment at 678 -> 0 defeat penalty
        ([678, 718, 838], 838 - 678),  # scrap + weapon upgrades persist on defeat
        ([678, 550, 500], 500 - 678),  # selling starting weapon settles negative
        ([678, 1500, 2278], 1600),  # exact cap boundary (+0.8)
        ([678, 1900, 2600], 1600),  # above EQUIP_DEFEAT_CAP caps at +1600/2000 = +0.8
        ([678], 0),  # single-decision episode (T=1)
    ):
        term_e = e_seq[-1]
        win_r = equip_step_rewards(e_seq, term_e, "victory")
        assert sum(round(r * 2000) for r in win_r) == 2000
        assert sum(win_r) == pytest.approx(1.0)

        def_r = equip_step_rewards(e_seq, term_e, "defeat")
        assert sum(round(r * 2000) for r in def_r) == expected_defeat_units

        for reason in timeouts:
            to_r = equip_step_rewards(e_seq, term_e, reason)
            expected_to = min(IMMUTABLE_START_VALUE, term_e) - START_VALUE
            assert expected_to <= -307
            assert sum(round(r * 2000) for r in to_r) == expected_to

    for bad_e, bad_out in ((-1, "defeat"), (True, "defeat"), (678.0, "defeat"), (678, "surrendered"), (678, None)):
        with pytest.raises(ValueError):
            equip_terminal_reward(bad_e, outcome=bad_out)


def test_bout_tracker_all_outcomes_and_transitions():
    # 1. Ship win by destruction (including negative hull on destroyed ship).
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=30), 0)
    bt.step({"type": "jump"}, True, _bout_obs(p_hull=30, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
    bt.step({"type": "advance_short"}, True, _bout_obs(p_hull=24, enemy=_bout_enemy(hull=4, max_hull=10)), 1)
    bt.step(
        {"type": "advance_short"},
        True,
        _bout_obs(p_hull=24, enemy=_bout_enemy(hull=-1, max_hull=10, destroyed=True)),
        1,
    )
    bouts = bt.finish({"type": "wait"}, True, "victory", terminal_player_hull=24, terminal_enemy_hull=0)
    assert len(bouts) == 1
    assert bouts[0]["start"] == 1 and bouts[0]["end"] == 2 and bouts[0]["outcome"] == "won"
    assert bouts[0]["c2_reward"] == pytest.approx(1.0 - 0.5 * (6 / 30))

    # 2. Ship win by surrender (hostile=False, destroyed=False, jumping=False).
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=20, p_max=30, enemy=_bout_enemy(hull=8, max_hull=8)), 1)
    bt.step(
        {"type": "choose"},
        True,
        _bout_obs(p_hull=17, p_max=30, enemy=_bout_enemy(hull=2, max_hull=8, hostile=False)),
        1,
    )
    bouts = bt.finish({"type": "wait"}, True, "victory", terminal_player_hull=17, terminal_enemy_hull=2)
    assert len(bouts) == 1 and bouts[0]["outcome"] == "won"
    assert bouts[0]["c2_reward"] == pytest.approx(1.0 - 0.5 * (3 / 30))

    # 3. gotaway: enemy.jumping=True AND destroyed=True -> 0.0 (NOT win!), and enemy=None -> 0.0.
    for next_en in (_bout_enemy(hull=0, max_hull=10, destroyed=True, jumping=True), None):
        bt = BoutTracker()
        bt.observe(_bout_obs(p_hull=30, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
        bt.step({"type": "advance_medium"}, True, _bout_obs(p_hull=25, enemy=next_en), 1)
        bouts = bt.finish({"type": "wait"}, True, "defeat", terminal_player_hull=0, terminal_enemy_hull=None)
        assert len(bouts) == 1
        assert bouts[0]["outcome"] == "gotaway" and bouts[0]["c2_reward"] == 0.0

    # 4. jumped_away (-1.0): refused jump keeps bout open; accepted jump closes bout with -1.0.
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=30, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
    bt.step({"type": "jump"}, False, _bout_obs(p_hull=28, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
    assert bt.open_bout is not None
    bt.step({"type": "open_map"}, True, _bout_obs(p_hull=28, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
    bt.step({"type": "jump"}, True, _bout_obs(p_hull=28, jumping=True, enemy=_bout_enemy(hull=10, max_hull=10)), 1)
    assert bt.open_bout is None
    bouts = bt.finish({"type": "advance_short"}, True, "defeat", terminal_player_hull=0, terminal_enemy_hull=10)
    assert len(bouts) == 1
    assert (bouts[0]["start"], bouts[0]["end"], bouts[0]["outcome"], bouts[0]["c2_reward"]) == (
        0,
        2,
        "jumped_away",
        -1.0,
    )

    # 5. Terminal defeat partial hull credit in ship fight, -1.0 in boarder bout, victory & timeouts.
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=15, enemy=_bout_enemy(hull=10, max_hull=12)), 2)
    bouts = bt.finish({"type": "advance_short"}, True, "defeat", terminal_player_hull=0, terminal_enemy_hull=4)
    assert bouts[0]["outcome"] == "defeat"
    assert bouts[0]["c2_reward"] == pytest.approx(-1.0 + 0.5 * (6 / 12))

    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=15, intruder=True), 0)
    bouts = bt.finish({"type": "advance_short"}, True, "defeat", terminal_player_hull=15, terminal_enemy_hull=None)
    assert bouts[0]["outcome"] == "defeat" and bouts[0]["c2_reward"] == -1.0 and bouts[0]["has_ship"] is False

    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=20, enemy=_bout_enemy(hull=20, max_hull=20)), 8)
    bouts = bt.finish({"type": "advance_short"}, True, "victory", terminal_player_hull=14, terminal_enemy_hull=0)
    assert bouts[0]["outcome"] == "won" and bouts[0]["c2_reward"] == pytest.approx(1.0 - 0.5 * (6 / 30))

    for reason in ("out_of_limit:beacon", "out_of_limit:run", "stalled", "game froze"):
        bt = BoutTracker()
        bt.observe(_bout_obs(p_hull=25, enemy=_bout_enemy(hull=8, max_hull=10)), 1)
        frozen = reason == "game froze"
        bouts = bt.finish(
            {"type": "advance_short"},
            not frozen,
            reason,
            terminal_player_hull=None if frozen else 25,
            terminal_enemy_hull=None if frozen else 2,
        )
        assert bouts[0]["outcome"] == "timeout" and bouts[0]["c2_reward"] == -1.0

    # 6. Boarder-only bout cleared, and boarder-only bout promoted mid-bout to ship bout.
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=24, intruder=True), 0)
    bt.step({"type": "advance_short"}, True, _bout_obs(p_hull=21, intruder=False), 0)
    bouts = bt.finish({"type": "wait"}, True, "victory", terminal_player_hull=21, terminal_enemy_hull=None)
    assert len(bouts) == 1 and bouts[0]["has_ship"] is False and bouts[0]["outcome"] == "won"
    assert bouts[0]["c2_reward"] == pytest.approx(1.0 - 0.5 * (3 / 30))

    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=24, intruder=True), 0)
    bt.step({"type": "choose"}, True, _bout_obs(p_hull=24, intruder=True, enemy=_bout_enemy(hull=8, max_hull=8)), 3)
    assert bt.open_bout["has_ship"] is True and bt.open_bout["fight_number"] == 3
    bouts = bt.finish({"type": "advance_short"}, True, "defeat", terminal_player_hull=0, terminal_enemy_hull=2)
    assert len(bouts) == 1 and bouts[0]["c2_reward"] == pytest.approx(-1.0 + 0.5 * (6 / 8))

    # 7. Immediate opponent swap (fight_number 1 -> 2) and ship destroyed with lingering boarders.
    bt = BoutTracker()
    bt.observe(_bout_obs(p_hull=30, enemy=_bout_enemy(hull=8, max_hull=8)), 1)
    bt.step({"type": "choose"}, True, _bout_obs(p_hull=28, enemy=_bout_enemy(hull=12, max_hull=12)), 2)
    bt.step(
        {"type": "advance_short"},
        True,
        _bout_obs(p_hull=22, intruder=True, enemy=_bout_enemy(hull=0, max_hull=12, destroyed=True)),
        2,
    )
    bt.step(
        {"type": "advance_short"},
        True,
        _bout_obs(p_hull=22, intruder=False, enemy=_bout_enemy(hull=0, max_hull=12, destroyed=True)),
        2,
    )
    bouts = bt.finish({"type": "wait"}, True, "victory", terminal_player_hull=22, terminal_enemy_hull=0)
    assert [(b["start"], b["end"], b["has_ship"], b["fight_number"], b["outcome"]) for b in bouts] == [
        (0, 0, True, 1, "gotaway"),
        (1, 1, True, 2, "won"),
        (2, 2, False, None, "won"),
    ]
    assert bouts[0]["c2_reward"] == 0.0
    assert bouts[1]["c2_reward"] == pytest.approx(1.0 - 0.5 * (6 / 30))
    assert bouts[2]["c2_reward"] == 1.0

    assert bouts_equal(bouts, copy.deepcopy(bouts))
    assert not bouts_equal(tuple(bouts), bouts)
    neg_zero = copy.deepcopy(bouts)
    neg_zero[0]["c2_reward"] = -0.0
    assert not bouts_equal(neg_zero, bouts)
    int_rew = copy.deepcopy(bouts)
    int_rew[2]["c2_reward"] = 1
    assert not bouts_equal(int_rew, bouts)
    with pytest.raises(ValueError, match="bout outcome or reward"):
        validate_bouts(neg_zero, bt._state_combat)


def test_bout_chains_invariants_and_adversarial_loopholes_p1_to_p4():
    # Synthetic multi-fight trajectory:
    # t=0: macro jump (-1 fuel, E=678)
    # t=1..2: fight 1 won (c2=+0.9, drops +30 scrap at t=2 -> E=708)
    # t=3: macro upgrade (-20 scrap -> +20 system, E=708, strategic_commit=True)
    # t=4: macro jump (-1 fuel, E=708, strategic_commit=True)
    # t=5..6: fight 2 defeat (c2=-0.75, terminal defeat settles E=708 -> +30/2000 net macro)
    e_seq = [678, 678, 678, 708, 708, 708, 708]
    eq_r = equip_step_rewards(e_seq, 708, "defeat")
    assert [round(r * 2000) for r in eq_r] == [0, 0, 30, 0, 0, 0, 0]
    sc = [False, True, True, False, False, True, True]
    ssc = [True, False, False, True, True, False, False]
    bouts = [
        {"start": 1, "end": 2, "c2_reward": 0.9},
        {"start": 5, "end": 6, "c2_reward": -0.75},
    ]
    est = [0.01, 0.2, 0.4, 0.02, 0.005, -0.1, -0.3]
    gains, targets = bout_chains(bouts, eq_r, est, sc, ssc)
    assert targets[1] == targets[2] == pytest.approx(0.9)
    assert targets[5] == targets[6] == pytest.approx(-0.75)
    assert gains[1] == pytest.approx(0.9 - 0.2) and gains[2] == pytest.approx(0.9 - 0.4)
    assert gains[5] == pytest.approx(-0.75 - (-0.1)) and gains[6] == pytest.approx(-0.75 - (-0.3))
    # Macro backward GAE:
    # t=4: folded=0, next_macro=0 -> g4 = 0 + 0 - 0.005 = -0.005
    # t=3: folded=0, next_macro=0.005 -> g3 = (0 + 0.005 - 0.02) + 0.95 * (-0.005)
    # t=0: folded=30/2000, next_macro=0.02 -> g0 = (30/2000 + 0.02 - 0.01) + 0.95 * g3
    g4 = -0.005
    g3 = (0.005 - 0.02) + 0.95 * g4
    g0 = (30 / 2000 + 0.02 - 0.01) + 0.95 * g3
    assert (gains[0], gains[3], gains[4]) == pytest.approx((g0, g3, g4), abs=1e-12)
    assert (targets[0], targets[3], targets[4]) == pytest.approx((g0 + 0.01, g3 + 0.02, g4 + 0.005), abs=1e-12)

    # P1 (1,000 advance_frame spam in losing fight) & P4 (800s = 400 advance_medium stall in losing/winning fight):
    for injected_steps in (1000, 400):
        for outcome_reward in (-0.8, 0.85):
            base_g, _ = bout_chains(
                [{"start": 1, "end": 2, "c2_reward": outcome_reward}],
                [0.0, 0.0, 0.0],
                [0.0, -0.15, -0.15],
                [False, True, True],
                [True, False, False],
            )
            spammed_g, _ = bout_chains(
                [{"start": 1, "end": 2 + injected_steps, "c2_reward": outcome_reward}],
                [0.0] * (3 + injected_steps),
                [0.0, *([-0.15] * (2 + injected_steps))],
                [False, *([True] * (2 + injected_steps))],
                [True, *([False] * (2 + injected_steps))],
            )
            assert spammed_g[1] - base_g[1] == 0.0

    # P2 (890s peaceful wait at Beacon 1 gives exact 0.000 shift; crossing 900s beacon limit settles to -307/2000):
    base_m, _ = bout_chains([], [0.0, 30 / 2000], [0.02, 0.01], [False, False], [True, True])
    waited_m, _ = bout_chains(
        [],
        [*([0.0] * 30), 0.0, 30 / 2000],
        [*([0.02] * 31), 0.01],
        [False] * 32,
        [*([False] * 30), True, True],
    )
    assert waited_m[0] - base_m[0] == 0.0 and waited_m[30] - base_m[0] == 0.0
    timeout_eq = equip_step_rewards([678, 678], 678, "out_of_limit:beacon")
    timeout_m, _ = bout_chains([], timeout_eq, [0.0, 0.0], [False, False], [False, False])
    assert timeout_m == [-307 / 2000, -307 / 2000]

    # P3 (At the exact same hostile combat observation, staying and winning strictly beats open_map/jump fleeing):
    v_combat_here = -0.12
    flee_g, _ = bout_chains(
        [{"start": 1, "end": 2, "c2_reward": -1.0}],
        [0.0, 0.0, 0.0],
        [0.0, v_combat_here, v_combat_here],
        [False, True, True],
        [True, False, False],
    )
    win_g, _ = bout_chains(
        [{"start": 1, "end": 2, "c2_reward": 0.9}],
        [0.0, 0.0, 20 / 2000],
        [0.0, v_combat_here, v_combat_here],
        [False, True, True],
        [True, False, False],
    )
    assert win_g[2] - flee_g[2] == pytest.approx(1.9) and win_g[2] > 0 > flee_g[2]

    # Strict invariant rejections in bout_chains.
    for bad_bouts, bad_sc, bad_ssc, match in (
        (
            [{"start": 1, "end": 2, "c2_reward": 0.5}, {"start": 2, "end": 2, "c2_reward": 0.5}],
            [False, True, True],
            [False] * 3,
            "ordered, disjoint",
        ),
        (
            [{"start": 2, "end": 2, "c2_reward": 0.5}, {"start": 0, "end": 0, "c2_reward": 0.5}],
            [True, False, True],
            [False] * 3,
            "ordered, disjoint",
        ),
        ([{"start": 0, "end": 1, "c2_reward": 0.5}], [True, True, True], [False] * 3, "not covered"),
        ([{"start": 0, "end": 1, "c2_reward": 0.5}], [True, False, False], [False] * 3, "non-combat state"),
        ([{"start": 0, "end": 0, "c2_reward": 1.5}], [True, False, False], [False] * 3, "invalid minimal bout"),
        (
            [{"start": 0, "end": 0, "c2_reward": 0.5}],
            [True, False, False],
            [True, False, False],
            "inconsistent state strategic commit",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            bout_chains(bad_bouts, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], bad_sc, bad_ssc)


def test_clear1_real_trajectory_replay_with_bout_tracker_and_bout_chains():
    from ftlenv import seeds as seed_alloc
    from ftlenv.game import result_name

    cohort_dir = Path("/tmp/clear1_train_cohorts/fg-hard-next-clear1-train-cohort-1")
    data_candidates = (
        Path(__file__).resolve().parents[1] / "data",
    )
    data_dir = next((cand for cand in data_candidates if (cand / "weapons.json").is_file()), None)
    if not cohort_dir.is_dir() or data_dir is None:
        pytest.skip("/tmp/clear1_train_cohorts or extracted data tables are not present on this machine")

    bundle = priors.build_bundle(data_dir)
    prices = price_table(bundle)
    record_paths = sorted(cohort_dir.glob("*.jsonl.gz"))
    assert len(record_paths) == 8

    total_bouts = 0
    total_flee = 0
    for path in record_paths:
        seed = int(path.name.removesuffix(".jsonl.gz"))
        assert seed_alloc.kind(seed) == ("learning", None), f"Principle 7: seed {seed} must be a learning seed"
        decs = []
        terminal_raw = None
        summary = None
        fight_no = 0
        fight_nos = []
        active_fight_ended = True
        for obj in kinds.rows(path):
            if "events" in obj:
                for ev in obj["events"]:
                    if ev[0] == "status" and ev[3] and ev[4] and not ev[5] and active_fight_ended:
                        fight_no += 1
                        active_fight_ended = False
                    elif ev[0] in ("jump", "outcome") or (ev[0] == "status" and (not ev[3] or not ev[4] or ev[5])):
                        active_fight_ended = True
            elif "n" in obj:
                decs.append(obj)
                fight_nos.append(fight_no)
            elif "terminal" in obj:
                terminal_raw = obj["terminal"]
            elif "summary" in obj:
                summary = obj["summary"]

        assert summary is not None and len(decs) == summary["decisions"] > 0
        outcome = result_name(summary)
        voyage = Voyage(prices)
        tracker = BoutTracker()
        obs_seq, equip_seq, sc_seq, ssc_seq, act_seq, ok_seq = [], [], [], [], [], []
        prev_ok = True
        for idx, (d, f_no) in enumerate(zip(decs, fight_nos, strict=True)):
            obs = visible.mask(d["raw"], d["heard"], d["asking"])
            assert visible.digest(obs) == d["seen"]
            voyage.observe(obs, accepted=prev_ok)
            equip_seq.append(voyage.previous_equipment)
            if idx == 0:
                tracker.observe(obs, f_no)
            else:
                tracker.step(act_seq[-1], ok_seq[-1], obs, f_no)
            (act,) = d["actions"]
            ok = bool("freeze" not in d and d["results"] and d["results"][0]["ok"])
            voyage.choosing(obs, act)
            obs_seq.append(obs)
            sc_seq.append(state_combat(obs))
            act_seq.append(act)
            ok_seq.append(ok)
            prev_ok = ok

        for idx in range(len(decs)):
            spent = (
                idx + 1 < len(decs)
                and obs_seq[idx + 1]["player"]["drone_parts"] < obs_seq[idx]["player"]["drone_parts"]
            )
            ssc_seq.append(
                (not sc_seq[idx]) and strategic_macro_commit(act_seq[idx], ok_seq[idx], spent_drone_part=spent)
            )

        if outcome == "game froze":
            t_p_hull = t_e_hull = None
        else:
            assert terminal_raw is not None
            term_obs = visible.mask(terminal_raw)
            t_p_hull = max(0, int(term_obs["player"]["hull"]))
            t_e_hull = (
                None
                if term_obs["enemy"] is None
                else (0 if term_obs["enemy"]["destroyed"] else max(0, int(term_obs["enemy"]["hull"])))
            )

        bouts = tracker.finish(
            act_seq[-1],
            ok_seq[-1],
            outcome,
            terminal_player_hull=t_p_hull,
            terminal_enemy_hull=t_e_hull,
        )
        validate_bouts(bouts, sc_seq)
        eq_rewards = equip_step_rewards(equip_seq, voyage.previous_equipment, outcome)
        gains, targets = bout_chains(bouts, eq_rewards, [0.0] * len(decs), sc_seq, ssc_seq)
        assert gains == targets

        # P2 on real Beacon-0 peaceful start: 50 peaceful waits shift gain by exact 0.0.
        assert sc_seq[0] is False
        padded_bouts = [dict(b, start=b["start"] + 50, end=b["end"] + 50) for b in bouts]
        padded_gains, _ = bout_chains(
            padded_bouts,
            [*([0.0] * 50), *eq_rewards],
            [0.0] * (len(decs) + 50),
            [*([False] * 50), *sc_seq],
            [*([False] * 50), *ssc_seq],
        )
        assert padded_gains[0] - gains[0] == 0.0 and padded_gains[50] - gains[0] == 0.0

        for i, b in enumerate(bouts):
            total_bouts += 1
            if b["outcome"] == "jumped_away":
                total_flee += 1
                assert gains[b["end"]] == -1.0
            for k in range(b["start"], b["end"] + 1):
                assert gains[k] == b["c2_reward"]
            # P1 & P4 on real bout i: 1,000 1-frame spam or 400-step stall shifts bout combat gain by exact 0.0.
            at = b["start"]
            shifted = [
                dict(other, end=other["end"] + 1000)
                if j == i
                else (dict(other, start=other["start"] + 1000, end=other["end"] + 1000) if j > i else other)
                for j, other in enumerate(bouts)
            ]
            spammed_g, _ = bout_chains(
                shifted,
                [*eq_rewards[: at + 1], *([0.0] * 1000), *eq_rewards[at + 1 :]],
                [0.0] * (len(decs) + 1000),
                [*sc_seq[: at + 1], *([True] * 1000), *sc_seq[at + 1 :]],
                [*ssc_seq[: at + 1], *([False] * 1000), *ssc_seq[at + 1 :]],
            )
            assert spammed_g[at] - gains[at] == 0.0
            # P3 on real bout i: counterfactual win strictly beats fleeing by >= +1.5 raw advantage.
            cf_flee = [
                dict(other, outcome="jumped_away", c2_reward=-1.0) if j == i else other for j, other in enumerate(bouts)
            ]
            cf_win = [dict(other, outcome="won", c2_reward=0.75) if j == i else other for j, other in enumerate(bouts)]
            g_flee, _ = bout_chains(cf_flee, eq_rewards, [0.0] * len(decs), sc_seq, ssc_seq)
            g_win, _ = bout_chains(cf_win, eq_rewards, [0.0] * len(decs), sc_seq, ssc_seq)
            assert g_win[b["end"]] - g_flee[b["end"]] == pytest.approx(1.75)
    assert total_bouts >= 8


def test_bridge_shadow_verifier_rejects_forged_bout_fields_and_bouts(monkeypatch):
    bundle = synthetic_bundle()

    def run_hijacked(target_kind, mutator, expected_match):
        ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
        net = model.Net(ep._schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
        picker_before = [p.detach().clone() for p in net.picker()]
        receive = ep._readline
        step_replies = 0
        collector_saw = False
        updated = False

        def hijacked_readline():
            nonlocal step_replies
            msg = receive()
            if msg["type"] == "step":
                step_replies += 1
            if (target_kind == "step" and msg["type"] == "step" and step_replies == 2) or (
                target_kind == "done" and msg["type"] == "done"
            ):
                mutator(msg["info"])
            return msg

        real_recv_step = ep.recv_step

        def guarded_recv():
            nonlocal collector_saw
            res = real_recv_step()
            if (target_kind == "step" and step_replies >= 2) or (target_kind == "done" and res[0] is None):
                collector_saw = True
            return res

        def no_update(_b):
            nonlocal updated
            updated = True

        monkeypatch.setattr(ep, "_readline", hijacked_readline)
        monkeypatch.setattr(ep, "recv_step", guarded_recv)
        with pytest.raises(bridge.BridgeFault, match=expected_match) as exc_info:
            collect_update(
                net,
                [ep],
                torch.Generator().manual_seed(3),
                decisions=4,
                episode_limit=1,
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=no_update,
            )
        assert exc_info.value.error == "InvalidReply"
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert not collector_saw and not updated
        assert all(torch.equal(a, b) for a, b in zip(picker_before, net.picker(), strict=True))

    run_hijacked("step", lambda info: info.__setitem__("state_combat", not info["state_combat"]), "state combat")
    run_hijacked(
        "step",
        lambda info: info.__setitem__("state_strategic_commit", not info["state_strategic_commit"]),
        "commit classification",
    )
    run_hijacked("step", lambda info: info.__setitem__("equipment_value", info["equipment_value"] + 5), "ship value")
    run_hijacked("done", lambda info: info.__setitem__("state_combat", not info["state_combat"]), "state combat")
    run_hijacked(
        "done",
        lambda info: info.__setitem__("state_strategic_commit", not info["state_strategic_commit"]),
        "commit classification",
    )
    run_hijacked(
        "done", lambda info: info.__setitem__("equipment_value", info["equipment_value"] + 5), "terminal breakdown"
    )
    run_hijacked("done", lambda info: info.__setitem__("terminal_player_hull", None), "terminal player hull")
    run_hijacked("done", lambda info: info.__setitem__("terminal_player_hull", -1), "terminal player hull")
    run_hijacked("done", lambda info: info.__setitem__("terminal_player_hull", 31), "terminal player hull")
    run_hijacked("done", lambda info: info.__setitem__("terminal_enemy_hull", -1), "terminal enemy hull")
    run_hijacked("done", lambda info: info.__setitem__("terminal_enemy_hull", True), "terminal enemy hull")
    run_hijacked("done", lambda info: info.__setitem__("bouts", []), "not covered")
    run_hijacked(
        "done",
        lambda info: info["bouts"][0].__setitem__("c2_reward", 0.5),
        r"bout reward out of bounds|worker bouts differ",
    )
    run_hijacked(
        "done",
        lambda info: info["bouts"][0].__setitem__("c2_reward", 0),
        "worker bouts differ",
    )

    # Also test active ship-fight defeat with forged None / > max_hull enemy hull, and timeout 0 hull.
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    for seed, forged_info, expected_match in (
        (2, {"terminal_enemy_hull": None}, "missing terminal enemy hull"),
        (2, {"terminal_enemy_hull": 99}, "exceeds active opponent max_hull"),
        (3, {"terminal_player_hull": 0}, "positive terminal player hull"),
    ):
        with bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=False),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:clear_cohort_factory",
        ) as ep:
            ep.reset()
            while True:
                want = (
                    "advance_event"
                    if seed == 3
                    else (
                        "open_map"
                        if ep._obs["enemy"] is None and not ep._obs["map"]["open"]
                        else ("jump" if ep._obs["map"]["open"] else "advance_short")
                    )
                )
                pick = next(i for i, o in enumerate(ep._last_offers) if o["type"] == want)
                if (seed == 2 and ep._obs["player"]["hull"] == 4) or (seed == 3 and ep._obs["time"] >= 30.0):
                    ep._last_offer = ep._last_offers[pick]
                    ep._prev_drone_parts = ep._obs["player"]["drone_parts"]
                    ep._combat = combat_decision(ep._obs, ep._last_offer)
                    ep._voyage.choosing(ep._obs, ep._last_offer)
                    ep._write({"cmd": "step", "pick": pick})
                    raw_done = ep._readline()
                    assert raw_done["type"] == "done"
                    bad_done = copy.deepcopy(raw_done)
                    bad_done["info"].update(forged_info)
                    with pytest.raises(ValueError, match=expected_match):
                        ep._fullgame_reply(bad_done, "step")
                    break
                ep.step(pick)


class BoutCohortGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        if seed == 2:
            p = self.raw["player"]
            p["rooms"].extend([dict(p["rooms"][0], id=10 + k) for k in range(3)])
        elif seed == 3:
            self.raw["player"]["rooms"].append(dict(self.raw["player"]["rooms"][0], id=2))
        return self.current()

    def do(self, action, _shown, _readings):
        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            # Seed 1: open_map -> jump -> fight 1 spends 2 missiles, loses 6 hull, wins (+40) -> victory.
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["missiles"] -= 2
                p["hull"] -= 6
            elif self.n == 4:
                assert action["type"] == "advance_short"
                self.frames += 60
                self.raw["sim_time"] += 1.0
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
                p["rooms"].extend([dict(p["rooms"][0], id=2), dict(p["rooms"][0], id=3)])
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)
        elif self.seed == 2:
            # Seed 2: open_map -> jump -> hostile fight: open_map in combat -> jump away (-1.0) -> 2nd fight defeat!
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 4:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
                self.raw["enemy"]["hull"] = 10
                self.raw["enemy"]["max_hull"] = 10
            else:
                assert action["type"] == "advance_short"
                self.frames += 45
                self.raw["sim_time"] += 0.75
                self.raw["enemy"]["hull"] = 6
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            # Seed 3: peaceful Beacon-1 timeout.
            assert action["type"] == "advance_event"
            if self.n == 1:
                self.frames += 1800
                self.raw["sim_time"] += 30.0
            else:
                self.frames += 52_200
                self.raw["sim_time"] += 870.0


def bout_cohort_factory(spec):
    return _worker.real_backend(spec, BoutCohortGame())


def _build_split_net(bundle, schema, *, width=16, layers=1, heads=2):
    net = model.Net(schema, width=width, layers=layers, heads=heads, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    return net


def test_bout_settlement_end_to_end_cohort_and_runner_resume(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(20261215)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    class RoutingSplitNet(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                ps = seen.present[i] & (seen.kinds[i] == self.player_ship_kind)
                fuel_slot = self.schema.fields[self.player_ship_kind].index("fuel")
                fuel = float(seen.values[i, ps, fuel_slot][0].item())
                if (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat:
                    want = "open_map" if (rooms == 5 and fuel == 15.0) else "advance_short"
                else:
                    want = "advance_event" if rooms == 3 else "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingSplitNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:bout_cohort_factory",
        )
        for seed in (1, 2, 3)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["collector"] = collector
        captured["packed_frames"] = list(collector.frames)
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    settings = ppo.Settings(
        rate=3e-5,
        grader_rate=3e-4,
        gamma=1.0,
        lam=0.95,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
        epochs=1,
    )
    rows = collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(11),
        decisions=2,
        episode_limit=2,
        timers=dict.fromkeys(STAGES, 0.0),
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(
            net, ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate), b, settings, torch.Generator()
        ),
        bout_settlement=True,
    )
    assert [r["outcome"] for r in sorted(rows, key=lambda r: r["seed"])] == [
        "victory",
        "defeat",
        "out_of_limit:beacon",
    ]
    traces, batch = captured["traces"], captured["batch"]
    assert batch.diagnostics["bouts"] == 3
    assert (
        batch.diagnostics["macro_commits"] == 2
    )  # Seed 1 initial jump + Seed 2 initial jump (mid-combat jump is combat!)

    # Seed 1: bout [2..3] won with 24/30 hull -> c2 = 1.0 - 0.5 * (6/30) = 0.90 (2 missiles spent do NOT penalize!).
    assert [(b["start"], b["end"], b["outcome"], b["c2_reward"]) for b in traces[1].bouts] == [(2, 3, "won", 0.9)]
    # Seed 2: mid-combat open_map (t=2) and jump (t=3) STAY in state_combat == True -> bout [2..3] jumped_away (-1.0),
    # followed by bout [4..4] defeat with enemy hull 10 -> 6 (-1.0 + 0.5 * 4/10 = -0.80)!
    assert traces[2].state_combat == [False, False, True, True, True]
    assert traces[2].combat == [False, False, False, False, True]  # legacy action-dependent mask misrouted t=2,3!
    assert [(b["start"], b["end"], b["outcome"], b["c2_reward"]) for b in traces[2].bouts] == [
        (2, 3, "jumped_away", -1.0),
        (4, 4, "defeat", -0.8),
    ]
    assert traces[3].bouts == []

    # At u=1 (zero-init split critic), tr.a == tr.b == 0.0 everywhere, so target_a == target_b == raw bout_chains gain!
    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch.picks), dtype=bool)
    for seed in (1, 2, 3):
        tr = traces[seed]
        assert all(v == 0.0 for v in (*tr.a, *tr.b))
        eq_r = equip_step_rewards(tr.equipment, tr.terminal_equipment, tr.outcome)
        g_ep, t_ep = bout_chains(tr.bouts, eq_r, [0.0] * len(eq_r), tr.state_combat, tr.state_strategic_commit)
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)

    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        sd = float(np.std(sub))
        assert batch.diagnostics[f"raw_{name}_adv_std"] == pytest.approx(sd, abs=1e-12)
        expected_std = (sub - np.mean(sub)) / sd
        assert batch.advantage.numpy()[mask] == pytest.approx(expected_std, abs=1e-6)

    # Forging trace.state_combat against packed_seen.state_combat_mask raises ValueError in Collector.batch.
    tampered_collector = captured["collector"]
    tampered_collector.frames = captured["packed_frames"]
    tampered_collector.traces[3].state_combat[0] = True
    tampered_collector.traces[3].bouts = [
        {
            "start": 0,
            "end": 0,
            "has_ship": False,
            "fight_number": None,
            "outcome": "timeout",
            "c2_reward": -1.0,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 0,
            "e_max_hull": 1,
        }
    ]
    with pytest.raises(ValueError, match="state_combat_mask disagrees"):
        orig_batch(tampered_collector, bout_settlement=True)

    # Non-split network is rejected by Collector.batch and collect_update when bout_settlement=True.
    unsplit_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="split-critic"):
        collect_update(
            unsplit_net,
            [],
            torch.Generator(),
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=lambda *_: None,
            update=lambda *_: None,
            bout_settlement=True,
        )

    # Runner _launch: v9 split-critic + bout-settlement at picker rate=3e-5 and grader_rate=3e-4, resume & eval.
    runs, state_dir = tmp_path / "runs", tmp_path / "bout_state"
    state_dir.mkdir()
    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 2,
        "episodes": 2,
        "rate": 3e-5,
        "room_links": True,
        "route_distance": True,
        "repair_crew": True,
        "center_rooms": True,
        "oxygen_response": True,
        "split_critic": True,
        "bout_settlement": True,
    }

    with pytest.raises(ValueError, match="requires --split-critic"):
        bad_dir = tmp_path / "no_split"
        bad_dir.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"split_critic": None})),
            runs,
            bad_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )

    fullgame_runner._launch(SimpleNamespace(**base_args), runs, state_dir, "clean", bundle, bridge.local_command())
    ckpt_1 = torch.load(state_dir / "checkpoint.pt", weights_only=True)
    assert ckpt_1["model"]["version"] == model.SPLIT_CRITIC_VERSION == 9
    assert ckpt_1["model"]["split_critic"] is True
    assert ckpt_1["config"]["split_critic"] is True
    assert ckpt_1["config"]["bout_settlement"] is True
    assert ckpt_1["config"]["settings"]["rate"] == 3e-5
    assert ckpt_1["config"]["settings"]["grader_rate"] == 3e-4
    assert ckpt_1["picker"]["param_groups"][0]["lr"] == 3e-5
    assert ckpt_1["grader"]["param_groups"][0]["lr"] == 3e-4

    # Resume rejections on flag tampering.
    for bad_resume in (
        {"bout_settlement": False},
        {"split_critic": False},
        {"bout_settlement": None, "clear_settlement": True},
        {"bout_settlement": None, "zero_actor_baseline": True},
        {"bout_settlement": None, "zero_actor_baseline": False},
        {"bout_settlement": None, "actor_baseline_scrap": 195},
        {"bout_settlement": None, "elapsed_actor": True},
        {"bout_settlement": None, "elapsed_actor": False},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable"):
            fullgame_runner._launch(
                SimpleNamespace(**(base_args | {"resume": True, "episodes": 4} | bad_resume)),
                runs,
                state_dir,
                "clean",
                bundle,
                bridge.local_command(),
            )

    # Resume with --split-critic and --bout-settlement omitted inherits both and matches uninterrupted 4-episode run!
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"resume": True, "episodes": 4, "split_critic": None, "bout_settlement": None})),
        runs,
        state_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    resumed = torch.load(state_dir / "checkpoint.pt", weights_only=True)

    direct_dir = tmp_path / "direct_bout"
    direct_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 4})),
        tmp_path / "direct_runs",
        direct_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    direct = torch.load(direct_dir / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(resumed["model"]["state_dict"], direct["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(resumed[opt_key]["state"], direct[opt_key]["state"], rtol=0, atol=0)

    # Evaluation of the v9 checkpoint omits bout_settlement and rejects --bout-settlement in eval mode.
    eval_dir = tmp_path / "eval_bout"
    eval_dir.mkdir()
    with pytest.raises(ValueError, match="--bout-settlement requires train mode"):
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": "eval-bad",
                        "episodes": 1,
                        "question": "Q",
                        "checkpoint": state_dir / "checkpoint.pt",
                    }
                )
            ),
            runs,
            eval_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-ok",
                    "episodes": 1,
                    "question": "Q",
                    "checkpoint": state_dir / "checkpoint.pt",
                    "split_critic": None,
                    "bout_settlement": None,
                }
            )
        ),
        runs,
        eval_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    eval_ckpt = torch.load(eval_dir / "checkpoint.pt", weights_only=True)
    assert eval_ckpt["model"]["version"] == 9 and "bout_settlement" not in eval_ckpt["config"]


def _surv_obs(
    *,
    p_hull=30,
    p_max=30,
    crew_bars=(49, 49, 49),
    crew_between=(),
    jumping=False,
    intruder=False,
    enemy=None,
):
    return {
        "player": {
            "hull": p_hull,
            "max_hull": p_max,
            "jumping": jumping,
            "intruder_alert": intruder,
            "crew": [
                {"box": i + 1, "drone": False, "dead": False, "health_bar": bar} for i, bar in enumerate(crew_bars)
            ],
            "crew_between": list(crew_between),
        },
        "enemy": enemy,
    }


def test_survival_constants_and_visible_crew_hp():
    assert HEALTH_BAR_MAX == visible.HEALTH_BAR == 49
    assert START_FUEL == 16
    assert START_EQUIP_FUEL == IMMUTABLE_START_VALUE + 3 * START_FUEL == 726
    assert EQUIP_FUEL_DEFEAT_CAP == START_EQUIP_FUEL + (CLEAR_DEFEAT_CAP - START_VALUE) == 2326

    # Standard living crew, injured crew, crew_between (omits drone/dead), deduplication, and excluded entries.
    assert visible_crew_hp(_surv_obs(crew_bars=(49, 49, 49))) == (3, 147)
    obs = {
        "player": {
            "crew": [
                {"box": 1, "drone": False, "health_bar": 49},
                {"box": 2, "drone": False, "dead": False, "health_bar": 25},
                {"box": 2, "drone": False, "dead": False, "health_bar": 25},  # exact duplicate
                {"box": 4, "drone": True, "health_bar": None},  # crew drone ignored
                {"box": 5, "drone": False, "dead": True, "health_bar": 0},  # dead ignored
                {"box": None, "drone": False, "health_bar": None},  # unboxed ghost ignored
                {"box": None, "drone": False, "health_bar": 49},  # unboxed ignored even with bar
                {"box": 6, "drone": False, "health_bar": 0},  # 0-HP dying crew not counted
            ],
            "crew_between": [
                {"box": 3, "species": "human", "health_bar": 19, "selected": False},
                {"box": 1, "species": "human", "health_bar": 49, "selected": True},  # duplicate across lists
            ],
        }
    }
    assert visible_crew_hp(obs) == (3, 49 + 25 + 19)
    assert visible_crew_hp({"player": {"crew": [], "crew_between": None}}) == (0, 0)

    # Strict rejections: conflicting boxes, non-bool drone/dead, bad box/health_bar types or bounds.
    bad_cases = (
        {"player": None},
        {"player": {"crew": None, "crew_between": []}},
        {"player": {"crew": [], "crew_between": "bad"}},
        {"player": {"crew": ["bad"], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "drone": 1, "health_bar": 49}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "dead": 0, "health_bar": 49}], "crew_between": []}},
        {"player": {"crew": [{"box": 0, "health_bar": 49}], "crew_between": []}},
        {"player": {"crew": [{"box": True, "health_bar": 49}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "health_bar": None}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "health_bar": True}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "health_bar": 49.0}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "health_bar": -1}], "crew_between": []}},
        {"player": {"crew": [{"box": 1, "health_bar": 50}], "crew_between": []}},
        {
            "player": {
                "crew": [{"box": 1, "health_bar": 40}],
                "crew_between": [{"box": 1, "health_bar": 35}],
            }
        },
        {
            "player": {
                "crew": [{"box": 1, "health_bar": 40}],
                "crew_between": [{"box": 1, "health_bar": 0}],
            }
        },
    )
    for bad in bad_cases:
        with pytest.raises(ValueError):
            visible_crew_hp(bad)

    # Voyage rejects forged fuel even when consumables still sum to 112 (e.g. -2 fuel, +1 missile).
    prices, base_obs = kestrel()
    forged_consumables = copy.deepcopy(base_obs)
    forged_consumables["player"]["fuel"] = 14
    forged_consumables["player"]["missiles"] = 9
    assert ShipValue(prices).breakdown(forged_consumables) == (START_VALUE, 790, IMMUTABLE_START_VALUE)
    with pytest.raises(ValueError, match="unexpected Hard Kestrel A start"):
        Voyage(prices).observe(forged_consumables)


def test_survival_bout_tracker_c3b_all_outcomes_and_validation():
    # 1. Ship win with hull loss, 1 crew death, and surviving crew HP damage (C3b exact formula).
    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=30, crew_bars=(49, 49, 49)), 0)
    st.step({"type": "jump"}, True, _surv_obs(p_hull=30, crew_bars=(49, 49, 49), enemy=_bout_enemy()), 1)
    st.step(
        {"type": "advance_short"},
        True,
        _surv_obs(p_hull=24, crew_bars=(49, 25), enemy=_bout_enemy(hull=0, destroyed=True)),
        1,
    )
    bouts = st.finish(
        {"type": "wait"},
        True,
        "victory",
        terminal_player_hull=24,
        terminal_enemy_hull=0,
        terminal_crew_count=2,
        terminal_crew_hp=74,
    )
    assert len(bouts) == 1
    b0 = bouts[0]
    expected_r = 1.0 - 0.4 * (6 / 30) - 0.4 * (1 / 3) - 0.2 * ((147 - 74) / 147)
    assert (b0["start"], b0["end"], b0["outcome"]) == (1, 1, "won")
    assert (b0["p_start_crew"], b0["p_start_crew_hp"], b0["p_end_crew"], b0["p_end_crew_hp"]) == (3, 147, 2, 74)
    assert b0["survival_reward"] == pytest.approx(expected_r, abs=1e-12)

    # 2. Clean win and healed/repaired win clamp losses at 0 -> exact 1.0; worst-case (1,1,1) cleans to +0.0.
    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=20, crew_bars=(30, 30), enemy=_bout_enemy()), 1)
    st.step(
        {"type": "choose"},
        True,
        _surv_obs(p_hull=25, crew_bars=(49, 49, 49), enemy=_bout_enemy(hostile=False)),
        1,
    )
    bouts = st.finish(
        {"type": "wait"},
        True,
        "victory",
        terminal_player_hull=25,
        terminal_enemy_hull=10,
        terminal_crew_count=3,
        terminal_crew_hp=147,
    )
    assert bouts[0]["survival_reward"] == 1.0

    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=30, crew_bars=(49, 49, 49), enemy=_bout_enemy()), 1)
    bouts = st.finish(
        {"type": "advance_short"},
        True,
        "victory",
        terminal_player_hull=0,
        terminal_enemy_hull=0,
        terminal_crew_count=0,
        terminal_crew_hp=0,
    )
    assert bouts[0]["survival_reward"] == 0.0 and math.copysign(1.0, bouts[0]["survival_reward"]) == 1.0

    # 3. gotaway (jumping checked before destroyed, enemy=None, and opponent swap) -> 0.0.
    for next_en, next_fn in (
        (_bout_enemy(hull=0, destroyed=True, jumping=True), 1),
        (None, 1),
        (_bout_enemy(hull=12, max_hull=12), 2),
    ):
        st = SurvivalBoutTracker()
        st.observe(_surv_obs(p_hull=30, crew_bars=(49, 49, 49), enemy=_bout_enemy()), 1)
        st.step({"type": "advance_medium"}, True, _surv_obs(p_hull=27, crew_bars=(49, 49), enemy=next_en), next_fn)
        bouts = st.finish(
            {"type": "wait"},
            True,
            "defeat",
            terminal_player_hull=0,
            terminal_enemy_hull=12 if next_fn == 2 else None,
            terminal_crew_count=2,
            terminal_crew_hp=98,
        )
        assert bouts[0]["outcome"] == "gotaway" and bouts[0]["survival_reward"] == 0.0
        assert (bouts[0]["p_end_crew"], bouts[0]["p_end_crew_hp"]) == (2, 98)

    # 4. jumped_away (-1.0): refused jump keeps bout open; accepted jump closes with -1.0.
    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=30, crew_bars=(49, 49, 49), enemy=_bout_enemy()), 1)
    st.step({"type": "jump"}, False, _surv_obs(p_hull=28, crew_bars=(49, 49, 49), enemy=_bout_enemy()), 1)
    assert st.open_bout is not None
    st.step(
        {"type": "jump"},
        True,
        _surv_obs(p_hull=28, crew_bars=(49, 49, 40), jumping=True, enemy=_bout_enemy()),
        1,
    )
    assert st.open_bout is None
    bouts = st.finish(
        {"type": "advance_short"},
        True,
        "defeat",
        terminal_player_hull=0,
        terminal_enemy_hull=10,
        terminal_crew_count=3,
        terminal_crew_hp=138,
    )
    assert (bouts[0]["start"], bouts[0]["end"], bouts[0]["outcome"], bouts[0]["survival_reward"]) == (
        0,
        1,
        "jumped_away",
        -1.0,
    )

    # 5. Defeat: ship hull defeat with living crew gets enemy hull credit; crew wipe (p_end_crew==0) gets -1.0!
    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=15, crew_bars=(49, 49, 49), enemy=_bout_enemy(hull=10, max_hull=12)), 2)
    bouts = st.finish(
        {"type": "advance_short"},
        True,
        "defeat",
        terminal_player_hull=0,
        terminal_enemy_hull=4,
        terminal_crew_count=2,
        terminal_crew_hp=80,
    )
    assert bouts[0]["outcome"] == "defeat" and bouts[0]["survival_reward"] == pytest.approx(-1.0 + 0.5 * (6 / 12))

    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=22, crew_bars=(49, 49, 49), enemy=_bout_enemy(hull=10, max_hull=10)), 2)
    bouts = st.finish(
        {"type": "advance_short"},
        True,
        "defeat",
        terminal_player_hull=22,
        terminal_enemy_hull=1,
        terminal_crew_count=0,
        terminal_crew_hp=0,
    )
    assert bouts[0]["outcome"] == "defeat" and bouts[0]["survival_reward"] == -1.0

    # Boarder-only defeat -> -1.0; boarder-only win -> C3b formula.
    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=20, crew_bars=(49, 49), intruder=True), 0)
    bouts = st.finish(
        {"type": "advance_short"},
        True,
        "defeat",
        terminal_player_hull=20,
        terminal_enemy_hull=None,
        terminal_crew_count=0,
        terminal_crew_hp=0,
    )
    assert bouts[0]["has_ship"] is False and bouts[0]["outcome"] == "defeat" and bouts[0]["survival_reward"] == -1.0

    st = SurvivalBoutTracker()
    st.observe(_surv_obs(p_hull=24, crew_bars=(49, 49), intruder=True), 0)
    st.step({"type": "advance_short"}, True, _surv_obs(p_hull=24, crew_bars=(49, 25), intruder=False), 0)
    bouts = st.finish(
        {"type": "wait"},
        True,
        "victory",
        terminal_player_hull=24,
        terminal_enemy_hull=None,
        terminal_crew_count=2,
        terminal_crew_hp=74,
    )
    assert bouts[0]["has_ship"] is False and bouts[0]["outcome"] == "won"
    assert bouts[0]["survival_reward"] == pytest.approx(1.0 - 0.2 * (24 / 98), abs=1e-12)

    # 6. Timeouts & game froze (game froze leaves terminal crew untouched as None).
    for reason in ("out_of_limit:beacon", "out_of_limit:run", "stalled", "game froze"):
        st = SurvivalBoutTracker()
        st.observe(_surv_obs(p_hull=25, crew_bars=(49, 49), enemy=_bout_enemy()), 1)
        frozen = reason == "game froze"
        bouts = st.finish(
            {"type": "advance_short"},
            not frozen,
            reason,
            terminal_player_hull=None if frozen else 25,
            terminal_enemy_hull=None if frozen else 2,
            terminal_crew_count=None if frozen else 2,
            terminal_crew_hp=None if frozen else 98,
        )
        assert bouts[0]["outcome"] == "timeout" and bouts[0]["survival_reward"] == -1.0
        if frozen:
            assert bouts[0]["p_end_crew"] is None and bouts[0]["p_end_crew_hp"] is None
        else:
            assert (bouts[0]["p_end_crew"], bouts[0]["p_end_crew_hp"]) == (2, 98)

    with pytest.raises(ValueError, match="frozen outcome cannot carry terminal crew"):
        st = SurvivalBoutTracker()
        st.observe(_surv_obs(enemy=_bout_enemy()), 1)
        st.finish(
            {"type": "advance_short"},
            False,
            "game froze",
            terminal_player_hull=None,
            terminal_enemy_hull=None,
            terminal_crew_count=3,
            terminal_crew_hp=147,
        )

    # Strict validation & equality checks.
    assert survival_bouts_equal(bouts, copy.deepcopy(bouts))
    assert not survival_bouts_equal(tuple(bouts), bouts)
    forged_neg0 = copy.deepcopy(bouts)
    forged_neg0[0].update(outcome="gotaway", survival_reward=-0.0, p_end_crew=2, p_end_crew_hp=98)
    with pytest.raises(ValueError, match="survival bout outcome or reward"):
        validate_survival_bouts(forged_neg0, [True])
    forged_wipe = copy.deepcopy(bouts)
    forged_wipe[0].update(outcome="defeat", survival_reward=-0.75, p_end_crew=0, p_end_crew_hp=0)
    with pytest.raises(ValueError, match="out of bounds"):
        validate_survival_bouts(forged_wipe, [True])
    forged_half_none = copy.deepcopy(bouts)
    forged_half_none[0].update(outcome="timeout", p_end_crew=None, p_end_crew_hp=0)
    with pytest.raises(ValueError):
        validate_survival_bouts(forged_half_none, [True])


def test_macro_segment_tracker_m5d_boundaries_and_validation():
    # 1. Non-combat segment closes on next_sector (full HP -> +0.0), then closes on next_bout (hurt crew -> shortfall),
    #    then post-fight segment closes on victory (healed to full -> +0.0).
    mt = MacroSegmentTracker()
    mt.observe(_surv_obs(crew_bars=(49, 49, 49)), 1)
    mt.step(_surv_obs(crew_bars=(49, 49, 49)), 1)
    mt.step(_surv_obs(crew_bars=(49, 49, 49)), 2)  # closes [0..1] next_sector
    mt.step(_surv_obs(crew_bars=(49, 30, 20), enemy=_bout_enemy()), 2)  # closes [2..2] next_bout
    mt.step(_surv_obs(crew_bars=(49, 30, 20)), 2)  # opens post-fight segment at t=4
    segs = mt.finish("victory", terminal_crew_count=3, terminal_crew_hp=147)
    assert [(s["start"], s["end"], s["sector"], s["end_kind"]) for s in segs] == [
        (0, 1, 1, "next_sector"),
        (2, 2, 2, "next_bout"),
        (4, 4, 2, "victory"),
    ]
    assert segs[0]["survival_reward"] == 0.0 and math.copysign(1.0, segs[0]["survival_reward"]) == 1.0
    assert segs[1]["survival_reward"] == pytest.approx(-(147 - 99) / 147, abs=1e-12)
    assert segs[2]["survival_reward"] == 0.0 and math.copysign(1.0, segs[2]["survival_reward"]) == 1.0

    # 2. Sector transition directly into combat closes with next_bout (NOT next_sector!).
    mt = MacroSegmentTracker()
    mt.observe(_surv_obs(crew_bars=(49, 49, 49)), 1)
    mt.step(_surv_obs(crew_bars=(49, 49, 49), enemy=_bout_enemy()), 2)
    segs = mt.finish("defeat", terminal_crew_count=3, terminal_crew_hp=147)
    assert len(segs) == 1 and segs[0]["end_kind"] == "next_bout" and segs[0]["survival_reward"] == 0.0

    # 3. Non-combat defeat -> non_combat_defeat (-1.0); timeout & game froze -> timeout (-1.0).
    mt = MacroSegmentTracker()
    mt.observe(_surv_obs(crew_bars=(49, 49, 49)), 1)
    mt.step(_surv_obs(crew_bars=(20, 20, 20)), 1)
    segs = mt.finish("defeat", terminal_crew_count=0, terminal_crew_hp=0)
    assert len(segs) == 1 and segs[0]["end_kind"] == "non_combat_defeat" and segs[0]["survival_reward"] == -1.0

    for reason in ("out_of_limit:beacon", "out_of_limit:run", "stalled", "game froze"):
        mt = MacroSegmentTracker()
        mt.observe(_surv_obs(crew_bars=(49, 49, 49)), 1)
        frozen = reason == "game froze"
        segs = mt.finish(
            reason,
            terminal_crew_count=None if frozen else 3,
            terminal_crew_hp=None if frozen else 147,
        )
        assert len(segs) == 1 and segs[0]["end_kind"] == "timeout" and segs[0]["survival_reward"] == -1.0
        if frozen:
            assert segs[0]["end_crew"] is None and segs[0]["end_crew_hp"] is None

    # 4. All-combat episode produces empty macro segments.
    mt = MacroSegmentTracker()
    mt.observe(_surv_obs(enemy=_bout_enemy()), 1)
    assert mt.finish("defeat", terminal_crew_count=3, terminal_crew_hp=147) == []

    # 5. Strict validation rejections.
    with pytest.raises(ValueError, match="moved backwards"):
        mt = MacroSegmentTracker()
        mt.observe(_surv_obs(), 2)
        mt.step(_surv_obs(), 1)
    with pytest.raises(ValueError, match="frozen outcome cannot carry terminal crew"):
        mt = MacroSegmentTracker()
        mt.observe(_surv_obs(), 1)
        mt.finish("game froze", terminal_crew_count=3, terminal_crew_hp=147)

    valid_segs = [
        {
            "start": 0,
            "end": 0,
            "sector": 1,
            "end_kind": "next_sector",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
        {
            "start": 1,
            "end": 1,
            "sector": 2,
            "end_kind": "victory",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
    ]
    validate_macro_segments(valid_segs, [False, False])
    assert macro_segments_equal(valid_segs, copy.deepcopy(valid_segs))
    assert not macro_segments_equal(tuple(valid_segs), valid_segs)

    bad_neg0 = copy.deepcopy(valid_segs)
    bad_neg0[0]["survival_reward"] = -0.0
    assert not macro_segments_equal(bad_neg0, valid_segs)
    with pytest.raises(ValueError, match="macro segment survival reward"):
        validate_macro_segments(bad_neg0, [False, False])
    bad_rew = copy.deepcopy(valid_segs)
    bad_rew[0]["survival_reward"] = -0.25
    with pytest.raises(ValueError, match="disagrees with end_kind"):
        validate_macro_segments(bad_rew, [False, False])
    bad_sec = copy.deepcopy(valid_segs)
    bad_sec[1]["sector"] = 1
    with pytest.raises(ValueError, match="higher-sector"):
        validate_macro_segments(bad_sec, [False, False])
    bad_end = copy.deepcopy(valid_segs)
    bad_end[1]["end_kind"] = "next_bout"
    with pytest.raises(ValueError, match="non-terminal end_kind"):
        validate_macro_segments(bad_end, [False, False])


def test_equip_fuel_settlement_and_survival_chains_p1_to_p7():
    timeouts = ("stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze")
    for ef_seq, good_defeat_units, bad_defeat_units in (
        ([726, 726, 726], -307, -307),  # zero cliff between combat defeat with 0 progress and timeout!
        ([726, 723, 926], 926 - 307 - 726, -307),  # bad death forfeits +200 gain above 726
        ([726, 1500, 2326], 1600 - 307, -307),  # exact cap boundary
        ([726, 1900, 2600], 1600 - 307, -307),  # above EQUIP_FUEL_DEFEAT_CAP caps at 2326
        ([726, 650, 600], 600 - 307 - 726, 600 - 307 - 726),  # selling/fuel loss below 726 stays negative
        ([726], -307, -307),  # T=1
    ):
        term_ef = ef_seq[-1]
        win_r = equip_fuel_step_rewards(ef_seq, term_ef, "victory", bad_death=False)
        assert sum(round(r * 2000) for r in win_r) == 2000
        assert sum(win_r) == pytest.approx(1.0)

        good_def = equip_fuel_step_rewards(ef_seq, term_ef, "defeat", bad_death=False)
        assert sum(round(r * 2000) for r in good_def) == good_defeat_units

        bad_def = equip_fuel_step_rewards(ef_seq, term_ef, "defeat", bad_death=True)
        assert sum(round(r * 2000) for r in bad_def) == bad_defeat_units

        for reason in timeouts:
            to_r = equip_fuel_step_rewards(ef_seq, term_ef, reason, bad_death=False)
            assert sum(round(r * 2000) for r in to_r) == bad_defeat_units

    for bad_before, bad_out, bad_flag in (
        (-1, "defeat", False),
        (True, "defeat", False),
        (726.0, "defeat", False),
        (726, "surrendered", False),
        (726, "defeat", 1),
    ):
        with pytest.raises(ValueError):
            equip_fuel_terminal_reward(bad_before, outcome=bad_out, bad_death=bad_flag)

    # Exact Monte Carlo chains with non-zero estimates on both heads.
    # t=0: macro jump (-1 fuel: 726 -> 723), seg 0..0 r_surv=0.0
    # t=1..2: fight 1 won (+30 scrap at t=2: 723 -> 753), bout 1..2 r_c=0.85
    # t=3..4: macro upgrade + jump (-1 fuel: 753 -> 750), seg 3..4 r_surv=-0.25
    # t=5..6: fight 2 combat hull defeat (bad_death=False -> settled = 750 - 307 - 726 = -283/2000)
    ef_seq = [726, 723, 723, 753, 753, 750, 750]
    ef_r = equip_fuel_step_rewards(ef_seq, 750, "defeat", bad_death=False)
    assert [round(r * 2000) for r in ef_r] == [-3, 0, 30, 0, -3, 0, -307]
    sc = [False, True, True, False, False, True, True]
    s_bouts = [{"start": 1, "end": 2, "survival_reward": 0.85}, {"start": 5, "end": 6, "survival_reward": -0.75}]
    m_segs = [{"start": 0, "end": 0, "survival_reward": 0.0}, {"start": 3, "end": 4, "survival_reward": -0.25}]
    est = [0.05, 0.2, 0.4, -0.1, -0.2, -0.3, -0.4]
    gains, targets = survival_chains(s_bouts, m_segs, ef_r, est, sc)
    # Combat targets = bout reward directly; macro targets = r_surv + sum(ef_r[k:]).
    assert (targets[1], targets[2], targets[5], targets[6]) == pytest.approx((0.85, 0.85, -0.75, -0.75))
    assert (targets[0], targets[3], targets[4]) == pytest.approx(
        (0.0 + (-283 / 2000), -0.25 + (-310 / 2000), -0.25 + (-310 / 2000)),
        abs=1e-12,
    )
    assert gains == pytest.approx([t - v for t, v in zip(targets, est, strict=True)], abs=1e-12)

    # P1 (1,000 advance_frame spam in fight) & P4 (400-step in-combat stall): exact 0.0 shift.
    for injected in (1000, 400):
        for r_c in (-0.8, 0.85):
            base_g, _ = survival_chains(
                [{"start": 1, "end": 2, "survival_reward": r_c}],
                [{"start": 0, "end": 0, "survival_reward": 0.0}],
                [0.0, 0.0, -307 / 2000],
                [0.0, -0.15, -0.15],
                [False, True, True],
            )
            spam_g, _ = survival_chains(
                [{"start": 1, "end": 2 + injected, "survival_reward": r_c}],
                [{"start": 0, "end": 0, "survival_reward": 0.0}],
                [0.0, *([0.0] * (1 + injected)), -307 / 2000],
                [0.0, *([-0.15] * (2 + injected))],
                [False, *([True] * (2 + injected))],
            )
            assert spam_g[1] - base_g[1] == 0.0

    # P2 (peaceful waits give exact 0.0 shift; timeout settles <= -1.0 - 307/2000).
    base_m, _ = survival_chains(
        [], [{"start": 0, "end": 1, "survival_reward": 0.0}], [0.0, 1.0], [0.1, 0.1], [False, False]
    )
    wait_m, _ = survival_chains(
        [],
        [{"start": 0, "end": 31, "survival_reward": 0.0}],
        [*([0.0] * 31), 1.0],
        [0.1] * 32,
        [False] * 32,
    )
    assert wait_m[0] - base_m[0] == 0.0 and wait_m[30] - base_m[0] == 0.0
    to_ef = equip_fuel_step_rewards([726, 726], 726, "out_of_limit:beacon", bad_death=False)
    to_g, _ = survival_chains([], [{"start": 0, "end": 1, "survival_reward": -1.0}], to_ef, [0.0, 0.0], [False, False])
    assert to_g == pytest.approx([-1.0 - 307 / 2000, -1.0 - 307 / 2000], abs=1e-12)

    # P3 (staying and winning beats fleeing even with crew damage).
    g_flee, _ = survival_chains(
        [{"start": 1, "end": 1, "survival_reward": -1.0}],
        [{"start": 0, "end": 0, "survival_reward": 0.0}],
        [0.0, 0.0],
        [0.0, -0.1],
        [False, True],
    )
    g_win, _ = survival_chains(
        [{"start": 1, "end": 1, "survival_reward": 0.72}],
        [{"start": 0, "end": 0, "survival_reward": 0.0}],
        [0.0, 0.0],
        [0.0, -0.1],
        [False, True],
    )
    assert g_win[1] - g_flee[1] == pytest.approx(1.72)

    # P5 (non-combat suffocation defeat vs hurt crew vs full HP) & P7 (fuel waste penalized by 3/2000 per jump).
    ef_good = equip_fuel_step_rewards([726, 723, 823], 823, "defeat", bad_death=False)
    ef_wasted_fuel = equip_fuel_step_rewards([726, 720, 820], 820, "defeat", bad_death=False)
    ef_forfeit = equip_fuel_step_rewards([726, 723, 823], 823, "defeat", bad_death=True)
    g_full, _ = survival_chains(
        [{"start": 2, "end": 2, "survival_reward": -0.8}],
        [{"start": 0, "end": 1, "survival_reward": 0.0}],
        ef_good,
        [0.0] * 3,
        [False, False, True],
    )
    g_hurt, _ = survival_chains(
        [{"start": 2, "end": 2, "survival_reward": -0.8}],
        [{"start": 0, "end": 1, "survival_reward": -0.4}],
        ef_good,
        [0.0] * 3,
        [False, False, True],
    )
    g_suff_die, _ = survival_chains(
        [],
        [{"start": 0, "end": 2, "survival_reward": -1.0}],
        ef_forfeit,
        [0.0] * 3,
        [False, False, False],
    )
    g_fuel_waste, _ = survival_chains(
        [{"start": 2, "end": 2, "survival_reward": -0.8}],
        [{"start": 0, "end": 1, "survival_reward": 0.0}],
        ef_wasted_fuel,
        [0.0] * 3,
        [False, False, True],
    )
    assert g_full[0] > g_fuel_waste[0] > g_hurt[0] > g_suff_die[0]
    assert g_full[0] - g_fuel_waste[0] == pytest.approx(3 / 2000, abs=1e-12)

    # Strict rejections in survival_chains.
    for bad_sb, bad_ms, bad_ef, bad_est, bad_sc, match in (
        (
            [{"start": 1, "end": 2, "survival_reward": 0.5}, {"start": 2, "end": 2, "survival_reward": 0.5}],
            [{"start": 0, "end": 0, "survival_reward": 0.0}],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [False, True, True],
            "ordered, disjoint",
        ),
        (
            [{"start": 0, "end": 0, "survival_reward": 0.5}],
            [{"start": 1, "end": 1, "survival_reward": 0.0}],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [True, False, False],
            "not covered by macro segments",
        ),
        (
            [{"start": 0, "end": 0, "survival_reward": 0.5}],
            [{"start": 0, "end": 1, "survival_reward": 0.0}],
            [0.0, 0.0],
            [0.0, 0.0],
            [True, False],
            "contains a combat state",
        ),
        (
            [],
            [{"start": 0, "end": 1, "survival_reward": 0.1}],
            [0.0, 0.0],
            [0.0, 0.0],
            [False, False],
            "invalid minimal macro segment",
        ),
        (
            [],
            [{"start": 0, "end": 1, "survival_reward": -0.0}],
            [0.0, 0.0],
            [0.0, 0.0],
            [False, False],
            "invalid minimal macro segment",
        ),
        (
            [],
            [{"start": 0, "end": 0, "survival_reward": 0.0}],
            [True],
            [0.0],
            [False],
            "nonfinite",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            survival_chains(bad_sb, bad_ms, bad_ef, bad_est, bad_sc)


def test_bridge_shadow_verifier_rejects_forged_survival_fields(monkeypatch):
    bundle = synthetic_bundle()

    def run_hijacked(target_kind, mutator, expected_match):
        ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
        net = _build_split_net(bundle, ep._schema)
        picker_before = [p.detach().clone() for p in net.picker()]
        receive = ep._readline
        step_replies = 0
        updated = False

        def hijacked_readline():
            nonlocal step_replies
            msg = receive()
            if msg["type"] == "step":
                step_replies += 1
            if (target_kind == "step" and msg["type"] == "step" and step_replies == 2) or (
                target_kind == "done" and msg["type"] == "done"
            ):
                mutator(msg["info"])
            return msg

        def no_update(_b):
            nonlocal updated
            updated = True

        monkeypatch.setattr(ep, "_readline", hijacked_readline)
        with pytest.raises(bridge.BridgeFault, match=expected_match) as exc_info:
            collect_update(
                net,
                [ep],
                torch.Generator().manual_seed(3),
                decisions=4,
                episode_limit=1,
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=no_update,
                survival_settlement=True,
            )
        assert exc_info.value.error == "InvalidReply"
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert not updated
        assert all(torch.equal(a, b) for a, b in zip(picker_before, net.picker(), strict=True))

    run_hijacked("step", lambda info: info.__setitem__("fuel", info["fuel"] + 1), "ship value")
    run_hijacked("step", lambda info: info.__setitem__("crew_count", info["crew_count"] - 1), "crew summary")
    run_hijacked("step", lambda info: info.__setitem__("crew_hp", info["crew_hp"] - 5), "crew summary")
    run_hijacked("done", lambda info: info.__setitem__("fuel", info["fuel"] + 1), "terminal breakdown")
    run_hijacked("done", lambda info: info.__setitem__("terminal_crew_count", None), "nonnegative integer")
    run_hijacked("done", lambda info: info.__setitem__("terminal_crew_hp", 999), "crew count/hp pair")
    run_hijacked("done", lambda info: info.__setitem__("survival_bouts", []), "not covered")
    run_hijacked("done", lambda info: info.__setitem__("macro_segments", []), "not covered")
    run_hijacked(
        "done",
        lambda info: info["survival_bouts"][0].__setitem__("survival_reward", 0.5),
        r"out of bounds|worker survival bouts differ",
    )
    run_hijacked(
        "done",
        lambda info: info["macro_segments"][0].__setitem__("survival_reward", -0.5),
        r"disagrees with end_kind|worker macro segments differ",
    )

    # Frozen outcome forging non-None terminal crew is rejected by BridgeEpisode.
    class FreezeOnFirst(VoyageGame):
        def do(self, _action, _shown, _readings):
            raise GameFrozen("frozen")

    spec = FullGameSpec(1, expose_hidden=False).to_dict() | {"prices": price_table(bundle)}
    frozen_game = _worker.real_backend(spec, FreezeOnFirst())
    try:
        first = frozen_game.start()
        term = frozen_game.step(first["offers"][0])
        assert term["info"]["terminal_crew_count"] is None and term["info"]["terminal_crew_hp"] is None
        assert term["info"]["macro_segments"][0]["end_kind"] == "timeout"
        assert term["info"]["macro_segments"][0]["survival_reward"] == -1.0
    finally:
        frozen_game.close()

    with launch_test_episode(monkeypatch, bundle, 1, train=False) as ep:
        ep.reset()
        ep._last_offer = ep._last_offers[0]
        ep._prev_drone_parts = ep._obs["player"]["drone_parts"]
        ep._combat = combat_decision(ep._obs, ep._last_offer)
        ep._voyage.choosing(ep._obs, ep._last_offer)
        bad_frozen = copy.deepcopy(term)
        bad_frozen["info"]["terminal_crew_count"] = 3
        bad_frozen["info"]["terminal_crew_hp"] = 147
        with pytest.raises(ValueError, match="frozen full-game outcome cannot carry terminal crew"):
            ep._fullgame_reply(bad_frozen, "step")

    # Refused zero-frame action changing terminal crew is rejected by BridgeEpisode.
    with launch_test_episode(monkeypatch, bundle, 1, train=False) as ep:
        ep.reset()
        ep._last_offer = ep._last_offers[0]
        ep._prev_drone_parts = ep._obs["player"]["drone_parts"]
        ep._combat = combat_decision(ep._obs, ep._last_offer)
        ep._voyage.choosing(ep._obs, ep._last_offer)
        bad_refused = {
            "terminal_crew_count": 2,
            "terminal_crew_hp": 98,
        }
        with pytest.raises(ValueError, match="refused zero-frame action changed terminal crew"):
            ep._validate_terminal_crew(bad_refused, "stalled", False, 0)

    # Direct Collector validation rejections for survival_settlement flags.
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    split_net = _build_split_net(bundle, schema)
    unsplit_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="split-critic"):
        collect_update(
            unsplit_net,
            [],
            torch.Generator(),
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=lambda *_: None,
            update=lambda *_: None,
            survival_settlement=True,
        )
    with pytest.raises(ValueError, match="requires training"):
        collect_update(
            split_net,
            [],
            torch.Generator(),
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=lambda *_: None,
            update=None,
            survival_settlement=True,
        )
    with pytest.raises(ValueError, match="boolean"):
        collect_update(
            split_net,
            [],
            torch.Generator(),
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=lambda *_: None,
            update=lambda *_: None,
            survival_settlement=1,
        )
    for conflict in (
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            collect_update(
                split_net,
                [],
                torch.Generator(),
                decisions=1,
                episode_limit=1,
                timers={},
                on_wave=lambda *_: None,
                update=lambda *_: None,
                survival_settlement=True,
                **conflict,
            )


class SurvivalCohortGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        for sec in self.raw["map"]["sectors"]:
            sec["type"] = "Mint"
        # Differentiate episodes via room counts so RoutingSurvivalNet can pick deterministically.
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))  # 3 rooms
        elif seed == 3:
            p["rooms"].extend([dict(p["rooms"][0], id=10 + k) for k in range(2)])  # 4 rooms
        elif seed == 4:
            p["rooms"].extend([dict(p["rooms"][0], id=10 + k) for k in range(3)])  # 5 rooms
        return self.current()

    def do(self, action, _shown, _readings):
        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            # Seed 1: open_map -> open_sector_map -> next_sector (sector 1 -> 2, closes segment next_sector!) ->
            # open_map -> jump -> fight (1 crew dies, 1 hurt, -6 hull, win +40 scrap) -> post-fight -> victory!
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=True)
            elif self.n == 2:
                assert action["type"] == "open_sector_map"
                on_map(self.raw, choosing=True, next_sector=True)
            elif self.n == 3:
                assert action["type"] == "next_sector"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False, sector=1)
                p["fuel"] -= 1
            elif self.n == 4:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 5:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 6:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["hull"] -= 6
                p["crew"][2]["dead"] = True
                p["crew"][2]["health"] = 0
                p["crew"][1]["health"] = 50
            elif self.n == 7:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
                p["crew"][1]["health"] = 100  # healed in post-fight before victory
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)
        elif self.seed == 2:
            # Seed 2: open_map -> jump (+50 scrap) -> fight crew wipe (p_hull=22 > 0, crew=0, enemy 10->4):
            # C3b gives -1.0 (NO partial credit) AND bad_death=True forfeits +50 scrap!
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                p["scrap"] += 50
                self.raw["enemy"] = state(3)["enemy"]
                self.raw["enemy"]["hull"] = 10
                self.raw["enemy"]["max_hull"] = 10
            else:
                assert action["type"] == "advance_short"
                self.frames += 45
                self.raw["sim_time"] += 0.75
                self.raw["enemy"]["hull"] = 4
                p["hull"] = 22
                for c in p["crew"]:
                    c["dead"] = True
                    c["health"] = 0
                self.raw.update(gameover=True, victory=False)
        elif self.seed == 3:
            # Seed 3: open_map -> jump (+50 scrap) -> normal combat hull defeat (crew alive, enemy 10->6):
            # C3b gives -0.8 AND bad_death=False preserves +50 scrap above floor!
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                p["scrap"] += 50
                self.raw["enemy"] = state(3)["enemy"]
                self.raw["enemy"]["hull"] = 10
                self.raw["enemy"]["max_hull"] = 10
            else:
                assert action["type"] == "advance_short"
                self.frames += 45
                self.raw["sim_time"] += 0.75
                self.raw["enemy"]["hull"] = 6
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            # Seed 4: non-combat suffocation defeat outside combat (end_kind="non_combat_defeat", bad_death=True).
            assert action["type"] == "advance_short"
            self.frames += 30
            self.raw["sim_time"] += 0.5
            if self.n == 1:
                p["scrap"] += 50
                for c in p["crew"]:
                    c["health"] = 50
            else:
                for c in p["crew"]:
                    c["dead"] = True
                    c["health"] = 0
                self.raw.update(gameover=True, victory=False)


def survival_cohort_factory(spec):
    return _worker.real_backend(spec, SurvivalCohortGame())


def test_survival_settlement_end_to_end_cohort_and_runner_resume(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(20261216)
    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    class RoutingSurvivalNet(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif (offered_acts == self.schema.act("open_sector_map")).any():
                    want = "open_sector_map"
                elif (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat or rooms == 5:
                    want = "advance_short"
                else:
                    want = "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingSurvivalNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:survival_cohort_factory",
        )
        for seed in (1, 2, 3, 4)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["collector"] = collector
        captured["packed_frames"] = list(collector.frames)
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    settings = ppo.Settings(
        rate=3e-5,
        grader_rate=3e-4,
        gamma=1.0,
        lam=0.95,
        separate_va_clip=True,
        entropy_pk_detached=True,
        micro_chunk=64,
        epochs=1,
    )
    rows = collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(17),
        decisions=2,
        episode_limit=2,
        timers=dict.fromkeys(STAGES, 0.0),
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(
            net, ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate), b, settings, torch.Generator()
        ),
        survival_settlement=True,
    )
    assert [r["outcome"] for r in sorted(rows, key=lambda r: r["seed"])] == [
        "victory",
        "defeat",
        "defeat",
        "defeat",
    ]
    traces, batch = captured["traces"], captured["batch"]
    assert batch.diagnostics["bouts"] == 3
    assert batch.diagnostics["macro_segments"] == 6
    assert batch.diagnostics["macro_commits"] == 4

    # Seed 1: sector 1 [0..2] next_sector (0.0), sector 2 [3..4] next_bout (0.0), fight [5..6] won with 1 crew dead,
    #         post-fight [7..7] victory (0.0).
    assert [
        (s["start"], s["end"], s["sector"], s["end_kind"], s["survival_reward"]) for s in traces[1].macro_segments
    ] == [
        (0, 2, 1, "next_sector", 0.0),
        (3, 4, 2, "next_bout", 0.0),
        (7, 7, 2, "victory", 0.0),
    ]
    expected_s1_c3b = 1.0 - 0.4 * (6 / 30) - 0.4 * (1 / 3) - 0.2 * (49 / 147)
    assert len(traces[1].survival_bouts) == 1
    assert traces[1].survival_bouts[0]["survival_reward"] == pytest.approx(expected_s1_c3b, abs=1e-12)

    # Seed 2: crew wipe in combat -> C3b == -1.0 AND bad_death=True forfeits +50 scrap!
    assert traces[2].survival_bouts[0]["survival_reward"] == -1.0
    assert traces[2].terminal_crew_count == 0
    # Seed 3: hull defeat with living crew -> C3b == -0.8 and bad_death=False keeps +47 scrap above floor.
    assert traces[3].survival_bouts[0]["survival_reward"] == pytest.approx(-0.8)
    assert traces[3].terminal_crew_count == 3
    # Seed 4: non-combat suffocation defeat -> end_kind="non_combat_defeat", survival_reward=-1.0, bad_death=True!
    assert traces[4].survival_bouts == []
    assert [(s["start"], s["end"], s["end_kind"], s["survival_reward"]) for s in traces[4].macro_segments] == [
        (0, 1, "non_combat_defeat", -1.0)
    ]

    # Exact oracle verification for targets and standardized advantages across all 4 episodes.
    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch.picks), dtype=bool)
    for seed in (1, 2, 3, 4):
        tr = traces[seed]
        assert all(v == 0.0 for v in (*tr.a, *tr.b))
        bad_death = (tr.outcome == "defeat") and ((not tr.state_combat[-1]) or (tr.terminal_crew_count == 0))
        assert bad_death is (seed in (2, 4))
        ef_seq = [e + 3 * f for e, f in zip(tr.equipment, tr.fuel, strict=True)]
        ef_r = equip_fuel_step_rewards(
            ef_seq, tr.terminal_equipment + 3 * tr.terminal_fuel, tr.outcome, bad_death=bad_death
        )
        g_ep, t_ep = survival_chains(tr.survival_bouts, tr.macro_segments, ef_r, [0.0] * len(ef_r), tr.state_combat)
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
    # Seed 3 macro target at t=0 strictly beats Seed 2 (crew wipe forfeit) by +47/2000!
    assert batch.target_b[traces[3].rows[0]].item() - batch.target_b[traces[2].rows[0]].item() == pytest.approx(
        47 / 2000, abs=1e-6
    )
    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        sd = float(np.std(sub))
        assert batch.diagnostics[f"raw_{name}_adv_std"] == pytest.approx(sd, abs=1e-12)
        assert batch.advantage.numpy()[mask] == pytest.approx((sub - np.mean(sub)) / sd, abs=1e-6)

    # Forging trace.state_combat against packed_seen.state_combat_mask or missing terminal_crew_count on defeat raises.
    tampered = captured["collector"]
    tampered.frames = captured["packed_frames"]
    tampered.traces[2].terminal_crew_count = None
    with pytest.raises(ValueError, match="defeat requires terminal crew count"):
        orig_batch(tampered, survival_settlement=True)
    tampered.traces[2].terminal_crew_count = 0

    tampered.traces[4].state_combat[0] = True
    tampered.traces[4].survival_bouts = [
        {
            "start": 0,
            "end": 0,
            "has_ship": False,
            "fight_number": None,
            "outcome": "timeout",
            "survival_reward": -1.0,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 0,
            "e_max_hull": 1,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        }
    ]
    tampered.traces[4].macro_segments[0]["start"] = 1
    with pytest.raises(ValueError, match="state_combat_mask disagrees"):
        orig_batch(tampered, survival_settlement=True)

    # Runner _launch: --survival-settlement + --split-critic, grader_rate=3e-4, events macro_segments, resume & eval.
    runs, state_dir = tmp_path / "surv_runs", tmp_path / "surv_state"
    state_dir.mkdir()
    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 2,
        "episodes": 2,
        "rate": 3e-5,
        "room_links": True,
        "route_distance": True,
        "repair_crew": True,
        "center_rooms": True,
        "oxygen_response": True,
        "split_critic": True,
        "survival_settlement": True,
    }
    with pytest.raises(ValueError, match="requires --split-critic"):
        no_split = tmp_path / "surv_no_split"
        no_split.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"split_critic": None})),
            runs,
            no_split,
            "clean",
            bundle,
            bridge.local_command(),
        )
    for bad_combo in (
        {"split_critic": False},
        {"bout_settlement": True},
        {"bout_settlement": False},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
        {"survival_settlement": 1},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    fullgame_runner._launch(SimpleNamespace(**base_args), runs, state_dir, "clean", bundle, bridge.local_command())
    ckpt_1 = torch.load(state_dir / "checkpoint.pt", weights_only=True)
    assert ckpt_1["model"]["version"] == model.SPLIT_CRITIC_VERSION == 9
    assert ckpt_1["model"]["split_critic"] is True
    assert ckpt_1["config"]["split_critic"] is True
    assert ckpt_1["config"]["survival_settlement"] is True
    assert ckpt_1["config"]["settings"]["rate"] == 3e-5
    assert ckpt_1["config"]["settings"]["grader_rate"] == 3e-4
    assert ckpt_1["picker"]["param_groups"][0]["lr"] == 3e-5
    assert ckpt_1["grader"]["param_groups"][0]["lr"] == 3e-4
    ppo_events = [
        json.loads(line)
        for line in (state_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "ppo"
    ]
    assert len(ppo_events) == 1 and "bouts" in ppo_events[0] and "macro_segments" in ppo_events[0]
    assert ppo_events[0]["macro_segments"] >= 2

    # Resume tampering rejections.
    for bad_resume in (
        {"survival_settlement": False},
        {"split_critic": False},
        {"survival_settlement": None, "bout_settlement": True},
        {"survival_settlement": None, "bout_settlement": False},
        {"survival_settlement": None, "clear_settlement": True},
        {"survival_settlement": None, "zero_actor_baseline": True},
        {"survival_settlement": None, "zero_actor_baseline": False},
        {"survival_settlement": None, "actor_baseline_scrap": 195},
        {"survival_settlement": None, "elapsed_actor": True},
        {"survival_settlement": None, "elapsed_actor": False},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable"):
            fullgame_runner._launch(
                SimpleNamespace(**(base_args | {"resume": True, "episodes": 4} | bad_resume)),
                runs,
                state_dir,
                "clean",
                bundle,
                bridge.local_command(),
            )

    # Tampering initial.pt survival_settlement is caught by _restore_run.
    initial_path = state_dir / "initial.pt"
    orig_initial_bytes = initial_path.read_bytes()
    tampered_initial = torch.load(initial_path, weights_only=True)
    del tampered_initial["config"]["survival_settlement"]
    torch.save(tampered_initial, initial_path)
    ckpt_mut = torch.load(state_dir / "checkpoint.pt", weights_only=True)
    orig_ckpt_bytes = (state_dir / "checkpoint.pt").read_bytes()
    ckpt_mut["initial_sha256"] = fullgame_runner.file_hash(initial_path)
    torch.save(ckpt_mut, state_dir / "checkpoint.pt")
    try:
        with pytest.raises(ValueError, match="resume conditions changed: survival settlement"):
            fullgame_runner._launch(
                SimpleNamespace(
                    **(base_args | {"resume": True, "episodes": 4, "split_critic": None, "survival_settlement": None})
                ),
                runs,
                state_dir,
                "clean",
                bundle,
                bridge.local_command(),
            )
    finally:
        initial_path.write_bytes(orig_initial_bytes)
        (state_dir / "checkpoint.pt").write_bytes(orig_ckpt_bytes)

    # Resume with --split-critic and --survival-settlement omitted inherits both and matches uninterrupted run!
    fullgame_runner._launch(
        SimpleNamespace(
            **(base_args | {"resume": True, "episodes": 4, "split_critic": None, "survival_settlement": None})
        ),
        runs,
        state_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    resumed = torch.load(state_dir / "checkpoint.pt", weights_only=True)

    direct_dir = tmp_path / "direct_surv"
    direct_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 4})),
        tmp_path / "direct_surv_runs",
        direct_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    direct = torch.load(direct_dir / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(resumed["model"]["state_dict"], direct["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(resumed[opt_key]["state"], direct[opt_key]["state"], rtol=0, atol=0)

    # Eval rejects --survival-settlement and omits it from eval checkpoint config.
    eval_dir = tmp_path / "eval_surv"
    eval_dir.mkdir()
    with pytest.raises(ValueError, match="--survival-settlement requires train mode"):
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": "eval-surv-bad",
                        "episodes": 1,
                        "question": "Q",
                        "checkpoint": state_dir / "checkpoint.pt",
                    }
                )
            ),
            runs,
            eval_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-surv-ok",
                    "episodes": 1,
                    "question": "Q",
                    "checkpoint": state_dir / "checkpoint.pt",
                    "split_critic": None,
                    "survival_settlement": None,
                }
            )
        ),
        runs,
        eval_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    eval_ckpt = torch.load(eval_dir / "checkpoint.pt", weights_only=True)
    assert eval_ckpt["model"]["version"] == 9 and "survival_settlement" not in eval_ckpt["config"]

    # CLI argparse rejects conflicting --survival-settlement combinations via SystemExit.
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "train",
                "--name",
                "cli-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--survival-settlement",
                "--bout-settlement",
            ]
        )


def test_crew_survival_v10_launch_from_bare_v8_resume_eval_and_rejections(local_train, tmp_path):
    torch.manual_seed(2026)
    bundle = synthetic_bundle(oxygen=True, medbay=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    v8_payload = model.checkpoint(v8_net)
    assert v8_payload["version"] == model.OXYGEN_RESPONSE_VERSION == 8
    bare_v8 = tmp_path / "bare_v8.pt"
    torch.save({"model": v8_payload, "provenance": {"source": "bare-v8"}}, bare_v8)

    runs = tmp_path / "runs"
    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 2,
        "episodes": 2,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "split_critic": True,
        "crew_survival": True,
        "survival_settlement": True,
    }

    # Rejections before launch: missing/disabled split_critic or non-boolean crew_survival.
    with pytest.raises(ValueError, match="requires split critic"):
        bad_dir = tmp_path / "no_split_from_v8"
        bad_dir.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"split_critic": None, "survival_settlement": None})),
            runs,
            bad_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
    for bad_combo in (
        {"split_critic": False, "survival_settlement": None},
        {"crew_survival": 1},
        {"crew_survival": "yes"},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Fresh launch from bare v8 weights with --split-critic --crew-survival --survival-settlement --rate 0.0001.
    state_v10 = tmp_path / "train_v10"
    state_v10.mkdir()
    fullgame_runner._launch(SimpleNamespace(**base_args), runs, state_v10, "clean", bundle, bridge.local_command())

    initial = torch.load(state_v10 / "initial.pt", weights_only=True)
    ckpt_1 = torch.load(state_v10 / "checkpoint.pt", weights_only=True)
    for archive in (initial, ckpt_1):
        assert archive["model"]["version"] == model.CREW_SURVIVAL_VERSION == 10
        assert archive["model"]["crew_survival"] is True
        assert archive["model"]["split_critic"] is True
        assert archive["config"]["crew_survival"] is True
        assert archive["config"]["split_critic"] is True
        assert archive["config"]["survival_settlement"] is True
        assert archive["config"]["settings"]["rate"] == 1e-4
        assert archive["config"]["settings"]["grader_rate"] == 3e-4

    # Initial v10 weights preserve bare v8 tensors (except zeroed value output layers from add_split_critic)
    # bit-for-bit and start crew_survival with zero weights & +/-log(8).
    init_net = model.restore(initial["model"], schema, priors=bundle)
    zeroed_by_split = {"expected.2.weight", "expected.2.bias", "graded.2.weight", "graded.2.bias"}
    for key, tensor in v8_net.state_dict().items():
        if key in zeroed_by_split:
            assert init_net.state_dict()[key].count_nonzero() == 0
        else:
            assert torch.equal(tensor, init_net.state_dict()[key])
    assert init_net.crew_survival.weight.count_nonzero() == 0
    expected_bias = torch.tensor(
        [math.log(8), -math.log(8), -math.log(8), math.log(8), -math.log(8), -math.log(8)],
        dtype=init_net.crew_survival.bias.dtype,
    )
    torch.testing.assert_close(init_net.crew_survival.bias, expected_bias)

    # Also build a v9 run checkpoint from bare v8 to verify eval of v9 with --crew-survival omitted.
    state_v9 = tmp_path / "train_v9"
    state_v9.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"name": "train-v9", "crew_survival": None})),
        runs,
        state_v9,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_v9 = torch.load(state_v9 / "checkpoint.pt", weights_only=True)
    assert ckpt_v9["model"]["version"] == model.SPLIT_CRITIC_VERSION == 9
    assert "crew_survival" not in ckpt_v9["model"] and "crew_survival" not in ckpt_v9["config"]

    # Eval v10 initial.pt, v10 checkpoint.pt, and v9 checkpoint.pt with --crew-survival omitted.
    for label, source, expected_version in (
        ("eval-v10-init", state_v10 / "initial.pt", 10),
        ("eval-v10-ckpt", state_v10 / "checkpoint.pt", 10),
        ("eval-v9-ckpt", state_v9 / "checkpoint.pt", 9),
    ):
        eval_dir = tmp_path / label
        eval_dir.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": label,
                        "episodes": 1,
                        "workers": 1,
                        "question": "eval crew survival",
                        "checkpoint": source,
                        "split_critic": None,
                        "crew_survival": None,
                        "survival_settlement": None,
                    }
                )
            ),
            runs,
            eval_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
        ev = torch.load(eval_dir / "checkpoint.pt", weights_only=True)
        assert ev["model"]["version"] == expected_version
        assert ev["config"].get("crew_survival") is (True if expected_version == 10 else None)
        assert "survival_settlement" not in ev["config"]
        ref = torch.load(source, weights_only=True)["model"]
        torch.testing.assert_close(ev["model"]["state_dict"], ref["state_dict"], rtol=0, atol=0)

    # Reject eval enabling crew_survival on v9 run checkpoint or disabling it on v10 checkpoint.
    for label, source, flag, match in (
        ("eval-v9-convert", state_v9 / "checkpoint.pt", True, "bare initial"),
        ("eval-v10-disable", state_v10 / "checkpoint.pt", False, "cannot disable crew survival"),
    ):
        bad_eval = tmp_path / label
        bad_eval.mkdir()
        with pytest.raises(ValueError, match=match):
            fullgame_runner._launch(
                SimpleNamespace(
                    **(
                        base_args
                        | {
                            "mode": "eval",
                            "name": label,
                            "episodes": 1,
                            "workers": 1,
                            "question": "bad eval",
                            "checkpoint": source,
                            "split_critic": None,
                            "crew_survival": flag,
                            "survival_settlement": None,
                        }
                    )
                ),
                runs,
                bad_eval,
                "clean",
                bundle,
                bridge.local_command(),
            )

    # Resume rejections: disabling crew_survival or split_critic, or tampering initial.pt / checkpoint.pt.
    for bad_resume, match in (
        ({"crew_survival": False}, "cannot disable crew survival"),
        ({"split_critic": False}, "resume conditions changed|cannot disable"),
    ):
        with pytest.raises(ValueError, match=match):
            fullgame_runner._launch(
                SimpleNamespace(**(base_args | {"resume": True, "episodes": 4} | bad_resume)),
                runs,
                state_v10,
                "clean",
                bundle,
                bridge.local_command(),
            )

    init_path = state_v10 / "initial.pt"
    ckpt_path = state_v10 / "checkpoint.pt"
    orig_init_bytes = init_path.read_bytes()
    orig_ckpt_bytes = ckpt_path.read_bytes()
    try:
        tampered_init = torch.load(init_path, weights_only=True)
        del tampered_init["config"]["crew_survival"]
        torch.save(tampered_init, init_path)
        tampered_ckpt = torch.load(ckpt_path, weights_only=True)
        tampered_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_path)
        torch.save(tampered_ckpt, ckpt_path)
        with pytest.raises(ValueError, match="resume conditions changed: crew survival"):
            fullgame_runner._launch(
                SimpleNamespace(
                    **(
                        base_args
                        | {
                            "resume": True,
                            "episodes": 4,
                            "split_critic": None,
                            "crew_survival": None,
                            "survival_settlement": None,
                        }
                    )
                ),
                runs,
                state_v10,
                "clean",
                bundle,
                bridge.local_command(),
            )
    finally:
        init_path.write_bytes(orig_init_bytes)
        ckpt_path.write_bytes(orig_ckpt_bytes)

    try:
        tampered_ckpt = torch.load(ckpt_path, weights_only=True)
        del tampered_ckpt["config"]["crew_survival"]
        torch.save(tampered_ckpt, ckpt_path)
        with pytest.raises(ValueError, match="crew survival settings differ"):
            fullgame_runner._launch(
                SimpleNamespace(
                    **(
                        base_args
                        | {
                            "resume": True,
                            "episodes": 4,
                            "split_critic": None,
                            "crew_survival": None,
                            "survival_settlement": None,
                        }
                    )
                ),
                runs,
                state_v10,
                "clean",
                bundle,
                bridge.local_command(),
            )
    finally:
        ckpt_path.write_bytes(orig_ckpt_bytes)

    # Resume with flags omitted inherits v10 + survival_settlement and matches uninterrupted run bit-for-bit.
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "resume": True,
                    "episodes": 4,
                    "split_critic": None,
                    "crew_survival": None,
                    "survival_settlement": None,
                }
            )
        ),
        runs,
        state_v10,
        "clean",
        bundle,
        bridge.local_command(),
    )
    resumed = torch.load(ckpt_path, weights_only=True)

    direct_dir = tmp_path / "direct_v10"
    direct_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 4})),
        tmp_path / "direct_v10_runs",
        direct_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    direct = torch.load(direct_dir / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(resumed["model"]["state_dict"], direct["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(resumed[opt_key]["state"], direct[opt_key]["state"], rtol=0, atol=0)

    # CLI argparse rejects --crew-survival --no-split-critic via SystemExit.
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "train",
                "--name",
                "cli-crew-survival-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--crew-survival",
                "--no-split-critic",
            ]
        )


def _o2_obs(
    *,
    p_hull=30,
    p_max=30,
    crew_bars=(49, 49, 49),
    oxygen=100,
    o2_health=1,
    o2_eff=1,
    include_o2=True,
    jumping=False,
    intruder=False,
    enemy=None,
):
    base = _surv_obs(p_hull=p_hull, p_max=p_max, crew_bars=crew_bars, jumping=jumping, intruder=intruder, enemy=enemy)
    systems = [{"id": 0, "health": 2, "effective_power": 2}]
    if include_o2:
        systems.append({"id": 2, "health": o2_health, "effective_power": o2_eff})
    base["player"]["oxygen"] = oxygen
    base["player"]["systems"] = systems
    return base


def test_visible_o2_state_and_survival_bout_o2_tracking():
    # Normal, depowered, broken, missing O2 system.
    assert visible_o2_state(_o2_obs(oxygen=85, o2_health=1, o2_eff=1)) == (85, False)
    assert visible_o2_state(_o2_obs(oxygen=40, o2_health=1, o2_eff=0)) == (40, True)
    assert visible_o2_state(_o2_obs(oxygen=60, o2_health=0, o2_eff=1)) == (60, True)
    assert visible_o2_state(_o2_obs(oxygen=0, include_o2=False)) == (0, True)
    assert visible_o2_state(_o2_obs(oxygen=100, o2_health=2, o2_eff=2)) == (100, False)

    # Strict rejections: bad oxygen, duplicate O2, bad health/effective_power/types.
    dup_obs = _o2_obs()
    dup_obs["player"]["systems"].append({"id": 2, "health": 1, "effective_power": 1})
    for bad in (
        {"player": None},
        _o2_obs(oxygen=-1),
        _o2_obs(oxygen=101),
        _o2_obs(oxygen=80.0),
        _o2_obs(oxygen=True),
        _o2_obs(oxygen=None),
        _o2_obs(o2_health=-1),
        _o2_obs(o2_health=None),
        _o2_obs(o2_eff=-1),
        _o2_obs(o2_eff=True),
        {"player": {"oxygen": 100, "systems": None}},
        {"player": {"oxygen": 100, "systems": ["bad"]}},
        {"player": {"oxygen": 100, "systems": [{"id": None}]}},
        dup_obs,
    ):
        with pytest.raises(ValueError):
            visible_o2_state(bad)

    # SurvivalBoutTracker(track_o2=True) tracks bout_o2 in parallel without altering SURVIVAL_BOUT_KEYS!
    st = SurvivalBoutTracker(track_o2=True)
    st.observe(_o2_obs(oxygen=100, o2_health=1, o2_eff=1), 0)
    st.step({"type": "jump"}, True, _o2_obs(oxygen=100, enemy=_bout_enemy()), 1)
    st.step(
        {"type": "advance_short"},
        True,
        _o2_obs(p_hull=27, oxygen=45, o2_health=0, o2_eff=0, enemy=_bout_enemy(hull=0, destroyed=True)),
        1,
    )
    bouts = st.finish(
        {"type": "wait"},
        True,
        "victory",
        terminal_player_hull=27,
        terminal_enemy_hull=0,
        terminal_crew_count=3,
        terminal_crew_hp=147,
        terminal_ship_o2=80,
        terminal_o2_down=False,
    )
    assert len(bouts) == 1 and set(bouts[0]) == SURVIVAL_BOUT_KEYS
    assert st.bout_o2 == [{"end_ship_o2": 45, "end_o2_down": True}]
    assert survival_bout_o2_equal(st.bout_o2, [{"end_ship_o2": 45, "end_o2_down": True}])
    assert not survival_bout_o2_equal(st.bout_o2, [{"end_ship_o2": 45, "end_o2_down": False}])
    validate_survival_bout_o2(st.bout_o2, bouts)

    # Frozen timeout allows (None, None) O2; non-frozen timeout requires real values; half-None rejected.
    st_frozen = SurvivalBoutTracker(track_o2=True)
    st_frozen.observe(_o2_obs(enemy=_bout_enemy()), 1)
    frozen_bouts = st_frozen.finish(
        {"type": "advance_short"},
        False,
        "game froze",
        terminal_player_hull=None,
        terminal_enemy_hull=None,
        terminal_crew_count=None,
        terminal_crew_hp=None,
        terminal_ship_o2=None,
        terminal_o2_down=None,
    )
    assert st_frozen.bout_o2 == [{"end_ship_o2": None, "end_o2_down": None}]
    validate_survival_bout_o2(st_frozen.bout_o2, frozen_bouts)
    for bad_o2 in (
        [{"end_ship_o2": None, "end_o2_down": True}],
        [{"end_ship_o2": 80, "end_o2_down": None}],
        [{"end_ship_o2": 101, "end_o2_down": False}],
        [{"end_ship_o2": 80, "end_o2_down": 1}],
        [],
        [{"end_ship_o2": 80}],
    ):
        with pytest.raises(ValueError):
            validate_survival_bout_o2(bad_o2, frozen_bouts)
    with pytest.raises(ValueError):
        validate_survival_bout_o2([{"end_ship_o2": None, "end_o2_down": None}], bouts)


def test_pause_zero_weights_and_paced_survival_chains_exact():
    # 1. PauseInv_zero weights across combat/macro boundaries and >0 frame steps.
    frames = [0, 0, 0, 30, 0, 0, 0, 0, 15]
    sc = [False, False, True, True, True, True, False, False, False]
    w = pause_zero_weights(frames, sc)
    # Run [0..1] (macro, L=2 -> 0.5), [2] (combat, L=1 -> 1.0), [3] (>0 -> 1.0),
    # [4..5] (combat, L=2 -> 0.5), [6..7] (macro, L=2 -> 0.5), [8] (>0 -> 1.0).
    assert w == pytest.approx([0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0])
    for bad_f, bad_sc in (([], []), ([0], [True, False]), ([-1], [True]), ([0], [1]), ([True], [False])):
        with pytest.raises(ValueError):
            pause_zero_weights(bad_f, bad_sc)

    # 2. C3c_o2 + C3c_link_fold05 + CombatExc005 (streaks, resets, cap, touching bouts) + ImmRef020 (no suffix leak).
    def mk_bout(start, end, outcome, reward, *, has_ship=True, fight_number=1):
        return {
            "start": start,
            "end": end,
            "has_ship": has_ship,
            "fight_number": fight_number if has_ship else None,
            "outcome": outcome,
            "survival_reward": reward,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 10 if has_ship else 0,
            "e_max_hull": 10 if has_ship else 1,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        }

    def mk_seg(start, end, end_kind, reward, *, sector=1, end_hp=147):
        return {
            "start": start,
            "end": end,
            "sector": sector,
            "end_kind": end_kind,
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3 if end_hp else 0,
            "end_crew_hp": end_hp,
            "survival_reward": reward,
        }

    # Episode A (length 19):
    # [0..13]: won bout (C3b=1.0), end_ship_o2=40 (o2_pen = 0.25*0.5 + 0.15 = 0.275), followed by post-bout suffocation
    #          macro segment [14..18] (non_combat_defeat, surv=-1.0 -> fold 0.5*-1.0 = -0.5)!
    #          -> C3c base = 1.0 - 0.275 - 0.5 = 0.225!
    #          frames in [0..13]: 13 consecutive zeros ([0..12]) + 1 advancing frame ([13]=30).
    #          streaks 1..13, 0 -> exc_pen: 0, 0, -0.005, ..., -0.050 (streak 12), -0.050 (streak 13 cap), 0.
    #          refusal at t=4 (combat) and t=15 (macro): -0.20 ONLY on t=4 and t=15 (zero leakage to t=3 or t=14!).
    #          macro [14..18]: 5 consecutive 0-frame non-combat steps -> exc_pen MUST be 0.0 on all macro steps!
    sc_a = [True] * 14 + [False] * 5
    frames_a = [0] * 13 + [30] + [0] * 5
    acc_a = [True] * 19
    acc_a[4] = False
    acc_a[15] = False
    ef_a = [0.0] * 18 + [-0.1]
    est_a = [0.05] * 19
    bouts_a = [mk_bout(0, 13, "won", 1.0)]
    o2_a = [{"end_ship_o2": 40, "end_o2_down": True}]
    segs_a = [mk_seg(14, 18, "non_combat_defeat", -1.0, end_hp=0)]

    gains_a, targets_a = paced_survival_chains(bouts_a, o2_a, segs_a, ef_a, est_a, sc_a, frames_a, acc_a)
    expected_base_c = 1.0 - (0.25 * 0.5 + 0.15) - 0.5  # 0.225
    for t in range(14):
        streak = t + 1 if t < 13 else 0
        exc = -0.005 * min(10, streak - 2) if streak > 2 else 0.0
        ref = -0.20 if t == 4 else 0.0
        assert targets_a[t] == pytest.approx(expected_base_c + exc + ref, abs=1e-12)
        assert gains_a[t] == pytest.approx(targets_a[t] - 0.05, abs=1e-12)
    # Verify exact cap at streak 12 and 13 (t=11 and t=12 both get -0.050) and NO refusal leak to t=3!
    assert targets_a[11] == pytest.approx(expected_base_c - 0.050, abs=1e-12)
    assert targets_a[12] == pytest.approx(expected_base_c - 0.050, abs=1e-12)
    assert targets_a[3] == pytest.approx(expected_base_c - 0.010, abs=1e-12)
    assert targets_a[4] == pytest.approx(expected_base_c - 0.015 - 0.20, abs=1e-12)
    # Non-combat [14..18]: base = -1.0 + (-0.1) = -1.1; NO excess pause penalty; refusal -0.20 ONLY at t=15!
    for t in range(14, 19):
        ref = -0.20 if t == 15 else 0.0
        assert targets_a[t] == pytest.approx(-1.1 + ref, abs=1e-12)

    # Episode B: Touching bouts [0..3] (gotaway=0.0, low O2 ignored) and [4..7] (won=0.8, O2=85>=80 -> 0 pen,
    #            o2_down=False, terminal victory so no next_seg!).
    #            Verify combat_zero_streak resets at t=4 (start of 2nd bout)!
    sc_b = [True] * 8
    frames_b = [0] * 8
    acc_b = [True] * 8
    ef_b = [0.0] * 8
    bouts_b = [mk_bout(0, 3, "gotaway", 0.0, fight_number=1), mk_bout(4, 7, "won", 0.8, fight_number=2)]
    o2_b = [{"end_ship_o2": 10, "end_o2_down": True}, {"end_ship_o2": 85, "end_o2_down": False}]
    _, targets_b = paced_survival_chains(bouts_b, o2_b, [], ef_b, [0.0] * 8, sc_b, frames_b, acc_b)
    # Bout 0 (gotaway): base=0.0 (NO o2_pen), streaks 1,2,3,4 -> 0, 0, -0.005, -0.010.
    assert targets_b[:4] == pytest.approx([0.0, 0.0, -0.005, -0.010], abs=1e-12)
    # Bout 1 (won, O2=85, o2_down=False): base=0.8, streak RESET at t=4 -> 1,2,3,4 -> 0.8, 0.8, 0.795, 0.790!
    assert targets_b[4:] == pytest.approx([0.8, 0.8, 0.795, 0.790], abs=1e-12)


def test_weighted_standardize_and_bridge_shadow_verifier_o2_forgeries(monkeypatch):
    # 1. Weighted _standardize exact moments & diagnostics.
    gain = torch.tensor([1.0, 1.0, 1.0, 5.0, -2.0, 4.0], dtype=torch.float64)
    combat = torch.tensor([True, True, True, True, False, False])
    weights = torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0, 0.5, 1.5], dtype=torch.float32)
    std_gain, diag = _standardize(gain, combat, weights=weights)
    assert diag["effective_combat_weight"] == pytest.approx(2.0, abs=1e-6)
    assert diag["effective_macro_weight"] == pytest.approx(2.0, abs=1e-6)
    # Combat weighted mean = (1*1 + 1*5)/2 = 3.0, weighted std = 2.0 -> standardized = [-1, -1, -1, +1]!
    assert diag["raw_combat_adv_std"] == pytest.approx(2.0, abs=1e-6)
    assert std_gain[:4].tolist() == pytest.approx([-1.0, -1.0, -1.0, 1.0], abs=1e-6)
    # Macro weighted mean = (0.5*-2 + 1.5*4)/2 = 2.5, weighted var = (0.5*20.25 + 1.5*2.25)/2 = 6.75!
    macro_std = math.sqrt(6.75)
    assert diag["raw_macro_adv_std"] == pytest.approx(macro_std, abs=1e-6)
    assert std_gain[4:].tolist() == pytest.approx([(-2.0 - 2.5) / macro_std, (4.0 - 2.5) / macro_std], abs=1e-6)
    # Weighted mean ~ 0 and weighted variance ~ 1 in each group.
    for mask in (combat, ~combat):
        w_g = weights[mask].double()
        z_g = std_gain[mask].double()
        assert float((w_g * z_g).sum() / w_g.sum()) == pytest.approx(0.0, abs=1e-6)
        assert float((w_g * z_g.pow(2)).sum() / w_g.sum()) == pytest.approx(1.0, abs=1e-6)
    # Invalid weights rejected.
    for bad_w in (torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0]), torch.tensor([1.0, float("nan"), 1.0, 1.0, 1.0, 1.0])):
        with pytest.raises(ValueError, match="sample weights"):
            _standardize(gain, combat, weights=bad_w)

    # 2. BridgeEpisode shadow verifier rejects forged terminal O2 and survival_bout_o2!
    bundle = synthetic_bundle()

    def run_hijacked_o2(mutator, expected_match):
        ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
        net = _build_split_net(bundle, ep._schema)
        receive = ep._readline

        def hijacked_readline():
            msg = receive()
            if msg["type"] == "done":
                mutator(msg["info"])
            return msg

        monkeypatch.setattr(ep, "_readline", hijacked_readline)
        with pytest.raises(bridge.BridgeFault, match=expected_match) as exc_info:
            collect_update(
                net,
                [ep],
                torch.Generator().manual_seed(3),
                decisions=4,
                episode_limit=1,
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=lambda *_: None,
                paced_survival_settlement=True,
            )
        assert exc_info.value.error == "InvalidReply"

    run_hijacked_o2(lambda info: info.__setitem__("terminal_ship_o2", 101), "terminal O2")
    run_hijacked_o2(lambda info: info.__setitem__("terminal_o2_down", 0), "terminal O2")
    run_hijacked_o2(lambda info: info.pop("terminal_ship_o2"), "missing terminal O2")
    run_hijacked_o2(lambda info: info.__setitem__("survival_bout_o2", []), "survival_bout_o2 length")
    run_hijacked_o2(
        lambda info: info["survival_bout_o2"][0].__setitem__("end_ship_o2", 50),
        "worker survival bout O2 differs",
    )

    # Frozen outcome forging non-None terminal O2 and refused zero-frame changing terminal O2 are rejected!
    class FreezeOnFirstO2(VoyageGame):
        def do(self, _action, _shown, _readings):
            raise GameFrozen("frozen")

    spec = FullGameSpec(1, expose_hidden=False).to_dict() | {"prices": price_table(bundle)}
    frozen_game = _worker.real_backend(spec, FreezeOnFirstO2())
    try:
        first = frozen_game.start()
        term = frozen_game.step(first["offers"][0])
        assert term["info"]["terminal_ship_o2"] is None and term["info"]["terminal_o2_down"] is None
    finally:
        frozen_game.close()

    with launch_test_episode(monkeypatch, bundle, 1, train=False) as ep:
        ep.reset()
        ep._last_offer = ep._last_offers[0]
        ep._prev_drone_parts = ep._obs["player"]["drone_parts"]
        ep._combat = combat_decision(ep._obs, ep._last_offer)
        ep._voyage.choosing(ep._obs, ep._last_offer)
        bad_frozen = copy.deepcopy(term)
        bad_frozen["info"]["terminal_ship_o2"] = 100
        bad_frozen["info"]["terminal_o2_down"] = True
        with pytest.raises(ValueError, match="frozen full-game outcome cannot carry terminal O2"):
            ep._fullgame_reply(bad_frozen, "step")
        with pytest.raises(ValueError, match="refused zero-frame action changed terminal O2"):
            ep._validate_terminal_o2({"terminal_ship_o2": 50, "terminal_o2_down": True}, "stalled", False, 0)


class PacedCohortGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        # Add an intact powered oxygen system (id=2) so O2 transitions are observable.
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            # Seed 1: jump -> 3 zero-frame combat steps (2nd refused, 3rd accepted -> streak 3 -> -0.005) ->
            #         advance_short wins fight with ship O2=40 & O2 depowered (o2_down=True) ->
            #         post-bout suffocation defeat (non_combat_defeat -> -1.0, 0.5 folded into won bout!).
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n in (3, 4, 5):
                # Zero-frame combat pause steps; step 4 is refused!
                if self.n == 4:
                    raise ActionError("busy")
            elif self.n == 6:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["oxygen"] = 40
                p["systems"][-1].update(power=0, effective_power=0, functioning=False)
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                for c in p["crew"]:
                    c["dead"] = True
                    c["health"] = 0
                self.raw.update(gameover=True, victory=False)
        else:
            # Seed 2: jump into combat -> clean win (O2=100, O2 up) -> victory!
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)


def paced_cohort_factory(spec):
    return _worker.real_backend(spec, PacedCohortGame())


def test_paced_survival_settlement_end_to_end_warmup_resume_crash_and_v11(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(20261217)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    # 1. End-to-end cohort verification against independent oracle (including refused action & 0-frame streak!).
    class RoutingPacedNet(model.Net):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._s1_combat_calls = 0

        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    self._s1_combat_calls += 1
                    want = "power_down" if self._s1_combat_calls <= 3 else "advance_short"
                elif in_combat:
                    want = "advance_short"
                elif rooms == 2 and (seen.values[i][seen.kinds[i] == self.schema.kind("player_ship")][0] is not None):
                    # After fight on seed 1, oxygen is 40 -> advance_short to suffocate; before fight -> open_map.
                    ps_row = (seen.kinds[i] == self.schema.kind("player_ship")).nonzero()[0, 0]
                    o2_slot = self.schema.fields[self.schema.kind("player_ship")].index("oxygen")
                    want = "advance_short" if float(seen.values[i, ps_row, o2_slot].item()) < 50 else "open_map"
                else:
                    want = "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingPacedNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:paced_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    settings = fullgame_runner._settings_for(1e-4, {"paced_survival_settlement": True})
    assert (settings.entropy_weight, settings.grader_epochs, settings.critic_warmup_updates, settings.grader_rate) == (
        0.001,
        4,
        3,
        3e-4,
    )
    collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(17),
        decisions=2,
        episode_limit=2,
        timers=dict.fromkeys(STAGES, 0.0),
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(
            net,
            ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate),
            b,
            settings,
            torch.Generator(),
            grader_only=True,
        ),
        paced_survival_settlement=True,
    )
    monkeypatch.setattr(Collector, "batch", orig_batch)
    traces, batch = captured["traces"], captured["batch"]
    assert batch.sample_weights is not None and batch.sample_weights.shape == batch.picks.shape
    assert traces[1].survival_bout_o2 == [{"end_ship_o2": 40, "end_o2_down": True}]
    assert traces[2].survival_bout_o2 == [{"end_ship_o2": 100, "end_o2_down": False}]
    assert traces[1].accepted[3] is False  # 4th decision (idx 3) was refused!
    assert traces[1].frames[2:5] == [0, 0, 0]  # 3-step combat zero-frame streak!
    assert batch.sample_weights[traces[1].rows[2:5]].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3], abs=1e-6)
    assert batch.sample_weights[traces[1].rows[5]].item() == pytest.approx(1.0, abs=1e-6)

    # Independent oracle check on targets, sample_weights, and weighted standardized advantages!
    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch.picks), dtype=bool)
    oracle_w = np.empty(len(batch.picks), dtype=np.float64)
    for seed in (1, 2):
        tr = traces[seed]
        bad_death = (tr.outcome == "defeat") and ((not tr.state_combat[-1]) or (tr.terminal_crew_count == 0))
        ef_seq = [e + 3 * f for e, f in zip(tr.equipment, tr.fuel, strict=True)]
        ef_r = equip_fuel_step_rewards(
            ef_seq, tr.terminal_equipment + 3 * tr.terminal_fuel, tr.outcome, bad_death=bad_death
        )
        g_ep, t_ep = paced_survival_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_r,
            tr.b,
            tr.state_combat,
            tr.frames,
            tr.accepted,
        )
        w_ep = pause_zero_weights(tr.frames, tr.state_combat)
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        oracle_w[tr.rows] = np.asarray(w_ep, dtype=np.float32).astype(np.float64)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        w_sub = oracle_w[mask]
        mu = float(np.sum(w_sub * sub) / np.sum(w_sub))
        sd = float(math.sqrt(np.sum(w_sub * (sub - mu) ** 2) / np.sum(w_sub)))
        assert batch.diagnostics[f"effective_{name}_weight"] == pytest.approx(float(np.sum(w_sub)), abs=1e-6)
        assert batch.diagnostics[f"raw_{name}_adv_std"] == pytest.approx(sd, abs=1e-6)
        assert batch.advantage.numpy()[mask] == pytest.approx((sub - mu) / sd, abs=1e-6)

    # 2. Runner _launch with v11 --atmosphere-safety + --paced-survival-settlement from bare v8 weights:
    #    4 cohorts of 1 episode -> 3 warmup updates (picker untouched!) + 4th joint PPO update (picker moves!),
    #    bit-exact resume across warmup boundaries, AND crash recovery during warmup without losing a warmup update!
    torch.manual_seed(2026)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_v11.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "paced_survival_settlement": True,
    }

    # Prerequisite & conflict rejections before launch.
    for bad_combo in (
        {"directional_airlocks": False},
        {"crew_survival": False},
        {"split_critic": False},
        {"atmosphere_safety": 1},
        {"paced_survival_settlement": 1},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))
    # Missing --directional-airlocks (None -> resolves to False on bare weights) refused by _launch!
    with pytest.raises(ValueError, match="requires --directional-airlocks"):
        no_dir = tmp_path / "v11_no_dir"
        no_dir.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"directional_airlocks": None})),
            tmp_path / "no_dir_runs",
            no_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
    # Missing --crew-survival refused by _launch!
    with pytest.raises(ValueError, match="requires crew survival"):
        no_cs = tmp_path / "v11_no_cs"
        no_cs.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"crew_survival": None})),
            tmp_path / "no_cs_runs",
            no_cs,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort run (cohorts 1..3 warmup, cohort 4 joint PPO).
    direct_runs, direct_state = tmp_path / "direct_v11_runs", tmp_path / "direct_v11_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.ATMOSPHERE_SAFETY_VERSION == 11
    assert direct_ckpt["config"]["atmosphere_safety"] is True
    assert direct_ckpt["config"]["directional_airlocks"] is True
    assert direct_ckpt["config"]["paced_survival_settlement"] is True
    assert direct_ckpt["config"]["settings"]["entropy_weight"] == 0.001
    assert direct_ckpt["config"]["settings"]["grader_epochs"] == 4
    assert direct_ckpt["config"]["settings"]["critic_warmup_updates"] == 3
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 3e-4

    direct_ppo = [
        json.loads(line)
        for line in (direct_state / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "ppo"
    ]
    assert len(direct_ppo) == 4
    for idx in range(3):
        m = direct_ppo[idx]["metrics"]
        assert (
            m.get("warmup") is True and m["steps"] == 0 and m["total_picker_steps"] == 0 and m["total_grader_steps"] > 0
        )
    assert "warmup" not in direct_ppo[3]["metrics"] and direct_ppo[3]["metrics"]["total_picker_steps"] > 0

    # Staged resume across warmup boundaries (1 -> 3 -> 4) with flags omitted:
    # - After cohort 3, picker weights & picker optimizer state are STILL bit-identical to initial.pt!
    # - After cohort 4, model & both optimizers match uninterrupted direct run bit-for-bit!
    res_runs, res_state = tmp_path / "res_v11_runs", tmp_path / "res_v11_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "paced_survival_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_after_3 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    init_res = torch.load(res_state / "initial.pt", weights_only=True)
    net_init = model.restore(init_res["model"], schema, priors=bundle)
    net_3 = model.restore(ckpt_after_3["model"], schema, priors=bundle)
    for p_init, p_3 in zip(net_init.picker(), net_3.picker(), strict=True):
        assert torch.equal(p_init.view(torch.uint8), p_3.view(torch.uint8))
    assert ckpt_after_3["picker"]["state"] == {}
    assert any(not torch.equal(a, b) for a, b in zip(net_init.grader(), net_3.grader(), strict=True))

    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_after_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    net_4 = model.restore(ckpt_after_4["model"], schema, priors=bundle)
    assert any(not torch.equal(a, b) for a, b in zip(net_init.picker(), net_4.picker(), strict=True))
    torch.testing.assert_close(ckpt_after_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_after_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Crash recovery during warmup: simulate SIGINT/process kill during attempt 2 of a 4-episode run ->
    # --recover-crash abandons attempt 2 WITHOUT consuming warmup #2, so attempts 3 & 4 are warmups #2 & #3,
    # and attempt 5 is the first joint PPO update!
    crash_runs, crash_state = tmp_path / "crash_v11_runs", tmp_path / "crash_v11_state"
    crash_state.mkdir()
    orig_runner_collect = fullgame_runner.collect_update
    collect_calls = [0]

    def crash_on_second(*args, **kwargs):
        collect_calls[0] += 1
        if collect_calls[0] == 2:
            raise KeyboardInterrupt("simulated kill mid-attempt-2")
        return orig_runner_collect(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "collect_update", crash_on_second)
        with pytest.raises(KeyboardInterrupt, match="simulated kill"):
            fullgame_runner._launch(
                SimpleNamespace(**(base_args | {"name": "crash-v11", "episodes": 4})),
                crash_runs,
                crash_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    assert (crash_state / "pending.json").exists() and not (crash_state / "fault.json").exists()
    fullgame_runner._launch(
        SimpleNamespace(
            **(omitted_resume | {"name": "crash-v11", "resume": False, "recover_crash": True, "episodes": 4})
        ),
        crash_runs,
        crash_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    crash_ppo = [
        json.loads(line)
        for line in (crash_state / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "ppo"
    ]
    assert [ev["attempt"] for ev in crash_ppo] == [1, 3, 4, 5]
    assert [ev["metrics"].get("warmup", False) for ev in crash_ppo] == [True, True, True, False]

    # Eval v11 initial.pt and checkpoint.pt omitting flags; reject --paced-survival-settlement in eval.
    for label, src in (
        ("eval-v11-init", direct_state / "initial.pt"),
        ("eval-v11-ckpt", direct_state / "checkpoint.pt"),
    ):
        ev_dir = tmp_path / label
        ev_dir.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": label,
                        "episodes": 1,
                        "question": "eval v11",
                        "checkpoint": src,
                        "directional_airlocks": None,
                        "split_critic": None,
                        "crew_survival": None,
                        "atmosphere_safety": None,
                        "paced_survival_settlement": None,
                    }
                )
            ),
            direct_runs,
            ev_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
        ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
        assert ev_ckpt["model"]["version"] == 11 and ev_ckpt["config"]["atmosphere_safety"] is True
        assert ev_ckpt["config"]["directional_airlocks"] is True
        assert "paced_survival_settlement" not in ev_ckpt["config"]

    with pytest.raises(ValueError, match="--paced-survival-settlement requires train mode"):
        bad_ev = tmp_path / "eval_v11_paced_bad"
        bad_ev.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": "eval-v11-paced-bad",
                        "episodes": 1,
                        "question": "bad",
                        "checkpoint": direct_state / "checkpoint.pt",
                        "directional_airlocks": None,
                        "split_critic": None,
                        "crew_survival": None,
                        "atmosphere_safety": None,
                    }
                )
            ),
            direct_runs,
            bad_ev,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Resume rejections & initial.pt tampering checks on v11 + paced_survival_settlement.
    for bad_res in (
        {"atmosphere_safety": False},
        {"directional_airlocks": False},
        {"paced_survival_settlement": False},
        {"paced_survival_settlement": None, "survival_settlement": True},
        {"paced_survival_settlement": None, "bout_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable|directional airlocks"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p = res_state / "initial.pt"
    ckpt_p = res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_key, match_txt in (
        ("atmosphere_safety", "atmosphere safety"),
        ("paced_survival_settlement", "paced survival settlement"),
    ):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_key]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {match_txt}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse rejects conflicting --paced-survival-settlement and --atmosphere-safety combinations.
    for bad_cli in (
        ["--paced-survival-settlement", "--survival-settlement"],
        ["--atmosphere-safety", "--no-directional-airlocks"],
        ["--atmosphere-safety", "--no-crew-survival"],
    ):
        with pytest.raises(SystemExit):
            fullgame_runner.main(
                ["train", "--name", "cli-v11-bad", "--first", "1", "--episodes", "1", "--dry-run", *bad_cli]
            )


def test_ends_pause_acts_and_critic_paced_survival_chains_exact():
    # 1. ENDS_PAUSE_ACTS matches ftlenv.frame.OPERATIONS strictly (advance_frame is False).
    assert isinstance(ENDS_PAUSE_ACTS, frozenset)
    assert set(ENDS_PAUSE_ACTS) == {"advance_short", "advance_medium", "advance_event"}
    assert "advance_frame" not in ENDS_PAUSE_ACTS

    def mk_bout(start, end, outcome, reward, *, has_ship=True, fight_number=1):
        return {
            "start": start,
            "end": end,
            "has_ship": has_ship,
            "fight_number": fight_number if has_ship else None,
            "outcome": outcome,
            "survival_reward": reward,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 10 if has_ship else 0,
            "e_max_hull": 10 if has_ship else 1,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        }

    def mk_seg(start, end, end_kind, reward, *, sector=1, end_hp=147):
        return {
            "start": start,
            "end": end,
            "sector": sector,
            "end_kind": end_kind,
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3 if end_hp else 0,
            "end_crew_hp": end_hp,
            "survival_reward": reward,
        }

    # 2. Episode A (length 60):
    #    [0..53] won bout (C3b=1.0), end_ship_o2=40 & end_o2_down=True -> o2_pen = 0.25*0.5 + 0.15 = 0.275,
    #            followed by post-bout suffocation macro [54..59] (surv=-1.0 -> 0.5 folded = -0.5)
    #            -> C3c base = 1.0 - 0.275 - 0.5 = 0.225.
    #            ends_pause: [0..49] False (streak 1..50; verifies 0 at 1..3, -0.02 at 4, -0.30 cap at 18 and 50!),
    #                        [50] True (resets streak -> 0.0), [51..53] False (streaks 1, 2, 3 -> 0.0!).
    #            macro [54..59]: all ends_pause=False -> MUST get 0.0 excess pause penalty!
    sc_a = [True] * 54 + [False] * 6
    ep_a = [False] * 50 + [True] + [False] * 3 + [False] * 6
    ef_a = [0.0] * 59 + [-0.1]
    est_a = [0.05] * 60
    bouts_a = [mk_bout(0, 53, "won", 1.0)]
    o2_a = [{"end_ship_o2": 40, "end_o2_down": True}]
    segs_a = [mk_seg(54, 59, "non_combat_defeat", -1.0, end_hp=0)]

    gains_a, targets_a = critic_paced_survival_chains(bouts_a, o2_a, segs_a, ef_a, est_a, sc_a, ep_a)
    expected_base_c = 1.0 - (0.25 * 0.5 + 0.15) - 0.5  # 0.225
    assert targets_a[0] == pytest.approx(expected_base_c, abs=1e-12)  # streak 1 -> 0
    assert targets_a[1] == pytest.approx(expected_base_c, abs=1e-12)  # streak 2 -> 0
    assert targets_a[2] == pytest.approx(expected_base_c, abs=1e-12)  # streak 3 -> 0
    assert targets_a[3] == pytest.approx(expected_base_c - 0.02, abs=1e-12)  # streak 4 -> -0.02
    assert targets_a[4] == pytest.approx(expected_base_c - 0.04, abs=1e-12)  # streak 5 -> -0.04
    assert targets_a[16] == pytest.approx(expected_base_c - 0.28, abs=1e-12)  # streak 17 -> -0.28
    assert targets_a[17] == pytest.approx(expected_base_c - 0.30, abs=1e-12)  # streak 18 -> -0.30 cap
    assert targets_a[18] == pytest.approx(expected_base_c - 0.30, abs=1e-12)  # streak 19 -> -0.30 cap
    assert targets_a[49] == pytest.approx(expected_base_c - 0.30, abs=1e-12)  # streak 50 -> -0.30 cap
    assert targets_a[50] == pytest.approx(expected_base_c, abs=1e-12)  # ends_pause=True -> reset
    assert targets_a[51:54] == pytest.approx([expected_base_c] * 3, abs=1e-12)  # streaks 1,2,3 -> 0
    for t in range(54, 60):
        assert targets_a[t] == pytest.approx(-1.1, abs=1e-12)
    for t in range(60):
        assert gains_a[t] == pytest.approx(targets_a[t] - 0.05, abs=1e-12)

    # 3. Episode B: Touching bouts [0..4] (gotaway=0.0, low O2 ignored) and [5..9] (won=0.8, O2=85, o2_down=False),
    #    followed by macro [10..11] and combat [12..16]. Verify resets on bout_starts AND on leaving combat!
    sc_b = [True] * 10 + [False] * 2 + [True] * 5
    ep_b = [False] * 17
    ef_b = [0.0] * 17
    bouts_b = [
        mk_bout(0, 4, "gotaway", 0.0, fight_number=1),
        mk_bout(5, 9, "won", 0.8, fight_number=2),
        mk_bout(12, 16, "won", 0.6, fight_number=3),
    ]
    o2_b = [
        {"end_ship_o2": 10, "end_o2_down": True},
        {"end_ship_o2": 85, "end_o2_down": False},
        {"end_ship_o2": 100, "end_o2_down": False},
    ]
    segs_b = [mk_seg(10, 11, "next_bout", 0.0)]
    _, targets_b = critic_paced_survival_chains(bouts_b, o2_b, segs_b, ef_b, [0.0] * 17, sc_b, ep_b)
    # Bout 0: streaks 1..5 -> 0, 0, 0, -0.02, -0.04
    assert targets_b[0:5] == pytest.approx([0.0, 0.0, 0.0, -0.02, -0.04], abs=1e-12)
    # Bout 1: reset at t=5 -> streaks 1..5 -> 0.8, 0.8, 0.8, 0.78, 0.76
    assert targets_b[5:10] == pytest.approx([0.8, 0.8, 0.8, 0.78, 0.76], abs=1e-12)
    # Macro [10..11]: 0.0
    assert targets_b[10:12] == pytest.approx([0.0, 0.0], abs=1e-12)
    # Bout 2 after macro: reset -> streaks 1..5 -> 0.6, 0.6, 0.6, 0.58, 0.56
    assert targets_b[12:17] == pytest.approx([0.6, 0.6, 0.6, 0.58, 0.56], abs=1e-12)

    # 4. Strict input validations.
    for bad_ep in ([False] * 59, [0] * 60, [None] * 60, "not-a-list"):
        with pytest.raises(ValueError):
            critic_paced_survival_chains(bouts_a, o2_a, segs_a, ef_a, est_a, sc_a, bad_ep)
    with pytest.raises(ValueError):
        critic_paced_survival_chains(bouts_a, o2_a, segs_a, [float("nan")] * 60, est_a, sc_a, ep_a)
    with pytest.raises(ValueError):
        critic_paced_survival_chains(bouts_a, o2_a, segs_a, ef_a, [True] * 60, sc_a, ep_a)


class CriticPacedCohortGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n in (3, 4, 5):
                # 3 zero-frame combat actions; n=4 refused (ZERO refusal penalty!).
                assert action["type"] == "power"
                if self.n == 4:
                    raise ActionError("busy")
            elif self.n == 6:
                # 1-frame advance_frame: sim_frames=1, accepted=True, BUT ends_pause=False -> streak=4 -> -0.02!
                assert action["type"] == "advance_frame"
                self.frames += 1
                self.raw["sim_time"] += 0.015625
            elif self.n == 7:
                # Refused advance_event: accepted=False -> ends_pause=False -> streak=5 -> -0.04!
                assert action["type"] == "advance_event"
                raise ActionError("busy")
            elif self.n == 8:
                # Accepted advance_medium: ends_pause=True -> resets streak -> 0.0!
                assert action["type"] == "advance_medium"
                self.frames += 120
                self.raw["sim_time"] += 2.0
            elif self.n == 9:
                # Zero-frame action after reset -> streak=1 -> 0.0.
                assert action["type"] == "power"
            elif self.n == 10:
                # Accepted advance_short wins fight with ship O2=40 & O2 down!
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["oxygen"] = 40
                p["systems"][-1].update(power=0, effective_power=0, functioning=False)
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                # Post-bout suffocation defeat.
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                for c in p["crew"]:
                    c["dead"] = True
                    c["health"] = 0
                self.raw.update(gameover=True, victory=False)
        else:
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                # Accepted advance_event: ends_pause=True -> clean win (O2=100, O2 up)!
                assert action["type"] == "advance_event"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)


def critic_paced_cohort_factory(spec):
    return _worker.real_backend(spec, CriticPacedCohortGame())


def test_critic_paced_survival_collector_batch_and_ends_pause_oracle(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261218)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    s1_combat_script = (
        "power_down",  # idx 2: accepted=True, ends_pause=False (streak 1)
        "power_down",  # idx 3: accepted=False, ends_pause=False (streak 2, ZERO refusal pen)
        "power_down",  # idx 4: accepted=True, ends_pause=False (streak 3)
        "advance_frame",  # idx 5: frames=1, accepted=True, ends_pause=False (streak 4 -> -0.02)
        "advance_event",  # idx 6: accepted=False, ends_pause=False (streak 5 -> -0.04)
        "advance_medium",  # idx 7: accepted=True, ends_pause=True (reset -> 0.0)
        "power_down",  # idx 8: accepted=True, ends_pause=False (streak 1 -> 0.0)
        "advance_short",  # idx 9: accepted=True, ends_pause=True (reset, wins bout)
    )

    class RoutingCriticPacedNet(model.Net):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._s1_combat_calls = 0

        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    want = s1_combat_script[self._s1_combat_calls]
                    self._s1_combat_calls += 1
                elif in_combat:
                    want = "advance_event"
                elif rooms == 2:
                    ps_row = (seen.kinds[i] == self.schema.kind("player_ship")).nonzero()[0, 0]
                    o2_slot = self.schema.fields[self.schema.kind("player_ship")].index("oxygen")
                    want = "advance_short" if float(seen.values[i, ps_row, o2_slot].item()) < 50 else "open_map"
                else:
                    want = "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingCriticPacedNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:critic_paced_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    settings = fullgame_runner._settings_for(1e-4, {"critic_paced_survival_settlement": True})
    assert (
        settings.rate,
        settings.gamma,
        settings.lam,
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.separate_va_clip,
        settings.entropy_pk_detached,
        settings.micro_chunk,
        settings.grader_rate,
    ) == (1e-4, 1.0, 0.95, 0.01, 2, 3, True, True, 64, 3e-4)
    # Bout4 --paced-survival-settlement settings remain 100% unchanged.
    old_settings = fullgame_runner._settings_for(1e-4, {"paced_survival_settlement": True})
    assert (old_settings.entropy_weight, old_settings.grader_epochs, old_settings.critic_warmup_updates) == (
        0.001,
        4,
        3,
    )

    collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(17),
        decisions=2,
        episode_limit=2,
        timers=dict.fromkeys(STAGES, 0.0),
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(
            net,
            ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate),
            b,
            settings,
            torch.Generator(),
            grader_only=True,
        ),
        critic_paced_survival_settlement=True,
    )
    monkeypatch.setattr(Collector, "batch", orig_batch)
    traces, batch = captured["traces"], captured["batch"]

    # sample_weights MUST be None; critic_weights MUST match pause_zero_weights!
    assert batch.sample_weights is None
    assert batch.critic_weights is not None and batch.critic_weights.shape == batch.picks.shape
    assert "effective_combat_weight" not in batch.diagnostics
    assert "effective_macro_weight" not in batch.diagnostics

    # Verify exact ends_pause capture on seed 1 and seed 2!
    # Seed 1: [open_map(F), jump(F), power(F), refused power(F), power(F), advance_frame(F),
    #          refused advance_event(F), advance_medium(T), power(F), advance_short(T), advance_short(T)]
    assert traces[1].ends_pause == [False, False, False, False, False, False, False, True, False, True, True]
    assert all(type(flag) is bool for flag in traces[1].ends_pause)
    assert traces[1].accepted[3] is False and traces[1].accepted[6] is False
    assert traces[1].frames[2:10] == [0, 0, 0, 1, 0, 120, 0, 30]
    # Seed 2: [open_map(F), jump(F), accepted advance_event(T), open_map(F)]
    assert traces[2].ends_pause == [False, False, True, False]
    assert all(type(flag) is bool for flag in traces[2].ends_pause)

    # Verify critic_weights: [2..4] zero-frame run of L=3 -> 1/3 each; [5] advance_frame (1 frame) -> 1.0;
    # [6] refused advance_event (0 frames, L=1) -> 1.0; [7] advance_medium -> 1.0; [8] power_down (L=1) -> 1.0.
    assert batch.critic_weights[traces[1].rows[2:5]].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3], abs=1e-6)
    assert batch.critic_weights[traces[1].rows[5:10]].tolist() == pytest.approx([1.0] * 5, abs=1e-6)

    # Independent oracle on targets (including ZERO refusal pen and advance_frame streak!), uniform advantage,
    # and critic_effective_{combat,macro}_weight diagnostics!
    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch.picks), dtype=bool)
    oracle_cw = np.empty(len(batch.picks), dtype=np.float64)
    for seed in (1, 2):
        tr = traces[seed]
        bad_death = (tr.outcome == "defeat") and ((not tr.state_combat[-1]) or (tr.terminal_crew_count == 0))
        ef_seq = [e + 3 * f for e, f in zip(tr.equipment, tr.fuel, strict=True)]
        ef_r = equip_fuel_step_rewards(
            ef_seq, tr.terminal_equipment + 3 * tr.terminal_fuel, tr.outcome, bad_death=bad_death
        )
        g_ep, t_ep = critic_paced_survival_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_r,
            tr.b,
            tr.state_combat,
            tr.ends_pause,
        )
        cw_ep = pause_zero_weights(tr.frames, tr.state_combat)
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        oracle_cw[tr.rows] = np.asarray(cw_ep, dtype=np.float32).astype(np.float64)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
    # Specifically verify refused steps (idx 3, idx 6) have ZERO refusal penalty and advance_frame (idx 5) gets -0.02!
    c3c_s1 = 1.0 - (0.25 * 0.5 + 0.15) - 0.5  # 0.225
    assert batch.target_b[traces[1].rows[2:10]].tolist() == pytest.approx(
        [c3c_s1, c3c_s1, c3c_s1, c3c_s1 - 0.02, c3c_s1 - 0.04, c3c_s1, c3c_s1, c3c_s1], abs=1e-6
    )
    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        mu = float(np.mean(sub))
        sd = float(np.std(sub, ddof=0))
        assert batch.diagnostics[f"{name}_decisions"] == int(mask.sum())
        assert batch.diagnostics[f"raw_{name}_adv_std"] == pytest.approx(sd, abs=1e-6)
        assert batch.diagnostics[f"critic_effective_{name}_weight"] == pytest.approx(
            float(np.sum(oracle_cw[mask])), abs=1e-6
        )
        assert batch.advantage.numpy()[mask] == pytest.approx((sub - mu) / sd, abs=1e-6)

    # Validation rejections on collect_update options & invalid Trajectory.ends_pause.
    non_split = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="split-critic"):
        collect_update(
            non_split,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=lambda *_: None,
            critic_paced_survival_settlement=True,
        )
    with pytest.raises(ValueError, match="requires training"):
        collect_update(
            net,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=None,
            critic_paced_survival_settlement=True,
        )
    for bad_other in (
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            collect_update(
                net,
                [],
                None,
                decisions=1,
                episode_limit=1,
                timers={},
                on_wave=None,
                update=lambda *_: None,
                critic_paced_survival_settlement=True,
                **bad_other,
            )
    for bad_ep in ([False], [0] * len(traces[1].rewards), tuple(traces[1].ends_pause)):
        bad_collector = Collector(
            net, None, train=True, temperature=1.0, timers={}, frames=[None] * len(traces[1].rows)
        )
        bad_tr = copy.deepcopy(traces[1])
        bad_tr.rows = list(range(len(bad_tr.rewards)))
        bad_tr.ends_pause = bad_ep
        bad_collector.traces[1] = bad_tr
        with pytest.raises(ValueError, match="ends_pause"):
            bad_collector.batch(critic_paced_survival_settlement=True)


def test_critic_paced_survival_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2026)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout5.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "critic_paced_survival_settlement": True,
    }

    # Prerequisite & mutual exclusivity rejections before launch.
    for bad_combo in (
        {"split_critic": False},
        {"critic_paced_survival_settlement": 1},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Missing --split-critic on non-split bare weights refused by _require_split_critic.
    with pytest.raises(ValueError, match="--critic-paced-survival-settlement requires --split-critic"):
        no_sc = tmp_path / "bout5_no_sc"
        no_sc.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"split_critic": None, "crew_survival": None, "atmosphere_safety": None})),
            tmp_path / "no_sc_runs",
            no_sc,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort run (3 warmup updates + 4th joint PPO update) with v11 architecture unchanged.
    direct_runs, direct_state = tmp_path / "direct_b5_runs", tmp_path / "direct_b5_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.ATMOSPHERE_SAFETY_VERSION == 11
    assert direct_ckpt["config"]["critic_paced_survival_settlement"] is True
    assert "paced_survival_settlement" not in direct_ckpt["config"]
    assert direct_ckpt["config"]["settings"]["entropy_weight"] == 0.01
    assert direct_ckpt["config"]["settings"]["grader_epochs"] == 2
    assert direct_ckpt["config"]["settings"]["critic_warmup_updates"] == 3
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 3e-4

    direct_ppo = [
        json.loads(line)
        for line in (direct_state / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "ppo"
    ]
    assert len(direct_ppo) == 4
    for idx in range(3):
        ev = direct_ppo[idx]
        m = ev["metrics"]
        assert m.get("warmup") is True and m["steps"] == 0 and m["total_picker_steps"] == 0
        assert m["total_grader_steps"] == (4 + 2) * min(4, ev["decisions"])
        assert "critic_effective_combat_weight" in ev and "critic_effective_macro_weight" in ev
        assert "effective_combat_weight" not in ev and "effective_macro_weight" not in ev
    assert "warmup" not in direct_ppo[3]["metrics"] and direct_ppo[3]["metrics"]["total_picker_steps"] > 0
    assert direct_ppo[3]["metrics"]["total_grader_steps"] == (4 + 2) * min(4, direct_ppo[3]["decisions"])

    # Staged resume across warmup boundaries (1 -> 3 -> 4) omitting flags matches direct run bit-for-bit!
    res_runs, res_state = tmp_path / "res_b5_runs", tmp_path / "res_b5_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "critic_paced_survival_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_3 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    init_res = torch.load(res_state / "initial.pt", weights_only=True)
    net_init = model.restore(init_res["model"], schema, priors=bundle)
    net_3 = model.restore(ckpt_3["model"], schema, priors=bundle)
    for p_init, p_3 in zip(net_init.picker(), net_3.picker(), strict=True):
        assert torch.equal(p_init.view(torch.uint8), p_3.view(torch.uint8))
    assert ckpt_3["picker"]["state"] == {}
    assert any(not torch.equal(a, b) for a, b in zip(net_init.grader(), net_3.grader(), strict=True))

    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval checkpoint omitting flags succeeds; passing --critic-paced-survival-settlement to eval is refused.
    ev_dir = tmp_path / "eval_b5_ok"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b5-ok",
                    "episodes": 1,
                    "question": "eval bout5",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "critic_paced_survival_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "critic_paced_survival_settlement" not in ev_ckpt["config"]

    with pytest.raises(ValueError, match="--critic-paced-survival-settlement requires train mode"):
        bad_ev = tmp_path / "eval_b5_bad"
        bad_ev.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": "eval-b5-bad",
                        "episodes": 1,
                        "question": "bad",
                        "checkpoint": direct_state / "checkpoint.pt",
                        "directional_airlocks": None,
                        "split_critic": None,
                        "crew_survival": None,
                        "atmosphere_safety": None,
                    }
                )
            ),
            direct_runs,
            bad_ev,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Resume mismatch rejections & initial.pt tampering check.
    for bad_res in (
        {"critic_paced_survival_settlement": False},
        {"critic_paced_survival_settlement": None, "paced_survival_settlement": True},
        {"critic_paced_survival_settlement": None, "survival_settlement": True},
        {"critic_paced_survival_settlement": None, "bout_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    try:
        t_init = torch.load(init_p, weights_only=True)
        del t_init["config"]["critic_paced_survival_settlement"]
        torch.save(t_init, init_p)
        t_ckpt = torch.load(ckpt_p, weights_only=True)
        t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
        torch.save(t_ckpt, ckpt_p)
        with pytest.raises(ValueError, match="resume conditions changed: critic paced survival settlement"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    finally:
        init_p.write_bytes(orig_init_b)
        ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse: mutual exclusivity & eval refusal via fullgame_runner.main().
    for bad_cli in (
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--paced-survival-settlement",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--survival-settlement",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--bout-settlement",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--clear-settlement",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--zero-actor-baseline",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--actor-baseline-scrap",
            "195",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--elapsed-actor",
        ],
        [
            "train",
            "--name",
            "b5-bad",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--critic-paced-survival-settlement",
            "--no-split-critic",
        ],
        [
            "eval",
            "--name",
            "b5-ev",
            "--first",
            "1",
            "--episodes",
            "1",
            "--dry-run",
            "--question",
            "q",
            "--checkpoint",
            str(direct_state / "checkpoint.pt"),
            "--critic-paced-survival-settlement",
        ],
    ):
        with pytest.raises(SystemExit):
            fullgame_runner.main(bad_cli)

    # CLI parses omitted -> None, flag -> True, --no-flag -> False (capture args before docker checks).
    parsed = {}

    def capture_budget(ns):
        parsed["flag"] = ns.critic_paced_survival_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, expected in (
            ([], None),
            (["--critic-paced-survival-settlement"], True),
            (["--no-critic-paced-survival-settlement"], False),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b5-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert parsed["flag"] is expected


def test_power_guard_filters_only_impossible_power_and_armament_on():
    from ftlenv.bars import DRONES, SHIELDS, WEAPONS, Bars

    # 1. Edge inputs: non-dict obs, missing player, empty offers.
    sample = [{"type": "advance_event"}]
    assert _worker.power_guard(None, sample) == sample
    assert _worker.power_guard({}, sample) == sample
    assert _worker.power_guard({"player": None}, sample) == sample
    assert _worker.power_guard({"player": {}}, []) == []

    # 2. Competing weapon & power offers MUST NOT mutate shared Bars state across offers!
    # 2 spare reactor bars: weapon 0 needs 2, weapon 1 needs 1, weapon 2 needs 3 (impossible!).
    # Shields has power=2, max_power=4, capacity=4 -> needs 2 bars (possible!).
    # Oxygen (id=2) has power=0, bonus_power=1 (Zoltan) -> power_up possible, power_down IMPOSSIBLE!
    # Engines (id=1) has ion_locks=1 -> both power_up and power_down IMPOSSIBLE!
    # Drones (id=4): drone 0 undeployed with drone_parts=1 (None -> KEEP!), drone 1 rebuilding timer=2 (False -> DROP!),
    # drone 2 deployed=True needs 1 (True -> KEEP!).
    player = {
        "missiles": 0,
        "drone_parts": 1,
        "reactor": {"used": 6, "max": 8, "battery": 0, "battery_max": 0},
        "systems": [
            {
                "id": SHIELDS,
                "name": "shields",
                "power": 2,
                "capacity": 4,
                "max_power": 4,
                "bonus_power": 0,
                "battery_power": 0,
                "effective_power": 2,
                "ion_locks": 0,
                "hack": 0,
                "subsystem": False,
            },
            {
                "id": 1,
                "name": "engines",
                "power": 1,
                "capacity": 2,
                "max_power": 2,
                "bonus_power": 0,
                "battery_power": 0,
                "effective_power": 1,
                "ion_locks": 1,
                "hack": 0,
                "subsystem": False,
            },
            {
                "id": 2,
                "name": "oxygen",
                "power": 0,
                "capacity": 2,
                "max_power": 2,
                "bonus_power": 1,
                "battery_power": 0,
                "effective_power": 1,
                "ion_locks": 0,
                "hack": 0,
                "subsystem": False,
            },
            {
                "id": WEAPONS,
                "name": "weapons",
                "power": 0,
                "capacity": 4,
                "max_power": 4,
                "bonus_power": 0,
                "battery_power": 0,
                "effective_power": 0,
                "ion_locks": 0,
                "hack": 0,
                "subsystem": False,
            },
            {
                "id": DRONES,
                "name": "drones",
                "power": 0,
                "capacity": 4,
                "max_power": 4,
                "bonus_power": 0,
                "battery_power": 0,
                "effective_power": 0,
                "ion_locks": 0,
                "hack": 0,
                "subsystem": False,
            },
        ],
        "weapons": [
            {"slot": 0, "power": 2, "bonus_power": 0, "powered": False, "missiles": 0},
            {"slot": 1, "power": 1, "bonus_power": 0, "powered": False, "missiles": 0},
            {"slot": 2, "power": 3, "bonus_power": 0, "powered": False, "missiles": 0},
            {"slot": 3, "power": 1, "bonus_power": 0, "powered": False, "missiles": 1},  # 0 missiles -> slot False!
        ],
        "drones": [
            {"slot": 0, "power": 2, "bonus_power": 0, "powered": False, "deployed": False, "destroyed_timer": 0},
            {"slot": 1, "power": 1, "bonus_power": 0, "powered": False, "deployed": True, "destroyed_timer": 2},
            {"slot": 2, "power": 1, "bonus_power": 0, "powered": False, "deployed": True, "destroyed_timer": 0},
        ],
    }
    obs = {"player": player}
    offers = [
        {"type": "power", "system": SHIELDS, "level": 3},  # keep (2 spare -> +2 shields)
        {"type": "power", "system": 1, "level": 2},  # drop (ion locked)
        {"type": "power", "system": 1, "level": 0},  # drop (ion locked)
        {"type": "power", "system": 2, "level": 2},  # keep (1 spare -> +1 O2)
        {"type": "power", "system": 2, "level": 0},  # drop (Zoltan bonus bar cannot be depowered!)
        {"type": "power", "system": WEAPONS, "level": 1},  # keep (powers weapon 0)
        {"type": "weapon_power", "slot": 0, "on": True},  # keep! (proves power_up above did not mutate Bars!)
        {"type": "weapon_power", "slot": 1, "on": True},  # keep! (proves slot 0 did not mutate Bars!)
        {"type": "weapon_power", "slot": 2, "on": True},  # drop (needs 3, only 2 spare)
        {"type": "weapon_power", "slot": 3, "on": True},  # drop (needs missile, 0 missiles)
        {"type": "weapon_power", "slot": 2, "on": False},  # keep (on=False always untouched)
        {"type": "drone_power", "slot": 0, "on": True},  # keep (Bars.slot returns None -> ALWAYS keep!)
        {"type": "drone_power", "slot": 1, "on": True},  # drop (rebuilding -> False)
        {"type": "drone_power", "slot": 2, "on": True},  # keep (deployed, needs 1 -> True)
        {"type": "drone_power", "slot": 1, "on": False},  # keep (on=False always untouched)
        {"type": "advance_event"},  # keep
    ]
    assert Bars(player, DRONES).slot(0) is None
    kept = _worker.power_guard(obs, offers)
    dropped = {
        (o["type"], o.get("system"), o.get("level"), o.get("slot"), o.get("on")) for o in offers if o not in kept
    }
    assert dropped == {
        ("power", 1, 2, None, None),
        ("power", 1, 0, None, None),
        ("power", 2, 0, None, None),
        ("weapon_power", None, None, 2, True),
        ("weapon_power", None, None, 3, True),
        ("drone_power", None, None, 1, True),
    }

    # 3. Indeterminate (None) power_up (battery leftover or missile weapon queued shots) MUST be kept.
    obs_bat = copy.deepcopy(obs)
    obs_bat["player"]["reactor"]["battery_max"] = 2
    assert Bars(obs_bat["player"], WEAPONS).slot(2) is None
    bat_offers = [{"type": "weapon_power", "slot": 2, "on": True}, {"type": "advance_event"}]
    assert _worker.power_guard(obs_bat, bat_offers) == bat_offers

    # 4. Unknown (None) visible fields or bool-as-int values MUST NOT drop offers.
    obs_unk = copy.deepcopy(obs)
    obs_unk["player"]["reactor"]["used"] = None
    assert _worker.power_guard(obs_unk, offers) == offers
    bool_offers = [
        {"type": "power", "system": 1, "level": True},
        {"type": "weapon_power", "slot": True, "on": True},
        {"type": "power", "system": True, "level": 3},
        {"type": "power", "system": False, "level": 3},
        {"type": "advance_event"},
    ]
    assert _worker.power_guard(obs, bool_offers) == bool_offers

    # 4b. Partial player missing missiles/drone_parts or sibling system missing id stays safe (kept, no KeyError).
    partial_player = copy.deepcopy(obs["player"])
    partial_player.pop("drone_parts", None)
    partial_player.pop("missiles", None)
    partial_offers = [{"type": "power", "system": 0, "level": 3}, {"type": "advance_event"}]
    assert _worker.power_guard({"player": partial_player}, partial_offers) == partial_offers
    bad_sibling = copy.deepcopy(obs["player"])
    bad_sibling["systems"] = [{"battery_power": 0}, *bad_sibling["systems"]]
    assert _worker.power_guard({"player": bad_sibling}, partial_offers) == partial_offers

    # 4c. Already-powered weapon/drone on=True is kept (accepted no-op), and bool item["slot"] is ignored.
    powered_player = copy.deepcopy(obs["player"])
    powered_player["weapons"][0]["powered"] = True
    powered_player["weapons"][1]["slot"] = True
    already_offers = [
        {"type": "weapon_power", "slot": 0, "on": True},
        {"type": "weapon_power", "slot": 1, "on": True},
        {"type": "advance_event"},
    ]
    assert _worker.power_guard({"player": powered_player}, already_offers) == already_offers

    # 5. Custom bars_cls kwarg support + fail-loud if every candidate is filtered.
    calls = []

    class FakeBars:
        def __init__(self, _pl, sys_id):
            self.sys_id = sys_id

        def key(self, up):
            calls.append(("key", self.sys_id, up))
            return False if up else None

        def slot(self, place):
            calls.append(("slot", self.sys_id, place))
            return False

    minimal_obs = {
        "player": {
            "systems": [{"id": 0, "power": 1, "bonus_power": 0, "battery_power": 0}],
            "weapons": [],
            "drones": [],
        }
    }
    res = _worker.power_guard(
        minimal_obs,
        [{"type": "power", "system": 0, "level": 2}, {"type": "power", "system": 0, "level": 0}],
        bars_cls=FakeBars,
    )
    assert res == [{"type": "power", "system": 0, "level": 0}]
    assert calls == [("key", 0, True), ("key", 0, False)]
    with pytest.raises(ValueError, match="power_guard filtered every candidate"):
        _worker.power_guard(minimal_obs, [{"type": "power", "system": 0, "level": 2}], bars_cls=FakeBars)


class PowerGuardTestGame(VoyageGame):
    def reset(self, seed):
        super().reset(seed)
        # Fill reactor to max so shields power_up is provably impossible while shields power_down stays legal.
        self.raw["player"]["reactor"]["used"] = self.raw["player"]["reactor"]["max"]
        return self.current()


def power_guard_game_factory(spec):
    return _worker.real_backend(spec, PowerGuardTestGame())


@pytest.mark.parametrize("guard", [False, True])
def test_power_guard_spec_manifest_and_worker_end_to_end(monkeypatch, tmp_path, guard):
    bundle = synthetic_bundle()
    spec = FullGameSpec(1, power_guard=guard)
    assert spec.power_guard is guard
    assert FullGameSpec(1).power_guard is False
    for bad in (1, None, "yes"):
        with pytest.raises(ValueError, match="power_guard requires a boolean"):
            FullGameSpec(1, power_guard=bad)

    # launcher.expected_run & _worker.check_manifest_conditions parity
    conditions, _ = launcher.expected_run(
        tmp_path,
        "pg-run",
        [1],
        bot="fullgame-eval",
        prelude_bot=None,
        max_prelude_decisions=0,
        fullgame=True,
        power_guard=guard,
    )
    assert ("power_guard" in conditions) is guard
    if guard:
        assert conditions["power_guard"] is True
    with pytest.raises(ValueError, match="power_guard"):
        launcher.expected_run(tmp_path, "pg-bad", [1], bot="policy", fullgame=False, power_guard=True)
    with pytest.raises(ValueError, match="power_guard"):
        _worker.check_manifest_conditions(
            conditions, replace(spec, power_guard=not guard, bot="fullgame-eval").to_dict(), "looking"
        )
    for bad_cond in (False, 1, None):
        with pytest.raises(ValueError, match="power_guard"):
            _worker.check_manifest_conditions(
                conditions | {"power_guard": bad_cond}, replace(spec, bot="fullgame-eval").to_dict(), "looking"
            )

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    with bridge.BridgeEpisode(
        FullGameSpec(1, expose_hidden=False, power_guard=guard),
        bundle,
        python_cmd=bridge.local_command(),
        backend="test_fullgame:power_guard_game_factory",
    ) as ep:
        ep.reset()
        vanilla = candidates.candidates(ep._obs)
        impossible_up = {"type": "power", "system": 0, "level": 2}
        assert impossible_up in vanilla
        assert (impossible_up in ep._last_offers) is (not guard)


def test_exit_routing_at_exit_non_exit_sector8_and_permutation_invariance():
    from learn.route import _progress, exit_routing, jump_progress

    bundle = synthetic_bundle()
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    # Non-exit beacon (here=0 in sector 6): exit_jump_progress == jump_progress and at_exit == 0.
    obs_non = visible.mask(route_map())
    offers_non = list(candidates.candidates(obs_non))
    f_non = encode.encode_decision(obs_non, offers_non, bundle, schema=schema).frame
    jp_non = jump_progress([f_non], schema, len(offers_non))
    ejp_non, at_non = exit_routing([f_non], schema, len(offers_non))
    np.testing.assert_array_equal(ejp_non, jp_non)
    assert at_non.tolist() == [0.0]

    # At exit beacon (here=11 in sector 6) with links 11 -> [5, 8, 9]:
    # 5 -> 11 (dist 1 -> progress -1), 8 -> 0 -> 5 -> 11 (dist 3 -> progress -3), 9 -> [] (unreachable -> 0).
    raw_exit = route_map()
    for loc in raw_exit["map"]["locations"]:
        if loc["id"] == 11:
            loc["links"] = [5, 8, 9]
    raw_exit["map"]["here"] = 11
    obs_exit = visible.mask(raw_exit)
    offers_exit = [
        {"type": "jump", "beacon": 5, "arrive": False},
        {"type": "jump", "beacon": 8, "arrive": False},
        {"type": "jump", "beacon": 9, "arrive": False},
        {"type": "open_sector_map"},
        {"type": "close_windows"},
    ]
    f_exit = encode.encode_decision(obs_exit, offers_exit, bundle, schema=schema).frame
    # v11 jump_progress MUST remain 0 at exit!
    assert jump_progress([f_exit], schema, len(offers_exit))[0].tolist() == [0.0] * 5
    assert _progress(f_exit, schema, include_exit=False) == {}
    ejp_exit, at_exit = exit_routing([f_exit], schema, len(offers_exit))
    assert at_exit.tolist() == [1.0]
    assert ejp_exit[0].tolist() == [-1.0, -3.0, 0.0, 0.0, 0.0]

    # At exit beacon with ZERO jump candidates (e.g. out of fuel): at_exit MUST still be 1.0!
    f_no_jump = encode.encode_decision(
        obs_exit, [{"type": "open_sector_map"}, {"type": "close_windows"}], bundle, schema=schema
    ).frame
    ejp_nj, at_nj = exit_routing([f_no_jump], schema, 2)
    assert at_nj.tolist() == [1.0] and ejp_nj[0].tolist() == [0.0, 0.0]

    # Invalid/Sector 8/closed/choosing_sector/remembered maps -> both 0.0!
    world = obs_exit["map"]
    for changes in (
        {"sector": 7},
        {"sector": None},
        {"open": False},
        {"choosing_sector": True},
        {"here": None},
    ):
        f_bad = encode.encode_decision(obs_exit | {"map": world | changes}, offers_exit, bundle, schema=schema).frame
        ejp_b, at_b = exit_routing([f_bad], schema, len(offers_exit))
        assert at_b.tolist() == [0.0] and ejp_b[0].tolist() == [0.0] * 5

    # Strict permutation invariance under record and candidate permutations.
    rng = np.random.default_rng(42)
    rec_perm = rng.permutation(len(f_exit.kinds))
    cand_perm = rng.permutation(len(f_exit.acts))
    inv = np.empty_like(rec_perm)
    inv[rec_perm] = np.arange(len(rec_perm))

    def remap(refs):
        return np.where(refs >= 0, inv[np.maximum(refs, 0)], refs)

    f_perm = replace(
        f_exit,
        kinds=f_exit.kinds[rec_perm],
        names=f_exit.names[rec_perm],
        owners=remap(f_exit.owners[rec_perm]),
        values=f_exit.values[rec_perm],
        states=f_exit.states[rec_perm],
        acts=f_exit.acts[cand_perm],
        first=remap(f_exit.first[cand_perm]),
        second=remap(f_exit.second[cand_perm]),
    )
    ejp_p, at_p = exit_routing([f_perm], schema, len(offers_exit))
    assert at_p.tolist() == [1.0]
    np.testing.assert_array_equal(ejp_p[0], ejp_exit[0, cand_perm])


def test_voyage_repair_credit_and_equip_fuel_repair_settlement():
    prices, obs = kestrel()
    voy = Voyage(prices)
    voy.observe(obs)
    assert voy.repair_credit == 0 and voy.previous_hull == 30

    # Take hull damage and earn scrap; no repair yet -> repair_credit stays 0.
    obs["player"]["hull"] = 18
    obs["player"]["scrap"] = 100
    obs["shop"] = {
        "open": True,
        "items": [
            {"id": 11, "kind": "repair", "price": 2},
            {"id": 12, "kind": "repair_all", "price": 30},
            {"id": 8, "kind": "fuel", "price": 3},
        ],
    }
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 0 and voy.previous_hull == 18

    # 1. Accepted single hull repair: spend 2 scrap for +1 hull -> credit += min(2, 4*1) = 2.
    voy.choosing(obs, {"type": "buy", "item": 11})
    obs["player"]["scrap"] = 98
    obs["player"]["hull"] = 19
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 2 and voy.previous_hull == 19

    # 2. Accepted repair_all: spend 30 scrap for +10 hull -> credit += min(30, 40) = 30 (total 32).
    voy.choosing(obs, {"type": "buy", "item": 12})
    obs["player"]["scrap"] = 68
    obs["player"]["hull"] = 29
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 32 and voy.previous_hull == 29

    # 3. Cap at 4 * gained_hull (spend 20 scrap for +1 hull -> credit += 4, total 36).
    voy.choosing(obs, {"type": "buy", "item": 11})
    obs["player"]["scrap"] = 48
    obs["player"]["hull"] = 30
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 36

    # 4. Refused repair, confirm=False repair, non-repair buy, and free hull event add 0 credit.
    obs["player"]["hull"] = 20
    voy.observe(obs, accepted=True)
    voy.choosing(obs, {"type": "buy", "item": 11})
    obs["player"]["scrap"] = 46
    obs["player"]["hull"] = 21
    voy.observe(obs, accepted=False)
    assert voy.repair_credit == 36
    voy.choosing(obs, {"type": "buy", "item": 11, "confirm": False})
    obs["player"]["scrap"] = 44
    obs["player"]["hull"] = 22
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 36
    voy.choosing(obs, {"type": "buy", "item": 8})
    obs["player"]["scrap"] = 41
    obs["player"]["hull"] = 25
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 36
    voy.choosing(obs, {"type": "choose", "choice": 0})
    obs["player"]["hull"] = 30
    voy.observe(obs, accepted=True)
    assert voy.repair_credit == 36

    # 5. Constants & equip_fuel_repair_terminal_reward / step_rewards exact telescoping in 1/400 units.
    assert (
        MACRO_ECON_SCALE,
        MACRO_SECTOR_BONUS,
        MACRO_SURVIVAL_WEIGHT,
        MACRO_TIMEOUT_PENALTY_SCRAP,
        MACRO_VICTORY_BONUS_SCRAP,
    ) == (400, 0.35, 0.50, 100, 400)
    # Victory below defeat cap: settles at 2326 + 400 = 2726 -> total (2726 - 726)/400 = +5.0.
    r_vic_lo = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 1126, 1526], terminal_ef_rc=1526, terminal_ef=1500, outcome="victory"
    )
    assert r_vic_lo == pytest.approx([1.0, 1.0, (2726 - 1526) / 400], abs=1e-12)
    assert sum(r_vic_lo) == pytest.approx(5.0, abs=1e-12)
    # High-value victory above defeat cap: settles at term_ef_rc + 400 -> terminal reward = +1.0 (NEVER negative!).
    r_vic_hi = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 3000], terminal_ef_rc=3000, terminal_ef=2900, outcome="victory"
    )
    assert r_vic_hi[-1] == pytest.approx(1.0, abs=1e-12)
    assert sum(r_vic_hi) == pytest.approx((3400 - START_EQUIP_FUEL) / 400, abs=1e-12)
    # Defeat below cap: settles at term_ef_rc (no bad_death cliff, no timeout penalty!).
    r_def_lo = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 1126], terminal_ef_rc=1126, terminal_ef=1100, outcome="defeat"
    )
    assert r_def_lo == pytest.approx([1.0, 0.0], abs=1e-12)
    # Defeat above cap: capped at EQUIP_FUEL_DEFEAT_CAP = 2326 -> total +4.0, strictly beaten by any victory >= +5.0.
    r_def_hi = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 2600], terminal_ef_rc=2600, terminal_ef=2500, outcome="defeat"
    )
    assert sum(r_def_hi) == pytest.approx((EQUIP_FUEL_DEFEAT_CAP - START_EQUIP_FUEL) / 400, abs=1e-12)
    assert sum(r_vic_lo) - sum(r_def_hi) >= 1.0
    # Timeout / stalled / froze: forfeits ALL earned value and repair_credit above 726, minus 100 scrap!
    for timeout_outcome in ("stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze"):
        r_to = equip_fuel_repair_step_rewards(
            [START_EQUIP_FUEL, 1000], terminal_ef_rc=1000, terminal_ef=950, outcome=timeout_outcome
        )
        assert sum(r_to) == pytest.approx(-100 / 400, abs=1e-12)
        # Below start value: uses term_ef (NOT term_ef_rc) so repair_credit is forfeited too!
        r_to_low = equip_fuel_repair_step_rewards(
            [START_EQUIP_FUEL, 730], terminal_ef_rc=730, terminal_ef=700, outcome=timeout_outcome
        )
        assert sum(r_to_low) == pytest.approx((700 - 100 - START_EQUIP_FUEL) / 400, abs=1e-12)
    # Validation rejections.
    with pytest.raises(ValueError):
        equip_fuel_repair_terminal_reward(1000, term_ef=1001, outcome="defeat")
    with pytest.raises(ValueError):
        equip_fuel_repair_terminal_reward(1000, term_ef=900, outcome="bogus")
    with pytest.raises(ValueError):
        equip_fuel_repair_step_rewards([], terminal_ef_rc=726, terminal_ef=726, outcome="defeat")
    with pytest.raises(ValueError):
        equip_fuel_repair_step_rewards([725], terminal_ef_rc=725, terminal_ef=725, outcome="defeat")
    with pytest.raises(ValueError):
        equip_fuel_repair_step_rewards([726], terminal_ef_rc=730, terminal_ef=726, outcome="defeat")


def test_combat_only_pause_zero_weights_and_macro_prog_survival_chains():
    # 1. combat_only_pause_zero_weights: macro zero-frame runs keep weight 1.0; combat zero-frame runs get 1/L.
    frames = [0, 0, 0, 0, 0, 15, 0, 0, 0, 0]
    sc = [False, False, False, True, True, True, True, False, False, True]
    got_w = combat_only_pause_zero_weights(frames, sc)
    assert got_w == pytest.approx([1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0], abs=1e-12)
    for bad_f, bad_s in (([], []), ([0], [True, False]), ([-1], [True]), ([0], [1]), ([True], [True])):
        with pytest.raises(ValueError):
            combat_only_pause_zero_weights(bad_f, bad_s)

    # 2. macro_prog_survival_chains exact oracle on 2-sector episode with combat pause streak + macro survival.
    # Steps 0..1: macro S1 (end_kind="next_bout", surv=-0.2)
    # Steps 2..7: combat bout (won, surv=0.8, o2=40 & o2_down=True -> o2_pen=0.275, next_seg=-2/3)
    #             ends_pause=[F, F, F, F, F, T] -> streaks 1,2,3,4(-0.02),5(-0.04),reset(0.0)
    # Steps 8..9: macro S1 (end_kind="next_sector", surv=-0.4)
    # Steps 10..11: macro S2 (end_kind="non_combat_defeat", surv=-1.0), max_sector=3 (e.g. reached S3 later in combat)
    sc_ep = [False, False, True, True, True, True, True, True, False, False, False, False]
    ep_flags = [False, False, False, False, False, False, False, True, False, False, False, False]
    bouts = [
        {
            "start": 2,
            "end": 7,
            "has_ship": True,
            "fight_number": 1,
            "outcome": "won",
            "survival_reward": 0.8,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 8,
            "e_max_hull": 8,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        }
    ]
    bout_o2 = [{"end_ship_o2": 40, "end_o2_down": True}]
    segs = [
        {
            "start": 0,
            "end": 1,
            "sector": 1,
            "end_kind": "next_bout",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
        {
            "start": 8,
            "end": 9,
            "sector": 1,
            "end_kind": "next_sector",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 2,
            "end_crew_hp": 49,
            "survival_reward": -(147 - 49) / 147,
        },
        {
            "start": 10,
            "end": 11,
            "sector": 2,
            "end_kind": "non_combat_defeat",
            "start_crew": 2,
            "start_crew_hp": 49,
            "start_crew_max_hp": 98,
            "end_crew": 0,
            "end_crew_hp": 0,
            "survival_reward": -1.0,
        },
    ]
    ef_rc_r = [0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.25, 0.0, 0.0]
    estimates = [0.1 * i for i in range(12)]
    gains, targets = macro_prog_survival_chains(bouts, bout_o2, segs, ef_rc_r, 3, estimates, sc_ep, ep_flags)
    # Compare combat steps [2..7] bit-for-bit against critic_paced_survival_chains!
    _, c5_targets = critic_paced_survival_chains(bouts, bout_o2, segs, ef_rc_r, estimates, sc_ep, ep_flags)
    assert targets[2:8] == c5_targets[2:8]
    # Check macro steps against exact formula: 0.50 * seg_surv + suffix_ef_rc + 0.35 * (max_sector - seg_sector).
    for idx in (0, 1, 8, 9, 10, 11):
        seg = next(s for s in segs if s["start"] <= idx <= s["end"])
        want = 0.50 * seg["survival_reward"] + sum(ef_rc_r[idx:]) + 0.35 * (3 - seg["sector"])
        assert targets[idx] == pytest.approx(want, abs=1e-12)
        assert gains[idx] == pytest.approx(want - estimates[idx], abs=1e-12)

    # Validation rejections.
    for bad_ms in (0, 9, True, 1, "2"):
        with pytest.raises(ValueError):
            macro_prog_survival_chains(bouts, bout_o2, segs, ef_rc_r, bad_ms, estimates, sc_ep, ep_flags)


class MacroProgCohortGame(VoyageGame):
    """Two-seed synthetic full-game cohort exercising store hull repair credit + sector 1->2 transition."""

    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        for sec in self.raw["map"]["sectors"]:
            sec["type"] = "Mint"
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        from tests.test_visible import no_store, store_box

        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            if self.n == 1:
                # Macro step 0 (0 frames): open_map -> damage hull & give scrap + open store at next decision.
                assert action["type"] == "open_map"
                p["hull"] = 20
                p["scrap"] += 40
                self.raw["shop"] = {
                    "here": True,
                    "button": {"active": True},
                    "tab": 0,
                    "page": 1,
                    "pages": 1,
                    "boxes": [store_box(11, "repair", None, 2)],
                }
                self.raw["windows"] = ["store"]
                self.raw["input"].update(keys="store", clicks="store", rclicks="store")
            elif self.n == 2:
                # Macro step 1 (0 frames): buy repair! Spend 2 scrap, gain 1 hull -> repair_credit += 2!
                assert action["type"] == "buy" and action["item"] == 11
                p["scrap"] -= 2
                p["hull"] += 1
                self.raw["shop"] = no_store()
                self.raw["windows"] = []
                on_map(self.raw, choosing=True, next_sector=True)
            elif self.n == 3:
                # Macro step 2 (0 frames): next_sector -> advances to sector 2 (map.sector == 1), enters combat!
                assert action["type"] == "next_sector"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False, sector=1)
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n in (4, 5):
                # Combat steps 3..4 (0 frames): power_down twice -> PauseInv_zero run of L=2 (0.5 each)!
                assert action["type"] == "power"
            elif self.n == 6:
                # Combat step 5: accepted advance_short wins fight!
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 30
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                # Macro step 6 in sector 2: defeat.
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_event"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)


def macro_prog_cohort_factory(spec):
    return _worker.real_backend(spec, MacroProgCohortGame())


def test_macro_prog_survival_collector_bridge_repair_credit_and_batch(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261219)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    class RoutingMacroProgNet(model.Net):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._s1_combat_calls = 0

        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("buy")).any():
                    want = "buy"
                elif (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    want = ("power_down", "power_down", "advance_short")[self._s1_combat_calls]
                    self._s1_combat_calls += 1
                elif in_combat:
                    want = "advance_event"
                elif rooms == 2 and self._s1_combat_calls > 0:
                    want = "advance_short"
                else:
                    want = "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingMacroProgNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net.add_room_links()
    net.add_route_distance()
    net.add_repair_crew()
    net.add_center_rooms()
    net.add_oxygen_response()
    net.add_split_critic()
    net.add_crew_survival()
    net.add_atmosphere_safety()
    net.add_bounded_safety(priors=bundle)

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:macro_prog_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    settings = fullgame_runner._settings_for(1e-4, {"macro_prog_survival_settlement": True})
    assert (
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.grader_rate,
    ) == (0.01, 2, 3, 3e-4)

    collect_update(
        net,
        episodes,
        torch.Generator().manual_seed(17),
        decisions=2,
        episode_limit=2,
        timers=dict.fromkeys(STAGES, 0.0),
        on_wave=lambda *_: None,
        update=lambda b: check2.update_paired(
            net,
            ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate),
            b,
            settings,
            torch.Generator(),
            grader_only=True,
        ),
        macro_prog_survival_settlement=True,
    )
    monkeypatch.setattr(Collector, "batch", orig_batch)
    traces, batch = captured["traces"], captured["batch"]

    # Seed 1 bought 1 hull repair (+2 credit) before sector 2 -> repair_credit = [0, 0, 2, 2, 2, 2, 2], max_sector = 2!
    assert traces[1].repair_credit == [0, 0, 2, 2, 2, 2, 2]
    assert traces[1].terminal_repair_credit == 2
    assert traces[1].max_sector == 2
    assert traces[2].repair_credit == [0, 0, 0, 0]
    assert traces[2].terminal_repair_credit == 0
    assert traces[2].max_sector == 1

    # sample_weights MUST be None; critic_weights MUST match combat_only_pause_zero_weights!
    assert batch.sample_weights is None
    assert batch.critic_weights is not None and batch.critic_weights.shape == batch.picks.shape
    # Seed 1: macro [0,1,2] all 0 frames -> ALL 1.0 (NOT 1/3!); combat [3,4] 0 frames -> 0.5 each!
    assert batch.critic_weights[traces[1].rows[:3]].tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert batch.critic_weights[traces[1].rows[3:5]].tolist() == pytest.approx([0.5, 0.5], abs=1e-6)
    assert batch.critic_weights[traces[1].rows[5:]].tolist() == pytest.approx([1.0, 1.0], abs=1e-6)
    # Because macro steps always have weight 1.0, critic_effective_macro_weight == macro_decisions!
    assert batch.diagnostics["critic_effective_macro_weight"] == pytest.approx(
        float(batch.diagnostics["macro_decisions"]), abs=1e-6
    )

    # Independent oracle on targets, advantage, and diagnostics.
    oracle_raw = np.empty(len(batch.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch.picks), dtype=bool)
    oracle_cw = np.empty(len(batch.picks), dtype=np.float64)
    for seed in (1, 2):
        tr = traces[seed]
        ef_rc_seq = [e + 3 * f + c for e, f, c in zip(tr.equipment, tr.fuel, tr.repair_credit, strict=True)]
        term_ef = tr.terminal_equipment + 3 * tr.terminal_fuel
        ef_rc_r = equip_fuel_repair_step_rewards(
            ef_rc_seq,
            terminal_ef_rc=term_ef + tr.terminal_repair_credit,
            terminal_ef=term_ef,
            outcome=tr.outcome,
        )
        g_ep, t_ep = macro_prog_survival_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_rc_r,
            tr.max_sector,
            tr.b,
            tr.state_combat,
            tr.ends_pause,
        )
        cw_ep = combat_only_pause_zero_weights(tr.frames, tr.state_combat)
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        oracle_cw[tr.rows] = np.asarray(cw_ep, dtype=np.float32).astype(np.float64)
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        mu, sd = float(np.mean(sub)), float(np.std(sub, ddof=0))
        assert batch.diagnostics[f"critic_effective_{name}_weight"] == pytest.approx(
            float(np.sum(oracle_cw[mask])), abs=1e-6
        )
        assert batch.advantage.numpy()[mask] == pytest.approx((sub - mu) / sd, abs=1e-6)

    # Bridge rejects forged repair_credit on both step and done!
    plain_v12 = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    plain_v12.add_room_links()
    plain_v12.add_route_distance()
    plain_v12.add_repair_crew()
    plain_v12.add_center_rooms()
    plain_v12.add_oxygen_response()
    plain_v12.add_split_critic()
    plain_v12.add_crew_survival()
    plain_v12.add_atmosphere_safety()
    plain_v12.add_bounded_safety(priors=bundle)
    for phase_kind, match_msg in (("step", "ship value"), ("done", "terminal breakdown")):
        ep = launch_test_episode(monkeypatch, bundle, 1, train=True)
        orig_read = ep._readline

        def hijacked(orig=orig_read, kind=phase_kind):
            msg = orig()
            if msg["type"] == kind:
                msg["info"]["repair_credit"] += 5
            return msg

        monkeypatch.setattr(ep, "_readline", hijacked)
        with pytest.raises(bridge.BridgeFault, match=match_msg):
            collect_update(
                plain_v12,
                [ep],
                torch.Generator().manual_seed(3),
                decisions=4,
                episode_limit=1,
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=lambda *_: None,
                macro_prog_survival_settlement=True,
            )

    # Collector rejects invalid repair_credit or max_sector trajectories directly.
    for mutate, err_pat in (
        (lambda tr: setattr(tr, "repair_credit", [1, *tr.repair_credit[1:]]), "repair_credit"),
        (lambda tr: setattr(tr, "repair_credit", [0, 2, 1, 2, 2, 2, 2]), "repair_credit"),
        (lambda tr: setattr(tr, "max_sector", 1), "max_sector"),
        (lambda tr: setattr(tr, "max_sector", 0), "max_sector"),
    ):
        bad_col = Collector(
            plain_v12, None, train=True, temperature=1.0, timers={}, frames=[None] * len(traces[1].rows)
        )
        bad_tr = copy.deepcopy(traces[1])
        bad_tr.rows = list(range(len(bad_tr.rewards)))
        mutate(bad_tr)
        bad_col.traces[1] = bad_tr
        with pytest.raises(ValueError, match=err_pat):
            bad_col.batch(macro_prog_survival_settlement=True)

    # Mutual exclusivity & split_critic/train enforcement on collect_update.
    non_split = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="split-critic"):
        collect_update(
            non_split,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=lambda *_: None,
            macro_prog_survival_settlement=True,
        )
    with pytest.raises(ValueError, match="requires training"):
        collect_update(
            net,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=None,
            macro_prog_survival_settlement=True,
        )
    for bad_other in (
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            collect_update(
                net,
                [],
                None,
                decisions=1,
                episode_limit=1,
                timers={},
                on_wave=None,
                update=lambda *_: None,
                macro_prog_survival_settlement=True,
                **bad_other,
            )


def test_bout6_full_package_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2026)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout6.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "macro_prog_survival_settlement": True,
    }

    # Prerequisite & mutual exclusivity rejections before launch.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"directional_airlocks": False},
        {"bounded_safety": 1},
        {"macro_prog_survival_settlement": 1},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Non-bool power_guard rejected by _launch.
    with pytest.raises(ValueError, match="power_guard requires a boolean"):
        bad_pg = tmp_path / "b6_bad_pg"
        bad_pg.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"power_guard": 1})),
            tmp_path / "bad_pg_runs",
            bad_pg,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort Bout6 run (3 warmup + 4th joint PPO update) with v12 + power_guard + macro_prog!
    direct_runs, direct_state = tmp_path / "direct_b6_runs", tmp_path / "direct_b6_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.BOUNDED_SAFETY_VERSION == 12
    assert direct_ckpt["model"]["bounded_safety"] is True
    assert direct_ckpt["model"]["burning_sound_id"] == bundle.lookup("sound", "burning")
    assert direct_ckpt["config"]["bounded_safety"] is True
    assert direct_ckpt["config"]["power_guard"] is True
    assert direct_ckpt["config"]["macro_prog_survival_settlement"] is True
    assert direct_ckpt["config"]["settings"]["entropy_weight"] == 0.01
    assert direct_ckpt["config"]["settings"]["grader_epochs"] == 2
    assert direct_ckpt["config"]["settings"]["critic_warmup_updates"] == 3
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 3e-4
    manifest = json.loads((direct_runs / f"{base_args['name']}-cohort-1" / "manifest.json").read_text())
    assert manifest["conditions"]["power_guard"] is True

    # Staged resume across warmup boundaries (1 -> 3 -> 4) matches direct run bit-for-bit!
    res_runs, res_state = tmp_path / "res_b6_runs", tmp_path / "res_b6_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "macro_prog_survival_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval v12 checkpoint omitting arch/settlement flags works with BOTH power_guard=True and power_guard=False!
    for ev_pg in (True, False):
        ev_dir = tmp_path / f"eval_b6_{ev_pg}"
        ev_dir.mkdir()
        ev_name = f"eval-b6-{int(ev_pg)}"
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "mode": "eval",
                        "name": ev_name,
                        "episodes": 1,
                        "question": "eval bout6",
                        "checkpoint": direct_state / "checkpoint.pt",
                        "power_guard": ev_pg,
                        "directional_airlocks": None,
                        "split_critic": None,
                        "crew_survival": None,
                        "atmosphere_safety": None,
                        "bounded_safety": None,
                        "macro_prog_survival_settlement": None,
                    }
                )
            ),
            direct_runs,
            ev_dir,
            "clean",
            bundle,
            bridge.local_command(),
        )
        ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
        ev_manifest = json.loads((direct_runs / f"{ev_name}-cohort-1" / "manifest.json").read_text())
        assert "macro_prog_survival_settlement" not in ev_ckpt["config"]
        assert ev_ckpt["config"]["bounded_safety"] is True
        assert ("power_guard" in ev_ckpt["config"]) is ev_pg
        assert ("power_guard" in ev_manifest["conditions"]) is ev_pg

    # Resume mismatch rejections (power_guard flip, bounded_safety=False, settlement flip) & initial.pt tampering!
    for bad_res in (
        {"power_guard": False},
        {"bounded_safety": False},
        {"macro_prog_survival_settlement": False},
        {"macro_prog_survival_settlement": None, "critic_paced_survival_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable bounded safety"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_name in ("bounded_safety", "power_guard", "macro_prog_survival_settlement"):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_name]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {field_name.replace('_', ' ')}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI parsing for all 3 new flags + eval refusal of --macro-prog-survival-settlement.
    parsed = {}

    def capture_budget(ns):
        parsed["pg"] = ns.power_guard
        parsed["bs"] = ns.bounded_safety
        parsed["mp"] = ns.macro_prog_survival_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (
            ([], (False, None, None)),
            (["--power-guard", "--bounded-safety", "--macro-prog-survival-settlement"], (True, True, True)),
            (["--no-power-guard", "--no-bounded-safety", "--no-macro-prog-survival-settlement"], (False, False, False)),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b6-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert (parsed["pg"], parsed["bs"], parsed["mp"]) == exp
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "eval",
                "--name",
                "b6-ev-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--question",
                "q",
                "--checkpoint",
                str(direct_state / "checkpoint.pt"),
                "--macro-prog-survival-settlement",
            ]
        )


def test_macro_paced_scale_250_and_beacon_spin_penalties():
    # 1. Exact Bout7 constants & progress set (STRICTLY no advance_event!).
    assert (
        MACRO_PACED_ECON_SCALE,
        MACRO_PACED_SECTOR_BONUS,
        MACRO_PACED_SURVIVAL_WEIGHT,
        MACRO_SPIN_THRESHOLD,
        MACRO_SPIN_STEP_PENALTY,
        MACRO_SPIN_CAP,
    ) == (250, 0.20, 0.50, 20, 0.005, 0.30)
    expected_progress = frozenset(
        {
            "jump",
            "next_sector",
            "open_map",
            "open_sector_map",
            "buy",
            "upgrade",
            "upgrade_reactor",
            "choose",
            "store_open",
        }
    )
    assert expected_progress == MACRO_TRUE_PROGRESS_ACTS
    assert "advance_event" not in MACRO_TRUE_PROGRESS_ACTS

    # 2. Parameterized scale=250 exact integer telescoping on victory, defeat, and timeouts!
    r_vic_lo = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 976, 1226], terminal_ef_rc=1226, terminal_ef=1200, outcome="victory", scale=250
    )
    assert r_vic_lo == pytest.approx([1.0, 1.0, (2726 - 1226) / 250], abs=1e-12)
    assert sum(r_vic_lo) == pytest.approx((2726 - START_EQUIP_FUEL) / 250, abs=1e-12)
    r_vic_hi = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 3000], terminal_ef_rc=3000, terminal_ef=2900, outcome="victory", scale=250
    )
    assert r_vic_hi[-1] == pytest.approx(400 / 250, abs=1e-12)
    r_def_lo = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 976], terminal_ef_rc=976, terminal_ef=950, outcome="defeat", scale=250
    )
    assert r_def_lo == pytest.approx([1.0, 0.0], abs=1e-12)
    r_def_hi = equip_fuel_repair_step_rewards(
        [START_EQUIP_FUEL, 2600], terminal_ef_rc=2600, terminal_ef=2500, outcome="defeat", scale=250
    )
    assert sum(r_def_hi) == pytest.approx((EQUIP_FUEL_DEFEAT_CAP - START_EQUIP_FUEL) / 250, abs=1e-12)
    for to_out in ("stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze"):
        r_to = equip_fuel_repair_step_rewards(
            [START_EQUIP_FUEL, 1000], terminal_ef_rc=1000, terminal_ef=950, outcome=to_out, scale=250
        )
        assert sum(r_to) == pytest.approx(-100 / 250, abs=1e-12)
    for bad_scale in (0, -1, True, False, 250.0, "250", None):
        with pytest.raises(ValueError):
            equip_fuel_repair_terminal_reward(1000, term_ef=900, outcome="defeat", scale=bad_scale)
        with pytest.raises(ValueError):
            equip_fuel_repair_step_rewards(
                [START_EQUIP_FUEL],
                terminal_ef_rc=START_EQUIP_FUEL,
                terminal_ef=START_EQUIP_FUEL,
                outcome="defeat",
                scale=bad_scale,
            )

    def make_seg(start, end, sector, end_kind):
        return {
            "start": start,
            "end": end,
            "sector": sector,
            "end_kind": end_kind,
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0 if end_kind not in ("non_combat_defeat", "timeout") else -1.0,
        }

    # 3. Threshold boundary: exactly 20 non-progress steps (including advance_event) -> ALL +0.0 (no -0.0)!
    acts_20 = ["advance_event"] * 20
    segs_20 = [make_seg(0, 19, 1, "victory")]
    pens_20 = macro_beacon_spin_penalties(segs_20, [False] * 20, acts_20, [True] * 20)
    assert pens_20 == [0.0] * 20
    assert all(math.copysign(1.0, p) > 0 for p in pens_20)

    # 4. 21 non-progress steps + 1 accepted jump: jump itself gets +0.0, steps 0..20 get -0.005!
    acts_22 = ["advance_event"] * 21 + ["jump"]
    segs_22 = [make_seg(0, 21, 1, "victory")]
    pens_22 = macro_beacon_spin_penalties(segs_22, [False] * 22, acts_22, [True] * 22)
    assert pens_22[:21] == pytest.approx([-0.005] * 21, abs=1e-12)
    assert pens_22[21] == 0.0 and math.copysign(1.0, pens_22[21]) > 0

    # 5. True-progress actions do NOT increment np_cnt; refused jump does NOT reset visit!
    # 15 power_up + refused jump (progress act, accepted=False -> no reset, no np_cnt!) + 6 advance_event = 21 np!
    acts_ref = ["power_up"] * 15 + ["jump"] + ["advance_event"] * 6
    acc_ref = [True] * 15 + [False] + [True] * 6
    pens_ref = macro_beacon_spin_penalties([make_seg(0, 21, 1, "victory")], [False] * 22, acts_ref, acc_ref)
    assert pens_ref == pytest.approx([-0.005] * 22, abs=1e-12)

    # 6. Accepted jump, accepted wait, accepted next_sector, sector change, and combat ALL reset visit!
    # Visit A (0..20): 20 advance_event + accepted jump (0 spin)
    # Visit B (21..40): 19 power_up + accepted wait (20 np -> 0 spin! Wait resets visit at 41!)
    # Visit C (41..61): 21 advance_event (21 np -> -0.005 on 41..61!) -> Combat at 62 -> Visit D (63..82): 20 np (0!)
    # Sector change at 83 (sector 1->2, non-boundary act) resets visit -> Visit E (83..102): 20 np (0!).
    acts_multi = (
        ["advance_event"] * 20
        + ["jump"]  # 20: accepted -> resets at 21
        + ["power_up"] * 19
        + ["wait"]  # 40: accepted -> resets at 41 (np=20 <= 20)
        + ["advance_event"] * 21  # 41..61: np=21 -> -0.005
        + ["advance_short"]  # 62: combat -> 0.0 and resets at 63
        + ["advance_event"] * 20  # 63..82: S1, np=20 -> 0.0
        + ["advance_event"] * 20  # 83..102: S2 (sector change resets!), np=20 -> 0.0
    )
    sc_multi = [False] * 62 + [True] + [False] * 40
    acc_multi = [True] * len(acts_multi)
    segs_multi = [
        make_seg(0, 61, 1, "next_bout"),
        make_seg(63, 82, 1, "next_sector"),
        make_seg(83, 102, 2, "victory"),
    ]
    pens_multi = macro_beacon_spin_penalties(segs_multi, sc_multi, acts_multi, acc_multi)
    assert pens_multi[:41] == [0.0] * 41
    assert pens_multi[41:62] == pytest.approx([-0.005] * 21, abs=1e-12)
    assert pens_multi[62] == 0.0 and math.copysign(1.0, pens_multi[62]) > 0
    assert pens_multi[63:] == [0.0] * 40

    # 7. Suffix cap at 0.30 (100 non-progress steps -> 80 steps of 0.005 = 0.40, capped at 0.30)!
    acts_100 = ["advance_event"] * 100
    pens_100 = macro_beacon_spin_penalties([make_seg(0, 99, 1, "victory")], [False] * 100, acts_100, [True] * 100)
    # Suffix from u=40..99 is 60 * 0.005 = 0.30; u=0..40 all capped at -0.30; u=41..99 ramp linearly!
    assert pens_100[:41] == pytest.approx([-0.30] * 41, abs=1e-12)
    for u in range(41, 100):
        assert pens_100[u] == pytest.approx(-0.005 * (100 - u), abs=1e-12)

    # 8. Pure combat episode -> all +0.0; invalid inputs rejected cleanly!
    assert macro_beacon_spin_penalties([], [True, True], ["aim", "advance_short"], [True, True]) == [0.0, 0.0]
    for bad_args in (
        ([], [], [], []),
        ([make_seg(0, 0, 1, "victory")], [False], ["jump", "jump"], [True]),
        ([make_seg(0, 0, 1, "victory")], [0], ["jump"], [True]),
        ([make_seg(0, 0, 1, "victory")], [False], ["jump"], [1]),
        ([make_seg(0, 0, 1, "victory")], [False], [""], [True]),
        ([make_seg(0, 0, 1, "victory")], [False], [None], [True]),
    ):
        with pytest.raises(ValueError):
            macro_beacon_spin_penalties(*bad_args)


class MacroPacedCohortGame(VoyageGame):
    """Synthetic cohort with configurable macro length to exercise both macro_weight < 1 and == 1 regimes."""

    def __init__(self, extra_macro_steps=25):
        super().__init__()
        self.extra_macro_steps = extra_macro_steps

    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        for sec in self.raw["map"]["sectors"]:
            sec["type"] = "Mint"
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        from tests.test_visible import no_store, store_box

        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            if self.n <= self.extra_macro_steps:
                # Non-progress macro spin steps (power toggle / advance_event)!
                assert action["type"] == "advance_event"
                self.frames += 5
                self.raw["sim_time"] += 0.25
            elif self.n == self.extra_macro_steps + 1:
                assert action["type"] == "open_map"
                p["hull"] = 20
                p["scrap"] += 40
                self.raw["shop"] = {
                    "here": True,
                    "button": {"active": True},
                    "tab": 0,
                    "page": 1,
                    "pages": 1,
                    "boxes": [store_box(11, "repair", None, 2)],
                }
                self.raw["windows"] = ["store"]
                self.raw["input"].update(keys="store", clicks="store", rclicks="store")
            elif self.n == self.extra_macro_steps + 2:
                assert action["type"] == "buy" and action["item"] == 11
                p["scrap"] -= 2
                p["hull"] += 1
                self.raw["shop"] = no_store()
                self.raw["windows"] = []
                on_map(self.raw, choosing=True, next_sector=True)
            elif self.n == self.extra_macro_steps + 3:
                assert action["type"] == "next_sector"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False, sector=1)
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n in (self.extra_macro_steps + 4, self.extra_macro_steps + 5):
                assert action["type"] == "power"
            elif self.n == self.extra_macro_steps + 6:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 30
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 3:
                assert action["type"] == "advance_event"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "open_map"
                self.raw.update(gameover=True, victory=True)


def macro_paced_heavy_factory(spec):
    return _worker.real_backend(spec, MacroPacedCohortGame(extra_macro_steps=23))


def macro_paced_combat_heavy_factory(spec):
    return _worker.real_backend(spec, MacroPacedCohortGame(extra_macro_steps=0))


def test_macro_paced_survival_chains_and_state_balanced_collector_batch(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261220)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)

    # 1. Direct oracle on macro_paced_survival_chains (combat parity with Bout5/Bout6 + Bout7 macro formula).
    sc_ep = [False] * 22 + [True] * 5 + [False] * 2
    ep_flags = [False] * 22 + [False, False, False, False, True] + [False, False]
    act_names = (
        ["advance_event"] * 21 + ["jump"] + ["power_down"] * 4 + ["advance_short"] + ["open_map", "advance_short"]
    )
    acc_flags = [True] * len(sc_ep)
    bouts = [
        {
            "start": 22,
            "end": 26,
            "has_ship": True,
            "fight_number": 1,
            "outcome": "won",
            "survival_reward": 0.8,
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 8,
            "e_max_hull": 8,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        }
    ]
    bout_o2 = [{"end_ship_o2": 40, "end_o2_down": True}]
    segs = [
        {
            "start": 0,
            "end": 21,
            "sector": 1,
            "end_kind": "next_bout",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
        {
            "start": 27,
            "end": 28,
            "sector": 2,
            "end_kind": "non_combat_defeat",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 0,
            "end_crew_hp": 0,
            "survival_reward": -1.0,
        },
    ]
    ef_rc_r = [0.0] * 21 + [0.4] + [0.0] * 4 + [0.8] + [0.0, 0.0]
    est = [0.05 * i for i in range(len(sc_ep))]
    gains, targets = macro_paced_survival_chains(
        bouts, bout_o2, segs, ef_rc_r, 3, est, sc_ep, ep_flags, act_names, acc_flags
    )
    _, c5_targets = critic_paced_survival_chains(bouts, bout_o2, segs, ef_rc_r, est, sc_ep, ep_flags)
    assert targets[22:27] == c5_targets[22:27]
    m_pen = macro_beacon_spin_penalties(segs, sc_ep, act_names, acc_flags)
    for idx in (*range(22), 27, 28):
        seg = next(s for s in segs if s["start"] <= idx <= s["end"])
        want = 0.50 * seg["survival_reward"] + sum(ef_rc_r[idx:]) + 0.20 * (3 - seg["sector"]) + m_pen[idx]
        assert targets[idx] == pytest.approx(want, abs=1e-12)
        assert gains[idx] == pytest.approx(want - est[idx], abs=1e-12)

    # 2. Full Bridge + Collector + PPO update test for BOTH macro_weight < 1 (N_m > N_c) and == 1 (N_m <= N_c)!
    settings = fullgame_runner._settings_for(1e-4, {"macro_paced_survival_settlement": True})
    assert (
        settings.rate,
        settings.gamma,
        settings.lam,
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.separate_va_clip,
        settings.entropy_pk_detached,
        settings.micro_chunk,
        settings.grader_rate,
    ) == (1e-4, 1.0, 0.95, 0.005, 2, 3, True, True, 64, 3e-4)

    class RoutingMacroPacedNet(model.Net):
        def __init__(self, *args, spin_steps=23, **kwargs):
            super().__init__(*args, **kwargs)
            self._spin_steps = spin_steps
            self._s1_spin = 0
            self._s1_combat = 0

        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("buy")).any():
                    want = "buy"
                elif (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    want = ("power_down", "power_down", "advance_short")[self._s1_combat]
                    self._s1_combat += 1
                elif in_combat:
                    want = "advance_event"
                elif rooms == 2 and self._s1_combat > 0:
                    want = "advance_short"
                elif rooms == 2 and self._s1_spin < self._spin_steps:
                    want = "advance_event"
                    self._s1_spin += 1
                else:
                    want = "open_map"
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))

    def run_regime(backend_name, spin_steps, seeds_tuple):
        net = RoutingMacroPacedNet(
            schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True, spin_steps=spin_steps
        )
        net.add_room_links()
        net.add_route_distance()
        net.add_repair_crew()
        net.add_center_rooms()
        net.add_oxygen_response()
        net.add_split_critic()
        net.add_crew_survival()
        net.add_atmosphere_safety()
        net.add_bounded_safety(priors=bundle)
        net.add_combat_readiness()
        episodes = [
            bridge.BridgeEpisode(
                FullGameSpec(seed, expose_hidden=True),
                bundle,
                python_cmd=bridge.local_command(),
                backend=backend_name,
                directional_airlocks=True,
            )
            for seed in seeds_tuple
        ]
        captured = {}
        orig_batch = Collector.batch

        def spy_batch(collector, **kwargs):
            captured["traces"] = copy.deepcopy(collector.traces)
            res = orig_batch(collector, **kwargs)
            captured["batch"] = res
            return res

        monkeypatch.setattr(Collector, "batch", spy_batch)
        try:
            collect_update(
                net,
                episodes,
                torch.Generator().manual_seed(19),
                decisions=4,
                episode_limit=len(seeds_tuple),
                timers=dict.fromkeys(STAGES, 0.0),
                on_wave=lambda *_: None,
                update=lambda b: check2.update_paired(
                    net,
                    ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate),
                    b,
                    settings,
                    torch.Generator(),
                    grader_only=False,
                ),
                macro_paced_survival_settlement=True,
            )
        finally:
            monkeypatch.setattr(Collector, "batch", orig_batch)
        return net, captured["traces"], captured["batch"]

    # Regime A: Macro-heavy (N_m > N_c) -> macro_weight = N_c / N_m < 1.0!
    net_a, traces_a, batch_a = run_regime("test_fullgame:macro_paced_heavy_factory", 23, (1, 2))
    n_c_a = batch_a.diagnostics["combat_decisions"]
    n_m_a = batch_a.diagnostics["macro_decisions"]
    assert n_m_a > n_c_a > 0
    exp_w_a = n_c_a / n_m_a
    assert batch_a.diagnostics["macro_state_weight"] == pytest.approx(exp_w_a, abs=1e-12)
    assert batch_a.sample_weights is not None and batch_a.critic_weights is not None
    assert batch_a.diagnostics["effective_combat_weight"] == pytest.approx(float(n_c_a), abs=1e-5)
    assert batch_a.diagnostics["effective_macro_weight"] == pytest.approx(float(n_c_a), abs=1e-5)
    # Verify trace.act_names and spin penalty fired on Seed 1's 23 advance_event macro steps!
    assert traces_a[1].act_names[:23] == ["advance_event"] * 23
    assert traces_a[1].act_names[23:26] == ["open_map", "buy", "next_sector"]
    # Oracle verification of targets, sample_weights, critic_weights, advantage, diagnostics!
    oracle_raw = np.empty(len(batch_a.picks), dtype=np.float64)
    oracle_sc = np.empty(len(batch_a.picks), dtype=bool)
    oracle_sw = np.empty(len(batch_a.picks), dtype=np.float64)
    oracle_cw = np.empty(len(batch_a.picks), dtype=np.float64)
    for seed in (1, 2):
        tr = traces_a[seed]
        ef_rc_seq = [e + 3 * f + c for e, f, c in zip(tr.equipment, tr.fuel, tr.repair_credit, strict=True)]
        term_ef = tr.terminal_equipment + 3 * tr.terminal_fuel
        ef_rc_r = equip_fuel_repair_step_rewards(
            ef_rc_seq,
            terminal_ef_rc=term_ef + tr.terminal_repair_credit,
            terminal_ef=term_ef,
            outcome=tr.outcome,
            scale=250,
        )
        g_ep, t_ep = macro_paced_survival_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_rc_r,
            tr.max_sector,
            tr.b,
            tr.state_combat,
            tr.ends_pause,
            tr.act_names,
            tr.accepted,
        )
        cw_raw = combat_only_pause_zero_weights(tr.frames, tr.state_combat)
        sw_ep = [1.0 if sc else exp_w_a for sc in tr.state_combat]
        cw_ep = [w if sc else exp_w_a for w, sc in zip(cw_raw, tr.state_combat, strict=True)]
        oracle_raw[tr.rows] = g_ep
        oracle_sc[tr.rows] = tr.state_combat
        oracle_sw[tr.rows] = np.asarray(sw_ep, dtype=np.float32).astype(np.float64)
        oracle_cw[tr.rows] = np.asarray(cw_ep, dtype=np.float32).astype(np.float64)
        assert batch_a.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch_a.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch_a.sample_weights[tr.rows].tolist() == pytest.approx(sw_ep, abs=1e-6)
        assert batch_a.critic_weights[tr.rows].tolist() == pytest.approx(cw_ep, abs=1e-6)
    for name, mask in (("combat", oracle_sc), ("macro", ~oracle_sc)):
        sub = oracle_raw[mask]
        mu, sd = float(np.mean(sub)), float(np.std(sub, ddof=0))
        assert batch_a.diagnostics[f"critic_effective_{name}_weight"] == pytest.approx(
            float(np.sum(oracle_cw[mask])), abs=1e-5
        )
        assert batch_a.advantage.numpy()[mask] == pytest.approx((sub - mu) / sd, abs=1e-6)

    # Regime B: verify combat-heavy / N_m <= N_c (w=1.0) and N_c == 0 (w=1.0, never 0)!
    _, _, batch_b = run_regime("test_fullgame:macro_paced_combat_heavy_factory", 0, (1,))
    assert batch_b.diagnostics["macro_state_weight"] == pytest.approx(
        min(1.0, batch_b.diagnostics["combat_decisions"] / batch_b.diagnostics["macro_decisions"]), abs=1e-12
    )
    # Direct test of _balance_macro_state_weights for N_m <= N_c (w=1.0) and N_c == 0 (w=1.0, never 0)!
    from learn.fullgame_collect import _balance_macro_state_weights

    sw_ge, cw_ge, mw_ge = _balance_macro_state_weights(
        torch.tensor([True, True, True, False, False]), torch.tensor([0.5, 0.5, 1.0, 1.0, 1.0])
    )
    assert mw_ge == 1.0
    assert sw_ge.tolist() == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert cw_ge.tolist() == [0.5, 0.5, 1.0, 1.0, 1.0]
    sw_nc0, cw_nc0, mw_nc0 = _balance_macro_state_weights(
        torch.tensor([False, False, False]), torch.tensor([1.0, 1.0, 1.0])
    )
    assert mw_nc0 == 1.0
    assert sw_nc0.tolist() == [1.0, 1.0, 1.0]
    assert cw_nc0.tolist() == [1.0, 1.0, 1.0]

    # Reject invalid act_names / accepted / mutual exclusivity / split_critic / eval!
    for mutate in (
        lambda tr: setattr(tr, "act_names", ["open_map"]),
        lambda tr: setattr(tr, "act_names", [""] * len(tr.rewards)),
        lambda tr: setattr(tr, "accepted", [1] * len(tr.rewards)),
    ):
        bad_col = Collector(net_a, None, train=True, temperature=1.0, timers={}, frames=[None] * len(traces_a[1].rows))
        bad_tr = copy.deepcopy(traces_a[1])
        bad_tr.rows = list(range(len(bad_tr.rewards)))
        mutate(bad_tr)
        bad_col.traces[1] = bad_tr
        with pytest.raises(ValueError, match="act_names"):
            bad_col.batch(macro_paced_survival_settlement=True)

    non_split = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    with pytest.raises(ValueError, match="split-critic"):
        collect_update(
            non_split,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=lambda *_: None,
            macro_paced_survival_settlement=True,
        )
    with pytest.raises(ValueError, match="requires training"):
        collect_update(
            net_a,
            [],
            None,
            decisions=1,
            episode_limit=1,
            timers={},
            on_wave=None,
            update=None,
            macro_paced_survival_settlement=True,
        )
    for bad_other in (
        {"macro_prog_survival_settlement": True},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError, match="cannot be combined"):
            collect_update(
                net_a,
                [],
                None,
                decisions=1,
                episode_limit=1,
                timers={},
                on_wave=None,
                update=lambda *_: None,
                macro_paced_survival_settlement=True,
                **bad_other,
            )


def test_bout7_full_package_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2027)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout7.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "macro_paced_survival_settlement": True,
    }

    # Prerequisite & mutual exclusivity rejections before launch.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"directional_airlocks": False},
        {"combat_readiness": 1},
        {"macro_paced_survival_settlement": 1},
        {"macro_prog_survival_settlement": True},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Missing --bounded-safety on bare weights refused cleanly.
    with pytest.raises(ValueError, match="combat readiness requires bounded safety"):
        no_bs = tmp_path / "b7_no_bs"
        no_bs.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"bounded_safety": None})),
            tmp_path / "no_bs_runs",
            no_bs,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort Bout7 run (3 warmup + 4th joint PPO update) with v13 + power_guard + macro_paced!
    direct_runs, direct_state = tmp_path / "direct_b7_runs", tmp_path / "direct_b7_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.COMBAT_READINESS_VERSION == 13
    assert direct_ckpt["model"]["combat_readiness"] is True and direct_ckpt["model"]["bounded_safety"] is True
    assert direct_ckpt["config"]["combat_readiness"] is True
    assert direct_ckpt["config"]["bounded_safety"] is True
    assert direct_ckpt["config"]["power_guard"] is True
    assert direct_ckpt["config"]["macro_paced_survival_settlement"] is True
    assert direct_ckpt["config"]["settings"]["entropy_weight"] == 0.005
    assert direct_ckpt["config"]["settings"]["grader_epochs"] == 2
    assert direct_ckpt["config"]["settings"]["critic_warmup_updates"] == 3
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 3e-4
    assert direct_ckpt["config"]["settings"]["separate_va_clip"] is True
    assert direct_ckpt["config"]["settings"]["entropy_pk_detached"] is True

    direct_ppo = [
        json.loads(line)
        for line in (direct_state / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "ppo"
    ]
    assert len(direct_ppo) == 4
    for ev in direct_ppo:
        for key in (
            "effective_combat_weight",
            "effective_macro_weight",
            "critic_effective_combat_weight",
            "critic_effective_macro_weight",
            "macro_state_weight",
        ):
            assert key in ev

    # Staged resume across warmup boundaries (1 -> 3 -> 4) omitting flags matches direct run BIT-FOR-BIT!
    res_runs, res_state = tmp_path / "res_b7_runs", tmp_path / "res_b7_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "macro_paced_survival_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval v13 checkpoint omitting arch/settlement flags succeeds!
    ev_dir = tmp_path / "eval_b7"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b7",
                    "episodes": 1,
                    "question": "eval bout7",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "bounded_safety": None,
                    "combat_readiness": None,
                    "macro_paced_survival_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "macro_paced_survival_settlement" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["combat_readiness"] is True

    # Resume mismatch rejections & initial.pt tampering check!
    for bad_res in (
        {"combat_readiness": False},
        {"macro_paced_survival_settlement": False},
        {"macro_paced_survival_settlement": None, "macro_prog_survival_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable combat readiness"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_name in ("combat_readiness", "macro_paced_survival_settlement"):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_name]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {field_name.replace('_', ' ')}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]combat-readiness and --[no-]macro-paced-survival-settlement + eval refusal!
    parsed = {}

    def capture_budget(ns):
        parsed["cr"] = ns.combat_readiness
        parsed["mp"] = ns.macro_paced_survival_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (
            ([], (None, None)),
            (["--combat-readiness", "--macro-paced-survival-settlement"], (True, True)),
            (["--no-combat-readiness", "--no-macro-paced-survival-settlement"], (False, False)),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b7-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert (parsed["cr"], parsed["mp"]) == exp
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "eval",
                "--name",
                "b7-ev-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--question",
                "q",
                "--checkpoint",
                str(direct_state / "checkpoint.pt"),
                "--macro-paced-survival-settlement",
            ]
        )


def test_survival_ordered_retreat_rewards_and_tracker():
    # 1. Exhaustive hull & crew grid: jumped_away strictly in [-0.49, -0.20], ALWAYS > defeat [-1.0, -0.5] and < 0.0!
    for p_max in (10, 30):
        for p_end in range(0, p_max + 1, 5):
            for sc in (1, 3, 8):
                for ec in range(sc + 1):
                    r = jumped_away_survival_bout_reward(p_end, p_max, sc, ec)
                    assert -0.49 <= r <= -0.20
                    assert r > -0.50  # strictly above EVERY possible defeat reward [-1.0, -0.5]!
                    assert r < 0.0  # strictly below gotaway (0.0) and won ([0.0, 1.0])!
    # Exact boundary values:
    assert jumped_away_survival_bout_reward(30, 30, 3, 3) == pytest.approx(-0.20, abs=1e-12)
    assert jumped_away_survival_bout_reward(15, 30, 3, 3) == pytest.approx(-0.325, abs=1e-12)
    assert jumped_away_survival_bout_reward(0, 30, 3, 0) == pytest.approx(-0.49, abs=1e-12)  # clamped from -0.60!

    # 2. SurvivalBoutTracker with retreat_reward_mode="survival_ordered" vs "legacy" (both step & finish)!
    def combat_obs(hull=24, crew_n=3):
        return {
            "player": {
                "hull": hull,
                "max_hull": 30,
                "jumping": False,
                "intruder_alert": False,
                "oxygen": 100,
                "systems": [{"id": 2, "health": 1, "effective_power": 1}],
                "crew": [{"box": i + 1, "health_bar": 49, "drone": False, "dead": False} for i in range(crew_n)],
                "crew_between": [],
            },
            "enemy": {"hull": 8, "max_hull": 8, "hostile": True, "destroyed": False, "jumping": False},
        }

    calm = combat_obs(hull=24, crew_n=2) | {"enemy": None}
    for mode in ("legacy", "survival_ordered"):
        tr = SurvivalBoutTracker(track_o2=True, retreat_reward_mode=mode)
        tr.observe(combat_obs(hull=30, crew_n=3), 1)
        tr.step({"type": "jump", "beacon": 2}, True, calm, 1)
        bouts = tr.finish(
            {"type": "advance_short"},
            True,
            "victory",
            terminal_player_hull=24,
            terminal_enemy_hull=None,
            terminal_crew_count=2,
            terminal_crew_hp=98,
            terminal_ship_o2=100,
            terminal_o2_down=False,
        )
        assert len(bouts) == 1 and bouts[0]["outcome"] == "jumped_away"
        if mode == "legacy":
            assert bouts[0]["survival_reward"] == -1.0
        else:
            want = jumped_away_survival_bout_reward(24, 30, 3, 2)
            assert bouts[0]["survival_reward"] == pytest.approx(want, abs=1e-12)
            assert -0.49 <= bouts[0]["survival_reward"] <= -0.20
            validate_survival_bouts(bouts, [True, False], retreat_reward_mode="survival_ordered")
            with pytest.raises(ValueError, match="out of bounds"):
                validate_survival_bouts(bouts, [True, False], retreat_reward_mode="legacy")

    # Terminal jump_away in finish():
    tr_fin = SurvivalBoutTracker(track_o2=True, retreat_reward_mode="survival_ordered")
    tr_fin.observe(combat_obs(hull=30, crew_n=3), 1)
    bouts_fin = tr_fin.finish(
        {"type": "jump", "beacon": 2},
        True,
        "defeat",
        terminal_player_hull=15,
        terminal_enemy_hull=8,
        terminal_crew_count=3,
        terminal_crew_hp=147,
        terminal_ship_o2=100,
        terminal_o2_down=False,
    )
    assert bouts_fin[0]["outcome"] == "jumped_away"
    assert bouts_fin[0]["survival_reward"] == pytest.approx(-0.325, abs=1e-12)
    with pytest.raises(ValueError, match="retreat_reward_mode"):
        SurvivalBoutTracker(retreat_reward_mode="bogus")


def test_tactical_beacon_spin_penalties_progress_zero_unready_exempt_and_hard_cap():
    def seg(start, end, sector=1, end_kind="victory"):
        return {
            "start": start,
            "end": end,
            "sector": sector,
            "end_kind": end_kind,
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        }

    # 1. Forward/local-only: NO backward propagation onto np_cnt <= 20 or ANY progress act!
    #    20 advance_event (np=1..20 -> 0.0!) + store_open + buy + buy_confirm + buy_decline + sell + upgrade +
    #    upgrade_reactor + choose + close (ALL progress -> 0.0!) + 3 advance_event (np=21..23) + upgrade (0.0!) +
    #    1 advance_event (np=24).
    prog_list = [
        "store_open",
        "buy",
        "buy_confirm",
        "buy_decline",
        "sell",
        "upgrade",
        "upgrade_reactor",
        "choose",
        "close",
    ]
    assert set(prog_list) <= TACTICAL_PROGRESS_ACTS
    acts = ["advance_event"] * 20 + prog_list + ["advance_event"] * 3 + ["upgrade", "advance_event"]
    n = len(acts)
    pens = tactical_beacon_spin_penalties([seg(0, n - 1)], [False] * n, acts, [True] * n, [False] * n)
    # First 20 normal steps AND all 9 progress acts before spin: strictly 0.0!
    assert pens[: 20 + len(prog_list)] == [0.0] * (20 + len(prog_list))
    # Interleaved upgrade AFTER np > 20: strictly 0.0!
    assert pens[-2] == 0.0
    # The 4 excess steps (np=21,22,23,24) get exact forward suffix -0.020, -0.015, -0.010, -0.005!
    excess_idx = [20 + len(prog_list), 21 + len(prog_list), 22 + len(prog_list), n - 1]
    assert [pens[i] for i in excess_idx] == pytest.approx([-0.020, -0.015, -0.010, -0.005], abs=1e-12)

    # 2. Unready readiness acts exempt up to hard cap 45, trigger immediately at step 46!
    readiness_cycle = ["move", "power_up", "weapon_power_on", "advance_short", "advance_medium", "advance_event"]
    assert set(readiness_cycle) == TACTICAL_READINESS_ACTS
    acts_45 = [readiness_cycle[i % len(readiness_cycle)] for i in range(TACTICAL_SPIN_HARD_CAP)]
    assert tactical_beacon_spin_penalties([seg(0, 44)], [False] * 45, acts_45, [True] * 45, [True] * 45) == [0.0] * 45
    # Step 46..48 trigger hard cap immediately (-0.015, -0.010, -0.005) while 0..44 stay 0.0!
    acts_48 = [*acts_45, "advance_event", "move", "advance_event"]
    pens_48 = tactical_beacon_spin_penalties([seg(0, 47)], [False] * 48, acts_48, [True] * 48, [True] * 48)
    assert pens_48[:45] == [0.0] * 45
    assert pens_48[45:] == pytest.approx([-0.015, -0.010, -0.005], abs=1e-12)

    # Non-readiness act (e.g. door) while unready STILL increments np_cnt and triggers at 21!
    acts_door = ["door"] * 22
    pens_door = tactical_beacon_spin_penalties([seg(0, 21)], [False] * 22, acts_door, [True] * 22, [True] * 22)
    assert pens_door[:20] == [0.0] * 20
    assert pens_door[20:] == pytest.approx([-0.010, -0.005], abs=1e-12)

    # Cap at -0.30 verified!
    acts_100 = ["advance_event"] * 100
    pens_100 = tactical_beacon_spin_penalties([seg(0, 99)], [False] * 100, acts_100, [True] * 100, [False] * 100)
    assert pens_100[:20] == [0.0] * 20
    assert pens_100[20:41] == pytest.approx([-0.30] * 21, abs=1e-12)
    assert pens_100[99] == pytest.approx(-0.005, abs=1e-12)


def test_voyage_crew_credit_and_tactical_survival_chains_conservation_and_gae():
    # 1. Voyage.crew_credit: store crew hire credits min(scrap_drop, 65) per hired crew; refused/free/non-crew = 0!
    prices, obs = kestrel()
    voy = Voyage(prices)
    voy.observe(obs)
    assert voy.crew_credit == 0 and CREW_CREDIT_CAP == 65
    obs["player"]["scrap"] = 200
    obs["shop"] = {
        "open": True,
        "items": [
            {"id": 1, "kind": "crew", "price": 45},
            {"id": 2, "kind": "crew", "price": 80},
            {"id": 3, "kind": "fuel", "price": 3},
        ],
    }
    voy.observe(obs, accepted=True)
    # Hire 45-scrap human (+1 crew) -> crew_credit += 45.
    voy.choosing(obs, {"type": "buy", "item": 1})
    obs["player"]["scrap"] = 155
    obs["player"]["crew"].append({"box": 4, "name": "hire1", "species": "human"})
    voy.observe(obs, accepted=True)
    assert voy.crew_credit == 45
    # Hire 80-scrap crew (+1 crew) -> capped at 65 (total 110).
    voy.choosing(obs, {"type": "buy", "item": 2})
    obs["player"]["scrap"] = 75
    obs["player"]["crew"].append({"box": 5, "name": "hire2", "species": "human"})
    voy.observe(obs, accepted=True)
    assert voy.crew_credit == 110
    # Refused buy, confirm=False buy, non-crew buy, and free event crew add 0!
    voy.choosing(obs, {"type": "buy", "item": 1})
    obs["player"]["scrap"] = 30
    obs["player"]["crew"].append({"box": 6, "name": "refused", "species": "human"})
    voy.observe(obs, accepted=False)
    assert voy.crew_credit == 110
    voy.choosing(obs, {"type": "buy", "item": 1, "confirm": False})
    voy.observe(obs, accepted=True)
    assert voy.crew_credit == 110
    voy.choosing(obs, {"type": "choose", "choice": 0})
    obs["player"]["crew"].append({"box": 7, "name": "freebie", "species": "human"})
    voy.observe(obs, accepted=True)
    assert voy.crew_credit == 110

    # 2. tactical_survival_chains: exact R_bout conservation (<1e-12) across won/defeat/jumped_away/boarder/gotaway
    #    AND within-bout check2.time_step_advantages temporal credit assignment!
    def snap(ph, pm, eh, em, cc, chp, aph, aeh, acc, achp):
        return {
            "p_hull": ph,
            "p_max_hull": pm,
            "e_hull": eh,
            "e_max_hull": em,
            "crew_count": cc,
            "crew_hp": chp,
            "after_p_hull": aph,
            "after_e_hull": aeh,
            "after_crew_count": acc,
            "after_crew_hp": achp,
        }

    # Bout 1 (steps 0..4, won):
    #   step 0 (frames=0, paused aim): no damage
    #   step 1 (frames=30): enemy takes 4/8 damage (+0.25 step_r!)
    #   step 2 (frames=30): player takes 3/30 hull damage (-0.04 step_r!)
    #   step 3 (frames=0, paused aim): no damage
    #   step 4 (frames=30, ends_pause=True): enemy dies 4->0 (+0.25) + kill residual!
    # Macro (step 5, sector 1, end_kind="next_bout", surv=-0.2) -> folds 0.5*(-0.2) = -0.10 into Bout 1!
    # Bout 2 (steps 6..7, jumped_away from legacy survival_reward=-1.0 -> recomputed to survival_ordered!)
    # Bout 3 (step 8, boarder-only won -> d_e_hull = 0)
    # Macro (step 9, sector 2, end_kind="victory")
    sc = [True, True, True, True, True, False, True, True, True, False]
    frames = [0, 30, 30, 0, 30, 0, 0, 15, 30, 0]
    ends_p = [False, True, True, False, True, False, False, True, True, False]
    acts = [
        "aim",
        "advance_short",
        "advance_short",
        "aim",
        "advance_short",
        "open_map",
        "aim",
        "jump",
        "advance_short",
        "open_sector_map",
    ]
    acc = [True] * 10
    unready = [False] * 10
    bouts = [
        {
            "start": 0,
            "end": 4,
            "has_ship": True,
            "fight_number": 1,
            "outcome": "won",
            "survival_reward": 1.0 - 0.4 * (3 / 30),
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 8,
            "e_max_hull": 8,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        },
        {
            "start": 6,
            "end": 7,
            "has_ship": True,
            "fight_number": 2,
            "outcome": "jumped_away",
            "survival_reward": -1.0,  # legacy bout -> recomputed to survival_ordered (-0.275)!
            "p_start_hull": 27,
            "p_max_hull": 30,
            "e_start_hull": 10,
            "e_max_hull": 10,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        },
        {
            "start": 8,
            "end": 8,
            "has_ship": False,
            "fight_number": None,
            "outcome": "won",
            "survival_reward": 1.0,
            "p_start_hull": 21,
            "p_max_hull": 30,
            "e_start_hull": 0,
            "e_max_hull": 1,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        },
    ]
    bout_o2 = [
        {"end_ship_o2": 60, "end_o2_down": False},  # o2_pen = 0.25 * 20/80 = 0.0625
        {"end_ship_o2": 100, "end_o2_down": False},
        {"end_ship_o2": 100, "end_o2_down": False},
    ]
    segs = [
        {
            "start": 5,
            "end": 5,
            "sector": 1,
            "end_kind": "next_bout",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 117,
            "survival_reward": -(147 - 117) / 147,
        },
        {
            "start": 9,
            "end": 9,
            "sector": 2,
            "end_kind": "victory",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
    ]
    snaps = [
        snap(30, 30, 8, 8, 3, 147, 30, 8, 3, 147),
        snap(30, 30, 8, 8, 3, 147, 30, 4, 3, 147),
        snap(30, 30, 4, 8, 3, 147, 27, 4, 3, 147),
        snap(27, 30, 4, 8, 3, 147, 27, 4, 3, 147),
        snap(27, 30, 4, 8, 3, 147, 27, 0, 3, 147),
        None,
        snap(27, 30, 10, 10, 3, 147, 21, 10, 3, 147),
        snap(21, 30, 10, 10, 3, 147, 21, None, 3, 147),
        snap(21, 30, None, None, 3, 147, 21, None, 3, 147),
        None,
    ]
    ef_r = [0.0] * 9 + [1.0]
    est = [0.0] * 10
    gains, targets = tactical_survival_chains(
        bouts, bout_o2, segs, ef_r, 2, est, sc, frames, ends_p, acts, acc, unready, snaps
    )
    # Exact R_bout conservation at start of EVERY bout!
    r_bout1 = max(-1.0, min(1.0, (1.0 - 0.04) - 0.0625)) + 0.5 * segs[0]["survival_reward"]
    r_bout2 = jumped_away_survival_bout_reward(21, 30, 3, 3)
    assert targets[0] == pytest.approx(r_bout1, abs=1e-12)
    assert targets[6] == pytest.approx(r_bout2, abs=1e-12)
    assert -0.49 <= targets[6] <= -0.20
    assert targets[8] == pytest.approx(1.0, abs=1e-12)
    # Exact Markovian remaining return inside Bout 1:
    #   step 0 had 0 delta -> targets[1] == targets[0]
    #   step 1 dealt 4/8 enemy dmg (+0.25) -> targets[2] == targets[1] - 0.25!
    #   step 2 took 3/30 player dmg (-0.04) -> targets[3] == targets[2] + 0.04!
    assert targets[1] == pytest.approx(targets[0], abs=1e-12)
    assert targets[2] == pytest.approx(targets[1] - 0.25, abs=1e-12)
    assert targets[3] == pytest.approx(targets[2] + 0.04, abs=1e-12)
    # Time-step GAE: step 0 (frames=0) has NO lambda decay to step 1 (gains[0] == gains[1] since est=0, step_r[0]=0!),
    #   whereas step 1 (frames=30) discounts later steps by 0.95!
    assert gains[0] == pytest.approx(gains[1], abs=1e-12)
    assert gains[1] != pytest.approx(targets[1], abs=1e-5)
    # Macro target uses TACTICAL_SECTOR_BONUS = 0.10!
    assert TACTICAL_SECTOR_BONUS == 0.10
    assert targets[5] == pytest.approx(0.50 * segs[0]["survival_reward"] + 1.0 + 0.10 * (2 - 1), abs=1e-12)


class TacticalCohortGame(VoyageGame):
    """Two-seed synthetic game exercising store crew_credit, within-bout combat damage, and sector transition."""

    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        for sec in self.raw["map"]["sectors"]:
            sec["type"] = "Mint"
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        from tests.test_visible import no_store, store_box

        self.n += 1
        p = self.raw["player"]
        if self.seed == 1:
            if self.n == 1:
                assert action["type"] == "open_map"
                p["scrap"] += 60
                self.raw["shop"] = {
                    "here": True,
                    "button": {"active": True},
                    "tab": 0,
                    "page": 1,
                    "pages": 1,
                    "boxes": [store_box(11, "crew", 1, 45, 1, name="human")],
                }
                self.raw["windows"] = ["store"]
                self.raw["input"].update(keys="store", clicks="store", rclicks="store")
            elif self.n == 2:
                assert action["type"] == "buy" and action["item"] == 11
                p["scrap"] -= 45
                new_crew = copy.deepcopy(p["crew"][0])
                new_crew.update(id=99, name="Hire", health=100, max_health=100)
                p["crew"].append(new_crew)
                self.raw["input"]["crew_boxes"].append(
                    {"ship": 0, "id": 99, "name": "Hire", "species": "human", "health": 100, "max_health": 100}
                )
                self.raw["crew_screen"]["counted"] = len(p["crew"])
                self.raw["shop"] = no_store()
                self.raw["windows"] = []
                on_map(self.raw, choosing=True, next_sector=True)
            elif self.n == 3:
                assert action["type"] == "next_sector"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False, sector=1)
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 4:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                self.raw["enemy"]["hull"] = max(1, self.raw["enemy"]["hull"] - 2)
            elif self.n == 5:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 30
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            if self.n == 1:
                assert action["type"] == "open_map"
                on_map(self.raw, choosing=False, next_sector=False)
            elif self.n == 2:
                assert action["type"] == "jump"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"]["open"] = False
                p["fuel"] -= 1
                self.raw["enemy"] = state(3)["enemy"]
            else:
                assert action["type"] == "advance_event"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
                self.raw.update(gameover=True, victory=True)


def tactical_cohort_factory(spec):
    return _worker.real_backend(spec, TacticalCohortGame())


def test_tactical_survival_collector_bridge_crew_credit_and_batch(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261401)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = fullgame_runner._settings_for(1e-4, {"tactical_survival_settlement": True})
    assert (
        settings.rate,
        settings.gamma,
        settings.lam,
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.separate_va_clip,
        settings.decouple_clip,
        settings.entropy_pk_detached,
        settings.micro_chunk,
        settings.grader_rate,
    ) == (1e-4, 1.0, 0.95, 0.005, 1, 3, True, True, True, 64, 1.5e-4)

    class RoutingTacticalNet(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("buy")).any():
                    want = "buy"
                elif (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    want = "advance_short"
                elif in_combat:
                    want = "advance_event"
                elif rooms == 2 and (offered_acts == self.schema.act("advance_short")).any() and self._post_combat:
                    want = "advance_short"
                else:
                    want = "open_map"
                if in_combat and rooms == 2:
                    self._post_combat = True
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingTacticalNet(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net._post_combat = False
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:tactical_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    try:
        collect_update(
            net,
            episodes,
            torch.Generator().manual_seed(29),
            decisions=4,
            episode_limit=2,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
            update=lambda b: captured.setdefault(
                "ppo_metrics",
                check2.update_paired(
                    net,
                    ppo.optimizers(net, settings.rate, grader_rate=settings.grader_rate),
                    b,
                    settings,
                    torch.Generator(),
                    grader_only=False,
                ),
            ),
            tactical_survival_settlement=True,
        )
    finally:
        monkeypatch.setattr(Collector, "batch", orig_batch)

    traces, batch = captured["traces"], captured["batch"]
    # Seed 1 hired a 45-scrap crew at step 1 -> crew_credit becomes 45 at step 2 and stays 45!
    assert traces[1].crew_credit == [0, 0, 45, 45, 45, 45]
    assert traces[1].terminal_crew_credit == 45
    assert traces[2].crew_credit == [0, 0, 0] and traces[2].terminal_crew_credit == 0
    assert len(traces[1].combat_snapshots) == len(traces[1].rewards)
    assert len(traces[1].unready_flags) == len(traces[1].rewards)
    assert "clip_backbone_steps" in captured["ppo_metrics"]
    assert "clip_macro_grader_steps" in captured["ppo_metrics"]

    # Oracle check on targets against tactical_survival_chains!
    for seed in (1, 2):
        tr = traces[seed]
        ef_rc_seq = [
            e + 3 * f + rc + cc
            for e, f, rc, cc in zip(tr.equipment, tr.fuel, tr.repair_credit, tr.crew_credit, strict=True)
        ]
        term_ef = tr.terminal_equipment + 3 * tr.terminal_fuel
        ef_rc_r = equip_fuel_repair_step_rewards(
            ef_rc_seq,
            terminal_ef_rc=term_ef + tr.terminal_repair_credit + tr.terminal_crew_credit,
            terminal_ef=term_ef,
            outcome=tr.outcome,
            scale=250,
        )
        _, t_ep = tactical_survival_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_rc_r,
            tr.max_sector,
            tr.b,
            tr.state_combat,
            tr.frames,
            tr.ends_pause,
            tr.act_names,
            tr.accepted,
            tr.unready_flags,
            tr.combat_snapshots,
        )
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)

    # Bridge rejects forged crew_credit!
    orig_read = bridge.BridgeEpisode._readline

    def forged_read(self):
        msg = orig_read(self)
        if msg["type"] == "step":
            msg["info"]["crew_credit"] += 10
        return msg

    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", forged_read)
    with (
        pytest.raises(bridge.BridgeFault, match="ship value differs"),
        bridge.BridgeEpisode(
            FullGameSpec(1, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:tactical_cohort_factory",
            directional_airlocks=True,
        ) as bad_ep,
    ):
        bad_ep.reset()


def test_bout8_full_package_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2028)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout8.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "tactical_routing": True,
        "tactical_survival_settlement": True,
    }

    # Prerequisite & mutual exclusivity rejections before launch.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"combat_readiness": False},
        {"directional_airlocks": False},
        {"tactical_routing": 1},
        {"tactical_survival_settlement": 1},
        {"macro_paced_survival_settlement": True},
        {"macro_prog_survival_settlement": True},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Missing --combat-readiness on bare weights refused cleanly.
    with pytest.raises(ValueError, match="tactical routing requires combat readiness"):
        no_cr = tmp_path / "b8_no_cr"
        no_cr.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"combat_readiness": None})),
            tmp_path / "no_cr_runs",
            no_cr,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort Bout8 run (3 warmup + 4th joint PPO update) with v14 + power_guard + tactical_survival!
    direct_runs, direct_state = tmp_path / "direct_b8_runs", tmp_path / "direct_b8_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.TACTICAL_ROUTING_VERSION == 14
    assert direct_ckpt["model"]["tactical_routing"] is True and direct_ckpt["model"]["combat_readiness"] is True
    assert direct_ckpt["config"]["tactical_routing"] is True
    assert direct_ckpt["config"]["tactical_survival_settlement"] is True
    assert direct_ckpt["config"]["settings"]["decouple_clip"] is True
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 1.5e-4
    assert direct_ckpt["config"]["settings"]["grader_epochs"] == 1
    assert direct_ckpt["config"]["settings"]["critic_warmup_updates"] == 3
    assert direct_ckpt["config"]["settings"]["entropy_weight"] == 0.005

    # Staged resume across warmup boundaries (1 -> 3 -> 4) omitting flags matches direct run BIT-FOR-BIT!
    res_runs, res_state = tmp_path / "res_b8_runs", tmp_path / "res_b8_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "tactical_routing": None,
        "tactical_survival_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval v14 checkpoint omitting arch/settlement flags succeeds!
    ev_dir = tmp_path / "eval_b8"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b8",
                    "episodes": 1,
                    "question": "eval bout8",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "bounded_safety": None,
                    "combat_readiness": None,
                    "tactical_routing": None,
                    "tactical_survival_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "tactical_survival_settlement" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["tactical_routing"] is True

    # Resume mismatch rejections & initial.pt tampering check!
    for bad_res in (
        {"tactical_routing": False},
        {"tactical_survival_settlement": False},
        {"tactical_survival_settlement": None, "macro_paced_survival_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable tactical routing"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_name in ("tactical_routing", "tactical_survival_settlement"):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_name]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {field_name.replace('_', ' ')}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]tactical-routing and --[no-]tactical-survival-settlement + eval refusal!
    parsed = {}

    def capture_budget(ns):
        parsed["tr"] = ns.tactical_routing
        parsed["ts"] = ns.tactical_survival_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (
            ([], (None, None)),
            (["--tactical-routing", "--tactical-survival-settlement"], (True, True)),
            (["--no-tactical-routing", "--no-tactical-survival-settlement"], (False, False)),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b8-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert (parsed["tr"], parsed["ts"]) == exp
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "eval",
                "--name",
                "b8-ev-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--question",
                "q",
                "--checkpoint",
                str(direct_state / "checkpoint.pt"),
                "--tactical-survival-settlement",
            ]
        )


def test_paced_tactical_beacon_spin_penalties_and_chains():
    assert PACED_TACTICAL_SECTOR_BONUS == 0.20
    assert (COMBAT_SHORT_ADVANCE_FREE, COMBAT_SHORT_ADVANCE_STEP, COMBAT_SHORT_ADVANCE_CAP_STEPS) == (2, 0.01, 15)
    assert frozenset({"advance_short", "advance_frame"}) == COMBAT_SHORT_ADVANCE_ACTS
    assert "open_map" not in PACED_TACTICAL_PROGRESS_ACTS
    assert "close" not in PACED_TACTICAL_PROGRESS_ACTS
    exempt_expected = {
        "jump",
        "next_sector",
        "open_sector_map",
        "buy",
        "sell",
        "buy_confirm",
        "buy_decline",
        "upgrade",
        "upgrade_reactor",
        "choose",
        "store_open",
    }
    assert exempt_expected == PACED_TACTICAL_PROGRESS_ACTS

    def seg(start, end, sector=1, end_kind="victory"):
        return {
            "start": start,
            "end": end,
            "sector": sector,
            "end_kind": end_kind,
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        }

    # 1. open_map <-> close churn past 20 penalized (even when unready=True!), while true progress acts stay 0.0!
    churn = ["open_map", "close"] * 12  # 24 steps -> first 20 = 0.0, steps 20..23 = -0.020, -0.015, -0.010, -0.005!
    interleaved_prog = [
        "store_open",
        "buy",
        "buy_confirm",
        "buy_decline",
        "sell",
        "upgrade",
        "upgrade_reactor",
        "choose",
    ]
    acts = [*churn[:20], *interleaved_prog, *churn[20:], "upgrade", "jump"]
    n = len(acts)
    pens = paced_tactical_beacon_spin_penalties([seg(0, n - 1)], [False] * n, acts, [True] * n, [True] * n)
    assert pens[: 20 + len(interleaved_prog)] == [0.0] * (20 + len(interleaved_prog))
    assert pens[20 + len(interleaved_prog) : 20 + len(interleaved_prog) + 4] == pytest.approx(
        [-0.020, -0.015, -0.010, -0.005], abs=1e-12
    )
    assert pens[-2:] == [0.0, 0.0]
    # Bout8 tactical_beacon_spin_penalties remains untouched (0.0 on open_map <-> close)!
    assert tactical_beacon_spin_penalties([seg(0, n - 1)], [False] * n, acts, [True] * n, [True] * n) == [0.0] * n

    # 2. paced_tactical_chains: exact R_bout conservation (<1e-12), consecutive advance_short penalty, resets,
    #    coexistence with pause_streak, and PACED_TACTICAL_SECTOR_BONUS == 0.20!
    def snap(ph, pm, eh, em, cc, chp, aph, aeh, acc, achp):
        return {
            "p_hull": ph,
            "p_max_hull": pm,
            "e_hull": eh,
            "e_max_hull": em,
            "crew_count": cc,
            "crew_hp": chp,
            "after_p_hull": aph,
            "after_e_hull": aeh,
            "after_crew_count": acc,
            "after_crew_hp": achp,
        }

    # Bout 1 (steps 0..24, 25 steps):
    #   0..18: 19 consecutive advance_short (streak 1..19):
    #          k=0,1 -> 0.0; k=2..16 -> -0.01*(k-1) (-0.01..-0.15); k=17,18 -> capped at -0.15!
    #   19: aim (resets as_streak=0; pause_streak=1)
    #   20..21: 2 consecutive advance_short (streak 1,2 -> 0.0!)
    #   22: advance_medium (resets as_streak=0!)
    #   23..24: 2 consecutive advance_short (streak 1,2 -> 0.0!), enemy dies at 24!
    # Macro (step 25, sector 1) -> Bout 2 (steps 26..27, jumped_away) -> Macro (step 28, sector 2, victory)
    b1_acts = (
        ["advance_short"] * 19
        + ["aim"]
        + ["advance_short", "advance_short"]
        + ["advance_medium"]
        + ["advance_short", "advance_short"]
    )
    assert len(b1_acts) == 25
    b1_ends_p = [a != "aim" for a in b1_acts]
    b1_frames = [0 if a == "aim" else 15 for a in b1_acts]
    sc = [True] * 25 + [False] + [True, True] + [False]
    frames = [*b1_frames, 0, 0, 15, 0]
    ends_p = [*b1_ends_p, False, False, True, False]
    acts_all = [*b1_acts, "open_map", "move", "jump", "open_sector_map"]
    acc_all = [True] * len(sc)
    unready_all = [False] * len(sc)
    bouts = [
        {
            "start": 0,
            "end": 24,
            "has_ship": True,
            "fight_number": 1,
            "outcome": "won",
            "survival_reward": 1.0 - 0.4 * (3 / 30),
            "p_start_hull": 30,
            "p_max_hull": 30,
            "e_start_hull": 8,
            "e_max_hull": 8,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        },
        {
            "start": 26,
            "end": 27,
            "has_ship": True,
            "fight_number": 2,
            "outcome": "jumped_away",
            "survival_reward": -1.0,
            "p_start_hull": 27,
            "p_max_hull": 30,
            "e_start_hull": 10,
            "e_max_hull": 10,
            "p_start_crew": 3,
            "p_start_crew_hp": 147,
            "p_end_crew": 3,
            "p_end_crew_hp": 147,
        },
    ]
    bout_o2 = [
        {"end_ship_o2": 100, "end_o2_down": False},
        {"end_ship_o2": 100, "end_o2_down": False},
    ]
    segs = [seg(25, 25, sector=1, end_kind="next_bout"), seg(28, 28, sector=2, end_kind="victory")]
    snaps = [snap(30, 30, 8, 8, 3, 147, 30, 8, 3, 147) for _ in range(24)]
    snaps[1] = snap(30, 30, 8, 8, 3, 147, 30, 4, 3, 147)
    for idx in range(2, 24):
        snaps[idx] = snap(30, 30, 4, 8, 3, 147, 30, 4, 3, 147)
    snaps.append(snap(30, 30, 4, 8, 3, 147, 27, 0, 3, 147))  # step 24
    snaps.extend(
        [
            None,  # step 25 macro
            snap(27, 30, 10, 10, 3, 147, 24, 10, 3, 147),  # step 26
            snap(24, 30, 10, 10, 3, 147, 24, None, 3, 147),  # step 27
            None,  # step 28 macro
        ]
    )
    ef_r = [0.0] * (len(sc) - 1) + [1.0]
    est = [0.1] * len(sc)
    gains_b9, targets_b9 = paced_tactical_chains(
        bouts, bout_o2, segs, ef_r, 2, est, sc, frames, ends_p, acts_all, acc_all, unready_all, snaps
    )
    gains_b8, targets_b8 = tactical_survival_chains(
        bouts, bout_o2, segs, ef_r, 2, est, sc, frames, ends_p, acts_all, acc_all, unready_all, snaps
    )
    # Exact R_bout conservation at start of BOTH bouts!
    assert targets_b9[0] == pytest.approx(1.0 - 0.4 * (3 / 30), abs=1e-12)
    assert targets_b9[26] == pytest.approx(jumped_away_survival_bout_reward(24, 30, 3, 3), abs=1e-12)
    # Bout9 targets are strictly Bellman-consistent with step_r (no exc_list inside targets_b9!),
    # while gains_b9 carries exact advance_short penalty delta vs Bout8!
    for k in range(25):
        want_delta = 0.0 if k in (0, 1) or k >= 19 else -0.01 * min(15, (k + 1) - 2)
        assert targets_b9[k] == pytest.approx(targets_b8[k], abs=1e-12)  # no pause_pen here -> both equal rem!
        assert gains_b9[k] - gains_b8[k] == pytest.approx(want_delta, abs=1e-12)
    # Cap check: k=16 (17th), k=17 (18th), k=18 (19th) all equal -0.15!
    assert [gains_b9[k] - gains_b8[k] for k in (16, 17, 18)] == pytest.approx([-0.15, -0.15, -0.15], abs=1e-12)
    # Macro target uses PACED_TACTICAL_SECTOR_BONUS = 0.20 (vs Bout8 0.10 -> exact +0.10 difference at sector 1)!
    assert targets_b9[25] == pytest.approx(1.0 + 0.20 * (2 - 1), abs=1e-12)
    assert targets_b9[25] - targets_b8[25] == pytest.approx(0.10, abs=1e-12)


def test_paced_tactical_chains_bellman_consistency_and_advance_frame_loophole():
    from learn.fullgame_collect import _bout_excess_penalties, _tactical_bout_step_rewards

    def snap(ph, pm, eh, em, aph, aeh):
        return {
            "p_hull": ph,
            "p_max_hull": pm,
            "e_hull": eh,
            "e_max_hull": em,
            "crew_count": 3,
            "crew_hp": 147,
            "after_p_hull": aph,
            "after_e_hull": aeh,
            "after_crew_count": 3,
            "after_crew_hp": 147,
        }

    def run_bout(acts, ends_p, frames, snaps, *, r_win=1.0):
        n = len(acts)
        bouts = [
            {
                "start": 0,
                "end": n - 1,
                "has_ship": True,
                "fight_number": 1,
                "outcome": "won",
                "survival_reward": r_win,
                "p_start_hull": 30,
                "p_max_hull": 30,
                "e_start_hull": 8,
                "e_max_hull": 8,
                "p_start_crew": 3,
                "p_start_crew_hp": 147,
                "p_end_crew": 3,
                "p_end_crew_hp": 147,
            }
        ]
        bout_o2 = [{"end_ship_o2": 100, "end_o2_down": False}]
        ef_r = [0.0] * n
        sc = [True] * n
        acc = [True] * n
        unready = [False] * n
        step_r = _tactical_bout_step_rewards(bouts[0], r_win, snaps)
        rem = [0.0] * n
        cur = 0.0
        for k in range(n - 1, -1, -1):
            cur += step_r[k]
            rem[k] = cur
        exc_b9 = _bout_excess_penalties(0, n - 1, ends_p, acts, penalize_short_advance=True)
        exc_b8 = _bout_excess_penalties(0, n - 1, ends_p, acts, penalize_short_advance=False)
        # First pass with zero estimates -> targets_b9; second pass with perfect critic estimates = targets_b9!
        _, targets_b9 = paced_tactical_chains(
            bouts, bout_o2, [], ef_r, 1, [0.0] * n, sc, frames, ends_p, acts, acc, unready, snaps
        )
        gains_perf, targets_perf = paced_tactical_chains(
            bouts, bout_o2, [], ef_r, 1, targets_b9, sc, frames, ends_p, acts, acc, unready, snaps
        )
        gains_b8, targets_b8 = tactical_survival_chains(
            bouts, bout_o2, [], ef_r, 1, [0.0] * n, sc, frames, ends_p, acts, acc, unready, snaps
        )
        assert targets_b9 == pytest.approx(rem, abs=1e-12)
        assert targets_perf == pytest.approx(rem, abs=1e-12)
        assert gains_perf == pytest.approx(exc_b9, abs=1e-12)
        # Bout8 remains bit-identical: targets_b8 == rem + exc_b8!
        assert targets_b8 == pytest.approx([r + e for r, e in zip(rem, exc_b8, strict=True)], abs=1e-12)
        return gains_perf, targets_b9, gains_b8, targets_b8, exc_b9

    # 1. 20-step pure advance_short win: perfect critic gives exact zero-cancellation exc_list!
    snaps_20 = [snap(30, 30, 8, 8, 30, 8) for _ in range(19)] + [snap(30, 30, 8, 8, 30, 0)]
    g20, _, _, _, exc20 = run_bout(["advance_short"] * 20, [True] * 20, [15] * 20, snaps_20)
    assert exc20 == pytest.approx(
        [0.0, 0.0, *(-0.01 * min(15, k - 1) for k in range(2, 20))],
        abs=1e-12,
    )
    assert g20[-3:] == pytest.approx([-0.15, -0.15, -0.15], abs=1e-12)

    # 2. Mixed 30-step bout (aim, 15x advance_short, aim, 13x advance_short):
    #    perfect critic gives exact 0.0 on BOTH aims, strictly beating all spam (-0.01..-0.13), zero inversion!
    acts_30 = ["aim"] + ["advance_short"] * 15 + ["aim"] + ["advance_short"] * 13
    ends_30 = [a != "aim" for a in acts_30]
    frames_30 = [0 if a == "aim" else 15 for a in acts_30]
    snaps_30 = [snap(30, 30, 8, 8, 30, 8) for _ in range(10)]
    snaps_30.append(snap(30, 30, 8, 8, 30, 4))
    snaps_30.extend(snap(30, 30, 4, 8, 30, 4) for _ in range(18))
    snaps_30.append(snap(30, 30, 4, 8, 30, 0))
    g30, _, _, _, _ = run_bout(acts_30, ends_30, frames_30, snaps_30)
    assert g30[0] == pytest.approx(0.0, abs=1e-12)
    assert g30[16] == pytest.approx(0.0, abs=1e-12)
    for k in range(3, 16):
        assert g30[0] > g30[k] and g30[16] > g30[k]
    for k in range(19, 30):
        assert g30[0] > g30[k] and g30[16] > g30[k]

    # 3. Finding 4b regression: advance_short, advance_short, advance_frame does NOT reset as_streak!
    acts_alt = ["advance_short", "advance_short", "advance_frame", "advance_short", "advance_short", "advance_frame"]
    ends_alt = [a == "advance_short" for a in acts_alt]
    frames_alt = [15 if a == "advance_short" else 1 for a in acts_alt]
    snaps_6 = [snap(30, 30, 8, 8, 30, 8) for _ in range(5)] + [snap(30, 30, 8, 8, 30, 0)]
    g_alt, _, _, _, _ = run_bout(acts_alt, ends_alt, frames_alt, snaps_6)
    assert g_alt == pytest.approx([0.0, 0.0, -0.01, -0.02, -0.03, -0.04], abs=1e-12)

    # 4. Pure advance_frame spam (ends_pause=False): non-double-counted min(pause_pen, short_pen) bounded in [-0.30, 0]!
    #    Bout8 keeps targets_b8 == rem + pause_pen while Bout9 keeps targets_b9 == rem!
    g_af, t_af_b9, _, t_af_b8, _ = run_bout(["advance_frame"] * 6, [False] * 6, [1] * 6, snaps_6)
    assert g_af == pytest.approx([0.0, 0.0, -0.01, -0.02, -0.04, -0.06], abs=1e-12)
    assert t_af_b9[3] - t_af_b8[3] == pytest.approx(0.02, abs=1e-12)
    assert t_af_b9[4] - t_af_b8[4] == pytest.approx(0.04, abs=1e-12)
    assert t_af_b9[5] - t_af_b8[5] == pytest.approx(0.06, abs=1e-12)


def test_paced_tactical_collector_batch_oracle(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261501)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = fullgame_runner._settings_for(1e-4, {"paced_tactical_settlement": True})

    class RoutingBout9Net(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("buy")).any():
                    want = "buy"
                elif (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif (offered_acts == self.schema.act("jump")).any():
                    want = "jump"
                elif in_combat and rooms == 2:
                    want = "advance_short"
                elif in_combat:
                    want = "advance_event"
                elif rooms == 2 and (offered_acts == self.schema.act("advance_short")).any() and self._post_combat:
                    want = "advance_short"
                else:
                    want = "open_map"
                if in_combat and rooms == 2:
                    self._post_combat = True
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingBout9Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net._post_combat = False
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    net.add_fleet_safe_routing()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:tactical_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    try:
        collect_update(
            net,
            episodes,
            torch.Generator().manual_seed(31),
            decisions=4,
            episode_limit=2,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
            update=lambda b: captured.setdefault(
                "ppo_metrics",
                check2.update_paired(
                    net,
                    ppo.make_optimizers(net, settings),
                    b,
                    settings,
                    torch.Generator(),
                    grader_only=False,
                ),
            ),
            paced_tactical_settlement=True,
        )
    finally:
        monkeypatch.setattr(Collector, "batch", orig_batch)

    traces, batch = captured["traces"], captured["batch"]
    assert "clip_macro_grader_steps" in captured["ppo_metrics"]
    for seed in (1, 2):
        tr = traces[seed]
        ef_rc_seq = [
            e + 3 * f + rc + cc
            for e, f, rc, cc in zip(tr.equipment, tr.fuel, tr.repair_credit, tr.crew_credit, strict=True)
        ]
        term_ef = tr.terminal_equipment + 3 * tr.terminal_fuel
        ef_rc_r = equip_fuel_repair_step_rewards(
            ef_rc_seq,
            terminal_ef_rc=term_ef + tr.terminal_repair_credit + tr.terminal_crew_credit,
            terminal_ef=term_ef,
            outcome=tr.outcome,
            scale=250,
        )
        _, t_ep = paced_tactical_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_rc_r,
            tr.max_sector,
            tr.b,
            tr.state_combat,
            tr.frames,
            tr.ends_pause,
            tr.act_names,
            tr.accepted,
            tr.unready_flags,
            tr.combat_snapshots,
        )
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)


def test_bout9_full_package_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2029)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = fullgame_runner._settings_for(1e-4, {"paced_tactical_settlement": True})
    assert (
        settings.rate,
        settings.gamma,
        settings.lam,
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.separate_va_clip,
        settings.decouple_clip,
        settings.entropy_pk_detached,
        settings.micro_chunk,
        settings.grader_rate,
        settings.macro_grader_rate,
    ) == (1e-4, 1.0, 0.95, 0.005, 1, 3, True, True, True, 64, 1.5e-4, 5e-5)

    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout9.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "tactical_routing": True,
        "fleet_safe_routing": True,
        "paced_tactical_settlement": True,
    }

    # Prerequisite & mutual exclusivity rejections before launch.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"combat_readiness": False},
        {"tactical_routing": False},
        {"directional_airlocks": False},
        {"fleet_safe_routing": 1},
        {"paced_tactical_settlement": 1},
        {"tactical_survival_settlement": True},
        {"macro_paced_survival_settlement": True},
        {"macro_prog_survival_settlement": True},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Missing --tactical-routing on bare weights refused cleanly.
    with pytest.raises(ValueError, match="fleet safe routing requires tactical routing"):
        no_tr = tmp_path / "b9_no_tr"
        no_tr.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"tactical_routing": None})),
            tmp_path / "no_tr_runs",
            no_tr,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort Bout9 run (3 warmup + 4th joint PPO update) with v15 + paced_tactical_settlement!
    direct_runs, direct_state = tmp_path / "direct_b9_runs", tmp_path / "direct_b9_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.FLEET_SAFE_ROUTING_VERSION == 15
    assert direct_ckpt["model"]["fleet_safe_routing"] is True and direct_ckpt["model"]["tactical_routing"] is True
    assert direct_ckpt["config"]["fleet_safe_routing"] is True
    assert direct_ckpt["config"]["paced_tactical_settlement"] is True
    assert direct_ckpt["config"]["settings"]["decouple_clip"] is True
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 1.5e-4
    assert direct_ckpt["config"]["settings"]["macro_grader_rate"] == 5e-5
    assert len(direct_ckpt["grader"]["param_groups"]) == 2
    assert [g["lr"] for g in direct_ckpt["grader"]["param_groups"]] == [1.5e-4, 5e-5]

    # Staged resume across warmup boundaries (1 -> 3 -> 4) omitting flags matches direct run BIT-FOR-BIT!
    res_runs, res_state = tmp_path / "res_b9_runs", tmp_path / "res_b9_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "tactical_routing": None,
        "fleet_safe_routing": None,
        "paced_tactical_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval v15 checkpoint omitting arch/settlement flags succeeds!
    ev_dir = tmp_path / "eval_b9"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b9",
                    "episodes": 1,
                    "question": "eval bout9",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "bounded_safety": None,
                    "combat_readiness": None,
                    "tactical_routing": None,
                    "fleet_safe_routing": None,
                    "paced_tactical_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "paced_tactical_settlement" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["fleet_safe_routing"] is True

    # Resume mismatch rejections & initial.pt tampering check!
    for bad_res in (
        {"fleet_safe_routing": False},
        {"paced_tactical_settlement": False},
        {"paced_tactical_settlement": None, "tactical_survival_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable fleet safe routing"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_name in ("fleet_safe_routing", "paced_tactical_settlement"):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_name]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {field_name.replace('_', ' ')}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]fleet-safe-routing and --[no-]paced-tactical-settlement + eval refusal!
    parsed = {}

    def capture_budget(ns):
        parsed["fsr"] = ns.fleet_safe_routing
        parsed["pts"] = ns.paced_tactical_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (
            ([], (None, None)),
            (["--fleet-safe-routing", "--paced-tactical-settlement"], (True, True)),
            (["--no-fleet-safe-routing", "--no-paced-tactical-settlement"], (False, False)),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b9-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert (parsed["fsr"], parsed["pts"]) == exp
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "eval",
                "--name",
                "b9-ev-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--question",
                "q",
                "--checkpoint",
                str(direct_state / "checkpoint.pt"),
                "--paced-tactical-settlement",
            ]
        )


def test_fullgame_value_remains_stdlib_only():
    import ast
    import sys

    src = (Path(__file__).resolve().parents[1] / "learn" / "fullgame_value.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names
    assert not (imported & {"numpy", "torch", "scipy", "sklearn"})


def test_voyage_missile_and_shield_bubble_credits_spin_guard_o2_credit_and_macro_seg_weights():
    from learn.fullgame_collect import _bout_excess_penalties, _tactical_bout_step_rewards

    # 1. Voyage missile_credit & irreversible shield_bubble_credit!
    prices, obs = kestrel()
    prices["system"]["shields"].update({"3": 20, "4": 30, "5": 40, "6": 60, "7": 80, "8": 100})
    voy = Voyage(prices)
    voy.observe(obs)
    assert voy.missile_credit == 0 and voy.shield_bubble_credit == 0
    assert MISSILE_CREDIT_CAP == 6 and SHIELD_BUBBLE_CREDIT_STEP == 20
    # Earn 100 scrap and open shop with missiles.
    obs["player"]["scrap"] += 100
    obs["shop"] = {
        "open": True,
        "tab": "buy",
        "page": 0,
        "pages": 1,
        "sell": [],
        "items": [{"id": 7, "kind": "missiles", "price": 6, "left": 5, "available": True}],
    }
    voy.observe(obs)
    ef_before = voy.previous_equipment + 3 * voy.previous_fuel + voy.missile_credit + voy.shield_bubble_credit
    # Buy 1 missile for 6 scrap -> missile_credit += 6, net Δef_rc == 0!
    voy.choosing(obs, {"type": "buy", "item": 7})
    obs["player"]["scrap"] -= 6
    obs["player"]["missiles"] += 1
    voy.observe(obs, accepted=True)
    assert voy.missile_credit == 6
    ef_after = voy.previous_equipment + 3 * voy.previous_fuel + voy.missile_credit + voy.shield_bubble_credit
    assert ef_after == ef_before
    # Sale missile (4 scrap for 1 missile) -> capped at spent_scrap (4), no arbitrage!
    voy.choosing(obs, {"type": "buy", "item": 7})
    obs["player"]["scrap"] -= 4
    obs["player"]["missiles"] += 1
    voy.observe(obs, accepted=True)
    assert voy.missile_credit == 10
    # Refused buy, firing missiles, free event missiles -> strictly monotonic!
    voy.choosing(obs, {"type": "buy", "item": 7})
    voy.observe(obs, accepted=False)
    assert voy.missile_credit == 10
    obs["player"]["missiles"] -= 2
    voy.observe(obs)
    assert voy.missile_credit == 10
    obs["player"]["missiles"] += 3
    voy.observe(obs)
    assert voy.missile_credit == 10
    # Shield bubble credit: cap 2->0, 3->0, 4->20, 5->20, 6->40, 8->60; irreversible!
    sh = next(s for s in obs["player"]["systems"] if s["name"] == "shields")
    for cap, want in ((3, 0), (4, 20), (5, 20), (6, 40), (8, 60), (4, 60)):
        sh["capacity"] = cap
        voy.observe(obs)
        assert voy.shield_bubble_credit == want

    # 2. store_open spin guard: SURVIVAL_ECONOMY_PROGRESS_ACTS removes store_open while keeping buy/sell/upgrade/etc.!
    assert "store_open" not in SURVIVAL_ECONOMY_PROGRESS_ACTS
    assert {"buy", "sell", "upgrade", "upgrade_reactor", "choose", "jump", "next_sector", "open_sector_map"} <= (
        SURVIVAL_ECONOMY_PROGRESS_ACTS
    )
    churn_acts = ["store_open", "close"] * 15  # 30 steps of store_open <-> close churn
    seg_30 = [
        {
            "start": 0,
            "end": 29,
            "sector": 1,
            "end_kind": "timeout",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": -1.0,
        }
    ]
    pen_b9 = paced_tactical_beacon_spin_penalties(seg_30, [False] * 30, churn_acts, [True] * 30, [False] * 30)
    pen_b10 = survival_economy_beacon_spin_penalties(seg_30, [False] * 30, churn_acts, [True] * 30, [False] * 30)
    # In Bout9, store_open was exempt so only 15 close steps counted (<= 20 threshold -> 0.0 penalty)!
    assert all(p == 0.0 for p in pen_b9)
    # In Bout10, all 30 steps count -> steps 20..29 penalized!
    assert all(p == 0.0 for p in pen_b10[:20])
    assert all(p < 0.0 for p in pen_b10[20:])
    assert pen_b10[20] == pytest.approx(-10 * MACRO_SPIN_STEP_PENALTY, abs=1e-12)
    assert pen_b10[29] == pytest.approx(-MACRO_SPIN_STEP_PENALTY, abs=1e-12)

    # 3. survival_economy_chains: pure unshifted within-bout step rewards (O2_STEP_WEIGHT == 0.0),
    #    exact conservation, Bellman consistency, preserved full o2_down value gap, & Bout9 bit-identity!
    assert O2_STEP_WEIGHT == 0.0

    def snap_o2(ph, pm, eh, em, aph, aeh, o2_before, o2_after):
        return {
            "p_hull": ph,
            "p_max_hull": pm,
            "e_hull": eh,
            "e_max_hull": em,
            "crew_count": 3,
            "crew_hp": 147,
            "after_p_hull": aph,
            "after_e_hull": aeh,
            "after_crew_count": 3,
            "after_crew_hp": 147,
            "o2_down": o2_before,
            "after_o2_down": o2_after,
        }

    # 5-step combat bout where O2 breaks and is later repaired:
    #   step 0: O2 breaks (False -> True) => unshifted step_r == 0.0 (zero O2_STEP_WEIGHT distortion!)
    #   step 1: O2 stays down (True -> True) => 0.0
    #   step 2: O2 repaired (True -> False) => 0.0
    #   step 3: enemy damaged (8 -> 4) => +0.25
    #   step 4 (end): enemy destroyed (4 -> 0), after_o2_down=None => exact conservation!
    snaps = [
        snap_o2(30, 30, 8, 8, 30, 8, False, True),
        snap_o2(30, 30, 8, 8, 30, 8, True, True),
        snap_o2(30, 30, 8, 8, 30, 8, True, False),
        snap_o2(30, 30, 8, 8, 30, 4, False, False),
        snap_o2(30, 30, 4, 8, 30, 0, False, None),
    ]
    bout = {
        "start": 0,
        "end": 4,
        "has_ship": True,
        "fight_number": 1,
        "outcome": "won",
        "survival_reward": 1.0,
        "p_start_hull": 30,
        "p_max_hull": 30,
        "e_start_hull": 8,
        "e_max_hull": 8,
        "p_start_crew": 3,
        "p_start_crew_hp": 147,
        "p_end_crew": 3,
        "p_end_crew_hp": 147,
    }
    step_r_b10 = _tactical_bout_step_rewards(bout, 1.0, snaps, o2_step_weight=O2_STEP_WEIGHT)
    step_r_b9 = _tactical_bout_step_rewards(bout, 1.0, snaps, o2_step_weight=0.0)
    assert step_r_b10 == step_r_b9
    assert step_r_b10[0] == 0.0 and step_r_b10[1] == 0.0 and step_r_b10[2] == 0.0
    assert step_r_b10[3] == pytest.approx(0.25, abs=1e-12)
    assert abs(sum(step_r_b10) - 1.0) < 1e-12

    # Unshifted o2_down gap check: O2 breaks at step 0 in a defeat bout (R_bout = -1.0) -> targets at step 1..2
    # stay at full -1.0 (not shrunk toward -0.65 as O2_STEP_WEIGHT=0.35 would do)!
    defeat_snaps = [
        snap_o2(30, 30, 8, 8, 30, 8, False, True),
        snap_o2(30, 30, 8, 8, 30, 8, True, True),
        snap_o2(30, 30, 8, 8, 0, 8, True, None),
    ]
    defeat_bout = dict(bout, start=0, end=2, outcome="defeat", survival_reward=-1.0)
    _, t_def = survival_economy_chains(
        [defeat_bout],
        [{"end_ship_o2": 0, "end_o2_down": True}],
        [],
        [0.0] * 3,
        1,
        [0.0] * 3,
        [True] * 3,
        [15] * 3,
        [True] * 3,
        ["advance_short"] * 3,
        [True] * 3,
        [False] * 3,
        defeat_snaps,
    )
    assert t_def == pytest.approx([-1.0, -1.0, -1.0], abs=1e-12)

    acts = ["advance_short"] * 5
    ends_p = [True] * 5
    frames = [15] * 5
    exc = _bout_excess_penalties(0, 4, ends_p, acts, penalize_short_advance=True)
    _, targets_b10 = survival_economy_chains(
        [bout],
        [{"end_ship_o2": 100, "end_o2_down": False}],
        [],
        [0.0] * 5,
        1,
        [0.0] * 5,
        [True] * 5,
        frames,
        ends_p,
        acts,
        [True] * 5,
        [False] * 5,
        snaps,
    )
    gains_perf, targets_perf = survival_economy_chains(
        [bout],
        [{"end_ship_o2": 100, "end_o2_down": False}],
        [],
        [0.0] * 5,
        1,
        targets_b10,
        [True] * 5,
        frames,
        ends_p,
        acts,
        [True] * 5,
        [False] * 5,
        snaps,
    )
    rem = [sum(step_r_b10[k:]) for k in range(5)]
    assert targets_b10 == pytest.approx(rem, abs=1e-12)
    assert targets_perf == pytest.approx(rem, abs=1e-12)
    assert gains_perf == pytest.approx(exc, abs=1e-12)
    # Bout9 paced_tactical_chains with 12-key vs 10-key snapshots is bit-identical!
    snaps_10 = [{k: v for k, v in s.items() if k not in ("o2_down", "after_o2_down")} for s in snaps]
    g9_12, t9_12 = paced_tactical_chains(
        [bout],
        [{"end_ship_o2": 100, "end_o2_down": False}],
        [],
        [0.0] * 5,
        1,
        [0.1] * 5,
        [True] * 5,
        frames,
        ends_p,
        acts,
        [True] * 5,
        [False] * 5,
        snaps,
    )
    g9_10, t9_10 = paced_tactical_chains(
        [bout],
        [{"end_ship_o2": 100, "end_o2_down": False}],
        [],
        [0.0] * 5,
        1,
        [0.1] * 5,
        [True] * 5,
        frames,
        ends_p,
        acts,
        [True] * 5,
        [False] * 5,
        snaps_10,
    )
    assert g9_12 == g9_10 and t9_12 == t9_10

    # 4. macro_seg_inv_weights: combat keeps PauseInv_zero; macro L<=8 gets 1.0; macro L=120 compresses 120 -> 8.0!
    assert MACRO_CRITIC_SEG_CAP == 8.0
    # 4 combat steps (0,0,15,0) + 5-step macro seg + 120-step timeout macro seg
    w_frames = [0, 0, 15, 0] + [0] * 5 + [0] * 120
    w_sc = [True] * 4 + [False] * 125
    w_segs = [
        {
            "start": 4,
            "end": 8,
            "sector": 1,
            "end_kind": "next_sector",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": 0.0,
        },
        {
            "start": 9,
            "end": 128,
            "sector": 2,
            "end_kind": "timeout",
            "start_crew": 3,
            "start_crew_hp": 147,
            "start_crew_max_hp": 147,
            "end_crew": 3,
            "end_crew_hp": 147,
            "survival_reward": -1.0,
        },
    ]
    w_out = macro_seg_inv_weights(w_frames, w_sc, w_segs)
    assert w_out[:4] == pytest.approx([0.5, 0.5, 1.0, 1.0], abs=1e-12)
    assert w_out[4:9] == pytest.approx([1.0] * 5, abs=1e-12)
    assert w_out[9:] == pytest.approx([8.0 / 120.0] * 120, abs=1e-12)
    assert sum(w_out[9:]) == pytest.approx(8.0, abs=1e-12)


class SurvivalEconomyCohortGame(VoyageGame):
    """Two-seed synthetic game exercising missile_credit, shield_bubble_credit, O2 break/repair, and long macro seg."""

    def reset(self, seed):
        super().reset(seed)
        p = self.raw["player"]
        for sec in self.raw["map"]["sectors"]:
            sec["type"] = "Mint"
        p["systems"][0]["name"] = "shields"
        o2 = copy.deepcopy(p["systems"][0])
        o2.update(
            id=2, name="oxygen", room=1, power=1, capacity=1, effective_power=1, max_power=1, health=1, max_health=1
        )
        p["systems"].append(o2)
        p["oxygen"] = 100
        if seed == 2:
            p["rooms"].append(dict(p["rooms"][0], id=10))
        return self.current()

    def do(self, action, _shown, _readings):
        from tests.test_visible import no_store, store_box

        self.n += 1
        p = self.raw["player"]
        sh = next(s for s in p["systems"] if s["name"] == "shields")
        o2 = next(s for s in p["systems"] if s["name"] == "oxygen")
        if self.seed == 1:
            if self.n == 1:
                assert action["type"] == "open_map"
                p["scrap"] += 120
                self.raw["shop"] = {
                    "here": True,
                    "button": {"active": True},
                    "tab": 0,
                    "page": 1,
                    "pages": 1,
                    "boxes": [store_box(12, "missiles", None, 6, 3)],
                }
                self.raw["windows"] = ["store"]
                self.raw["input"].update(keys="store", clicks="store", rclicks="store")
            elif self.n == 2:
                assert action["type"] == "buy" and action["item"] == 12
                p["scrap"] -= 6
                p["missiles"] += 1
                self.raw["shop"] = no_store()
                self.raw["windows"] = []
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["upgrade_button"]["active"] = True
                sh["upgrade_cost"] = 20
            elif self.n == 3:
                assert action["type"] == "upgrade" and action["system"] == 0
                p["scrap"] -= 20
                sh["capacity"] = 3
                sh["health"] = 3
                sh["max_health"] = 3
                sh["max_power"] = 3
                sh["upgrade_cost"] = 30
            elif self.n == 4:
                assert action["type"] == "upgrade" and action["system"] == 0
                p["scrap"] -= 30
                sh["capacity"] = 4
                sh["health"] = 4
                sh["max_health"] = 4
                sh["max_power"] = 4
                sh.pop("upgrade_cost", None)
                self.raw["upgrade_button"]["active"] = False
                on_map(self.raw, choosing=True, next_sector=True)
            elif self.n == 5:
                assert action["type"] == "next_sector"
                self.raw["input"].update(keys="ship", clicks="ship", rclicks="ship")
                self.raw["map"].update(open=False, choosing_sector=False, sector=1)
                self.raw["enemy"] = state(3)["enemy"]
            elif self.n == 6:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                o2["health"] = 0  # O2 breaks during combat!
            elif self.n == 7:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                o2["health"] = 1  # O2 repaired during combat!
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
            else:
                assert action["type"] == "advance_short"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["hull"] = 0
                p["destroyed"] = True
                self.raw.update(gameover=True, victory=False)
        else:
            # Seed 2: 10-step macro segment (> 8 cap -> weight 8.0 / 10 = 0.8) then 1-step win!
            if self.n <= 9:
                assert action["type"] == "advance_short"
                self.frames += 15
                self.raw["sim_time"] += 0.25
            elif self.n == 10:
                assert action["type"] == "advance_short"
                self.frames += 15
                self.raw["sim_time"] += 0.25
                self.raw["enemy"] = state(3)["enemy"]
            else:
                assert action["type"] == "advance_event"
                self.frames += 30
                self.raw["sim_time"] += 0.5
                p["scrap"] += 40
                self.raw["enemy"]["hull"] = 0
                self.raw["enemy"]["destroyed"] = True
                self.raw.update(gameover=True, victory=True)


def survival_economy_cohort_factory(spec):
    return _worker.real_backend(spec, SurvivalEconomyCohortGame())


def test_survival_economy_collector_bridge_credits_o2_snapshots_and_batch(monkeypatch):
    ppo.pin()
    torch.manual_seed(20261601)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True, shields=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = fullgame_runner._settings_for(1e-4, {"survival_economy_settlement": True})

    class RoutingBout10Net(model.Net):
        def forward(self, seen, hidden=None):
            scores, a, b = super().forward(seen, hidden)
            boost = torch.zeros_like(scores)
            for i in range(len(scores)):
                offered_acts = seen.acts[i][seen.offered[i]]
                in_combat = bool(self.state_combat_mask(seen.take([i]))[0].item())
                rooms = int((seen.kinds[i] == self.schema.kind("player_room")).sum().item())
                if (offered_acts == self.schema.act("buy")).any():
                    want = "buy"
                elif (offered_acts == self.schema.act("upgrade")).any():
                    want = "upgrade"
                elif (offered_acts == self.schema.act("next_sector")).any():
                    want = "next_sector"
                elif in_combat and rooms == 2:
                    want = "advance_short"
                elif in_combat:
                    want = "advance_event"
                elif rooms == 3 or self._seed1_post_combat:
                    want = "advance_short"
                else:
                    want = "open_map"
                if in_combat and rooms == 2:
                    self._seed1_post_combat = True
                slot = (seen.offered[i] & (seen.acts[i] == self.schema.act(want))).nonzero()[0, 0]
                boost[i, slot] = 100.0
            adjusted = (scores + boost).masked_fill(~seen.offered, float("-inf"))
            adjusted = adjusted - adjusted.logsumexp(dim=-1, keepdim=True)
            return adjusted, a, b

    net = RoutingBout10Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    net._seed1_post_combat = False
    for fn in (
        net.add_room_links,
        net.add_route_distance,
        net.add_repair_crew,
        net.add_center_rooms,
        net.add_oxygen_response,
        net.add_split_critic,
        net.add_crew_survival,
        net.add_atmosphere_safety,
    ):
        fn()
    net.add_bounded_safety(priors=bundle)
    net.add_combat_readiness()
    net.add_tactical_routing()
    net.add_fleet_safe_routing()
    net.add_survival_economy()

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    episodes = [
        bridge.BridgeEpisode(
            FullGameSpec(seed, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:survival_economy_cohort_factory",
            directional_airlocks=True,
        )
        for seed in (1, 2)
    ]
    captured = {}
    orig_batch = Collector.batch

    def spy_batch(collector, **kwargs):
        captured["traces"] = copy.deepcopy(collector.traces)
        res = orig_batch(collector, **kwargs)
        captured["batch"] = res
        return res

    monkeypatch.setattr(Collector, "batch", spy_batch)
    try:
        collect_update(
            net,
            episodes,
            torch.Generator().manual_seed(31),
            decisions=4,
            episode_limit=2,
            timers=dict.fromkeys(STAGES, 0.0),
            on_wave=lambda *_: None,
            update=lambda b: captured.setdefault(
                "ppo_metrics",
                check2.update_paired(
                    net, ppo.make_optimizers(net, settings), b, settings, torch.Generator(), grader_only=False
                ),
            ),
            survival_economy_settlement=True,
        )
    finally:
        monkeypatch.setattr(Collector, "batch", orig_batch)

    traces, batch = captured["traces"], captured["batch"]
    tr1, tr2 = traces[1], traces[2]
    # Seed 1: missile_credit=6 at step 2; shield_bubble_credit stays 0 at cap=3 (step 3), hits 20 at cap=4 (step 4)!
    assert tr1.missile_credit == [0, 0, 6, 6, 6, 6, 6, 6] and tr1.terminal_missile_credit == 6
    assert tr1.shield_bubble_credit == [0, 0, 0, 0, 20, 20, 20, 20] and tr1.terminal_shield_bubble_credit == 20
    # Seed 1 combat bout steps 5..6: step 5 breaks O2 (False->True), step 6 repairs O2 (True->False)!
    assert (tr1.combat_snapshots[5]["o2_down"], tr1.combat_snapshots[5]["after_o2_down"]) == (False, True)
    assert (tr1.combat_snapshots[6]["o2_down"], tr1.combat_snapshots[6]["after_o2_down"]) == (True, False)
    assert tr1.combat_snapshots[-1]["after_o2_down"] is None

    # Exact oracle verification of target_a, target_b, and macro_seg_inv_weights compression through batch!
    n_combat = sum(sum(tr.state_combat) for tr in (tr1, tr2))
    n_macro = sum(sum(not c for c in tr.state_combat) for tr in (tr1, tr2))
    macro_w = min(1.0, n_combat / max(1, n_macro))
    assert batch.diagnostics["macro_state_weight"] == pytest.approx(macro_w, abs=1e-6)
    # Seed 2's 10-step macro segment gets compressed to 0.8 * macro_w per step (NOT overwritten by 1.0 * macro_w)!
    assert batch.critic_weights[tr2.rows[:10]].tolist() == pytest.approx([0.8 * macro_w] * 10, abs=1e-6)
    # Seed 1's 5-step macro segment (L=5 <= 8) gets 1.0 * macro_w per step!
    assert batch.critic_weights[tr1.rows[:5]].tolist() == pytest.approx([1.0 * macro_w] * 5, abs=1e-6)
    for tr in (tr1, tr2):
        ef_rc_seq = [
            e + 3 * f + rc + cc + mc + sbc
            for e, f, rc, cc, mc, sbc in zip(
                tr.equipment,
                tr.fuel,
                tr.repair_credit,
                tr.crew_credit,
                tr.missile_credit,
                tr.shield_bubble_credit,
                strict=True,
            )
        ]
        term_ef = tr.terminal_equipment + 3 * tr.terminal_fuel
        ef_rc_r = equip_fuel_repair_step_rewards(
            ef_rc_seq,
            terminal_ef_rc=term_ef
            + tr.terminal_repair_credit
            + tr.terminal_crew_credit
            + tr.terminal_missile_credit
            + tr.terminal_shield_bubble_credit,
            terminal_ef=term_ef,
            outcome=tr.outcome,
            scale=250,
        )
        _, t_ep = survival_economy_chains(
            tr.survival_bouts,
            tr.survival_bout_o2,
            tr.macro_segments,
            ef_rc_r,
            tr.max_sector,
            tr.b,
            tr.state_combat,
            tr.frames,
            tr.ends_pause,
            tr.act_names,
            tr.accepted,
            tr.unready_flags,
            tr.combat_snapshots,
        )
        assert batch.target_b[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)
        assert batch.target_a[tr.rows].tolist() == pytest.approx(t_ep, abs=1e-6)

    # Bridge rejects forged missile_credit and shield_bubble_credit!
    for bad_key in ("missile_credit", "shield_bubble_credit"):
        with bridge.BridgeEpisode(
            FullGameSpec(1, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:survival_economy_cohort_factory",
            directional_airlocks=True,
        ) as ep:
            real_read = ep._readline

            def hijack(_real=real_read, _key=bad_key):
                msg = _real()
                if msg["type"] == "step":
                    msg["info"][_key] += 5
                return msg

            ep._readline = hijack
            ep.send_reset()
            with pytest.raises(bridge.BridgeFault, match="worker ship value differs from visible episode history"):
                ep.recv_reset()


def test_bout10_full_package_runner_warmup_resume_eval_and_cli(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2030)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    settings = fullgame_runner._settings_for(1e-4, {"survival_economy_settlement": True})
    assert (
        settings.rate,
        settings.gamma,
        settings.lam,
        settings.entropy_weight,
        settings.grader_epochs,
        settings.critic_warmup_updates,
        settings.separate_va_clip,
        settings.decouple_clip,
        settings.entropy_pk_detached,
        settings.micro_chunk,
        settings.grader_rate,
        settings.macro_grader_rate,
    ) == (1e-4, 1.0, 0.95, 0.005, 1, 3, True, True, True, 64, 1.5e-4, 1e-4)

    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_bout10.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "tactical_routing": True,
        "fleet_safe_routing": True,
        "survival_economy": True,
        "survival_economy_settlement": True,
    }

    # All 12 prior baselines/settlements mutual exclusivity + prereq rejections!
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"combat_readiness": False},
        {"tactical_routing": False},
        {"fleet_safe_routing": False},
        {"survival_economy": False},
        {"directional_airlocks": False},
        {"survival_economy": 1},
        {"survival_economy_settlement": 1},
        {"paced_tactical_settlement": True},
        {"tactical_survival_settlement": True},
        {"macro_paced_survival_settlement": True},
        {"macro_prog_survival_settlement": True},
        {"critic_paced_survival_settlement": True},
        {"paced_survival_settlement": True},
        {"survival_settlement": True},
        {"bout_settlement": True},
        {"clear_settlement": True},
        {"zero_actor_baseline": True},
        {"actor_baseline_scrap": 195},
        {"elapsed_actor": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    # Missing --fleet-safe-routing or missing --survival-economy on bare weights refused cleanly.
    with pytest.raises(ValueError, match="survival economy requires fleet safe routing"):
        no_fsr = tmp_path / "b10_no_fsr"
        no_fsr.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"fleet_safe_routing": None})),
            tmp_path / "no_fsr_runs",
            no_fsr,
            "clean",
            bundle,
            bridge.local_command(),
        )
    with pytest.raises(ValueError, match="--survival-economy-settlement requires --survival-economy"):
        no_se = tmp_path / "b10_no_se"
        no_se.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"survival_economy": None})),
            tmp_path / "no_se_runs",
            no_se,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Uninterrupted 4-cohort Bout10 run (3 warmup + 4th joint PPO update) with v16 + survival_economy_settlement!
    direct_runs, direct_state = tmp_path / "direct_b10_runs", tmp_path / "direct_b10_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.SURVIVAL_ECONOMY_VERSION == 16
    assert direct_ckpt["model"]["survival_economy"] is True and direct_ckpt["model"]["fleet_safe_routing"] is True
    assert direct_ckpt["config"]["survival_economy"] is True
    assert direct_ckpt["config"]["survival_economy_settlement"] is True
    assert direct_ckpt["config"]["settings"]["decouple_clip"] is True
    assert direct_ckpt["config"]["settings"]["grader_rate"] == 1.5e-4
    assert direct_ckpt["config"]["settings"]["macro_grader_rate"] == 1e-4
    assert len(direct_ckpt["grader"]["param_groups"]) == 2
    assert [g["lr"] for g in direct_ckpt["grader"]["param_groups"]] == [1.5e-4, 1e-4]

    # Staged resume across warmup boundaries (1 -> 3 -> 4) omitting flags matches direct run BIT-FOR-BIT!
    res_runs, res_state = tmp_path / "res_b10_runs", tmp_path / "res_b10_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "tactical_routing": None,
        "fleet_safe_routing": None,
        "survival_economy": None,
        "survival_economy_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 3})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval v16 checkpoint omitting arch/settlement flags succeeds!
    ev_dir = tmp_path / "eval_b10"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b10",
                    "episodes": 1,
                    "question": "eval bout10",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "bounded_safety": None,
                    "combat_readiness": None,
                    "tactical_routing": None,
                    "fleet_safe_routing": None,
                    "survival_economy": None,
                    "survival_economy_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "survival_economy_settlement" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["survival_economy"] is True

    # Resume mismatch rejections & initial.pt tampering check!
    for bad_res in (
        {"survival_economy": False},
        {"survival_economy_settlement": False},
        {"survival_economy_settlement": None, "paced_tactical_settlement": True},
    ):
        with pytest.raises(ValueError, match=r"resume conditions changed|cannot disable survival economy"):
            fullgame_runner._launch(
                SimpleNamespace(**(omitted_resume | {"episodes": 5} | bad_res)),
                res_runs,
                res_state,
                "clean",
                bundle,
                bridge.local_command(),
            )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for field_name in ("survival_economy", "survival_economy_settlement"):
        try:
            t_init = torch.load(init_p, weights_only=True)
            del t_init["config"][field_name]
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=f"resume conditions changed: {field_name.replace('_', ' ')}"):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]survival-economy and --[no-]survival-economy-settlement + eval refusal!
    parsed = {}

    def capture_budget(ns):
        parsed["se"] = ns.survival_economy
        parsed["ses"] = ns.survival_economy_settlement
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (
            ([], (None, None)),
            (["--survival-economy", "--survival-economy-settlement"], (True, True)),
            (["--no-survival-economy", "--no-survival-economy-settlement"], (False, False)),
        ):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b10-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert (parsed["se"], parsed["ses"]) == exp
    with pytest.raises(SystemExit):
        fullgame_runner.main(
            [
                "eval",
                "--name",
                "b10-ev-bad",
                "--first",
                "1",
                "--episodes",
                "1",
                "--dry-run",
                "--question",
                "q",
                "--checkpoint",
                str(direct_state / "checkpoint.pt"),
                "--survival-economy-settlement",
            ]
        )


def test_validate_terminal_hulls_destroyed_enemy_zero_max_hull():
    def check(
        enemy,
        e_hull,
        *,
        open_bout=None,
        action_type="advance_event",
        reason="defeat",
        accepted=True,
        sim_frames=10,
        p_hull=30,
    ):
        ep = bridge.BridgeEpisode.__new__(bridge.BridgeEpisode)
        ep._obs = {"player": {"hull": 30, "max_hull": 30}, "enemy": enemy}
        ep._voyage = SimpleNamespace(previous=985, previous_non_vital=790)
        ep._bouts = SimpleNamespace(open_bout=open_bout)
        ep._last_offer = {"type": action_type}
        return ep._validate_terminal_hulls(
            {"terminal_player_hull": p_hull, "terminal_enemy_hull": e_hull},
            reason,
            accepted,
            sim_frames,
        )

    boarders_bout = {"has_ship": False, "e_max_hull": 1}
    ship_bout = {"has_ship": True, "e_max_hull": 10}

    # 1. Destroyed dummy enemy (max_hull=0) with e_hull=0 passes for both cur=None and boarders-only open bout.
    for cur in (None, boarders_bout):
        assert check({"destroyed": True, "max_hull": 0, "hull": 0}, 0, open_bout=cur) == (30, 0)
        # 2. Already-destroyed real enemy ship (max_hull=10) with e_hull=0 passes.
        assert check({"destroyed": True, "max_hull": 10, "hull": 0}, 0, open_bout=cur) == (30, 0)
        # 3. Destroyed enemy (max_hull=0 or 10) cannot have positive terminal enemy hull.
        for max_hull in (0, 10):
            with pytest.raises(ValueError, match="terminal enemy hull exceeds visible destroyed enemy"):
                check({"destroyed": True, "max_hull": max_hull, "hull": 0}, 1, open_bout=cur)
        # 4. Destroyed enemy still rejects invalid max_hull via natural().
        for bad_max in (-1, None, True, 0.0):
            with pytest.raises(ValueError, match="expected a nonnegative integer"):
                check({"destroyed": True, "max_hull": bad_max, "hull": 0}, 0, open_bout=cur)
        # 5. Live (destroyed=False) enemy with max_hull=0 still fails pos_int().
        with pytest.raises(ValueError, match="expected a positive integer"):
            check({"destroyed": False, "max_hull": 0, "hull": 0}, 0, open_bout=cur)
        # 6. Live enemy exceeding max_hull fails.
        with pytest.raises(ValueError, match="terminal enemy hull exceeds visible enemy max_hull"):
            check({"destroyed": False, "max_hull": 10, "hull": 10}, 11, open_bout=cur)
        # 7. Live enemy within max_hull passes.
        assert check({"destroyed": False, "max_hull": 10, "hull": 10}, 8, open_bout=cur) == (30, 8)
        # 8. Non-bool destroyed flag fails closed (no truthy bypass).
        for bad_destroyed in (1, 0, "yes", None):
            with pytest.raises(ValueError, match="invalid visible enemy destroyed flag"):
                check({"destroyed": bad_destroyed, "max_hull": 0, "hull": 0}, 0, open_bout=cur)

    # 9. Active ship bout branch remains unchanged.
    assert check({"destroyed": False, "max_hull": 10, "hull": 10}, 10, open_bout=ship_bout) == (30, 10)
    with pytest.raises(ValueError, match="exceeds active opponent max_hull"):
        check({"destroyed": False, "max_hull": 10, "hull": 10}, 11, open_bout=ship_bout)
    with pytest.raises(ValueError, match="missing terminal enemy hull for active ship defeat"):
        check({"destroyed": False, "max_hull": 10, "hull": 10}, None, open_bout=ship_bout)

    # 10. Refused zero-frame action works cleanly with destroyed=True, max_hull=0, e_hull=0 and rejects tampering.
    assert check(
        {"destroyed": True, "max_hull": 0, "hull": 0},
        0,
        open_bout=boarders_bout,
        accepted=False,
        sim_frames=0,
    ) == (30, 0)
    with pytest.raises(ValueError, match="refused zero-frame action changed terminal enemy hull"):
        check(
            {"destroyed": True, "max_hull": 0, "hull": 0},
            None,
            open_bout=boarders_bout,
            accepted=False,
            sim_frames=0,
        )
    with pytest.raises(ValueError, match="refused zero-frame action changed terminal enemy hull"):
        check(
            {"destroyed": True, "max_hull": 0, "hull": 0},
            1,
            open_bout=boarders_bout,
            action_type="choose",
            accepted=False,
            sim_frames=0,
        )
    with pytest.raises(ValueError, match="invalid visible enemy destroyed flag"):
        check(
            {"destroyed": "yes", "max_hull": 0, "hull": 0},
            0,
            open_bout=boarders_bout,
            action_type="choose",
            accepted=False,
            sim_frames=0,
        )


class BoardersOnlyDefeatGame(VoyageGame):
    """Boarders-only encounter exposing FTL's dummy destroyed zero-max_hull enemy ship at defeat."""

    def do(self, action, _shown, _readings):
        self.n += 1
        if self.n == 1:
            self.raw["player"]["intruders"] = 1 if self.seed == 1 else 0
            self.raw["enemy"] = state(3)["enemy"] | {
                "name": None,
                "hull": 0,
                "max_hull": 0,
                "destroyed": True,
                "hostile": False,
                "drawn": "none",
                "rooms": [],
                "systems": [],
                "weapons": [],
                "drones": [],
                "crew": [],
                "shields": None,
            }
        elif self.n == 2:
            for member in self.raw["player"]["crew"]:
                member["dead"] = True
                member["health"] = 0
            self.raw.update(gameover=True, victory=False)
        if action["type"].startswith("advance"):
            self.frames += 15
            self.raw["sim_time"] += 0.25


def boarders_only_defeat_factory(spec):
    return _worker.real_backend(spec, BoardersOnlyDefeatGame())


@pytest.mark.parametrize("expose_hidden", [True, False])
@pytest.mark.parametrize("seed", [1, 2])
def test_bridge_episode_boarders_only_zero_max_hull_defeat(monkeypatch, expose_hidden, seed):
    bundle = synthetic_bundle()
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, root / "env", root / "tests_train"))))
    with bridge.BridgeEpisode(
        FullGameSpec(seed, expose_hidden=expose_hidden),
        bundle,
        python_cmd=bridge.local_command(),
        backend="test_fullgame:boarders_only_defeat_factory",
    ) as ep:
        frame0, info0 = ep.reset()
        assert frame0 is not None and info0["decision"] == 0
        pick0 = next(i for i, o in enumerate(ep._last_offers) if o["type"] == "advance_event")
        frame1, _reward1, info1 = ep.step(pick0)
        assert frame1 is not None and info1["decision"] == 1
        assert ep._obs["enemy"]["destroyed"] is True
        assert ep._obs["enemy"]["max_hull"] == 0
        assert ep._obs["enemy"]["hull"] == 0
        assert ep._obs["enemy"]["hostile"] is False
        assert _frame_hull_snapshot(frame1, ep._schema) == (30, 30, 0, None)
        if seed == 1:
            assert ep._bouts.open_bout is not None and ep._bouts.open_bout["has_ship"] is False
        else:
            assert ep._bouts.open_bout is None

        pick1 = next(i for i, o in enumerate(ep._last_offers) if o["type"] == "advance_event")
        frame2, _reward2, info2 = ep.step(pick1)
        assert frame2 is None
        assert info2["reason"] == "defeat" and info2["win"] is False
        assert info2["terminal_player_hull"] == 30
        assert info2["terminal_enemy_hull"] == 0
        assert info2["terminal_crew_count"] == 0 and info2["terminal_crew_hp"] == 0
        if seed == 1:
            assert len(info2["bouts"]) == 1
            assert info2["bouts"][0]["has_ship"] is False
            assert info2["bouts"][0]["outcome"] == "defeat"
            assert info2["bouts"][0]["c2_reward"] == -1.0
        else:
            assert info2["bouts"] == []

    # Forging positive terminal_enemy_hull on the same boarders-only defeat still fails closed.
    if expose_hidden and seed == 1:
        with bridge.BridgeEpisode(
            FullGameSpec(1, expose_hidden=True),
            bundle,
            python_cmd=bridge.local_command(),
            backend="test_fullgame:boarders_only_defeat_factory",
        ) as ep:
            ep.reset()
            pick0 = next(i for i, o in enumerate(ep._last_offers) if o["type"] == "advance_event")
            ep.step(pick0)
            orig_readline = ep._readline

            def forge_enemy_hull():
                msg = orig_readline()
                if msg["type"] == "done":
                    msg["info"]["terminal_enemy_hull"] = 1
                return msg

            monkeypatch.setattr(ep, "_readline", forge_enemy_hull)
            pick1 = next(i for i, o in enumerate(ep._last_offers) if o["type"] == "advance_event")
            with pytest.raises(bridge.BridgeFault, match="terminal enemy hull exceeds visible destroyed enemy") as exc:
                ep.step(pick1)
            assert exc.value.error == "InvalidReply"
            assert isinstance(exc.value.__cause__, ValueError)


def test_v17_loot_wait_cli_config_resume_eval_and_settlement(local_train, tmp_path, monkeypatch):
    ppo.pin()
    torch.manual_seed(2031)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8_for_b11.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "name": "b11-v17",
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "tactical_routing": True,
        "fleet_safe_routing": True,
        "survival_economy": True,
        "loot_wait": True,
        "survival_economy_settlement": True,
    }

    # Prerequisite & type rejections for --loot-wait.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"combat_readiness": False},
        {"tactical_routing": False},
        {"fleet_safe_routing": False},
        {"survival_economy": False},
        {"directional_airlocks": False},
        {"loot_wait": 1},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    with pytest.raises(ValueError, match="loot wait requires survival economy"):
        no_se = tmp_path / "b11_no_se"
        no_se.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"survival_economy": None, "survival_economy_settlement": None})),
            tmp_path / "no_se_runs",
            no_se,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Full 4-cohort Bout11 launch with --loot-wait + --survival-economy-settlement succeeds cleanly.
    direct_runs, direct_state = tmp_path / "direct_b11_runs", tmp_path / "direct_b11_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.LOOT_WAIT_VERSION == 17
    assert direct_ckpt["model"]["loot_wait"] is True and direct_ckpt["model"]["survival_economy"] is True
    assert direct_ckpt["config"]["loot_wait"] is True
    assert direct_ckpt["config"]["survival_economy"] is True
    assert direct_ckpt["config"]["survival_economy_settlement"] is True

    # Launch without --loot-wait omits "loot_wait" from config and model (stays v16).
    v16_runs, v16_state = tmp_path / "v16_only_runs", tmp_path / "v16_only_state"
    v16_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"name": "b10-v16", "episodes": 1, "loot_wait": None})),
        v16_runs,
        v16_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    v16_ckpt = torch.load(v16_state / "checkpoint.pt", weights_only=True)
    assert v16_ckpt["model"]["version"] == model.SURVIVAL_ECONOMY_VERSION == 16
    assert "loot_wait" not in v16_ckpt["model"] and "loot_wait" not in v16_ckpt["config"]

    # Refuses enabling --loot-wait when resuming a v16 run!
    with pytest.raises(ValueError, match="loot wait requires a fresh start or bare initial weights"):
        fullgame_runner._launch(
            SimpleNamespace(
                **(
                    base_args
                    | {
                        "name": "b10-v16",
                        "episodes": 2,
                        "resume": True,
                        "directional_airlocks": None,
                        "split_critic": None,
                        "crew_survival": None,
                        "atmosphere_safety": None,
                        "bounded_safety": None,
                        "combat_readiness": None,
                        "tactical_routing": None,
                        "fleet_safe_routing": None,
                        "survival_economy": None,
                        "survival_economy_settlement": None,
                        "loot_wait": True,
                    }
                )
            ),
            v16_runs,
            v16_state,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Staged resume omitting flags matches uninterrupted v17 run bit-for-bit!
    res_runs, res_state = tmp_path / "res_b11_runs", tmp_path / "res_b11_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    omitted_resume = base_args | {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "tactical_routing": None,
        "fleet_safe_routing": None,
        "survival_economy": None,
        "loot_wait": None,
        "survival_economy_settlement": None,
    }
    fullgame_runner._launch(
        SimpleNamespace(**(omitted_resume | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval on v17 checkpoint omitting --loot-wait succeeds and records config["loot_wait"] = True!
    ev_dir = tmp_path / "eval_b11"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | {
                    "mode": "eval",
                    "name": "eval-b11",
                    "episodes": 1,
                    "question": "eval bout11",
                    "checkpoint": direct_state / "checkpoint.pt",
                    "directional_airlocks": None,
                    "split_critic": None,
                    "crew_survival": None,
                    "atmosphere_safety": None,
                    "bounded_safety": None,
                    "combat_readiness": None,
                    "tactical_routing": None,
                    "fleet_safe_routing": None,
                    "survival_economy": None,
                    "loot_wait": None,
                    "survival_economy_settlement": None,
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "survival_economy_settlement" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["loot_wait"] is True and ev_ckpt["config"]["survival_economy"] is True

    # Refuses disabling --loot-wait on v17 resume & detects initial.pt tampering!
    with pytest.raises(ValueError, match="cannot disable loot wait"):
        fullgame_runner._launch(
            SimpleNamespace(**(omitted_resume | {"episodes": 5, "loot_wait": False})),
            res_runs,
            res_state,
            "clean",
            bundle,
            bridge.local_command(),
        )
    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for mutate, expected_err in (
        (lambda ti: ti["config"].pop("loot_wait"), "resume conditions changed: loot wait"),
        (lambda ti: ti["model"].pop("loot_wait"), "checkpoint schema mismatch: loot wait"),
        (
            lambda ti: (ti["model"].__setitem__("version", 16), ti["model"].pop("loot_wait")),
            "loot wait settings differ between initial checkpoint config and model",
        ),
        (
            lambda ti: ti["model"].__setitem__("burning_sound_id", ti["model"]["burning_sound_id"] + 1),
            "burning_sound_id .* disagrees with priors",
        ),
    ):
        try:
            t_init = torch.load(init_p, weights_only=True)
            mutate(t_init)
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=expected_err):
                fullgame_runner._launch(
                    SimpleNamespace(**(omitted_resume | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]loot-wait (default None, True, False).
    parsed = {}

    def capture_budget(ns):
        parsed["lw"] = ns.loot_wait
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (([], None), (["--loot-wait"], True), (["--no-loot-wait"], False)):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b11-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert parsed["lw"] is exp


def _survival_training_args(local_train, tmp_path):
    ppo.pin()
    torch.manual_seed(2032)
    bundle = synthetic_bundle(oxygen=True, medbay=True, doors=True)
    schema = encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH)
    v8_net = model.Net(schema, width=16, layers=1, heads=2, priors=bundle, readout="ship", two_stage=True)
    v8_net.add_room_links()
    v8_net.add_route_distance()
    v8_net.add_repair_crew()
    v8_net.add_center_rooms()
    v8_net.add_oxygen_response()
    bare_v8 = tmp_path / "bare_v8.pt"
    torch.save({"model": model.checkpoint(v8_net), "provenance": {"source": "bare-v8"}}, bare_v8)

    base_args = vars(local_train) | {
        "dry_run": True,
        "first": 1,
        "workers": 1,
        "episodes": 4,
        "rate": 1e-4,
        "checkpoint": bare_v8,
        "power_guard": True,
        "directional_airlocks": True,
        "split_critic": True,
        "crew_survival": True,
        "atmosphere_safety": True,
        "bounded_safety": True,
        "combat_readiness": True,
        "tactical_routing": True,
        "fleet_safe_routing": True,
        "survival_economy": True,
        "loot_wait": None,
        "survival_economy_settlement": True,
    }
    return bundle, base_args


def test_v18_action_score_cli_config_resume_eval_and_orthogonality(local_train, tmp_path, monkeypatch):
    bundle, base_args = _survival_training_args(local_train, tmp_path)
    base_args.update(name="b12-v18", action_score=True)

    # Prerequisite & type rejections for --action-score.
    for bad_combo in (
        {"split_critic": False},
        {"crew_survival": False},
        {"atmosphere_safety": False},
        {"bounded_safety": False},
        {"combat_readiness": False},
        {"tactical_routing": False},
        {"fleet_safe_routing": False},
        {"survival_economy": False},
        {"directional_airlocks": False},
        {"action_score": 1},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(base_args | bad_combo)))

    with pytest.raises(ValueError, match="action score requires survival economy"):
        no_se = tmp_path / "b12_no_se"
        no_se.mkdir()
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | {"survival_economy": None, "survival_economy_settlement": None})),
            tmp_path / "no_se_runs",
            no_se,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Full 4-cohort Bout12 launch (pure v16 + --action-score, loot_wait omitted) succeeds cleanly.
    direct_runs, direct_state = tmp_path / "direct_b12_runs", tmp_path / "direct_b12_state"
    direct_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**base_args), direct_runs, direct_state, "clean", bundle, bridge.local_command()
    )
    direct_init = torch.load(direct_state / "initial.pt", weights_only=True)
    direct_ckpt = torch.load(direct_state / "checkpoint.pt", weights_only=True)
    assert direct_init["model"]["version"] == direct_ckpt["model"]["version"] == model.ACTION_SCORE_VERSION == 18
    assert direct_ckpt["model"]["action_score"] is True
    assert direct_ckpt["model"]["score_bound"] == model.ACTION_SCORE_BOUND == 2.5
    assert "loot_wait" not in direct_ckpt["model"] and "loot_wait" not in direct_ckpt["config"]
    assert direct_ckpt["config"]["action_score"] is True
    assert direct_ckpt["config"]["survival_economy"] is True
    assert direct_ckpt["config"]["survival_economy_settlement"] is True

    # Orthogonal combination (--action-score + --loot-wait) also launches and saves cleanly.
    both_runs, both_state = tmp_path / "both_b12_runs", tmp_path / "both_b12_state"
    both_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"name": "b12-v18-lw", "episodes": 1, "loot_wait": True})),
        both_runs,
        both_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    both_ckpt = torch.load(both_state / "checkpoint.pt", weights_only=True)
    assert both_ckpt["model"]["version"] == model.ACTION_SCORE_VERSION == 18
    assert both_ckpt["model"]["action_score"] is True and both_ckpt["model"]["loot_wait"] is True
    assert both_ckpt["config"]["action_score"] is True and both_ckpt["config"]["loot_wait"] is True

    # Refuses enabling --action-score on v16 resume, or enabling --loot-wait on v18(no-lw) resume!
    v16_runs, v16_state = tmp_path / "v16_b12_runs", tmp_path / "v16_b12_state"
    v16_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"name": "b10-v16", "episodes": 1, "action_score": None})),
        v16_runs,
        v16_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    omitted_base = {
        "resume": True,
        "directional_airlocks": None,
        "split_critic": None,
        "crew_survival": None,
        "atmosphere_safety": None,
        "bounded_safety": None,
        "combat_readiness": None,
        "tactical_routing": None,
        "fleet_safe_routing": None,
        "survival_economy": None,
        "loot_wait": None,
        "action_score": None,
        "survival_economy_settlement": None,
    }
    with pytest.raises(ValueError, match="action score requires a fresh start or bare initial weights"):
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | omitted_base | {"name": "b10-v16", "episodes": 2, "action_score": True})),
            v16_runs,
            v16_state,
            "clean",
            bundle,
            bridge.local_command(),
        )

    # Staged resume omitting flags matches uninterrupted v18 run bit-for-bit!
    res_runs, res_state = tmp_path / "res_b12_runs", tmp_path / "res_b12_state"
    res_state.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | {"episodes": 1})), res_runs, res_state, "clean", bundle, bridge.local_command()
    )
    with pytest.raises(ValueError, match="loot wait requires a fresh start or bare initial weights"):
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | omitted_base | {"episodes": 2, "loot_wait": True})),
            res_runs,
            res_state,
            "clean",
            bundle,
            bridge.local_command(),
        )
    fullgame_runner._launch(
        SimpleNamespace(**(base_args | omitted_base | {"episodes": 4})),
        res_runs,
        res_state,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ckpt_4 = torch.load(res_state / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(ckpt_4["model"]["state_dict"], direct_ckpt["model"]["state_dict"], rtol=0, atol=0)
    for opt_key in ("picker", "grader"):
        torch.testing.assert_close(ckpt_4[opt_key]["state"], direct_ckpt[opt_key]["state"], rtol=0, atol=0)

    # Eval on v18 checkpoint omitting --action-score succeeds and records config["action_score"] = True!
    ev_dir = tmp_path / "eval_b12"
    ev_dir.mkdir()
    fullgame_runner._launch(
        SimpleNamespace(
            **(
                base_args
                | omitted_base
                | {
                    "resume": False,
                    "mode": "eval",
                    "name": "eval-b12",
                    "episodes": 1,
                    "question": "eval bout12",
                    "checkpoint": direct_state / "checkpoint.pt",
                }
            )
        ),
        direct_runs,
        ev_dir,
        "clean",
        bundle,
        bridge.local_command(),
    )
    ev_ckpt = torch.load(ev_dir / "checkpoint.pt", weights_only=True)
    assert "survival_economy_settlement" not in ev_ckpt["config"]
    assert "loot_wait" not in ev_ckpt["config"]
    assert ev_ckpt["config"]["action_score"] is True and ev_ckpt["config"]["survival_economy"] is True

    # Refuses disabling --action-score on v18 resume & detects initial.pt tampering!
    with pytest.raises(ValueError, match="cannot disable action score"):
        fullgame_runner._launch(
            SimpleNamespace(**(base_args | omitted_base | {"episodes": 5, "action_score": False})),
            res_runs,
            res_state,
            "clean",
            bundle,
            bridge.local_command(),
        )

    init_p, ckpt_p = res_state / "initial.pt", res_state / "checkpoint.pt"
    orig_init_b, orig_ckpt_b = init_p.read_bytes(), ckpt_p.read_bytes()
    for mutate, expected_err in (
        (lambda ti: ti["config"].pop("action_score"), "resume conditions changed: action score"),
        (lambda ti: ti["model"].pop("action_score"), "checkpoint schema mismatch: action score"),
        (lambda ti: ti["model"].__setitem__("score_bound", 3.0), "checkpoint schema mismatch: action score"),
        (
            lambda ti: ti["model"].__setitem__("loot_wait", True),
            "loot wait settings differ between initial checkpoint config and model",
        ),
    ):
        try:
            t_init = torch.load(init_p, weights_only=True)
            mutate(t_init)
            torch.save(t_init, init_p)
            t_ckpt = torch.load(ckpt_p, weights_only=True)
            t_ckpt["initial_sha256"] = fullgame_runner.file_hash(init_p)
            torch.save(t_ckpt, ckpt_p)
            with pytest.raises(ValueError, match=expected_err):
                fullgame_runner._launch(
                    SimpleNamespace(**(base_args | omitted_base | {"episodes": 5})),
                    res_runs,
                    res_state,
                    "clean",
                    bundle,
                    bridge.local_command(),
                )
        finally:
            init_p.write_bytes(orig_init_b)
            ckpt_p.write_bytes(orig_ckpt_b)

    # CLI argparse for --[no-]action-score (default None, True, False).
    parsed = {}

    def capture_budget(ns):
        parsed["as"] = ns.action_score
        raise ValueError("stop-after-parse")

    with monkeypatch.context() as mp:
        mp.setattr(fullgame_runner, "_check_budget", capture_budget)
        for extra, exp in (([], None), (["--action-score"], True), (["--no-action-score"], False)):
            with pytest.raises(SystemExit):
                fullgame_runner.main(
                    ["train", "--name", "b12-parse", "--first", "1", "--episodes", "1", "--dry-run", *extra]
                )
            assert parsed["as"] is exp


def test_v19_forward_progress_cli_and_dependencies(local_train, tmp_path, monkeypatch):
    _, args = _survival_training_args(local_train, tmp_path)
    for changes in (
        {"forward_progress": 1},
        {"survival_economy": False, "survival_economy_settlement": None},
        {"directional_airlocks": False},
        {"loot_wait": True},
        {"action_score": True},
    ):
        with pytest.raises(ValueError):
            fullgame_runner._check_budget(SimpleNamespace(**(args | {"forward_progress": True} | changes)))

    parsed = []

    def capture(ns):
        parsed.append(ns.forward_progress)
        raise ValueError("stop after parsing")

    monkeypatch.setattr(fullgame_runner, "_check_budget", capture)
    for extra in ([], ["--forward-progress"], ["--no-forward-progress"]):
        with pytest.raises(SystemExit):
            fullgame_runner.main(["train", "--name", "parse", "--first", "1", "--episodes", "1", "--dry-run", *extra])
    assert parsed == [None, True, False]


def test_v19_forward_progress_training_resume_and_frozen_eval(local_train, tmp_path):
    bundle, args = _survival_training_args(local_train, tmp_path)
    fresh = args | {"forward_progress": True}
    inherit = vars(local_train) | {"dry_run": True, "first": 1, "checkpoint": args["checkpoint"], "power_guard": True}

    def run(folder, options, **changes):
        state = tmp_path / folder
        state.mkdir(exist_ok=True)
        fullgame_runner._launch(
            SimpleNamespace(**(options | changes)), state / "runs", state, "clean", bundle, bridge.local_command()
        )
        return torch.load(state / "checkpoint.pt", weights_only=True)

    def assert_same_model(actual, expected):
        assert (actual | {"state_dict": None}) == (expected | {"state_dict": None})
        torch.testing.assert_close(actual["state_dict"], expected["state_dict"], rtol=0, atol=0)

    legacy = run("legacy", args, episodes=1)
    assert "forward_progress" not in legacy["config"] and "forward_progress" not in legacy["model"]
    with pytest.raises(ValueError, match="fresh start"):
        run("legacy", inherit, resume=True, episodes=2, forward_progress=True)
    with pytest.raises(ValueError, match="requires survival economy"):
        run("missing", fresh, survival_economy=None, survival_economy_settlement=None)

    direct = run("direct", fresh)
    initial = torch.load(tmp_path / "direct/initial.pt", weights_only=True)
    old = torch.load(tmp_path / "legacy/initial.pt", weights_only=True)
    assert_same_model(initial["model"], old["model"] | {"version": 19, "forward_progress": True})
    assert initial["config"] == old["config"] | {"episodes": 4, "forward_progress": True}
    assert direct["config"]["survival_economy_settlement"] is True
    run("staged", fresh, episodes=1)
    with pytest.raises(ValueError, match="cannot disable"):
        run("staged", inherit, resume=True, episodes=4, forward_progress=False)
    resumed = run("staged", inherit, resume=True, episodes=4)
    assert_same_model(resumed["model"], direct["model"])
    for key in ("picker", "grader"):
        torch.testing.assert_close(resumed[key]["state"], direct[key]["state"], rtol=0, atol=0)
    for key in ("draws", "shuffle"):
        torch.testing.assert_close(resumed[key], direct[key], rtol=0, atol=0)

    evaluate = inherit | {"mode": "eval", "question": "Frozen policy"}
    for name, source in (("initial", initial), ("checkpoint", direct)):
        path = tmp_path / "direct" / f"{name}.pt"
        result = run(f"eval-{name}", evaluate, checkpoint=path)
        assert result["config"]["forward_progress"] is True and result["model"]["version"] == 19
        assert "survival_economy_settlement" not in result["config"]
        assert_same_model(result["model"], source["model"])
        with pytest.raises(ValueError, match="cannot disable"):
            run("disabled", evaluate, checkpoint=path, forward_progress=False)

    bad = tmp_path / "bad.pt"
    # Explicit flags cannot repair missing settings in an archived step-zero model.
    for damaged in (
        {k: v for k, v in initial.items() if k != "config"},
        initial | {"config": {k: v for k, v in initial["config"].items() if k != "directional_airlocks"}},
    ):
        torch.save(damaged, bad)
        with pytest.raises(ValueError, match="checkpoint config"):
            run("incomplete", evaluate, checkpoint=bad, directional_airlocks=True, forward_progress=True)

    for source, value in ((legacy, False), (direct, 1), (direct, None)):
        config = source["config"].copy()
        if value is None:
            del config["forward_progress"]
        else:
            config["forward_progress"] = value
        torch.save(source | {"config": config}, bad)
        with pytest.raises(ValueError, match="forward progress settings differ"):
            run("mismatch", evaluate, checkpoint=bad)

    initial_path = tmp_path / "staged/initial.pt"
    del initial["config"]["forward_progress"]
    torch.save(initial, initial_path)
    resumed["initial_sha256"] = fullgame_runner.file_hash(initial_path)
    torch.save(resumed, tmp_path / "staged/checkpoint.pt")
    with pytest.raises(ValueError, match="resume conditions changed: forward progress"):
        run("staged", inherit, resume=True, episodes=5)
