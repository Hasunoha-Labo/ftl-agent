"""Run the streamed worker against synthetic ships, including the actual one-request loop."""

import ast
import copy
import json
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
from ftlenv import events, kinds, resets, runner, visible
from ftlenv.env import FAST, FTLEnv
from ftlenv.game import FROZE, FreedDoorHeld, GameCrashed, GameFrozen, GameHung

from learn import _worker, fight, launcher
from tests.test_fightlog import given, jump, outcome, status
from tests.test_visible import crew, ship, situated

ROOT = Path(__file__).resolve().parents[1]
DOORS = {"held": 1, "left_behind": 0}


def state(seed):
    enemy = ship(name="Box", hostile=True, missiles=seed, crew=[crew(0, 1, 0)])
    raw = situated(enemy=enemy)
    raw["player"]["weapons"][0]["type"] = "BEAM"
    return raw


class Game:
    def __init__(self):
        self.aside = {
            "impossible": [],
            "arrival": False,
            "containers": {t.container: False for t in visible.TABLES.values()},
        }
        self.frames = 0
        self.boundaries = None

    def reset(self, seed):
        if seed == 60:
            raise GameFrozen({})
        self.raw = state(seed)
        if seed == 40:
            del self.raw["enemy"]["evasion"]  # A visible-only run must not request this hidden field.
        self.events = [] if seed in (51, 52, 62) else [self.status(1)]
        return copy.deepcopy(self.raw)

    def status(self, flags):
        return ["status", self.frames, 1, flags, 0, 0 if flags == 3 else 8, 28, 4, 2, 12]

    def current(self):
        if self.raw["enemy"]["missiles"] == 61:
            raise GameFrozen({})
        if self.raw["enemy"]["missiles"] in (42, 62):
            raise AssertionError("read after freeze")
        return copy.deepcopy(self.raw)

    def take_events(self):
        events, self.events = self.events, []
        return events

    def take_sounds(self):
        return []

    def heard(self):
        return None

    def given(self):
        pass

    def close(self):
        pass

    def doors(self):
        return DOORS

    def do(self, action, _shown, _readings):
        seed = self.raw["enemy"]["missiles"]
        if seed == 51:
            self.events.append(self.status(1))
        if seed in (40, 41):
            self.events.append(self.status(3))
            self.raw["player"]["destroyed"] = seed == 41
        if seed in (42, 62):
            self.frames += 3
            raise GameFrozen({"synthetic": True})
        if seed in (63, 64):
            self.events.append(self.status(3))
            self.raw.update(gameover=True, victory=False)
            self.raw["player"]["hull"] = 20 if seed == 63 else 0
        if action["type"].startswith("advance"):
            self.frames += min(15, self.time_left)
            self.raw["sim_time"] += 0.25
        return


class Synthetic:
    def __init__(self, spec):
        self.seed = spec["seed"]
        self.game = _worker.real_backend(spec, Game())
        self.play_bot = self.game.play_bot
        self.doors = self.game.doors
        self.close = self.game.close
        self.fault = self.game.fault

    def start(self):
        msg = self.game.start()
        if self.seed == 10:
            msg["hidden"] = [0] * 26
        if self.seed in (11, 12, 13, 14):
            msg["hidden"] = {11: None, 12: [0], 13: [True] * 26, 14: [1e100] * 26}[self.seed]
        return msg

    def step(self, offer):
        if self.seed == 20:
            raise FreedDoorHeld("synthetic", {"members": [{}]})
        if self.seed == 21:
            raise GameCrashed("crash")
        if self.seed == 22:
            raise GameHung("hang")
        if self.seed == 23:
            os._exit(1)
        if self.seed == 24:
            sys.stdout.write("broken\n")
            sys.stdout.flush()
        if self.seed == 25:
            sys.stdout.write("{")
            sys.stdout.flush()
            time.sleep(20)
        begin = time.monotonic()
        if self.seed in range(30, 34):
            time.sleep(0.1)
        reply = self.game.step(offer)
        if self.seed == 43 and reply["type"] == "done":
            reply["obs"] = visible.mask(state(self.seed))
        reply["info"]["interval"] = (begin, time.monotonic())
        return reply


@pytest.fixture
def episode(monkeypatch):
    from test_encode import bundle

    from learn import bridge

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (ROOT, ROOT / "env", ROOT / "tests_train"))))
    with ExitStack() as stack:

        def make(seed=1, *, timeout_s=5, backend="test_bridge:Synthetic", **opts):
            return stack.enter_context(
                bridge.BridgeEpisode(
                    fight.FightSpec(seed, **opts),
                    bundle(),
                    python_cmd=bridge.local_command(),
                    backend=backend,
                    timeout_s=timeout_s,
                )
            )

        yield make


def net_for(e):
    from learn import model

    return model.Net(e._schema, width=16, layers=1, heads=2, priors=e.bundle)


def test_worker_imports():
    tree = ast.parse(Path(_worker.__file__).read_text())
    factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "real_backend")
    for node in ast.walk(tree):
        modules = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module] if isinstance(node, ast.ImportFrom) else [])
        )
        for name in modules:
            root = name.split(".")[0]
            assert root in sys.stdlib_module_names or (root == "ftlenv" and node in ast.walk(factory))


@pytest.mark.parametrize("raw", [state(3), {"enemy": ship(rooms=[], weapons=[], systems=[], shields=None, crew=[])}])
def test_hidden_parity(raw):
    assert len(fight.HIDDEN_FIELDS) == len(set(fight.HIDDEN_FIELDS)) == 26
    assert _worker._hidden_enemy_vector(raw) == fight.hidden_enemy_vector(raw)
    for fn in (_worker._hidden_enemy_vector, fight.hidden_enemy_vector):
        for bad in ({}, {"enemy": None}, {"enemy": raw["enemy"] | {"evasion": float("inf")}}):
            with pytest.raises(ValueError):
                fn(bad)


@pytest.mark.parametrize(
    "how",
    (
        "destroyed",
        "dead_crew",
        "surrendered",
        "gotaway",
        "jumped_away",
        "hostility_ended",
        "enemy_gone",
        "removed",
        "ship_lost",
        "run_ended",
        None,
        "unknown",
    ),
)
@pytest.mark.parametrize("surrender", [True, False])
def test_outcomes(how, surrender):
    fn = fight.adjudicate_fight
    assert fn(how, player_dead=True) == (False, 0.0, "ship_lost")
    if how == "unknown":
        with pytest.raises(ValueError):
            fn(how, player_dead=False, run_limit="decision_limit")
    else:
        win = how in ("destroyed", "dead_crew") or (how == "surrendered" and surrender)
        assert fn(how, player_dead=False, surrender_wins=surrender, run_limit="decision_limit") == (
            win,
            float(win),
            how or "decision_limit",
        )
    with pytest.raises(ValueError):
        fn(None, player_dead=False)


def test_spec():
    spec = fight.FightSpec(3)
    assert not spec.expose_hidden and fight.FightSpec.from_dict(spec.to_dict()) == spec
    for key, bad in (
        ("seed", True),
        ("salt", False),
        ("advanced", 1),
        ("expose_hidden", 0),
        ("difficulty", 3),
        ("max_decisions", 0),
        ("surrender_wins", 1),
        ("beacon_minutes", float("nan")),
        ("max_game_hours", 0),
        ("prelude_bot", ""),
        ("pause_requests", True),
        ("stall_limit", True),
        ("stall_limit", 0),
        ("record_path", "  "),
        ("record_path", 1),
        ("max_prelude_decisions", -1),
    ):
        with pytest.raises(ValueError):
            fight.FightSpec.from_dict(spec.to_dict() | {key: bad})


def test_visible_evaluation(episode, monkeypatch):
    from learn import check2

    e = episode(40)
    assert e.reset()[0].hidden is None
    net = net_for(e)
    monkeypatch.setattr(net, "grade", lambda *_: pytest.fail("hidden grader called"))
    result = check2.evaluate_episode(net, e)
    assert result.win and result.reason == "destroyed"


def test_training_values(episode):
    import numpy as np
    import torch

    from learn.model import see

    e = episode(expose_hidden=True)
    net = net_for(e)
    views = []
    for seed in (1, 2):
        frame, _ = episode(seed, expose_hidden=True).reset()
        np.testing.assert_array_equal(frame.hidden, np.array(fight.hidden_enemy_vector(state(seed)), np.float32))
        seen = see([frame], net.schema)
        views.append((net.scores(seen), net.expect(seen)))
    assert all(torch.equal(a, b) for a, b in zip(*views, strict=True))


@pytest.mark.parametrize(("seed", "error"), [(10, "HiddenLeak"), *((i, "InvalidHidden") for i in range(11, 15))])
def test_bad_hidden(episode, seed, error):
    from learn.bridge import BridgeFault

    e = episode(seed, expose_hidden=seed != 10)
    e.send_reset()
    proc = e._proc
    with pytest.raises(BridgeFault) as raised:
        e.recv_reset()
    assert raised.value.error == error and proc.poll() is not None


@pytest.mark.parametrize(
    ("seed", "error"),
    [
        *enumerate(
            ("FreedDoorHeld", "GameCrashed", "GameHung", "WorkerEOF", "InvalidReply", "WorkerTimeout"), start=20
        ),
        (60, "GameFrozen"),
        (61, "GameFrozen"),
    ],
)
@pytest.mark.parametrize("training", [False, True])
def test_worker_fault(episode, seed, error, training, monkeypatch):
    import torch

    from learn import check2
    from learn.bridge import BridgeFault

    e = episode(seed, expose_hidden=training)
    net = net_for(e)
    processes = []
    receive = e.recv_reset

    def reset():
        processes.append(e._proc)
        result = receive()
        if seed == 25:
            e.timeout_s = 0.1
        return result

    monkeypatch.setattr(e, "recv_reset", reset)
    with pytest.raises(BridgeFault) as raised:
        if training:
            check2.collect_paired_batch(net, [e], decisions=1, horizon=1, draws=torch.Generator())
        else:
            check2.evaluate_episode(net, e)
    exc = raised.value
    assert exc.error == error and exc.seed == seed and exc.detail
    if seed <= 22:
        assert exc.doors == DOORS
    assert all(p.poll() is not None for p in processes)


def pick(e, kind):
    return next(i for i, offer in enumerate(e._last_offers) if offer["type"] == kind)


@pytest.mark.parametrize(("finish", "advance"), [("aim", "advance_short"), ("aim_cancel", "advance_event")])
def test_orders(episode, finish, advance):
    from test_encode import cell, rows

    e = episode()
    e.reset()
    for n, kind in enumerate(("aim_first", finish), start=1):
        frame, _, info = e.step(pick(e, kind))
        assert info["sim_frames"] == 0 and cell(frame, "global", "pause_orders")[0] == n
        assert len(rows(frame, "history_order")) == n
        assert cell(frame, "global", "aim_pending")[0] == (n == 1)
    frame, _, info = e.step(pick(e, advance))
    assert info["sim_frames"] == 15 and len(rows(frame, "history_order")) == 0


def test_fresh_process(episode):
    from learn.bridge import BridgeFault

    with episode(40) as e:
        e.reset()
        first = e._proc
        e.reset()
        second = e._proc
        assert first.pid != second.pid and first.poll() is not None
        assert e.step(pick(e, "advance_short"))[2]["win"]
        assert second.poll() is not None
        e.reset()
        third = e._proc
        with pytest.raises(BridgeFault, match="InvalidPick"):
            e.step(True)
        assert third.poll() is not None
        e.reset()
        fourth = e._proc
    assert fourth.poll() is not None


@pytest.mark.parametrize(("seed", "reason"), [(41, "ship_lost"), (63, "defeat"), (64, "ship_lost")])
def test_loss(episode, seed, reason):
    e = episode(seed)
    e.reset()
    frame, reward, info = e.step(pick(e, "advance_short"))
    assert frame is None and reward == -1 and not info["win"] and info["reason"] == reason


def test_prelude(episode):
    frame, info = episode(51).reset()
    assert frame is not None and info["decision"] == 1 and info["sim_frames"] == 0
    frame, info = episode(52, max_prelude_decisions=0).reset()
    assert frame is None and not info["win"] and info["reason"] == "no_fight:prelude_limit"


def test_close_pending_peers_on_fault(episode):
    import torch

    from learn import check2
    from learn.bridge import BridgeFault

    episodes = [episode(i, expose_hidden=True) for i in (1, 21, 2)]
    with pytest.raises(BridgeFault, match="GameCrashed"):
        check2.collect_paired_batch(net_for(episodes[0]), episodes, decisions=3, horizon=1, draws=torch.Generator())
    assert all(e._proc is None for e in episodes)


def test_worker_rejects_unlisted_picks(episode):
    from learn.bridge import BridgeFault

    for invalid in (True, -1, 2000):
        e = episode()
        e.reset()
        proc = e._proc
        e._write({"cmd": "step", "pick": invalid})
        e._awaiting = "step"
        with pytest.raises(BridgeFault, match="InvalidPick"):
            e.recv_step()
        assert proc.poll() is not None


def test_evaluation_ended_before_fight(episode):
    from learn import check2

    e = episode(52, max_prelude_decisions=0)
    result = check2.evaluate_episode(net_for(e), e)
    assert (result.win, result.decisions, result.reason, result.estimate_a_mse) == (
        False,
        0,
        "no_fight:prelude_limit",
        None,
    )


def test_training_start_refused_before_evaluation(episode):
    from learn import check2

    e = episode(1, expose_hidden=True, max_decisions=2)
    with pytest.raises(ValueError, match="visible-only"):
        check2.evaluate_episode(net_for(e), e)
    assert e._proc is None


def test_terminal_observation_folds_last_pick(episode):
    e = episode(43, max_decisions=1)
    e.reset()
    frame, _, info = e.step(pick(e, "aim_first"))
    assert frame is None and info["reason"] == "decision_limit"
    assert len(e._history.orders) == 1


def test_commands():
    from learn import bridge

    assert bridge._SOURCE.isascii()
    assert bridge.local_command() == [sys.executable]
    assert bridge.docker_command("x") == ["docker", "exec", "-i", "x", "python3"]
    cmd = ["docker", "--context", "colima", "exec", "-i", "ftldev", "python3"]
    assert bridge.worker_command(bridge.docker_command("ftldev", context="colima")) == [
        *cmd,
        "-u",
        "-c",
        bridge.BOOTSTRAP,
    ]


@pytest.mark.parametrize(
    ("opts", "expected"),
    [
        ({"beacon_minutes": 15 / 3600}, "out_of_limit:beacon"),
        ({"max_game_hours": (state(1)["sim_time"] * 60 + 15) / 216000}, "out_of_limit:run"),
    ],
)
def test_time_limit_reason(episode, opts, expected):
    e = episode(1, **opts)
    e.reset()
    frame, reward, info = e.step(pick(e, "advance_short"))
    assert frame is None and reward == -1.0 and not info["win"] and info["reason"] == expected


class Surrender(Game):
    def __init__(self, options, offered):
        super().__init__()
        self.options, self.offered = options, offered
        self.choices = []

    def dialog(self, options):
        self.raw["windows"] = ["choice"]
        self.raw["input"].update(keys="choice", clicks="choice", rclicks="choice")
        self.raw["event"] = {
            "text": "?",
            "options": [
                {"index": i, "text": str(i), "enabled": enabled, "kind": 0} for i, enabled in enumerate(options)
            ],
        }

    def reset(self, seed):
        super().reset(seed)
        if self.offered:
            self.events.append(outcome(0, "surrender", 1))
        self.dialog([True])
        return copy.deepcopy(self.raw)

    def do(self, action, _shown, _readings):
        assert action["type"] == "choose"
        self.choices.append(action["choice"])
        if len(self.choices) == 1:
            self.raw["enemy"]["hostile"] = False
            self.events.append(self.status(0))
            self.dialog(self.options)
        else:
            self.events.append(given(0, ship=(1, 0)))


@pytest.mark.parametrize(
    ("offered", "options", "accept", "expected", "choices", "pause"),
    [
        (True, [True], True, "surrendered", [0, 0], 100),
        (True, [True], True, "surrendered", [0, 0], 1),
        (True, [False, True], False, "surrendered", [0, 1], 100),
        (False, [True], True, "hostility_ended", [0], 100),
        (True, [True, True], True, "hostility_ended", [0], 100),
        (True, [False], True, "hostility_ended", [0], 100),
    ],
)
def test_settlement(offered, options, accept, expected, choices, pause, tmp_path):
    path = tmp_path / "fight.jsonl.gz"
    env = Surrender(options, offered)
    spec = fight.FightSpec(1, pause_requests=pause, surrender_wins=accept, max_decisions=1, record_path=str(path))
    game = _worker.real_backend(spec.to_dict(), env)
    try:
        assert game.start()["type"] == "step"
        if expected == "surrendered" and accept:
            result = game.step({"type": "choose", "choice": 0})
            assert (result["type"], result["reason"], result["win"], result["reward"]) == ("done", expected, True, 1)
        else:
            with pytest.raises(ValueError, match=expected):
                game.step({"type": "choose", "choice": 0})
            assert game.fight.how == expected and env.choices == choices
            return
        assert env.choices == choices
    finally:
        game.close()
    rows = list(kinds.rows(path))
    assert rows[0] == {"record": {"format": events.FORMAT}}
    assert [row["actions"][0]["choice"] for row in rows if "n" in row] == choices
    assert [row["after"] for row in rows if "events" in row] == list(range(-1, len(choices)))
    assert rows[-2]["fight"]["end"]["how"] == rows[-1]["summary"]["outcome"] == expected
    for row in rows:
        if "raw" in row:
            assert visible.digest(visible.mask(row["raw"], row["heard"], row.get("asking"))) == row["seen"]


def test_prelude_freeze(episode):
    from learn import check2

    e = episode(62)
    frame, info = e.reset()
    assert frame is None and not info["win"] and info["reason"] == f"no_fight:{FROZE}"
    assert (info["sim_frames"], info["prelude_sim_frames"], info["decision"]) == (0, 3, 1)
    assert check2.evaluate_episode(net_for(e), e).sim_frames == 0


@pytest.mark.parametrize("seed", [42, 60, 61])
def test_record_freeze(episode, tmp_path, seed):
    from learn.bridge import BridgeFault

    path = tmp_path / "trace.jsonl.gz"
    e = episode(seed, record_path=str(path))
    if seed == 42:
        e.reset()
        with pytest.raises(BridgeFault, match=FROZE):
            e.step(pick(e, "advance_short"))
    else:
        with pytest.raises(BridgeFault, match="GameFrozen"):
            e.reset()
            e.step(pick(e, "advance_short"))
    rows = list(kinds.rows(path))
    assert rows[0] == {"record": {"format": events.FORMAT}}
    summary = rows[-1]["summary"]
    if seed == 42:
        assert summary["outcome"] == "env_failure" and summary["ended_as"] == FROZE and summary["decisions"] == 1
        (decision,) = [row for row in rows if "freeze" in row]
        assert decision["freeze"] == {"synthetic": True, "during": {"request": 0, "action": {"type": "advance_short"}}}
    else:
        assert summary["seed"] == seed and summary["decisions"] == int(seed == 61)
        assert (summary["outcome"], summary["failure"], summary["detail"], summary["doors"]) == (
            "env_failure",
            "GameFrozen",
            FROZE,
            DOORS,
        )


@pytest.mark.parametrize(
    ("platform", "context", "expected"),
    [("darwin", None, "colima-ftl"), ("linux", None, None), ("darwin", "", None), ("linux", "remote", "remote")],
)
def test_default_command(monkeypatch, platform, context, expected):
    from learn import bridge

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("FTL_DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("FTL_CONTAINER", raising=False)
    if context is not None:
        monkeypatch.setenv("FTL_DOCKER_CONTEXT", context)
    assert bridge.default_docker_command() == bridge.docker_command("ftldev", context=expected)
    monkeypatch.setenv("FTL_CONTAINER", "lane")
    assert bridge.default_docker_command() == bridge.docker_command("lane", context=expected)
    assert bridge.default_docker_command(container="other", context="local") == bridge.docker_command(
        "other", context="local"
    )


def test_death_reason():
    assert _worker._adjudicate_fight("destroyed", player_dead=True, death_reason="defeat") == "defeat"
    with pytest.raises(ValueError, match="death reason"):
        _worker._adjudicate_fight("destroyed", player_dead=True, death_reason="unknown")
    with pytest.raises(ValueError, match="unknown fight outcome"):
        _worker._adjudicate_fight(None, player_dead=False, run_limit="unexpected")


def test_stall_resets_on_progress():
    game = _worker.real_backend(fight.FightSpec(1, stall_limit=2).to_dict(), Game())
    assert game.start()["type"] == "step"
    for kind in ("aim_cancel", "advance_short", "aim_cancel"):
        assert game.step({"type": kind})["type"] == "step"
    result = game.step({"type": "aim_cancel"})
    assert result["type"] == "done"
    assert (result["win"], result["reason"]) == (False, "stalled")


def test_stall_frames(monkeypatch):
    request = runner.one_request

    def idle(*args):
        return request(*args)._replace(progressed=False)

    monkeypatch.setattr(runner, "one_request", idle)
    monkeypatch.setattr(runner, "STALL_FRAMES", 30)
    game = _worker.real_backend(fight.FightSpec(1, stall_limit=1).to_dict(), Game())
    game.start()
    assert game.step({"type": "advance_short"})["type"] == "step"
    assert game.step({"type": "advance_short"})["reason"] == "stalled"


def test_handoff(monkeypatch, tmp_path):
    from ftlenv.bots import BOTS

    seen_picks = []

    class Prelude:
        one_request = True

        def ask(self, _obs, last):
            seen_picks.append(game.asking.picks)
            if last is None:
                return {"type": "advance_short"}
            return {"type": "power", "system": "shields", "amount": 1}

    class Arrival(Game):
        def do(self, action, shown, readings):
            super().do(action, shown, readings)
            if action["type"] == "power":
                self.events.append(self.status(1))

    monkeypatch.setitem(BOTS, "prelude", Prelude)
    path = tmp_path / "prelude.jsonl.gz"
    game = _worker.real_backend(
        fight.FightSpec(52, prelude_bot="prelude", stall_limit=2, record_path=str(path)).to_dict(), Arrival()
    )
    assert game.asking.picks is False
    try:
        start = game.start()
        assert seen_picks == [False, False]
        assert game.asking.picks is True
        assert start["info"]["decision"] == 2
        assert start["obs"]["limits"]["beacon"] == 15 * 3600 - 15
        assert start["obs"]["limits"]["requests"] == 100
        assert start["obs"]["can"]["aim_first"] is not None
        assert game.step({"type": "aim_cancel"})["type"] == "step"
        assert game.step({"type": "aim_cancel"})["reason"] == "stalled"
    finally:
        game.close()
    rows = list(kinds.rows(path))
    assert [row["n"] for row in rows if "actions" in row] == [0, 1, 2, 3]
    for row in rows:
        if "raw" in row:
            assert visible.digest(visible.mask(row["raw"], row["heard"], row.get("asking"))) == row["seen"]


@pytest.mark.parametrize(
    ("mode", "attempts", "reason"),
    [
        ("frozen", 1, FROZE),
        ("refused", 1, "hostility_ended"),
        ("open", 8, "hostility_ended"),
    ],
)
def test_unresolved_settlement(mode, attempts, reason):
    from ftlenv.frame import ActionError

    class Unresolved(Surrender):
        def do(self, action, shown, readings):
            if not self.choices:
                return super().do(action, shown, readings)
            self.choices.append(action["choice"])
            if mode == "frozen":
                raise GameFrozen({})
            if mode == "refused":
                raise ActionError("synthetic refusal")
            return None

    env = Unresolved([True], True)
    game = _worker.real_backend(fight.FightSpec(1).to_dict(), env)
    game.start()
    with pytest.raises(ValueError, match=reason):
        game.step({"type": "choose", "choice": 0})
    assert len(env.choices) == attempts + 1


@pytest.mark.parametrize("method", ["take_events", "take_sounds", "heard", "given"])
def test_read_freeze_is_a_fault(method, monkeypatch):
    env = Game()
    game = _worker.real_backend(fight.FightSpec(1).to_dict(), env)
    game.start()

    def frozen():
        raise GameFrozen({})

    monkeypatch.setattr(env, method, frozen)
    with pytest.raises(GameFrozen):
        game.step({"type": "advance_short"})


def test_branch_spec():
    branch = fight.BranchSpec("parent", 3)
    spec = fight.FightSpec(1, branch=branch, record_path="out")
    assert fight.FightSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ValueError, match="branch start requires record_path"):
        fight.FightSpec(1, branch=branch)
    for bad_hash in ("short", "G" * 64, 123):
        with pytest.raises(ValueError, match="manifest_sha256"):
            fight.FightSpec(1, manifest_sha256=bad_hash)
    for bad_bot in ("", " ", 123):
        with pytest.raises(ValueError, match="invalid bot"):
            fight.FightSpec(1, bot=bad_bot)
    for change in (
        {"at": True},
        {"at": -1},
        {"index": False},
        {"index": -1},
        {"parent_dir": " "},
        {"mix": 1},
        {"other_code": ""},
        {"expected_parent_whole": "G" * 64},
        {"expected_parent_whole": "a"},
    ):
        with pytest.raises(ValueError):
            fight.FightSpec.from_dict(spec.to_dict() | {"branch": spec.to_dict()["branch"] | change})


@pytest.mark.parametrize("seed", [1001, 10001, 100001, 10000001])
def test_no_counted_seed_without_manifest(seed):
    with pytest.raises(ValueError, match=r"not allocated|record_path"):
        _worker.real_backend(fight.FightSpec(seed).to_dict(), Game())


@pytest.mark.parametrize("seed", [10001, 100001, 10000001])
def test_counted_episode(episode, tmp_path, seed):
    from learn.bridge import BridgeFault

    flags = (
        {"training": "a"}
        if seed == 10000001
        else {"question": "q", "decides": "wins", "direction": "higher", "stop": "one"}
    )
    stated = launcher.validate_launch("run", [seed], git="abc", **flags)
    folder, manifest = launcher.claim_run(
        tmp_path, "run", [seed], bot="policy", git="abc", stated=stated, limits={"max_decisions": 1}
    )
    path = folder / f"{seed}.jsonl.gz"
    digest = launcher.manifest_digest(folder)
    dest = folder / "manifest.json"
    original_manifest = dest.read_bytes()
    start = episode(seed, bot="policy", record_path=str(path), manifest_sha256=digest, max_decisions=1)
    unpinned = episode(seed, bot="policy", record_path=str(path), max_decisions=1)
    dest.unlink()
    with pytest.raises(BridgeFault, match="manifest"):
        start.reset()
    entry = manifest["starts"][0]
    conds = manifest["conditions"]
    bad_limits = conds["limits"]
    for change in (
        {"starts": [entry | {"git": "abc-dirty"}]},
        {"starts": [{k: v for k, v in entry.items() if k != "git"}]},
        {"starts": [entry | {"seeds": "2-4,7"}]},
        {"conditions": conds | {"salt": 1}},
        {"conditions": conds | {"difficulty": 0}},
        {"conditions": conds | {"advanced": False}},
        {"conditions": conds | {"max_game_hours": 1.0}},
        {"conditions": conds | {"mode": "watch"}},
        {"conditions": conds | {"cheat": True}},
        {"conditions": conds | {"bot": "other-bot"}},
        {"conditions": conds | {"backend": "other"}},
        {"conditions": conds | {"surrender_wins": False}},
        {"conditions": conds | {"prelude_bot": None}},
        {"conditions": conds | {"max_prelude_decisions": 0}},
        {"conditions": conds | {"boost": {"enemy_damage": 1}}},
        {"conditions": conds | {"boundaries": True}},
        {"conditions": conds | {"sounds": True}},
        {"conditions": conds | {"expose_hidden": True}},
        {"conditions": conds | {"limits": {}}},
        {"conditions": conds | {"limits": bad_limits | {"max_decisions": 2}}},
        {"conditions": conds | {"limits": bad_limits | {"stall_limit": 10}}},
        {"conditions": conds | {"limits": bad_limits | {"pause_requests": 50}}},
        {"conditions": conds | {"limits": bad_limits | {"beacon_minutes": 5.0}}},
        {"conditions": conds | {"limits": bad_limits | {"extra": 1}}},
        {"stated": stated | {"training": ""}},
        {"stated": stated | {"direction": "sideways"}},
        {"stated": stated | {"block": [0, 1]}},
        {"stated": None},
    ):
        dest.write_text(json.dumps(manifest | change))
        with pytest.raises(BridgeFault):
            unpinned.reset()
    if seed != 10000001:
        for missing_key in ("question", "decides", "direction", "stop"):
            dest.write_text(json.dumps(manifest | {"stated": {k: v for k, v in stated.items() if k != missing_key}}))
            with pytest.raises(BridgeFault):
                unpinned.reset()
        # Manifest edited after launch to another syntactically valid criterion must still be refused when pinned.
        dest.write_text(json.dumps(manifest | {"stated": stated | {"question": "Edited after launch?"}}))
        with pytest.raises(BridgeFault, match="modified after launch"):
            start.reset()
        # L7: expose_hidden=True is refused on scoring and confirmation seeds.
        dest.write_bytes(original_manifest)
        with pytest.raises(BridgeFault, match="expose_hidden"):
            episode(
                seed, bot="policy", record_path=str(path), manifest_sha256=digest, max_decisions=1, expose_hidden=True
            ).reset()
    dest.write_bytes(original_manifest)
    with pytest.raises(BridgeFault, match="manifest bot mismatch"):
        episode(seed, record_path=str(path), manifest_sha256=digest, max_decisions=1).reset()
    with pytest.raises(BridgeFault, match="record_path"):
        episode(seed, bot="policy", record_path=str(folder / "other.jsonl.gz"), max_decisions=1).reset()
    assert not path.exists()
    # Now play once legitimately and append its summary.
    start.reset()
    start.step(pick(start, "advance_short"))
    assert kinds.ends(path)[1]["seed"] == seed
    launcher.append_summary(folder, path, expected_manifest_sha256=digest)
    record_bytes = path.read_bytes()
    summary_bytes = kinds.summary_file(folder).read_bytes()
    # K3-2: re-playing a summarized or existing record is refused without changing either file.
    with pytest.raises(BridgeFault, match="record already exists"):
        start.reset()
    assert path.read_bytes() == record_bytes
    assert kinds.summary_file(folder).read_bytes() == summary_bytes
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.append_summary(folder, path, expected_manifest_sha256=digest)
    # Even if the record file were removed, the summary line still blocks re-play.
    path.unlink()
    with pytest.raises(BridgeFault, match="already has a summary"):
        start.reset()
    assert not path.exists()


class TwoStepParentBot:
    name, one_request = "synthetic-parent-2", True

    def __init__(self):
        self.orders = iter(
            (
                {"type": "advance_short"},
                {"type": "power", "system": "shields", "amount": 1},
                {"type": "aim_cancel"},
                {"type": "advance_short"},
            )
        )

    def ask(self, _obs, _last):
        return next(self.orders, {"type": "advance_short"})


class ParentBot:
    name, one_request = "synthetic-parent", True

    def __init__(self):
        self.orders = iter(({"type": "advance_short"}, {"type": "power", "system": "shields", "amount": 1}))

    def ask(self, _obs, _last):
        return next(self.orders, {"type": "advance_short"})


class SavedGame(Game):
    opened, closed, on_file = FTLEnv.opened, FTLEnv.closed, FTLEnv.on_file
    branch, roll = FTLEnv.branch, FTLEnv.roll
    mode, fixture, rolled, wrote, wall_in_steps, run_open = FAST, None, (), (), 0, False
    code_fingerprint = "synthetic"

    def __init__(self, defect=None):
        super().__init__()
        self.game = SimpleNamespace(evals=0, conn=None, ok=self.eval_request)
        self.defect = defect

    def eval_request(self, op, code):
        assert op == "eval"
        self.game.evals += 1
        self.raw["rng"] = re.search(r"bridge_set_rng\(0x(\w+)\)", code)[1]
        key = re.search(r"bridge_mix\(0x(\w+)\)", code)
        return {"result": key[1] if key else True}

    def resets(self):
        return {
            "mix": self.rolled[0][2],
            "lost": int(self.defect == "bad resets"),
            "old_generator": False,
            "called": 0,
            "foreign": 0,
            "each": [],
        }

    def reset(self, seed):
        super().reset(seed)
        self.events = []
        self.raw.update(
            seed=seed, rng=f"{(seed * 0x9E3779B97F4A7C15 + 2) % (1 << 64):016x}", difficulty=2, advanced_edition=True
        )
        self.raw["enemy"]["hostile"] = False
        if self.defect == "diverged":
            self.raw["player"]["hull"] -= 1
        return self.current()

    def observe(self):
        return self.current()

    def final(self):
        pass

    def do(self, action, shown, readings):
        super().do(action, shown, readings)
        if self.decision == 1:
            self.raw["enemy"]["hostile"] = True
            self.events.append(self.status(1))
            if self.raw["seed"] == 73:
                self.events.append(outcome(self.frames, "surrender", 1))
        elif self.decision == 2:
            if self.defect == "crash":
                raise GameCrashed("forced branch crash")
            if action["type"] == "aim_cancel":
                return
            if self.raw["seed"] == 73:
                self.raw["enemy"]["hostile"] = False
                self.events.append(self.status(0))
                Surrender.dialog(self, [True])
            else:
                self.events.append(self.status(3))
                self.raw["player"]["destroyed"] = self.raw["seed"] == 72
            if self.defect == "unrolled":
                self.rolled = self.wrote = ()
        elif self.decision == 3:
            if self.raw["seed"] == 73:
                self.events.append(given(self.frames, ship=(1, 0)))
            elif self.raw["enemy"]["hostile"]:
                self.events.append(self.status(3))


def saved_backend(spec):
    from ftlenv.bots import BOTS

    BOTS[ParentBot.name] = ParentBot
    BOTS[TwoStepParentBot.name] = TwoStepParentBot
    env = SavedGame(os.environ.get("CHECK2_SYNTHETIC_FAULT"))
    return _worker.real_backend(spec, env)


class ArmSavedGame(SavedGame):
    """A saved branch whose player ship is destroyed after the fight starts when `lose` is set."""

    def __init__(self, lose):
        super().__init__()
        self.lose = lose

    def do(self, action, shown, readings):
        super().do(action, shown, readings)
        if self.lose and self.decision >= 2:
            self.raw["player"]["destroyed"] = True


def arm_saved_backend(spec):
    """Saved branches where the init-sampled arm always loses and every other arm plays the plain saved game."""
    from ftlenv.bots import BOTS

    BOTS[ParentBot.name] = ParentBot
    BOTS[TwoStepParentBot.name] = TwoStepParentBot
    return _worker.real_backend(spec, ArmSavedGame(spec["bot"] == "init-sampled"))


PARENT_LIMITS = {"pause_requests": 7, "beacon_minutes": 1.0, "max_decisions": 3, "stall_limit": 3}


def saved_parent(tmp_path, monkeypatch, seed, *, name="parent", bot_cls=ParentBot, max_decisions=3):
    from ftlenv.bots import BOTS

    monkeypatch.setitem(BOTS, bot_cls.name, bot_cls)
    limits = PARENT_LIMITS | {"max_decisions": max_decisions}
    parent = tmp_path / name
    parent.mkdir()
    conditions = {
        "backend": "vanilla",
        "bot": bot_cls.name,
        "mode": "fast",
        "cheat": False,
        "salt": 0,
        "difficulty": 2,
        "advanced": True,
        "limits": limits,
        "max_game_hours": 3.0,
    }
    # A native census start always records a closed range, including for a single seed.
    (parent / "manifest.json").write_text(
        json.dumps(
            {
                "conditions": conditions,
                "starts": [{"code": "synthetic", "seeds": f"{seed}-{seed}", "git": "abc", "started": "t"}],
            }
        )
    )
    result = runner.play(SavedGame(), bot_cls(), seed, parent / f"{seed}.jsonl.gz", **limits)
    assert result["outcome"] == "decision_limit", result
    assert launcher.find_fight_starts(parent, [seed]) == {seed: 2}
    return parent


@pytest.mark.parametrize(
    ("seed", "mix", "reason"), [(71, True, "destroyed"), (72, False, "ship_lost"), (73, True, "surrendered")]
)
def test_saved_branch(episode, tmp_path, monkeypatch, seed, mix, reason):
    from scripts import runs

    parent = saved_parent(tmp_path, monkeypatch, seed)
    folder, _ = launcher.claim_run(
        tmp_path,
        "branch",
        [seed],
        bot="policy",
        code="synthetic",
        limits=PARENT_LIMITS,
        expose_hidden=mix,
        parent_dir=parent,
        fight_starts={seed: 2},
        branch_index=0 if mix else 1,
        mix=mix,
    )
    index = 0 if mix else 1
    (spec,) = launcher.make_branch_specs(folder)
    assert (spec.branch.index, spec.branch.mix, spec.expose_hidden) == (index, mix, mix)
    e = episode(
        seed,
        bot=spec.bot,
        branch=spec.branch,
        record_path=spec.record_path,
        manifest_sha256=spec.manifest_sha256,
        expose_hidden=mix,
        backend="test_bridge:saved_backend",
        **PARENT_LIMITS,
    )
    frame, info = e.reset()
    assert (frame.hidden is not None) == mix
    assert info == {
        "decision": 2,
        "fight_number": 1,
        "branch_at": 2,
        "branch_index": index,
        "branch_kind": "mixed" if mix else "once",
        "prelude_sim_frames": 15,
        "sim_frames": 0,
    }
    assert pick(e, "aim_first") >= 0
    _, reward, ended = e.step(pick(e, "advance_short"))
    assert ended["reason"] == reason and reward == (-1 if reason == "ship_lost" else 1)
    path = Path(spec.record_path)
    summary = launcher.append_summary(folder, path)
    assert summary["reached"]["n"] == 2
    kind, mark = kinds.of_record(path)
    import replay

    number = replay.number(seed, 0, 2, index)
    assert (kind, mark["number"]) == ("mixed" if mix else "once", number)
    if mix:
        assert mark["mix"] == summary["resets"]["mix"] == resets.key_of(number)
    else:
        assert "resets" not in summary and "mix" not in mark
    rows = list(kinds.rows(path, take=kinds.BRANCHES))
    source = replay.Parent(parent / path.name)
    prefix = rows[1 : next(i for i, r in enumerate(rows) if r.get("n") == 2)]
    assert replay.digest(prefix) == replay.digest(source.before(2))
    branched = next(r for r in rows if r.get("n") == 2)
    assert branched["raw"]["rng"] == number
    assert branched["asking"] == source.decision(2)["asking"]
    assert branched["asking"]["requests"] == 6 and branched["asking"]["beacon"] == 3585
    run = next(r for r in runs.collect([tmp_path]) if r["folder"] == folder)
    assert not run["disagree"]
    assert any(("MIXED BRANCHES of" if mix else "BRANCHES of") in line for line in runs.describe(run))


@pytest.mark.parametrize(
    ("defect", "failure"),
    [
        ("unrolled", "none was"),
        ("bad resets", "resets not written"),
        ("diverged", "ReplayDiffers"),
        ("crash", "GameCrashed"),
    ],
)
def test_branch_integrity_fault(episode, tmp_path, monkeypatch, defect, failure):
    from learn.bridge import BridgeFault
    from scripts import runs

    seed = 10001
    parent = saved_parent(tmp_path, monkeypatch, seed)
    stated = launcher.validate_launch(
        "faulted", [seed], git="abc", question="Improved?", decides="wins", direction="higher", stop="one"
    )
    folder, _ = launcher.claim_run(
        tmp_path,
        "faulted",
        [seed],
        bot="policy",
        git="abc",
        code="synthetic",
        stated=stated,
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={seed: 2},
    )
    (spec,) = launcher.make_branch_specs(folder)
    path = Path(spec.record_path)
    monkeypatch.setenv("CHECK2_SYNTHETIC_FAULT", defect)
    e = episode(
        seed,
        bot=spec.bot,
        branch=spec.branch,
        record_path=spec.record_path,
        manifest_sha256=spec.manifest_sha256,
        backend="test_bridge:saved_backend",
        **PARENT_LIMITS,
    )
    with pytest.raises(BridgeFault, match=failure):
        e.reset()
        e.step(pick(e, "advance_short"))
    assert kinds.of_record(path).name == "mixed"
    failed = launcher.append_summary(folder, path, expected_manifest_sha256=spec.manifest_sha256)
    assert failed["outcome"] == "env_failure" and "win" not in failed and "reward" not in failed
    found = next(r for r in runs.collect([tmp_path]) if r["folder"] == folder)
    desc = runs.describe(found)
    assert not found["disagree"] and not any("REFUSED" in line for line in desc)
    assert "  MIXED BRANCHES: 1 runs, not counted among the runs of play: env_failure 1" in desc
    assert any("stated at launch:" in line and "scoring seeds" in line for line in desc)


def test_refuse_modified_parent(tmp_path, monkeypatch):
    import gzip

    from ftlenv.bots import BOTS

    parent = saved_parent(tmp_path, monkeypatch, 71)
    folder, _ = launcher.claim_run(
        tmp_path,
        "modcheck",
        [71],
        bot="policy",
        code="synthetic",
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={71: 2},
    )
    (spec,) = launcher.make_branch_specs(folder)
    path = parent / "71.jsonl.gz"
    rows = list(kinds.rows(path))
    rows[-1]["summary"]["extra"] = True
    with gzip.open(path, "wt") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    import replay

    monkeypatch.setitem(BOTS, ParentBot.name, ParentBot)
    with pytest.raises(replay.Refused, match="digest"):
        _worker.real_backend(spec.to_dict(), SavedGame())
    with pytest.raises(replay.Refused, match="active fight"):
        _worker.real_backend(
            fight.FightSpec(
                71, branch=fight.BranchSpec(str(parent), 0), record_path=spec.record_path, **PARENT_LIMITS
            ).to_dict(),
            SavedGame(),
        )
    assert not Path(spec.record_path).exists()


def test_missing_roll_rejects_score(tmp_path, monkeypatch):
    parent = saved_parent(tmp_path, monkeypatch, 71)
    folder, _ = launcher.claim_run(
        tmp_path,
        "unroll",
        [71],
        bot="policy",
        code="synthetic",
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={71: 2},
    )
    (spec,) = launcher.make_branch_specs(folder)
    game = _worker.real_backend(spec.to_dict(), SavedGame("unrolled"))
    try:
        game.start()
        with pytest.raises(runner.GameError, match="none was"):
            game.step({"type": "advance_short"})
    finally:
        game.close()


def test_reviewer_forgeries_refused(episode, tmp_path, monkeypatch):
    """F5a, F5b, F6, F9, F10 and M11 through the real launcher + BridgeEpisode entry point."""
    replay = launcher._load_replay()

    from learn.bridge import BridgeFault
    from scripts import runs

    seed = 10053
    flags = {"question": "Forgery probe", "decides": "env_failure", "direction": "toward-zero", "stop": "one seed"}
    parent = saved_parent(tmp_path, monkeypatch, seed)

    # F5a: Hard/AE-on counted manifest played under Easy/AE-off or any single mismatched condition.
    stated = launcher.validate_launch("rv-f5", [seed], git="abc", **flags)
    f5, _ = launcher.claim_run(
        tmp_path, "rv-f5", [seed], bot="check2-policy", git="abc", stated=stated, difficulty=2, advanced=True
    )
    pin5 = launcher.manifest_digest(f5)
    for bad in (
        {"difficulty": 0, "advanced": False},
        {"difficulty": 1},
        {"advanced": False},
        {"max_game_hours": 1.0},
        {"max_decisions": 10},
        {"stall_limit": 10},
        {"pause_requests": 10},
        {"beacon_minutes": 1.0},
        {"surrender_wins": False},
        {"prelude_bot": None},
        {"max_prelude_decisions": 0},
        {"bot": "other-policy"},
        {"bot": None},
    ):
        with pytest.raises(BridgeFault, match="manifest"):
            episode(
                seed,
                record_path=str(f5 / f"{seed}.jsonl.gz"),
                manifest_sha256=pin5,
                **({"bot": "check2-policy"} | bad),
            ).reset()
    assert not (f5 / f"{seed}.jsonl.gz").exists()

    # F5b: Easy/AE-off/1h counted manifest branched from a Hard/AE-on/3h parent.
    with pytest.raises(replay.Refused, match="parent condition differs"):
        launcher.claim_run(
            tmp_path,
            "rv-f5b-direct",
            [seed],
            bot="check2-policy",
            git="abc",
            code="synthetic",
            stated=stated,
            difficulty=0,
            advanced=False,
            max_game_hours=1.0,
            limits=PARENT_LIMITS,
            parent_dir=parent,
            fight_starts={seed: 2},
        )
    assert not (tmp_path / "rv-f5b-direct").exists()
    f5b, _ = launcher.claim_run(
        tmp_path,
        "rv-f5b",
        [seed],
        bot="check2-policy",
        git="abc",
        stated=stated,
        difficulty=0,
        advanced=False,
        max_game_hours=1.0,
        limits=PARENT_LIMITS,
    )
    pin5b = launcher.manifest_digest(f5b)
    with pytest.raises(ValueError, match="no branch marks"):
        launcher.make_branch_specs(f5b)
    branch = fight.BranchSpec(str(parent), 2)
    with pytest.raises(BridgeFault, match="manifest difficulty mismatch"):
        episode(
            seed,
            bot="check2-policy",
            difficulty=2,
            advanced=True,
            max_game_hours=3.0,
            branch=branch,
            record_path=str(f5b / f"{seed}.jsonl.gz"),
            manifest_sha256=pin5b,
            backend="test_bridge:saved_backend",
            **PARENT_LIMITS,
        ).reset()
    with pytest.raises(BridgeFault, match="no branch marks"):
        episode(
            seed,
            bot="check2-policy",
            difficulty=0,
            advanced=False,
            max_game_hours=1.0,
            branch=branch,
            record_path=str(f5b / f"{seed}.jsonl.gz"),
            manifest_sha256=pin5b,
            backend="test_bridge:saved_backend",
            **PARENT_LIMITS,
        ).reset()
    assert not (f5b / f"{seed}.jsonl.gz").exists()

    # F6: playing the same branch spec twice refuses the second play before any game, leaving both files intact.
    f6, _ = launcher.claim_run(
        tmp_path,
        "rv-f6",
        [seed],
        bot="check2-policy",
        git="abc",
        code="synthetic",
        stated=stated,
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={seed: 2},
    )
    (spec6,) = launcher.make_branch_specs(f6)
    ep6 = episode(
        seed,
        bot=spec6.bot,
        branch=spec6.branch,
        record_path=spec6.record_path,
        manifest_sha256=spec6.manifest_sha256,
        backend="test_bridge:saved_backend",
        **PARENT_LIMITS,
    )
    ep6.reset()
    ep6.step(pick(ep6, "advance_short"))
    launcher.append_summary(f6, spec6.record_path, expected_manifest_sha256=spec6.manifest_sha256)
    rec6 = Path(spec6.record_path).read_bytes()
    sum6 = kinds.summary_file(f6).read_bytes()
    with pytest.raises(BridgeFault, match="record already exists"):
        ep6.reset()
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.append_summary(f6, spec6.record_path, expected_manifest_sha256=spec6.manifest_sha256)
    assert Path(spec6.record_path).read_bytes() == rec6 and kinds.summary_file(f6).read_bytes() == sum6
    assert len(kinds.summary_file(f6).read_text().splitlines()) == 1

    # F9: game crash counted as env_failure; re-playing the same spec is refused and the faulted record is preserved.
    f9, _ = launcher.claim_run(
        tmp_path,
        "rv-f9",
        [seed],
        bot="check2-policy",
        git="abc",
        code="synthetic",
        stated=stated,
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={seed: 2},
    )
    (spec9,) = launcher.make_branch_specs(f9)
    monkeypatch.setenv("CHECK2_SYNTHETIC_FAULT", "crash")
    ep9 = episode(
        seed,
        bot=spec9.bot,
        branch=spec9.branch,
        record_path=spec9.record_path,
        manifest_sha256=spec9.manifest_sha256,
        backend="test_bridge:saved_backend",
        **PARENT_LIMITS,
    )
    with pytest.raises(BridgeFault, match="GameCrashed"):
        ep9.reset()
        ep9.step(pick(ep9, "advance_short"))
    rec9 = Path(spec9.record_path).read_bytes()
    monkeypatch.delenv("CHECK2_SYNTHETIC_FAULT")
    # Even before append_summary writes summary.jsonl, the existing faulted record file blocks re-play.
    with pytest.raises(BridgeFault, match="record already exists"):
        ep9.reset()
    assert Path(spec9.record_path).read_bytes() == rec9
    launcher.append_summary(f9, spec9.record_path, expected_manifest_sha256=spec9.manifest_sha256)
    sum9 = kinds.summary_file(f9).read_bytes()
    with pytest.raises(BridgeFault, match="record already exists"):
        ep9.reset()
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.append_summary(f9, spec9.record_path, expected_manifest_sha256=spec9.manifest_sha256)
    assert Path(spec9.record_path).read_bytes() == rec9 and kinds.summary_file(f9).read_bytes() == sum9
    assert kinds.ends(spec9.record_path)[1]["outcome"] == "env_failure"
    found9 = next(r for r in runs.collect([tmp_path]) if r["folder"] == f9)
    assert "  MIXED BRANCHES: 1 runs, not counted among the runs of play: env_failure 1" in runs.describe(found9)

    # F10 (L7): scoring branch with expose_hidden=True refused by worker, even under a hand-forged manifest.
    f10, _ = launcher.claim_run(
        tmp_path,
        "rv-f10",
        [seed],
        bot="check2-policy",
        git="abc",
        code="synthetic",
        stated=stated,
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={seed: 2},
    )
    pin10 = launcher.manifest_digest(f10)
    with pytest.raises(BridgeFault, match="refuse expose_hidden"):
        episode(
            seed,
            bot="check2-policy",
            expose_hidden=True,
            branch=branch,
            record_path=str(f10 / f"{seed}.jsonl.gz"),
            manifest_sha256=pin10,
            backend="test_bridge:saved_backend",
            **PARENT_LIMITS,
        ).reset()
    forged10 = tmp_path / "rv-f10-forged"
    forged10.mkdir()
    m10 = json.loads((f10 / "manifest.json").read_text())
    m10["conditions"]["expose_hidden"] = True
    (forged10 / "manifest.json").write_text(json.dumps(m10))
    forged_pin10 = launcher.manifest_digest(forged10)
    with pytest.raises(BridgeFault, match="refuse expose_hidden"):
        episode(
            seed,
            bot="check2-policy",
            expose_hidden=True,
            branch=branch,
            record_path=str(forged10 / f"{seed}.jsonl.gz"),
            manifest_sha256=forged_pin10,
            backend="test_bridge:saved_backend",
            **PARENT_LIMITS,
        ).reset()
    assert not (f10 / f"{seed}.jsonl.gz").exists() and not (forged10 / f"{seed}.jsonl.gz").exists()

    # M11: worker branch_course refuses a present-loop (non-one-request) parent directly.
    present_dir = tmp_path / "present-parent"
    present_dir.mkdir()
    manifest_p = json.loads((parent / "manifest.json").read_text())
    manifest_p["conditions"]["bot"] = "simple-v1"
    (present_dir / "manifest.json").write_text(json.dumps(manifest_p))
    (present_dir / f"{seed}.jsonl.gz").write_bytes((parent / f"{seed}.jsonl.gz").read_bytes())
    with pytest.raises(replay.Refused, match="one-request"):
        _worker.real_backend(
            fight.FightSpec(
                seed,
                bot="check2-policy",
                branch=fight.BranchSpec(str(present_dir), 2),
                record_path=str(f10 / f"{seed}.jsonl.gz"),
                manifest_sha256=pin10,
                **PARENT_LIMITS,
            ).to_dict(),
            SavedGame(),
        )
    assert not (f10 / f"{seed}.jsonl.gz").exists()


def test_branch_manifest_marks_enforced(episode, tmp_path, monkeypatch):
    """Codex PR #32 finding: manifest fixes parent, whole digest, at, index, kind and fresh-vs-branch."""
    from learn.bridge import BridgeFault

    seed = 10053
    flags = {"question": "Branch mark pin", "decides": "wins", "direction": "higher", "stop": "one seed"}
    limits4 = PARENT_LIMITS | {"max_decisions": 4}
    parent_a = saved_parent(tmp_path, monkeypatch, seed, name="parent_a", bot_cls=TwoStepParentBot, max_decisions=4)
    parent_b = saved_parent(tmp_path, monkeypatch, seed, name="parent_b", bot_cls=TwoStepParentBot, max_decisions=4)
    stated = launcher.validate_launch("br-once", [seed], git="abc", **flags)
    folder, manifest = launcher.claim_run(
        tmp_path,
        "br-once",
        [seed],
        bot="check2-policy",
        git="abc",
        code="synthetic",
        stated=stated,
        limits=limits4,
        parent_dir=parent_a,
        fight_starts={seed: 2},
        branch_index=0,
        mix=False,
    )
    pin = launcher.manifest_digest(folder)
    mark = manifest["conditions"]["parent"]["marks"][str(seed)]
    assert (mark["parent"], mark["at"], mark["index"], mark["kind"]) == (str(parent_a.resolve()), 2, 0, "once")
    (spec,) = launcher.make_branch_specs(folder)
    assert (spec.branch.parent_dir, spec.branch.at, spec.branch.index, spec.branch.mix) == (
        str(parent_a.resolve()),
        2,
        0,
        False,
    )
    rec = str(folder / f"{seed}.jsonl.gz")
    # 1. Codex example: mix changed (claimed mix=False, attempted mix=True).
    with pytest.raises(BridgeFault, match="manifest branch kind mismatch"):
        episode(
            seed,
            bot="check2-policy",
            branch=fight.BranchSpec(str(parent_a), 2, index=0, mix=True, expected_parent_whole=mark["whole"]),
            record_path=rec,
            manifest_sha256=pin,
            backend="test_bridge:saved_backend",
            **limits4,
        ).reset()
    # 2. Another live-fight decision at (claimed at=2, attempted at=3).
    with pytest.raises(BridgeFault, match="manifest branch at mismatch"):
        episode(
            seed,
            bot="check2-policy",
            branch=fight.BranchSpec(str(parent_a), 3, index=0, mix=False, expected_parent_whole=mark["whole"]),
            record_path=rec,
            manifest_sha256=pin,
            backend="test_bridge:saved_backend",
            **limits4,
        ).reset()
    # 3. Another branch index (claimed index=0, attempted index=1).
    with pytest.raises(BridgeFault, match="manifest branch index mismatch"):
        episode(
            seed,
            bot="check2-policy",
            branch=fight.BranchSpec(str(parent_a), 2, index=1, mix=False, expected_parent_whole=mark["whole"]),
            record_path=rec,
            manifest_sha256=pin,
            backend="test_bridge:saved_backend",
            **limits4,
        ).reset()
    # 4. Another parent folder with the same seed (even with expected_parent_whole omitted).
    with pytest.raises(BridgeFault, match="branch parent differs from manifest"):
        episode(
            seed,
            bot="check2-policy",
            branch=fight.BranchSpec(str(parent_b), 2, index=0, mix=False),
            record_path=rec,
            manifest_sha256=pin,
            backend="test_bridge:saved_backend",
            **limits4,
        ).reset()
    # 5a. Fresh start under a branch manifest is refused.
    with pytest.raises(BridgeFault, match="fresh start refused"):
        episode(seed, bot="check2-policy", record_path=rec, manifest_sha256=pin, **limits4).reset()
    assert not Path(rec).exists()
    # 5b. Branch spec under a fresh-start manifest is refused (host and worker).
    fresh, _ = launcher.claim_run(
        tmp_path, "fresh-run", [seed], bot="check2-policy", git="abc", code="synthetic", stated=stated, limits=limits4
    )
    fresh_pin = launcher.manifest_digest(fresh)
    with pytest.raises(ValueError, match="no branch marks"):
        launcher.make_branch_specs(fresh)
    with pytest.raises(BridgeFault, match="no branch marks"):
        episode(
            seed,
            bot="check2-policy",
            branch=fight.BranchSpec(str(parent_a), 2, index=0, mix=False, expected_parent_whole=mark["whole"]),
            record_path=str(fresh / f"{seed}.jsonl.gz"),
            manifest_sha256=fresh_pin,
            backend="test_bridge:saved_backend",
            **limits4,
        ).reset()
    assert not (fresh / f"{seed}.jsonl.gz").exists()
    # 6. Playing the manifest-built spec itself succeeds.
    good = episode(
        seed,
        bot=spec.bot,
        branch=spec.branch,
        record_path=spec.record_path,
        manifest_sha256=spec.manifest_sha256,
        backend="test_bridge:saved_backend",
        **limits4,
    )
    good.reset()
    _, _, ended = good.step(pick(good, "advance_short"))
    assert ended["reason"] == "destroyed"


def test_branch_worker_mount(episode):
    parent = ROOT / "env" / "runs" / "saved"
    record = ROOT / "env" / "runs" / "counted" / "1.jsonl.gz"
    e = episode(branch=fight.BranchSpec(str(parent), 3), record_path=str(record))
    assert e._worker_spec() == e.spec.to_dict()
    e.command = ["docker", "exec", "-i", "ftl-learn", "python3"]
    sent = e._worker_spec()
    assert sent["record_path"] == "/env/runs/counted/1.jsonl.gz"
    assert sent["branch"]["parent_dir"] == "/env/runs/saved"
    custom = Path("/custom/checkout/env")
    e2 = episode(
        branch=fight.BranchSpec(str(custom / "runs" / "saved"), 3),
        record_path=str(custom / "runs" / "counted" / "1.jsonl.gz"),
    )
    e2._env_mount = custom
    e2.command = ["docker", "exec", "-i", "ftl-learn", "python3"]
    sent2 = e2._worker_spec()
    assert sent2["record_path"] == "/env/runs/counted/1.jsonl.gz"
    assert sent2["branch"]["parent_dir"] == "/env/runs/saved"


@pytest.mark.parametrize("seed", [1001, 10001])
def test_bridge_refuses_unauthorized_start(episode, seed):
    from learn.bridge import BridgeFault

    with pytest.raises(BridgeFault, match=r"not allocated|record_path"):
        episode(seed).reset()


def test_parent_without_manifest(tmp_path, monkeypatch):
    parent = saved_parent(tmp_path, monkeypatch, 71)
    (parent / "manifest.json").unlink()
    opts = {"max_decisions": 3, "stall_limit": 3, "pause_requests": 7, "beacon_minutes": 1.0}
    replay = launcher._load_replay()
    rec = str(tmp_path / "71.jsonl.gz")
    with pytest.raises(replay.Refused, match="other_code"):
        _worker.real_backend(
            fight.FightSpec(71, branch=fight.BranchSpec(str(parent), 2), record_path=rec, **opts).to_dict(),
            SavedGame(),
        )
    folder, _ = launcher.claim_run(
        tmp_path,
        "unversioned",
        [71],
        bot="policy",
        code="synthetic",
        limits=opts,
        parent_dir=parent,
        fight_starts={71: 2},
        other_code="unversioned fixture",
    )
    (spec,) = launcher.make_branch_specs(folder)
    env = SavedGame()
    game = _worker.real_backend(spec.to_dict(), env)
    try:
        assert game.start()["info"]["decision"] == 2
        assert game.step({"type": "advance_short"})["win"]
    finally:
        game.close()
    mark = kinds.of_record(Path(spec.record_path)).mark
    assert not env.run_open and not mark["confirmed"] and mark["conditions_from"] == "this launch"
    assert mark["other_code"] == {"running": "synthetic", "why": "unversioned fixture"}


@pytest.mark.parametrize(("bot", "draw"), [("uniform-v2", 4), ("one-request-event", None)])
def test_play_bot_shared_fight_path(episode, bot, draw):
    e = episode(41, bot=bot, max_decisions=3)
    frame, _ = e.reset()
    assert frame.hidden is None
    end, reward, info = e.play_bot(draw)
    assert end is None and reward == -1 and info["reason"] == "ship_lost"
    assert info["fight_decisions"] == 1
    assert info["sim_frames"] >= 0


def test_play_bot_refusals(episode):
    from learn.bridge import BridgeFault

    with pytest.raises(ValueError, match="visible-only"):
        episode(41, bot="uniform-v2", expose_hidden=True).send_play_bot()
    for requested, draw in (("one-request-event", None), ("uniform-v2", -1), ("uniform-v2", True)):
        e = episode(41, bot="uniform-v2")
        e.reset()
        e._write({"cmd": "play_bot", "bot": requested, "draw": draw})
        e._awaiting = "play_bot"
        with pytest.raises(BridgeFault):
            e.recv_play_bot()


def test_play_bot_listed_and_manifest_draw(tmp_path, monkeypatch):
    parent = saved_parent(tmp_path, monkeypatch, 71)
    for bot, draw, want_picks in (
        ("one-request-event", None, False),
        ("uniform-v2", 0, True),
        ("uniform-v2", 3, True),
        ("init", None, True),
    ):
        tag = f"br-{bot}-{draw}"
        folder, _ = launcher.claim_run(
            tmp_path,
            tag,
            [71],
            bot=bot,
            code="synthetic",
            limits=PARENT_LIMITS,
            parent_dir=parent,
            fight_starts={71: 2},
            draw=draw,
        )
        (spec,) = launcher.make_branch_specs(folder, code="synthetic")
        game = _worker.real_backend(spec.to_dict(), SavedGame())
        try:
            game.start()
            assert game.asking.picks is want_picks
            if bot == "uniform-v2":
                with pytest.raises(ValueError, match="manifest"):
                    game.play_bot("uniform-v2", draw=draw + 1)
                with pytest.raises(ValueError, match="manifest"):
                    game.play_bot("uniform-v2", draw=None)
        finally:
            game.close()
    # Manifest with uniform-v2 and omitted bot_options implies draw 0; non-zero draw is refused.
    folder, _ = launcher.claim_run(
        tmp_path,
        "br-uni-default",
        [71],
        bot="uniform-v2",
        code="synthetic",
        limits=PARENT_LIMITS,
        parent_dir=parent,
        fight_starts={71: 2},
    )
    (spec,) = launcher.make_branch_specs(folder, code="synthetic")
    game = _worker.real_backend(spec.to_dict(), SavedGame())
    try:
        game.start()
        with pytest.raises(ValueError, match="manifest"):
            game.play_bot("uniform-v2", draw=1)
    finally:
        game.close()
    # Invalid bot_options in manifest are refused before play.
    bad_conds = {
        "backend": "vanilla",
        "mode": "fast",
        "cheat": False,
        "salt": 0,
        "difficulty": 2,
        "advanced": True,
        "max_game_hours": 3.0,
        "limits": PARENT_LIMITS,
        "bot": "init",
        "surrender_wins": True,
        "prelude_bot": "one-request-event",
        "max_prelude_decisions": 500,
    }
    base_spec = fight.FightSpec(1, bot="init", **PARENT_LIMITS).to_dict()
    for bot_name, opts in (
        ("init", {"draw": 0}),
        ("uniform-v2", {"draw": -1}),
        ("uniform-v2", {"draw": True}),
        ("uniform-v2", {"draw": 0, "extra": 1}),
    ):
        with pytest.raises(ValueError, match="bot_options"):
            _worker.check_manifest_conditions(
                bad_conds | {"bot": bot_name, "bot_options": opts}, base_spec | {"bot": bot_name}, "looking"
            )


def test_close_during_training_finishes_compressed_stream(episode, tmp_path):
    path = tmp_path / "41.jsonl.gz"
    e = episode(41, record_path=str(path), expose_hidden=True)
    e.reset()
    e.close()
    first, closing = kinds.ends(path)
    assert first["record"] and closing is None


class RewardGame(Game):
    """Only the game input is synthetic. The streamed worker, mask, fight log and host bridge are real."""

    def __init__(self):
        super().__init__()
        self.case = json.loads(os.environ["CHECK2_REWARD_CASE"])

    def paint(self, when):
        for side, values in self.case.get(when, {}).items():
            if values is None:
                self.raw.pop(side, None)
                continue
            self.raw[side].update(values)
            for field in tuple(values):
                if values[field] == "missing":
                    del self.raw[side][field]

    def reset(self, seed):
        super().reset(seed)
        self.paint("start")
        if self.case["end"] == "prelude_defeat":
            self.raw["enemy"] = None
            self.raw["gameover"] = True
        elif self.case["end"] == "prelude_ship_lost":
            self.raw["enemy"] = None
            self.raw["player"]["destroyed"] = True
        return copy.deepcopy(self.raw)

    def current(self):
        return copy.deepcopy(self.raw)

    def do(self, action, shown, readings):
        terminal = self.case["end"]
        if terminal == "stalled" and self.frames:
            from ftlenv.frame import ActionError

            raise ActionError("synthetic refusal after damage")
        super().do(action, shown, readings)
        self.paint("terminal")
        if terminal == "destroyed":
            self.events.append(self.status(3))
        elif terminal in ("dead_crew", "gotaway"):
            self.events.append(outcome(self.frames, terminal, 1))
        elif terminal == "ship_lost":
            self.raw["player"]["destroyed"] = True
        elif terminal in ("defeat", "switched_at_loss"):
            self.raw["gameover"] = True
            if terminal == "switched_at_loss":
                self.events.append(status(self.frames, 2, 1))
        elif terminal == "jumped_away":
            self.events.append(jump(self.frames, 1))
        elif terminal == "enemy_gone":
            self.events.append(status(self.frames, 2, 1))
        elif terminal == "removed":
            self.events.append(status(self.frames, 1, 3, enemy_hull=1))
        elif terminal == "run_ended":
            self.raw.update(victory=True, gameover=True)


def reward_backend(spec):
    return sys.modules["__main__"].real_backend(spec, RewardGame())


def reward_episode(episode, monkeypatch, end, *, start=None, terminal=None, **opts):
    from learn import bridge

    # Register the streamed code as __main__ so the synthetic game can use its real backend.
    monkeypatch.setattr(bridge, "BOOTSTRAP", bridge.BOOTSTRAP.replace("{'__name__': '__main__'}", "globals()"))
    monkeypatch.setenv("CHECK2_REWARD_CASE", json.dumps({"end": end, "start": start or {}, "terminal": terminal or {}}))
    limits = {
        "decision_limit": {"max_decisions": 1},
        "stalled": {"stall_limit": 1},
        "out_of_limit:beacon": {"beacon_minutes": 15 / 3600},
        "out_of_limit:run": {"max_game_hours": (state(1)["sim_time"] * 60 + 15) / 216000},
    }
    return episode(1, backend="test_bridge:reward_backend", **limits.get(end, {}), **opts)


def play_reward(e):
    frame, info = e.reset()
    while frame is not None:
        frame, reward, info = e.step(pick(e, "advance_short"))
        if frame is None:
            return reward, info
    pytest.fail(f"expected a fight, got {info}")


@pytest.mark.parametrize(
    ("reason", "side", "start", "end", "expected"),
    [
        ("destroyed", "player", 24, 18, 0.9),
        ("dead_crew", "player", 12, 24, 1.0),
        ("ship_lost", "enemy", 30, 0, -0.5),
        ("defeat", "enemy", 24, 15, -0.85),
        ("defeat", "enemy", 12, 24, -1.0),
    ],
)
def test_visible_hull_reward(episode, monkeypatch, reason, side, start, end, expected):
    from test_probes import number

    terminal = {side: {"hull": end}}
    if side == "player":
        terminal["enemy"] = None  # At an enemy's destruction frame a target is no longer required.
    e = reward_episode(episode, monkeypatch, reason, start={side: {"hull": start}}, terminal=terminal)
    reward, info = play_reward(e)
    assert info["reason"] == reason and info["win"] is (side == "player")
    assert number(reward, "terminal hull reward") == expected


@pytest.mark.parametrize("reason", [*_worker.TIMEOUT_OR_JUMP, "gotaway"])
def test_flat_reward_after_damage(episode, monkeypatch, reason, tmp_path):
    from test_probes import number

    from learn.check2_runner import recorded_win

    path = tmp_path / "fight.jsonl.gz"
    e = reward_episode(episode, monkeypatch, reason, terminal={"enemy": {"hull": 1}}, record_path=str(path))
    reward, info = play_reward(e)
    expected = 0.0 if reason == "gotaway" else -1.0
    assert number(reward, "terminal reward after enemy damage") == expected
    row = list(kinds.rows(path))[-1]["summary"]
    assert info["reason"] == row["outcome"] == reason
    assert number(row["reward"], "recorded reward") == expected and recorded_win(row) is False


@pytest.mark.parametrize(
    ("reason", "forged"),
    [
        *((r, -0.75) for r in _worker.TIMEOUT_OR_JUMP),
        ("jumped_away", 0.0),
        ("jumped_away", -0.5),
        ("no_fight:prelude_limit", -0.75),
        ("no_fight:prelude_limit", -1.0),
        ("no_fight:prelude_limit", 0.0),
        ("gotaway", 0.1),
        ("gotaway", -0.1),
        ("gotaway", -0.0),
        ("destroyed", -1.0),
        ("destroyed", 0.49),
        ("ship_lost", -0.49),
        ("defeat", -1.1),
        ("destroyed", True),
        ("destroyed", "1"),
        ("destroyed", None),
        ("destroyed", float("nan")),
        ("destroyed", float("inf")),
        ("destroyed", float("-inf")),
        ("step", 0.1),
        ("step", False),
        ("step", -0.0),
    ],
)
def test_refuse_forged_wire_reward(episode, monkeypatch, reason, forged):
    from learn import bridge

    read = bridge.BridgeEpisode._readline
    observed = []

    def forge(self):
        msg = read(self)
        if (msg["type"] == "done" and msg["reason"] == reason) or (msg["type"] == reason == "step"):
            observed.append(msg["reward"])
            msg["reward"] = forged
        return msg

    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", forge)
    e = (
        episode(52, max_prelude_decisions=0)
        if reason == "no_fight:prelude_limit"
        else reward_episode(episode, monkeypatch, reason, terminal={"enemy": {"hull": 1}})
    )
    try:
        if reason in ("no_fight:prelude_limit", "step"):
            e.reset()
        else:
            play_reward(e)
    except bridge.BridgeFault as exc:
        assert exc.error == "InvalidReply" and len(observed) == 1
    else:
        pytest.fail(f"accepted forged {reason} reward {forged!r}")


@pytest.mark.parametrize(
    ("when", "side", "changes"),
    [
        ("start", "player", {"hull": "missing"}),
        ("start", "enemy", {"max_hull": None}),
        ("start", "enemy", {"hull": False}),
        ("start", "enemy", {"max_hull": "30"}),
        ("start", "enemy", {"max_hull": 0}),
        ("terminal", "player", {"hull": False}),
        ("terminal", "player", {"hull": float("nan")}),
        ("terminal", "enemy", {"max_hull": -1}),
        ("terminal", "enemy", {"hull": float("nan")}),
        ("terminal", "enemy", {"hull": float("inf")}),
        ("terminal", "enemy", {"hull": float("-inf")}),
        ("terminal", "enemy", {"hull": -2}),
        ("terminal", "enemy", {"hull": -2, "destroyed": 1}),
        ("terminal", "enemy", {"hull": 31}),
        ("terminal", "enemy", {"hull": "missing"}),
        ("terminal", "enemy", None),
    ],
)
def test_hull_read_fault(episode, monkeypatch, tmp_path, when, side, changes):
    from learn.bridge import BridgeFault

    path = tmp_path / "fault.jsonl.gz"
    e = reward_episode(episode, monkeypatch, "defeat", **{when: {side: changes}}, record_path=str(path))
    with pytest.raises(BridgeFault, match=r"visible|hull"):
        play_reward(e)
    row = list(kinds.rows(path))[-1]["summary"]
    assert row["outcome"] == "env_failure" and "reward" not in row


def test_hidden_field_cannot_change_reward(episode, monkeypatch):
    from test_probes import number

    rewards = []
    for secret in (3, 27):
        e = reward_episode(
            episode, monkeypatch, "defeat", terminal={"enemy": {"evasion": secret, "hull": 15}}, expose_hidden=True
        )
        reward, _ = play_reward(e)
        rewards.append(number(reward, "reward at fixed visible hull"))
    assert rewards == [-0.75, -0.75]


def test_win_count_is_independent_of_hull_credit(episode, monkeypatch):
    from test_probes import number

    from learn import check2

    e = reward_episode(episode, monkeypatch, "destroyed", terminal={"player": {"hull": 15}})
    result = check2.evaluate_episode(net_for(e), e)
    assert result.win is True and number(result.reward, "evaluated reward") == 0.75


def test_worker_reward_view_refuses_hidden_read(episode, monkeypatch, tmp_path):
    from learn import bridge

    # Place a forbidden read inside the actual streamed reward calculation, keeping its real caller.
    old = "end, end_maximum = visible_hull(end_obs, side)"
    assert bridge._SOURCE.count(old) == 1
    monkeypatch.setattr(bridge, "_SOURCE", bridge._SOURCE.replace(old, old + '\n    end = end_obs[side]["evasion"]'))
    path = tmp_path / "guard.jsonl.gz"
    e = reward_episode(episode, monkeypatch, "defeat", terminal={"enemy": {"evasion": 12}}, record_path=str(path))
    try:
        play_reward(e)
    except bridge.BridgeFault as exc:
        assert exc.error == "KeyError" and "evasion" in exc.detail
    else:
        pytest.fail("reward read hidden enemy evasion")
    row = list(kinds.rows(path))[-1]["summary"]
    assert row["outcome"] == "env_failure" and row["ended_as"] == "defeat" and "reward" not in row


@pytest.mark.parametrize("reason", ["enemy_gone", "removed", "run_ended", "switched_at_loss"])
def test_unscored_terminal_record(episode, monkeypatch, reason, tmp_path):
    from learn.bridge import BridgeFault

    path = tmp_path / "refused.jsonl.gz"
    e = reward_episode(episode, monkeypatch, reason, record_path=str(path))
    with pytest.raises(BridgeFault, match=reason if reason != "switched_at_loss" else "opponent changed"):
        play_reward(e)
    row = list(kinds.rows(path))[-1]["summary"]
    assert row["ended_as"] == ("defeat" if reason == "switched_at_loss" else reason)
    assert row["outcome"] == "env_failure" and "reward" not in row


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [("prelude_defeat", "no_fight:defeat"), ("prelude_ship_lost", "no_fight:ship_lost")],
)
def test_prelude_defeat_exits_cleanly_as_unstarted(episode, monkeypatch, tmp_path, case, expected_reason):
    import torch

    from learn import bridge
    from learn.check2_collect import PersistentCollector
    from learn.check2_runner import recorded_win

    path = tmp_path / f"{case}.jsonl.gz"
    seen_wire_rewards = []
    orig_read = bridge.BridgeEpisode._readline

    def spy_read(self):
        msg = orig_read(self)
        if msg["type"] == "done" and msg["reason"] == expected_reason:
            seen_wire_rewards.append(msg["reward"])
        return msg

    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", spy_read)
    e = reward_episode(episode, monkeypatch, case, record_path=str(path))
    frame, info = e.reset()
    assert frame is None and info["win"] is False and info["reason"] == expected_reason
    assert seen_wire_rewards == [None]
    row = list(kinds.rows(path))[-1]["summary"]
    assert row["outcome"] == expected_reason and row["win"] is False
    assert "reward" not in row and "reward_version" not in row
    with pytest.raises(ValueError):
        recorded_win(row)

    # PersistentCollector accounts prelude defeat as unstarted and advances to the next live seed without faulting.
    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", orig_read)
    done_seeds = []

    def make(seed):
        if seed == 100:
            return reward_episode(episode, monkeypatch, case, expose_hidden=True)
        return episode(1, max_decisions=1, expose_hidden=True)

    probe = episode(1, max_decisions=1, expose_hidden=True)
    net = net_for(probe)
    probe.close()
    with PersistentCollector(
        make, [100, 101], 1, torch.Generator().manual_seed(7), on_episode_done=lambda s: done_seeds.append(s.seed)
    ) as collector:
        batch = collector.collect(net, 1)
    assert batch.unstarted == 1 and batch.start_reasons == (expected_reason,) and batch.completed == 1
    assert len(done_seeds) == 2


def test_refuse_no_fight_reason_after_policy_decision(episode, monkeypatch):
    from learn import bridge

    orig_read = bridge.BridgeEpisode._readline

    def forge_step_no_fight(self):
        msg = orig_read(self)
        if msg["type"] == "done":
            msg["reason"] = "no_fight:defeat"
            msg["win"] = False
            msg["reward"] = None
        return msg

    monkeypatch.setattr(bridge.BridgeEpisode, "_readline", forge_step_no_fight)
    e = reward_episode(episode, monkeypatch, "defeat")
    with pytest.raises(bridge.BridgeFault) as exc:
        play_reward(e)
    assert exc.value.error == "InvalidReply"


@pytest.mark.parametrize(
    ("reason", "start_hull", "end_hull", "expected"),
    [
        ("ship_lost", 30, -2, -0.5),
        ("defeat", 18, -2, -0.7),
    ],
)
def test_simultaneous_kill_overkill_clamped_to_zero(episode, monkeypatch, reason, start_hull, end_hull, expected):
    from test_probes import number

    e = reward_episode(
        episode,
        monkeypatch,
        reason,
        start={"enemy": {"hull": start_hull}},
        terminal={"enemy": {"hull": end_hull, "destroyed": True}},
    )
    reward, info = play_reward(e)
    assert info["reason"] == reason and info["win"] is False
    assert number(reward, "simultaneous kill loss reward") == pytest.approx(expected)


@pytest.mark.parametrize("persistent", [False, True])
def test_signed_targets_and_errors(episode, persistent):
    import torch
    from test_probes import number

    from learn import check2, ppo
    from learn.check2_collect import PersistentCollector

    e = episode(1, max_decisions=1, expose_hidden=True)
    net = net_for(e)
    frame, _ = e.reset()
    a = number(ppo.expected(net, frame), "visible estimate")
    b = number(ppo.graded(net, frame), "training estimate")
    draws = torch.Generator().manual_seed(5)
    if persistent:
        with PersistentCollector(lambda _seed: e, [1], 1, draws, on_episode_done=lambda _: None) as collector:
            batch = collector.collect(net, 1)
    else:
        batch = check2.collect_paired_batch(net, [e], decisions=1, horizon=1, draws=draws)
    assert batch.completed == 1 and batch.wins == 0
    for tensor in (batch.rewards, batch.target_a, batch.target_b):
        assert number(tensor.item(), "one-step terminal target") == pytest.approx(-1.0)
    assert number(batch.estimate_a_mse, "A mean squared error") == pytest.approx((-1 - a) ** 2)
    assert number(batch.estimate_b_mse, "B mean squared error") == pytest.approx((-1 - b) ** 2)
