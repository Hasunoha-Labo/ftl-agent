"""Host side of a single fresh game worker. Keep each episode in a with block during collection."""

import contextlib
import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from learn import encode, fullgame_value, strict_json
from learn._worker import check_reward, check_unstarted, valid_reward
from learn.fight import FULLGAME_HIDDEN_WIDTH, HIDDEN_WIDTH, FullGameSpec
from learn.fullgame_score import require_play_summary

BOOTSTRAP = "import sys; n = int(sys.stdin.readline()); exec(sys.stdin.read(n), {'__name__': '__main__'})"
_SOURCE = Path(__file__).with_name("_worker.py").read_text(encoding="utf-8")
if not _SOURCE.isascii():
    raise RuntimeError("_worker.py must be ASCII for locale-independent streaming")


def worker_command(python_cmd):
    return [*python_cmd, "-u", "-c", BOOTSTRAP]


def docker_command(container, *, context=None):
    return ["docker", *(["--context", context] if context else []), "exec", "-i", container, "python3"]


def default_docker_command(*, container=None, context=None):
    if container is None:
        container = os.environ.get("FTL_CONTAINER") or "ftldev"
    if context is None:
        context = os.environ.get("FTL_DOCKER_CONTEXT", "colima-ftl" if sys.platform == "darwin" else "") or None
    return docker_command(container, context=context)


def local_command():
    return [sys.executable]


class BridgeFault(RuntimeError):
    def __init__(self, error, detail, seed=None, doors=None):
        super().__init__(f"{error} (seed {seed}): {detail}")
        self.error, self.detail, self.seed, self.doors = error, detail, seed, doors


class BridgeEpisode:
    def __init__(
        self,
        spec,
        bundle,
        *,
        python_cmd=None,
        schema=None,
        backend=None,
        timeout_s=240,
        env_mount=None,
        directional_airlocks=False,
    ):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        self.spec, self.bundle, self.backend = spec, bundle, backend
        self.command = worker_command(default_docker_command() if python_cmd is None else python_cmd)
        self.fullgame = isinstance(spec, FullGameSpec)
        if directional_airlocks and not self.fullgame:
            raise ValueError("directional airlocks require a full-game episode")
        self._directional_airlocks = directional_airlocks
        self._schema = schema or encode.schema(bundle, hidden=FULLGAME_HIDDEN_WIDTH if self.fullgame else HIDDEN_WIDTH)
        if self.fullgame and self._schema.hidden != FULLGAME_HIDDEN_WIDTH:
            raise ValueError("full-game schema requires enemy presence and 26 enemy values")
        self._env_mount = Path(env_mount).resolve() if env_mount is not None else None
        self.timeout_s = timeout_s
        self._proc = self._awaiting = None
        self._combat = self._last_offer = self._prev_drone_parts = self._bouts = None
        self._survival_bouts = self._macro_segments = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _signal_worker(self, proc, sig, fallback):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            fallback()

    def close(self):
        proc, self._proc = self._proc, None
        self._awaiting = None
        if proc is None:
            return
        with contextlib.suppress(OSError):
            proc.stdin.write(b'{"cmd":"close"}\n')
            proc.stdin.flush()
        with contextlib.suppress(OSError):
            proc.stdin.close()  # EOF lets the container worker close its own game.
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._signal_worker(proc, signal.SIGTERM, proc.terminate)
            try:
                proc.wait(timeout=6)  # The game closes its display with a four-second deadline.
            except subprocess.TimeoutExpired:
                self._signal_worker(proc, signal.SIGKILL, proc.kill)
                proc.wait()
        finally:
            proc.stdout.close()

    def _write(self, message):
        self._proc.stdin.write((json.dumps(message) + "\n").encode())
        self._proc.stdin.flush()

    def _worker_spec(self):
        spec = self.spec.to_dict()
        if self.fullgame:
            spec["prices"] = fullgame_value.price_table(self.bundle)
        if Path(self.command[0]).name == "docker":
            # A lane mounts its env/ directory at /env in the game container.
            mounted = self._env_mount or (Path(__file__).resolve().parents[1] / "env")

            def on_mount(value):
                path = Path(value).resolve()
                return str(Path("/env") / path.relative_to(mounted)) if path.is_relative_to(mounted) else value

            if spec["record_path"]:
                spec["record_path"] = on_mount(spec["record_path"])
            if spec["branch"]:
                spec["branch"]["parent_dir"] = on_mount(spec["branch"]["parent_dir"])
        return spec

    def send_reset(self):
        self.close()
        self._history = encode.initial_history()
        self._chosen = self._last_index = self._last_offers = None
        self._combat = self._last_offer = self._prev_drone_parts = self._bouts = None
        self._survival_bouts = self._macro_segments = None
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
            source = _SOURCE
            if self.fullgame:
                value_source = Path(fullgame_value.__file__).read_text(encoding="ascii")
                source = (
                    "import sys, types\n"
                    "m = sys.modules['fullgame_value'] = types.ModuleType('fullgame_value')\n"
                    f"exec({value_source!r}, m.__dict__)\n"
                ) + source
                self._voyage = fullgame_value.Voyage(fullgame_value.price_table(self.bundle))
                self._bouts = fullgame_value.BoutTracker()
                self._survival_bouts = fullgame_value.SurvivalBoutTracker(track_o2=True)
                self._macro_segments = fullgame_value.MacroSegmentTracker()
            self._proc.stdin.write(f"{len(source)}\n{source}".encode())
            self._write({"cmd": "start", "spec": self._worker_spec(), "backend": self.backend})
            self._awaiting = "reset"
        except OSError as exc:
            self.close()
            raise BridgeFault(type(exc).__name__, str(exc), self.spec.seed) from exc

    def reset(self):
        self.send_reset()
        return self.recv_reset()

    def recv_reset(self):
        frame, _, info = self._receive("reset")
        return frame, info

    def step(self, pick):
        self.send_step(pick)
        return self.recv_step()

    def send_step(self, pick):
        if self._proc is None or self._awaiting:
            raise RuntimeError("step requires a current decision")
        if type(pick) is not int or not 0 <= pick < len(self._last_offers):
            self.close()
            raise BridgeFault("InvalidPick", repr(pick), self.spec.seed)
        if self.fullgame:
            offer = self._last_offers[pick]
            self._last_offer = offer
            self._prev_drone_parts = self._obs["player"]["drone_parts"]
            self._combat = fullgame_value.combat_decision(self._obs, offer)
            self._voyage.choosing(self._obs, offer)
        self._chosen = encode.chosen_triple(self._last_index, self._last_offers[pick])
        try:
            self._write({"cmd": "step", "pick": pick})
            self._awaiting = "step"
        except OSError as exc:
            self.close()
            raise BridgeFault(type(exc).__name__, str(exc), self.spec.seed) from exc

    def send_play_bot(self, draw=None):
        if self.fullgame:
            raise ValueError("full-game policy must play from decision zero")
        if self.spec.expose_hidden:
            raise ValueError("reference evaluation requires visible-only spec")
        if self._proc is None or self._awaiting:
            raise RuntimeError("play_bot requires a current decision")
        try:
            self._write({"cmd": "play_bot", "bot": self.spec.bot, "draw": draw})
            self._awaiting = "play_bot"
        except OSError as exc:
            self.close()
            raise BridgeFault(type(exc).__name__, str(exc), self.spec.seed) from exc

    def recv_play_bot(self):
        return self._receive("play_bot")

    def play_bot(self, draw=None):
        self.send_play_bot(draw)
        return self.recv_play_bot()

    def recv_step(self):
        return self._receive("step")

    def _readline(self):
        chunks = bytearray()
        self._blocked_seconds = 0.0
        deadline = time.monotonic() + self.timeout_s
        with selectors.DefaultSelector() as selector:
            selector.register(self._proc.stdout, selectors.EVENT_READ)
            while not chunks.endswith(b"\n"):
                start = time.monotonic()
                remaining = deadline - start
                if remaining <= 0 or not selector.select(remaining):
                    raise BridgeFault("WorkerTimeout", "incomplete worker reply", self.spec.seed)
                self._blocked_seconds += time.monotonic() - start
                part = os.read(self._proc.stdout.fileno(), 65536)
                if not part:
                    raise BridgeFault("WorkerEOF", "worker closed stdout before a complete reply", self.spec.seed)
                chunks.extend(part)
        return strict_json.loads(chunks) if self.fullgame else json.loads(chunks)

    def _hidden(self, payload):
        bound = float(np.finfo(np.float32).max)
        if (
            not isinstance(payload, list)
            or len(payload) != self._schema.hidden
            or not all(type(x) in (float, int) and -bound <= x <= bound for x in payload)
        ):
            raise BridgeFault("InvalidHidden", "expected one finite float32 per hidden field", self.spec.seed)
        if self.fullgame:
            present = self._obs["enemy"] is not None
            if payload[0] != int(present) or (not present and any(payload[1:])):
                raise BridgeFault("InvalidHidden", "enemy vector disagrees with visible presence", self.spec.seed)
        return np.asarray(payload, dtype=np.float32)

    def _validate_terminal_hulls(self, info, reason, accepted, sim_frames):
        if "terminal_player_hull" not in info or "terminal_enemy_hull" not in info:
            raise ValueError("missing terminal hull readings")
        p_hull, e_hull = info["terminal_player_hull"], info["terminal_enemy_hull"]
        if reason == "game froze":
            if p_hull is not None or e_hull is not None:
                raise ValueError("frozen full-game outcome cannot carry terminal hulls")
            return p_hull, e_hull
        p_before = fullgame_value.pos_int(self._obs["player"]["hull"])
        p_max = fullgame_value.pos_int(self._obs["player"]["max_hull"])
        vital = self._voyage.previous - self._voyage.previous_non_vital
        if p_before > p_max or vital < 2 * p_before:
            raise ValueError("pre-terminal vital breakdown disagrees with visible player hull")
        if type(p_hull) is not int or not 0 <= p_hull <= p_max:
            raise ValueError("invalid terminal player hull")
        if reason in ("stalled", "out_of_limit:beacon", "out_of_limit:run") and p_hull < 1:
            raise ValueError("non-defeat timeout or stall requires positive terminal player hull")
        if not accepted and sim_frames == 0 and p_hull != p_before:
            raise ValueError("refused zero-frame action changed terminal player hull")
        if e_hull is not None and (type(e_hull) is not int or e_hull < 0):
            raise ValueError("invalid terminal enemy hull")
        action_type = self._last_offer["type"]
        cur = self._bouts.open_bout
        if cur is not None and cur["has_ship"] and not (accepted and action_type in ("jump", "next_sector")):
            if reason == "defeat" and e_hull is None:
                raise ValueError("missing terminal enemy hull for active ship defeat")
            if e_hull is not None and action_type != "choose" and e_hull > cur["e_max_hull"]:
                raise ValueError("terminal enemy hull exceeds active opponent max_hull")
        elif (
            self._obs["enemy"] is not None
            and e_hull is not None
            and action_type not in ("jump", "next_sector", "choose")
        ):
            en = self._obs["enemy"]
            if type(en["destroyed"]) is not bool:
                raise ValueError("invalid visible enemy destroyed flag")
            if en["destroyed"]:
                fullgame_value.natural(en["max_hull"])
                if e_hull > 0:
                    raise ValueError("terminal enemy hull exceeds visible destroyed enemy")
            elif e_hull > fullgame_value.pos_int(en["max_hull"]):
                raise ValueError("terminal enemy hull exceeds visible enemy max_hull")
        if not accepted and sim_frames == 0:
            en = self._obs["enemy"]
            if en is None:
                expected_e = None
            else:
                if type(en["destroyed"]) is not bool:
                    raise ValueError("invalid visible enemy destroyed flag")
                expected_e = 0 if en["destroyed"] else max(0, fullgame_value.signed_int(en["hull"]))
            if e_hull != expected_e:
                raise ValueError("refused zero-frame action changed terminal enemy hull")
        return p_hull, e_hull

    def _validate_terminal_crew(self, info, reason, accepted, sim_frames):
        if "terminal_crew_count" not in info or "terminal_crew_hp" not in info:
            raise ValueError("missing terminal crew readings")
        crew_count, crew_hp = info["terminal_crew_count"], info["terminal_crew_hp"]
        if reason == "game froze":
            if crew_count is not None or crew_hp is not None:
                raise ValueError("frozen full-game outcome cannot carry terminal crew")
            return crew_count, crew_hp
        fullgame_value.validate_crew_hp_pair(crew_count, crew_hp)
        if not accepted and sim_frames == 0:
            expected_crew, expected_crew_hp = fullgame_value.visible_crew_hp(self._obs)
            if (crew_count, crew_hp) != (expected_crew, expected_crew_hp):
                raise ValueError("refused zero-frame action changed terminal crew")
        return crew_count, crew_hp

    def _validate_terminal_o2(self, info, reason, accepted, sim_frames):
        if "terminal_ship_o2" not in info or "terminal_o2_down" not in info:
            raise ValueError("missing terminal O2 readings")
        ship_o2, o2_down = info["terminal_ship_o2"], info["terminal_o2_down"]
        if reason == "game froze":
            if ship_o2 is not None or o2_down is not None:
                raise ValueError("frozen full-game outcome cannot carry terminal O2")
            return ship_o2, o2_down
        if type(ship_o2) is not int or not 0 <= ship_o2 <= 100 or type(o2_down) is not bool:
            raise ValueError("invalid terminal O2 state")
        if not accepted and sim_frames == 0:
            expected_o2, expected_down = fullgame_value.visible_o2_state(self._obs)
            if (ship_o2, o2_down) != (expected_o2, expected_down):
                raise ValueError("refused zero-frame action changed terminal O2")
        return ship_o2, o2_down

    def _verify_fullgame_done(self, msg, reward):
        reason = msg["reason"]
        if msg["win"] is not (reason == "victory") or msg["obs"] is not None:
            raise ValueError("invalid full-game outcome")
        info = msg["info"]
        if (
            fullgame_value.natural(info.get("ship_value")) != self._voyage.previous
            or fullgame_value.natural(info.get("non_vital")) != self._voyage.previous_non_vital
            or fullgame_value.natural(info.get("equipment_value")) != self._voyage.previous_equipment
            or fullgame_value.natural(info.get("fuel")) != self._voyage.previous_fuel
            or fullgame_value.natural(info.get("repair_credit")) != self._voyage.repair_credit
            or fullgame_value.natural(info.get("crew_credit")) != self._voyage.crew_credit
            or fullgame_value.natural(info.get("missile_credit")) != self._voyage.missile_credit
            or fullgame_value.natural(info.get("shield_bubble_credit")) != self._voyage.shield_bubble_credit
            or self._voyage.previous_equipment > self._voyage.previous_non_vital
            or self._voyage.previous - self._voyage.previous_non_vital < 2
        ):
            raise ValueError("worker terminal breakdown differs from visible episode history")
        p_hull, e_hull = self._validate_terminal_hulls(info, reason, info["accepted"], msg["sim_frames"])
        crew_count, crew_hp = self._validate_terminal_crew(info, reason, info["accepted"], msg["sim_frames"])
        ship_o2, o2_down = self._validate_terminal_o2(info, reason, info["accepted"], msg["sim_frames"])
        self._voyage.observe_pause(info["requests_left"])
        summary = info["summary"]
        require_play_summary(summary)
        if summary["sectors"] != self._voyage.sectors or summary["pause_hits"] != self._voyage.pause_hits:
            raise ValueError("worker scorecard differs from visible episode history")
        expected = fullgame_value.shaped(self._voyage.previous, outcome=reason)
        if reward != expected:
            raise ValueError("full-game reward differs from visible value change")
        expected_bouts = self._bouts.finish(
            self._last_offer,
            info["accepted"],
            reason,
            terminal_player_hull=p_hull,
            terminal_enemy_hull=e_hull,
        )
        worker_bouts = info.get("bouts")
        fullgame_value.validate_bouts(worker_bouts, self._bouts._state_combat)
        if not fullgame_value.bouts_equal(worker_bouts, expected_bouts):
            raise ValueError("worker bouts differ from visible episode history")
        expected_survival = self._survival_bouts.finish(
            self._last_offer,
            info["accepted"],
            reason,
            terminal_player_hull=p_hull,
            terminal_enemy_hull=e_hull,
            terminal_crew_count=crew_count,
            terminal_crew_hp=crew_hp,
            terminal_ship_o2=ship_o2,
            terminal_o2_down=o2_down,
        )
        worker_survival = info.get("survival_bouts")
        fullgame_value.validate_survival_bouts(worker_survival, self._survival_bouts._state_combat)
        if not fullgame_value.survival_bouts_equal(worker_survival, expected_survival):
            raise ValueError("worker survival bouts differ from visible episode history")
        worker_bout_o2 = info.get("survival_bout_o2")
        fullgame_value.validate_survival_bout_o2(worker_bout_o2, self._survival_bouts.bouts)
        if not fullgame_value.survival_bout_o2_equal(worker_bout_o2, self._survival_bouts.bout_o2):
            raise ValueError("worker survival bout O2 differs from visible episode history")
        expected_segments = self._macro_segments.finish(
            reason,
            terminal_crew_count=crew_count,
            terminal_crew_hp=crew_hp,
        )
        worker_segments = info.get("macro_segments")
        fullgame_value.validate_macro_segments(worker_segments, self._macro_segments._state_combat)
        if not fullgame_value.macro_segments_equal(worker_segments, expected_segments):
            raise ValueError("worker macro segments differ from visible episode history")

    def _verify_fullgame_step(self, msg, phase, reward):
        info = msg["info"]
        fight_number = fullgame_value.natural(info.get("fight_number"))
        next_obs = msg["obs"]
        expected = self._voyage.observe(next_obs, accepted=info["accepted"])
        expected_crew, expected_crew_hp = fullgame_value.visible_crew_hp(next_obs)
        if (
            fullgame_value.natural(info.get("ship_value")) != self._voyage.previous
            or fullgame_value.natural(info.get("non_vital")) != self._voyage.previous_non_vital
            or fullgame_value.natural(info.get("equipment_value")) != self._voyage.previous_equipment
            or fullgame_value.natural(info.get("fuel")) != self._voyage.previous_fuel
            or fullgame_value.natural(info.get("repair_credit")) != self._voyage.repair_credit
            or fullgame_value.natural(info.get("crew_credit")) != self._voyage.crew_credit
            or fullgame_value.natural(info.get("missile_credit")) != self._voyage.missile_credit
            or fullgame_value.natural(info.get("shield_bubble_credit")) != self._voyage.shield_bubble_credit
        ):
            raise ValueError("worker ship value differs from visible episode history")
        if (
            fullgame_value.natural(info.get("crew_count")) != expected_crew
            or fullgame_value.natural(info.get("crew_hp")) != expected_crew_hp
        ):
            raise ValueError("worker crew summary differs from visible observation")
        if reward != expected:
            raise ValueError("full-game reward differs from visible value change")
        self._obs = next_obs
        sector = max(1, len(self._voyage.sectors))
        if phase == "reset":
            self._bouts.observe(self._obs, fight_number)
            self._survival_bouts.observe(self._obs, fight_number)
            self._macro_segments.observe(self._obs, sector)
        else:
            self._bouts.step(self._last_offer, info["accepted"], self._obs, fight_number)
            self._survival_bouts.step(self._last_offer, info["accepted"], self._obs, fight_number)
            self._macro_segments.step(self._obs, sector)

    def _fullgame_reply(self, msg, phase):
        reward = msg["reward"]
        if (
            type(reward) not in (int, float)
            or not math.isfinite(reward)
            or (reward == 0 and math.copysign(1, reward) < 0)
        ):
            raise ValueError("invalid full-game reward")
        if msg["type"] != "done" and not isinstance(msg.get("obs"), dict):
            raise ValueError("missing full-game observation")
        if phase == "reset":
            if msg["type"] != "step" or msg["info"]["ship_value"] != fullgame_value.START_VALUE:
                raise ValueError("missing initial full-game decision")
        elif phase == "step":
            if msg["info"].get("combat") is not self._combat:
                raise ValueError("invalid full-game action classification")
            expected_state_combat = fullgame_value.state_combat(self._obs)
            if msg["info"].get("state_combat") is not expected_state_combat:
                raise ValueError("invalid full-game state combat classification")
            accepted = msg["info"].get("accepted")
            if type(accepted) is not bool or (msg["type"] == "done" and msg["reason"] == "game froze" and accepted):
                raise ValueError("invalid full-game action result")
            spent = (
                msg["type"] != "done"
                and fullgame_value.natural(msg["obs"]["player"]["drone_parts"]) < self._prev_drone_parts
            )
            expected_macro = not self._combat and fullgame_value.macro_commit(
                self._last_offer, accepted, msg["sim_frames"], spent_drone_part=spent
            )
            expected_strategic = not self._combat and fullgame_value.strategic_macro_commit(
                self._last_offer, accepted, spent_drone_part=spent
            )
            expected_state_strategic = not expected_state_combat and fullgame_value.strategic_macro_commit(
                self._last_offer, accepted, spent_drone_part=spent
            )
            if (
                msg["info"].get("macro_commit") is not expected_macro
                or msg["info"].get("strategic_commit") is not expected_strategic
                or msg["info"].get("state_strategic_commit") is not expected_state_strategic
            ):
                raise ValueError("worker commit classification differs from visible episode history")
        else:
            raise ValueError("invalid full-game action classification")
        if msg["type"] == "done":
            self._verify_fullgame_done(msg, reward)
        else:
            self._verify_fullgame_step(msg, phase, reward)

    def _receive(self, phase):
        if self._awaiting != phase:
            raise RuntimeError(f"no pending {phase}")
        self._awaiting = None
        try:
            waiting = time.perf_counter()
            msg = self._readline()
            kind = msg["type"]
            if kind == "fault":
                raise BridgeFault(msg["error"], msg["detail"], msg["seed"], msg["doors"])
            if not self.spec.expose_hidden and msg.get("hidden") is not None:
                raise BridgeFault("HiddenLeak", "evaluation received hidden values", self.spec.seed)
            if type(msg["sim_frames"]) is not int or msg["sim_frames"] < 0:
                raise ValueError("sim_frames must be a nonnegative integer")
            info = dict(msg["info"], sim_frames=msg["sim_frames"])
            args = {"history": self._history, "schema": self._schema, "chosen_action": self._chosen}
            if self.fullgame:
                self._fullgame_reply(msg, phase)
                info.update(
                    worker_tail_wait=self._blocked_seconds,
                    host_encode=time.perf_counter() - waiting - self._blocked_seconds,
                )
            if kind == "done":
                if self.fullgame:
                    self.close()
                    return None, msg["reward"], dict(info, win=msg["win"], reason=msg["reason"])
                if phase == "reset":
                    check_unstarted(msg["reason"], msg["win"], msg["reward"])
                else:
                    check_reward(msg["reason"], msg["win"], msg["reward"], self.spec.surrender_wins)
                if msg["obs"] is not None:
                    self._history = encode.encode_observation(msg["obs"], self.bundle, **args).history
                self.close()
                return None, msg["reward"], dict(info, win=msg["win"], reason=msg["reason"])
            if (
                phase == "play_bot"
                or kind != "step"
                or (not self.fullgame and (not valid_reward(msg["reward"]) or msg["reward"] != 0))
            ):
                raise ValueError(f"unknown worker reply {kind!r}")
            hidden = self._hidden(msg.get("hidden")) if self.spec.expose_hidden else None
            start_encode = time.perf_counter()
            encoded = encode.encode_decision(
                msg["obs"], msg["offers"], self.bundle, directional_airlocks=self._directional_airlocks, **args
            )
            self._history, self._last_index, self._last_offers = encoded.history, encoded.index, encoded.offers
            if self.fullgame:
                info["host_encode"] += time.perf_counter() - start_encode
            return replace(encoded.frame, hidden=hidden), msg["reward"], info
        except BridgeFault:
            self.close()
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.close()
            raise BridgeFault("InvalidReply", str(exc), self.spec.seed) from exc
