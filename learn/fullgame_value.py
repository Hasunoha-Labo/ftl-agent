"""Full-game accounting. All inputs are static blueprint facts or visible decisions.

This module is also streamed into the stdlib-only worker. A clone-bay reservation
is still an owned crew member. Unboxed deployed crew drones are equipment.
"""

import math

START_VALUE = 985
IMMUTABLE_START_VALUE = 678
CLEAR_DEFEAT_CAP = 2585
EQUIP_DEFEAT_CAP = IMMUTABLE_START_VALUE + (CLEAR_DEFEAT_CAP - START_VALUE)
TIMEOUT_PENALTY_SCRAP = START_VALUE - IMMUTABLE_START_VALUE
HEALTH_BAR_MAX = 49
START_FUEL = 16
START_EQUIP_FUEL = IMMUTABLE_START_VALUE + 3 * START_FUEL
EQUIP_FUEL_DEFEAT_CAP = START_EQUIP_FUEL + (CLEAR_DEFEAT_CAP - START_VALUE)
MACRO_ECON_SCALE = 400
MACRO_SECTOR_BONUS = 0.35
MACRO_SURVIVAL_WEIGHT = 0.50
MACRO_TIMEOUT_PENALTY_SCRAP = 100
MACRO_VICTORY_BONUS_SCRAP = 400
MACRO_PACED_ECON_SCALE = 250
MACRO_PACED_SECTOR_BONUS = 0.20
MACRO_PACED_SURVIVAL_WEIGHT = 0.50
MACRO_SPIN_THRESHOLD = 20
MACRO_SPIN_STEP_PENALTY = 0.005
MACRO_SPIN_CAP = 0.30
TACTICAL_SECTOR_BONUS = 0.10
TACTICAL_SPIN_HARD_CAP = 45
PACED_TACTICAL_SECTOR_BONUS = 0.20
COMBAT_SHORT_ADVANCE_FREE = 2
COMBAT_SHORT_ADVANCE_STEP = 0.01
COMBAT_SHORT_ADVANCE_CAP_STEPS = 15
COMBAT_SHORT_ADVANCE_ACTS = frozenset({"advance_short", "advance_frame"})
CREW_CREDIT_CAP = 65
MISSILE_CREDIT_CAP = 6
SHIELD_BUBBLE_CREDIT_STEP = 20
O2_STEP_WEIGHT = 0.0
MACRO_CRITIC_SEG_CAP = 8.0
RETREAT_REWARD_MODES = ("legacy", "survival_ordered")
MACRO_TRUE_PROGRESS_ACTS = frozenset(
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
TACTICAL_PROGRESS_ACTS = MACRO_TRUE_PROGRESS_ACTS | frozenset({"sell", "buy_confirm", "buy_decline", "close"})
PACED_TACTICAL_PROGRESS_ACTS = (MACRO_TRUE_PROGRESS_ACTS - frozenset({"open_map"})) | frozenset(
    {"sell", "buy_confirm", "buy_decline"}
)
SURVIVAL_ECONOMY_PROGRESS_ACTS = PACED_TACTICAL_PROGRESS_ACTS - frozenset({"store_open"})
TACTICAL_READINESS_ACTS = frozenset(
    {"move", "power_up", "weapon_power_on", "advance_short", "advance_medium", "advance_event"}
)
OUTCOMES = ("victory", "defeat", "stalled", "out_of_limit:beacon", "out_of_limit:run", "game froze")
BOUT_OUTCOMES = ("won", "gotaway", "jumped_away", "defeat", "timeout")
BOUT_KEYS = frozenset(
    {
        "start",
        "end",
        "has_ship",
        "fight_number",
        "outcome",
        "c2_reward",
        "p_start_hull",
        "p_max_hull",
        "e_start_hull",
        "e_max_hull",
    }
)
SURVIVAL_BOUT_KEYS = frozenset(
    {
        "start",
        "end",
        "has_ship",
        "fight_number",
        "outcome",
        "survival_reward",
        "p_start_hull",
        "p_max_hull",
        "e_start_hull",
        "e_max_hull",
        "p_start_crew",
        "p_start_crew_hp",
        "p_end_crew",
        "p_end_crew_hp",
    }
)
BOUT_O2_KEYS = frozenset({"end_ship_o2", "end_o2_down"})
_UNSET = object()
MACRO_SEGMENT_END_KINDS = ("next_bout", "next_sector", "victory", "non_combat_defeat", "timeout")
MACRO_SEGMENT_KEYS = frozenset(
    {
        "start",
        "end",
        "sector",
        "end_kind",
        "start_crew",
        "start_crew_hp",
        "start_crew_max_hp",
        "end_crew",
        "end_crew_hp",
        "survival_reward",
    }
)
MACRO_ACTIONS = {
    "store_open",
    "buy",
    "sell",
    "upgrade",
    "upgrade_reactor",
    "open_map",
    "open_sector_map",
    "jump",
    "next_sector",
    "wait",
    "open_leave_crew",
    "leave_crew",
    "distress_signal",
}

# Request wire names (candidates.TYPES). Travel starts with arrive=False;
# opening the star map consumes RNG even if the player closes it immediately.
COMMIT_REQUESTS = {
    "jump",
    "next_sector",
    "wait",
    "open_map",
    "choose",
    "sell",
    "upgrade",
    "upgrade_reactor",
    "dismiss",
    "distress_signal",
    "cloak",
    "battery",
    "lockdown",
    "teleport_target",
    "hacking_target",
    "hacking_pulse",
    "mind_target",
    "mind_target_self",
}
PAUSED_REQUESTS = {
    "advance_frame",
    "advance_short",
    "advance_medium",
    "advance_event",
    "power",
    "weapon_power",
    "drone_power",
    "reorder_weapon",
    "reorder_drone",
    "equip",
    "move",
    "save_stations",
    "return_stations",
    "door",
    "airlock",
    "all_doors",
    "aim",
    "aim_self",
    "aim_first",
    "aim_cancel",
    "hold_fire",
    "teleport_send_arm",
    "teleport_return_arm",
    "hacking_arm",
    "mind_arm",
    "mind_disarm",
    "store_open",
    "open_sector_map",
    "open_leave_crew",
    "close_windows",
}
STRATEGIC_COMMIT_REQUESTS = {
    "jump",
    "next_sector",
    "wait",
    "choose",
    "sell",
    "upgrade",
    "upgrade_reactor",
    "dismiss",
}
NON_STRATEGIC_REQUESTS = PAUSED_REQUESTS | (COMMIT_REQUESTS - STRATEGIC_COMMIT_REQUESTS)


def macro_commit(action, accepted, sim_frames, *, spent_drone_part=False):
    """Classify a noncombat request using only the visible action and its result."""
    if type(accepted) is not bool or type(sim_frames) is not int or sim_frames < 0:
        raise ValueError("invalid macro result")
    kind = action["type"]
    if kind == "buy":
        confirm = action.get("confirm")
        if confirm is not None and type(confirm) is not bool:
            raise ValueError("invalid buy confirm flag")
        commits = confirm is not False
    elif kind == "leave_crew":
        commits = action["leave"]
    elif kind in COMMIT_REQUESTS:
        commits = True
    elif kind in PAUSED_REQUESTS:
        # Power toggles are reversible, but deploying a new drone can consume a part.
        commits = kind in ("power", "drone_power") and spent_drone_part
    else:
        raise ValueError(f"unclassified full-game request: {kind}")
    return sim_frames > 0 or (accepted and commits)


def strategic_macro_commit(action, accepted, *, spent_drone_part=False):
    """Classify an irreversible strategic noncombat commit without decaying on time advances."""
    if type(accepted) is not bool or type(spent_drone_part) is not bool:
        raise ValueError("invalid strategic macro result")
    kind = action["type"]
    if kind == "buy":
        confirm = action.get("confirm")
        if confirm is not None and type(confirm) is not bool:
            raise ValueError("invalid buy confirm flag")
        commits = confirm is not False
    elif kind == "leave_crew":
        if type(action["leave"]) is not bool:
            raise ValueError("invalid leave_crew flag")
        commits = action["leave"]
    elif kind in STRATEGIC_COMMIT_REQUESTS:
        commits = True
    elif kind in NON_STRATEGIC_REQUESTS:
        commits = kind in ("power", "drone_power") and spent_drone_part
    else:
        raise ValueError(f"unclassified full-game request: {kind}")
    return bool(accepted and commits)


def combat_decision(obs, action):
    if action["type"] in MACRO_ACTIONS or obs["map"]["open"] or (obs.get("shop") and obs["shop"]["open"]):
        return False
    enemy = obs["enemy"]
    return bool((enemy and enemy["hostile"] and not enemy["destroyed"]) or obs["player"]["intruder_alert"])


def _require_bool(value, label):
    if type(value) is not bool:
        raise ValueError(f"expected a boolean for {label}, got {value!r}")
    return value


def hostile_ship(obs):
    enemy = obs["enemy"]
    if enemy is None:
        return False
    hostile = _require_bool(enemy["hostile"], "enemy.hostile")
    destroyed = _require_bool(enemy["destroyed"], "enemy.destroyed")
    return hostile and not destroyed


def state_combat(obs):
    player = obs["player"]
    jumping = _require_bool(player["jumping"], "player.jumping")
    intruder = _require_bool(player["intruder_alert"], "player.intruder_alert")
    hostile = hostile_ship(obs)
    return bool(not jumping and (hostile or intruder))


def natural(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative integer, got {value!r}")
    return value


def signed_int(value):
    if type(value) is not int:
        raise ValueError(f"expected an integer, got {value!r}")
    return value


def pos_int(value):
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected a positive integer, got {value!r}")
    return value


def reactor_value(installed):
    if natural(installed) > 25:
        raise ValueError("invalid installed reactor")
    return sum((30, 20, 25, 30, 35)[bar // 5] for bar in range(installed))


class ShipValue:
    def __init__(self, prices):
        self.prices = prices
        self.stowed = 0
        self.drone_install = None
        self.bundle_offer = None
        self.roster_count = 0

    def choosing(self, obs, action):
        self.bundle_offer = None
        if action["type"] == "buy" and action.get("confirm") is not False:
            item = next(row for row in obs["shop"]["items"] if row["id"] == action["item"])
            if item["kind"] == "system" and item["system"] == 4:
                self.bundle_offer = natural(item["price"]) - self.price("drone", item["free"])

    def price(self, kind, name):
        return natural(self.prices[kind][name]["cost"])

    def system_value(self, system):
        name, capacity = system["name"], natural(system["capacity"])
        facts = self.prices["system"][name]
        if name in ("pilot", "oxygen", "weapons", "engines"):
            base, first = 0, 1
        else:
            base, first = self.price("system", name), facts["startPower"]
        if name == "drones":
            if self.bundle_offer is not None:
                self.drone_install = self.bundle_offer
            if self.drone_install is not None:
                base = self.drone_install
        if capacity < first:
            raise ValueError(f"capacity below install level for {name}")
        return base + sum(natural(facts[str(level)]) for level in range(first + 1, capacity + 1))

    def breakdown(self, obs):
        p = obs["player"]
        scrap = natural(p["scrap"])
        consumables = 3 * natural(p["fuel"]) + 6 * natural(p["missiles"]) + 8 * natural(p["drone_parts"])
        hull = 2 * natural(p["hull"])
        equipment = scrap + reactor_value(p["reactor"]["installed"])
        roster = {}
        for source in ("crew", "crew_between", "crew_waiting"):
            for person in p[source]:
                if person.get("drone") or person.get("dead"):
                    continue
                box = person["box"]
                key = ("id", person["id"]) if box is None else ("box", box)
                if roster.setdefault(key, person["species"]) != person["species"]:
                    raise ValueError("conflicting visible crew box")
        self.roster_count = len(roster)
        vital = hull + sum(self.price("crew_race", species) for species in roster.values())
        equipment += sum(self.system_value(s) for s in p["systems"])
        for kind in ("weapon", "drone"):
            equipment += sum(self.price(kind, item["name"]) for item in p[kind + "s"])
        if obs["equipment"] is not None:
            self.stowed = sum(
                self.price(box["holds"], box["name"])
                for box in obs["equipment"]
                if box["kind"] not in ("weapon", "drone") and box["holds"] is not None
            )
        equipment += self.stowed
        non_vital = equipment + consumables
        total = non_vital + vital
        return total, non_vital, equipment

    def __call__(self, obs):
        return self.breakdown(obs)[0]


def shaped(before, after=None, *, outcome=None):
    """Integer scrap first, then one conversion. Only a run ending settles the potential."""
    natural(before)
    if outcome is None:
        return (natural(after) - before) / 2000
    if outcome not in OUTCOMES or after is not None:
        raise ValueError("invalid full-game terminal reward")
    return ((2000 if outcome == "victory" else 0) + START_VALUE - before) / 2000


def clear_terminal_reward(before, *, non_vital, equipment, outcome):
    """Clear-only lump-sum refund, remaining-vital defeat settlement, and worst-case timeout floor."""
    natural(before)
    natural(non_vital)
    natural(equipment)
    if equipment > non_vital or before - non_vital < 2 or outcome not in OUTCOMES:
        raise ValueError("invalid clear terminal reward")
    if outcome == "victory":
        return (2000 + START_VALUE - before) / 2000
    if outcome == "defeat":
        return (min(non_vital, CLEAR_DEFEAT_CAP) - before) / 2000
    return (min(IMMUTABLE_START_VALUE, equipment) - before) / 2000


def equip_terminal_reward(before, *, outcome):
    """Equipment+Clear terminal settlement: +1.0 victory, +0.8 capped defeat, <= -307/2000 timeout floor."""
    natural(before)
    if outcome not in OUTCOMES:
        raise ValueError("invalid equipment terminal reward")
    if outcome == "victory":
        return (2000 + IMMUTABLE_START_VALUE - before) / 2000
    if outcome == "defeat":
        return (min(before, EQUIP_DEFEAT_CAP) - before) / 2000
    return (min(IMMUTABLE_START_VALUE, before) - TIMEOUT_PENALTY_SCRAP - before) / 2000


def equip_fuel_terminal_reward(before, *, outcome, bad_death):
    """Equip+3*Fuel terminal settlement: +1.0 victory, +0.8-floor combat defeat, forfeit floor on bad death/timeout."""
    natural(before)
    _require_bool(bad_death, "bad_death")
    if outcome not in OUTCOMES:
        raise ValueError("invalid equip+fuel terminal reward")
    if outcome == "victory":
        return (2000 + START_EQUIP_FUEL - before) / 2000
    if outcome == "defeat" and not bad_death:
        return (min(before, EQUIP_FUEL_DEFEAT_CAP) - TIMEOUT_PENALTY_SCRAP - before) / 2000
    return (min(START_EQUIP_FUEL, before) - TIMEOUT_PENALTY_SCRAP - before) / 2000


def equip_fuel_repair_terminal_reward(term_ef_rc, *, term_ef, outcome, scale=MACRO_ECON_SCALE):
    """Equip+3*Fuel+repair_credit settlement in 1/scale units; timeout-only forfeit, no defeat cliff."""
    natural(term_ef_rc)
    natural(term_ef)
    pos_int(scale)
    if term_ef > term_ef_rc or outcome not in OUTCOMES:
        raise ValueError("invalid equip+fuel+repair terminal reward")
    if outcome == "victory":
        settled = max(term_ef_rc, EQUIP_FUEL_DEFEAT_CAP) + MACRO_VICTORY_BONUS_SCRAP
    elif outcome == "defeat":
        settled = min(term_ef_rc, EQUIP_FUEL_DEFEAT_CAP)
    else:
        settled = min(START_EQUIP_FUEL, term_ef) - MACRO_TIMEOUT_PENALTY_SCRAP
    return (settled - term_ef_rc) / scale


def validate_crew_hp_pair(crew_count, crew_hp):
    count = natural(crew_count)
    hp = natural(crew_hp)
    if not count <= hp <= count * HEALTH_BAR_MAX:
        raise ValueError(f"invalid visible crew count/hp pair: ({count}, {hp})")
    return count, hp


def visible_crew_hp(obs):
    """Purely visible living non-drone player crew count and summed HUD health bars."""
    if not isinstance(obs, dict) or not isinstance(obs.get("player"), dict):
        raise ValueError("invalid visible player observation")
    player = obs["player"]
    seen = {}
    for source in ("crew", "crew_between"):
        entries = player.get(source)
        if entries is None and source == "crew_between":
            continue
        if not isinstance(entries, (list, tuple)):
            raise ValueError(f"invalid player.{source}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid visible crew entry")
            drone = _require_bool(entry.get("drone", False), "crew.drone")
            dead = _require_bool(entry.get("dead", False), "crew.dead")
            if drone or dead:
                continue
            box = entry.get("box")
            if box is None:
                continue
            box_id = pos_int(box)
            hbar = entry.get("health_bar")
            if type(hbar) is not int or not 0 <= hbar <= HEALTH_BAR_MAX:
                raise ValueError(f"invalid visible crew health_bar: {hbar!r}")
            if seen.setdefault(box_id, hbar) != hbar:
                raise ValueError("conflicting visible crew health_bar for box")
    living = [hb for hb in seen.values() if hb > 0]
    return len(living), sum(living)


def visible_o2_state(obs):
    """Purely visible ship oxygen percentage (0..100) and whether the oxygen system is down."""
    if not isinstance(obs, dict) or not isinstance(obs.get("player"), dict):
        raise ValueError("invalid visible player observation")
    player = obs["player"]
    ship_o2 = player.get("oxygen")
    if type(ship_o2) is not int or not 0 <= ship_o2 <= 100:
        raise ValueError(f"invalid visible ship oxygen: {ship_o2!r}")
    systems = player.get("systems")
    if not isinstance(systems, (list, tuple)):
        raise ValueError("invalid player.systems")
    o2_systems = []
    for system in systems:
        if not isinstance(system, dict):
            raise ValueError("invalid visible system entry")
        if natural(system.get("id")) == 2:
            o2_systems.append(system)
    if len(o2_systems) > 1:
        raise ValueError("duplicate visible oxygen system")
    if not o2_systems:
        return ship_o2, True
    o2 = o2_systems[0]
    health = natural(o2.get("health"))
    effective_power = natural(o2.get("effective_power"))
    return ship_o2, (health == 0) or (effective_power == 0)


def validate_survival_bout_o2(bout_o2, survival_bouts):
    if not isinstance(bout_o2, (list, tuple)) or not isinstance(survival_bouts, (list, tuple)):
        raise ValueError("invalid survival_bout_o2 or survival_bouts sequence")
    if len(bout_o2) != len(survival_bouts):
        raise ValueError("survival_bout_o2 length differs from survival_bouts")
    for entry, bout in zip(bout_o2, survival_bouts, strict=True):
        if not isinstance(entry, dict) or set(entry) != BOUT_O2_KEYS:
            raise ValueError("invalid survival_bout_o2 record keys")
        ship_o2, o2_down = entry["end_ship_o2"], entry["end_o2_down"]
        if (
            isinstance(bout, dict)
            and bout.get("outcome") == "timeout"
            and bout.get("p_end_crew") is None
            and ship_o2 is None
            and o2_down is None
        ):
            continue
        if type(ship_o2) is not int or not 0 <= ship_o2 <= 100:
            raise ValueError(f"invalid survival_bout_o2 end_ship_o2: {ship_o2!r}")
        if type(o2_down) is not bool:
            raise ValueError(f"invalid survival_bout_o2 end_o2_down: {o2_down!r}")


def survival_bout_o2_equal(actual, expected):
    return _records_equal(actual, expected, None)


def _clean_bout_reward(value):
    reward = 0.0 if value == 0 else float(value)
    if not math.isfinite(reward) or not -1.0 <= reward <= 1.0:
        raise ValueError(f"invalid bout reward {value!r}")
    return reward


def _win_bout_reward(p_start, p_max, p_end):
    natural(p_end)
    return _clean_bout_reward(1.0 - 0.5 * min(p_max, max(0, p_start - p_end)) / p_max)


def _defeat_bout_reward(e_start, e_max, e_end):
    natural(e_end)
    return _clean_bout_reward(-1.0 + 0.5 * min(e_max, max(0, e_start - e_end)) / e_max)


def validate_bout_record(bout):
    if not isinstance(bout, dict) or set(bout) != BOUT_KEYS:
        raise ValueError("invalid bout record keys")
    start, end = bout["start"], bout["end"]
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise ValueError("invalid bout span")
    has_ship = _require_bool(bout["has_ship"], "bout.has_ship")
    fight_number = bout["fight_number"]
    if has_ship:
        natural(fight_number)
    elif fight_number is not None:
        raise ValueError("boarder-only bout cannot carry fight_number")
    p_start = natural(bout["p_start_hull"])
    p_max = pos_int(bout["p_max_hull"])
    e_start = natural(bout["e_start_hull"])
    e_max = pos_int(bout["e_max_hull"])
    if p_start > p_max or e_start > e_max or (not has_ship and (e_start != 0 or e_max != 1)):
        raise ValueError("invalid bout hull bounds")
    outcome = bout["outcome"]
    reward = bout["c2_reward"]
    if (
        outcome not in BOUT_OUTCOMES
        or type(reward) not in (int, float)
        or type(reward) is bool
        or not math.isfinite(reward)
        or (reward == 0 and math.copysign(1.0, reward) < 0)
    ):
        raise ValueError("invalid bout outcome or reward")
    if outcome == "won":
        ok = 0.5 <= reward <= 1.0
    elif outcome == "gotaway":
        ok = has_ship and reward == 0.0
    elif outcome in ("jumped_away", "timeout"):
        ok = reward == -1.0
    else:
        ok = (-1.0 <= reward <= -0.5) if has_ship else (reward == -1.0)
    if not ok:
        raise ValueError("bout reward out of bounds for outcome")


def validate_bouts(bouts, state_combat_flags):
    if not isinstance(bouts, (list, tuple)) or not isinstance(state_combat_flags, (list, tuple)):
        raise ValueError("invalid bouts or state_combat sequence")
    if any(type(flag) is not bool for flag in state_combat_flags):
        raise ValueError("state_combat requires booleans")
    total = len(state_combat_flags)
    prev_end = -1
    covered = 0
    for bout in bouts:
        validate_bout_record(bout)
        start, end = bout["start"], bout["end"]
        if start <= prev_end or end >= total:
            raise ValueError("bouts must be strictly ordered, disjoint and in range")
        if not all(state_combat_flags[start : end + 1]):
            raise ValueError("bout contains a non-combat state")
        covered += end - start + 1
        prev_end = end
    if covered != sum(state_combat_flags):
        raise ValueError("state_combat decisions are not covered by bouts")


def bouts_equal(actual, expected):
    if type(actual) is not list or len(actual) != len(expected):
        return False
    for left, right in zip(actual, expected, strict=True):
        if type(left) is not dict or left.keys() != right.keys():
            return False
        for key, want in right.items():
            got = left[key]
            if key == "c2_reward":
                if type(got) is not float or got != want or math.copysign(1.0, got) != math.copysign(1.0, want):
                    return False
            elif type(got) is not type(want) or got != want:
                return False
    return True


class BoutTracker:
    """Pure-visible per-bout Check-2 combat tracker across full-game decisions."""

    def __init__(self):
        self._next_decision = 0
        self._current_decision = None
        self.open_bout = None
        self.bouts = []
        self.finished = False
        self._state_combat = []

    def observe(self, obs, fight_number):
        if self.finished or self._current_decision is not None:
            raise ValueError("unexpected bout observation")
        natural(fight_number)
        t = self._next_decision
        self._current_decision = t
        self._next_decision = t + 1
        p = obs["player"]
        en = obs["enemy"]
        has_ship = hostile_ship(obs)
        sc = state_combat(obs)
        self._state_combat.append(sc)
        if sc:
            p_hull = natural(p["hull"])
            p_max = pos_int(p["max_hull"])
            if p_hull > p_max:
                raise ValueError("visible player hull exceeds max_hull")
            e_hull = max(0, signed_int(en["hull"])) if has_ship else 0
            e_max = pos_int(en["max_hull"]) if has_ship else 1
            if has_ship and e_hull > e_max:
                raise ValueError("visible enemy hull exceeds max_hull")
            if self.open_bout is None:
                self.open_bout = {
                    "start": t,
                    "p_start_hull": p_hull,
                    "p_max_hull": p_max,
                    "has_ship": has_ship,
                    "fight_number": fight_number if has_ship else None,
                    "e_start_hull": e_hull,
                    "e_max_hull": e_max,
                }
            elif has_ship and not self.open_bout["has_ship"]:
                self.open_bout.update(
                    has_ship=True,
                    fight_number=fight_number,
                    e_start_hull=e_hull,
                    e_max_hull=e_max,
                )
        elif self.open_bout is not None:
            raise ValueError("open bout reached non-combat state")

    def _close(self, end, outcome, c2_reward):
        cur, self.open_bout = self.open_bout, None
        self.bouts.append(
            {
                "start": cur["start"],
                "end": end,
                "has_ship": cur["has_ship"],
                "fight_number": cur["fight_number"],
                "outcome": outcome,
                "c2_reward": _clean_bout_reward(c2_reward),
                "p_start_hull": cur["p_start_hull"],
                "p_max_hull": cur["p_max_hull"],
                "e_start_hull": cur["e_start_hull"],
                "e_max_hull": cur["e_max_hull"],
            }
        )

    def step(self, action, accepted, next_obs, next_fight_number):
        if self.finished or self._current_decision is None:
            raise ValueError("bout step requires an active decision")
        _require_bool(accepted, "accepted")
        natural(next_fight_number)
        t = self._current_decision
        self._current_decision = None
        cur = self.open_bout
        if cur is not None:
            if accepted and action["type"] in ("jump", "next_sector"):
                self._close(t, "jumped_away", -1.0)
            elif cur["has_ship"]:
                if not hostile_ship(next_obs):
                    en_next = next_obs["enemy"]
                    if en_next is not None and _require_bool(en_next["jumping"], "enemy.jumping"):
                        self._close(t, "gotaway", 0.0)
                    elif en_next is not None and (
                        _require_bool(en_next["destroyed"], "enemy.destroyed")
                        or not _require_bool(en_next["hostile"], "enemy.hostile")
                    ):
                        p_end = max(0, signed_int(next_obs["player"]["hull"]))
                        self._close(t, "won", _win_bout_reward(cur["p_start_hull"], cur["p_max_hull"], p_end))
                    else:
                        self._close(t, "gotaway", 0.0)
                elif next_fight_number != cur["fight_number"]:
                    self._close(t, "gotaway", 0.0)
            elif not state_combat(next_obs):
                p_end = max(0, signed_int(next_obs["player"]["hull"]))
                self._close(t, "won", _win_bout_reward(cur["p_start_hull"], cur["p_max_hull"], p_end))
        self.observe(next_obs, next_fight_number)

    def finish(self, action, accepted, reason, *, terminal_player_hull, terminal_enemy_hull):
        if self.finished or self._current_decision is None:
            raise ValueError("bout finish requires an active decision")
        _require_bool(accepted, "accepted")
        if reason not in OUTCOMES or (reason == "game froze" and accepted):
            raise ValueError("invalid terminal bout outcome")
        t = self._current_decision
        self._current_decision = None
        self.finished = True
        cur = self.open_bout
        if cur is not None:
            if accepted and action["type"] in ("jump", "next_sector") and reason != "victory":
                self._close(t, "jumped_away", -1.0)
            elif reason == "victory":
                self._close(t, "won", _win_bout_reward(cur["p_start_hull"], cur["p_max_hull"], terminal_player_hull))
            elif reason == "defeat":
                if cur["has_ship"]:
                    self._close(
                        t,
                        "defeat",
                        _defeat_bout_reward(cur["e_start_hull"], cur["e_max_hull"], terminal_enemy_hull),
                    )
                else:
                    self._close(t, "defeat", -1.0)
            else:
                self._close(t, "timeout", -1.0)
        validate_bouts(self.bouts, self._state_combat)
        return list(self.bouts)


def _clean_macro_survival_reward(value):
    reward = 0.0 if value == 0 else float(value)
    if not math.isfinite(reward) or not -1.0 <= reward <= 0.0:
        raise ValueError(f"invalid macro survival reward {value!r}")
    return reward


def _win_survival_bout_reward(p_start, p_max, p_end, p_start_crew, p_start_crew_hp, p_end_crew, p_end_crew_hp):
    natural(p_end)
    validate_crew_hp_pair(p_start_crew, p_start_crew_hp)
    validate_crew_hp_pair(p_end_crew, p_end_crew_hp)
    hull_lost = min(p_max, max(0, p_start - p_end)) / p_max
    sc_n = max(1, p_start_crew)
    crew_lost = min(sc_n, max(0, p_start_crew - p_end_crew)) / sc_n
    sc_max_hp = max(1, p_start_crew * HEALTH_BAR_MAX)
    crew_hp_lost = min(sc_max_hp, max(0, p_start_crew_hp - p_end_crew_hp)) / sc_max_hp
    val = max(-1.0, min(1.0, 1.0 - 0.4 * hull_lost - 0.4 * crew_lost - 0.2 * crew_hp_lost))
    if val < 0.0 and abs(val) < 1e-12:
        val = 0.0
    return _clean_bout_reward(val)


def jumped_away_survival_bout_reward(p_end, p_max, p_start_crew, p_end_crew):
    """Survival-ordered retreat reward in [-0.49, -0.20]: strictly above defeat [-1.0, -0.5] and below gotaway 0.0."""
    natural(p_end)
    pos_int(p_max)
    natural(p_start_crew)
    natural(p_end_crew)
    hull_frac = min(p_max, p_end) / p_max
    sc_n = max(1, p_start_crew)
    crew_lost_frac = min(sc_n, max(0, p_start_crew - p_end_crew)) / sc_n
    val = -0.45 + 0.25 * hull_frac - 0.15 * crew_lost_frac
    return _clean_bout_reward(max(-0.49, min(-0.20, val)))


def _macro_survival_reward(end_kind, start_crew_max_hp, end_crew_hp):
    if end_kind in ("non_combat_defeat", "timeout"):
        return -1.0
    if end_kind not in MACRO_SEGMENT_END_KINDS:
        raise ValueError(f"invalid macro segment end_kind {end_kind!r}")
    pos_int(start_crew_max_hp)
    natural(end_crew_hp)
    shortfall = min(1.0, max(0, start_crew_max_hp - end_crew_hp) / start_crew_max_hp)
    return _clean_macro_survival_reward(-shortfall)


def _check_reward_float(reward, label):
    if (
        type(reward) not in (int, float)
        or type(reward) is bool
        or not math.isfinite(reward)
        or (reward == 0 and math.copysign(1.0, reward) < 0)
    ):
        raise ValueError(f"invalid {label}")


def validate_survival_bout_record(bout, *, retreat_reward_mode="legacy"):
    if retreat_reward_mode not in RETREAT_REWARD_MODES:
        raise ValueError(f"invalid retreat_reward_mode {retreat_reward_mode!r}")
    if not isinstance(bout, dict) or set(bout) != SURVIVAL_BOUT_KEYS:
        raise ValueError("invalid survival bout record keys")
    start, end = bout["start"], bout["end"]
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise ValueError("invalid survival bout span")
    has_ship = _require_bool(bout["has_ship"], "bout.has_ship")
    fight_number = bout["fight_number"]
    if has_ship:
        natural(fight_number)
    elif fight_number is not None:
        raise ValueError("boarder-only survival bout cannot carry fight_number")
    p_start = natural(bout["p_start_hull"])
    p_max = pos_int(bout["p_max_hull"])
    e_start = natural(bout["e_start_hull"])
    e_max = pos_int(bout["e_max_hull"])
    if p_start > p_max or e_start > e_max or (not has_ship and (e_start != 0 or e_max != 1)):
        raise ValueError("invalid survival bout hull bounds")
    validate_crew_hp_pair(bout["p_start_crew"], bout["p_start_crew_hp"])
    outcome = bout["outcome"]
    if outcome not in BOUT_OUTCOMES:
        raise ValueError("invalid survival bout outcome or reward")
    end_crew, end_crew_hp = bout["p_end_crew"], bout["p_end_crew_hp"]
    if outcome == "timeout" and end_crew is None and end_crew_hp is None:
        pass
    else:
        validate_crew_hp_pair(end_crew, end_crew_hp)
    reward = bout["survival_reward"]
    _check_reward_float(reward, "survival bout outcome or reward")
    if outcome == "won":
        ok = 0.0 <= reward <= 1.0
    elif outcome == "gotaway":
        ok = has_ship and reward == 0.0
    elif outcome == "jumped_away":
        ok = (-0.49 <= reward <= -0.20) if retreat_reward_mode == "survival_ordered" else (reward == -1.0)
    elif outcome == "timeout":
        ok = reward == -1.0
    else:
        ok = (-1.0 <= reward <= -0.5) if (has_ship and end_crew > 0) else (reward == -1.0)
    if not ok:
        raise ValueError("survival bout reward out of bounds for outcome")


def validate_survival_bouts(bouts, state_combat_flags, *, retreat_reward_mode="legacy"):
    if retreat_reward_mode not in RETREAT_REWARD_MODES:
        raise ValueError(f"invalid retreat_reward_mode {retreat_reward_mode!r}")
    if not isinstance(bouts, (list, tuple)) or not isinstance(state_combat_flags, (list, tuple)):
        raise ValueError("invalid survival bouts or state_combat sequence")
    if any(type(flag) is not bool for flag in state_combat_flags):
        raise ValueError("state_combat requires booleans")
    total = len(state_combat_flags)
    prev_end = -1
    covered = 0
    for bout in bouts:
        validate_survival_bout_record(bout, retreat_reward_mode=retreat_reward_mode)
        start, end = bout["start"], bout["end"]
        if start <= prev_end or end >= total:
            raise ValueError("survival bouts must be strictly ordered, disjoint and in range")
        if not all(state_combat_flags[start : end + 1]):
            raise ValueError("survival bout contains a non-combat state")
        covered += end - start + 1
        prev_end = end
    if covered != sum(state_combat_flags):
        raise ValueError("state_combat decisions are not covered by survival bouts")


def _records_equal(actual, expected, float_key):
    if type(actual) is not list or len(actual) != len(expected):
        return False
    for left, right in zip(actual, expected, strict=True):
        if type(left) is not dict or left.keys() != right.keys():
            return False
        for key, want in right.items():
            got = left[key]
            if key == float_key:
                if type(got) is not float or got != want or math.copysign(1.0, got) != math.copysign(1.0, want):
                    return False
            elif type(got) is not type(want) or got != want:
                return False
    return True


def survival_bouts_equal(actual, expected):
    return _records_equal(actual, expected, "survival_reward")


def validate_macro_segment_record(segment):
    if not isinstance(segment, dict) or set(segment) != MACRO_SEGMENT_KEYS:
        raise ValueError("invalid macro segment record keys")
    start, end = segment["start"], segment["end"]
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise ValueError("invalid macro segment span")
    sector = pos_int(segment["sector"])
    if sector > 8:
        raise ValueError("invalid macro segment sector")
    end_kind = segment["end_kind"]
    if end_kind not in MACRO_SEGMENT_END_KINDS:
        raise ValueError("invalid macro segment end_kind")
    start_crew, _ = validate_crew_hp_pair(segment["start_crew"], segment["start_crew_hp"])
    start_max_hp = pos_int(segment["start_crew_max_hp"])
    if start_max_hp != max(1, start_crew * HEALTH_BAR_MAX):
        raise ValueError("invalid macro segment start_crew_max_hp")
    end_crew, end_crew_hp = segment["end_crew"], segment["end_crew_hp"]
    if end_kind == "timeout" and end_crew is None and end_crew_hp is None:
        pass
    else:
        validate_crew_hp_pair(end_crew, end_crew_hp)
    reward = segment["survival_reward"]
    _check_reward_float(reward, "macro segment survival reward")
    if end_kind in ("non_combat_defeat", "timeout"):
        ok = reward == -1.0
    else:
        expected = _macro_survival_reward(end_kind, start_max_hp, end_crew_hp)
        ok = -1.0 <= reward <= 0.0 and reward == expected
    if not ok:
        raise ValueError("macro segment survival reward disagrees with end_kind or crew hp")


def validate_macro_segments(segments, state_combat_flags):
    if not isinstance(segments, (list, tuple)) or not isinstance(state_combat_flags, (list, tuple)):
        raise ValueError("invalid macro segments or state_combat sequence")
    if any(type(flag) is not bool for flag in state_combat_flags):
        raise ValueError("state_combat requires booleans")
    total = len(state_combat_flags)
    prev_end = -1
    prev_sector = 0
    covered = 0
    for idx, seg in enumerate(segments):
        validate_macro_segment_record(seg)
        start, end = seg["start"], seg["end"]
        sector = seg["sector"]
        if start <= prev_end or end >= total:
            raise ValueError("macro segments must be strictly ordered, disjoint and in range")
        if sector < prev_sector:
            raise ValueError("macro segment sector moved backwards")
        if any(state_combat_flags[start : end + 1]):
            raise ValueError("macro segment contains a combat state")
        end_kind = seg["end_kind"]
        if end + 1 == total:
            if end_kind not in ("victory", "non_combat_defeat", "timeout"):
                raise ValueError("terminal macro segment has non-terminal end_kind")
        elif end_kind == "next_bout":
            if not state_combat_flags[end + 1]:
                raise ValueError("next_bout macro segment must precede a combat state")
        elif end_kind == "next_sector":
            if (
                state_combat_flags[end + 1]
                or idx + 1 >= len(segments)
                or segments[idx + 1]["start"] != end + 1
                or segments[idx + 1]["sector"] <= sector
            ):
                raise ValueError("next_sector macro segment must precede a higher-sector non-combat segment")
        else:
            raise ValueError("non-terminal macro segment has terminal end_kind")
        covered += end - start + 1
        prev_end = end
        prev_sector = sector
    if covered != sum(not flag for flag in state_combat_flags):
        raise ValueError("non-combat decisions are not covered by macro segments")


def macro_segments_equal(actual, expected):
    return _records_equal(actual, expected, "survival_reward")


class SurvivalBoutTracker:
    """Pure-visible crew-aware per-bout Check-2 combat tracker (C3b) across full-game decisions."""

    def __init__(self, *, track_o2=None, retreat_reward_mode="legacy"):
        if track_o2 is not None and type(track_o2) is not bool:
            raise ValueError("track_o2 must be None or a boolean")
        if retreat_reward_mode not in RETREAT_REWARD_MODES:
            raise ValueError(f"invalid retreat_reward_mode {retreat_reward_mode!r}")
        self._next_decision = 0
        self._current_decision = None
        self.open_bout = None
        self.bouts = []
        self.bout_o2 = []
        self._track_o2 = track_o2
        self._retreat_reward_mode = retreat_reward_mode
        self.finished = False
        self._state_combat = []

    def observe(self, obs, fight_number):
        if self.finished or self._current_decision is not None:
            raise ValueError("unexpected survival bout observation")
        natural(fight_number)
        t = self._next_decision
        self._current_decision = t
        self._next_decision = t + 1
        p = obs["player"]
        en = obs["enemy"]
        has_ship = hostile_ship(obs)
        sc = state_combat(obs)
        self._state_combat.append(sc)
        crew_count, crew_hp = visible_crew_hp(obs)
        if sc:
            p_hull = natural(p["hull"])
            p_max = pos_int(p["max_hull"])
            if p_hull > p_max:
                raise ValueError("visible player hull exceeds max_hull")
            e_hull = max(0, signed_int(en["hull"])) if has_ship else 0
            e_max = pos_int(en["max_hull"]) if has_ship else 1
            if has_ship and e_hull > e_max:
                raise ValueError("visible enemy hull exceeds max_hull")
            if self.open_bout is None:
                self.open_bout = {
                    "start": t,
                    "p_start_hull": p_hull,
                    "p_max_hull": p_max,
                    "has_ship": has_ship,
                    "fight_number": fight_number if has_ship else None,
                    "e_start_hull": e_hull,
                    "e_max_hull": e_max,
                    "p_start_crew": crew_count,
                    "p_start_crew_hp": crew_hp,
                }
            elif has_ship and not self.open_bout["has_ship"]:
                self.open_bout.update(
                    has_ship=True,
                    fight_number=fight_number,
                    e_start_hull=e_hull,
                    e_max_hull=e_max,
                )
        elif self.open_bout is not None:
            raise ValueError("open survival bout reached non-combat state")

    def _step_o2(self, next_obs):
        if self._track_o2 is True:
            return visible_o2_state(next_obs)
        if self._track_o2 is False:
            return _UNSET, _UNSET
        player = next_obs.get("player") if isinstance(next_obs, dict) else None
        if isinstance(player, dict) and ("oxygen" in player or "systems" in player):
            return visible_o2_state(next_obs)
        if self.bout_o2:
            raise ValueError("missing visible O2 state after earlier O2 tracking")
        return _UNSET, _UNSET

    def _close(self, end, outcome, reward, end_crew, end_crew_hp, end_ship_o2=_UNSET, end_o2_down=_UNSET):
        cur, self.open_bout = self.open_bout, None
        self.bouts.append(
            {
                "start": cur["start"],
                "end": end,
                "has_ship": cur["has_ship"],
                "fight_number": cur["fight_number"],
                "outcome": outcome,
                "survival_reward": _clean_bout_reward(reward),
                "p_start_hull": cur["p_start_hull"],
                "p_max_hull": cur["p_max_hull"],
                "e_start_hull": cur["e_start_hull"],
                "e_max_hull": cur["e_max_hull"],
                "p_start_crew": cur["p_start_crew"],
                "p_start_crew_hp": cur["p_start_crew_hp"],
                "p_end_crew": end_crew,
                "p_end_crew_hp": end_crew_hp,
            }
        )
        if end_ship_o2 is _UNSET:
            if self.bout_o2:
                raise ValueError("inconsistent O2 tracking across bouts")
        else:
            self.bout_o2.append({"end_ship_o2": end_ship_o2, "end_o2_down": end_o2_down})

    def step(self, action, accepted, next_obs, next_fight_number):
        if self.finished or self._current_decision is None:
            raise ValueError("survival bout step requires an active decision")
        _require_bool(accepted, "accepted")
        natural(next_fight_number)
        t = self._current_decision
        self._current_decision = None
        cur = self.open_bout
        if cur is not None:
            end_crew, end_crew_hp = visible_crew_hp(next_obs)

            def close_here(outcome, reward):
                end_ship_o2, end_o2_down = self._step_o2(next_obs)
                self._close(t, outcome, reward, end_crew, end_crew_hp, end_ship_o2, end_o2_down)

            if accepted and action["type"] in ("jump", "next_sector"):
                if self._retreat_reward_mode == "survival_ordered":
                    p_end = max(0, signed_int(next_obs["player"]["hull"]))
                    ret_r = jumped_away_survival_bout_reward(p_end, cur["p_max_hull"], cur["p_start_crew"], end_crew)
                else:
                    ret_r = -1.0
                close_here("jumped_away", ret_r)
            elif cur["has_ship"]:
                if not hostile_ship(next_obs):
                    en_next = next_obs["enemy"]
                    if en_next is not None and _require_bool(en_next["jumping"], "enemy.jumping"):
                        close_here("gotaway", 0.0)
                    elif en_next is not None and (
                        _require_bool(en_next["destroyed"], "enemy.destroyed")
                        or not _require_bool(en_next["hostile"], "enemy.hostile")
                    ):
                        p_end = max(0, signed_int(next_obs["player"]["hull"]))
                        close_here(
                            "won",
                            _win_survival_bout_reward(
                                cur["p_start_hull"],
                                cur["p_max_hull"],
                                p_end,
                                cur["p_start_crew"],
                                cur["p_start_crew_hp"],
                                end_crew,
                                end_crew_hp,
                            ),
                        )
                    else:
                        close_here("gotaway", 0.0)
                elif next_fight_number != cur["fight_number"]:
                    close_here("gotaway", 0.0)
            elif not state_combat(next_obs):
                p_end = max(0, signed_int(next_obs["player"]["hull"]))
                close_here(
                    "won",
                    _win_survival_bout_reward(
                        cur["p_start_hull"],
                        cur["p_max_hull"],
                        p_end,
                        cur["p_start_crew"],
                        cur["p_start_crew_hp"],
                        end_crew,
                        end_crew_hp,
                    ),
                )
        self.observe(next_obs, next_fight_number)

    def _check_terminal_o2(self, reason, terminal_ship_o2, terminal_o2_down):
        if (terminal_ship_o2 is _UNSET) != (terminal_o2_down is _UNSET):
            raise ValueError("terminal O2 requires both terminal_ship_o2 and terminal_o2_down")
        if self._track_o2 is True and terminal_ship_o2 is _UNSET:
            raise ValueError("terminal O2 is required when track_o2=True")
        if self._track_o2 is False and terminal_ship_o2 is not _UNSET:
            raise ValueError("terminal O2 is forbidden when track_o2=False")
        if terminal_ship_o2 is _UNSET:
            return
        if reason == "game froze":
            if terminal_ship_o2 is not None or terminal_o2_down is not None:
                raise ValueError("frozen outcome cannot carry terminal O2")
        else:
            if type(terminal_ship_o2) is not int or not 0 <= terminal_ship_o2 <= 100:
                raise ValueError(f"invalid terminal ship oxygen: {terminal_ship_o2!r}")
            if type(terminal_o2_down) is not bool:
                raise ValueError(f"invalid terminal o2_down: {terminal_o2_down!r}")

    def finish(
        self,
        action,
        accepted,
        reason,
        *,
        terminal_player_hull,
        terminal_enemy_hull,
        terminal_crew_count,
        terminal_crew_hp,
        terminal_ship_o2=_UNSET,
        terminal_o2_down=_UNSET,
    ):
        if self.finished or self._current_decision is None:
            raise ValueError("survival bout finish requires an active decision")
        _require_bool(accepted, "accepted")
        if reason not in OUTCOMES or (reason == "game froze" and accepted):
            raise ValueError("invalid terminal survival bout outcome")
        if reason == "game froze":
            if terminal_crew_count is not None or terminal_crew_hp is not None:
                raise ValueError("frozen outcome cannot carry terminal crew")
        else:
            validate_crew_hp_pair(terminal_crew_count, terminal_crew_hp)
        self._check_terminal_o2(reason, terminal_ship_o2, terminal_o2_down)
        t = self._current_decision
        self._current_decision = None
        self.finished = True
        cur = self.open_bout
        if cur is not None:
            if accepted and action["type"] in ("jump", "next_sector") and reason != "victory":
                if self._retreat_reward_mode == "survival_ordered":
                    ret_r = jumped_away_survival_bout_reward(
                        terminal_player_hull, cur["p_max_hull"], cur["p_start_crew"], terminal_crew_count
                    )
                else:
                    ret_r = -1.0
                self._close(
                    t, "jumped_away", ret_r, terminal_crew_count, terminal_crew_hp, terminal_ship_o2, terminal_o2_down
                )
            elif reason == "victory":
                self._close(
                    t,
                    "won",
                    _win_survival_bout_reward(
                        cur["p_start_hull"],
                        cur["p_max_hull"],
                        terminal_player_hull,
                        cur["p_start_crew"],
                        cur["p_start_crew_hp"],
                        terminal_crew_count,
                        terminal_crew_hp,
                    ),
                    terminal_crew_count,
                    terminal_crew_hp,
                    terminal_ship_o2,
                    terminal_o2_down,
                )
            elif reason == "defeat":
                if (not cur["has_ship"]) or terminal_crew_count == 0:
                    self._close(
                        t, "defeat", -1.0, terminal_crew_count, terminal_crew_hp, terminal_ship_o2, terminal_o2_down
                    )
                else:
                    self._close(
                        t,
                        "defeat",
                        _defeat_bout_reward(cur["e_start_hull"], cur["e_max_hull"], terminal_enemy_hull),
                        terminal_crew_count,
                        terminal_crew_hp,
                        terminal_ship_o2,
                        terminal_o2_down,
                    )
            else:
                self._close(
                    t, "timeout", -1.0, terminal_crew_count, terminal_crew_hp, terminal_ship_o2, terminal_o2_down
                )
        validate_survival_bouts(self.bouts, self._state_combat, retreat_reward_mode=self._retreat_reward_mode)
        if self._track_o2 is True or terminal_ship_o2 is not _UNSET or self.bout_o2:
            validate_survival_bout_o2(self.bout_o2, self.bouts)
        return list(self.bouts)


class MacroSegmentTracker:
    """Pure-visible non-combat segment tracker (M5d) bounded by combat, sector and episode ends."""

    def __init__(self):
        self._next_decision = 0
        self._current_decision = None
        self._last_sector = None
        self.open_segment = None
        self.segments = []
        self.finished = False
        self._state_combat = []

    def _check_sector(self, sector):
        sec = pos_int(sector)
        if sec > 8:
            raise ValueError(f"invalid visible sector {sec!r}")
        if self._last_sector is not None and sec < self._last_sector:
            raise ValueError("macro segment sector moved backwards")
        return sec

    def observe(self, obs, sector):
        if self.finished or self._current_decision is not None:
            raise ValueError("unexpected macro segment observation")
        sec = self._check_sector(sector)
        t = self._next_decision
        self._current_decision = t
        self._next_decision = t + 1
        self._last_sector = sec
        sc = state_combat(obs)
        self._state_combat.append(sc)
        crew_count, crew_hp = visible_crew_hp(obs)
        if not sc:
            if self.open_segment is None:
                self.open_segment = {
                    "start": t,
                    "sector": sec,
                    "start_crew": crew_count,
                    "start_crew_hp": crew_hp,
                    "start_crew_max_hp": max(1, crew_count * HEALTH_BAR_MAX),
                }
            elif sec != self.open_segment["sector"]:
                raise ValueError("open macro segment crossed sector boundary")
        elif self.open_segment is not None:
            raise ValueError("open macro segment reached combat state")

    def _close(self, end, end_kind, reward, end_crew, end_crew_hp):
        cur, self.open_segment = self.open_segment, None
        self.segments.append(
            {
                "start": cur["start"],
                "end": end,
                "sector": cur["sector"],
                "end_kind": end_kind,
                "start_crew": cur["start_crew"],
                "start_crew_hp": cur["start_crew_hp"],
                "start_crew_max_hp": cur["start_crew_max_hp"],
                "end_crew": end_crew,
                "end_crew_hp": end_crew_hp,
                "survival_reward": _clean_macro_survival_reward(reward),
            }
        )

    def step(self, next_obs, next_sector):
        if self.finished or self._current_decision is None:
            raise ValueError("macro segment step requires an active decision")
        sec = self._check_sector(next_sector)
        t = self._current_decision
        self._current_decision = None
        cur = self.open_segment
        if cur is not None:
            next_sc = state_combat(next_obs)
            if next_sc:
                end_crew, end_crew_hp = visible_crew_hp(next_obs)
                self._close(
                    t,
                    "next_bout",
                    _macro_survival_reward("next_bout", cur["start_crew_max_hp"], end_crew_hp),
                    end_crew,
                    end_crew_hp,
                )
            elif sec > cur["sector"]:
                end_crew, end_crew_hp = visible_crew_hp(next_obs)
                self._close(
                    t,
                    "next_sector",
                    _macro_survival_reward("next_sector", cur["start_crew_max_hp"], end_crew_hp),
                    end_crew,
                    end_crew_hp,
                )
        self.observe(next_obs, sec)

    def finish(self, reason, *, terminal_crew_count, terminal_crew_hp):
        if self.finished or self._current_decision is None:
            raise ValueError("macro segment finish requires an active decision")
        if reason not in OUTCOMES:
            raise ValueError("invalid terminal macro segment outcome")
        if reason == "game froze":
            if terminal_crew_count is not None or terminal_crew_hp is not None:
                raise ValueError("frozen outcome cannot carry terminal crew")
        else:
            validate_crew_hp_pair(terminal_crew_count, terminal_crew_hp)
        t = self._current_decision
        self._current_decision = None
        self.finished = True
        cur = self.open_segment
        if cur is not None:
            if reason == "victory":
                self._close(
                    t,
                    "victory",
                    _macro_survival_reward("victory", cur["start_crew_max_hp"], terminal_crew_hp),
                    terminal_crew_count,
                    terminal_crew_hp,
                )
            elif reason == "defeat":
                self._close(t, "non_combat_defeat", -1.0, terminal_crew_count, terminal_crew_hp)
            else:
                self._close(t, "timeout", -1.0, terminal_crew_count, terminal_crew_hp)
        validate_macro_segments(self.segments, self._state_combat)
        return list(self.segments)


class Voyage:
    """Sector entrances; scrap is positive wallet movement excluding equipment sales."""

    def __init__(self, prices):
        self.value = ShipValue(prices)
        self.previous = self.previous_non_vital = self.previous_equipment = self.previous_fuel = self.cash = None
        self.previous_hull = None
        self.previous_crew_count = None
        self.previous_missiles = None
        self.repair_credit = 0
        self.repair_offer = False
        self.crew_credit = 0
        self.crew_offer = False
        self.missile_credit = 0
        self.missile_offer = False
        self.shield_bubble_credit = 0
        self.action = {}
        self.collected = self.pause_hits = 0
        self.at_cap = False
        self.visited = set()
        self.previous_beacons = 0
        self.unnamed_entry = False
        self.sectors = []
        self.travel = {}
        self.secret_sector = None

    def choosing(self, obs, action):
        self.action = action
        self.value.choosing(obs, action)
        self.repair_offer = False
        self.crew_offer = False
        self.missile_offer = False
        if action["type"] == "buy" and action.get("confirm") is not False:
            item = next(row for row in obs["shop"]["items"] if row["id"] == action["item"])
            if item["kind"] in ("repair", "repair_all"):
                self.repair_offer = True
            elif item["kind"] == "crew":
                self.crew_offer = True
            elif item["kind"] == "missiles":
                self.missile_offer = True

    def observe(self, obs, *, accepted=True):
        if type(accepted) is not bool:
            raise ValueError("invalid action result")
        action, self.action = self.action if accepted else {}, {}
        repair_offer, self.repair_offer = self.repair_offer if accepted else False, False
        crew_offer, self.crew_offer = self.crew_offer if accepted else False, False
        missile_offer, self.missile_offer = self.missile_offer if accepted else False, False
        if not accepted:
            self.value.bundle_offer = None
        if action.get("type") in ("next_sector", "jump"):
            self.travel = action
        value, non_vital, equipment = self.value.breakdown(obs)
        cash = obs["player"]["scrap"]
        fuel = natural(obs["player"]["fuel"])
        hull = natural(obs["player"]["hull"])
        missiles = natural(obs["player"]["missiles"])
        crew_count = self.value.roster_count
        if self.previous is None and (
            value != START_VALUE
            or non_vital != 790
            or equipment != IMMUTABLE_START_VALUE
            or fuel != START_FUEL
            or obs["map"]["sector"] not in (None, 0)
            or obs["player"]["name"] != "PLAYER_SHIP_HARD"
            or obs["difficulty"] != 2
            or obs["advanced_edition"] is not True
        ):
            raise ValueError(f"unexpected Hard Kestrel A start: value {value}")
        if self.cash is not None and action.get("type") != "sell":
            self.collected += max(0, cash - self.cash)
        if repair_offer and self.cash is not None and self.previous_hull is not None:
            spent_scrap = max(0, self.cash - cash)
            gained_hull = max(0, hull - self.previous_hull)
            self.repair_credit += min(spent_scrap, 4 * gained_hull)
        if crew_offer and self.cash is not None and self.previous_crew_count is not None:
            spent_scrap = max(0, self.cash - cash)
            gained_crew = max(0, crew_count - self.previous_crew_count)
            self.crew_credit += min(spent_scrap, CREW_CREDIT_CAP * gained_crew)
        if missile_offer and self.cash is not None and self.previous_missiles is not None:
            spent_scrap = max(0, self.cash - cash)
            gained_missiles = max(0, missiles - self.previous_missiles)
            self.missile_credit += min(spent_scrap, MISSILE_CREDIT_CAP * gained_missiles)
        shields_sys = next((s for s in obs["player"]["systems"] if s["name"] == "shields"), None)
        if shields_sys is not None:
            shields_cap = natural(shields_sys["capacity"])
            self.shield_bubble_credit = max(
                self.shield_bubble_credit, SHIELD_BUBBLE_CREDIT_STEP * max(0, (shields_cap // 2) - 1)
            )
        if not obs["player"]["jumping"]:
            self.arrived(obs, value)
        self.observe_pause(obs["limits"]["requests"])
        reward = shaped(value if self.previous is None else self.previous, value)
        (
            self.previous,
            self.previous_non_vital,
            self.previous_equipment,
            self.previous_fuel,
            self.previous_hull,
            self.previous_crew_count,
            self.previous_missiles,
            self.cash,
        ) = (
            value,
            non_vital,
            equipment,
            fuel,
            hull,
            crew_count,
            missiles,
            cash,
        )
        return reward

    def arrived(self, obs, value):
        world = obs["map"]
        current = len(self.sectors)
        next_sector = self.travel.get("type") == "next_sector"
        sector = max(1, current + int(next_sector))
        if world["sector"] is not None:
            shown = natural(world["sector"]) + 1
            if shown != sector and (shown != current + 1 or next_sector):
                raise ValueError("invalid sector transition")
            sector = shown
        secret = world["secret_sector"]
        changed_map = sector != current or (secret is not None and self.secret_sector not in (None, secret))
        if changed_map:
            self.previous_beacons = self.beacons_visited
            self.visited.clear()
            self.unnamed_entry = True
        if secret is not None or changed_map:
            self.secret_sector = secret
        if not changed_map and self.travel.get("type") == "jump":
            self.visited.add(natural(self.travel["beacon"]))
        self.travel = {}
        chart = {natural(loc["id"]) for loc in world["locations"] or () if loc.get("visited")}
        if world["here"] is not None:
            chart.add(natural(world["here"]))
        if chart - self.visited:
            # The chart has supplied an ID for the previously unnamed sector entrance.
            self.unnamed_entry = False
        self.visited.update(chart)
        if sector != current:
            if sector != current + 1 or sector > 8:
                raise ValueError("invalid sector transition")
            self.sectors.append(
                {
                    "sector": sector,
                    "hull": obs["player"]["hull"],
                    "ship_value": value,
                    "scrap_collected": self.collected,
                    "beacons_visited": self.beacons_visited,
                }
            )

    @property
    def beacons_visited(self):
        return self.previous_beacons + len(self.visited) + int(self.unnamed_entry)

    def observe_pause(self, left):
        if natural(left) > 100:
            raise ValueError("invalid full-game pause count")
        cap = left == 0
        self.pause_hits += int(cap and not self.at_cap)
        self.at_cap = cap


def price_table(bundle):
    """Read the verified, unnormalized static-prior triplets. Unknown fields stay absent."""
    manifest = bundle.manifest
    if manifest["ae"] is not True:
        raise ValueError("full-game pricing requires Advanced Edition priors")
    columns = {c["name"]: 3 * i for i, c in enumerate(manifest["columns"])}
    groups = {name: {} for name in ("crew_race", "weapon", "drone", "augment", "system")}
    for entry in manifest["vocab"]:
        kind = entry["namespace"]
        if kind not in groups or not entry["active"]:
            continue
        fields = {"cost": "common.cost"}
        if kind == "system":
            fields.update(startPower="system.startPower")
            fields.update({str(i): f"system.upgrade_cost_to_level.{i}" for i in range(2, 9)})
        record = {}
        row = bundle.matrix[entry["id"]]
        for field, col in fields.items():
            pos = columns[col]
            value, known, applies = row[pos : pos + 3]
            if known and applies:
                if value != int(value):
                    raise ValueError("noninteger blueprint price")
                record[field] = natural(int(value))
        for key in (entry["key"], *entry["aliases"]):
            groups[kind][key] = record
    return groups
