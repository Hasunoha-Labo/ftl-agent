"""The fight result lines from hand-made record lines (ftlenv/fightlog.py), and their check."""

import base64
import gzip
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from ftlenv import events
from ftlenv.fightlog import Fights

ROOT = Path(__file__).resolve().parents[1]
HOSTILE, DESTROYED, JUMPING, LOST = 0b1, 0b10, 0b1000, 0b10000
LASER = 0x4528FA  # ProjectileFactory::Update: a weapon's laser


def test_the_bridge_announces_the_format_the_record_reader_accepts():
    source = (ROOT / "env/vanilla/vbridge.cpp").read_text()
    (number,) = re.findall(r"const int32_t RECORD_FORMAT = (\d+);", source)
    assert int(number) == events.FORMAT


def status(frame, enemy, flags, enemy_hull=8, hull=30, missiles=8, drones=2, fuel=15, stage=None):
    return ["status", frame, enemy, flags, stage, enemy_hull, hull, missiles, drones, fuel]


def outcome(frame, what, enemy, enemy_hull=8, hull=30, number=1):
    return ["outcome", frame, what, number, enemy, HOSTILE, enemy_hull, hull, 8, 2, 15]


def given(frame, scrap=0, missiles=0, where="PauseLoop", items=0, outcome=1, full=(), crew=0, added=0, ship=(0, 0)):
    """A resources record; outcome: the number of the outcome event it belongs to (None: none); ship: whether
    the event puts or keeps a ship at the beacon, and a hostile one."""
    present, hostile = (bool(value) for value in ship)
    return ["resources", frame, where, scrap, 0, missiles, 0, items, list(full), present, hostile, crew, added, outcome]


def decision(n, frame, enemy="TEST_ENEMY", beacon=1):
    bars = {"power": 2, "battery_power": 0, "bonus_power": 0, "hack": 0}
    shields = {"id": 0, "name": "shields", "health": 2, "max_health": 2} | bars
    still = {"cloaked": False, "destroyed": False}
    ship = {"max_hull": 30, "systems": [shields], "weapons": []} | still
    crew = [{"id": 0, "number": 1, "owner": 0, "dead": False, "health": 100.0, "room": 1, "on_ship": 0}]
    return {
        "n": n,
        "raw": {
            "sim_frames": frame,
            "ship_updates": frame,
            "map": {"sector": 0, "here": beacon},
            "player": ship | {"crew": crew},
            "enemy": {"name": enemy, "max_hull": 8, "systems": [], "crew": []} | still,
        },
    }


def results(lines, summary=None):
    fights = Fights()
    out = [result for line in lines for result in fights.add(line)]
    return out + fights.finish(summary or {"outcome": "defeat"})


def shot(frame, owner, number, space=1):
    return [["make", frame, owner, number, "laser", "weapon", space, 0, 0]]


def test_a_kill_its_reward_and_a_hit_after_it():
    lines = [
        {"events": [["ship", 50, 1, False, True, True, None], status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [
                *shot(70, 0, 7),
                ["fire", 71, 0, 0, 7, 1, 10, 10, 0, "weapon"],
                ["area", 80, 1, 1, 7, 0x446F0F, True, False, False, 10, 10, 11],
                ["hull", 80, 1, 7, 0x4C0C12, 8, -3, 11, None, None],
            ],
            "after": 0,
        },
        decision(1, 90),
        {"events": [status(90, 1, HOSTILE | DESTROYED, enemy_hull=0), *shot(91, 1, 8, space=0)], "after": 1},
        {"events": [["hull", 100, 0, 8, 0x4C0C12, 30, 29, 1, None, None]], "after": 1},
        {"events": [outcome(270, "destroyed", 1, 0), given(270, scrap=20, missiles=1)], "after": 1},
        {"events": [status(271, 1, DESTROYED, enemy_hull=0)], "after": 1},
        decision(2, 300),
        {"events": [status(400, 1, DESTROYED | JUMPING, enemy_hull=0)], "after": 2},
    ]
    (line,) = results(lines)
    fight = line["fight"]
    assert fight["end"] == {"frame": 90, "seq": 6, "decision": 1, "how": "destroyed"}
    assert fight["start"] == {"frame": 60, "seq": 1, "decision": 0}
    assert fight["ships"]["enemy"]["start"]["hull"] == 8 and fight["ships"]["enemy"]["end"]["hull"] == 0
    # the write past 0 counts only to 0 (the game keeps the hull within 0 and its maximum)
    assert fight["damage"]["enemy"]["hull"] == {"laser/player/weapon": 8}
    assert fight["reward"]["scrap"] == 20 and fight["reward"]["missiles"] == 1
    assert fight["after_end"]["player"]["hull"] == {"laser/enemy/weapon": 1}
    assert fight["outcomes"] == [["destroyed", 270]]
    # the enemy's shot made after the kill is not this fight's
    assert fight["fired"] == [
        {"side": "player", "source": "weapon", "slot": 0, "name": None, "projectile": "laser", "fired": 1, "hit": 1}
    ]


def test_the_reward_is_what_its_own_outcome_events_gave_and_the_game_stored():
    lines = [
        {"events": [status(60, 2, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [outcome(500, "surrender", 2, number=4), given(500, where="CreateChoiceBox", outcome=4)],
            "after": 0,
        },
        decision(1, 510),
        # the accepted surrender: scrap, a weapon (the cargo full: to the full-cargo event), a drone, a crew
        # member asked for and added
        {
            "events": [given(520, scrap=30, items=0b011, full=["weapon"], crew=1, added=1, outcome=4, ship=(1, 0))],
            "after": 1,
        },
        {"events": [given(521, scrap=99, outcome=None), status(522, 2, 0)], "after": 1},  # a trade: not this fight's
        {"events": [status(700, 2, JUMPING)], "after": 1},
    ]
    (line,) = results(lines)
    fight = line["fight"]
    assert fight["end"]["how"] == "surrendered" and fight["reward_records"] == 2
    expected = {"scrap": 30, "weapon": 0, "drone": 1, "full_cargo": 1, "crew": 1}
    assert {key: fight["reward"][key] for key in expected} == expected


def test_a_refused_surrender_gives_nothing_and_a_choice_that_starts_the_next_fight_is_not_a_reward():
    lines = [
        {"events": [status(60, 2, HOSTILE)], "after": -1},
        decision(0, 60),
        {"events": [outcome(500, "surrender", 2, number=1), given(520, outcome=1)], "after": 0},  # refused
        {"events": [status(600, 2, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
        {"events": [outcome(601, "destroyed", 2, enemy_hull=0, number=2), given(601, scrap=12, outcome=2)], "after": 0},
        # an event choice at the beacon (no outcome of this fight) gives scrap and makes the next ship hostile
        {"events": [given(700, scrap=50, outcome=None), status(700, 3, HOSTILE)], "after": 0},
    ]
    first, second = (line["fight"] for line in results(lines))
    assert first["end"]["how"] == "destroyed" and first["reward"]["scrap"] == 12 and first["reward_records"] == 2
    assert second["enemy"] == 3 and second["reward_records"] == 0
    # hostility cleared after a surrender offer whose events made no peace: not an accepted surrender
    lines = [
        {"events": [status(60, 2, HOSTILE)], "after": -1},
        {"events": [outcome(500, "surrender", 2, number=1), given(520, outcome=1, ship=(1, 1))], "after": -1},
        {"events": [status(600, 2, 0)], "after": -1},
    ]
    (line,) = results(lines)
    assert line["fight"]["end"]["how"] == "hostility_ended"


def jump(frame, enemy, ship=0, flags=HOSTILE, fuel=15):
    return ["jump", frame, ship, "CommandGui::OnLoop", enemy, flags, 8, 30, 8, 2, fuel]


def test_a_jump_away_ends_at_the_jump_record_and_a_new_ship_is_a_new_fight():
    lines = [
        {"events": [status(60, 3, HOSTILE | JUMPING)], "after": -1},  # the flag still set from the jump here
        decision(0, 60),
        {
            "events": [status(120, 3, HOSTILE | JUMPING, enemy_hull=7), status(180, 3, HOSTILE, enemy_hull=7)],
            "after": 0,
        },
        {"events": [jump(299, 3, ship=1)], "after": 0},  # the enemy's own jump ends nothing
        {"events": [jump(300, 3, fuel=15), status(300, 3, HOSTILE | JUMPING, fuel=14)], "after": 0},  # ours
        {"events": [status(400, 4, HOSTILE | JUMPING, enemy_hull=8)], "after": 0},  # same class, next beacon
        decision(1, 420, beacon=2),
        {"events": [status(500, 4, HOSTILE | LOST, hull=0)], "after": 1},
    ]
    first, second = (line["fight"] for line in results(lines))
    assert (first["enemy"], first["end"]["how"], first["end"]["frame"]) == (3, "jumped_away", 300)
    assert first["end"]["seq"] == 4 and first["spent"]["fuel"] == 0  # before JumpLeave takes the fuel
    # it closes when the next fight begins (no arrival record here), with no reward
    assert first["end"]["note"] == "no_reward_before_close"
    assert (second["fight"], second["enemy"], second["end"]["how"]) == (2, 4, "ship_lost")


def test_a_second_hostile_ship_in_the_same_record_closes_the_first_and_is_a_fight_of_its_own():
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        # the next ship's state in the record that ends the first: enemy 2 hostile, hull 18
        {"events": [status(120, 2, HOSTILE, enemy_hull=18)], "after": 0},
        {"events": [*shot(130, 1, 5, space=0), ["hull", 140, 0, 5, 0x4C0C12, 30, 28, 2, None, None]], "after": 0},
        {"events": [status(200, 2, HOSTILE | DESTROYED, enemy_hull=0, hull=28)], "after": 0},
    ]
    first, second = (line["fight"] for line in results(lines))
    assert (first["enemy"], first["end"]["how"], first["end"]["frame"]) == (1, "enemy_gone", 120)
    assert first["ships"]["enemy"]["end"]["hull"] is None  # not the next ship's 18
    assert (second["enemy"], second["start"]["frame"], second["ships"]["enemy"]["start"]["hull"]) == (2, 120, 18)
    assert second["end"]["how"] == "destroyed" and second["damage"]["player"]["hull"] == {"laser/enemy/weapon": 2}
    assert first["damage"]["player"]["hull"] == {} and not first["fired"]


def test_the_same_ship_hostile_again_after_its_hostility_ended_is_a_fight_of_its_own():
    # WorldManager::UpdateLocation rewrites the hostility of the ship already there (0x63365c) and makes no
    # new one: a later event of the same beacon turns the same ship hostile again
    lines = [
        {"events": [status(60, 2, HOSTILE)], "after": -1},
        decision(0, 60),
        {"events": [status(300, 2, 0, enemy_hull=6)], "after": 0},
        decision(1, 320),
        {"events": [status(400, 2, HOSTILE, enemy_hull=6)], "after": 1},
        decision(2, 420),
        {"events": [status(500, 2, HOSTILE | DESTROYED, enemy_hull=0)], "after": 2},
    ]
    first, second = (line["fight"] for line in results(lines))
    assert (first["enemy"], first["end"]["how"], first["end"]["frame"]) == (2, "hostility_ended", 300)
    assert (second["enemy"], second["start"]["frame"], second["end"]["how"]) == (2, 400, "destroyed")
    assert second["ships"]["enemy"]["start"]["hull"] == 6


def test_a_getaway_or_a_fight_the_run_ended_in():
    lines = [
        {"events": [status(60, 5, HOSTILE)], "after": -1},
        {"events": [outcome(300, "escape", 5), status(301, 5, HOSTILE | 0b100)], "after": -1},
        {"events": [outcome(400, "gotaway", 5), status(401, 5, DESTROYED | 0b100)], "after": -1},
        {"events": [status(500, 6, HOSTILE)], "after": -1},
        # a shot made and never released (the run ended first): not fired, counted apart
        {"events": shot(550, 0, 9), "after": -1},
        {"events": [["hull", 560, 1, None, 0x4C0F89, 8, 7, 1, None, None]], "after": -1},  # the sun
    ]
    final = ["final", 600, 6, HOSTILE, None, 7, 30, 7, 2, 14]
    gone, open_ = (line["fight"] for line in results([*lines, {"events": [final], "after": -1}]))
    assert gone["end"]["how"] == "gotaway" and gone["end"]["note"] == "no_reward_before_close"
    # the fight the run ended in ends at the run's last state: its frame, hulls and what was spent
    end = {"frame": 600, "seq": 8, "decision": None, "how": "run_ended", "note": "run_ended", "run": "defeat"}
    assert open_["end"] == end
    assert open_["ships"]["enemy"]["end"]["hull"] == 7 and open_["damage"]["enemy"]["hull"] == {"site:0x4c0f89": 1}
    assert open_["spent"] == {"fuel": 1, "missiles": 1, "drone_parts": 0}
    assert [(row["fired"], row["unlaunched"]) for row in open_["fired"]] == [(0, 1)]
    assert fightcheck().own_numbers(open_, aided=False) == []
    # with no last state read (an environment fault) the end stays unknown and says so
    *_, unread = (line["fight"] for line in results(lines))
    assert unread["end"]["frame"] is None and unread["end"]["note"] == "no_final_state" and unread["spent"] is None


def test_a_hit_stands_ion_is_counted_and_a_shot_settled_in_the_next_fight_is_told_there():
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [
                *shot(70, 0, 7),
                ["fire", 70, 0, 0, 7, 1, 0, 0, 0, "weapon"],
                ["area", 80, 1, 2, 7, 0x446F0F, True, False, False, 0, 0, 2],
                ["area", 81, 1, 3, 7, 0x446F0F, False, False, False, 0, 0, 2],  # a later answer: the hit stands
                *shot(82, 0, 8),
                ["fire", 82, 0, 0, 8, 1, 0, 0, 0, "weapon"],
                ["system", 83, 1, 0, 8, 0x4C02BE, 0, 2, 2, 0, 1],  # ion on the shield system at the bubble
                *shot(85, 1, 9, space=0),
                ["fire", 85, 1, 0, 9, 0, 0, 0, 1, "weapon"],  # still in space when the fight closes
                # two writes before Ship::OnLoop keeps the hull within 0: each side is taken as kept
                ["hull", 86, 1, 7, 0x4C0C12, 1, -1, 2, None, None],
                ["hull", 86, 1, 7, 0x4C0C12, -1, -3, 2, None, None],
            ],
            "after": 0,
        },
        {"events": [status(90, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
        {"events": [["hull", 95, 0, None, 0x56904A, 20, 25, -5, None, None]], "after": 0},  # repaired after
        {"events": [status(100, 2, HOSTILE)], "after": 0},  # the next fight: the first closes
        {"events": [["area", 110, 0, 1, 9, 0x446F0F, True, False, False, 0, 0, 1]], "after": 0},
        {"events": [["area", 111, 0, 1, 9, 0x446F0F, True, False, False, 0, 0, 1]], "after": 0},  # told once
    ]
    first, second = (line["fight"] for line in results(lines))
    fates = {(row["side"], row["fired"]): row for row in first["fired"]}
    assert (fates["player", 2]["hit"], fates["player", 2]["in_space"], fates["enemy", 1]["in_space"]) == (1, 1, 1)
    assert first["damage"]["enemy"]["ion"] == {"laser/player/weapon": 1}
    assert first["damage"]["enemy"]["hull"] == {"laser/player/weapon": 1}  # 1 to 0, then nothing kept
    assert first["after_end"]["player"]["repair"] == {"site:0x56904a": 5}
    expected = [{"fight": 1, "side": "enemy", "projectile": "laser", "fate": "hit", "count": 1}]
    assert second["earlier_shots"] == expected and first["earlier_shots"] == []


def test_the_decisions_of_a_fight_are_found_by_their_place_in_the_record_not_their_frame():
    lines = [
        decision(0, 60),
        # a whole fight between two decisions: none of them is its start or end state
        {"events": [status(60, 1, HOSTILE), status(60, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
        decision(1, 60),  # the same frame (the game paused), written after the fight's end
        {"events": [status(61, 2, HOSTILE)], "after": 1},
        decision(2, 61),
        {"events": [status(61, 2, HOSTILE | DESTROYED, enemy_hull=0)], "after": 2},
        decision(3, 61),
    ]
    whole, other = (line["fight"] for line in results(lines))
    assert whole["start"]["decision"] is None and whole["end"]["decision"] is None
    assert (other["start"]["decision"], other["end"]["decision"]) == (2, 2)


def test_two_shots_that_meet_both_end_and_the_flagships_crew_dead_does_not_end_its_fight():
    lines = [
        {"events": [status(60, 9, HOSTILE, stage=3)], "after": -1},
        decision(0, 60),
        {
            "events": [
                *shot(70, 0, 7),
                ["fire", 70, 0, 0, 7, 1, 0, 0, 0, "weapon"],
                ["make", 71, 1, 8, "laser", "drone", 1, 0, 0],  # the flagship's defense drone
                ["down", 72, 0, 7, 8, 1],  # they meet: our missile is the one updated second
                outcome(80, "boss_automated", 9),  # its crew dead: it fights on
            ],
            "after": 0,
        },
        {"events": [status(90, 9, HOSTILE | DESTROYED, enemy_hull=0, stage=3)], "after": 0},
        {"events": [outcome(95, "boss_destroyed", 9, 0), outcome(95, "victory", 9, 0)], "after": 0},
    ]
    (line,) = results(lines)
    fight = line["fight"]
    assert (fight["stage"], fight["end"]["how"], fight["end"]["frame"]) == (3, "destroyed", 90)
    assert [what for what, _ in fight["outcomes"]] == ["boss_automated", "boss_destroyed", "victory"]
    assert {(row["side"], row.get("met_shot")) for row in fight["fired"]} == {("player", 1), ("enemy", 1)}


def test_the_game_order_a_surrender_accepted_and_a_getaway_after_the_destroyed_flag():
    lines = [
        {"events": [status(60, 2, HOSTILE)], "after": -1},
        # the choice (PauseLoop), the hostility cleared from it, then the chosen event's window (CreateChoiceBox)
        {"events": [outcome(500, "surrender", 2, number=1), given(510, outcome=1)], "after": -1},
        {
            "events": [status(510, 2, 0), given(510, scrap=12, where="CreateChoiceBox", outcome=1, ship=(1, 0))],
            "after": -1,
        },
        {"events": [status(600, 3, HOSTILE)], "after": -1},
        # the destroyed flag as it jumps away, then the got-away outcome event
        {"events": [status(700, 3, HOSTILE | DESTROYED | 0b100, enemy_hull=3)], "after": -1},
        {"events": [outcome(700, "gotaway", 3, enemy_hull=3, number=2)], "after": -1},
    ]
    accepted, gone = (line["fight"] for line in results(lines))
    assert (accepted["end"]["how"], accepted["end"]["frame"], accepted["reward"]["scrap"]) == ("surrendered", 510, 12)
    assert (gone["end"]["how"], gone["end"]["frame"]) == ("gotaway", 700)


def fightcheck():
    spec = importlib.util.spec_from_file_location("fightcheck", ROOT / "env/scripts/fightcheck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def closing(lines):
    """The run's last record line, as the bridge writes it at the controller's word: the state the records left."""
    told = [event for line in lines for event in line.get("events", ())]
    stands = [event for event in told if event[0] == "status"] or [status(0, 0, 0)]
    last = [line["n"] if "n" in line else line["after"] for line in lines]
    frame = max([event[1] for event in told] + [line["raw"]["sim_frames"] for line in lines if "raw" in line] + [0])
    return {"events": [["final", frame, *stands[-1][2:]]], "after": last[-1] if last else -1}


def run_file(path, lines, summary, tamper=None, final=True):
    fights = Fights()
    lines = [*lines, closing(lines)] if final and summary.get("record_format") else lines
    with gzip.open(path, "wt") as out:
        if summary.get("record_format"):
            out.write(json.dumps({"record": {"format": summary["record_format"]}}) + "\n")
        for line in lines:
            out.write(json.dumps(line) + "\n")
            for result in fights.add(line):
                out.write(json.dumps(tamper(result) if tamper else result) + "\n")
        for result in fights.finish(summary):
            out.write(json.dumps(result) + "\n")
        out.write(json.dumps({"summary": summary}) + "\n")


def test_the_check_recomputes_each_result_line_and_refuses_an_earlier_format(tmp_path):
    check = fightcheck().check
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {"events": [["hull", 80, 1, None, 0x4C871A, 8, 0, 8, 1, 3], status(90, 1, DESTROYED, 0)], "after": 0},
        {"events": [status(100, 1, DESTROYED | JUMPING, 0)], "after": 0},
        {"events": [["arrive", 160, 0]], "after": 0},  # the jump away ended: the fight closes
    ]
    summary = {"outcome": "defeat", "record_format": events.FORMAT}
    run_file(tmp_path / "1.jsonl.gz", lines, summary)
    assert check(tmp_path / "1.jsonl.gz") == ("ok", [])

    def more_scrap(result):
        result["fight"]["reward"]["scrap"] += 1
        return result

    run_file(tmp_path / "2.jsonl.gz", lines, summary, tamper=more_scrap)
    state, problems = check(tmp_path / "2.jsonl.gz")
    assert state == "differs" and "is not what its lines give" in problems[0]

    def hull_off(result):
        result["fight"]["ships"]["enemy"]["end"]["hull"] = 1
        return result

    run_file(tmp_path / "3.jsonl.gz", lines, summary, tamper=hull_off)
    assert any("enemy hull" in problem for problem in check(tmp_path / "3.jsonl.gz")[1])
    run_file(tmp_path / "4.jsonl.gz", lines, {"outcome": "defeat"})
    assert check(tmp_path / "4.jsonl.gz") == ("earlier", [])
    run_file(tmp_path / "5.jsonl.gz", lines, {"outcome": "defeat", "record_format": events.FORMAT + 1})
    assert check(tmp_path / "5.jsonl.gz") == ("later", [])
    # cut short: no summary line, or not whole gzip
    whole = (tmp_path / "1.jsonl.gz").read_bytes()
    with gzip.open(tmp_path / "1.jsonl.gz", "rt") as handle:
        rows = handle.readlines()
    with gzip.open(tmp_path / "6.jsonl.gz", "wt") as out:
        out.writelines(rows[:-1])
    assert check(tmp_path / "6.jsonl.gz") == ("incomplete", [])
    (tmp_path / "7.jsonl.gz").write_bytes(whole[: len(whole) // 2])
    assert check(tmp_path / "7.jsonl.gz")[0] == "unreadable"
    # an event line away from the decision it names
    run_file(tmp_path / "8.jsonl.gz", [*lines, {"events": [], "after": 3}], summary)
    state, problems = check(tmp_path / "8.jsonl.gz")
    assert state == "differs" and problems[0] == "line 8: record after decision 3 found after decision 0"


def test_the_counts_made_without_fightlog_find_what_the_result_line_cannot(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}

    def run(name, lines):
        run_file(tmp_path / name, lines, summary)
        return check(tmp_path / name)

    def at(n, frame, **player):
        row = decision(n, frame)
        row["raw"]["player"] |= {"hull": 30, "missiles": 8} | player
        return row

    # the hull records do not add up to the boundary records' hulls
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        {"events": [["hull", 80, 1, None, 0x4C871A, 8, 3, 5, 1, 3], status(90, 1, DESTROYED, 0)], "after": -1},
    ]
    state, problems = run("hull.jsonl.gz", lines)
    assert state == "differs" and any("the hull records give -5" in p for p in problems)
    # a fight's closing state already carries its reward: 2 missiles and 3 fuel below what was spent
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        {"events": [status(90, 1, 0, missiles=10, fuel=18)], "after": -1},
    ]
    state, problems = run("spent.jsonl.gz", lines)
    assert "fight 1: -2 missiles spent, 0 made by the weapons" in problems and "fight 1: -3 fuel spent" in problems
    # the state's missiles move with no shot made and nothing given
    state, problems = run("missiles.jsonl.gz", [at(0, 10), at(1, 20, missiles=7)])
    assert problems == ["decision 1: missiles 8 to 7, records -0 +0"]
    # a hostile enemy in the state, and no fight under way
    hostile = at(0, 10)
    hostile["raw"]["enemy"] |= {"hostile": True, "destroyed": False}
    state, problems = run("fights.jsonl.gz", [hostile])
    assert problems == ["decision 0: a hostile TEST_ENEMY and no fight under way"]


def crew(frame, ship, place, cause, change, health, projectile=None, died=False, drone=False, enemy=False, member=1):
    return ["crew", frame, ship, place, cause, change, 1, health, projectile, died, drone, enemy, member]


FIRE, MEDBAY, AREA_CREW, SHIP_DESTROYED = 0x483F93, 0x483E9D, 0x4C06D4, 0x4C787F


def test_crew_health_is_told_by_cause_with_deaths_and_drones_apart():
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [
                *shot(70, 0, 7),
                ["fire", 71, 0, 0, 7, 1, 10, 10, 0, "weapon"],
                crew(80, 1, 0, AREA_CREW, -30.0, 70.0, projectile=7, enemy=True),
                crew(80, 1, 1, AREA_CREW, -100.0, 0.0, projectile=7, died=True, enemy=True),
                crew(119, 0, 2, FIRE, -12.25, 87.75),
                crew(119, 0, 2, MEDBAY, 4.5, 92.25),
                crew(119, 0, 3, 0x48735B, -15.0, 0.0, drone=True),  # a boarding drone of ours in a fight
                crew(119, 1, 2, 0x123456, -1.0, 99.0, enemy=True),  # a cause the code has no name for
            ],
            "after": 0,
        },
        {"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
        {"events": [crew(210, 1, 0, SHIP_DESTROYED, -70.0, 0.0, died=True, enemy=True)], "after": 0},
    ]
    (line,) = results(lines)
    enemy, player = line["fight"]["damage"]["enemy"], line["fight"]["damage"]["player"]
    assert enemy["crew"] == {"laser/player/weapon": 130.0, "site:0x123456": 1.0}
    assert enemy["deaths"] == {"laser/player/weapon": 1}
    assert player["crew"] == {"fire": 12.25} and player["crew_healed"] == {"medbay": 4.5}
    assert player["drones"] == {"melee": 15.0} and player["deaths"] == {}
    late = line["fight"]["after_end"]["enemy"]
    assert late["crew"] == {"ship_destroyed": 70.0} and late["deaths"] == {"ship_destroyed": 1}


def test_the_check_ties_each_crew_member_s_health_to_its_crew_records(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}

    def at(n, frame, health):
        row = decision(n, frame)
        row["raw"]["player"]["crew"][0] |= {"name": "A", "health": health}
        return row

    lines = [at(0, 60, 100.0), {"events": [crew(100, 0, 0, FIRE, -12.25, 87.75)], "after": 0}, at(1, 120, 87.75)]
    run_file(tmp_path / "1.jsonl.gz", lines, summary)
    assert check(tmp_path / "1.jsonl.gz") == ("ok", [])
    with pytest.raises(ValueError, match="recorded in an earlier format"):
        Fights().add({"events": [lines[1]["events"][0][:-1]]})
    no_calls = list(lines[1]["events"][0])
    no_calls[1 + events.FIELDS["crew"].index("calls")] = 0
    run_file(tmp_path / "zero.jsonl.gz", [lines[0], {"events": [no_calls], "after": 0}, lines[-1]], summary)
    assert check(tmp_path / "zero.jsonl.gz")[0] == "differs"
    run_file(
        tmp_path / "aided.jsonl.gz",
        [lines[0], {"events": [no_calls], "after": 0}, lines[-1]],
        summary | {"cheat": True},
    )
    assert any("calls 0" in problem for problem in check(tmp_path / "aided.jsonl.gz")[1])
    lines[-1] = at(1, 120, 87.5)  # a change the record does not hold
    run_file(tmp_path / "2.jsonl.gz", lines, summary)
    state, problems = check(tmp_path / "2.jsonl.gz")
    assert state == "differs" and problems == ["decision 1: player crew 0 health 100.0 to 87.5, records -12.25"]
    lines[1] = {"events": [crew(100, 0, 0, 0x123456, -12.5, 87.5)], "after": 0}  # a cause with no name
    run_file(tmp_path / "3.jsonl.gz", lines, summary)
    assert check(tmp_path / "3.jsonl.gz")[1] == [
        "crew record at frame 100: cause 0x123456 has no name (events.CREW_CAUSES)"
    ]


def tile(frame, ship, room, x, y, started, seen, shot=None, kind="fire_tile"):
    return [kind, frame, ship, room, shot, x, y, started, seen]


def test_fires_are_told_by_cause_and_their_ends_by_where_they_were_seen():
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [
                *shot(70, 0, 7),
                ["fire", 71, 0, 0, 7, 1, 10, 10, 0, "weapon"],
                tile(80, 1, 2, 3, 4, True, "hit", shot=7),
                tile(90, 1, 2, 4, 4, True, "loop"),  # it spread
                tile(95, 0, 5, 1, 1, True, "reply"),  # outside any update: an event's
                tile(150, 1, 2, 3, 4, False, "loop"),
                tile(81, 1, 2, 140, 70, True, "hit", shot=7, kind="breach"),
                tile(160, 1, 2, 140, 70, False, "loop", kind="breach"),
            ],
            "after": 0,
        },
        {"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
        {"events": [tile(210, 1, 2, 4, 4, False, "loop")], "after": 0},
    ]
    (line,) = results(lines)
    enemy, player = line["fight"]["damage"]["enemy"], line["fight"]["damage"]["player"]
    assert enemy["fires"] == {"laser/player/weapon": 1, "loop": 1} and enemy["fires_out"] == {"loop": 1}
    assert enemy["breaches"] == {"laser/player/weapon": 1} and enemy["breaches_out"] == {"loop": 1}
    assert player["fires"] == {"reply": 1} and player["fires_out"] == {}
    assert line["fight"]["after_end"]["enemy"]["fires_out"] == {"loop": 1}


def test_the_check_ties_each_room_s_fires_and_breaches_to_their_records(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}

    def at(n, frame, player_fires, enemy_fires=0, holes=0):
        row = decision(n, frame)
        row["raw"]["player"]["rooms"] = [
            {"id": 0, "fires": 0, "breaches": 0},
            {"id": 1, "fires": player_fires, "breaches": holes},
        ]
        row["raw"]["enemy"]["rooms"] = [{"id": 0, "fires": enemy_fires, "breaches": 0}]
        return row

    burning = [
        tile(100, 0, 1, 2, 2, True, "hit"),
        tile(101, 0, 1, 3, 2, True, "loop"),
        tile(110, 0, 1, 2, 2, False, "loop"),
    ]
    lines = [at(0, 60, 0), {"events": burning, "after": 0}, at(1, 120, 1)]
    run_file(tmp_path / "1.jsonl.gz", lines, summary)
    assert check(tmp_path / "1.jsonl.gz") == ("ok", [])
    lines[-1] = at(1, 120, 2)  # a tile the record did not see stop
    run_file(tmp_path / "2.jsonl.gz", lines, summary)
    state, problems = check(tmp_path / "2.jsonl.gz")
    assert state == "differs" and problems == ["decision 1: player room 1 fires 0 to 2, records +1"]
    # another enemy made between the decisions: its tiles are followed anew, not checked
    lines = [at(0, 60, 0, enemy_fires=3), {"events": [["ship", 90, 2, 0, 1, 1, -1]], "after": 0}, at(1, 120, 0)]
    run_file(tmp_path / "3.jsonl.gz", lines, summary)
    assert check(tmp_path / "3.jsonl.gz") == ("ok", [])
    # a breach the record does not hold, and one it does
    lines = [at(0, 60, 0), {"events": [], "after": 0}, at(1, 120, 0, holes=1)]
    run_file(tmp_path / "4.jsonl.gz", lines, summary)
    assert check(tmp_path / "4.jsonl.gz")[1] == ["decision 1: player room 1 breaches 0 to 1, records +0"]
    lines[1]["events"] = [tile(90, 0, 1, 140, 70, True, "hit", kind="breach")]
    run_file(tmp_path / "5.jsonl.gz", lines, summary)
    assert check(tmp_path / "5.jsonl.gz") == ("ok", [])


def test_intruders_are_told_by_how_and_the_check_ties_them_to_the_crew_lists(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}
    came = ["intruder", 80, 0, 1, 1, True, "boarded", 2, False]
    died = ["intruder", 90, 0, 1, 1, False, "died", 2, False]
    drone = ["intruder", 91, 0, 2, 1, True, "boarded", 2, True]
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {"events": [came, died, drone], "after": 0},
        {"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
    ]
    (line,) = results(lines)
    player = line["fight"]["damage"]["player"]
    assert player["intruders"] == {"boarded": 1, "boarded/drone": 1} and player["intruders_out"] == {"died": 1}

    def at(n, frame, intruders, dead=0):
        row = decision(n, frame)
        aboard = {"owner": 1, "intruder": True, "room": 2, "on_ship": 0}
        living = [{"id": 1 + i, "number": 5 + i, "dead": False, "health": 50.0} for i in range(intruders)]
        gone = [{"id": 9 + i, "number": 9 + i, "dead": True, "health": 0.0} for i in range(dead)]
        row["raw"]["player"]["crew"] += [aboard | member for member in living + gone]
        return row

    for number, (after, found) in enumerate([(at(1, 120, 1), []), (at(1, 120, 0, 1), ["0 to 0, records +1"])]):
        lines = [at(0, 60, 0), {"events": [came], "after": 0}, after]
        run_file(tmp_path / f"{number}.jsonl.gz", lines, summary)
        assert check(tmp_path / f"{number}.jsonl.gz")[1] == [f"decision 1: player intruders {f}" for f in found]


def made(number, kind, maker="weapon", owner=1, space=0, fired=True):
    """A shot let into space: its make record and, where it is launched, its fire record."""
    out = [["make", 70, owner, number, kind, maker, space, 0, 0]]
    if fired and maker in events.LAUNCHED:
        by = {"asteroids": "asteroids", "defense": "battery"}.get(maker, "weapon")
        out.append(["fire", 71, owner, 0 if by == "weapon" else None, number, space, 0, 0, owner, by])
    return out


def ended(number, kind, *flags, by="space", frame=90):
    bits = sum(1 << events.FLAGS.index(name) for name in flags)
    return ["end", frame, 1, number, bits, by, 0, 0, -120, 40, kind]


def verdict(number, kind, before, after, left=0):
    return ["verdict", 80, 0, number, kind, before, after, 0, left]


CHECKED, PIERCED, SUPER = 1, 2, 4


def test_what_became_of_each_kind_of_shot_is_read_from_its_own_records():
    cases = {  # number: (its kind and maker, what the game did, its fate)
        1: (("beam", "weapon"), [verdict(1, "beam", PIERCED, CHECKED), ended(1, "beam")], "stopped"),
        2: (
            ("beam", "weapon"),
            [verdict(2, "beam", PIERCED, CHECKED | PIERCED, 1), ["beam", 81, 0, 3, 2, None, 1, 5, 5], ended(2, "beam")],
            "hit",
        ),
        # stopped, then the layer fell: into a room, or past every room
        3: (
            ("beam", "weapon"),
            [
                verdict(3, "beam", PIERCED, CHECKED),
                verdict(3, "beam", CHECKED, CHECKED | PIERCED, 1),
                ["beam", 82, 0, 3, 3, None, 1, 5, 5],
                verdict(3, "beam", CHECKED | PIERCED, CHECKED),
                ended(3, "beam"),
            ],
            "hit",
        ),
        4: (
            ("beam", "weapon"),
            [verdict(4, "beam", PIERCED, CHECKED), verdict(4, "beam", CHECKED, CHECKED | PIERCED, 1), ended(4, "beam")],
            "no_room",
        ),
        5: (("beam", "weapon"), [ended(5, "beam", "dead")], "not_reached"),
        6: (("bomb", "weapon"), [verdict(6, "bomb", 0, 1), ended(6, "bomb")], "missed"),
        7: (("bomb", "weapon"), [verdict(7, "bomb", 0, 2), ended(7, "bomb")], "stopped"),
        8: (
            ("bomb", "weapon"),
            [["area", 80, 0, 4, 8, 0x433A1A, True, True, False, 9, 9, 2], verdict(8, "bomb", 0, 4), ended(8, "bomb")],
            "hit",
        ),
        9: (("defense shot", "defense"), [verdict(9, "defense shot", 0, 2), ended(9, "defense shot")], "missed"),
        10: (("asteroid", "asteroids"), [ended(10, "asteroid", "missed", "dead", "passed_target")], "flew_out"),
        11: (
            ("missile", "weapon"),
            [["drone_hit", 80, 0, "combat", 11, 1, False, True, 0.0, 55, 2, 0], ended(11, "missile", "started_death")],
            "met_drone",
        ),
        # dodged by a drone: it flies on
        12: (
            ("laser", "weapon"),
            [["drone_hit", 80, 0, "combat", 12, 0, True, False, 0.0, 55, 1, 0], ended(12, "laser", "dead")],
            "flew_out",
        ),
        13: (("laser", "weapon"), [ended(13, "laser", "dead", by="cleared")], "cleared"),
        14: (("laser", "weapon"), [], "in_space"),
        15: (("laser", "weapon"), [ended(15, "laser", "started_death")], "unknown"),
    }
    for number, ((kind, maker), records, fate) in cases.items():
        lines = [
            {"events": [status(60, 1, HOSTILE), *made(number, kind, maker), *records], "after": -1},
            {"events": [status(95, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": -1},
        ]
        (line,) = results(lines)
        (row,) = line["fight"]["fired"]
        assert (number, row["fired"], row.get(fate)) == (number, 1, 1)
        # the same from the records alone, without ftlenv/fightlog.py
        of = [events.named(e) for e in records]
        assert (number, fightcheck().fate_again(of, kind)) == (number, fate)


def test_a_shot_that_never_left_its_queue_is_not_fired_and_one_its_weapon_freed_is_no_shot():
    lines = [
        {"events": [status(60, 1, HOSTILE), *made(1, "asteroid", "asteroids", fired=False)], "after": -1},
        {"events": [*made(2, "laser", fired=False), ended(2, "laser", by="weapon")], "after": -1},
        {"events": [status(95, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": -1},
    ]
    (line,) = results(lines)
    assert {(row["projectile"], row["fired"], row["unlaunched"]) for row in line["fight"]["fired"]} == {
        ("asteroid", 0, 1),
        ("laser", 0, 1),
    }


def test_the_check_finds_a_fate_that_is_not_its_records_and_a_shot_in_space_the_record_lost(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}

    def at(n, frame, *types):
        row = decision(n, frame)
        row["raw"]["space"] = {"projectiles": [{"type": number} for number in types]}
        return row

    lines = [
        {"events": [status(60, 1, HOSTILE), *made(5, "missile"), *made(6, "beam")], "after": -1},
        at(0, 75, 3, 5),
        {"events": [ended(5, "missile", "dead"), verdict(6, "beam", PIERCED, CHECKED), ended(6, "beam")], "after": 0},
        at(1, 95),
        {"events": [status(96, 1, 0), ["arrive", 160, 0]], "after": 1},
    ]
    run_file(tmp_path / "1.jsonl.gz", lines, summary)
    assert check(tmp_path / "1.jsonl.gz") == ("ok", [])

    def hit_instead(result):
        row = next(row for row in result["fight"]["fired"] if row["projectile"] == "beam")
        row["hit"] = row.pop("stopped")
        return result

    run_file(tmp_path / "2.jsonl.gz", lines, summary, tamper=hit_instead)
    assert any("the records give {('enemy', 'beam', 'stopped'): 1}" in p for p in check(tmp_path / "2.jsonl.gz")[1])
    # a shot the state still has and the record has freed
    run_file(tmp_path / "3.jsonl.gz", [*lines[:3], at(1, 95, 3), lines[4]], summary)
    assert check(tmp_path / "3.jsonl.gz")[1] == ["decision 1: in space {'missile': 1}, the records give {}"]
    # a shot freed for no reason the record says
    lines[2]["events"][0] = ended(5, "missile", "started_death")
    run_file(tmp_path / "4.jsonl.gz", lines, summary)
    assert "fight 1: a shot freed for no reason the record says" in check(tmp_path / "4.jsonl.gz")[1]


CLOAK, SEND = 0x5DBDF9, 0x421094  # act sites: the AI's cloak, the AI's teleport


def power(frame, before, after, ship=0, battery=(0, 0), where="loop"):
    return ["power", frame, ship, "shields", 0, where, before, after, *battery, 0, 0]


def switch(frame, system, before, after, where="ai", target=None):
    return ["switch", frame, 1, system, 0, where, before, after, target]


def act(frame, what, before, after, by="ai", about=None, limits=(None, None)):
    return ["act", frame, 1, what, by, 0, about, before, after, *limits]


def unit(frame, slot, before, after, kind="weapon", drone=None, number=None):
    return ["unit", frame, 1, slot, "ai", kind, before, after, drone, number]


def intent(frame, before, after):
    return ["intent", frame, 1, "ai", before, after, 15.0]


def request(frame, before, after, by="ai", room=(-1, -1)):
    site = next(site for site, name in events.REQUEST_SITES.items() if name == by)
    return ["request", frame, 1, by, site, before, after, *room]


def test_the_records_of_a_ship_s_controls_are_decoded_by_name():
    numbers = {kind: number for number, kind in events.KINDS.items()}

    def decode(kind, slot, *values):
        values = [*values, *[0] * (7 - len(values))]
        packed = events.RECORD.pack(40, numbers[kind], 1, slot, events.NO_SHOT, *values)
        return events.named(events.decode(base64.b64encode(packed))[0])

    row = decode("power", 0, 1 | 3 << 8, 2, 0, 1, 0, 0, 0)
    assert (row["system"], row["place"], row["where"]) == ("shields", 3, "ai")
    assert (row["power_before"], row["power_after"], row["battery_before"], row["battery_after"]) == (2, 0, 1, 0)
    assert decode("act", 0, CLOAK, -1, 0, 1)["by"] == "ai"
    assert decode("act", 8, 0x1234, 4, 0, 2, SEND)["by"] == "ai"  # a teleport: the call of InitiateTeleport
    assert decode("act", 0, 0x1234, -1, 0, 1)["by"] == "0x1234"  # no name: the check reports it
    assert decode("act", 2, 0x5E108D, 6, 0, 1)["about"] == "pilot"
    row = decode("switch", 15, 0, 2, 3, 6)
    assert (row["system"], row["before"], row["after"], row["target"]) == ("hacking", 2, 3, "pilot")
    row = decode("unit", 2, 0, 1, 3, 7, 1, 88)
    assert (row["list"], row["slot"], row["drone"], row["number"]) == ("drone", 2, "combat", 88)
    with pytest.raises(ValueError, match="unknown kind of drone"):
        decode("unit", 2, 0, 1, 3, 7, 6, 88)


def test_what_a_ship_did_is_counted_by_what_and_by_whom():
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        decision(0, 60),
        {
            "events": [
                act(70, "cloak", 0, 1),
                switch(70, "cloaking", 0, 1),
                power(70, 2, 1),
                act(90, "cloak", 1, 0, "expired"),
                unit(91, 0, 1, 3),
                unit(91, 0, 1, 7, "drone", "combat", 5),
                unit(92, 0, 7, 15, "drone", "combat", 5),
                intent(93, 0, 2),
            ],
            "after": 0,
        },
        {"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": 0},
    ]
    (line,) = results(lines)
    actions = line["fight"]["actions"]
    assert actions["player"] == {"power/loop": 1}
    assert actions["enemy"] == {
        "cloak_off/expired": 1,
        "cloak_on/ai": 1,
        "drone_dead/ai": 1,
        "drone_out/ai": 1,
        "escaping/ai": 1,
        "weapon_on/ai": 1,
    }


def test_the_check_ties_a_ship_s_systems_to_the_records_of_its_controls(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}

    def at(n, frame, **system):
        row = decision(n, frame)
        row["raw"]["player"]["systems"][0] |= system
        return row

    def run(name, *lines):
        run_file(tmp_path / f"{name}.jsonl.gz", list(lines), summary)
        return check(tmp_path / f"{name}.jsonl.gz")

    moved = {"events": [power(70, 2, 1), power(80, 1, 0)], "after": 0}
    assert run("ok", at(0, 60), moved, at(1, 120, power=0)) == ("ok", [])
    lost = {"events": [power(80, 1, 0)], "after": 0}
    assert run("lost", at(0, 60), lost, at(1, 120, power=0))[1] == [
        "decision 1: player shields power 2, a record says 1 to 0"
    ]
    assert run("none", at(0, 60), at(1, 120, hack=2))[1] == [
        "decision 1: player shields hack 0 to 2, the records end at 0"
    ]
    cloaked = at(1, 120)
    cloaked["raw"]["enemy"]["cloaked"] = True
    assert run("cloak", at(0, 60), cloaked)[1] == ["decision 1: enemy cloaked 0 to 1, the records end at 0"]
    cloaked["raw"]["enemy"]["destroyed"] = True  # a destroyed ship's mark is no longer written
    assert run("gone", at(0, 60), cloaked) == ("ok", [])


def test_the_check_ties_the_acts_to_what_they_did():
    def problems(*rows):
        records = [events.named(row) | {"seq": n} for n, row in enumerate(rows)]
        full, unfit = module.unrolled(records)
        assert unfit == []
        return module.recount_acts(records, full) + module.recount_chains(full) + module.recount_drone_hits(records)

    module = fightcheck()
    later = power(900, 2, 1)  # the record goes on past the second the effects have
    on, seen = act(70, "cloak", 0, 1), switch(70, "cloaking", 0, 1)
    assert problems(on, seen, later) == []
    assert problems(on, later) == ["frame 70: the act cloak (ai) and no switch record of it"]
    assert problems(seen, later) == ["frame 70: cloaking 0 to 1 and no act did it"]
    assert problems(act(70, "hack", None, 1, about="pilot"), switch(71, "hacking", 0, 1, "loop", "pilot"), later) == []
    order, sent = act(70, "hack", None, 1, about="pilot"), switch(71, "hacking", 0, 1, "loop", "doors")
    assert problems(sent, later) == ["frame 71: a hacking drone sent to doors, the order is of None"]
    assert problems(order, sent, later) == ["frame 71: a hacking drone sent to doors, the order is of pilot"]
    sent = switch(71, "hacking", 0, 1, "loop", "pilot")
    other, again = act(70, "hack", "pilot", 1, about="doors"), act(71, "hack", "doors", 1, about="pilot")
    assert problems(order, other, again, sent, later) == []  # drawn anew each frame, the last one sent
    assert problems(order, again, sent, later) == [
        "frame 71: a hack ordered where one of doors waited, and the order before is of pilot"
    ]
    assert problems(order, later) == ["frame 70: a hack ordered of a powered system and no drone sent"]
    unpowered = ["power", 70, 1, "hacking", 6, "ai", 1, 0, 0, 0, 0, 0]  # the order waits for power
    assert problems(order, unpowered, later) == [] == problems(order, unpowered, ["switch", 400, *sent[2:]], later)
    unnamed = problems(act(70, "return", 0, 0, "0x1234", 4), later)
    assert unnamed == ["frame 70: the act return came through 0x1234 (events.ACT_SITES)"]
    surge = act(70, "surge_drones", 0, 0)  # its drones are new, or those of the one before, dead since
    for out in (unit(71, 0, 0, 7, "surge_drone"), unit(71, 0, 15, 7, "surge_drone")):
        assert problems(surge, out, later) == []
        assert problems(out, later) == ["frame 71: unit surge_drone and no act surge_drones before it"]
    assert problems(surge, unit(90, 0, 7, 15, "surge_drone"), later) == [
        "frame 70: the act surge_drones of 1 and 0 unit records of it"
    ]
    came = ["intruder", 102, 0, 1, 1, True, "boarded", 4, False]
    asked, sent = [request(69, 0, 2), request(70, 2, 0, "taken")], act(70, "send", 0, 2, about=4)
    assert problems(*asked, sent, came, came, later) == []
    assert problems(*asked, sent, came, later) == ["frame 70: the act send of 2 and 1 intruder records of it"]
    assert problems(*asked, sent, status(80, 1, HOSTILE | DESTROYED), later) == []  # the ship died first
    assert problems(sent, came, came, later) == ["frame 70: a teleport (send) nobody asked for"]
    assert problems(*asked, later) == ["frame 70: a teleport asked for (send) was taken and no act of it"]
    assert problems(intent(80, 0, 1), outcome(80, "surrender", 1), later) == []
    assert problems(intent(80, 0, 2), outcome(80, "surrender", 1), later) == [
        "frame 80: surrender and no intent record of it"
    ]
    # a switch record lost between two others
    off = [act(80, "cloak", 1, 0), act(90, "cloak", 0, 1), switch(90, "cloaking", 0, 1), later]
    assert "frame 90: switch 0 to 1, the record before left 1" in problems(on, seen, *off)
    hit = ["drone_hit", 70, 1, "combat", 9, 1, False, True, 0.0, 5, 1, 0]
    flies, dead = unit(60, 0, 1, 7, "drone", "combat", 5), unit(116, 0, 7, 15, "drone", "combat", 5)
    assert problems(flies, hit, dead, later) == []
    assert problems(flies, hit, later) == ["frame 70: the combat drone 5 a shot destroyed never goes dead"]


def test_the_check_counts_what_a_ship_did_again(tmp_path):
    check = fightcheck().check
    summary = {"outcome": "defeat", "record_format": events.FORMAT}
    lines = [
        {"events": [status(60, 1, HOSTILE)], "after": -1},
        {"events": [act(70, "cloak", 0, 1), switch(70, "cloaking", 0, 1), intent(71, 0, 2)], "after": -1},
        {"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": -1},
        {"events": [["arrive", 900, 0]], "after": -1},
    ]

    def one_more(result):
        result["fight"]["actions"]["enemy"]["cloak_on/ai"] += 1
        return result

    run_file(tmp_path / "1.jsonl.gz", lines, summary, tamper=one_more)
    assert any("enemy actions" in problem for problem in check(tmp_path / "1.jsonl.gz")[1])
    records = [row for row in lines if "events" in row]
    rows = [events.named(event) | {"seq": n} for n, event in enumerate(e for line in records for e in line["events"])]
    (line,) = results(lines)
    assert fightcheck().recount_actions([line["fight"]], rows) == []


def decoded(kind, ship, slot, *values):
    number = next(number for number, name in events.KINDS.items() if name == kind)
    packed = events.RECORD.pack(40, number, ship, slot, events.NO_SHOT, *values, *[0] * (7 - len(values)))
    return events.named(events.decode(base64.b64encode(packed))[0])


REPAIR_PILOT = 1 | (6 + 1) << 8  # a task as the bridge packs it: to repair, the pilot's system


def test_where_the_crew_is_sent_and_the_doors_are_decoded_by_name():
    row = decoded("order", 1, 2, 0x5DD8E8, 4, 1, 1, 1, REPAIR_PILOT, 1 | 5 << 8)
    assert (row["by"], row["room"], row["bound"], row["in_room"], row["goes"]) == ("ai_assign", 4, 1, 1, True)
    assert (row["task"], row["task_system"], row["owner"], row["place"]) == ("repair", "pilot", 1, 2)
    assert row["member"] == 5
    row = decoded("order", 0, 0, 0x50C4E1, 4, 1, 1, 0, -1, 0)  # the player's: for no task
    assert (row["by"], row["goes"], row["task"], row["task_system"]) == ("player", False, None, None)
    row = decoded("task", 1, 2, 0x5DD90F, 4, 1, REPAIR_PILOT, 4, 1)
    assert (row["task_before"], row["system_before"], row["room_before"]) == ("idle", None, 1)
    assert (row["task"], row["system"], row["room"], row["by"]) == ("repair", "pilot", 4, "ai_assign")
    assert row["member"] is None
    assert decoded("task", 1, 2, 0, REPAIR_PILOT, 4, 4, 4, 1, 5)["by"] == "cleared"  # idle, and no call seen
    assert decoded("task", 1, 2, 0, 4, 4, REPAIR_PILOT, 4, 1, 5)["by"] == "unseen"
    row = decoded("door", 1, 7, 0x5DCC6D, 3, -1, 8, 9, 2, 5)  # an airlock opened against a fire
    assert (row["by"], row["door"], row["room1"], row["room2"]) == ("ai_fire", 7, 3, None)
    assert (row["open_before"], row["open"], row["airlock"], row["for_room"], row["task_room"]) == (0, 1, 1, 2, 5)
    changed = {(0, 3): "broken", (0, 1): "unseen", (1, 4): "lockdown", (1, 0): "unseen", (3, 18): "hacked"}
    for (before, after), by in changed.items():  # a door found changed, no order seen
        assert decoded("door", 1, 7, 0, 3, 4, before, after, -1, -1)["by"] == by
    row = decoded("repeats", 1, 7, 36, 0x5DCAE3, 12, 30, 18, 1)
    assert (row["of"], row["first"], row["last"], row["more"]) == ("door", 12, 30, 18)
    for wrong in (("order", 1, 2, 0x1234), ("task", 1, 2, 0x1234), ("door", 1, 7, 0x1234), ("repeats", 1, 7, 28)):
        with pytest.raises(ValueError, match="unknown"):
            decoded(*wrong)


def order(frame, place, room, by="ai_assign", goes=True, task="repair", owner=1, bound=1, aboard=None, spot=None):
    aboard = owner if aboard is None else aboard
    to = [room, bound, 1, goes, spot, False]
    return ["order", frame, aboard, place, by, 0x5DD8E8, *to, task, task and "pilot", owner, aboard, 5]


def repeats(frame, of, first, last, more, lines=1, place=7, site=0x4A4F54, owner=1, member=None, airlock=False):
    return ["repeats", frame, 1, place, of, site, first, last, more, lines, owner, member, airlock]


def task(frame, place, before, after, by="ai_assign"):
    old, new = ((name, "pilot" if name == "repair" else None) for name in (before, after))
    stood = None if before == "idle" else 1
    return ["task", frame, 1, place, by, 0x5DD90F, *old, stood, *new, 4, 1, 5]


def door(frame, number, before, after, by="ai_breach", airlock=False):
    return ["door", frame, 1, number, by, 0x4A4F54, 1, 2, before, after, False, False, airlock, 1, None]


def test_where_the_crew_was_sent_and_the_doors_are_counted_for_the_ship_whose_crew_or_door_it_is():
    boarder = order(95, 4, 2, "ai_intruders", task="intruders")
    boarder[2] = 0  # in the player's list: the enemy's crew all the same
    records = [order(70, 0, 4), task(70, 0, "idle", "repair"), order(80, 1, 4, goes=False), door(90, 7, True, False)]
    records += [door(91, 7, False, False), repeats(99, "door", 91, 97, 6), boarder]
    lines = [{"events": [status(60, 1, HOSTILE)], "after": -1}, {"events": records, "after": -1}]
    lines.append({"events": [status(200, 1, HOSTILE | DESTROYED, enemy_hull=0)], "after": -1})
    (line,) = results(lines)
    assert line["fight"]["actions"]["player"] == {}
    assert line["fight"]["actions"]["enemy"] == {
        "again_door/ai_breach": 6,
        "door_closed/ai_breach": 1,
        "door_closed_again/ai_breach": 1,
        "order_intruders/ai_intruders": 1,
        "order_repair/ai_assign": 1,
        "order_repair_not_moved/ai_assign": 1,
        "task_repair/ai_assign": 1,
    }
    rows = [events.named(e) | {"seq": n} for n, e in enumerate(e for row in lines for e in row["events"])]
    full, unfit = fightcheck().unrolled(rows)
    assert unfit == [] and fightcheck().recount_actions([line["fight"]], full) == []
    line["fight"]["actions"]["enemy"]["again_door/ai_breach"] = 5
    assert "enemy actions" in fightcheck().recount_actions([line["fight"]], full)[0]


def rows_of(*lines):
    """The records and decisions of these lines, as fightcheck reads them."""
    return fightcheck().stream_of(lines)


def stands(number, room, aboard=1, owner=1, place=0, at_goal=True, x=17, y=17, health=100):
    """A crew member as the state has it."""
    mine = {"id": place, "number": number, "owner": owner, "room": room, "on_ship": aboard, "at_goal": at_goal}
    return mine | {"name": "A", "species": "human", "dead": False, "x": x, "y": y, "health": health}


def test_the_check_ties_the_crew_s_orders_to_where_it_stands_and_to_the_ai_s_tasks():
    module = fightcheck()

    def at(n, frame, room):
        row = decision(n, frame) | {"actions": [], "results": []}
        row["raw"]["enemy"]["crew"] = [stands(5, room)]
        return row

    def problems(*lines):
        records, decisions = rows_of(*lines)
        return module.recount_orders(records, module.unrolled(records)[0], decisions, False)

    stood = at(0, 60, 1), at(1, 65, 1)
    sent = {"events": [order(70, 0, 4), task(70, 0, "idle", "repair")], "after": 1}
    assert problems(*stood, sent, at(2, 120, 4)) == []
    assert problems(*stood, sent, at(2, 120, 2)) == []  # on its way
    unsent = ["decision 2: crew 5 aboard ship 1 from room 1 to 4, not sent"]
    assert problems(*stood, at(2, 120, 4)) == unsent
    refused = {"events": [order(70, 0, 4, goes=False)], "after": 1}
    assert problems(*stood, refused, at(2, 120, 4)) == unsent
    other = {"events": [order(70, 0, 4), task(70, 0, "idle", "fire")], "after": 1}
    assert problems(*stood, other, at(2, 120, 4)) == [
        "frame 70: an order for repair pilot, and the task is ('fire', None)"
    ]
    gap = {"events": [order(70, 0, 4, task=None), order(71, 0, 3, task=None, bound=2)], "after": 1}
    assert problems(gap) == ["frame 71: an order of a member bound for 2, sent to 4 before"]
    lost = {"events": [task(70, 0, "idle", "fire"), task(71, 0, "breach", "idle")], "after": 1}
    assert "the record before left ('fire'" in problems(lost)[1]
    assert "by ai_assign and no order of it" in problems(lost)[0]
    unseen = {"events": [task(70, 0, "idle", "fire", "unseen")], "after": 1}
    assert "by nothing the record knows" in problems(unseen)[0]
    ours = at(0, 60, 1) | {"actions": [{"type": "move", "crew": 2, "room": 5}], "results": [{"ok": True}]}
    # the handle is the place among our living: one aboard that is not ours and one of ours dead come before
    crew = [stands(9, 1, aboard=0), stands(8, 1, aboard=0, owner=0, place=1) | {"dead": True}]
    crew += [stands(number, 1, aboard=0, owner=0, place=number) for number in (3, 4, 5)]
    ours["raw"]["player"]["crew"] = crew
    told = {"events": [order(60, 2, 5, "player", task=None, owner=0)], "after": 0}
    assert problems(ours, told, at(1, 120, 1)) == []
    other = [*told["events"][0][:-1], 6]  # of the member that came to the place of the one ordered
    assert "and no order record of it" in problems(ours, {"events": [other], "after": 0}, at(1, 120, 1))[0]
    assert "and no order record of it" in problems(ours, at(1, 120, 1))[0]


def test_the_check_ties_the_doors_to_their_records_and_the_repeats_to_what_they_repeat():
    module = fightcheck()

    def at(n, frame, is_open):
        row = decision(n, frame)
        row["raw"]["enemy"]["doors"] = [{"id": 7, "open": is_open}]
        return row

    def problems(*lines):
        records, decisions = rows_of(*lines)
        return module.recount_doors(records, decisions) + module.unrolled(records)[1]

    closed = door(70, 7, True, False)
    assert problems(at(0, 60, True), {"events": [closed], "after": 0}, at(1, 120, False)) == []
    assert problems(at(0, 60, True), at(1, 120, False)) == [
        "decision 1: enemy door 7 open True to False, the records end at True"
    ]
    unseen = {"events": [door(70, 7, True, False, "unseen")], "after": 0}
    assert problems(at(0, 60, True), unseen, at(1, 120, False)) == [
        "frame 70: door 7 open False by nothing the record knows"
    ]
    again = repeats(99, "door", 70, 97, 27)
    assert problems({"events": [closed, again], "after": 0}) == []
    assert "not 1 lines of it there" in problems({"events": [again], "after": 0})[0]
    other = door(70, 8, True, False)
    assert "not 1 lines of it there" in problems({"events": [other, again], "after": 0})[0]
    assert "not 2 lines of it there" in problems({"events": [closed, [*again[:8], 54, 2, *again[10:]]], "after": 0})[0]
    twice = [closed, door(70, 7, False, False), repeats(99, "door", 70, 97, 54, lines=2)]
    assert problems({"events": twice, "after": 0}) == []  # twice in each frame
    assert "up to frame 97" in problems({"events": [closed, [*again[:8], 3, *again[9:]]], "after": 0})[0]
    assert "up to frame 97" in problems({"events": [closed, [*again[:8], 28, *again[9:]]], "after": 0})[0]
    for index, wrong in ((3, 8), (4, "order"), (5, 0x4A4F55), (6, 69), (10, 0), (12, True)):
        altered = [*again[:index], wrong, *again[index + 1 :]]
        assert len(problems({"events": [closed, altered], "after": 0})) == 1, index


def test_what_nothing_can_be_held_against_is_counted_with_its_reason():
    ours = [power(70, 2, 1), power(80, 1, 2)]  # the first of a system: from where is in no record
    lines = [*ours, intent(81, 0, 2), request(82, 0, 2), request(83, 2, 0, "taken"), door(90, 9, True, False)]
    lines += [door(91, 8, True, False, airlock=True), door(92, 7, True, True), task(93, 0, "idle", "fire")]
    lines += [repeats(99, "door", 92, 98, 6)]
    lines += [order(95, 0, 4, goes=False), order(96, 0, 1, task=None)]
    lines += [order(97, 1, 4), order(98, 4, 2)]
    records, _ = rows_of({"events": lines, "after": 0})
    why = Counter(fightcheck().no_second_source(records).values())
    assert {reason.split(" (")[0]: count for reason, count in why.items()} == {
        "power: a system's first": 1,
        "power: a system's last": 1,
        "intent: its ship's first": 1,
        "request: its ship's first": 1,
        "request: its ship's last": 1,
        "door: an order that changed nothing": 1,
        "task: a member's last": 1,
        "order: a member's last aboard a ship": 1,
        "order: not taken, its room too": 1,
        "order: to the room it was bound for already, for no task": 1,
        "repeats: whether it was done again at all": 1,
    }


def test_every_field_is_hidden_or_stands_on_the_screen_somewhere():
    # a kind or a field added to the record fails here until someone decides whether a player sees it, and where
    assert set(events.HIDDEN) == set(events.SHOWN) == set(events.FIELDS) == set(events.KINDS.values())
    for kind, fields in events.FIELDS.items():
        hidden, shown = set(events.HIDDEN[kind]), set(events.SHOWN[kind])
        assert len(hidden) == len(events.HIDDEN[kind]), kind
        assert not hidden & shown and not (hidden | shown) & set(events.INTERNAL), kind
        assert hidden | shown == set(fields) - set(events.INTERNAL), kind
        assert all(isinstance(where, str) and where for where in events.SHOWN[kind].values()), kind
    assert all(any(name in fields for fields in events.FIELDS.values()) for name in events.INTERNAL)


def test_what_a_player_is_shown_by_no_screen_is_hidden():
    """The fields an outside reading of the record named as hidden, held to the list."""
    named = {
        "crew": "health change cause",
        "system": "health_before health_after ion_before ion_after",
        "system_state": "health max_health power ion",
        "intruder": "owner how room",
        "request": "before after",
        "intent": "before after timer",
        "power": "power_before power_after battery_before bonus_after",
        "unit": "before after drone",
        "switch": "before after target",
        "hacked": "before after",
        "act": "what by about before after",
        "order": "by room bound goes task",
        "task": "task system room",
        "make": "projectile maker",
        "resources": "ship_present ship_hostile",
    }
    for kind, fields in named.items():
        assert set(fields.split()) <= set(events.HIDDEN[kind]), kind


def hacking(frame, before, after):
    return ["power", frame, 1, "hacking", 6, "ai", before, after, 0, 0, 0, 0]


def made_shot(number, kind="laser", maker="weapon"):
    return [["make", 70, 1, number, kind, maker, 0, 0, 0], ["fire", 71, 1, 0, number, 0, 10, 10, 1, "weapon"]]


def freed(number, kind="laser", flag="dead", frame=90):
    bits = 1 << events.FLAGS.index(flag)
    return ["end", frame, 1, number, bits, "space", 0, 0, 10, 10, kind]


ON, SEEN = act(70, "cloak", 0, 1), switch(70, "cloaking", 0, 1)
LATER = [["miss", 900, 1, None, 10, 10]]  # the record goes on past every effect
FLIES, BLOWN = unit(60, 0, 1, 7, "drone", "combat", 5), unit(116, 0, 7, 15, "drone", "combat", 5)
BLOWS = ["drone_hit", 72, 1, "combat", 9, 1, False, True, 0.0, 5, 1, 0]
CONTROL = [
    act(69, "mind_order", 0, 1, about=0),
    act(70, "mind_start", 0, 1, "system", 0),
    switch(70, "mind", 0, 1),
    ["intruder", 70, 0, 1, 0, True, "mind_control", 4, False],
    ["order", 70, 0, 1, "mind_control", 0x485874, 4, None, 4, True, None, False, None, None, 0, 0, 5],
]
RELEASE = [
    act(80, "mind_lost", 1, 0, "dead", 5),
    switch(80, "mind", 1, 0),
    ["intruder", 80, 0, 1, 0, False, "control_ended", 4, False],
    ["order", 80, 0, 1, "mind_control", 0x485874, 4, None, 4, True, None, False, None, None, 0, 0, 5],
]
BEAM = [["make", 70, 1, 9, "beam", "weapon", 0, 0, 0], ["fire", 71, 1, 0, 9, 0, 10, 10, 1, "weapon"]]
THROUGH = ["verdict", 80, 1, 9, "beam", 2, 3, 0, 2], ["beam", 80, 0, 4, 9, None, 2, 10, 10]
STRUCK = (
    ["hull", 80, 0, 9, 0x4C5E5C, 30, 28, 2, None, None],
    ["system", 80, 0, 4, 9, 0x4C5E16, "shields", 2, 1, 0, 0],
)
# the function of fightcheck that must see it: the records, with one lost or wrong, and what it says
LOSSES = {
    "an act, its switch there": ("recount_acts", [SEEN], "cloaking 0 to 1 and no act did it"),
    "a switch, its act there": ("recount_acts", [ON], "the act cloak (ai) and no switch record of it"),
    "a hack's order": (
        "recount_acts",
        [hacking(60, 0, 1), switch(71, "hacking", 0, 1, "loop", "pilot")],
        "a hacking drone sent to pilot, the order is of None",
    ),
    "a mind control's act": ("recount_acts", [CONTROL[0], *CONTROL[2:], *RELEASE], "mind 0 to 1 and no act did it"),
    "all of a mind control but its effect": ("recount_acts", CONTROL[3:], "no act mind_start before"),
    "the end of a mind control": ("recount_acts", [*CONTROL, *RELEASE[1:]], "no act mind_release or mind_lost before"),
    "the order by a mind control": ("recount_acts", [*CONTROL[:4], *RELEASE], "mind control changed and no order"),
    "a mind control's start": ("recount_acts", [CONTROL[0], *LATER], "the act mind_order of 1 and 0 act records"),
    "a mind order that waited": (
        "recount_acts",
        [act(69, "mind_order", 2, 1, about=0), *LATER],
        "a mind order finds 2 waiting, and no order left them",
    ),
    "a teleport": ("recount_acts", [request(69, 0, 2), request(70, 2, 0, "taken")], "was taken and no act of it"),
    "a hack's end": (
        "recount_acts",
        [
            hacking(60, 0, 1),
            *[act(70, "hack", None, 1, about="pilot"), switch(71, "hacking", 0, 1, "loop", "pilot")],
            *[act(80, "hack", None, 1, about="doors"), switch(81, "hacking", 0, 1, "loop", "doors")],
        ],
        "hack 0 to 1, 1 was on",
    ),
    "an order of a member on its way back": (
        "recount_orders",
        [
            order(70, 0, 6, task="breach"),
            [*task(70, 0, "idle", "breach")[:2], None, *task(70, 0, "idle", "breach")[3:]],
            order(70, 0, 3, bound=2, task="heal"),
        ],
        "an order of a member bound for 2, sent to 6 before",
    ),
    "what a beam has left": (
        "recount_chains",
        [*BEAM, *THROUGH, ["verdict", 85, 1, 9, "beam", 3, 3, 1, 2], freed(9, "beam")],
        "shot 9 damage 1, 2 before",
    ),
    "a hack's end, its ship gone": (
        "recount_acts",
        [
            hacking(60, 0, 1),
            *[act(70, "hack", None, 1, about="pilot"), switch(71, "hacking", 0, 1, "loop", "pilot")],
            ["ship", 80, 1, False, True, True, None],
        ],
        "the ship gone had hack on, and no act ended it",
    ),
    "a power record": ("recount_chains", [power(70, 2, 1), power(80, 2, 1)], "power 2 to 1, the record before left 1"),
    "a power record before a state": (
        "recount_chains",
        [power(70, 2, 1), ["system_state", 80, 0, "shields", 2, 2, 2, 0, 0]],
        "shields power 2, the records left 1",
    ),
    "a drone's change": (
        "recount_chains",
        [FLIES, unit(80, 0, 1, 7, "drone", "combat", 5)],
        "the record before left 7",
    ),
    "a drone replaced": ("recount_chains", [FLIES, unit(80, 0, 7, 1, "drone", "combat", 6)], "is another than"),
    "an AI's mark": ("recount_chains", [intent(70, 0, 2), intent(80, 0, 1)], "intent 0 to 1, the record before left 2"),
    "a request": ("recount_chains", [request(70, 0, 2), request(80, 1, 0)], "request 1 to 0, the record before left 2"),
    "how far it is hacked": (
        "recount_chains",
        [["hacked", f, 0, "shields", 0, "loop", *v] for f, v in ((70, (0, 1)), (80, (2, 0)))],
        "hacked 2 to 0, the record before left 1",
    ),
    "a shot's verdict": (
        "recount_chains",
        [*BEAM, ["verdict", 81, 1, 9, "beam", 1, 3, 2, 2], freed(9, "beam")],
        "shot 9 verdict 1, 2 before",
    ),
    "a drone blown up": ("recount_drone_hits", [FLIES, *made_shot(9), BLOWS, freed(9)], "never goes dead"),
    "a beam's verdict": ("recount_verdicts", [*BEAM, THROUGH[1], freed(9, "beam")], "no verdict that it went through"),
    "a shot's end": ("recount_account", made_shot(9), "shot 9 closed 0 times"),
    "a shot closed twice": (
        "recount_account",
        [*made_shot(9), freed(9), ["alive", 901, 1, 9, "space", None]],
        "shot 9 closed 2 times",
    ),
    "a shot nowhere": ("recount_account", [*made_shot(9), ["alive", 901, 1, 9, "nowhere", None]], "and nowhere"),
    "a task's order": (
        "recount_orders",
        [order(60, 0, 4, bound=None), task(60, 0, "idle", "repair"), task(80, 0, "repair", "fire")],
        "by ai_assign and no order of it",
    ),
    "an order of a member": (
        "recount_orders",
        [order(70, 0, 4, task=None), order(80, 0, 3, task=None, bound=2)],
        "an order of a member bound for 2, sent to 4 before",
    ),
    "a door's change": (
        "recount_doors",
        [door(70, 7, False, True), door(80, 7, False, True)],
        "the record before left",
    ),
    "what a repeats record repeats": (
        "unrolled",
        [repeats(99, "door", 70, 97, 27)],
        "not 1 lines of it there",
    ),
    "a fate": ("recount_fates", [status(60, 1, HOSTILE), *made_shot(9), freed(9, flag="started_death")], "no reason"),
}
WHOLE = [
    [ON, SEEN],
    [hacking(60, 0, 1), act(70, "hack", None, 1, about="pilot"), switch(71, "hacking", 0, 1, "loop", "pilot")],
    [*CONTROL, *RELEASE],
    [act(69, "mind_order", 0, 2, about=0), act(70, "mind_order", 2, 1, about=0), *LATER],  # it waits
    [request(69, 0, 2), request(70, 2, 0, "taken"), act(70, "send", 0, 0, about=4)],
    [power(70, 2, 1), power(80, 1, 2)],
    [FLIES, *made_shot(9), BLOWS, freed(9), BLOWN],
    [*BEAM, *THROUGH, *STRUCK, freed(9, "beam")],
    [order(60, 0, 4, bound=None), task(60, 0, "idle", "repair")],
    [door(70, 7, False, True), door(80, 7, True, False)],
]


def checked(tmp_path, records, module=None):
    path = tmp_path / "1.jsonl.gz"
    ended = [status(950, 1, 0)] if any(record[0] == "status" for record in records) else []
    lines = [{"events": sorted([*records, *LATER, *ended], key=lambda r: r[1]), "after": -1}]
    run_file(path, lines, {"outcome": "defeat", "record_format": events.FORMAT})
    return (module or fightcheck()).check(path)


@pytest.mark.parametrize("records", WHOLE, ids=str)
def test_a_record_with_nothing_lost_passes_the_check(tmp_path, records):
    assert checked(tmp_path, records) == ("ok", [])


@pytest.mark.parametrize("loss", LOSSES)
def test_the_check_sees_a_lost_record_and_by_the_count_named_alone(tmp_path, monkeypatch, loss):
    function, records, says = LOSSES[loss]
    state, problems = checked(tmp_path, records)
    assert state == "differs" and any(says in problem for problem in problems), problems
    module = fightcheck()
    nothing = (lambda records: (records, [])) if function == "unrolled" else lambda *_: []
    monkeypatch.setattr(module, function, nothing)  # as if check() did not call it
    assert not any(says in problem for problem in checked(tmp_path, records, module)[1])
