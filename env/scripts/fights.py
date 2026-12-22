"""Read recorded fights for human review (reads only).

just fights RUN SEED: each fight of one run. Its header is the run's own result line ({"fight": ...},
ftlenv/fightlog.py): where, against what, how it began and ended, both ships at the start and the end,
what each side fired and what became of it, damage by cause, what was spent and what the game gave.
Below it, two columns side by side: what the game wrote as it did it (the fight record,
ftlenv/events.py), and what changed in the state the runner read at each decision. A row after the
fight's end is marked 決着後.
just fights RUN: every fight of the folder, by sector, from the result lines alone.
A run recorded in an earlier format is not read: play the seed again.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlenv import events as fight_record
from ftlenv import fightlog, kinds
from ftlenv.game import result_name

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path.home() / "ftl"
EARLIER = "この走行は以前の書式で記録されています。シードをもう一度走らせてください"
RESOURCES = {"fuel": "燃料", "missiles": "ミサイル", "drone_parts": "ドローン部品", "scrap": "スクラップ"}
ITEMS_JA = {"weapon": "武器", "drone": "ドローン", "augment": "強化装置"}
HOW_JA = {
    "destroyed": "敵船撃破",
    "removed": "敵船が船体を残したまま取り除かれた",
    "dead_crew": "敵乗員全滅",
    "gotaway": "敵がジャンプで逃走",
    "surrendered": "降伏を受け入れた",
    "hostility_ended": "敵が戦闘を打ち切った(降伏なし)",
    "enemy_gone": "敵船が別の船に替わった、またはいなくなった",
    "jumped_away": "自船がジャンプで離脱",
    "ship_lost": "自船大破",
    "run_ended": "決着前に走行終了",
}
OUTCOMES_JA = {
    "crew_stuck": "乗員が取り残された",
    "escape": "逃走を始めた",
    "surrender": "降伏を申し出た",
    "stalemate_surrender": "膠着で降伏を申し出た",
    "gotaway": "逃げ切った",
    "destroyed": "撃破された",
    "dead_crew": "乗員全滅",
    "boss_escaped": "旗艦が次の段階へ逃げた",
    "boss_destroyed": "旗艦の最後の段階を撃破",
    "boss_automated": "旗艦の乗員全滅(無人で戦い続ける)",
    "boss_stalemate": "旗艦と膠着",
    "victory": "勝利(CommandGui::Victory)",
}
STATE_JA = {
    "enemy_hostile": "敵対",
    "enemy_destroyed": "敵船破壊",
    "enemy_jumping": "敵ジャンプ中",
    "jumping": "自船ジャンプ中",
    "destroyed": "自船破壊",
}
FATES_JA = {
    "hit": "命中",
    "stopped": "盾で止まる",
    "missed": "回避",
    "no_room": "部屋のない点へ",
    "met_shot": "ほかの弾とぶつかって消えた",
    "met_drone": "ドローンに当たって消えた",
    "flew_out": "何にも当たらず宇宙の外へ",
    "not_reached": "相手の船に届く前に終わった",
    "cleared": "ジャンプなどで宇宙ごと消された",
    "in_space": "戦闘が閉じたときまだ宇宙にあった",
    "unknown": "行方を記録で決められない",
}
SOURCES_JA = {"weapon": "武器", "artillery": "砲", "drone": "ドローン", "asteroids": "小惑星帯", "defense": "防衛砲台"}
SIDES_JA = {"player": "自船", "enemy": "敵船", "none": "どの船でもない"}
NOTES_JA = {
    "no_reward_before_close": "報酬なし: ゲームが何か与える前に戦闘が閉じた",
    "no_reward_before_run_end": "報酬なし: ゲームが何か与える前に走行が終わった",
    "run_ended": "走行が終わった時点の状態で締めた",
    "no_final_state": "走行が終わった時点の状態を読めていない(環境の不具合)",
}
RUN_OUTCOMES_JA = {
    "victory": "勝利",
    "defeat": "敗北",
    "decision_limit": "判断数の上限",
    "out_of_limit": "ゲーム内時間の上限",
    "bot_stuck": "ボットが手を出せない",
    "stalled": "ゲームが進まない",
    "game froze": "ゲームがフリーズして敗北",
    "env_failure": "環境の不具合",
}
# the game's call sites (events.SITES), in words; the function names are the game's own
SITES_JA = {
    0x4C0912: "弾の命中(ShipManager::DamageArea)",
    0x4C02BE: "盾の位置で盾の設備にかかるイオン(ShipManager::CollisionMoving)",
    0x4C0F77: "恒星(ShipManager::SunDamage)",
    0x4C5E16: "ビーム(ShipManager::DamageBeam)",
    0x62EF5D: "イベント(WorldManager::PossibleDamage)",
    0x4C0C12: "弾の命中(ShipManager::DamageArea)",
    0x4C0F89: "恒星(ShipManager::SunDamage)",
    0x4C5E5C: "ビーム(ShipManager::DamageBeam)",
    0x4C5F35: "ビーム(ShipManager::DamageBeam)",
    0x41FC95: "移乗ドローン(CompleteShip::AddBoarders)",
    0x4C871A: "設備の爆発(ShipManager::OnLoop)",
    0x4FC9FC: "デバッグ用コンソール(CommandGui::RunCommand)",
    0x62EE3E: "イベント(WorldManager::PossibleDamage)",
    0x4B7C46: "修理の強化装置でスクラップから(ShipManager::ModifyScrapCount)",
    0x4B8B3D: "船の爆散(ShipManager::Blowup)",
    0x56904A: "店で買った修理(RepairStoreBox::Purchase)",
    0x569173: "店で買った修理(RepairStoreBox::Purchase)",
}
# who asked ShipManager::DamageArea (events.AREA_CALLERS); None: a shot, which the row names already
CALLERS_JA = {
    "projectile": None,
    "bomb": None,
    "defense shot": None,
    "ShipManager::DamageTarget": "ShipManager::DamageTarget",
    "death effect": "乗員の死亡の効果(ShipManager::UpdateCrewmembers)",
}
RESISTS_JA = {
    "rock armor": "岩の装甲が船体へのダメージを打ち消した",
    "system casing": "設備の防護が設備へのダメージを打ち消した",
    "system casing (no system; answer unused)": "設備の防護の判定(部屋に設備がなく、答えは使われない)",
    "rock armor (beam)": "岩の装甲がビームの船体へのダメージを打ち消した",
    "system casing (beam)": "設備の防護がビームの設備へのダメージを打ち消した",
    "system casing (beam, no system; answer unused)": "設備の防護の判定(ビーム、部屋に設備がなく、答えは使われない)",
}
SHOT_FLAGS_JA = {
    "missed": "回避された",
    "hit_target": "目標に当たった",
    "started_death": "消え始めた",
    "dead": "消えた",
    "passed_target": "目標を通り過ぎた",
}
# what a verdict record's bits say (events.VERDICTS), once set
VERDICTS_JA = {
    "beam": {"checked": "相手の船に届いた", "pierced": "盾を通る"},
    "bomb": {"missed": "回避された", "super_shield": "超過盾で止まる", "exploded": "爆発した"},
    "defense shot": {"passed": "目標を通り過ぎた", "missed": "外れた"},
}
DRONES_JA = {
    "defense": "防衛ドローン",
    "combat": "攻撃ドローン",
    "repair": "修理ドローン",
    "battle": "対人ドローン",
    "boarder": "移乗ドローン",
    "ship_repair": "船体修理ドローン",
    "shield": "超過盾ドローン",
    "hacking": "ハッキングドローン",
}
BY_JA = {  # fight_record.WHERE and the names in fight_record.ACT_SITES, ORDER_SITES, TASK_SITES, DOOR_SITES
    "loop": "船の更新中",
    "ai": "AI",
    "elsewhere": "更新の外(弾・操作・イベント)",
    "player": "操作",
    "expired": "時間切れ",
    "not_working": "動かなくなった",
    "hacked": "ハッキングされた",
    "hack_ended": "ハッキングが解けた",
    "jump": "ジャンプ",
    "none_held": "かけた乗員がいなくなった",
    "ship_destroyed": "船の破壊",
    "system": "装置",
    "stage": "段階の始まり",
    "save": "セーブの読み込み",
    "stations": "持ち場へ戻す操作",
    "ai_assign": "AI:任務の割り当て",
    "ai_heal": "AI:治療",
    "ai_update": "AI:任務の見直し",
    "ai_intruders": "AI:乗り込んだ乗員",
    "ai_drones": "AI:船内ドローン",
    "drone": "ドローン自身",
    "mind_control": "精神操作の始まり・終わり",
    "own_room": "同じ部屋の中の持ち場",
    "system_added": "設備の取り付け",
    "all_doors": "全扉のボタン",
    "ai_breach": "AI:裂け目のある部屋",
    "ai_fire": "AI:火事の部屋",
    "ai_airlocks": "AI:外扉を閉める",
    "restart": "船の作り直し",
    "broken": "壊された",
    "lockdown": "封鎖",
    "cleared": "ゲーム自身が消した(部屋の移動・死亡)",
    "unseen": "原因が記録にない",
    "teleport": "転送",
    "evacuation": "退避",
    "taken": "転送装置が受けた",
    "no_power": "電力不足",
    "out_of_game": "乗員がいなくなった",
    "dying": "乗員が死にかけた",
    "dead": "乗員が死んだ",
    "not_controlled": "ほかで解かれた",
    "new_target": "別の装置へ",
    "drone_destroyed": "ドローンが壊された",
    "equipment": "船の装備",
}
TASKS_JA = {
    "man": "持ち場",
    "repair": "設備の修理",
    "fire": "消火",
    "breach": "裂け目の修理",
    "idle": "なし",
    "stuck": "動けない",
    "heal": "治療",
    "intruders": "侵入者と戦う",
    "teleport": "転送装置へ",
}
UNITS_JA = {
    "weapon": "武器",
    "drone": "ドローン",
    "surge_drone": "旗艦の一斉ドローン",
    "hacking_drone": "ハッキングドローン",
}
UNIT_FLAGS_JA = {
    "there": "ある",
    "powered": "電源入",
    "deployed": "展開中",
    "dead": "壊れている",
    "arrived": "取り付いた",
}
INTENT_FLAGS_JA = {"surrendered": "降伏", "escaping": "逃走", "stalemate": "膠着の時計"}
HACKING_JA = ("なし", "ドローンを送った", "取り付いた", "パルス中")
ACTS_JA = {
    "cloak": "遮蔽",
    "cloak_on": "遮蔽を始める",
    "cloak_off": "遮蔽が終わる",
    "battery": "補助電池",
    "battery_on": "補助電池を入れる",
    "battery_off": "補助電池が切れる",
    "hack": "ハッキングを命じる",
    "pulse": "ハッキングのパルス",
    "stop_hack": "ハッキングをやめる",
    "mind_order": "精神操作を命じる",
    "mind_start": "精神操作がかかる",
    "mind_release": "精神操作を解く",
    "mind_lost": "精神操作した乗員が外れる",
    "request_send": "転送で送る求め",
    "request_recall": "転送で戻す求め",
    "request_ended": "転送の求めがなくなる",
    "send": "転送で送る",
    "return": "転送で戻す",
    "barrage": "旗艦の一斉射撃",
    "surge_drones": "旗艦の一斉ドローン",
    "super_shield": "旗艦の超過盾",
    "drain_shield": "超過盾を捨てる",
    "refill_shield": "装備が超過盾を満たす",
    "charge_shield": "ドローンが超過盾を足す",
    "power": "電力の変化",
    "weapon_on": "武器の電源入",
    "weapon_off": "武器の電源切",
    "weapon_listed": "武器の付け外し",
    **{
        f"{unit}_{change}": f"{UNITS_JA[unit]}{text}"
        for unit in ("drone", "surge_drone", "hacking_drone")
        for change, text in (
            ("out", "展開"),
            ("in", "回収"),
            ("dead", "破壊"),
            ("arrived", "取り付く"),
            ("on", "の電源入"),
            ("off", "の電源切"),
            ("listed", "の付け外し"),
        )
    },
    "order": "移動の命令",
    "order_not_moved": "移動の命令(動かず)",
    **{f"order_{task}": f"移動の命令({text})" for task, text in TASKS_JA.items()},
    **{f"order_{task}_not_moved": f"移動の命令({text}、動かず)" for task, text in TASKS_JA.items()},
    **{f"task_{task}": f"任務が「{text}」になる" for task, text in TASKS_JA.items()},
    "door_opened": "扉を開ける",
    "door_opened_again": "開いている扉を開ける",
    "door_closed": "扉を閉める",
    "door_closed_again": "閉じている扉を閉める",
    "again_order": "同じ移動の命令のくり返し",
    "again_door": "同じ扉の命令のくり返し",
    "again_request": "転送の求めのくり返し",
    "again_send": "転送で送る(だれもいない)くり返し",
    "again_return": "転送で戻す(だれもいない)くり返し",
    "again_hack": "同じハッキングの命令のくり返し",
    "again_drain_shield": "超過盾を捨てるくり返し",
    "again_refill_shield": "装備が超過盾を満たすくり返し",
    **INTENT_FLAGS_JA,
    **{f"{name}_ended": f"{text}の終わり" for name, text in INTENT_FLAGS_JA.items()},
}
ENDS_JA = {"space": "終わった", "cleared": "宇宙ごと消された", "weapon": "放たれないまま武器が作り直した"}
# why the environment refused an action before or after its input (ActionError.reason, env.py)
DROPS_JA = {
    "no_ship": "当てる船がいない",
    "weapon_gone": "武器ごとなくなった",
    "ship_gone": "船ごとなくなった",
    "jumped": "船がジャンプした",
}
FOUND_JA = dict(
    zip(
        fight_record.FOUND,
        ("宇宙", "小惑星の待ち行列", "防衛砲台の待ち行列", "武器の中", "砲の中", "船の待ち行列", "どこにもない"),
        strict=True,
    )
)
REFUSED_JA = {
    "situation": "今の状況では受け付けない",
    "no_option": "その選択肢はない",
    "disabled": "その選択肢は選べない",
    "no_system": "その設備はない",
    "no_bars": "その設備は電力のバーを持たない",
    "power": "ゲームが電力のバーを動かさなかった",
    "no_enemy": "敵船がいない",
    "no_weapon": "その枠に武器がない",
    "unpowered": "武器に電力が入っていない",
    "hacked": "武器がハッキングされている",
    "volley": "武器が連射の途中で、狙いを受け付けない",
    "no_room": "その部屋はない",
    "beam": "ビームの狙い方が合わない",
    "crew": "その乗員には指示できない",
    "same_room": "乗員がすでにその部屋にいる",
    "no_key": "ゲームに対応するキーがない",
    "order": "ゲームが移動の指示を受け取らなかった",
    "limit": "これ以上強化できない",
    "scrap": "スクラップが足りない",
    "not_connected": "その地点とはつながっていない",
    "secret_sector": "秘密のセクターでは次のセクターを選べない",
    "no_sector": "次のセクターの指定がない",
    "not_linked": "そのセクターとはつながっていない",
    "slot": "枠はゲームが決める",
    "unknown": "その種類の手はない",
}
PROJECTILE_RULE = fightlog.PROJECTILE_RULE


NOT_READ = {
    "earlier": EARLIER,
    "later": "この走行はこのコードより新しい書式で記録されています",
    "incomplete": "この走行の記録は途中で切れています(最後の集計の行がありません)",
}


KIND_JA = {
    kinds.FIXTURE: "検査の道具がゲームに書き込んだ走行です",
    kinds.REPLAY: "記録された走行の再生です",
    kinds.NULL: "親と同じ乱数を書き戻した分岐です",
    kinds.ONCE: "乱数を一度だけ替えた分岐です",
    kinds.MIXED: "乱数を替え、その後の乱数の初期化にも分岐の番号を混ぜた分岐です",
    kinds.MIXED_NULL: "親と同じ乱数を書き戻し、初期化には何も変えない値を混ぜた分岐です",
    None: "最初の行と最後の集計が違う種類を言っている記録です",
}


class Earlier(Exception):
    """The run is not in the format this code reads, or cut short (NOT_READ: why)."""


SIDES = {0: ("player", "自船"), 1: ("enemy", "敵船")}


def actions(row):
    results = row.get("results", [])
    for index, action in enumerate(row.get("actions", [])):
        yield action, results[index] if index < len(results) else {}


def accepted(result):
    return result.get("ok") is True and result.get("result") is not False


def load_names(folder):
    names = {}
    for file, fields in (
        ("enemy_ships", ("class_name", "ship_name")),
        ("weapons", ("title",)),
        ("systems", ("title",)),
        ("drones", ("title",)),
        ("augments", ("title",)),
    ):
        path = folder / f"{file}.json"
        if path.is_file():
            for key, entry in json.loads(path.read_text(encoding="utf-8")).items():
                names[key] = next((entry[k] for k in fields if entry.get(k)), key)
    return names


def indexed(ship, field, key):
    return {entry[key]: entry for entry in (ship.get(field) or [])}


def room_name(ship, number, names):
    system = next((s["name"] for s in ship.get("systems", []) if s["room"] == number), None)
    return f"{names.get(system, system)}室" if system else f"区画{number}"


def crew_by_name(ship):
    # The bridge's list indices shift when someone dies. Compare unique names of each origin.
    crew = ship.get("crew") or []
    counts = Counter((c.get("owner"), c["name"]) for c in crew if not c.get("drone"))
    return {
        (c.get("owner"), c["name"]): c for c in crew if counts[c.get("owner"), c["name"]] == 1 and not c.get("drone")
    }


def alive(crew):
    return not crew["dead"] and crew["health"] > 0


def lost_crew(before, after, side):
    old = crew_by_name(before.get(side) or {})
    new = crew_by_name(after.get(side) or {})
    elsewhere = crew_by_name(after.get("enemy" if side == "player" else "player") or {})
    for key, crew in old.items():
        final = new.get(key) or elsewhere.get(key)
        if alive(crew) and (final is None or not alive(final)):
            yield crew, final


def damaged(ship):
    return [s for s in ship.get("systems", []) if s["health"] < s["max_health"]]


def move_text(row, names, ending=None):
    raw = row["raw"]
    player, enemy = raw["player"], raw.get("enemy") or {}
    for action, result in actions(row):
        kind = action["type"]
        reply = result.get("result")
        match kind:
            case "choose":
                options = (raw.get("event") or {}).get("options", [])
                option = indexed({"options": options}, "options", "index").get(action["choice"], {})
                label = "降伏を受け入れる" if ending == "surrender" and accepted(result) else None
                text = option.get("text", action["choice"] + 1)
                label = label or ("続ける" if text == "Continue..." else f"選択「{text}」")
                rewards = option.get("rewards") or {}
                items = [names.get(rewards[k], rewards[k]) for k in ("weapon", "drone", "augment") if rewards.get(k)]
                if items and accepted(result):
                    label += f"(選択肢の品 {'・'.join(items)})"
            case "power":
                system = indexed(player, "systems", "id").get(action["system"], {}).get("name", action["system"])
                label = f"{names.get(system, system)}の電力を{action['level']}に"
                if reply is not None and reply != action["level"] and accepted(result):
                    label += f"(応答 {reply})"
            case "aim":
                weapon = indexed(player, "weapons", "slot").get(action["slot"], {}).get("name", action["slot"])
                label = f"{names.get(weapon, weapon)}で敵の{room_name(enemy, action['room'], names)}を狙う"
                if action.get("autofire") is False:
                    label += " (自動射撃なし)"
            case "move":
                # The handle is the position among live own crew in the observation, not the raw index.
                crew = [c["name"] for c in player.get("crew", []) if c.get("owner") == 0 and not c["dead"]]
                handle = action["crew"]
                name = crew[handle] if isinstance(handle, int) and 0 <= handle < len(crew) else f"乗員 {handle}"
                label = f"{name}に{room_name(player, action['room'], names)}への移動を指示"
            case "jump":
                label = f"地点 {action['beacon']} へジャンプ"
            case "next_sector":
                label = "次のセクターへジャンプ"
            case "wait":
                label = "待機"
            case "close_windows":
                label = "画面を閉じる"
            case "open_map":
                label = "星図を開く"
            case "upgrade":
                system = indexed(player, "systems", "id").get(action["system"], {}).get("name", action["system"])
                label = f"{names.get(system, system)}を1段強化"
            case "upgrade_reactor":
                label = "動力炉を1段強化"
            case _:
                label = f"未知の手({kind})"
        if result.get("ok") is False or reply is False:
            label += f"(拒否: {refusal_text(result)})"
        elif not result:
            label += "(応答の記録なし)"
        yield label.replace("\n", " ")


def refusal_text(result):
    """Why an action was not taken: the environment's reason, that it was no request at all, or, with
    neither, that it named something by a handle the bot was not given (frame.NotShown), or a game that
    answered False."""
    if result.get("ok") is not False:
        return "ゲームが受け付けなかった"
    if result.get("malformed"):
        return "手の書き方が誤っている"
    code = result.get("refused")
    if code is None:
        return "ボットに見せていない番号"
    return REFUSED_JA.get(code, f"理由の記号 {code}")


# a crew member's health changed by (events.CREW_CAUSES)
CREW_CAUSES_JA = {
    "teleport": "転送(CompleteShip::InitiateTeleport)",
    "medbay": "医務室",
    "suffocation": "酸素切れ",
    "fire": "火災",
    "clone_healing": "クローン装置による回復",
    "boarding_drones_destroyed": "移乗ドローンの消滅",
    "weapon_on_crew": "武器の命中",
    "beam_on_crew": "ビーム",
    "melee": "白兵戦",
    "removed": "乗員から外された",
    "event_kill": "イベントによる死亡",
    "ship_destroyed": "船の破壊",
    "save": "セーブの読み込み",
    "dismissed": "解雇",
    "event_clone": "イベントによるクローン",
    "clone": "クローン装置からの復帰",
    "drone_deployed": "ドローンの再配備",
    "health_boost": "体力の上乗せの変化",
    "mind_control_boost": "精神制御による体力の上乗せ",
}

# where the bridge saw a tile begin or stop burning (events.SEEN): a start's cause when no projectile
# was being updated, and how a fire ended
FIRE_SEEN_JA = {"loop": "船の更新中(延焼など)", "hit": "弾によらない命中", "reply": "更新の外(イベントなど)"}
FIRE_OUT_JA = {"loop": "船の更新中(消火・酸素切れ・燃え尽き)", "hit": "命中のとき", "reply": "更新の外"}
BREACH_SEEN_JA = {"loop": "船の更新中", "hit": "弾によらない命中", "reply": "更新の外(イベントなど)"}
BREACH_OUT_JA = {"loop": "船の更新中(修理)", "hit": "命中のとき", "reply": "更新の外"}
# how a member became an intruder or stopped being one (events.HOWS)
HOWS_JA = {
    "boarded": "乗り込み",
    "returned": "自分の船へ戻る(転送中を含む)",
    "died": "死亡",
    "left": "どちらの船の一覧からも消える",
    "ship_gone": "乗っていた船がなくなる",
    "mind_control": "精神制御の始まり",
    "control_ended": "精神制御の終わり",
    "restarted": "ドローンの再起動",
    "drone_state": "ドローンの配備の変化",
}
# a place on a ship, by its record's kind: the parts of the line (what began, what ended), the place,
# the words for one that began and one that ended, and for where each was seen
HAZARDS_JA = {
    "fire_tile": ("fires", "fires_out", "タイル", "が燃え始める", "の火が消える", FIRE_SEEN_JA, FIRE_OUT_JA),
    "breach": ("breaches", "breaches_out", "船体の区画", "に穴があく", "の穴がふさがる", BREACH_SEEN_JA, BREACH_OUT_JA),
}


def cause_text(key):
    """A cause key of the result line (fightlog.cause_of, crew_cause), in words."""
    if key in CREW_CAUSES_JA:
        return CREW_CAUSES_JA[key]
    if key == "explosion":
        return "設備の爆発"
    if key == "ion_at_bubble":
        return "盾の位置で盾の設備にかかるイオン"
    if key.startswith("site:"):
        site = int(key.removeprefix("site:"), 16)
        return SITES_JA.get(site, f"ゲームの呼び出し元 {site:#x}")
    projectile, side, source = key.split("/")
    source = SOURCES_JA.get(source) or MAKERS_JA.get(source, source)
    return f"{KINDS_JA.get(projectile, projectile)}({SIDES_JA.get(side, side)}の{source})"


def change(label, old, new):
    return f"{label} {old}→{new}"


def values_changed(old, new, labels):
    for key, label in labels.items():
        a, b = old.get(key), new.get(key)
        if a is not None and b is not None and a != b:
            yield change(label, a, b)


def ship_events(before, after, side, names):
    old, new = before.get(side), after.get(side)
    if not old or not new or old.get("name") != new.get("name"):
        return
    yield from values_changed(old, new, {"hull": "船体"})
    yield from values_changed(old.get("shields") or {}, new.get("shields") or {}, {"layers": "盾", "super": "超過盾"})
    if new.get("jumping") and not old.get("jumping"):
        yield "ジャンプ開始"
    # Once removed from combat the game clears the enemy crew and room state.
    if side == "enemy" and ((new.get("jumping") and not new.get("hostile")) or old.get("destroyed")):
        return
    old_systems = indexed(old, "systems", "id")
    for number, system in indexed(new, "systems", "id").items():
        prior = old_systems.get(number, {})
        name = names.get(system["name"], system["name"])
        if "health" in prior and prior["health"] != system["health"]:
            state = "全損" if system["health"] == 0 else "損傷" if system["health"] < prior["health"] else "修理"
            yield change(f"{name} {state}", prior["health"], system["health"])
        if "ion_locks" in prior and prior["ion_locks"] != system.get("ion_locks"):
            yield change(f"{name} イオン封鎖", prior["ion_locks"], system.get("ion_locks"))
    a, b = old.get("oxygen"), new.get("oxygen")
    if a is not None and b is not None and a // 10 != b // 10:
        yield change("船内酸素%", a, b)
    old_rooms = indexed(old, "rooms", "id")
    new_rooms = indexed(new, "rooms", "id")
    oxygen_changes = defaultdict(list)
    for number, room in new_rooms.items():
        prior = old_rooms.get(number, {})
        name = room_name(new, number, names)
        yield from values_changed(prior, room, {"fires": f"{name} 火災", "breaches": f"{name} 亀裂"})
        a, b = prior.get("oxygen"), room.get("oxygen")
        if a is not None and b is not None and (a < 5) != (b < 5):
            oxygen_changes[round(a), round(b)].append(name)
    for (a, b), rooms in oxygen_changes.items():
        label = f"全{len(rooms)}区画" if len(rooms) == len(new_rooms) else "・".join(rooms)
        yield change(f"{label} 酸素%", a, b)
    old_crew, new_crew = crew_by_name(old), crew_by_name(new)
    for crew, current in lost_crew(before, after, side):
        room = room_name(old, crew["room"], names)
        oxygen = old_rooms.get(crew["room"], {}).get("oxygen")
        fires = old_rooms.get(crew["room"], {}).get("fires")
        details = [room]
        if oxygen is not None:
            details.append(f"酸素 {oxygen:.0f}%")
        if fires:
            details.append(f"火災 {fires}")
        state = "記録から消失" if current is None else "死亡" if current["dead"] else "体力ゼロ"
        yield f"{crew['name']} {state} ({'・'.join(details)})"
    for key, prior in old_crew.items():
        crew = new_crew.get(key)
        if crew is None:
            if prior["health"] == 0 and not prior["dead"] and prior.get("owner") in (0, 1):
                yield f"{prior['name']} 体力ゼロの後、記録から消失"
            continue
        if alive(prior) and alive(crew):
            if prior["room"] != crew["room"] or prior.get("on_ship") != crew.get("on_ship"):
                yield change(
                    f"{crew['name']} 移動", room_name(old, prior["room"], names), room_name(new, crew["room"], names)
                )
            if prior["health"] // 10 != crew["health"] // 10:
                yield change(f"{crew['name']} 体力", round(prior["health"], 1), round(crew["health"], 1))


KINDS_JA = {
    "laser": "レーザー",
    "missile": "ミサイル",
    "beam": "ビーム",
    "bomb": "爆弾",
    "asteroid": "小惑星",
    "crew laser": "射撃(CrewLaser)",
    "defense shot": "防衛砲台の弾",
}
MAKERS_JA = {
    "weapon": "武器",
    "drone": "ドローン",
    "asteroids": "小惑星帯",
    "defense": "防衛砲台",
    "crystal": "結晶の破片",
    "barrage": "旗艦の一斉射",
    "crew": "乗員",
    "save": "保存データ",
}


def side_of(raw, number):
    key, label = SIDES.get(number, (None, "どの船でもない"))  # an asteroid's owner is -1
    return raw.get(key) or {} if key else {}, label


def room_at(ship, x, y):
    rooms = ship.get("rooms") or []
    return next((r["id"] for r in rooms if r["x"] <= x < r["x"] + r["w"] and r["y"] <= y < r["y"] + r["h"]), None)


def projectile_kind(shot, shots):
    made = (shots or {}).get(shot, {}).get("make")
    return made["projectile"] if made else None


def stopped_at_shield(event):
    """The game's own rule (Projectile::CollisionCheck, 0x446f90): answer 2 stops the shot when the
    layers met are more than its shield piercing, or any super shield was met."""
    return event["answer"] == 2 and (event["layers_met"] > event["piercing"] or event["super_met"] > 0)


def origin_text(shot, shots):
    """What made a shot, from the run's make record."""
    made = (shots or {}).get(shot, {}).get("make")
    if not made:
        return "生成の記録なし"
    return f"{MAKERS_JA.get(made['maker'], made['maker'])}の{KINDS_JA.get(made['projectile'], made['projectile'])}"


BOUNDARY_KINDS = {"ship", "status", "outcome", "resources", "final", "jump"}
STATE_KINDS = {"system_state", "crew_state"}
FULL_JA = {
    "weapon": "武器",
    "owned_augment": "すでに持っている強化装置",
    "drone": "ドローン",
    "augment": "強化装置",
}
JUMP_SITES_JA = {
    "ImportShip": "保存からの読み込み、ShipManager::ImportShip",
    "RunCommand": "デバッグ用コンソール、CommandGui::RunCommand",
    "CommandGui::OnLoop": "プレイヤーのジャンプ、CommandGui::OnLoop",
    "ShipAI::OnLoop": "敵の判断、ShipAI::OnLoop",
}
WHERE_JA = {
    "CreateChoiceBox": "イベントの窓が開いたとき、WorldManager::CreateChoiceBox",
    "PauseLoop": "選択肢を選んだとき、WorldManager::PauseLoop",
}


def boundary_text(event):
    """A record of where fights begin and end, in words."""
    match event["kind"]:
        case "ship":
            what = "旗艦" if event["boss"] else "船"
            hostile = {True: "敵対", False: "敵対せず", None: "敵対かどうか読めない"}[event["hostile"]]
            return f"{what} {event['number']} が置かれた(WorldManager::CreateShip、{hostile})"
        case "status" | "final":
            state = "・".join(
                STATE_JA[name] for name in fight_record.FIGHT_STATE if name in fightlog.flags(event["flags"])
            )
            state = state or "敵対なし"
            enemy = f"敵 {event['enemy']}" if event["enemy"] else "敵なし"
            what = "状態" if event["kind"] == "status" else "走行の終わりの状態"
            return f"{what}: {enemy}、{state}、敵船体 {event['enemy_hull']}、自船体 {event['hull']}"
        case "outcome":
            what = OUTCOMES_JA[event["what"]]
            return f"敵 {event['enemy']} の結末のイベント {event['number']}: {what}"
        case "jump":
            who = "自船" if event["ship"] == 0 else "敵船"
            return f"{who}がジャンプを始めた({JUMP_SITES_JA[event['where']]}、燃料 {event['fuel']} を使う前)"
        case "resources":
            gained = [f"{label_} {event[key]:+d}" for key, label_ in RESOURCES.items() if event.get(key)]
            gained += [ITEMS_JA[item] for i, item in enumerate(fight_record.ITEMS) if event["items"] >> i & 1]
            gained += [f"{FULL_JA[what]}は積み荷が満杯で満杯の選択へ" for what in event["full"]]
            if event["crew"] or event["crew_added"]:
                gained.append(f"乗員 求め {event['crew']:+d}・生きている乗員の増減 {event['crew_added']:+d}")
            tie = f"結末のイベント {event['outcome']} から" if event["outcome"] else "敵の結末のイベントからではない"
            return f"イベントの資源({WHERE_JA[event['where']]}、{tie}): {'、'.join(gained) or 'なし'}"
    return str(event)


def crew_record_text(event, label, shots):
    """A crew record: whose member, where listed, the change, its cause, how many changes, what is left."""
    owner = "敵船" if event["enemy_crew"] else "自船"
    who = "ドローン" if event["drone"] else "乗員"
    listed = f"{label}の一覧の {event['place']} 番" if event["place"] is not None else "どちらの船の一覧にもない"
    cause = CREW_CAUSES_JA.get(fight_record.CREW_CAUSES.get(event["cause"]), f"呼び出し元 {event['cause']:#x}")
    if event["projectile"] is not None:
        cause += f"、弾 #{event['projectile']}({origin_text(event['projectile'], shots)})"
    text = f"{owner}の{who}({listed}) 体力 {'+' if event['change'] > 0 else ''}{health(event['change'])}"
    text += f"({cause}、{event['calls']}回、残り {health(event['health'])})"
    return text + ("、体力が 0 に" if event["died"] else "")


def hazard_record_text(event, label, ship, names, shots):
    """A fire_tile or breach record: which place of which room, what began or ended there, and from what
    (the shot being updated, else where the bridge saw it)."""
    _, _, place, began, ended, seen, out = HAZARDS_JA[event["kind"]]
    if event["shot"] is not None:
        why = f"弾 #{event['shot']}({origin_text(event['shot'], shots)})"
    else:
        why = (seen if event["started"] else out)[event["seen"]]
    what = began if event["started"] else ended
    return f"{label}の{room_name(ship, event['room'], names)}の{place}({event['x']}, {event['y']}){what}({why})"


def shot_end_text(event, label, ship, names):
    """A verdict, beam, drone_hit, end, dropped or alive record."""
    match event["kind"]:
        case "dropped":
            if event["how"] != "no_ship":
                return f"放たれる前の弾が消えた({DROPS_JA[event['how']]})"
            return f"小惑星が宇宙に入らずに消えた(当てる船 {event['destination']}、宇宙の船 {event['ships']}隻)"
        case "alive":
            return f"走行の終わりに残っている弾({FOUND_JA[event['found']]})"
        case "verdict":
            kind, words = event["projectile"], VERDICTS_JA[event["projectile"]]
            held = set(fight_record.verdicts(kind, event["after"]))
            said = [words[name] for name in fight_record.VERDICTS[kind] if name in held]
            if kind == "beam" and "checked" in held and "pierced" not in held:
                said.append("盾で止まる")
            text = f"{KINDS_JA[kind]}の判定: {'・'.join(said) or 'なし'}"
            if event["damage_before"] != event["damage_after"]:
                text += f"(残る威力 {event['damage_before']}→{event['damage_after']})"
            return text
        case "beam":
            room = room_name(ship, event["room"], names)
            return f"ビームが{label}の{room}に入る(ダメージ {event['damage']})"
        case "drone_hit":
            drone = f"{label}の{DRONES_JA[event['drone']]}(#{event['number']})"
            if event["dodged"]:
                return f"{drone}が回避"
            if event["destroyed"]:
                return f"{drone}に当たって壊した"
            return f"{drone}に当たった" + (f"(麻痺 {event['stun']:g})" if event["ion"] > 0 else "")
    flags_ = "・".join(SHOT_FLAGS_JA[f] for f in fight_record.flags(event["flags"])) or "なし"
    return f"弾が{ENDS_JA[event['by']]}({label}側の空間、印 {flags_})"


def fire_text(event, ship, label, raw, names, shots):
    """A shot let into space: from where, at what."""
    target, target_label = side_of(raw, event["space"])
    room = room_at(target, event["x"], event["y"])
    aim = f"{room_name(target, room, names)}(推定)" if room is not None else f"区画外の点({event['x']}, {event['y']})"
    origin = origin_text(event["shot"], shots)
    if event["by"] in ("asteroids", "battery"):
        return f"{origin}が宇宙に入る、{target_label}の{aim}へ"
    if event["by"] == "weapon":
        weapon = indexed(ship, "weapons", "slot").get(event["slot"], {}).get("name", "不明な武器")
        source = f"{names.get(weapon, weapon)}(スロット {event['slot']})"
    else:
        source = f"砲 {event['slot']}" if event["by"] == "artillery" else "船の待ち行列"
    return f"{label}の{source}が{origin}を放つ、{target_label}の{aim}へ"


def event_text(event, raw, names, shots):
    """One record of the game, in words. Only what the record says; a room found from a point by the
    decision's room layout is marked (推定)."""
    ship, label = side_of(raw, event["ship"])
    match event["kind"]:
        case "make":
            _, target_label = side_of(raw, event["space"])
            return f"生成: {label}の{origin_text(event['shot'], shots)}、{target_label}向け"
        case "fire":
            return fire_text(event, ship, label, raw, names, shots)
        case "shield":
            answer = event["answer"]
            if answer == 3:
                return f"{label}の盾の位置で回避の判定"
            if answer == 1:
                return f"{label}の固体に当たる"
            text = f"{label}の盾に当たる(盾 {event['layers_before']}→{event['layers_after']}"
            if event["super_before"] or event["super_after"]:
                text += f"、超過盾 {event['super_before']}→{event['super_after']}"
            text += f"、当たった盾 {event['layers_met']}・超過 {event['super_met']}、貫通力 {event['piercing']})"
            if projectile_kind(event["shot"], shots) not in PROJECTILE_RULE:
                return text
            return text + ("、盾で止まる(規則から)" if stopped_at_shield(event) else "、止まらず進む(規則から)")
        case "area":
            caller = fight_record.AREA_CALLERS.get(event["caller"])
            asker = CALLERS_JA.get(caller, f"ゲームの呼び出し元 {event['caller']:#x}")
            who = f"{asker}から、" if asker else ""
            if event["room"] is None:
                return f"{who}{label}の点({event['x']}, {event['y']})に部屋がない"
            room = room_name(ship, event["room"], names)
            if event["hit"]:
                # DamageArea skips the evasion roll for a forced hit only while the ship is not jumping
                how = "強制命中" if event["forced"] and not event["jumping"] else "回避の判定を通って命中"
                jumping = "、ジャンプ中" if event["jumping"] else ""
                return f"{who}{label}の{room}に{how}(ダメージ {event['damage']}{jumping})"
            return f"{who}{label}の{room}で回避" + ("(ジャンプ中)" if event["jumping"] else "")
        case "resist":
            return f"{label}: {RESISTS_JA[event['what']]}"
        case "miss":
            return f"{label}が「MISS」を表示"
        case "system":
            room = room_name(ship, event["room"], names)
            if event["site"] == fight_record.ION_AT_BUBBLE:
                text = f"{label}の{room}: 盾の位置でイオンが盾の設備にかかる"
            else:
                text = f"{label}の{room}の設備にダメージ"
            if event["system"] is not None:
                text += f"(体力 {event['health_before']}→{event['health_after']}"
                if event["ion_before"] != event["ion_after"]:
                    text += f"、イオン {event['ion_before']}→{event['ion_after']}"
                text += ")"
            else:
                text += "(設備なし)"
            return text
        case "hull":
            text = f"{label} 船体 {event['before']}→{event['after']}"
            if event["site"] == fight_record.EXPLOSION and event["room"] is not None:
                return text + f"({room_name(ship, event['room'], names)}の設備が爆発)"
            if event["site"] != fight_record.PROJECTILE_HIT:
                site = event["site"]
                text += f"({cause_text(f'site:{site:#x}')})"
            return text
        case "state":
            old, new = (
                "・".join(SHOT_FLAGS_JA[f] for f in fight_record.flags(event[k])) or "なし" for k in ("before", "after")
            )
            return f"弾の印 {old}→{new}"
        case "arrive":
            return f"{label}がジャンプ先に到着"
        case "down":
            by = (
                f"弾 #{event['by']}({origin_text(event['by'], shots)})"
                if event["by"] is not None
                else "どの弾でもないもの"
            )
            return f"{label}の{origin_text(event['shot'], shots)}と{by}がぶつかり、両方消えた"
    return str(event)


def table(headers, rows):
    yield "| " + " | ".join(headers) + " |"
    yield "| " + " | ".join("---" for _ in headers) + " |"
    for row in rows:
        yield "| " + " | ".join(str(cell).replace("|", r"\|") for cell in row) + " |"


def read_run(path, take=(kinds.PLAY,)):
    """-> (fights, summary, shots). Each fight: its result line, and the run's lines from the status record
    that began it to the result line (what was written meanwhile), with the decision before them.
    take: the kinds of run read (ftlenv/kinds.py); another is refused."""
    rows = list(kinds.rows(path, take))
    state = fight_record.format_of(rows)
    if state != "current":
        raise Earlier(state)
    summary = rows[-1]["summary"]
    stream, shots, seq = [], {}, 0
    for row in rows:
        if "raw" in row:
            stream.append(("decision", row | {"at": seq}))  # at: how many records came before it
        elif "events" in row:
            for event in map(fight_record.named, row["events"]):
                stream.append(("event", event | {"seq": seq}))
                seq += 1
                if event["kind"] in ("make", "fire"):
                    shots.setdefault(event["shot"], {})[event["kind"]] = event
        elif "fight" in row:
            stream.append(("fight", row["fight"]))
    fights = []
    for index, (kind, result) in enumerate(stream):
        if kind != "fight":
            continue
        begin = next(
            j
            for j in range(index - 1, -1, -1)
            if stream[j][0] == "event" and stream[j][1]["seq"] == result["start"]["seq"]
        )
        before = next((stream[j][1] for j in range(begin - 1, -1, -1) if stream[j][0] == "decision"), None)
        closed = result["closed"]  # what follows the closing record (the arrival) is not this fight's
        lines = [
            (kind, item)
            for kind, item in stream[begin:index]
            if closed is None or kind == "fight" or item["seq" if kind == "event" else "at"] <= closed
        ]
        fights.append({"result": result, "lines": lines, "before": before})
    return fights, summary, shots


def systems_text(ship, names):
    broken = [f"{names.get(n, n)} {h}/{m}" for n, (h, m) in (ship.get("systems") or {}).items() if h < m]
    if "systems" not in ship:
        return "不明"
    return "、".join(broken) or "なし"


def ship_text(ship, names):
    hull = "不明" if ship["hull"] is None else ship["hull"]
    return f"船体 {hull}、乗員 {ship.get('crew', '不明')}、損傷設備 {systems_text(ship, names)}"


def counts_text(counts, labels):
    return "、".join(f"{label} {counts[key]}" for key, label in labels.items() if counts.get(key)) or "なし"


def damage_text(parts):
    hull = "、".join(f"{cause_text(cause)} {n}" for cause, n in parts["hull"].items())
    systems = "、".join(f"{cause_text(cause)} {n}" for cause, n in parts["systems"].items())
    text = f"船体 {sum(parts['hull'].values())}" + (f"({hull})" if hull else "")
    text += f"、設備 {sum(parts['systems'].values())}" + (f"({systems})" if systems else "")
    if parts.get("ion"):
        ion = "、".join(f"{cause_text(cause)} {n}" for cause, n in parts["ion"].items())
        text += f"、イオン {sum(parts['ion'].values())}({ion})"
    if parts.get("repair"):
        text += f"、船体の回復 {sum(parts['repair'].values())}"
    return text


def health(value):
    return f"{value:.2f}".rstrip("0").rstrip(".")


def crew_text(parts):
    """The crew's part of one side's tally: health lost and gained by cause, deaths, drones."""
    out = []
    for part, label in (("crew", "乗員の体力 -"), ("crew_healed", "乗員の回復 +"), ("drones", "ドローンの体力 -")):
        if parts.get(part):
            causes = "、".join(f"{cause_text(cause)} {health(n)}" for cause, n in parts[part].items())
            out.append(f"{label}{health(sum(parts[part].values()))}({causes})")
    if parts.get("deaths"):
        causes = "、".join(f"{cause_text(cause)} {n}" for cause, n in parts["deaths"].items())
        out.append(f"死亡 {sum(parts['deaths'].values())}({causes})")
    return "、".join(out)


def hazards_text(parts, kind):
    """One side's fires or breaches: the places where one began by cause, those where one ended."""
    began, ended, _, _, _, seen, out = HAZARDS_JA[kind]
    texts = []
    if parts.get(began):
        causes = "、".join(f"{seen.get(cause) or cause_text(cause)} {n}" for cause, n in parts[began].items())
        texts.append(f"発生 {sum(parts[began].values())}か所({causes})")
    if parts.get(ended):
        ends = "、".join(f"{out.get(key, key)} {n}" for key, n in parts[ended].items())
        texts.append(f"消滅 {sum(parts[ended].values())}か所({ends})")
    return "、".join(texts)


def intruders_text(parts):
    """The intruders aboard one side's ship: how many began to be, how many stopped, by how."""
    out = []
    for part, label in (("intruders", "侵入"), ("intruders_out", "侵入でなくなる")):
        if parts.get(part):
            hows = "、".join(f"{how_text(key)} {n}" for key, n in parts[part].items())
            out.append(f"{label} {sum(parts[part].values())}({hows})")
    return "、".join(out)


def actions_text(counts):
    """What one ship did with its systems (the result line's "actions"), most often first."""
    out = []
    for key, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        what, _, by = key.partition("/")
        out.append(f"{ACTS_JA.get(what, what)}({BY_JA.get(by, by)}) {n}")
    return "、".join(out)


def control_text(event, label, names):
    """A record of a ship's controls, in words."""
    kind = event["kind"]
    if kind == "act":
        return f"{label}: {act_text(event, names)}({BY_JA.get(event['by'], event['by'])})"
    if kind == "request":
        rooms = (
            f"、部屋 {event['room_before']}→{event['room_after']}" if min(event["before"], event["after"]) < 0 else ""
        )
        return f"{label}のAIの転送の求め {event['before']}→{event['after']}{rooms}({BY_JA[event['by']]})"
    where = BY_JA[event["where"]]
    if kind == "intent":
        told = [f"{INTENT_FLAGS_JA[n]}" for i, n in enumerate(fight_record.INTENT_FLAGS) if event["after"] >> i & 1]
        return f"{label}のAIの意図: {'・'.join(told) or 'なし'}、ジャンプまで {event['timer']:.1f} 秒({where})"
    if kind == "unit":
        old, new = (
            "・".join(UNIT_FLAGS_JA[n] for i, n in enumerate(fight_record.UNIT_FLAGS) if event[k] >> i & 1) or "なし"
            for k in ("before", "after")
        )
        drone = f"({DRONES_JA[event['drone']]})" if event["drone"] and event["list"] != "hacking_drone" else ""
        return f"{label}の{UNITS_JA[event['list']]} {event['slot']}{drone} {old}→{new}({where})"
    system = f"{label}の{names.get(event['system'], event['system'])}"
    if kind == "hacked":
        return f"{system} ハッキングの段階 {event['before']}→{event['after']}({where})"
    if kind == "switch":
        if event["system"] == "hacking":
            old, new = (HACKING_JA[event[k]] for k in ("before", "after"))
            target = f"(相手: {names.get(event['target'], event['target'])})" if event["target"] else ""
            return f"{system} {old}→{new}{target}({where})"
        return f"{system} {event['before']}→{event['after']}({where})"
    parts = [
        f"{text} {event[f'{field}_before']}→{event[f'{field}_after']}"
        for field, text in (("power", "電力"), ("battery", "補助電池の電力"), ("bonus", "おまけの電力"))
        if event[f"{field}_before"] != event[f"{field}_after"]
    ]
    return f"{system} {'、'.join(parts)}({where})"


def order_text(event, label, ship, names):
    """A record of where the crew is sent or of a door, in words."""
    kind = event["kind"]
    if kind == "repeats":
        what = fight_record.ACTS[event["place"]] if event["of"] == "act" else event["of"]
        lines = f"(1フレームに {event['lines']} 件の組)" if event["lines"] > 1 else ""
        text = f"{ACTS_JA[f'again_{what}']}{lines}"
        return f"{label}: {text} {event['more']}回、フレーム {event['first']}〜{event['last']}"
    by = BY_JA[event["by"]]
    if kind == "door":
        rooms = "・".join("外" if event[k] is None else room_name(ship, event[k], names) for k in ("room1", "room2"))
        state = ("閉じた", "開いた")
        what = ACTS_JA[
            "door_"
            + ("opened" if event["open"] else "closed")
            + ("_again" if event["open"] == event["open_before"] else "")
        ]
        asked = "" if event["for_room"] is None else f"、部屋 {event['for_room']} のため"
        if event["task_room"] is not None and event["task_room"] != event["for_room"]:
            asked += f"(任務の部屋は {event['task_room']})"
        change = f"{state[event['open_before']]}→{state[event['open']]}"
        return f"{label}の扉 {event['door']}({rooms}): {what}({change}{asked}、{by})"
    who = f"{SIDES_JA.get('player' if event['owner'] == 0 else 'enemy')}の乗員({label}の一覧の {event['place']} 番)"
    if kind == "task":
        old, new = (
            task_text(event[a], event[b], event[c], names)
            for a, b, c in (("task_before", "system_before", "room_before"), ("task", "system", "room"))
        )
        return f"{who}の任務 {old}→{new}({by})"
    why = f"、{task_text(event['task'], event['task_system'], None, names)}のため" if event["task"] else ""
    goes = "" if event["goes"] else "(動かず)"
    was = f"いる部屋 {event['in_room']}、行き先だった部屋 {event['bound']}"
    return f"{who}を{room_name(ship, event['room'], names)}へ{goes}({was}{why}、{by})"


def task_text(task, system, room, names):
    about = [] if system is None else [names.get(system, system)]
    about += [] if room is None else [f"部屋 {room}"]
    return TASKS_JA.get(task, task) + (f"({'、'.join(about)})" if about else "")


def act_text(event, names):
    what = event["what"]
    if what in fightlog.BOTH_WAYS:
        return ACTS_JA[what + ("_on" if event["after"] else "_off")]
    if what in fight_record.TARGETED:
        return f"{ACTS_JA[what]}(相手の{names.get(event['about'], event['about'])})"
    if what in ("send", "return"):
        return f"{ACTS_JA[what]}(部屋 {event['about']}、{event['after']}人)"
    if what in fight_record.SUPER_SHIELD:
        limits = f"(上限 {event['limit_before']}→{event['limit_after']})"
        return f"{ACTS_JA[what]} {event['before']}→{event['after']}{limits}"
    if what.startswith("mind_"):
        return f"{ACTS_JA[what]} {event['before']}→{event['after']}"
    return ACTS_JA[what]


def how_text(key):
    how, _, drone = key.partition("/")
    return HOWS_JA.get(how, how) + ("(ドローン)" if drone else "")


def intruder_record_text(event, label, ship, names):
    """An intruder record: whose member, aboard which ship and room, and what changed."""
    who = f"{SIDES_JA.get('player' if event['owner'] == 0 else 'enemy')}の{'ドローン' if event['drone'] else '乗員'}"
    where = f"{label}の一覧の {event['place']} 番、{room_name(ship, event['room'], names)}"
    what = "侵入者になる" if event["started"] else "侵入者でなくなる"
    return f"{who}({where})が{what}({HOWS_JA[event['how']]})"


def fired_text(row, names):
    who = SIDES_JA.get(row["side"], row["side"])
    source = SOURCES_JA.get(row["source"], row["source"])
    if row["name"]:
        source = f"{names.get(row['name'], row['name'])}(スロット {row['slot']})"
    elif row["slot"] is not None:
        source += f" {row['slot']}"
    fates = []
    for key, label in FATES_JA.items():
        if row.get(key):
            fates.append(f"{label} {row[key]}")
        if row.get(f"{key}_after_end"):
            fates.append(f"決着後に{label} {row[f'{key}_after_end']}")
    kind = KINDS_JA.get(row["projectile"], row["projectile"])
    text = f"{who}の{source}の{kind} {row['fired']}発" + (f": {'、'.join(fates)}" if fates else "")
    if row.get("unlaunched"):
        text += f"(ほかに作られて放たれなかった弾 {row['unlaunched']})"
    return text


def known(value, otherwise="不明"):
    return otherwise if value is None else value


def run_outcome(outcome):
    return RUN_OUTCOMES_JA.get(outcome, f"記号 {outcome}")


def against_text(result, names):
    name = result["against"]
    text = names.get(name, name) if name else "名前の記録なし"
    if result["stage"] is not None:
        text += f" (旗艦 段階 {result['stage']})"
    return text


def report_fight(fight, names, summary):
    result = fight["result"]
    start, end, ships = result["start"], result["end"], result["ships"]
    sector = "不明" if result["sector"] is None else result["sector"] + 1
    beacon = known(result["beacon"])
    print(f"\n### 第{result['fight']}戦　セクター {sector}・地点 {beacon}　{against_text(result, names)}")
    print(f"開始 フレーム {known(start['frame'])}(判断 {known(start['decision'], '戦闘中の判断なし')})")
    print(f"　自船 {ship_text(ships['player']['start'], names)} / 敵船 {ship_text(ships['enemy']['start'], names)}")
    frames = end["frame"] - start["frame"] if end["frame"] is not None else None
    note = f"({NOTES_JA[end['note']]})" if end.get("note") else ""
    if end.get("run"):
        note += f"(走行の結果 {run_outcome(result_name(summary) if summary.get('loss_reason') else end['run'])})"
    print(
        f"決着 フレーム {known(end['frame'])}(判断 {known(end['decision'], '戦闘中の判断なし')}、"
        f"戦闘 {known(frames)} フレーム)　"
        f"{HOW_JA.get(end['how'], end['how'])}{note}"
    )
    print(f"　自船 {ship_text(ships['player']['end'], names)} / 敵船 {ship_text(ships['enemy']['end'], names)}")
    if result["outcomes"]:
        told = "、".join(f"{OUTCOMES_JA.get(w, w)}(フレーム {f})" for w, f in result["outcomes"])
        print(f"敵の結末のイベント: {told}")
    print(f"受けた損害: {damage_text(result['damage']['player'])}")
    print(f"与えた損害: {damage_text(result['damage']['enemy'])}")
    for key, label in (("player", "自船の乗員"), ("enemy", "敵船の乗員")):
        if crew_text(result["damage"][key]):
            print(f"{label}: {crew_text(result['damage'][key])}")
    for kind, hazard in (("fire_tile", "火災"), ("breach", "船体の穴")):
        for key, label in (("player", "自船"), ("enemy", "敵船")):
            if text := hazards_text(result["damage"][key], kind):
                print(f"{label}の{hazard}: {text}")
    for key, label in (("player", "自船"), ("enemy", "敵船")):
        if text := intruders_text(result["damage"][key]):
            print(f"{label}の侵入者: {text}")
    for key, label in (("player", "自船"), ("enemy", "敵船")):
        if text := actions_text(result["actions"][key]):
            print(f"{label}の行動(人に見えない値を含む): {text}")
    late = result["after_end"]
    if any(any(late[s].get(part) for part in ("hull", "systems", "ion", "repair")) for s in late):
        print(f"決着後の損害: 自船 {damage_text(late['player'])} / 敵船 {damage_text(late['enemy'])}")
    for key, label in (("player", "自船の乗員"), ("enemy", "敵船の乗員")):
        if crew_text(late[key]):
            print(f"決着後の{label}: {crew_text(late[key])}")
    for kind, hazard in (("fire_tile", "火災"), ("breach", "船体の穴")):
        for key, label in (("player", "自船"), ("enemy", "敵船")):
            if text := hazards_text(late[key], kind):
                print(f"決着後の{label}の{hazard}: {text}")
    for key, label in (("player", "自船"), ("enemy", "敵船")):
        if text := intruders_text(late[key]):
            print(f"決着後の{label}の侵入者: {text}")
    spent = result["spent"]
    print(f"消費: {counts_text(spent, RESOURCES) if spent is not None else '不明'}")
    reward = result["reward"]
    given = counts_text(reward, RESOURCES | ITEMS_JA | {"full_cargo": "満杯の選択へ回った品", "crew": "乗員"})
    print(f"報酬(ゲームが与えたもの、記録 {result['reward_records']} 件): {given}")
    for row in result["fired"]:
        print(f"弾: {fired_text(row, names)}")
    for row in result.get("earlier_shots", []):
        who, kind = SIDES_JA.get(row["side"], row["side"]), KINDS_JA.get(row["projectile"], row["projectile"])
        fate = FATES_JA.get(row["fate"], row["fate"])
        print(f"前の戦闘の弾: 第{row['fight']}戦で{who}が撃った{kind} {row['count']}発がこの戦闘中に{fate}")
    if result["crew_lasers"]:
        print(f"乗員の射撃(描画のみ): {counts_text(result['crew_lasers'], SIDES_JA)}")
    if summary.get("ending") and end["how"] == "run_ended":
        print(f"終了画面: {summary['ending'].splitlines()[0]}")
    print("\n「ゲームの記録」はゲームがその場で書いたもの、「状態の差」は判断ごとに読んだ状態の前回との差。\n")
    headers = ("フレーム", "弾", "ボットの手", "ゲームの記録", "状態の差(判断ごと)")
    print(*table(headers, repeated(timeline(fight, names))), sep="\n")


def repeated(rows):
    """Rows the same but for their frame, one after another, as one row: first〜last frame, and how many."""
    for _, grouped in groupby(rows, key=lambda row: row[1:]):
        group = list(grouped)
        if len(group) == 1:
            yield group[0]
        else:
            yield (f"{group[0][0]}〜{group[-1][0]} ({len(group)}回)", *group[0][1:])


def record_text(event, raw, names, shots):
    if event["kind"] in BOUNDARY_KINDS:
        return boundary_text(event)
    if event["kind"] == "crew":
        return crew_record_text(event, side_of(raw, event["ship"])[1], shots)
    if event["kind"] == "intruder":
        ship, label = side_of(raw, event["ship"])
        return intruder_record_text(event, label, ship, names)
    if event["kind"] in ("verdict", "beam", "drone_hit", "end", "dropped", "alive"):
        ship, label = side_of(raw, event["space" if event["kind"] == "end" else "ship"])
        return shot_end_text(event, label, ship, names)
    if event["kind"] in fight_record.CONTROL_KINDS:
        return control_text(event, side_of(raw, event["ship"])[1], names)
    if event["kind"] in fight_record.ORDER_KINDS:
        ship, label = side_of(raw, event["ship"])
        return order_text(event, label, ship, names)
    if event["kind"] in HAZARDS_JA:
        ship, label = side_of(raw, event["ship"])
        return hazard_record_text(event, label, ship, names, shots)
    return event_text(event, raw, names, shots)


def timeline(fight, names):
    result, shots = fight["result"], fight["shots"]
    end = result["end"]["seq"]  # rows after the end record are 決着後 (a frame number is shared by paused loops)
    before = fight["before"]
    lines = [line for line in fight["lines"] if line[0] != "fight"]  # the fight before closes inside this one
    for kind, group in groupby(lines, key=lambda item: item[0]):
        items = [item for _, item in group]
        if kind == "decision":
            for row in items:
                raw = row["raw"]
                moves = " / ".join(dict.fromkeys(move_text(row, names)))
                what = []
                if before:
                    for side, label in (("player", "自船"), ("enemy", "敵船")):
                        here = list(ship_events(before["raw"], raw, side, names))
                        if here:
                            what.append(f"{label} {'、'.join(here)}")
                    balances = list(
                        values_changed(before["raw"].get("player") or {}, raw.get("player") or {}, RESOURCES)
                    )
                    if balances:
                        what.append("、".join(balances))
                frame = raw.get("sim_frames")
                late = "決着後 " if end is not None and row["at"] > end else ""
                if moves or what:
                    yield f"{late}{frame}", "", moves, "", " / ".join(what)
                before = row
            continue
        raw = before["raw"] if before else {}
        items = [e for e in items if e["kind"] not in STATE_KINDS]  # told in the result line's ship states
        for (frame, shot, after), grouped in groupby(
            items, key=lambda e: (e["frame"], e.get("shot"), end is not None and e["seq"] > end)
        ):
            late = "決着後 " if after else ""
            text = "、".join(record_text(e, raw, names, shots) for e in grouped)
            yield f"{late}{frame}", "—" if shot is None else f"#{shot}", "", text, ""


def folder_report(paths, heading):
    by_sector, not_read, unread, others = defaultdict(list), defaultdict(list), [], defaultdict(list)
    for path in paths:
        kind = kinds.told(path)
        if kind is not None and kind.name != kinds.PLAY:
            others[kind.name].append(path.name.removesuffix(".jsonl.gz"))
            continue
        try:
            fights, _, _ = read_run(path)
        except kinds.Disagrees:
            others[None].append(path.name.removesuffix(".jsonl.gz"))
            continue
        except Earlier as why:
            not_read[why.args[0]].append(path.name.removesuffix(".jsonl.gz"))
            continue
        except (OSError, EOFError, ValueError):
            unread.append(path.name.removesuffix(".jsonl.gz"))
            continue
        for fight in fights:
            by_sector[fight["result"]["sector"]].append(fight["result"])
    runs = len(paths) - sum(map(len, others.values()))
    print(f"## {heading}　走行記録 {runs}本、戦闘 {sum(map(len, by_sector.values()))}件")
    for kind, seeds in others.items():
        print(f"{KIND_JA[kind]}: {len(seeds)}本、数に入れていません ({', '.join(seeds)})")
    for why, seeds in not_read.items():
        print(f"{NOT_READ[why]}: {len(seeds)}本 ({', '.join(seeds)})")
    if unread:
        print(f"最後まで読めない記録 {len(unread)}本 ({', '.join(unread)})")
    headers = (
        "セクター",
        "戦闘数",
        "決着の内訳",
        "受けた船体損害",
        "乗員の減少",
        "決着時の損傷設備数",
        "消費 燃料/ミサイル/ドローン部品",
        "報酬 スクラップ/燃料/ミサイル/ドローン部品",
        "戦闘フレーム",
    )
    rows = []
    for sector, results in sorted(by_sector.items(), key=lambda x: (x[0] is None, x[0] or 0)):
        hows = Counter(r["end"]["how"] for r in results)
        order = "、".join(f"{HOW_JA.get(k, k)} {n}" for k, n in hows.most_common())
        crew = [
            r["ships"]["player"]["start"]["crew"] - r["ships"]["player"]["end"]["crew"]
            for r in results
            if "crew" in r["ships"]["player"]["start"] and "crew" in r["ships"]["player"]["end"]
        ]
        broken = [
            sum(1 for h, m in r["ships"]["player"]["end"]["systems"].values() if h < m)
            for r in results
            if "systems" in r["ships"]["player"]["end"]
        ]
        spent = [r["spent"] for r in results if r["spent"] is not None]
        frames = [r["end"]["frame"] - r["start"]["frame"] for r in results if r["end"]["frame"] is not None]
        known = len(results)
        rows.append(
            (
                "不明" if sector is None else sector + 1,
                known,
                order,
                f"{mean(sum(r['damage']['player']['hull'].values()) for r in results):.2f}",
                f"{mean(crew):.2f}" if len(crew) == known else "不明",
                f"{mean(broken):.2f}" if len(broken) == known else "不明",
                "/".join(f"{mean(s[k] for s in spent):.2f}" for k in ("fuel", "missiles", "drone_parts"))
                if len(spent) == known
                else "不明",
                "/".join(
                    f"{mean(r['reward'][k] for r in results):.2f}" for k in ("scrap", "fuel", "missiles", "drone_parts")
                ),
                f"{mean(frames):.0f}" if len(frames) == known else "不明",
            )
        )
    print("件数以外は1戦あたりの平均。すべて記録の結果行から。")
    print(*table(headers, rows), sep="\n")


def main():
    parser = argparse.ArgumentParser(description="保存済みの走行記録から戦闘を読む。")
    parser.add_argument("run", metavar="RUN")
    parser.add_argument("seed", metavar="SEED", type=int, nargs="?")
    args = parser.parse_args()
    folder = ROOT / "env/runs" / args.run
    if not folder.is_dir():
        folder = MAIN / "env/runs" / args.run
    paths = sorted(folder.glob("*.jsonl.gz")) if args.seed is None else [folder / f"{args.seed}.jsonl.gz"]
    if not paths or not paths[0].is_file():
        parser.exit(1, f"走行記録が見つかりません({folder}、シード {args.seed if args.seed is not None else '全件'})\n")
    manifest = folder / "manifest.json"
    aided = manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("conditions", {}).get("cheat")
    if aided:
        print("この走行には検証用の補助が入っています。\n")
    if args.seed is None:
        folder_report(paths, folder.name)
        return
    try:
        kind = kinds.of_record(paths[0])
        fights, summary, shots = read_run(paths[0], kinds.KINDS)
    except kinds.Disagrees as why:
        parser.exit(1, f"{KIND_JA[None]}: {why}\n")
    except Earlier as why:
        parser.exit(1, f"{NOT_READ[why.args[0]]}\n")
    except (OSError, EOFError, ValueError):
        parser.exit(1, "記録を最後まで読めません(途中で切れているか壊れています)\n")
    names = load_names(MAIN / "data" if folder.is_relative_to(MAIN) else ROOT / "data")
    print(f"## {folder.name}　シード {args.seed}　{len(fights)}戦　(走行の結果 {run_outcome(result_name(summary))})")
    if kind.name != kinds.PLAY:
        print(f"{KIND_JA[kind.name]}。通常の走行の戦闘として数えないでください。")
    for fight in fights:
        fight["shots"] = shots
        report_fight(fight, names, summary)


if __name__ == "__main__":
    main()
