"""Public priors built from fictional assets. No installed game or extraction is needed."""

import builtins
import io
import json
from pathlib import Path

import numpy as np
import pytest

from learn import priors
from learn.priors import SOURCES, build_bundle, build_from_objects, load_bundle, save_bundle


def objects():
    tables = {s: {} for s in SOURCES}
    tables["weapons"]["Pebble"] = {"damage": -0.0, "type": "BEAM", "boost": {"type": "damage", "count": 2}}
    tables["drones"]["Pebble"] = {"cost": 7, "target": "DRONES", "power": 2}
    tables["augments"]["Ribbon"] = {"stackable": False, "value": "1.f"}
    tables["crew"]["Wisp"] = {"bp": 3}
    tables["systems"]["Weaver"] = {"maxPower": 3, "upgrade_cost_to_level": {"2": 17, "4": 99}}
    tables["items"]["Pear"] = {"rarity": 4}
    tables["player_ships"]["Box"] = {"hull": 11}
    tables["enemy_ships"]["Box"] = {"weapon_slots": None, "drone_slots": None}
    tables["sectors"] = {"sectors": {"Mint": {"category": None, "unique": True, "ae_only": False}}}
    quiet = [{"p_fraction": "1", "effects": [{"kind": "img"}, {"kind": "skip", "ignored_by_game": True}]}]
    busy = [{"p_fraction": "1", "effects": [{"kind": "ship"}, {"kind": "ship"}]}]
    text = {"en": "Look up"}
    tables["events"] = {
        "events": {
            "left": {"text": {"list": "outer"}, "choices": [{"text": text, "outcomes": quiet, "outcomes_ae": busy}]},
            "right": {"text": None, "choices": [{"text": text, "outcomes": quiet, "outcomes_ae": None}]},
        },
        "text_lists": {"outer": {"entries": [{"list": "inner"}, text]}, "inner": {"entries": [text]}},
    }
    tables["events"]["text_lists"]["TIPS_LIST_PC"] = {"entries": [{"en": "Velvet comet"}]}
    tables["text_en"] = {
        "first_run_tip_pc": "Tin thistle",
        "distraction": "Amber spool",
        "added_quest": "Mint orbit",
        "unlock_ship_cobalt": "Copper fern",
        "event_crew_full": "Violet kettle",
    }
    return tables


def write_tables(directory, tables):
    for name, table in tables.items():
        (directory / (name + ".json")).write_text(json.dumps(table), encoding="utf-8")


def cell(bundle, ns, key, field):
    columns = [col["name"] for col in bundle.manifest["columns"]]
    return bundle.matrix[bundle.lookup(ns, key)].reshape(-1, 3)[columns.index(field)].tolist()


def test_synthetic_build_cannot_open_repo_assets(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    roots = {root}
    if root.parent.name == "lanes":
        roots.add(root.parents[2])
    forbidden = [base / name for base in roots for name in ("data", "game")]

    def guard(original):
        def guarded(file, *args, **kwargs):
            if not isinstance(file, int) and any(Path(file).resolve().is_relative_to(p) for p in forbidden):
                raise AssertionError("opened project assets")
            return original(file, *args, **kwargs)

        return guarded

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    for directory in forbidden:
        with pytest.raises(AssertionError, match="opened project assets"):
            (directory / "trap").read_bytes()
    write_tables(tmp_path, objects())
    bundle = build_bundle(tmp_path, sounds=(), capacity=12)
    assert bundle.matrix.shape == (12, 318)
    assert not bundle.matrix.flags.writeable
    assert not np.any(bundle.matrix[0])
    assert not np.signbit(bundle.matrix[bundle.matrix == 0]).any()
    assert bundle.lookup("weapon", "Pebble") == 1
    assert bundle.lookup("drone", "Pebble") == 2
    assert bundle.lookup("event_text", "Look up") == 10
    assert bundle.lookup("choice_text", "Look up") == 11
    for ns, key, field, expected in (
        ("weapon", "Pebble", "weapon.damage", [0, 1, 1]),
        ("weapon", "Pebble", "common.cost", [0, 0, 1]),
        ("weapon", "Pebble", "drone.power", [0, 0, 0]),
        ("weapon", "Pebble", "weapon.boost.type_is_damage", [1, 1, 1]),
        ("weapon", "Pebble", "weapon.type_is_BEAM", [1, 1, 1]),
        ("drone", "Pebble", "drone.target_is_LASERS", [0, 1, 1]),
        ("augment", "Ribbon", "augment.value", [1, 1, 1]),
        ("augment", "Ribbon", "augment.stackable", [0, 1, 1]),
        ("crew_race", "Wisp", "common.bp", [3, 1, 1]),
        ("system", "Weaver", "system.upgrade_cost_to_level.2", [17, 1, 1]),
        ("system", "Weaver", "system.upgrade_cost_to_level.3", [0, 0, 1]),
        ("system", "Weaver", "system.upgrade_cost_to_level.4", [0, 0, 0]),
        ("item", "Pear", "common.rarity", [4, 1, 1]),
        ("player_ship", "Box", "ship.hull", [11, 1, 1]),
        ("enemy_ship", "Box", "ship.weapon_slots", [0, 0, 1]),
        ("enemy_ship", "Box", "ship.drone_slots", [0, 0, 1]),
        ("sector", "Mint", "sector.unique", [1, 1, 1]),
        *(("sector", "Mint", f"sector.category_is_{kind}", [0, 0, 1]) for kind in ("civilian", "hostile", "nebula")),
        ("choice_text", "Look up", "choice.ship.p_min", [0, 1, 1]),
        ("choice_text", "Look up", "choice.ship.p_max", [1, 1, 1]),
        ("choice_text", "Look up", "choice.weapon.p_max", [0, 1, 1]),
    ):
        assert cell(bundle, ns, key, field) == expected


def test_shared_choice_probabilities():
    tables = objects()

    def build(ae):
        return build_from_objects(tables, capacity=14, ae=ae)

    def maximum(bundle):
        return cell(bundle, "choice_text", "Look up", "choice.ship.p_max")

    assert maximum(build(False)) == [0, 1, 1]
    choice = tables["events"]["events"]["left"]["choices"][0]
    choice["outcomes_ae"][0]["p_fraction"] = "1/3"
    choice["outcomes_ae"].append({"p_fraction": "2/3", "effects": []})
    assert maximum(build(True)) == [np.float32(1 / 3), 1, 1]
    choice["outcomes"] = None
    bundle = build(False)
    for bound in ("p_min", "p_max"):
        assert cell(bundle, "choice_text", "Look up", f"choice.ship.{bound}") == [0, 0, 1]


def test_ids_survive_retirement_and_aliases_are_reserved():
    tables = objects()
    args = {"capacity": 14, "aliases": {("weapon", "Pebble"): ["Rock"]}}
    original = build_from_objects(tables, **args)
    # Object-form source hashes and issuance ignore JSON dictionary insertion order.
    shuffled = json.loads(json.dumps(tables), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
    assert original.bundle_id == build_from_objects(shuffled, **args).bundle_id
    del tables["weapons"]["Pebble"]
    tables["weapons"]["Acorn"] = {}
    new = build_from_objects(tables, capacity=14, parent_manifest=original.manifest)
    assert new.manifest["parent_bundle_id"] == original.bundle_id
    assert new.lookup("weapon", "Acorn") == 12
    assert original.lookup("weapon", "Rock") == 1
    for ns, key in (("weapon", "Rock"), ("weapon", "Pebble"), ("absent", "Acorn"), ("weapon", 0)):
        with pytest.raises(KeyError):
            new.lookup(ns, key)
    for e in original.manifest["vocab"][1:]:
        assert new.lookup(e["namespace"], e["key"]) == e["id"]
    assert not new.matrix[[0, 1, 13]].any()
    for clash in ("Rock", "Pebble"):
        with pytest.raises(ValueError, match="conflicting"):
            build_from_objects(tables, parent_manifest=new.manifest, aliases={("weapon", "Acorn"): [clash]})
    parent = new.manifest
    parent["vocab"][0]["id"] = 2
    with pytest.raises(ValueError, match="bundle ID"):
        build_from_objects(tables, parent_manifest=parent)
    with pytest.raises(ValueError, match="capacity"):
        build_from_objects(tables, capacity=11)


@pytest.mark.parametrize("bad", ["1.0", True, 16777217, 10**400, 1e99, float("nan")])
def test_numeric_fields_refuse_invalid_values(bad):
    tables = objects()
    tables["augments"]["Ribbon"]["value"] = bad
    with pytest.raises(ValueError):
        build_from_objects(tables)


@pytest.mark.parametrize(
    ("source", "key", "field", "bad"),
    [
        ("weapons", "Pebble", "type", "NEW"),
        ("weapons", "Pebble", "lockdown", 2),
        ("augments", "Ribbon", "stackable", 1),
    ],
)
def test_invalid_enum_or_boolean(source, key, field, bad):
    tables = objects()
    tables[source][key][field] = bad
    with pytest.raises(ValueError):
        build_from_objects(tables)


@pytest.mark.parametrize(
    "text",
    [{"list": "outer"}, {"list": "unknown"}, {"literal": "missing"}, {"en": 1}, {"list": "inner", "en": "ambiguous"}],
)
def test_invalid_text_list_or_leaf(text):
    tables = objects()
    tables["events"]["text_lists"]["inner"]["entries"] = [text]
    with pytest.raises(ValueError):
        build_from_objects(tables)


@pytest.mark.parametrize("probabilities", [[], ["-1", "2"], ["1/3"], ["??"], ["1/0"], [True]])
def test_invalid_distribution(probabilities):
    tables = objects()
    tables["events"]["events"]["left"]["choices"][0]["outcomes_ae"] = [
        {"p_fraction": p, "effects": []} for p in probabilities
    ]
    with pytest.raises(ValueError):
        build_from_objects(tables)


def test_unknown_effect_refused():
    tables = objects()
    tables["events"]["events"]["left"]["choices"][0]["outcomes_ae"][0]["effects"] = [{"kind": "snow"}]
    with pytest.raises(ValueError, match="unknown effect"):
        build_from_objects(tables)


@pytest.mark.parametrize("raw", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}'])
def test_strict_asset_loader(tmp_path, raw):
    write_tables(tmp_path, objects())
    path = tmp_path / "crew.json"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build_bundle(tmp_path)
    path.write_text(raw)
    with pytest.raises(ValueError):
        build_bundle(tmp_path)


@pytest.mark.parametrize("file", ["matrix.f32", "manifest.json"])
def test_bundle_round_trip_and_tampering(tmp_path, file):
    bundle = build_from_objects(objects(), capacity=14)
    save_bundle(bundle, tmp_path)
    restored = load_bundle(tmp_path)
    assert restored.bundle_id == bundle.bundle_id
    assert restored.matrix.tobytes() == bundle.matrix.tobytes()
    path = tmp_path / file
    raw = bytearray(path.read_bytes())
    if file == "matrix.f32":
        raw[4 * 318] ^= 1
    else:
        raw = raw.replace(b"Pebble", b"Bubble")
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        load_bundle(tmp_path)


def test_first_issue_orders_utf8_keys_within_each_namespace():
    tables = objects()
    tables["weapons"] = {key: {} for key in ("芒", "É", " B", "a", "A")}
    bundle = build_from_objects(tables, capacity=18)
    keys = (" B", "A", "a", "É", "芒")
    assert [bundle.lookup("weapon", key) for key in keys] == [1, 2, 3, 4, 5]


def test_columns_follow_the_published_layout():
    bundle = build_from_objects(objects(), capacity=12)
    columns = [c["name"] for c in bundle.manifest["columns"]]
    groups = (
        ("common", "cost rarity bp"),
        (
            "weapon",
            "damage shots sp fireChance breachChance stunChance stun ion sysDamage persDamage hullBust lockdown "
            "cooldown power missiles speed length radius chargeLevels boost.amount boost.count "
            "boost.type_is_cooldown boost.type_is_damage type_is_LASER type_is_MISSILES type_is_BEAM "
            "type_is_BOMB type_is_BURST",
        ),
        (
            "drone",
            "power cooldown dodge speed type_is_BATTLE type_is_BOARDER type_is_COMBAT type_is_DEFENSE "
            "type_is_HACKING type_is_REPAIR type_is_SHIELD type_is_SHIP_REPAIR target_is_DRONES target_is_LASERS",
        ),
        ("augment", "stackable value"),
        ("system", "startPower maxPower " + " ".join(f"upgrade_cost_to_level.{i}" for i in range(2, 9))),
        ("ship", "hull reactor_power weapon_slots drone_slots"),
        ("sector", "min_sector unique ae_only category_is_civilian category_is_hostile category_is_nebula"),
    )
    effects = [
        "augment",
        "autoReward",
        "boarders",
        "crewMember",
        "damage",
        "drone",
        "environment",
        "item_modify",
        "modifyPursuit",
        "quest",
        "remove",
        "removeCrew",
        "reveal_map",
        "secretSector",
        "ship",
        "status",
        "store",
        "unlockShip",
        "upgrade",
        "weapon",
    ]
    assert columns == [f"{g}.{f}" for g, names in groups for f in names.split()] + [
        f"choice.{k}.{p}" for k in effects for p in ("p_min", "p_max")
    ]


def test_sound_labels_and_retirement():
    from ftlenv import visible

    from learn.priors import sound_labels

    assert sound_labels() == tuple(sorted(set(visible.SOUND_CLASSES) | set(visible.SOUND_LOOPS)))
    assert "ship_bursts" not in sound_labels()
    original = build_from_objects(objects(), sounds=("Tick", "Bell"), aliases={("sound", "Bell"): ["Chime"]})
    newer = build_from_objects(objects(), sounds=("Tick", "Echo"), parent_manifest=original.manifest)
    assert newer.lookup("sound", "Tick") == original.lookup("sound", "Tick")
    assert newer.lookup("sound", "Echo") > original.lookup("sound", "Tick")
    with pytest.raises(KeyError):
        newer.lookup("sound", "Chime")
    assert not newer.matrix[newer.lookup("sound", "Tick")].any()
    for invalid in ([""], ["Bell", "Bell"], [False], "Bell"):
        with pytest.raises(ValueError):
            build_from_objects(objects(), sounds=invalid)


def test_bundle_directory_is_guarded():
    import re

    from learn.priors import DEFAULT_BUNDLE_DIR
    from scripts.check_tracked_files import FORBIDDEN

    root = Path(__file__).resolve().parents[1]
    assert f"/{DEFAULT_BUNDLE_DIR}/" in (root / ".gitignore").read_text().splitlines()
    for path in (DEFAULT_BUNDLE_DIR / "manifest.json", Path("elsewhere/matrix.f32")):
        assert any(re.search(pattern, str(path)) for pattern, _ in FORBIDDEN)


def test_exact_display_suffixes():
    b = build_from_objects(objects())
    event = b.lookup("event_text", "Look up")
    assert b.resolve_text("event_text", "Look up") == (event, ())
    for tip in ("Velvet comet", "Tin thistle"):
        assert b.resolve_text("event_text", "Look up \n \n" + tip) == (event, ("tip",))
    assert b.resolve_text("event_text", "Look up \n\nMint orbit \n\nCopper fern") == (event, ("quest", "unlock"))
    for suffix, tags in (("Amber spool", ("distraction",)), ("Amber spool \n\nCopper fern", ("distraction", "unlock"))):
        assert b.resolve_text("event_text", "Look up \n\n" + suffix) == (event, tags)
        with pytest.raises(KeyError):
            b.resolve_text("event_text", "Missing \n\n" + suffix)
    assert b.resolve_text("choice_text", "Look up Violet kettle") == (
        b.lookup("choice_text", "Look up"),
        ("crew_full",),
    )
    for text in (
        "Fog tin \n\nMint orbit",
        "Look up\n\nMint orbit",
        "Look up \n\nMint orbits",
        "Look up \n\nMint orbit \n\nMint orbit",
    ):
        with pytest.raises(KeyError) as error:
            b.resolve_text("event_text", text)
        assert error.value.args == (("event_text", text),)
    for ns, value in (("item", "Pear"), ("event_text", 1)):
        with pytest.raises(ValueError):
            b.resolve_text(ns, value)


def test_display_text_precedence():
    tables = objects()
    longer = "Mint orbit \n\nTin thistle"
    exact = "Linen moon \n\nTin thistle"
    tables["events"]["events"]["extra"] = {"text": {"en": exact}, "choices": []}
    tables["text_en"].update(added_quest=longer, added_quest_sector="Tin thistle")
    b = build_from_objects(tables)
    assert b.resolve_text("event_text", exact) == (b.lookup("event_text", exact), ())
    assert b.resolve_text("event_text", "Look up \n\n" + longer) == (b.lookup("event_text", "Look up"), ("quest",))


def test_suffix_manifest_verified():
    b = build_from_objects(objects())
    m = b.manifest
    m["suffixes"]["event_text"][0]["sep"] = "~"
    with pytest.raises(ValueError, match="bundle ID"):
        priors.FrozenBundle(priors._json(m), b.matrix).verify()
    m["bundle_id"] = priors._bundle_id(m)
    with pytest.raises(ValueError, match="suffix"):
        priors.FrozenBundle(priors._json(m), b.matrix).verify()


@pytest.mark.parametrize("bad", [[], {"mint": 1}, {1: "mint"}])
def test_invalid_label_table(bad):
    with pytest.raises(ValueError, match="text_en"):
        build_from_objects(objects() | {"text_en": bad})


def test_event_text_single_leading_space_resolution():
    b = build_from_objects(objects())
    event = b.lookup("event_text", "Look up")
    assert b.resolve_text("event_text", " Look up") == (event, ())
    assert b.resolve_text("event_text", " Look up \n\nMint orbit") == (event, ("quest",))
    assert b.resolve_text("event_text", " Look up \n \nTin thistle") == (event, ("tip",))
    assert b.resolve_text("event_text", " Look up \n\nMint orbit \n\nCopper fern") == (event, ("quest", "unlock"))
    for ns, text in (
        ("event_text", "  Look up"),
        ("event_text", "Look up "),
        ("event_text", " Look up "),
        ("event_text", "Look up\n\nMint orbit"),
        ("event_text", " Look up\n\nMint orbit"),
        ("event_text", " Missing"),
        ("event_text", " Missing \n\nMint orbit"),
        ("event_text", " "),
        ("choice_text", " Look up"),
        ("choice_text", " Look up Violet kettle"),
    ):
        with pytest.raises(KeyError) as error:
            b.resolve_text(ns, text)
        assert error.value.args == ((ns, text),)

    # Exact match takes precedence when a vocabulary key literally begins with a space,
    # while double leading space is still rejected.
    tables = objects()
    tables["events"]["events"]["spaced"] = {"text": {"en": " Look up"}, "choices": []}
    b_spaced = build_from_objects(tables)
    spaced_id = b_spaced.lookup("event_text", " Look up")
    plain_id = b_spaced.lookup("event_text", "Look up")
    assert spaced_id != plain_id
    assert b_spaced.resolve_text("event_text", " Look up") == (spaced_id, ())
    assert b_spaced.resolve_text("event_text", " Look up \n\nMint orbit") == (spaced_id, ("quest",))
    with pytest.raises(KeyError) as error:
        b_spaced.resolve_text("event_text", "  Look up")
    assert error.value.args == (("event_text", "  Look up"),)


def test_no_time_and_intruder_energy_suffixes_and_encode_flags():
    from ftlenv import visible
    from test_encode import rich

    from learn import encode, layout

    tables = objects()
    tables["text_en"].update(no_time="Silver lantern", intruder_energy="Quartz beacon")
    b = build_from_objects(tables)
    event = b.lookup("event_text", "Look up")
    assert b.resolve_text("event_text", "Look up \n\nSilver lantern") == (event, ("no_time",))
    assert b.resolve_text("event_text", "Look up \n\nQuartz beacon") == (event, ("intruder_energy",))
    assert b.resolve_text("event_text", " Look up \n\nSilver lantern") == (event, ("no_time",))
    assert b.resolve_text("event_text", "Look up \n\nMint orbit \n\nSilver lantern") == (event, ("quest", "no_time"))
    assert b.resolve_text("event_text", "Look up \n\nSilver lantern \n\nMint orbit") == (event, ("quest", "no_time"))
    assert b.resolve_text("event_text", "Look up \n\nCopper fern \n\nQuartz beacon") == (
        event,
        ("unlock", "intruder_energy"),
    )
    assert b.resolve_text("event_text", "Look up \n\nSilver lantern \n\nQuartz beacon") == (
        event,
        ("no_time", "intruder_energy"),
    )
    for bad in ("Look up\n\nSilver lantern", "Look up\n\nQuartz beacon"):
        with pytest.raises(KeyError) as error:
            b.resolve_text("event_text", bad)
        assert error.value.args == (("event_text", bad),)

    # Verify via encode_observation that no_time/intruder_energy leave quest_added == 0 while quest sets it to 1.
    from tests.test_visible import situated

    obs = rich()
    base_obs = visible.mask(situated())
    player = base_obs["player"]
    enc_tables = objects()
    for source, names in {
        "player_ships": [player["name"]],
        "systems": [*(s["name"] for s in player["systems"]), "doors"],
        "enemy_ships": ["Box"],
        "crew": [p["species"] for p in player["crew"]],
        "weapons": [box["name"] for box in base_obs["equipment"] if box["holds"] == "weapon"],
        "augments": [box["name"] for box in base_obs["equipment"] if box["holds"] == "augment"],
        "items": ["fuel", "missiles", "drones"],
    }.items():
        enc_tables[source].update({n: {} for n in names})
    enc_tables["sectors"]["sectors"].update({s["type"]: {} for s in situated()["map"]["sectors"] if s.get("type")})
    enc_tables["text_en"].update(no_time="Silver lantern", intruder_energy="Quartz beacon")
    enc_bundle = build_from_objects(enc_tables, sounds=priors.sound_labels(), capacity=256)
    spec = encode.schema(enc_bundle)
    dialog_kind = spec.kind("dialog")
    dialog_fields = spec.fields[dialog_kind]
    expected_id = enc_bundle.lookup("event_text", "Look up")

    for text, expected_flags in (
        ("Look up \n\nSilver lantern", {"has_tip": 0, "quest_added": 0, "distraction_buoys": 0, "ship_unlocked": 0}),
        ("Look up \n\nQuartz beacon", {"has_tip": 0, "quest_added": 0, "distraction_buoys": 0, "ship_unlocked": 0}),
        ("Look up \n\nMint orbit", {"has_tip": 0, "quest_added": 1, "distraction_buoys": 0, "ship_unlocked": 0}),
        (
            "Look up \n\nMint orbit \n\nSilver lantern",
            {"has_tip": 0, "quest_added": 1, "distraction_buoys": 0, "ship_unlocked": 0},
        ),
    ):
        obs["event"]["text"] = text
        obs["event"]["options"][0]["text"] = "Look up"
        enc = encode.encode_observation(obs, enc_bundle)
        dialog_rows = [rec for rec in enc.builder.records if rec[0] == dialog_kind]
        assert len(dialog_rows) == 1
        _, name_id, _, values, states = dialog_rows[0]
        assert name_id == expected_id
        for flag, expected_val in expected_flags.items():
            slot = dialog_fields.index(flag)
            assert (values[slot], states[slot]) == (expected_val, layout.KNOWN), (text, flag)


def test_remove_crew_indexing_and_two_pass_append_only_child_bundle():
    sounds = ("Tick", "Bell")
    base_tables = objects()
    plain = build_from_objects(base_tables, sounds=sounds, capacity=24)
    assert plain.parent_bundle_id is None

    v2_tables = objects()
    v2_tables["events"]["text_lists"]["clone_list"] = {"entries": [{"en": "Willow spark"}, {"en": "Look up"}]}
    v2_tables["events"]["events"]["left"]["effects"] = [
        {"kind": "removeCrew", "text": {"en": "Cedar clone"}},
        {"kind": "removeCrew", "text": {"list": "clone_list"}},
        {"kind": "removeCrew", "text": None},
        {"kind": "removeCrew"},
        {"kind": "ship"},
    ]
    v2_tables["text_en"]["no_time"] = "Silver lantern"

    v1_manifest, v1_matrix = priors._build_manifest(
        v2_tables,
        sounds=sounds,
        parent_manifest=None,
        capacity=24,
        ae=True,
        locale="en",
        source_hashes=None,
        aliases=None,
        suffix_layout=priors.LEGACY_SUFFIX_LAYOUT,
        include_remove_crew=False,
        allow_legacy_suffixes=True,
    )
    # Current FrozenBundle verification strictly rejects legacy 4-tag suffix layouts.
    with pytest.raises(ValueError, match="suffix"):
        priors.FrozenBundle(priors._json(v1_manifest), v1_matrix).verify()

    child = build_from_objects(v2_tables, sounds=sounds, capacity=24)
    n_v1 = len(v1_manifest["vocab"])
    assert child.parent_bundle_id == v1_manifest["bundle_id"]
    assert child.matrix_sha256 == v1_manifest["matrix_sha256"]
    assert len(child.manifest["vocab"]) == n_v1 + 2
    for entry in v1_manifest["vocab"]:
        assert child.lookup(entry["namespace"], entry["key"]) == entry["id"]
    assert child.lookup("sound", "Bell") == next(e["id"] for e in v1_manifest["vocab"] if e["key"] == "Bell")
    assert child.lookup("sound", "Tick") == next(e["id"] for e in v1_manifest["vocab"] if e["key"] == "Tick")
    assert child.lookup("event_text", "Cedar clone") == n_v1 + 1
    assert child.lookup("event_text", "Willow spark") == n_v1 + 2
    assert child.resolve_text("event_text", "Cedar clone") == (n_v1 + 1, ())
    assert child.resolve_text("event_text", "Willow spark \n\nSilver lantern") == (n_v1 + 2, ("no_time",))
    assert not child.matrix[n_v1 + 1 :].any()

    # Explicit parent_manifest works for both legacy v1 (4-tag) and current v2 (6-tag) manifests.
    explicit_from_v1 = build_from_objects(v2_tables, sounds=sounds, parent_manifest=v1_manifest, capacity=24)
    assert explicit_from_v1.bundle_id == child.bundle_id
    assert explicit_from_v1.parent_bundle_id == v1_manifest["bundle_id"]

    v3_tables = json.loads(json.dumps(v2_tables))
    v3_tables["events"]["events"]["extra"] = {"text": {"en": "Birch echo"}, "choices": []}
    grandchild = build_from_objects(v3_tables, sounds=sounds, parent_manifest=child.manifest, capacity=24)
    assert grandchild.parent_bundle_id == child.bundle_id
    assert grandchild.lookup("event_text", "Birch echo") == n_v1 + 3
    for entry in child.manifest["vocab"]:
        assert grandchild.lookup(entry["namespace"], entry["key"]) == entry["id"]

    # Suffix-only v2 addition (without removeCrew texts) also triggers deterministic two-pass child build.
    for key, label in (("no_time", "Silver lantern"), ("intruder_energy", "Quartz beacon")):
        suffix_only = objects()
        suffix_only["text_en"][key] = label
        suffix_v1, _ = priors._build_manifest(
            suffix_only,
            sounds=sounds,
            parent_manifest=None,
            capacity=24,
            ae=True,
            locale="en",
            source_hashes=None,
            aliases=None,
            suffix_layout=priors.LEGACY_SUFFIX_LAYOUT,
            include_remove_crew=False,
            allow_legacy_suffixes=True,
        )
        suffix_child = build_from_objects(suffix_only, sounds=sounds, capacity=24)
        assert suffix_child.parent_bundle_id == suffix_v1["bundle_id"]
        assert suffix_child.matrix_sha256 == suffix_v1["matrix_sha256"]
        assert len(suffix_child.manifest["vocab"]) == len(suffix_v1["vocab"])

    # One-shot iterables for sounds must not be exhausted across two-pass builds.
    gen_child = build_from_objects(v2_tables, sounds=(s for s in sounds), capacity=24)
    assert gen_child.bundle_id == child.bundle_id
    for label in sounds:
        assert gen_child.lookup("sound", label) == child.lookup("sound", label)

    # Invalid removeCrew text objects and malformed node effects are strictly rejected.
    for bad_text in ({"en": 1}, {"literal": "missing"}, "raw", {"list": "unknown"}):
        bad_tables = objects()
        bad_tables["events"]["events"]["left"]["effects"] = [{"kind": "removeCrew", "text": bad_text}]
        with pytest.raises(ValueError):
            build_from_objects(bad_tables, sounds=sounds, capacity=24)
    for bad_effects in (None, 123, "removeCrew", {"kind": "removeCrew", "text": {"en": "X"}}, ["not-a-dict"]):
        bad_tables = objects()
        bad_tables["events"]["events"]["left"]["effects"] = bad_effects
        with pytest.raises(ValueError, match="effects"):
            build_from_objects(bad_tables, sounds=sounds, capacity=24)


def test_suffix_only_event_text_resolution_and_rejections():
    tables = objects()
    tables["text_en"].update(
        added_quest_sector="Saffron harbor",
        no_time="Silver lantern",
        intruder_energy="Quartz beacon",
    )
    b = build_from_objects(tables)

    # All six event_text suffix tags resolve to (0, (tag,)) when the base event text is empty.
    for text, expected_tags in (
        (" \n\nMint orbit", ("quest",)),
        (" \n\nSaffron harbor", ("quest",)),
        (" \n\nSilver lantern", ("no_time",)),
        (" \n\nQuartz beacon", ("intruder_energy",)),
        (" \n\nAmber spool", ("distraction",)),
        (" \n\nCopper fern", ("unlock",)),
        (" \n \nTin thistle", ("tip",)),
        (" \n \nVelvet comet", ("tip",)),
    ):
        assert b.resolve_text("event_text", text) == (0, expected_tags), text

    # Multi-suffix chains on an empty base preserve canonical SUFFIX_LAYOUT group order regardless of input order.
    for text, expected_tags in (
        (" \n\nMint orbit \n\nCopper fern", ("quest", "unlock")),
        (" \n\nCopper fern \n\nMint orbit", ("quest", "unlock")),
        (" \n\nSilver lantern \n\nMint orbit", ("quest", "no_time")),
        (" \n\nQuartz beacon \n\nAmber spool \n \nTin thistle", ("tip", "distraction", "intruder_energy")),
        (
            " \n \nTin thistle \n\nMint orbit \n\nAmber spool \n\nCopper fern \n\nSilver lantern \n\nQuartz beacon",
            ("tip", "quest", "distraction", "unlock", "no_time", "intruder_energy"),
        ),
    ):
        assert b.resolve_text("event_text", text) == (0, expected_tags), text

    # Empty, whitespace-only, malformed, duplicate-tag, and choice_text suffix-only strings remain rejected.
    for ns, bad in (
        ("event_text", ""),
        ("event_text", " "),
        ("event_text", "  \n\nMint orbit"),
        ("event_text", "\n\nMint orbit"),
        ("event_text", " \n\nMint orbit \n\nMint orbit"),
        ("event_text", " \n\nMint orbit \n\nSaffron harbor"),
        ("event_text", " \n\nTin thistle"),
        ("event_text", " \n\nMissing suffix"),
        ("choice_text", " Violet kettle"),
        ("choice_text", ""),
    ):
        with pytest.raises(KeyError) as error:
            b.resolve_text(ns, bad)
        assert error.value.args == ((ns, bad),)


_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(
    not all((_DATA_DIR / f"{source}.json").is_file() for source in SOURCES),
    reason="extracted data/ tables not present",
)
def test_real_data_bundle_suffix_only_event_text():
    text_en = json.loads((_DATA_DIR / "text_en.json").read_text(encoding="utf-8"))
    b = build_bundle(_DATA_DIR)
    for key, sep, tag in (
        ("added_quest", " \n\n", "quest"),
        ("added_quest_sector", " \n\n", "quest"),
        ("intruder_energy", " \n\n", "intruder_energy"),
        ("no_time", " \n\n", "no_time"),
        ("distraction", " \n\n", "distraction"),
        ("first_run_tip_pc", " \n \n", "tip"),
        ("circle_ship", " \n\n", "unlock"),
    ):
        suffix = text_en[key]
        assert suffix
        assert b.resolve_text("event_text", sep + suffix) == (0, (tag,))
    for ns, bad in (
        ("event_text", ""),
        ("event_text", " "),
        ("event_text", "  \n\n" + text_en["added_quest"]),
        ("event_text", "\n\n" + text_en["added_quest"]),
        ("choice_text", " " + text_en["event_crew_full"]),
    ):
        with pytest.raises(KeyError) as error:
            b.resolve_text(ns, bad)
        assert error.value.args == ((ns, bad),)
