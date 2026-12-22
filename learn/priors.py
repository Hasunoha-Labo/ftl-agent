"""Build the numbered vocabulary and public static features from explicit extractor inputs."""

import hashlib
import json
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

import numpy as np
from ftlenv import visible

from learn import strict_json

DEFAULT_BUNDLE_DIR = Path("data/priors")


def sound_labels() -> tuple[str, ...]:
    return tuple(sorted(set(visible.SOUND_CLASSES) | set(visible.SOUND_LOOPS)))


NAMESPACES = (
    "weapon",
    "drone",
    "augment",
    "crew_race",
    "system",
    "item",
    "player_ship",
    "enemy_ship",
    "sector",
    "event_text",
    "choice_text",
    "sound",
)
SOURCES = (
    "weapons",
    "drones",
    "augments",
    "crew",
    "systems",
    "items",
    "player_ships",
    "enemy_ships",
    "sectors",
    "events",
    "text_en",
)
LEGACY_SUFFIX_LAYOUT = {
    "event_text": (("tip", " \n \n"), ("quest", " \n\n"), ("distraction", " \n\n"), ("unlock", " \n\n")),
    "choice_text": (("crew_full", " "),),
}
SUFFIX_LAYOUT = {
    "event_text": (
        *LEGACY_SUFFIX_LAYOUT["event_text"],
        ("no_time", " \n\n"),
        ("intruder_energy", " \n\n"),
    ),
    "choice_text": LEGACY_SUFFIX_LAYOUT["choice_text"],
}
EFFECTS = (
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
)
ENUMS = {
    ("weapon", "boost.type"): ("cooldown", "damage"),
    ("weapon", "type"): ("LASER", "MISSILES", "BEAM", "BOMB", "BURST"),
    ("drone", "type"): ("BATTLE", "BOARDER", "COMBAT", "DEFENSE", "HACKING", "REPAIR", "SHIELD", "SHIP_REPAIR"),
    ("drone", "target"): ("DRONES", "LASERS"),
    ("sector", "category"): ("civilian", "hostile", "nebula"),
}
GROUPS = {
    "common": ("cost rarity bp", NAMESPACES[:6]),
    "weapon": (
        "damage shots sp fireChance breachChance stunChance stun ion sysDamage persDamage hullBust lockdown "
        "cooldown power missiles speed length radius chargeLevels boost.amount boost.count",
        ("weapon",),
    ),
    "drone": ("power cooldown dodge speed", ("drone",)),
    "augment": ("stackable value", ("augment",)),
    "system": ("startPower maxPower " + " ".join(f"upgrade_cost_to_level.{i}" for i in range(2, 9)), ("system",)),
    "ship": ("hull reactor_power weapon_slots drone_slots", ("player_ship", "enemy_ship")),
    "sector": ("min_sector unique ae_only", ("sector",)),
    "choice": (" ".join(f"{k}.{bound}" for k in EFFECTS for bound in ("p_min", "p_max")), ("choice_text",)),
}
BOOLS = {"stackable", "unique", "ae_only"}


# Units are the extractor's native scales. Some fields are parameters whose interpretation
# depends on the particular augment, drone, or weapon boost.
UNITS = {
    "cost": "scrap",
    "rarity": "rarity rating",
    "bp": "blueprint points",
    "damage": "damage points",
    "shots": "projectiles",
    "sp": "shield layers",
    "fireChance": "tenths",
    "breachChance": "tenths",
    "stunChance": "tenths",
    "stun": "seconds",
    "ion": "ion damage points",
    "sysDamage": "system damage points",
    "persDamage": "personnel damage units",
    "hullBust": "flag",
    "lockdown": "flag",
    "cooldown": "seconds",
    "power": "power bars",
    "missiles": "missiles",
    "speed": "blueprint speed units",
    "length": "pixels",
    "radius": "pixels",
    "chargeLevels": "charges",
    "boost.amount": "boost-type units",
    "boost.count": "boosts",
    "dodge": "blueprint dodge units",
    "value": "augment-specific units",
    "startPower": "system levels",
    "maxPower": "system levels",
    "hull": "hull points",
    "reactor_power": "power bars",
    "weapon_slots": "slots",
    "drone_slots": "slots",
    "min_sector": "sector number",
}


def _columns():
    columns = []
    for group, (names, namespaces) in GROUPS.items():
        fields = names.split()
        for (owner, field), members in ENUMS.items():
            if group == owner:
                fields.extend(f"{field}_is_{member}" for member in members)
        for field in fields:
            if group == "choice":
                unit = "probability"
            elif "_is_" in field or field in BOOLS:
                unit = "indicator"
            elif field.startswith("upgrade_cost_to_level."):
                unit = "scrap"
            else:
                unit = UNITS[field]
            columns.append({"group": group, "name": f"{group}.{field}", "unit": unit, "namespaces": list(namespaces)})
    return columns


COLUMNS = _columns()
WIDTH = 3 * len(COLUMNS)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _bundle_id(manifest):
    body = _json({k: v for k, v in manifest.items() if k != "bundle_id"})
    return _sha(b"ftl.static-priors.v1\0" + len(body).to_bytes(8, "big") + body)


def _valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _index(vocab):
    names = {}
    for number, entry in enumerate(vocab, 1):
        if type(entry["id"]) is not int or entry["id"] != number or type(entry["active"]) is not bool:
            raise ValueError("invalid vocabulary numbering or status")
        ns = entry["namespace"]
        if ns not in NAMESPACES or not isinstance(entry["aliases"], list):
            raise ValueError("invalid vocabulary namespace or aliases")
        for key in (entry["key"], *entry["aliases"]):
            if not isinstance(key, str) or not key or (ns, key) in names:
                raise ValueError("invalid or conflicting vocabulary key or alias")
            names[ns, key] = number if entry["active"] else None
    return names


def _verify_suffixes(suffixes, *, allow_legacy=False):
    if not isinstance(suffixes, dict) or suffixes.keys() != SUFFIX_LAYOUT.keys():
        raise ValueError("invalid suffix namespaces")
    allowed = (SUFFIX_LAYOUT, LEGACY_SUFFIX_LAYOUT) if allow_legacy else (SUFFIX_LAYOUT,)
    matched = next(
        (
            candidate
            for candidate in allowed
            if all(
                isinstance(suffixes[ns], list) and len(suffixes[ns]) == len(specs) for ns, specs in candidate.items()
            )
        ),
        None,
    )
    if matched is None:
        raise ValueError("invalid suffix groups")
    for ns, layout in matched.items():
        for spec, (tag, sep) in zip(suffixes[ns], layout, strict=True):
            if (
                not isinstance(spec, dict)
                or set(spec) != {"tag", "sep", "texts"}
                or (spec["tag"], spec["sep"]) != (tag, sep)
            ):
                raise ValueError("invalid suffix specification")
            texts = spec["texts"]
            if (
                not isinstance(texts, list)
                or not all(isinstance(t, str) and t for t in texts)
                or texts != sorted(set(texts))
            ):
                raise ValueError("invalid suffix texts")


def _verify_manifest(m, *, allow_legacy_suffixes=False):
    if m["bundle_id"] != _bundle_id(m):
        raise ValueError("bundle ID differs from manifest")
    if (m["version"], m["builder_version"], m["width"], m["dtype"], m["columns"]) != (1, 1, WIDTH, "<f4", COLUMNS):
        raise ValueError("unsupported manifest layout")
    if m["locale"] != "en" or type(m["ae"]) is not bool:
        raise ValueError("unsupported locale or AE setting")
    if type(m["capacity"]) is not int or len(m["vocab"]) >= m["capacity"]:
        raise ValueError("vocabulary exceeds capacity")
    hashes = m["source_hashes"]
    if set(hashes) != {s + ".json" for s in SOURCES} or not all(_valid_hash(v) for v in hashes.values()):
        raise ValueError("invalid source hashes")
    if not _valid_hash(m["matrix_sha256"]) or (
        m["parent_bundle_id"] is not None and not _valid_hash(m["parent_bundle_id"])
    ):
        raise ValueError("invalid manifest hash")
    _verify_suffixes(m.get("suffixes"), allow_legacy=allow_legacy_suffixes)
    _index(m["vocab"])


@dataclass(frozen=True, eq=False)
class FrozenBundle:
    manifest_bytes: bytes
    matrix: np.ndarray

    @property
    def manifest(self):
        return strict_json.loads(self.manifest_bytes)

    @cached_property
    def bundle_id(self):
        return self.manifest["bundle_id"]

    @cached_property
    def parent_bundle_id(self):
        return self.manifest["parent_bundle_id"]

    @cached_property
    def matrix_sha256(self):
        return self.manifest["matrix_sha256"]

    @property
    def capacity(self):
        return self.matrix.shape[0]

    @property
    def width(self):
        return self.matrix.shape[1]

    @cached_property
    def _names(self):
        return MappingProxyType(_index(self.manifest["vocab"]))

    def lookup(self, namespace, key):
        number = self._names.get((namespace, key))
        if number is None:
            raise KeyError((namespace, key))
        return number

    @cached_property
    def _suffixes(self):
        return MappingProxyType(
            {
                ns: tuple(
                    (spec["tag"], tuple(spec["sep"] + t for t in sorted(spec["texts"], key=len, reverse=True)))
                    for spec in specs
                )
                for ns, specs in self.manifest["suffixes"].items()
            }
        )

    def resolve_text(self, namespace: str, text: str) -> tuple[int, tuple[str, ...]]:
        if namespace not in SUFFIX_LAYOUT or not isinstance(text, str):
            raise ValueError("expected a display-text namespace and string")
        try:
            return self.lookup(namespace, text), ()
        except KeyError:
            pass
        remaining = text
        matched = set()
        groups = self._suffixes[namespace]
        while True:
            for tag, endings in groups:
                if tag not in matched and (ending := next((s for s in endings if remaining.endswith(s)), None)):
                    remaining = remaining.removesuffix(ending)
                    matched.add(tag)
                    break
            else:
                break
        if namespace == "event_text" and remaining == "" and matched:
            return 0, tuple(tag for tag, _ in groups if tag in matched)
        try:
            row = self.lookup(namespace, remaining)
        except KeyError as error:
            if namespace == "event_text" and remaining.startswith(" ") and not remaining.startswith("  "):
                try:
                    row = self.lookup(namespace, remaining.removeprefix(" "))
                except KeyError as inner:
                    raise KeyError((namespace, text)) from inner
            else:
                raise KeyError((namespace, text)) from error
        return row, tuple(tag for tag, _ in groups if tag in matched)

    def verify(self):
        m = self.manifest
        _verify_manifest(m)
        if self.manifest_bytes != _json(m):
            raise ValueError("noncanonical manifest bytes")
        a = self.matrix
        if (
            a.shape != (m["capacity"], WIDTH)
            or a.dtype != np.dtype("<f4")
            or not a.flags.c_contiguous
            or a.flags.writeable
        ):
            raise ValueError("invalid static matrix layout")
        if not np.isfinite(a).all() or np.any((a == 0) & np.signbit(a)):
            raise ValueError("noncanonical static matrix number")
        unused = np.ones(self.capacity, dtype=bool)
        for entry in m["vocab"]:
            unused[entry["id"]] = not entry["active"]
        if a[unused].any() or _sha(a) != m["matrix_sha256"]:
            raise ValueError("invalid static matrix contents")


def _display(text, lists, visiting=()):
    if text is None:
        return set()
    if not isinstance(text, dict):
        raise ValueError("invalid text object")
    if set(text) == {"list"}:
        key = text["list"]
        if key is None:
            return set()
        if not isinstance(key, str) or key not in lists or key in visiting:
            raise ValueError("unresolved or cyclic text list")
        entries = lists[key]["entries"]
        if not isinstance(entries, list):
            raise ValueError("invalid text list entries")
        return set().union(*(_display(e, lists, (*visiting, key)) for e in entries))
    if set(text) not in ({"en"}, {"en", "id"}, {"en", "literal"}) or any(
        v is not None and not isinstance(v, str) for v in text.values()
    ):
        raise ValueError("invalid text object")
    return {text["en"]} if text["en"] else set()


def _text_labels(tables):
    labels = tables["text_en"]
    if not isinstance(labels, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items()):
        raise ValueError("invalid text_en table")
    return labels


def _suffixes(tables, *, layout=SUFFIX_LAYOUT):
    labels = _text_labels(tables)
    keys = {
        "tip": ("first_run_tip_pc", "first_run_tip_ipad"),
        "quest": ("added_quest", "added_quest_sector"),
        "distraction": ("distraction",),
        "unlock": ("circle_ship", *(k for k in labels if k.startswith("unlock_ship_"))),
        "no_time": ("no_time",),
        "intruder_energy": ("intruder_energy",),
        "crew_full": ("event_crew_full",),
    }
    texts = {tag: {labels[k] for k in names if labels.get(k)} for tag, names in keys.items()}
    lists = tables["events"]["text_lists"]
    for key in ("TIPS_LIST", "TIPS_LIST_PC", "TIPS_LIST_IPAD"):
        if key in lists:
            texts["tip"].update(_display({"list": key}, lists))
    return {
        ns: [{"tag": tag, "sep": sep, "texts": sorted(texts[tag])} for tag, sep in specs]
        for ns, specs in layout.items()
    }


def _probabilities(outcomes):
    if outcomes is None:
        return None
    total = Fraction()
    by_kind = dict.fromkeys(EFFECTS, Fraction())
    for alt in outcomes:
        raw = alt["p_fraction"]
        if not isinstance(raw, str):
            raise ValueError("invalid probability fraction")
        try:
            p = Fraction(raw)
        except ZeroDivisionError as error:
            raise ValueError("invalid probability denominator") from error
        if p < 0:
            raise ValueError("negative probability")
        total += p
        kinds = {e["kind"] for e in alt["effects"] if not e.get("ignored_by_game")} - {"img"}
        for kind in kinds:
            if kind not in by_kind:
                raise ValueError(f"unknown effect {kind}")
            by_kind[kind] += p
    if total != 1:
        raise ValueError("probabilities must sum to one")
    return by_kind


def _records(tables, ae, *, include_remove_crew=True):
    rows = {ns: tables[source] for ns, source in zip(NAMESPACES[:8], SOURCES[:8], strict=True)}
    rows["sector"] = tables["sectors"]["sectors"]
    events = tables["events"]
    lists = events["text_lists"]
    bodies = {}
    choices = defaultdict(list)
    for key in lists:
        _display({"list": key}, lists)
    for node in events["events"].values():
        bodies.update({key: {} for key in _display(node["text"], lists)})
        if include_remove_crew and "effects" in node:
            effects = node["effects"]
            if not isinstance(effects, list) or not all(isinstance(eff, dict) for eff in effects):
                raise ValueError("invalid event effects")
            for eff in effects:
                if eff.get("kind") == "removeCrew":
                    bodies.update({key: {} for key in _display(eff.get("text"), lists)})
        for choice in node["choices"]:
            outcomes = choice.get("outcomes_ae") if ae else None
            distribution = _probabilities(choice["outcomes"] if outcomes is None else outcomes)
            for text in _display(choice["text"], lists):
                choices[text].append(distribution)
    rows["event_text"] = bodies
    rows["choice_text"] = {}
    for text, alternatives in choices.items():
        bounds = {}
        if None not in alternatives:
            for kind in EFFECTS:
                values = [dist[kind] for dist in alternatives]
                bounds[kind] = {"p_min": float(min(values)), "p_max": float(max(values))}
        rows["choice_text"][text] = bounds
    return rows


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("expected numeric blueprint field")
    if type(value) is int and abs(value) > int(np.finfo(np.float32).max):
        raise ValueError("integer exceeds float32 range")
    with np.errstate(over="ignore"):
        encoded = np.float32(value)
    if not np.isfinite(encoded) or (type(value) is int and int(encoded) != value):
        raise ValueError("blueprint value cannot be represented in float32")
    return encoded if encoded else 0.0


def _triplet(group, field, record):
    path, _, member = field.partition("_is_")
    if (
        path.startswith("upgrade_cost_to_level.")
        and record.get("maxPower") is not None
        and int(path.split(".")[1]) > record["maxPower"]
    ):
        return (0, 0, 0)
    value = record
    for part in path.split("."):
        value = value.get(part)
        if value is None:
            return (0, 0, 1)
    if member:
        if value not in ENUMS[group, path]:
            raise ValueError(f"invalid {group}.{path} enum")
        value = int(value == member)
    elif field in BOOLS:
        if type(value) is not bool:
            raise ValueError("expected boolean blueprint field")
        value = int(value)
    elif field in {"hullBust", "lockdown"}:
        if type(value) is not int or value not in (0, 1):
            raise ValueError("expected integer blueprint flag")
    elif group == "augment" and field == "value" and value == "1.f":
        value = 1
    return (_number(value), 1, 1)


def _has_v2_additions(tables, ae):
    labels = _text_labels(tables)
    v1_texts = _records(tables, ae, include_remove_crew=False)["event_text"]
    v2_texts = _records(tables, ae, include_remove_crew=True)["event_text"]
    return any(labels.get(k) for k in ("no_time", "intruder_energy")) or (v2_texts.keys() > v1_texts.keys())


def _build_manifest(
    tables,
    *,
    sounds,
    parent_manifest,
    capacity,
    ae,
    locale,
    source_hashes,
    aliases,
    suffix_layout,
    include_remove_crew,
    allow_legacy_suffixes=False,
):
    vocab = []
    parent_id = None
    if parent_manifest is not None:
        _verify_manifest(parent_manifest, allow_legacy_suffixes=True)
        parent_id = parent_manifest["bundle_id"]
        vocab = deepcopy(parent_manifest["vocab"])
    suffixes = _suffixes(tables, layout=suffix_layout)
    records = _records(tables, ae, include_remove_crew=include_remove_crew)
    records["sound"] = {}
    if isinstance(sounds, (str, bytes)):
        raise ValueError("expected sound labels")
    for label in sounds:
        if not isinstance(label, str) or not label or label in records["sound"]:
            raise ValueError("invalid or duplicate sound label")
        records["sound"][label] = {}
    existing = {(e["namespace"], e["key"]) for e in vocab}
    for ns in NAMESPACES:
        for key in sorted(records[ns], key=str.encode):
            if (ns, key) not in existing:
                vocab.append({"id": len(vocab) + 1, "namespace": ns, "key": key, "aliases": [], "active": True})
    if len(vocab) >= capacity:
        raise ValueError("vocabulary exceeds capacity")
    matrix = np.zeros((capacity, WIDTH), dtype="<f4")
    pending = dict(aliases or {})
    for entry in vocab:
        ns, key = entry["namespace"], entry["key"]
        entry["active"] = key in records[ns]
        extra = pending.pop((ns, key), [])
        if not isinstance(extra, list) or len(set(extra)) != len(extra):
            raise ValueError("invalid aliases")
        entry["aliases"] = sorted(set(entry["aliases"]).union(extra))
        if entry["active"]:
            record = records[ns][key]
            for i, col in enumerate(COLUMNS):
                if ns in col["namespaces"]:
                    group, field = col["name"].split(".", 1)
                    matrix[entry["id"], 3 * i : 3 * i + 3] = _triplet(group, field, record)
    if pending:
        raise ValueError("aliases for unknown key")
    if source_hashes is None:
        source_hashes = {s + ".json": _sha(_json(tables[s])) for s in SOURCES}
    manifest = {
        "version": 1,
        "builder_version": 1,
        "ae": ae,
        "locale": locale,
        "capacity": capacity,
        "width": WIDTH,
        "dtype": "<f4",
        "matrix_sha256": _sha(matrix),
        "source_hashes": source_hashes,
        "parent_bundle_id": parent_id,
        "columns": COLUMNS,
        "vocab": vocab,
        "suffixes": suffixes,
    }
    manifest["bundle_id"] = _bundle_id(manifest)
    _verify_manifest(manifest, allow_legacy_suffixes=allow_legacy_suffixes)
    return manifest, matrix


def build_from_objects(
    tables, *, sounds=(), parent_manifest=None, capacity=4096, ae=True, locale="en", source_hashes=None, aliases=None
):
    """Tables are keyed by filename stem. Aliases map (namespace, canonical key) to a list of other spellings."""
    if type(capacity) is not int or capacity < 1 or type(ae) is not bool or locale != "en":
        raise ValueError("invalid build settings")
    if isinstance(sounds, (str, bytes)):
        raise ValueError("expected sound labels")
    try:
        sounds = tuple(sounds)
    except TypeError as error:
        raise ValueError("expected sound labels") from error
    if parent_manifest is None and _has_v2_additions(tables, ae):
        parent_manifest, _ = _build_manifest(
            tables,
            sounds=sounds,
            parent_manifest=None,
            capacity=capacity,
            ae=ae,
            locale=locale,
            source_hashes=source_hashes,
            aliases=None,
            suffix_layout=LEGACY_SUFFIX_LAYOUT,
            include_remove_crew=False,
            allow_legacy_suffixes=True,
        )
        source_hashes = parent_manifest["source_hashes"]
    manifest, matrix = _build_manifest(
        tables,
        sounds=sounds,
        parent_manifest=parent_manifest,
        capacity=capacity,
        ae=ae,
        locale=locale,
        source_hashes=source_hashes,
        aliases=aliases,
        suffix_layout=SUFFIX_LAYOUT,
        include_remove_crew=True,
        allow_legacy_suffixes=False,
    )
    return _frozen(_json(manifest), matrix.tobytes())


def _frozen(raw, data):
    bundle = FrozenBundle(raw, np.frombuffer(data, dtype="<f4").reshape(-1, WIDTH))
    bundle.verify()
    return bundle


def build_bundle(
    extracted_dir, *, sounds=None, parent_manifest=None, capacity=4096, ae=True, locale="en", aliases=None
):
    tables, hashes = {}, {}
    for source in SOURCES:
        name = source + ".json"
        raw = (Path(extracted_dir) / name).read_bytes()
        tables[source], hashes[name] = strict_json.loads(raw), _sha(raw)
    return build_from_objects(
        tables,
        sounds=sound_labels() if sounds is None else sounds,
        parent_manifest=parent_manifest,
        capacity=capacity,
        ae=ae,
        locale=locale,
        source_hashes=hashes,
        aliases=aliases,
    )


def save_bundle(bundle, directory):
    bundle.verify()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "matrix.f32").write_bytes(bundle.matrix.tobytes())
    (directory / "manifest.json").write_bytes(bundle.manifest_bytes)


def load_bundle(directory):
    directory = Path(directory)
    return _frozen((directory / "manifest.json").read_bytes(), (directory / "matrix.f32").read_bytes())
