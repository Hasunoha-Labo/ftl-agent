import gzip
import json

import pytest
from ftlenv import events, kinds
from ftlenv.env import FAST

from learn import launcher
from scripts import runs

FLAGS = {"question": "Improved?", "decides": "wins", "direction": "higher", "stop": "one pair"}


def record(path, rows):
    with gzip.open(path, "wt") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)


def test_seed_lists():
    assert launcher.parse_seeds("10003,10001-10003,10007") == [10001, 10002, 10003, 10007]
    assert launcher.format_seeds([10007, 10001, 10003, 10002]) == "10001-10003,10007"
    for text in ("", "1,", "1-", "3-2", "a", "1-2-3", "-4"):
        with pytest.raises(ValueError):
            launcher.parse_seeds(text)


@pytest.mark.parametrize(
    ("seed", "kind"), [(1, "looking"), (10001, "scoring"), (100001, "confirmation"), (1000001, "milestone")]
)
def test_launch_kinds(seed, kind):
    assert launcher.validate_launch("run", [seed - 1], salt=1, git="abc", **FLAGS)["kind"] == kind
    for flags in ({"question": "half"}, FLAGS | {"direction": "up"}, FLAGS | {"training": "x"}):
        with pytest.raises(ValueError):
            launcher.validate_launch("run", [seed], git="abc", **flags)


def test_launch_refusals():
    assert launcher.validate_launch("look", [1]) is None
    assert launcher.validate_launch("train", [10000001], training="one", git="abc") == {
        "training": "one",
        "block": None,
        "kind": "learning",
    }
    for numbers, flags in (
        ([], {}),
        ([True], {}),
        ([1001], {}),
        ([1, 10001], FLAGS),
        ([101000, 101001], FLAGS),
        ([10000001], FLAGS | {"training": "one"}),
        ([10000001], {}),
        ([10001], {}),
    ):
        with pytest.raises(ValueError):
            launcher.validate_launch("run", numbers, git="abc", **flags)
    for git in ("unknown", "a-dirty", " "):
        with pytest.raises(ValueError):
            launcher.validate_launch("run", [10001], git=git, **FLAGS)
    for name in (" ", ".a", "a/b"):
        with pytest.raises(ValueError):
            launcher.validate_launch(name, [1])


def test_block_claim(tmp_path):
    stated = launcher.validate_launch("run", [100001], git="abc", **FLAGS)
    launcher.claim_run(tmp_path, "run", [100001], bot="bot", git="abc", stated=stated)
    assert launcher.validate_launch("other", [100002], runs_dir=tmp_path, git="abc", **FLAGS) == stated
    with pytest.raises(ValueError, match="another claim"):
        launcher.validate_launch("other", [100002], runs_dir=tmp_path, git="abc", **(FLAGS | {"stop": "two"}))


def test_resume(tmp_path):
    opts = {"bot": "p", "code": "ab", "machine": {"name": "box", "cpu": "cpu"}}
    run, first = launcher.claim_run(tmp_path, "one", [1], **opts)
    _, second = launcher.claim_run(tmp_path, "one", [2], **opts)
    assert second["starts"][:-1] == first["starts"]
    assert second["starts"][-1]["seeds"] == "2"
    stated = launcher.validate_launch("one", [1], **FLAGS)
    for extra in ({"stated": stated}, {"difficulty": 1}, {"machine": None}, {"code": "cd"}):
        with pytest.raises(ValueError):
            launcher.claim_run(tmp_path, "one", [3], **(opts | extra))
    assert json.loads((run / "manifest.json").read_text()) == second
    with pytest.raises(ValueError):
        launcher.claim_run(tmp_path, "bad", [10001], bot="p")
    assert not (tmp_path / "bad").exists()
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / "1.jsonl.gz").touch()
    with pytest.raises(ValueError):
        launcher.claim_run(tmp_path, "stray", [1], **opts)


def test_runs(tmp_path):
    seed = 10001
    stated = launcher.validate_launch("mixed", [seed], git="abc", **FLAGS)
    run, _ = launcher.claim_run(tmp_path, "mixed", [seed], stated=stated, git="abc", bot="p")
    path = run / f"{seed}.jsonl.gz"
    mark = {"kind": "mixed", "mix": "00abcdef", "parent": "runs/p", "at": 3, "index": 0, "seed": seed, "salt": 0}
    fixture = {"branch": mark}
    head = {"record": {"format": events.FORMAT}, "fixture": fixture}
    decision = {"n": 3, "raw": {"difficulty": 2, "advanced_edition": True}}
    summary = {"seed": seed, "outcome": "destroyed", "fixture": fixture}
    for ending in ([], [{"summary": {"seed": seed}}]):
        record(path, [head, decision, *ending])
        with pytest.raises(ValueError):
            launcher.append_summary(run, path)
    assert not kinds.summary_file(run).exists()
    record(path, [head, decision, {"summary": summary}])
    digest = launcher.manifest_digest(run)
    assert launcher.append_summary(run, path, expected_manifest_sha256=digest) == summary
    before_bytes = kinds.summary_file(run).read_bytes()
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.append_summary(run, path, expected_manifest_sha256=digest)
    assert kinds.summary_file(run).read_bytes() == before_bytes
    collected = runs.collect([tmp_path])
    (found,) = collected
    desc = runs.describe(found)
    assert not found["disagree"] and not any("REFUSED" in line for line in desc)
    assert "  MIXED BRANCHES of runs/p, index 0, at seed:decision 10001:3" in desc
    assert "  stated at launch: 'Improved?'; decided by 'wins', higher is better; 'one pair'; scoring seeds" in desc
    assert runs.seed_table(collected) == [
        "== Numbers runs started from, by numbering and conditions",
        "that are MIXED BRANCHES, vanilla-2, Hard, AE on: 10001  (1 runs)",
        "== On the current numbering (vanilla-2), by kind",
        "looking 1-1000: none used",
        "scoring 10001-12000: that are mixed branches 10001",
        "confirmation 100001-200000: none used",
        "milestone 1000001-1010000: none used",
        "learning 10000001-1000000000: none used",
    ]
    manifest_path = run / "manifest.json"
    tampered = json.loads(manifest_path.read_text())
    tampered["stated"]["question"] = "Edited after launch?"
    manifest_path.write_text(json.dumps(tampered, indent=1))
    with pytest.raises(ValueError, match="modified after launch"):
        launcher.append_summary(run, path, expected_manifest_sha256=digest)


def _parent_rows(seed, *, raw_extra=None, bot="one-request-event", asking=None, fight_number=2, salt=0):
    rng = f"{((seed + salt) * 0x9E3779B97F4A7C15 + 2) % (1 << 64):016x}"
    head = {"record": {"format": events.FORMAT}}
    raw = {
        "seed": seed,
        "rng": rng,
        "difficulty": 2,
        "advanced_edition": True,
        "sim_time": 10.0,
        "enemy": {"hostile": True, "destroyed": False},
        "player": {"hull": 2, "destroyed": False},
        "windows": [],
    }
    if raw_extra:
        raw |= raw_extra
    row = {
        "n": 0,
        "raw": raw,
        "seen": "0" * 64,
        "actions": [{"type": "advance_short"}],
        "results": [{"ok": True}],
        "frames": 0,
        "step": None,
    }
    if asking is not None:
        row["asking"] = asking
    fight = {"fight": {"fight": fight_number, "start": {"decision": 0}}}
    end = {
        "summary": {
            "outcome": "defeat",
            "seed": seed,
            "mode": FAST,
            "bot": bot,
            "cheat": False,
            "game_seconds": 10.0,
            "record_format": events.FORMAT,
            "decisions": 1,
            **({"loop": "one request at a time"} if bot == "one-request-event" else {}),
        }
    }
    return [head, row, fight, end]


def _write_parent_manifest(folder, seed, *, bot="one-request-event", code="abc", limits=None):
    default_limits = {"max_decisions": 200_000, "stall_limit": 200, "pause_requests": 100, "beacon_minutes": 15.0}
    conditions = {
        "backend": "vanilla",
        "mode": "fast",
        "salt": 0,
        "cheat": False,
        "max_game_hours": 3.0,
        "bot": bot,
        "difficulty": 2,
        "advanced": True,
        **({"limits": default_limits if limits is None else limits} if bot == "one-request-event" else {}),
    }
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "name": folder.name,
                "conditions": conditions,
                "starts": [{"code": code, "seeds": f"{seed}-{seed}", "git": "abc", "started": "t"}],
            }
        )
    )


def test_saved_starts(tmp_path):
    replay = launcher._load_replay()
    parent = tmp_path / "parent"
    parent.mkdir()
    path = parent / "1.jsonl.gz"
    _write_parent_manifest(parent, 1)
    record(path, _parent_rows(1))
    assert launcher.find_fight_starts(parent, [1], fight_number=2) == {1: 0}
    with pytest.raises(ValueError):
        launcher.find_fight_starts(parent, [1])
    branch_dir, manifest = launcher.claim_run(
        tmp_path, "branch", [1], bot="policy", code="abc", parent_dir=parent, fight_starts={1: 0}
    )
    assert manifest["conditions"]["parent"]["kind"] == "branch"
    assert manifest["conditions"]["parent"]["marks"]["1"]["at"] == 0
    assert manifest["conditions"]["parent"]["marks"]["1"]["kind"] == "mixed"
    with pytest.raises(replay.Refused, match="no runs of play"):
        replay.launched(branch_dir)
    (spec,) = launcher.make_branch_specs(branch_dir)
    assert spec.branch.at == 0 and spec.branch.mix is True and len(spec.branch.expected_parent_whole) == 64
    assert spec.record_path == str(tmp_path / "branch/1.jsonl.gz")
    with pytest.raises(replay.Refused, match="parent condition differs"):
        launcher.claim_run(
            tmp_path,
            "bad-limit",
            [1],
            bot="policy",
            code="abc",
            limits={"max_decisions": 10},
            parent_dir=parent,
            fight_starts={1: 0},
        )
    assert not (tmp_path / "bad-limit").exists()
    with pytest.raises(ValueError, match="no branch mark"):
        launcher.make_branch_specs(branch_dir, seeds_list=[2])
    with pytest.raises(ValueError, match="missing manifest"):
        launcher.make_branch_specs(tmp_path / "no-such-run")
    record(path, _parent_rows(1, asking={"aim": [0, 1]}))
    with pytest.raises(ValueError):
        launcher.find_fight_starts(parent, [1], fight_number=2)
    assert launcher.find_fight_starts(parent, [1], fight_number=2, require_no_standing_pick=False) == {1: 0}
    for changed in ({"enemy": None}, {"player": {"hull": 0, "destroyed": False}}, {"gameover": True}):
        record(path, _parent_rows(1, raw_extra=changed))
        with pytest.raises(ValueError):
            launcher.find_fight_starts(parent, [1], fight_number=2)


def test_refuse_before_write_and_hidden_and_duplicate_guards(tmp_path):
    replay = launcher._load_replay()

    # L7: expose_hidden=True is refused on scoring, confirmation and milestone at launch.
    for seed in (10001, 100001, 1000001):
        with pytest.raises(ValueError, match="expose_hidden"):
            launcher.validate_launch("hid", [seed], git="abc", expose_hidden=True, **FLAGS)
        stated = launcher.validate_launch("hid", [seed], git="abc", **FLAGS)
        with pytest.raises(ValueError, match="expose_hidden"):
            launcher.claim_run(tmp_path, "hid", [seed], bot="p", git="abc", stated=stated, expose_hidden=True)
        assert not (tmp_path / "hid").exists()
    # Allowed on looking and learning.
    assert launcher.validate_launch("look", [1], expose_hidden=True) is None
    learn_stated = launcher.validate_launch("learn", [10000001], training="t", git="abc", expose_hidden=True)
    assert learn_stated["kind"] == "learning"

    # M16: claim_run refuses a stated dict that disagrees with validate_launch (e.g. extra key or wrong kind).
    good_stated = launcher.validate_launch("badstated", [10001], git="abc", **FLAGS)
    for bad in (good_stated | {"extra": 1}, good_stated | {"kind": "looking"}):
        with pytest.raises(ValueError, match="does not match"):
            launcher.claim_run(tmp_path, "badstated", [10001], bot="p", git="abc", stated=bad)
        assert not (tmp_path / "badstated").exists()

    # L1 + M11: present-loop parent is refused before any folder or manifest is written.
    present = tmp_path / "present"
    present.mkdir()
    _write_parent_manifest(present, 100001, bot="simple-v1", code="code1")
    record(present / "100001.jsonl.gz", _parent_rows(100001, bot="simple-v1", fight_number=1))
    with pytest.raises(ValueError, match="one-request"):
        launcher.find_fight_starts(present, [100001])
    conf_stated = launcher.validate_launch("conf-bad", [100001], git="abc", **FLAGS)
    with pytest.raises(replay.Refused, match="one-request"):
        launcher.claim_run(
            tmp_path,
            "conf-bad",
            [100001],
            bot="p",
            git="abc",
            code="code1",
            stated=conf_stated,
            parent_dir=present,
            fight_starts={100001: 0},
        )
    assert not (tmp_path / "conf-bad").exists()

    # Valid parent, refused launches leave no folder and do not claim the confirmation block.
    parent = tmp_path / "valid-parent"
    parent.mkdir()
    _write_parent_manifest(parent, 100001, code="code1")
    record(parent / "100001.jsonl.gz", _parent_rows(100001, fight_number=1))
    for label, overrides in (
        ("wrong-diff", {"difficulty": 0, "advanced": False, "max_game_hours": 1.0}),
        ("wrong-limit", {"limits": {"max_decisions": 10}}),
        ("wrong-code", {"code": "other"}),
        ("wrong-digest", {"expected_parent_wholes": {100001: "0" * 64}}),
    ):
        with pytest.raises(replay.Refused):
            launcher.claim_run(
                tmp_path,
                label,
                [100001],
                bot="p",
                git="abc",
                stated=conf_stated,
                parent_dir=parent,
                fight_starts={100001: 0},
                **({"code": "code1"} | overrides),
            )
        assert not (tmp_path / label).exists()
    # Explicit fresh-start prelude options are refused on a branch claim.
    with pytest.raises(ValueError, match="fresh starts only"):
        launcher.claim_run(
            tmp_path,
            "branch-prelude",
            [100001],
            bot="p",
            git="abc",
            code="code1",
            stated=conf_stated,
            prelude_bot=None,
            parent_dir=parent,
            fight_starts={100001: 0},
        )
    assert not (tmp_path / "branch-prelude").exists()
    # Because none of the refused launches claimed the block, another claim on the block still succeeds.
    other_stated = launcher.validate_launch(
        "other-claim", [100001], git="abc", runs_dir=tmp_path, **(FLAGS | {"stop": "two"})
    )
    folder, manifest = launcher.claim_run(
        tmp_path,
        "other-claim",
        [100001],
        bot="p",
        git="abc",
        code="code1",
        stated=other_stated,
        parent_dir=parent,
        fight_starts={100001: 0},
        mix=False,
        branch_index=2,
    )
    assert (folder / "manifest.json").is_file() and manifest["conditions"]["bot"] == "p"
    mark = manifest["conditions"]["parent"]["marks"]["100001"]
    assert (mark["at"], mark["index"], mark["kind"]) == (0, 2, "once")
    # make_branch_specs builds specs solely from the manifest's marks (mix=False, index=2).
    (spec,) = launcher.make_branch_specs(folder)
    assert (spec.branch.at, spec.branch.index, spec.branch.mix, spec.branch.expected_parent_whole) == (
        0,
        2,
        False,
        mark["whole"],
    )
    # A fresh-start manifest without marks refuses make_branch_specs.
    fresh_stated = launcher.validate_launch("fresh-only", [10001], git="abc", **FLAGS)
    fresh, _ = launcher.claim_run(tmp_path, "fresh-only", [10001], bot="p", git="abc", stated=fresh_stated)
    with pytest.raises(ValueError, match="no branch marks"):
        launcher.make_branch_specs(fresh)
    # Tampering manifest expose_hidden=True on confirmation is refused by make_branch_specs.
    manifest_file = folder / "manifest.json"
    before_manifest = manifest_file.read_bytes()
    tampered = json.loads(before_manifest)
    tampered["conditions"]["expose_hidden"] = True
    manifest_file.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="expose_hidden"):
        launcher.make_branch_specs(folder)
    manifest_file.write_bytes(before_manifest)
    # Resuming a branch run merges new seed marks; changing an existing mark or switching to fresh fails.
    _write_parent_manifest(parent, 100001, code="code1")
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    parent_manifest["starts"][0]["seeds"] = "100001-100002"
    (parent / "manifest.json").write_text(json.dumps(parent_manifest))
    record(parent / "100002.jsonl.gz", _parent_rows(100002, fight_number=1))
    with pytest.raises(ValueError, match="conditions or stated criterion changed"):
        launcher.claim_run(tmp_path, "other-claim", [100002], bot="p", git="abc", code="code1", stated=other_stated)
    with pytest.raises(ValueError, match="branch mark changed"):
        launcher.claim_run(
            tmp_path,
            "other-claim",
            [100001],
            bot="p",
            git="abc",
            code="code1",
            stated=other_stated,
            parent_dir=parent,
            fight_starts={100001: 0},
            mix=True,
            branch_index=2,
        )
    _, merged = launcher.claim_run(
        tmp_path,
        "other-claim",
        [100002],
        bot="p",
        git="abc",
        code="code1",
        stated=other_stated,
        parent_dir=parent,
        fight_starts={100002: 0},
        mix=False,
        branch_index=2,
    )
    assert set(merged["conditions"]["parent"]["marks"]) == {"100001", "100002"}
    assert [s.seed for s in launcher.make_branch_specs(folder)] == [100001, 100002]
    # K3-2: existing record file or summary refuses claim_run and make_branch_specs without altering manifest.
    before_manifest = manifest_file.read_bytes()
    (folder / "100001.jsonl.gz").write_bytes(b"fault-evidence")
    with pytest.raises(ValueError, match="record already exists"):
        launcher.claim_run(
            tmp_path,
            "other-claim",
            [100001],
            bot="p",
            git="abc",
            code="code1",
            stated=other_stated,
            parent_dir=parent,
            fight_starts={100001: 0},
            mix=False,
            branch_index=2,
        )
    with pytest.raises(ValueError, match="record already exists"):
        launcher.make_branch_specs(folder, seeds_list=[100001])
    assert manifest_file.read_bytes() == before_manifest
    (folder / "100001.jsonl.gz").unlink()
    kinds.summary_file(folder).write_text(json.dumps({"seed": 100001, "outcome": "env_failure"}) + "\n")
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.claim_run(
            tmp_path,
            "other-claim",
            [100001],
            bot="p",
            git="abc",
            code="code1",
            stated=other_stated,
            parent_dir=parent,
            fight_starts={100001: 0},
            mix=False,
            branch_index=2,
        )
    with pytest.raises(ValueError, match="already has a summary"):
        launcher.make_branch_specs(folder, seeds_list=[100001])
