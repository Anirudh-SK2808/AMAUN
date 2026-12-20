"""D-042: switching a stopped Study 2 run to another fuse step in place."""

from __future__ import annotations

import json
import types
from datetime import datetime, timezone

import pytest

from amaun.continual.fuse_step_switch import allowed, apply_switch, config_diff, plan_switch
from amaun.errors import PreconditionError

RAW = {"experiment": {"id": "study2"}, "full_study": {"policies": ["amaun", "amaun_v2"], "label_examples": {"qa": 150}},
       "datasets": {"tasks": {"dbpedia": {"labels": {0: "Company", 1: "School"}}}}}


def _cfg(raw, hash_="new-hash"):
    return types.SimpleNamespace(raw=raw, config_hash=hash_, experiment_id="study2-bb-s1", seed=1,
                                 run_mode=types.SimpleNamespace(value="actual"),
                                 backbone=types.SimpleNamespace(model_id="org/bb", revision="abc"))


def _run(tmp_path, *, phases=("P0", "P1", "P2", "P3", "P4", "P5")):
    root = tmp_path / "run"
    (root / "decision_study" / "checkpoint").mkdir(parents=True)
    (root / "utility_network").mkdir()
    (root / "utility_network" / "thresholds.json").write_text("{}")
    (root / "decision_study" / "evaluation_yelp.json").write_text('{"registered": true}')
    units = {f"phase:{p}": {} for p in phases}
    units["P3:seed-a->seed-b"] = {}
    if "P5" in phases:
        units.update({"P5:train:yelp": {}, "P5:yelp": {"decisions": {}}, "P5:yelp:option:FUSE:seed-a": {},
                      "P6:random_amaun_no_cap": {}, "P6:random_amaun_v2_cap_8:state": {},
                      "P6:random_always_separate_no_cap": {}, "P6:random_compress_val_cap_8": {}, "P6:random_olora": {}})
    state = {"config_hash": "old-hash", "phases": {p: "done" for p in phases}, "units": units, "caches": {"evaluations": {"k": 1}}}
    (root / "decision_study" / "checkpoint" / "state.json").write_text(json.dumps(state))
    used = {"config_hash": "old-hash", "experiment_id": "study2-bb-s1", "seed": 1, "run_mode": "actual",
            "backbone": {"model_id": "org/bb", "revision": "abc"}, "config": json.loads(json.dumps(RAW))}
    (root / "config_used.json").write_text(json.dumps(used))
    return root


def _new_raw(**full_study):
    raw = json.loads(json.dumps(RAW))
    raw["datasets"]["tasks"]["dbpedia"]["labels"] = {0: "Company", 1: "School"}     # int keys, as YAML gives
    raw["full_study"].update(full_study)
    return raw


def test_diff_and_allowlist():
    assert config_diff({"a": {"b": 1, "c": [1]}}, {"a": {"b": 2, "c": [1], "d": 0}}) == ["a.b", "a.d"]
    assert allowed("full_study.fuse_step") and allowed("run_mode_overrides.dummy.full_study.sample_step.examples")
    assert not allowed("full_study.label_examples.qa") and not allowed("full_study.fuse_stepper")


def test_plan_removes_only_what_the_fuse_step_changes(tmp_path):
    root = _run(tmp_path)
    plan = plan_switch(root, _cfg(_new_raw(fuse_step="sample_correction", policies=["amaun", "amaun_v2", "sample_rule"])))
    assert plan.changed_keys == ["full_study.fuse_step", "full_study.policies"]      # int keys compare equal
    assert plan.reset_phases == ["P4", "P5"]
    assert plan.removed_units == ["P5:yelp", "P6:random_amaun_no_cap", "P6:random_amaun_v2_cap_8:state",
                                  "phase:P4", "phase:P5"]
    # a switch before Phase 4 (Gemma) only changes the hash
    early = plan_switch(_run(tmp_path / "early", phases=("P0", "P1", "P2")), _cfg(_new_raw(fuse_step="sample_correction")))
    assert early.reset_phases == [] and early.removed_units == []


def test_plan_refuses_other_changes(tmp_path):
    root = _run(tmp_path)
    with pytest.raises(PreconditionError, match="may not touch"):
        plan_switch(root, _cfg(_new_raw(fuse_step="sample_correction", label_examples={"qa": 64})))
    with pytest.raises(PreconditionError, match="nothing to switch"):
        plan_switch(root, _cfg(_new_raw(), hash_="old-hash"))
    other = _cfg(_new_raw(fuse_step="sample_correction"))
    other.seed = 2
    with pytest.raises(PreconditionError, match="another run"):
        plan_switch(root, other)
    with pytest.raises(PreconditionError):
        plan_switch(root, _cfg(_new_raw(fuse_step="sample_correction")), redo_from="P3")


def test_apply_archives_edits_and_records(tmp_path):
    root = _run(tmp_path)
    cfg = _cfg(_new_raw(fuse_step="sample_correction"))
    plan = apply_switch(plan_switch(root, cfg), cfg, now=datetime(2026, 12, 21, tzinfo=timezone.utc))
    state = json.loads((root / "decision_study" / "checkpoint" / "state.json").read_text())
    assert state["config_hash"] == "new-hash" and state["phases"] == {p: "done" for p in ("P0", "P1", "P2", "P3")}
    assert "P5:yelp" not in state["units"] and "P5:yelp:option:FUSE:seed-a" in state["units"]
    assert "P6:random_always_separate_no_cap" in state["units"] and "P6:random_olora" in state["units"]
    assert state["caches"] == {"evaluations": {"k": 1}}
    (change,) = state["config_changes"]
    assert (change["from_hash"], change["to_hash"], change["removed_units"]) == ("old-hash", "new-hash", 5)
    archive = root / plan.archive_dir
    assert json.loads((archive / "evaluation_yelp.json").read_text()) == {"registered": True}
    assert json.loads((archive / "state.json").read_text())["config_hash"] == "old-hash"
    assert (archive / "utility_network" / "thresholds.json").exists() and (archive / "config_new.json").exists()
    with pytest.raises(PreconditionError):           # a stale plan is refused
        apply_switch(plan, cfg)
