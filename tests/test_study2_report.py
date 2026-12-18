"""D-033 (FR-SR.1-9): combining Study 2's runs, on hand-built run directories with known answers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from amaun.analysis import reanalysis
from amaun.analysis.study2_report import (
    build_report,
    check_runs,
    design_hash,
    find_runs,
    render_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1234, 2345, 3456)
RESAMPLES = 400
CREATE = 0.8


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _config(backbone: str, seed: int, **extra) -> dict:
    config = {
        "experiment_id": f"study2-{backbone}-s{seed}",
        "experiment": {"seeds": list(SEEDS)},
        "model": {"backbone": backbone},
        "full_study": {"criteria": {"forgetting": 0.01}},
        "study2": {"stream": {"orders": [{"name": "random"}, {"name": "related_first", "seeds": [1234]}]},
                   "fuse_fallback": {"enabled": False, "seeds": [2345, 3456], "top_k": 4}},
        "run_mode_overrides": {"dummy": {"training": {"max_steps": 2}}},
    }
    for dotted, value in extra.items():
        node, parts = config, dotted.split("__")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return config


def _payload(task: str, kind: str, v2_score: float) -> dict:
    """``amaun_v2`` reuses seed-a (100 bytes) at ``v2_score``; ``always_separate`` creates (200 bytes)."""
    harmful_designed = kind == "look_alike"
    return {
        "task_id": task, "kind": kind, "related_to": "seed-a",
        "temporary_adapter": {"wall_seconds": 2.0, "peak_memory_bytes": 2**30},
        "options": {
            "CREATE": {"new_task_score": CREATE, "stored_bytes": 200},
            "REUSE:seed-a": {"new_task_score": v2_score, "stored_bytes": 100},
            "FUSE:seed-a": {"new_task_score": 0.7, "stored_bytes": 200},
            "FUSE:seed-b": {"new_task_score": 0.7, "stored_bytes": 200},
        },
        "decisions": {"amaun_v2": {"option": "REUSE:seed-a", "step": 1,
                                   "reason": "reuse evidence fired (before training)"}},
        "policy_outcomes": {"no_cap": {
            "oracle": {"option": "REUSE:seed-a"},
            "acceptability": {
                "FUSE:seed-a": {"acceptable": not harmful_designed, "forgetting": 0.03 if harmful_designed else 0.0},
                "FUSE:seed-b": {"acceptable": harmful_designed, "forgetting": 0.0 if harmful_designed else 0.05},
            },
            "policies": {
                "amaun_v2": {"measured": True, "executed": "REUSE:seed-a", "forgetting": 0.0,
                             "decision_correct": True, "acceptable": True},
                "always_separate": {"measured": True, "executed": "CREATE", "forgetting": 0.0,
                                    "decision_correct": False, "acceptable": True},
            }}},
        "policy_outcomes_sensitivity": {"no_cap|eq=0.95|forgetting=0.02": {"policies": {
            "amaun_v2": {"measured": True, "decision_correct": True, "acceptable": True},
            "always_separate": {"measured": True, "decision_correct": False, "acceptable": True}}}},
        "reuse_gate_draws": {"acceptable_share": 0.9, "selection_frequency": {"REUSE:seed-a": 18, "BACKBONE": 2},
                             "main_decision": "REUSE:seed-a"},
    }


def _stream(policy: str, order: str, finals: dict, *, baseline: bool = False) -> dict:
    data = {"policy": policy, "cap": None, "final_scores": finals, "forgetting": {t: 0.0 for t in finals},
            "mean_final_score": sum(finals.values()) / len(finals), "final_repository_bytes": 100 * len(finals),
            "final_repository_size": len(finals)}
    if baseline:
        return {**data, "method": policy, "training_seconds": 5.0}
    return {**data, "order_name": order, "order": list(finals),
            "decisions": {t: {"chosen": "CREATE", "executed": "CREATE", "reason": "repository empty"} for t in finals}}


def make_run(root: Path, backbone: str, seed: int, *, v2_drop=lambda task, seed: 0.004, run_mode: str = "actual",
             skipped=None, federated: bool = False, config_extra: dict | None = None) -> Path:
    run = root / f"study2-{backbone}-s{seed}"
    ds = run / "decision_study"
    _write(run / "config_used.json", {"run_mode": run_mode, "seed": seed, "config_hash": f"h-{backbone}-{seed}",
                                      "backbone": {"name": backbone},
                                      "config": _config(backbone, seed, **(config_extra or {}))})
    _write(ds / "summary.json", {
        "failures": [], "skipped": skipped or [], "P3": {"n_pairs": 162, "beneficial_fraction": 0.4,
                                                       "n_fused_host_pairs": 30, "fused_host_beneficial_fraction": 0.3},
        "P4": {"selected": "ridge", "candidates": {"ridge": {"oof_decision_accuracy": 0.7}}},
        "P7": {"verdict": "stable"}, "durations_seconds": {"P1": 3600.0, "P5": 7200.0}, "total_wall_seconds": 10800.0})
    _write(ds / "initial_adapters.json", [{"source": "trained", "wall_seconds": 60.0, "peak_memory_bytes": 2**31}])
    tasks = {"t1": "near_domain", "t2": "look_alike"}
    for task, kind in tasks.items():
        _write(ds / f"evaluation_{task}.json", _payload(task, kind, CREATE - v2_drop(task, seed)))
    _write(ds / "policy_comparison.json", {
        "eligible_tasks": list(tasks),
        "no_cap": {"amaun_v2": {"decision_correct": 1.0, "acceptable": 1.0, "mean_regret_vs_oracle": 0.0,
                                "mean_cost_excess_bytes": 0.0, "mean_forgetting": 0.0, "n_measured": 2},
                   "always_separate": {"decision_correct": 0.0, "acceptable": 1.0, "mean_regret_vs_oracle": 0.5,
                                       "mean_cost_excess_bytes": 100.0, "mean_forgetting": 0.0, "n_measured": 2}},
        "caveat": "one seed"})
    finals = {"s1": 0.5, "s2": 0.5, "s3": 0.5}
    _write(ds / "stream_random_always_separate_no_cap.json", _stream("always_separate", "random", finals))
    _write(ds / "stream_random_amaun_v2_no_cap.json",
           _stream("amaun_v2", "random", {t: v - 0.01 for t, v in finals.items()}))
    _write(ds / "stream_random_olora.json", _stream("olora", "random", {t: 0.4 for t in finals}, baseline=True))
    if seed == 1234:
        _write(ds / "stream_related_first_amaun_v2_no_cap.json", _stream("amaun_v2", "related_first", finals))
    if federated:
        for arm, score in (("gated", 0.55), ("fedavg_lora", 0.45), ("none", 0.5)):
            _write(ds / f"federated_fed-n4-a0.1-{arm}.json", {
                "setting": {"n_clients": 4, "alpha": 0.1, "arm": arm},
                "final_scores": {"c0": {"a": score, "b": score}, "c1": {"a": score}},
                "mean_final_score": score, "max_forgetting": 0.0,
                "upload_bytes_total": 0 if arm == "none" else 1000, "download_bytes_total": 0 if arm == "none" else 500,
                "repository_bytes": {"c0": 100, "c1": 200}})
        _write(ds / "federated_summary.json", {"failures": []})
    return run


@pytest.fixture()
def study(tmp_path: Path) -> Path:
    for seed in SEEDS:
        make_run(tmp_path, "bb-a", seed, v2_drop=lambda task, s: 0.001 * (1 + SEEDS.index(s)) * (2 if task == "t2" else 1),
                 federated=True)
        make_run(tmp_path, "bb-b", seed, v2_drop=lambda task, s: 0.08)
    return tmp_path


def test_design_hash_ignores_backbone_run_name_and_overrides():
    a, b = _config("bb-a", 1234), _config("bb-b", 2345)
    b["run_mode_overrides"] = {"dummy": {"training": {"max_steps": 9}}}
    assert design_hash(a) == design_hash(b)
    assert design_hash(a) != design_hash(_config("bb-a", 1234, training__batch_size=8))


def test_runs_grid_and_exclusions(tmp_path: Path):
    make_run(tmp_path, "bb-a", 1234)
    make_run(tmp_path, "bb-a", 2345, skipped=[{"item": "P6", "reason": "time_budget_exhausted"}])
    make_run(tmp_path, "bb-b", 1234, config_extra={"training__batch_size": 8})
    make_run(tmp_path, "bb-b", 2345, run_mode="dummy")
    make_run(tmp_path, "bb-b", 3456)
    runs = find_runs(tmp_path)
    health = check_runs(runs, run_mode="actual")
    grid = health["grid"]
    assert grid["bb-a"]["1234"] == "included" and grid["bb-a"]["3456"] == "missing"
    assert "skipped by the time budget: P6" in grid["bb-a"]["2345"]
    assert "design differs from the other runs at: training" in grid["bb-b"]["1234"]
    assert "run mode dummy, not actual" in grid["bb-b"]["2345"]
    assert grid["bb-b"]["3456"] == "included"


def test_duplicate_runs_keep_one(tmp_path: Path):
    make_run(tmp_path, "bb-a", 1234).rename(tmp_path / "study2-bb-a-s1234-rerun")
    make_run(tmp_path, "bb-a", 1234)
    health = check_runs(find_runs(tmp_path), run_mode="actual")
    assert health["grid"]["bb-a"]["1234"] == "included (+1 excluded)"
    assert sum(r["included"] for r in health["runs"]) == 1


def test_primary_comparison_known_values(study: Path):
    report = build_report(study, run_mode="actual", resamples=RESAMPLES)
    assert report["reportable"] and report["label"] is None
    primary_a = report["phase5"]["comparisons"]["bb-a"]["primary"]
    drops = [0.001 * (1 + i) * m for i in range(3) for m in (1, 2)]
    expected = -sum(drops) / len(drops) / CREATE
    assert primary_a["quality"]["mean_difference"] == pytest.approx(expected)
    assert primary_a["quality"]["n_pairs"] == 6 and primary_a["quality"]["n_seeds"] == 3
    assert primary_a["quality"]["tost"]["equivalent"] is True
    assert primary_a["bytes"]["mean_difference"] == pytest.approx(-100.0)
    primary_b = report["phase5"]["comparisons"]["bb-b"]["primary"]
    assert primary_b["quality"]["mean_difference"] == pytest.approx(-0.1)
    assert primary_b["quality"]["tost"]["equivalent"] is False
    assert primary_b["quality"]["significant"] is True
    pooled = report["phase5"]["comparisons"]["pooled_over_backbones"]["primary"]
    assert pooled["quality"]["n_pairs"] == 12 and "secondary" in report["phase5"]["comparisons"]["pooled_over_backbones"]["note"]


def test_comparisons_refused_below_three_seeds(tmp_path: Path):
    for seed in SEEDS[:2]:
        make_run(tmp_path, "bb-a", seed)
    report = build_report(tmp_path, run_mode="actual", resamples=RESAMPLES)
    quality = report["phase5"]["comparisons"]["bb-a"]["primary"]["quality"]
    assert "refused" in quality and "only 2 seed(s)" in quality["refused"]
    assert "refused" in render_markdown(report)


def test_seed_aggregates_and_one_run_cells(study: Path):
    report = build_report(study, run_mode="actual", resamples=RESAMPLES)
    cell = report["phase5"]["tables"]["bb-a"]["no_cap"]["always_separate"]["mean_regret_vs_oracle"]
    assert cell["mean"] == pytest.approx(0.5) and cell["n"] == 3 and cell["std"] == pytest.approx(0.0)
    orders = report["streams"]["tables"]["bb-a"]["orders"]
    single = orders["related_first"]["no_cap"]["amaun_v2"]["mean_final_score"]
    assert single["n"] == 1 and single["std"] is None and "one run" in single["note"]
    assert orders["random"]["no_cap"]["olora"]["training_seconds"]["mean"] == pytest.approx(5.0)
    assert set(report["streams"]["comparisons"]["bb-a"]) == {"no_cap"}      # random order only


def test_stream_comparisons_scaled_by_always_separate(study: Path):
    comp = build_report(study, run_mode="actual", resamples=RESAMPLES)["streams"]["comparisons"]["bb-a"]["no_cap"]
    assert comp["always_separate"]["mean_difference"] == pytest.approx(-0.02)
    assert comp["olora"]["mean_difference"] == pytest.approx((0.49 - 0.4) / 0.5)
    assert comp["olora"]["n_pairs"] == 9


def test_federated_tables_and_pairs(study: Path):
    fed = build_report(study, run_mode="actual", resamples=RESAMPLES)["federated"]
    assert set(fed["tables"]) == {"bb-a"}
    table = fed["tables"]["bb-a"]["clients=4 alpha=0.1"]
    assert table["gated"]["upload_bytes_total"]["mean"] == pytest.approx(1000.0)
    assert table["none"]["mean_repository_bytes"]["mean"] == pytest.approx(150.0)
    comp = fed["comparisons"]["bb-a"]["clients=4 alpha=0.1"]
    assert comp["none"]["mean_difference"] == pytest.approx(0.1)
    assert comp["fedavg_lora"]["mean_difference"] == pytest.approx(0.2)
    assert comp["none"]["n_pairs"] == 9


def test_fuse_grid_by_stratum(study: Path):
    grid = build_report(study, run_mode="actual", resamples=RESAMPLES)["fuse_grid"]["by_backbone"]["bb-a"]
    near, look = grid["near_domain"], grid["look_alike"]
    assert near["fuse_options_measured"] == 6
    assert near["share_acceptable"]["mean"] == pytest.approx(0.5) and near["share_harmful"]["mean"] == pytest.approx(0.5)
    assert near["designed_host"]["share_acceptable"]["mean"] == pytest.approx(1.0)
    assert look["designed_host"]["share_harmful"]["mean"] == pytest.approx(1.0)
    assert near["oracle_kind"] == {"REUSE": 3} and near["amaun_v2_kind"] == {"REUSE": 3}


def test_other_sections(study: Path):
    report = build_report(study, run_mode="actual", resamples=RESAMPLES)
    for name in ("phase5", "fuse_grid", "attribution", "reuse_gate", "utility", "streams", "federated", "costs"):
        assert "error" not in report[name], (name, report[name])
    assert report["attribution"]["by_backbone"]["bb-a"]["phase5:amaun_v2"] == {"reuse gate (before training)": 6}
    assert report["reuse_gate"]["bb-a"]["acceptable_share"]["mean"] == pytest.approx(0.9)
    assert report["utility"]["bb-a"]["selected_model"] == {"ridge": 3}
    assert report["costs"]["bb-a"]["total_hours"]["mean"] == pytest.approx(3.0)
    margin = report["phase5"]["sensitivity_margins"]["bb-a"]["no_cap|eq=0.95|forgetting=0.02"]
    assert margin["amaun_v2"]["decision_correct"]["mean"] == pytest.approx(1.0) and margin["amaun_v2"]["decision_correct"]["n"] == 3
    assert margin["always_separate"]["decision_correct"]["mean"] == pytest.approx(0.0)
    assert report["costs"]["bb-a"]["per_action"]["train adapter (seed)"]["peak_gib_max"] == pytest.approx(2.0)


def test_markdown_and_non_actual_label(study: Path):
    text = render_markdown(build_report(study, run_mode="actual", resamples=RESAMPLES))
    assert "## Primary: amaun_v2 vs always_separate, no cap" in text and "| bb-a |" in text
    assert "## FUSE grid by stratum" in text and "## Federated — bb-a, clients=4 alpha=0.1" in text
    dummy = build_report(study, run_mode="dummy", resamples=RESAMPLES)
    assert not dummy["reportable"] and "not reportable" in render_markdown(dummy)


def test_script_writes_both_files_and_fails_without_runs(study: Path, tmp_path: Path):
    script = ROOT / "scripts" / "report_study2.py"
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(script), "--root", str(study), "--out", str(out),
                           "--resamples", "200"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (out / "study2_report.json").exists() and (out / "study2_report.md").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    done = subprocess.run([sys.executable, str(script), "--root", str(empty), "--out", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 1


# --- FR-SR.1: the per-run analyses on a Study 2 run -------------------------------------------


def _tau_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    _write(run / "config_used.json", {"config": {"study2": {}}})

    def payload(decision: dict) -> dict:
        common = {"old_drops": {}, "per_example": [], "new_task_metric": "accuracy"}
        options = {"CREATE": {"adapters_after": 13, "training_seconds": 10.0, "new_task_score": 0.80,
                              "stored_bytes": 13, **common},
                   "BACKBONE": {"adapters_after": 12, "training_seconds": 0.0, "new_task_score": 0.79,
                                "stored_bytes": 12, **common},
                   "FUSE:seed-a": {"adapters_after": 12, "training_seconds": 5.0, "new_task_score": 0.79,
                                   "stored_bytes": 12, **common}}
        return {"decisions": {"amaun_v2": decision}, "utilities": {"amaun": {"seed-a": 0.3}, "amaun_v0": {}},
                "options": options,
                "policy_outcomes": {"no_cap": {"oracle": {"option": "BACKBONE"},
                                               "acceptability": {k: {"acceptable": True} for k in options}}}}
    _write(run / "decision_study" / "evaluation_x.json",
           payload({"option": "BACKBONE", "step": 2, "reason": "backbone SUPPORT score"}))
    _write(run / "decision_study" / "evaluation_y.json",
           payload({"option": "CREATE", "step": 4, "reason": "max U=0.3 < tau_u=0.5"}))
    _write(run / "decision_study" / "policy_comparison.json", {"eligible_tasks": ["x", "y"]})
    return run


def test_study_defaults_pick_amaun_v2_for_study2(tmp_path: Path):
    run = _tau_run(tmp_path)
    assert reanalysis.study_defaults(run) == {"policy": "amaun_v2", "stream": "random_amaun_v2_no_cap"}
    _write(run / "config_used.json", {"config": {}})
    assert reanalysis.study_defaults(run) == {"policy": "amaun", "stream": "amaun_no_cap"}


def test_tau_sensitivity_keeps_amaun_v2_backbone_and_reads_selected_utilities(tmp_path: Path):
    out = reanalysis.tau_sensitivity(_tau_run(tmp_path), policy="amaun_v2", points=5)
    low, high = out["grid"][0], out["grid"][-1]
    assert low["decisions"] == {"x": "BACKBONE", "y": "FUSE:seed-a"}       # utilities from the selected model
    assert high["decisions"] == {"x": "BACKBONE", "y": "CREATE"}           # step 2 is not the utility's


# --- D-034: seeds registered per backbone ------------------------------------------------------


def test_registered_seeds_set_the_grid_and_the_comparison_threshold(tmp_path: Path):
    registration = {"study2__seeds_by_backbone": {"bb-a": list(SEEDS), "bb-b": [1234]},
                    "study2__federated": {"seeds": [1234]}}
    for seed in SEEDS:
        make_run(tmp_path, "bb-a", seed, config_extra=registration)
    make_run(tmp_path, "bb-b", 1234, v2_drop=lambda task, s: 0.08, config_extra=registration)
    make_run(tmp_path, "bb-b", 2345, config_extra=registration)          # not registered: excluded
    report = build_report(tmp_path, run_mode="actual", resamples=RESAMPLES)
    grid = report["runs"]["grid"]
    assert grid["bb-b"]["1234"] == "included"
    assert grid["bb-b"]["2345"] == "not registered (1 run(s) excluded)" and grid["bb-b"]["3456"] == "not registered"
    assert report["runs"]["registered_seeds"] == {"bb-a": list(SEEDS), "bb-b": [1234]}
    single = report["phase5"]["comparisons"]["bb-b"]["primary"]["quality"]
    assert "refused" not in single and single["n_pairs"] == 2 and single["n_seeds"] == 1
    assert single["mean_difference"] == pytest.approx(-0.1) and "no seed variance" in single["resampling"]
    three = report["phase5"]["comparisons"]["bb-a"]["primary"]["quality"]
    assert three["n_seeds"] == 3 and "resampling" not in three


def test_a_missing_seed_still_refuses_a_three_seed_backbone(tmp_path: Path):
    registration = {"study2__seeds_by_backbone": {"bb-a": list(SEEDS)}}
    for seed in SEEDS[:2]:
        make_run(tmp_path, "bb-a", seed, config_extra=registration)
    report = build_report(tmp_path, run_mode="actual", resamples=RESAMPLES)
    assert report["runs"]["grid"]["bb-a"]["3456"] == "missing"
    assert "refused" in report["phase5"]["comparisons"]["bb-a"]["primary"]["quality"]
