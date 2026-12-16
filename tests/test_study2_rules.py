"""Study 2 (D-031) decision and scoring rules on hand-built numbers: C1, C2, C3, C4, C5."""

from __future__ import annotations

import itertools
import random

import pytest

from amaun.continual import study_criteria as criteria
from amaun.continual import study_scoring
from amaun.features.base import FeatureVector
from amaun.manager.reuse_gate import GATE_FEATURES, ReuseGate, ReuseGateConfig
from amaun.manager.targets import SupervisionExample, SupervisionSet
from amaun.manager.utility_cv import Holdout

MB = 1_000_000


# -- C1: BACKBONE held to the CREATE tolerance -------------------------------------------------


def test_v2_backbone_must_match_the_temporary_adapter_not_the_best_stored_one():
    # Study 1's cold start: the backbone matched the only stored adapter (seed-sum) on qa ...
    backbone, stored = {"score": 0.42, "loss": 2.0}, {"seed-sum": {"score": 0.41, "loss": 2.1}}
    assert criteria.amaun_order(reuse_choice=None, backbone=backbone, candidates=stored, utilities={},
                                tau_u=0.9)["option"] == criteria.BACKBONE
    # ... but is far below qa's own adapter, so v2 does not accept it.
    v2 = criteria.amaun_v2_order(reuse_choice=None, backbone=backbone, temp={"score": 0.85},
                                 utilities={"seed-sum": 0.1}, tau_u=0.9)
    assert v2["option"] == criteria.CREATE and v2["temp_trained"]


@pytest.mark.parametrize("backbone, temp, expected", [
    (0.95, 0.96, criteria.BACKBONE),       # within 2 %
    (0.93, 0.96, criteria.CREATE),         # 3 % below
    (-0.097, -0.155, criteria.BACKBONE),   # interval scale: backbone better than the adapter (ELI5)
])
def test_v2_backbone_bar(backbone, temp, expected):
    out = criteria.amaun_v2_order(reuse_choice=None, backbone={"score": backbone}, temp={"score": temp},
                                  utilities={"a": -1.0}, tau_u=0.0)
    assert out["option"] == expected


def test_v2_order_gate_first_then_fuse():
    assert criteria.amaun_v2_order(reuse_choice="seed-x", backbone={"score": 1.0}, temp={"score": 0.5},
                                   utilities={}, tau_u=0.0) == {
        "option": "REUSE:seed-x", "step": 1, "temp_trained": False, "reason": "reuse evidence fired (before training)"}
    out = criteria.amaun_v2_order(reuse_choice=None, backbone={"score": 0.1}, temp={"score": 0.9},
                                  utilities={"a": 0.5, "b": 0.95}, tau_u=0.9)
    assert out["option"] == "FUSE:b" and out["step"] == 3


# -- C2: cost in bytes ---------------------------------------------------------------------------


def _options(fuse_bytes: int):
    return {
        criteria.CREATE: criteria.OptionMeasure(key="CREATE", new_score=0.90, adapters_after=7,
                                                training_seconds=100.0, stored_bytes=517 * MB),
        "FUSE:h": criteria.OptionMeasure(key="FUSE:h", new_score=0.89, adapters_after=6,
                                         training_seconds=110.0, stored_bytes=fuse_bytes),
        criteria.BACKBONE: criteria.OptionMeasure(key="BACKBONE", new_score=0.50, adapters_after=6,
                                                  stored_bytes=443 * MB),
    }


def test_lossless_fusion_is_cheaper_by_adapter_count_but_not_by_bytes():
    lossless = _options(fuse_bytes=517 * MB)              # rank 2r: two adapters' bytes
    assert criteria.choose_oracle(lossless)["option"] == "FUSE:h"
    assert criteria.choose_oracle(lossless, cost_basis="bytes")["option"] == criteria.CREATE


def test_byte_saving_fusion_is_cheaper_by_bytes_too():
    svd = _options(fuse_bytes=443 * MB)                   # refactorised to rank r
    assert criteria.choose_oracle(svd, cost_basis="bytes")["option"] == "FUSE:h"
    quality = criteria.decision_quality(criteria.CREATE, svd, "FUSE:h", cost_basis="bytes")
    assert quality["cost_excess"]["bytes"] == 74 * MB and not quality["decision_correct"]


def test_adapter_basis_output_has_no_bytes_key():
    """Study 1 tables are reproduced exactly (the D-030 replay compares them key by key)."""
    out = criteria.decision_quality("FUSE:h", _options(517 * MB), "FUSE:h")
    assert set(out["cost_excess"]) == {"adapters", "training_seconds"}


# -- C1/FR-S1.2: training spent before deciding is charged ----------------------------------------


def _scored(decisions):
    options = {
        "CREATE": {"new_task_score": 0.95, "old_drops": {}, "adapters_after": 7, "training_seconds": 600.0,
                   "stored_bytes": 517 * MB, "per_example": [1.0, 1.0, 0.85], "old_task_scores": {}},
        "BACKBONE": {"new_task_score": 0.94, "old_drops": {}, "adapters_after": 6, "training_seconds": 0.0,
                     "stored_bytes": 443 * MB, "per_example": [1.0, 0.82, 1.0], "old_task_scores": {}},
    }
    return study_scoring.score_task(options, decisions, cap=None, n_candidates=6, interval=False, standalone={},
                                    equivalence=0.98, forgetting=0.01, resamples=50)


def test_backbone_after_training_is_charged_and_not_counted_correct():
    out = _scored({"amaun": {"option": "BACKBONE"},
                   "amaun_v2": {"option": "BACKBONE", "temp_trained": True}})
    assert out["oracle"]["option"] == "BACKBONE"
    assert out["policies"]["amaun"]["decision_correct"]
    v2 = out["policies"]["amaun_v2"]
    assert not v2["decision_correct"] and v2["same_option_as_oracle"]
    assert v2["cost_excess"]["training_seconds"] == 600.0


def test_capped_scoring_uses_the_policys_own_choice_at_the_cap():
    options = {k: {**v} for k, v in {
        "CREATE": {"new_task_score": 0.9, "old_drops": {}, "adapters_after": 7, "training_seconds": 10.0,
                   "stored_bytes": 7, "per_example": [0.9], "old_task_scores": {}},
        "BACKBONE": {"new_task_score": 0.2, "old_drops": {}, "adapters_after": 6, "training_seconds": 0.0,
                     "stored_bytes": 6, "per_example": [0.2], "old_task_scores": {}},
        "FUSE:h": {"new_task_score": 0.89, "old_drops": {"t": 0.005}, "adapters_after": 6, "training_seconds": 12.0,
                   "stored_bytes": 6, "per_example": [0.89], "old_task_scores": {}},
    }.items()}
    out = study_scoring.score_task(
        options, {"amaun": {"option": "CREATE"},
                  "amaun_v2": {"option": "CREATE", "temp_trained": True, "at_cap_option": "FUSE:h"}},
        cap=6, n_candidates=6, interval=False, standalone={}, equivalence=0.98, forgetting=0.01, resamples=20)
    assert out["policies"]["amaun"]["executed"] == "BACKBONE"
    assert out["policies"]["amaun_v2"]["executed"] == "FUSE:h"
    assert out["policies"]["amaun_v2"]["decision_correct"]


# -- C3: cap-aware choice and the validation rule ---------------------------------------------------


def test_cap_aware_choice_picks_the_smallest_predicted_degradation():
    out = criteria.cap_aware_choice(backbone_score=0.16, temp_score=0.91,
                                    best_host=("seed-sum", 0.92, 0.014), best_pair=("seed-qa", "seed-qa-B", 0.99, 0.0))
    assert out["option"] == "COMPRESS:seed-qa+seed-qa-B"
    assert out["alternatives"]["BACKBONE"] == pytest.approx(1 - 0.16 / 0.91)
    tie = criteria.cap_aware_choice(backbone_score=0.9, temp_score=0.9, best_host=("h", 1.0, 0.0), best_pair=None)
    assert tie["option"] == criteria.BACKBONE


def test_validation_rule_maximises_the_worst_affected_task():
    out = criteria.validation_rule_choice({
        "FUSE:a": {"new": 0.99, "a": 0.70},          # 30 % forgetting on a
        "COMPRESS:b+c": {"new": 1.0, "b": 0.97, "c": 0.96},
        "BACKBONE": {"new": 0.40},
    })
    assert out["option"] == "COMPRESS:b+c" and out["min_relative_score"] == 0.96


# -- C4: reuse-gate tie-break ----------------------------------------------------------------------


def _tied_gate(tie_break: str) -> ReuseGate:
    cfg = ReuseGateConfig(enabled=True, tolerance=0.02, ridge_lambda=1.0, probe_examples=16,
                          require_gain_over_backbone=False, min_train_examples=2, tie_break=tie_break)
    dim = len(GATE_FEATURES)
    return ReuseGate(cfg, [0.0] * dim, [1.0] * dim, [0.0] * dim, 0.0, n_train=6, run_mode="dummy", trained=True)


def test_gate_tie_break_by_id_or_by_task_similarity():
    features = {"seed-qa-B": {"d_task_sq": 0.9}, "seed-sentiment": {"d_task_sq": 0.01}, "seed-qa": {"d_task_sq": 0.8}}
    assert _tied_gate("id").decide(features, run_mode="dummy").adapter_id == "seed-sentiment"   # largest id
    features["seed-zz"] = {"d_task_sq": 0.5}
    assert _tied_gate("id").decide(features, run_mode="dummy").adapter_id == "seed-zz"
    assert _tied_gate("similarity").decide(features, run_mode="dummy").adapter_id == "seed-sentiment"


def test_saved_gates_without_tie_break_load_as_id():
    cfg = ReuseGateConfig(enabled=True, tolerance=0.02, ridge_lambda=1.0, probe_examples=16,
                          require_gain_over_backbone=True, min_train_examples=2)
    assert cfg.tie_break == "id"


# -- C5: both-role holdout and nested selection --------------------------------------------------------


TASKS = ["sum", "qa", "qa-B", "sentiment", "instr", "dialog"]


def _example(new, host, value, beneficial):
    vector = FeatureVector(names=["a", "b", "c"], values=[value, 1 - value, (value * 7) % 1],
                           family_slices={"semantic": (0, 3)})
    return SupervisionExample(candidate_id=f"seed-{host}", task_id=new, features=vector, proxy=False,
                              proxy_steps=None, beneficial=beneficial, host_task=host,
                              targets={"primary_score": 0.9 + 0.2 * value, "forgetting": 0.02 * (1 - value),
                                       "confidence": 0.5, "memory": 74.0, "communication": 74.0,
                                       "long_term_loss": 1.0})


def _supervision():
    rng = random.Random(0)
    sup = SupervisionSet(fit_split="utility_train")
    for new, host in itertools.permutations(TASKS, 2):
        value = rng.random()
        sup.examples.append(_example(new, host, value, value > 0.6))
    return sup


def test_both_roles_holdout_never_trains_on_the_held_out_task_as_host():
    sup = _supervision()
    groups = {t: ("qa" if t == "qa-B" else t) for t in TASKS}
    for held_out, train, test in Holdout("both_roles", groups).folds(sup.examples):
        assert all(groups[e.task_id] == held_out for e in test)
        assert not any(groups[e.task_id] == held_out or groups[e.host_task] == held_out for e in train)
    new_only = list(Holdout().folds(sup.examples))
    assert len(new_only) == len(TASKS)
    # Study 1's holdout keeps pairs whose host is the held-out task (R3-2's finding).
    assert any(e.host_task == "qa" for group, train, _test in new_only if group == "qa" for e in train)


def test_new_task_holdout_reproduces_the_study1_folds():
    sup = _supervision()
    for held_out, train, test in Holdout().folds(sup.examples):
        assert train == [e for e in sup.examples if e.task_id != held_out]
        assert test == [e for e in sup.examples if e.task_id == held_out]


def test_nested_evaluation_runs_and_reports_thresholded_accuracy():
    from pathlib import Path

    from amaun.config import load_config, resolve
    from amaun.manager.utility_cv import nested_evaluation, revised_specs

    root = Path(__file__).resolve().parents[1]
    cfg = resolve(load_config(root / "configs" / "experiments" / "l4_full_study.yaml", config_root=root / "configs"),
                  run_mode="dummy", experiment_id="pytest-nested")
    specs = revised_specs({"nn": {"hidden_dims": [8], "max_epochs": 5, "batch_size": 4},
                           "ridge": {"lambdas": [1.0, 100.0]}})
    groups = {t: ("qa" if t == "qa-B" else t) for t in TASKS}
    out = nested_evaluation(cfg, _supervision(), specs, holdout=Holdout("both_roles", groups))
    assert out["holdout"] == "both_roles"
    assert out["n_decisions"] == len(TASKS)
    assert 0.0 <= out["thresholded_decision_accuracy"] <= 1.0
    assert all(r["decision"] == "CREATE" or r["decision"].startswith("FUSE:") for r in out["decisions"])
