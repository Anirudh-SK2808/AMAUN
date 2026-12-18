"""Code review #7: D-027's gain rule for an interval-scale metric (ELI5's rescaled BERTScore) in
Phase 3's pair labels and targets, Phase 5's option forgetting and compress_val's relative scores,
as already in Phase 5's equivalence bar and the streams.  Ratio-scale tasks are unchanged."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.continual.full_study import FullStudy
from amaun.continual.study2 import Study2
from amaun.data.splits import SplitName
from amaun.features.base import FeatureVector
from tests.conftest import make_delta, make_metadata


# --------------------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("reference,zero_shot", [(0.05, -0.10), (-0.13, -0.11), (0.0, -0.1), (0.4, 0.4)])
def test_gain_retention_matches_the_equivalence_bar_and_gain_drop(reference, zero_shot):
    for post in (-0.3, -0.16, -0.13, -0.11, 0.0, 0.03, 0.047, 0.049, 0.05, 0.2, 0.4, 0.5):
        kept = criteria.gain_retention(post, reference, zero_shot)
        assert criteria.gain_drop(reference, post, zero_shot) == pytest.approx(max(0.0, 1.0 - kept))
        if reference > zero_shot:      # the bar is D-027's: a share of the gain over zero-shot
            bar = criteria.equivalence_bar(reference, zero_shot=zero_shot)
            assert criteria.at_least(kept, criteria.EQUIVALENCE) == (post >= bar - criteria.TOLERANCE)
    assert criteria.gain_retention(reference, reference, zero_shot) == pytest.approx(1.0)


def test_ratio_scale_tasks_keep_the_ratio_rules():
    for post, ref in ((0.3, 0.4), (0.5, 0.4), (0.0, 0.0), (0.1, -0.2)):
        assert criteria.task_retention(post, ref) == criteria.relative_score(post, ref)
        assert criteria.task_drop(ref, post) == criteria.relative_drop(ref, post)


def test_the_ratio_rules_misjudge_eli5_and_the_gain_rules_do_not():
    # Study 1's ELI5 scores (rescaled BERTScore): the adapter below zero-shot, both below zero.
    standalone, zero_shot, post = -0.13, -0.11, -0.16
    assert criteria.relative_drop(standalone, post) == 0.0                         # loss invisible
    assert criteria.task_drop(standalone, post, zero_shot) == pytest.approx(0.03 / 0.13)
    # A small positive score: 0.002 lost of a 0.15 gain is 1.3 %, not 4 % of the score.
    assert criteria.relative_drop(0.05, 0.048) == pytest.approx(0.04)
    assert criteria.task_drop(0.05, 0.048, -0.10) == pytest.approx(0.002 / 0.15)


# --------------------------------------------------------------------------------------
# Phase 3: labels and utility targets
# --------------------------------------------------------------------------------------


def _entry(adapter_id: str, task: str, seed: int) -> AdapterEntry:
    return AdapterEntry(delta=make_delta(seed, adapter_id), metadata=make_metadata(adapter_id, tasks_served=[task]))


class _Scores:
    """``_measure`` stand-in: a score per (adapter, task, split); records what it was asked."""

    def __init__(self, table, fused):
        self.table, self.fused, self.calls = table, fused, []

    def __call__(self, delta, task_id, *, split, n, label, engine=None):
        who = "backbone" if delta is None else ("fused" if delta is self.fused else delta.adapter_id)
        self.calls.append((who, task_id, split))
        return {"primary_score": self.table[(who, task_id, split)], "primary_score_name": "m",
                "mean_token_loss": 1.0, "metrics": {}, "per_example_primary": [], "predictions_file": None}


def _study(cls, tasks: dict[str, str], scores: _Scores, fused):
    fake = SimpleNamespace(
        tasks={t: SimpleNamespace(primary_score=m, duplicate_of=None) for t, m in tasks.items()},
        full=SimpleNamespace(related_groups=[], equivalence=0.98, forgetting=0.01, probe_examples=4),
        cfg=SimpleNamespace(get=lambda key, default=None: 1.0),
        backbone=SimpleNamespace(device="cpu"), selected=None,
        runner=SimpleNamespace(
            _build_contexts=lambda t, i, d, candidates: {c.adapter_id: None for c in candidates},
            extractor=SimpleNamespace(extract=lambda ctx: FeatureVector(names=["f"], values=[0.0])),
            reuse_gate_features=lambda t, cands, probe_examples: {c.adapter_id: {"g": 0.0} for c in cands}),
        _examples=lambda kind, task: 10, _measure=scores, _loss=lambda delta, task: 1.0,
        _fuse_with=lambda variant, old, new_delta, task, label: (fused, {"stored_bytes": 1e6, "wall_seconds": 1.0}),
    )
    for name in ("_zero_shot", "_pair_entries", "pair_type", "_root", "_measure_option"):
        setattr(fake, name, getattr(cls, name).__get__(fake))
    return fake


V = SplitName.VALIDATION
VARIANT = SimpleNamespace(name="F-0")


def test_phase3_judges_an_eli5_host_by_its_gain():
    new, host, fused = _entry("seed-sum", "sum", 1), _entry("seed-longform", "longform", 2), make_delta(3, "f")
    scores = _Scores({("seed-sum", "sum", V): 0.30, ("fused", "sum", V): 0.30, ("seed-longform", "sum", V): 0.10,
                      ("seed-longform", "longform", V): -0.13, ("fused", "longform", V): -0.16,
                      ("backbone", "longform", V): -0.11}, fused)
    study = _study(FullStudy, {"sum": "rougeL", "longform": "bertscore_f1"}, scores, fused)
    out = study._pair_entries(VARIANT, new, host, "sup", supervision=True)
    # Study 1's ratio would have read 0 (the host scores below zero) and labelled the pair beneficial.
    assert out["old_drop"] == pytest.approx(0.03 / 0.13) and out["beneficial"] is False
    assert out["targets"]["forgetting"] == out["old_drop"]
    assert out["measured_validation"]["zero_shot"] == {"longform": -0.11}
    assert out["relative_new"] == 1.0 and ("backbone", "sum", V) not in scores.calls    # sum: ratio, no zero-shot


def test_phase3_judges_eli5_as_the_new_task_by_its_gain():
    new, host, fused = _entry("seed-longform", "longform", 2), _entry("seed-sum", "sum", 1), make_delta(3, "f")
    scores = _Scores({("seed-longform", "longform", V): 0.05, ("fused", "longform", V): 0.048,
                      ("backbone", "longform", V): -0.10, ("seed-sum", "longform", V): -0.04,
                      ("seed-sum", "sum", V): 0.30, ("fused", "sum", V): 0.30}, fused)
    study = _study(FullStudy, {"sum": "rougeL", "longform": "bertscore_f1"}, scores, fused)
    out = study._pair_entries(VARIANT, new, host, "sup", supervision=True)
    # 0.148 of a 0.15 gain kept (98.7 %): retained.  As a ratio, 0.048 / 0.05 = 0.96 would have failed.
    assert out["relative_new"] == pytest.approx(0.148 / 0.15) and out["beneficial"] is True
    assert out["targets"]["primary_score"] == out["relative_new"]
    assert out["reuse_gap_measured"] == pytest.approx(0.06 / 0.15 - 1.0)


def test_phase3_ratio_tasks_are_unchanged():
    new, host, fused = _entry("seed-qa", "qa", 1), _entry("seed-sum", "sum", 2), make_delta(3, "f")
    scores = _Scores({("seed-qa", "qa", V): 0.50, ("fused", "qa", V): 0.48, ("seed-sum", "qa", V): 0.2,
                      ("seed-sum", "sum", V): 0.30, ("fused", "sum", V): 0.297}, fused)
    out = _study(FullStudy, {"qa": "token_f1", "sum": "rougeL"}, scores, fused)._pair_entries(
        VARIANT, new, host, "sup", supervision=True)
    assert out["relative_new"] == criteria.relative_score(0.48, 0.50)
    assert out["old_drop"] == criteria.relative_drop(0.30, 0.297)
    assert "zero_shot" not in out["measured_validation"]
    assert not any(who == "backbone" for who, _, _ in scores.calls)


# --------------------------------------------------------------------------------------
# Phase 5: an option's forgetting on an ELI5 host
# --------------------------------------------------------------------------------------


def test_phase5_fusing_into_the_eli5_adapter_counts_its_lost_gain():
    T = SplitName.TEST
    host, temp, fused = _entry("seed-longform", "longform", 2), make_delta(5, "temp"), make_delta(3, "f")
    scores = _Scores({("fused", "billsum", T): 0.4, ("fused", "longform", T): -0.16,
                      ("seed-longform", "longform", T): -0.13, ("backbone", "longform", T): -0.11}, fused)
    study = _study(FullStudy, {"billsum": "rougeL", "longform": "bertscore_f1"}, scores, fused)
    option = study._measure_option("billsum", "FUSE:seed-longform", {"record": {"wall_seconds": 2.0}, "delta": temp},
                                   [host])
    assert option["old_drops"] == {"longform": pytest.approx(0.03 / 0.13)}      # the ratio said 0.0
    assert option["old_task_zero_shot"] == {"longform": -0.11}


# --------------------------------------------------------------------------------------
# Phase 6 compress_val: relative scores on an ELI5 task
# --------------------------------------------------------------------------------------


def test_compress_val_scores_eli5_by_its_gain(monkeypatch):
    host, temp, fused = _entry("seed-longform", "longform", 2), make_delta(5, "temp"), make_delta(3, "f")
    scores = _Scores({("temp", "billsum", V): 0.40, ("backbone", "billsum", V): 0.10,
                      ("fused", "billsum", V): 0.40, ("fused", "longform", V): 0.048,
                      ("seed-longform", "longform", V): 0.05, ("backbone", "longform", V): -0.10}, fused)
    study = _study(Study2, {"billsum": "rougeL", "longform": "bertscore_f1"}, scores, fused)
    study.s2 = SimpleNamespace(validation_top_k=1)
    study.probes = lambda task_id, entries: {"candidates": {"seed-longform": {"loss": 0.5}}, "backbone": {"loss": 1.0}}
    monkeypatch.setattr(criteria, "top_k_by_loss_gain", lambda candidates, backbone_loss, k: ["seed-longform"])
    decision = Study2.compress_val_decision(study, task_id="billsum", index=0, own_delta=temp, entries=[host],
                                            name="s")
    fuse = decision["measured"]["FUSE:seed-longform"]
    assert fuse["longform"] == pytest.approx(0.148 / 0.15) and fuse["billsum"] == 1.0
    assert decision["measured"][criteria.BACKBONE]["billsum"] == pytest.approx(0.25)
