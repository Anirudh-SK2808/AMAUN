"""D-042: v0's constant features get z = 0, and AMAUN's fuse step decides from a sample of each fused host."""

from __future__ import annotations

import inspect
import json
import math
import types
from pathlib import Path

import pytest

from amaun.continual import full_study as fs
from amaun.continual import sequential_stream
from amaun.continual import study_criteria as criteria
from amaun.continual.full_study import FullStudy, FullStudyConfig
from amaun.errors import PreconditionError
from amaun.features.base import FeatureVector
from amaun.features.normalizer import FeatureNormalizer
from amaun.manager.sample_utility import (SAMPLE_FEATURES, SampleCorrectionModel, SampleRow, host_features, phi,
                                          simple_rule, unchanged_share)
from amaun.manager.utility_cv import Holdout

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------- 1. correction
def test_a_feature_constant_in_training_gets_z_zero():
    """amaun_v0's historical.Age_i was 0 on every Phase 3 pair; in Phase 5 it is the task index."""
    names = ["varies", "constant"]
    n = FeatureNormalizer().fit([FeatureVector(names, [1.0, 0.0]), FeatureVector(names, [3.0, 0.0])],
                                split="utility_train", run_mode="dummy")
    assert n.transform(FeatureVector(names, [3.0, 0.0]), run_mode="dummy") == pytest.approx([1.0, 0.0])
    z = n.transform(FeatureVector(names, [2.0, 5.0]), run_mode="dummy")
    assert z == pytest.approx([0.0, 0.0])       # before D-042: [0.0, 5e8]


# ---------------------------------------------------------------------------------------- 2. features
def test_features_from_answers():
    assert unchanged_share(["Positive", "a  b"], ["positive ", "a c"]) == 0.5
    with pytest.raises(ValueError):
        unchanged_share(["a"], ["a", "b"])
    log_words, short = host_features(["yes", "the answer is forty two"])
    assert log_words == pytest.approx(math.log1p(3.0)) and short == 0.5
    with pytest.raises(ValueError):
        SampleRow("t", "h", ("o",), [0.0] * 4)
    with pytest.raises(ValueError):
        SampleRow("t", "h", ("o",), [0.0, 0.0, 1.0, float("nan"), 1.0])


def _row(host, *, unchanged=1.0, forgetting=0.0, retention=1.0, words=(0.7, 1.0), task="new",
         host_tasks=None, true=None):
    out = SampleRow(task, host, tuple(host_tasks or [f"t-{host}"]), [*words, unchanged, forgetting, retention])
    if true is not None:
        out.retention, out.forgetting = true
    return out


def test_simple_rule():
    rows = [_row("a", unchanged=0.9, forgetting=0.0, retention=1.01),
            _row("b", unchanged=1.0, forgetting=0.02, retention=1.05),     # unsafe: 2 % forgetting
            _row("c", unchanged=0.95, forgetting=0.005, retention=1.0)]
    assert simple_rule(rows).host_id == "c"
    rows[2].features[4] = 0.99
    assert simple_rule(rows) is None            # the best safe host must keep >= 100 % on the sample
    assert simple_rule([_row("b", forgetting=0.5)]) is None


# ---------------------------------------------------------------------------------------- 3. the model
def _training_rows():
    """Two hosts per task; the truth is the sample shifted: retention -0.03, forgetting +0.02."""
    rows = []
    for i, task in enumerate(["t1", "t2", "t3", "t4", "t5", "t6"]):
        for j, host in enumerate(["h1", "h2"]):
            ret, fg = 0.95 + 0.02 * i + 0.01 * j, 0.004 * (i + j)
            rows.append(_row(host, task=task, host_tasks=[f"o{j}"], unchanged=0.5 + 0.05 * i + 0.2 * j,
                             forgetting=fg, retention=ret, words=(0.5 + 0.1 * j, 0.3 + 0.1 * i),
                             true=(ret - 0.03, fg + 0.02)))
    return rows


def test_the_model_learns_the_correction_and_chooses_the_host_first(tmp_path):
    rows = _training_rows()
    model = SampleCorrectionModel().fit(rows, Holdout().folds(rows), run_mode="dummy")
    assert model.lam in model.lambdas and model.cv["folds"] == 6
    pred = model.predict(rows)
    assert pred[:, 0] == pytest.approx([r.sample_retention - 0.03 for r in rows], abs=1e-3)
    assert pred[:, 1] == pytest.approx([r.sample_forgetting + 0.02 for r in rows], abs=1e-3)
    # host first: the lowest predicted forgetting wins, whatever its retention
    choice = model.choose([_row("safe", forgetting=-0.02, retention=0.99, unchanged=0.6),
                           _row("fragile", forgetting=0.05, retention=1.2, unchanged=0.6)])
    assert choice.host_id == "safe"
    s_ret, s_fg = model.sigma
    expected = phi((0.99 - 0.03 - 0.98) / s_ret) * phi((0.01 - 0.0) / s_fg)
    assert choice.p_acceptable == pytest.approx(expected, rel=1e-3)
    assert choice.fuse == (expected >= 0.5)
    # persistence, with the run-mode and schema guards
    path = model.save(tmp_path / "sample_model.json")
    again = SampleCorrectionModel.load(path, expected_run_mode="dummy")
    assert again.predict(rows) == pytest.approx(pred)
    with pytest.raises(PreconditionError):
        SampleCorrectionModel.load(path, expected_run_mode="actual")
    payload = json.loads(path.read_text())
    with pytest.raises(PreconditionError):
        SampleCorrectionModel.from_dict({**payload, "features": list(SAMPLE_FEATURES[:4])})


def test_inputs_are_clipped_and_targets_required():
    rows = _training_rows()
    model = SampleCorrectionModel().fit(rows, Holdout().folds(rows), run_mode="dummy")
    far = _row("far", words=(1e6, 1e6))     # 'many SD out' cannot move the prediction beyond 3 SD
    near = _row("near", words=(1e3, 1e3))
    assert model.predict([far]) == pytest.approx(model.predict([near]))
    with pytest.raises(ValueError):
        SampleCorrectionModel().fit([_row("x", unchanged=0.2), _row("y", unchanged=0.9)], [], run_mode="dummy")


def test_both_roles_folds_leave_the_held_out_task_out_as_host():
    rows = [_row("h", task="a", host_tasks=["b"], true=(1, 0)), _row("h", task="b", host_tasks=["a"], true=(1, 0)),
            _row("h", task="c", host_tasks=["a"], true=(1, 0)), _row("h", task="c", host_tasks=["d"], true=(1, 0))]
    folds = {g: (train, test) for g, train, test in Holdout("both_roles").folds(rows)}
    train, test = folds["a"]
    assert [r.task_id for r in test] == ["a"] and all("a" not in r.host_tasks for r in train)


# ---------------------------------------------------------------------------------------- 4. config
def _cfg(**full_study):
    from amaun.config import load_config, resolve

    raw = load_config(ROOT / "configs" / "experiments" / "study2.yaml", config_root=ROOT / "configs",
                      overrides={"full_study": full_study} if full_study else None)
    return resolve(raw, run_mode="dummy", experiment_id="pytest-d042")


def test_config_switch():
    assert FullStudyConfig.from_config(_cfg(), lora_learning_rate=1e-4).fuse_step == "utility_network"
    full = FullStudyConfig.from_config(_cfg(fuse_step="sample_correction",
                                            sample_step={"examples": 16, "hosts": 3, "threshold": 0.6}),
                                       lora_learning_rate=1e-4)
    assert (full.fuse_step, full.sample_examples, full.sample_hosts, full.sample_threshold) == \
        ("sample_correction", 16, 3, 0.6)
    with pytest.raises(PreconditionError):
        FullStudyConfig.from_config(_cfg(fuse_step="guess"), lora_learning_rate=1e-4)
    policies = list(_cfg().section("full_study")["policies"]) + ["sample_rule"]
    with pytest.raises(PreconditionError):       # sample_rule needs the sample step
        FullStudyConfig.from_config(_cfg(policies=policies), lora_learning_rate=1e-4)
    assert "sample_rule" in FullStudyConfig.from_config(
        _cfg(policies=policies, fuse_step="sample_correction"), lora_learning_rate=1e-4).policies


# ---------------------------------------------------------------------------------------- 5. decide
class _Tracker:
    def __init__(self):
        self.logged = []

    def log_decision(self, **kw):
        self.logged.append(kw)


class _Runner:
    def _build_contexts(self, task_id, task_index, temp_delta, candidates):
        return {e.adapter_id: e.adapter_id for e in candidates}

    class extractor:          # noqa: N801
        @staticmethod
        def extract(ctx):
            return FeatureVector(["semantic.d_task_sq"], [1.0])


def _entry(adapter_id, tasks):
    return types.SimpleNamespace(adapter_id=adapter_id, delta=f"delta-{adapter_id}",
                                 metadata=types.SimpleNamespace(tasks_served=list(tasks)))


def _stub(*, fuse_step="sample_correction", model=None, rows=None):
    stub = types.SimpleNamespace()
    stub.full = types.SimpleNamespace(fuse_step=fuse_step, equivalence=criteria.EQUIVALENCE,
                                      forgetting=criteria.FORGETTING, sample_examples=2, sample_hosts=None)
    stub.cfg = types.SimpleNamespace(get=lambda key, default=None: default,
                                     run_mode=types.SimpleNamespace(value="dummy"))
    stub.models = {"amaun": None, "amaun_v0": None}
    stub.reuse_gate = None
    stub.sample_model = model
    stub.tracker = _Tracker()
    stub.runner = _Runner()
    stub._family = FullStudy._family
    stub.interval_scale = lambda task: False
    stub.probes = lambda task_id, candidates: {
        "backbone": {"loss": 2.0, "score": 0.1},
        "candidates": {e.adapter_id: {"loss": 1.0, "score": 0.9} for e in candidates}, "gate_features": {}}

    def sample(task_id, temp_delta, candidates, probes):
        if rows is None:
            raise AssertionError("the registered fuse step must not sample")
        return rows, {r.host_id: (f"fused-{r.host_id}", {"wall_seconds": 0.0}) for r in rows}
    stub._sample_candidates = sample
    return stub


def _identity_model(sigma=(0.02, 0.01)):
    """No correction: the prediction is the sample itself."""
    return SampleCorrectionModel(keep=[True] * 5, mu=[0.0] * 5, sd=[1.0] * 5, weights=[[0.0, 0.0]] * 5,
                                 intercept=[0.0, 0.0], sigma=list(sigma), lam=1.0, run_mode="dummy")


def _decide(stub, policies=("amaun", "sample_rule")):
    entries = [_entry("A", ["ta"]), _entry("B", ["tb"])]
    return FullStudy.decide(stub, task_id="new", task_index=1, temp_delta="temp", candidates=entries,
                            policies=list(policies), log_as="pytest")


def test_decide_fuses_into_the_robust_host():
    rows = [_row("A", unchanged=0.2, forgetting=0.08, retention=1.05),     # fragile
            _row("B", unchanged=1.0, forgetting=0.0, retention=1.02)]      # robust
    out = _decide(_stub(model=_identity_model(), rows=rows))
    amaun = out["decisions"]["amaun"]
    assert amaun["option"] == "FUSE:B" and amaun["fuse_step"] == "sample_correction"
    assert out["decisions"]["sample_rule"]["option"] == "FUSE:B"
    choice = out["sample"]["choice"]
    assert choice["host_id"] == "B"
    assert choice["p_acceptable"] == pytest.approx(phi(2.0) * phi(1.0))
    assert set(out["sampled_fusions"]) == {"A", "B"} and out["timing"]["n_sampled_hosts"] == 2
    json.dumps({k: v for k, v in out.items() if k != "sampled_fusions"})     # the rest is JSON


def test_decide_creates_when_the_sample_says_the_new_task_drops():
    rows = [_row("A", forgetting=0.08), _row("B", forgetting=0.0, retention=0.90)]
    out = _decide(_stub(model=_identity_model(), rows=rows))
    assert out["decisions"]["amaun"]["option"] == criteria.CREATE
    assert out["decisions"]["sample_rule"]["option"] == criteria.CREATE


def test_decide_without_a_fitted_model_falls_back_and_registered_step_never_samples():
    rows = [_row("B")]
    out = _decide(_stub(model=None, rows=rows))
    assert "sample-correction model not fitted" in out["decisions"]["amaun"]["fallback"]
    out = _decide(_stub(fuse_step="utility_network", rows=None), policies=("amaun",))
    assert "utility network not fitted" in out["decisions"]["amaun"]["fallback"]
    assert out["sample"] is None and out["sampled_fusions"] == {}


# ---------------------------------------------------------------------------------------- 6. sampling
def test_sample_candidates_measures_the_five_features(monkeypatch):
    monkeypatch.setattr(fs, "cleanup", lambda device: None)
    scores = {("fused", "new"): 0.9, ("temp", "new"): 1.0, ("alone", "ta"): 0.8, ("fused", "ta"): 0.6}
    answers = {("alone", "ta"): ["pos", "neg"], ("fused", "ta"): ["pos", "a long answer"]}
    stub = types.SimpleNamespace(
        full=types.SimpleNamespace(sample_examples=2, sample_hosts=None), selected="variant",
        tasks={"new": None, "ta": None, "tb": None}, backbone=types.SimpleNamespace(device="cpu"),
        interval_scale=lambda task: False)
    fused_calls = []

    def fuse(variant, entry, temp, task_id, fused_id):
        fused_calls.append(fused_id)
        return "fused-delta", {"wall_seconds": 0.0}

    def kind(delta):
        return {"fused-delta": "fused", "temp": "temp"}.get(delta, "alone")

    stub._fuse_with = fuse
    stub._measure = lambda delta, task, *, split, n, label: {
        "primary_score": scores[(kind(delta), task)], "key": (kind(delta), task), "n": n, "split": split}
    stub._record_answers = lambda record: answers[record["key"]]
    rows, fused = FullStudy._sample_candidates(stub, "new", "temp", [_entry("A", ["ta"])],
                                               {"candidates": {"A": {"loss": 1.0}}, "backbone": {"loss": 2.0}})
    (row,) = rows
    assert fused_calls == ["sample-new-into-A"] and set(fused) == {"A"}
    assert row.features == pytest.approx([*host_features(["pos", "neg"]), 0.5, 0.25, 0.9])
    # sample_hosts: only the best by probe-loss gain is fused
    stub.full.sample_hosts = 1
    fused_calls.clear()
    probes = {"candidates": {"A": {"loss": 1.5}, "B": {"loss": 0.5}}, "backbone": {"loss": 2.0}}
    scores.update({("alone", "tb"): 0.8, ("fused", "tb"): 0.8})
    answers.update({("alone", "tb"): ["x"], ("fused", "tb"): ["x"]})
    rows, _ = FullStudy._sample_candidates(stub, "new", "temp", [_entry("A", ["ta"]), _entry("B", ["tb"])], probes)
    assert [r.host_id for r in rows] == ["B"] and fused_calls == ["sample-new-into-B"]


def test_phase3_training_rows_from_stored_predictions(tmp_path):
    from amaun.continual.full_study import _safe

    def write(label, rows):
        with (tmp_path / f"{_safe(label)}.jsonl").open("w") as fh:
            for i, (pred, score) in enumerate(rows):
                fh.write(json.dumps({"example_id": f"e{i}", "prediction": pred, "scores": {"exact_match": score}}) + "\n")

    write("sup:seed-n-into-seed-o:new:tn", [("a", 1.0), ("b", 1.0), ("c", 0.0), ("d", 1.0)])
    write("standalone:val:seed-n", [("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", 1.0)])
    write("sup:seed-n-into-seed-o:old:to", [("x", 1.0), ("y", 0.0), ("z", 1.0), ("w", 1.0)])
    write("standalone:val:seed-o", [("x", 1.0), ("y", 1.0), ("z", 1.0), ("q", 1.0)])
    stub = types.SimpleNamespace(
        predictions_dir=tmp_path, cfg=types.SimpleNamespace(seed=1234),
        full=types.SimpleNamespace(sample_examples=2),
        tasks={"tn": types.SimpleNamespace(primary_score="exact_match"),
               "to": types.SimpleNamespace(primary_score="exact_match")})
    stub._read_predictions = types.MethodType(FullStudy._read_predictions, stub)
    stub._first_predictions = types.MethodType(FullStudy._first_predictions, stub)
    stub._sample_split = types.MethodType(FullStudy._sample_split, stub)
    stub.selected = types.SimpleNamespace(name="S-e")
    stub.tasks["tx"] = types.SimpleNamespace(primary_score="exact_match")
    m = {"new_adapter": "seed-n", "old_adapter": "seed-o", "new_task": "tn", "old_task": "to",
         "measured_validation": {}}
    missing = {**m, "old_adapter": "seed-missing"}
    # A Phase 2 pair: the cache served Phase 2's measurement, stored under its sel-<variant> label.
    write("sel-S-e:seed-o-into-seed-n:new:to", [("x", 1.0), ("y", 1.0), ("z", 1.0), ("w", 1.0)])
    write("sel-S-e:seed-o-into-seed-n:old:tn", [("a", 1.0), ("b", 0.0), ("c", 1.0), ("d", 1.0)])
    sel = {**m, "new_adapter": "seed-o", "old_adapter": "seed-n", "new_task": "to", "old_task": "tn"}
    # A fused host (seed-n into seed-o): its own outputs are the seed pair's fused outputs.
    write("standalone:val:seed-x", [("p", 1.0), ("q", 1.0), ("r", 1.0), ("s", 1.0)])
    fh = "supf:seed-x-into-host-seed-n-into-seed-o"
    write(f"{fh}:new:tx", [("p", 1.0), ("q", 1.0), ("r", 1.0), ("s", 0.0)])
    write(f"{fh}:old:to", [("x", 1.0), ("y", 0.0), ("z", 1.0), ("w", 1.0)])
    write(f"{fh}:old:tn", [("a", 1.0), ("b", 1.0), ("c", 0.0), ("d", 1.0)])
    fused_host = {"new_adapter": "seed-x", "old_adapter": "host-seed-n-into-seed-o", "new_task": "tx",
                  "old_task": "to", "old_tasks": ["to", "tn"], "fused_host": {"merged": "seed-n", "into": "seed-o"},
                  "measured_validation": {}}
    rows, skipped = FullStudy._sample_training_rows(stub, [m, missing, sel, fused_host])
    assert [r.task_id for r in rows] == ["tn", "to", "tx"] and len(skipped) == 1
    assert rows[2].host_tasks == ("to", "tn")
    row = rows[0]
    sample_new, rest_new = FullStudy._sample_split(stub, "tn", ["e0", "e1", "e2", "e3"])
    fused_new = {"e0": 1.0, "e1": 1.0, "e2": 0.0, "e3": 1.0}
    assert row.sample_retention == pytest.approx(sum(fused_new[i] for i in sample_new) / 2)
    assert row.retention == pytest.approx(sum(fused_new[i] for i in rest_new) / 2)
    sample_old, rest_old = FullStudy._sample_split(stub, "to", ["e0", "e1", "e2", "e3"])
    fused_old = {"e0": 1.0, "e1": 0.0, "e2": 1.0, "e3": 1.0}     # the host alone scores 1.0 on all four
    assert row.sample_forgetting == pytest.approx(1.0 - sum(fused_old[i] for i in sample_old) / len(sample_old))
    assert row.forgetting == pytest.approx(1.0 - sum(fused_old[i] for i in rest_old) / len(rest_old))
    assert row.host_tasks == ("to",)


# ---------------------------------------------------------------------------------------- 7. reuse
def test_phase5_and_streams_reuse_the_sampled_fusion():
    measure = inspect.getsource(FullStudy._measure_option)
    assert 'getattr(self, "_sampled_fusions", None)' in measure and "sampled.pop(candidate_id)" in measure
    task = inspect.getsource(FullStudy.phase5_task)
    assert 'decided.pop("sampled_fusions"' in task and '"sample": decided["sample"]' in task
    stream = inspect.getsource(sequential_stream.run_stream)
    assert 'decided.get("sampled_fusions")' in stream and 'decision["prebuilt"] = ' in stream
