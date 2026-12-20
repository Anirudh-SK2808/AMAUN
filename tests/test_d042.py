"""D-042: v0's constant features get z = 0, and AMAUN's fuse step decides from a sample of each fused host
(a learned forgetting model chooses the host; the new task is checked on that host's own sample)."""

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
from amaun.manager.sample_utility import (SAMPLE_FEATURES, ForgettingModel, SampleRow, host_features, p_acceptable,
                                          phi, retention_check, simple_rule_host, unchanged_share)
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
    assert len(SAMPLE_FEATURES) == 4
    with pytest.raises(ValueError):
        SampleRow("t", "h", ("o",), [0.0] * 5)
    with pytest.raises(ValueError):
        SampleRow("t", "h", ("o",), [0.0, 0.0, 1.0, float("nan")])


def test_retention_check_uses_the_samples_own_uncertainty():
    same = retention_check([1.0, 0.0] * 32, [1.0, 0.0] * 32)
    assert same["retention"] == pytest.approx(1.0) and same["se"] == pytest.approx(1e-4)     # no difference at all
    assert same["p_retention_ok"] == pytest.approx(1.0)
    drop = retention_check([1.0] * 54 + [0.0] * 10, [1.0] * 64)                               # 84 % kept
    assert drop["retention"] == pytest.approx(54 / 64) and drop["p_retention_ok"] < 0.01
    assert drop == retention_check([1.0] * 54 + [0.0] * 10, [1.0] * 64)                       # seeded
    gain = retention_check([0.5] * 8, [0.6] * 8, [0.1] * 8)                                   # D-027 gain retention
    assert gain["retention"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        retention_check([1.0], [1.0, 1.0])
    assert p_acceptable(0.8, 0.5) == pytest.approx(0.4)


def _row(host, *, unchanged=1.0, forgetting=0.0, words=(0.7, 1.0), task="new", host_tasks=None, true=None):
    out = SampleRow(task, host, tuple(host_tasks or [f"t-{host}"]), [*words, unchanged, forgetting])
    out.forgetting = true
    return out


def test_simple_rule_host():
    rows = [_row("a", unchanged=0.9, forgetting=0.0), _row("b", unchanged=1.0, forgetting=0.02),   # b unsafe
            _row("c", unchanged=0.95, forgetting=0.005)]
    assert simple_rule_host(rows).host_id == "c"
    assert simple_rule_host([_row("b", forgetting=0.5)]) is None


# ---------------------------------------------------------------------------------------- 3. the model
def _training_rows():
    """Fragile hosts (answers change, sample forgetting > 0) forget beyond the bar on the remaining
    examples; robust ones do not."""
    rows = []
    for i, task in enumerate(["t1", "t2", "t3", "t4", "t5", "t6"]):
        for j, host in enumerate(["robust", "fragile", "mid"]):
            unchanged = (0.95, 0.4, 0.7)[j] + 0.01 * i
            sample_fg = (0.0, 0.06, 0.02)[j] + 0.002 * i
            true = (0.0, 0.08, 0.005 if i % 2 else 0.03)[j]
            rows.append(_row(host, task=task, host_tasks=[f"o{j}"], unchanged=unchanged, forgetting=sample_fg,
                             words=((0.7, 2.5, 1.5)[j] + 0.01 * i, (1.0, 0.0, 0.5)[j]), true=true))
    return rows


def test_the_forgetting_model_ranks_robust_hosts_first(tmp_path):
    rows = _training_rows()
    model = ForgettingModel().fit(rows, Holdout().folds(rows), run_mode="dummy")
    assert model.lam in model.lambdas and model.cv["folds"] == 6
    assert model.cv["brier"][model.lam] < model.cv["brier_base_rate"]
    p = dict(zip([r.host_id for r in rows[:3]], model.p_forgetting_ok(rows[:3])))
    assert p["robust"] > 0.5 > p["fragile"]
    best, prob = model.choose([_row("x", unchanged=0.4, forgetting=0.07, words=(2.5, 0.0)),
                               _row("y", unchanged=0.97, forgetting=0.0)])
    assert best.host_id == "y" and prob == pytest.approx(max(model.p_forgetting_ok([best])))
    path = model.save(tmp_path / "sample_model.json")
    again = ForgettingModel.load(path, expected_run_mode="dummy")
    assert again.p_forgetting_ok(rows) == pytest.approx(model.p_forgetting_ok(rows))
    with pytest.raises(PreconditionError):
        ForgettingModel.load(path, expected_run_mode="actual")
    payload = json.loads(path.read_text())
    with pytest.raises(PreconditionError):
        ForgettingModel.from_dict({**payload, "features": list(SAMPLE_FEATURES[:3])})


def test_the_model_needs_both_outcomes_and_clips_inputs():
    rows = _training_rows()
    model = ForgettingModel().fit(rows, Holdout().folds(rows), run_mode="dummy")
    far, near = _row("far", words=(1e6, 1e6)), _row("near", words=(1e3, 1e3))
    assert model.p_forgetting_ok([far]) == pytest.approx(model.p_forgetting_ok([near]))
    with pytest.raises(PreconditionError):            # every row on one side of the bar
        ForgettingModel().fit([_row(h, unchanged=u, true=0.0) for h, u in zip("abcd", (0.1, 0.5, 0.7, 0.9))], [],
                              run_mode="dummy")
    with pytest.raises(ValueError):
        ForgettingModel().fit([_row(h, unchanged=u) for h, u in zip("abcd", (0.1, 0.5, 0.7, 0.9))], [], run_mode="dummy")


def test_both_roles_folds_leave_the_held_out_task_out_as_host():
    rows = [_row("h", task="a", host_tasks=["b"], true=0.0), _row("h", task="b", host_tasks=["a"], true=0.0),
            _row("h", task="c", host_tasks=["a"], true=0.0), _row("h", task="c", host_tasks=["d"], true=0.0)]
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
                                            sample_step={"examples": 16, "new_task_examples": 64, "hosts": 3,
                                                         "threshold": 0.6, "bootstrap": 100}),
                                       lora_learning_rate=1e-4)
    assert (full.fuse_step, full.sample_examples, full.sample_new_examples, full.sample_hosts, full.sample_threshold,
            full.sample_bootstrap) == ("sample_correction", 16, 64, 3, 0.6, 100)
    defaults = FullStudyConfig.from_config(_cfg(fuse_step="sample_correction"), lora_learning_rate=1e-4)
    assert (defaults.sample_examples, defaults.sample_new_examples, defaults.sample_threshold) == (32, 128, 0.5)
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


class _FixedModel:
    """P(forgetting ok) by host id."""

    def __init__(self, p):
        self.p = p

    def choose(self, rows):
        best = max(rows, key=lambda r: (self.p[r.host_id], r.host_id))
        return best, self.p[best.host_id]


def _stub(*, fuse_step="sample_correction", model=None, rows=None, retention=None):
    stub = types.SimpleNamespace()
    stub.full = types.SimpleNamespace(fuse_step=fuse_step, equivalence=criteria.EQUIVALENCE,
                                      forgetting=criteria.FORGETTING, sample_examples=2, sample_new_examples=4,
                                      sample_hosts=None, sample_threshold=0.5)
    stub.cfg = types.SimpleNamespace(get=lambda key, default=None: default,
                                     run_mode=types.SimpleNamespace(value="dummy"), seed=1)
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
    stub.checked = []

    def sample(task_id, temp_delta, candidates, probes):
        if rows is None:
            raise AssertionError("the registered fuse step must not sample")
        return rows, {r.host_id: (f"fused-{r.host_id}", {"wall_seconds": 0.0}) for r in rows}

    def new_task(task_id, temp_delta, host, fused):
        stub.checked.append(host)
        r, se = retention[host]
        return {"host_id": host, "retention": r, "se": se, "p_retention_ok": phi((r - 0.98) / se), "examples": 4}
    stub._sample_candidates = sample
    stub._new_task_check = new_task
    return stub


def _decide(stub, policies=("amaun", "sample_rule")):
    entries = [_entry("A", ["ta"]), _entry("B", ["tb"])]
    return FullStudy.decide(stub, task_id="new", task_index=1, temp_delta="temp", candidates=entries,
                            policies=list(policies), log_as="pytest")


ROWS = [_row("A", unchanged=0.2, forgetting=0.08), _row("B", unchanged=1.0, forgetting=0.0)]


def test_decide_fuses_into_the_robust_host_when_the_new_task_holds():
    stub = _stub(model=_FixedModel({"A": 0.1, "B": 0.9}), rows=ROWS, retention={"B": (1.02, 0.02)})
    out = _decide(stub)
    amaun = out["decisions"]["amaun"]
    assert amaun["option"] == "FUSE:B" and amaun["fuse_step"] == "sample_correction"
    assert out["decisions"]["sample_rule"]["option"] == "FUSE:B"
    choice = out["sample"]["choice"]
    assert choice["host_id"] == "B" and choice["p_acceptable"] == pytest.approx(0.9 * phi(2.0))
    assert stub.checked == ["B"]               # the new task is sampled on the chosen host only, once
    assert set(out["sampled_fusions"]) == {"A", "B"} and out["timing"]["n_sampled_hosts"] == 2
    json.dumps({k: v for k, v in out.items() if k != "sampled_fusions"})     # the rest is JSON


def test_decide_creates_when_the_new_task_drops_on_the_chosen_host():
    stub = _stub(model=_FixedModel({"A": 0.1, "B": 0.9}), rows=ROWS, retention={"B": (0.93, 0.02)})
    out = _decide(stub)
    assert out["decisions"]["amaun"]["option"] == criteria.CREATE
    assert out["decisions"]["sample_rule"]["option"] == criteria.CREATE       # retention < 100 %


def test_the_rule_and_the_model_can_pick_different_hosts():
    stub = _stub(model=_FixedModel({"A": 0.95, "B": 0.9}), rows=[_row("A", unchanged=0.9, forgetting=0.0),
                                                                    _row("B", unchanged=1.0, forgetting=0.0)],
                 retention={"A": (1.03, 0.01), "B": (1.01, 0.01)})
    out = _decide(stub)
    assert out["decisions"]["amaun"]["option"] == "FUSE:A"
    assert out["decisions"]["sample_rule"]["option"] == "FUSE:B"      # fewest changed answers
    assert sorted(stub.checked) == ["A", "B"]


def test_decide_without_a_fitted_model_falls_back_and_registered_step_never_samples():
    out = _decide(_stub(model=None, rows=ROWS, retention={"B": (1.0, 0.01)}))
    assert "sample-correction model not fitted" in out["decisions"]["amaun"]["fallback"]
    out = _decide(_stub(fuse_step="utility_network", rows=None), policies=("amaun",))
    assert "utility network not fitted" in out["decisions"]["amaun"]["fallback"]
    assert out["sample"] is None and out["sampled_fusions"] == {}


# ---------------------------------------------------------------------------------------- 6. sampling
def test_sample_candidates_measures_the_four_features(monkeypatch):
    monkeypatch.setattr(fs, "cleanup", lambda device: None)
    scores = {("alone", "ta"): 0.8, ("fused", "ta"): 0.6}
    answers = {("alone", "ta"): ["pos", "neg"], ("fused", "ta"): ["pos", "a long answer"]}
    stub = types.SimpleNamespace(
        full=types.SimpleNamespace(sample_examples=2, sample_hosts=None), selected="variant",
        tasks={"new": None, "ta": None, "tb": None}, backbone=types.SimpleNamespace(device="cpu"),
        interval_scale=lambda task: False)
    fused_calls, measured = [], []

    def fuse(variant, entry, temp, task_id, fused_id):
        fused_calls.append(fused_id)
        return "fused-delta", {"wall_seconds": 0.0}

    def kind(delta):
        return {"fused-delta": "fused", "temp": "temp"}.get(delta, "alone")

    def measure(delta, task, *, split, n, label):
        measured.append((kind(delta), task))
        return {"primary_score": scores[(kind(delta), task)], "key": (kind(delta), task)}

    stub._fuse_with, stub._measure = fuse, measure
    stub._record_answers = lambda record: answers[record["key"]]
    rows, fused = FullStudy._sample_candidates(stub, "new", "temp", [_entry("A", ["ta"])],
                                               {"candidates": {"A": {"loss": 1.0}}, "backbone": {"loss": 2.0}})
    (row,) = rows
    assert fused_calls == ["sample-new-into-A"] and set(fused) == {"A"}
    assert row.features == pytest.approx([*host_features(["pos", "neg"]), 0.5, 0.25])
    assert all(task != "new" for _, task in measured)          # no new-task sample for every host
    stub.full.sample_hosts = 1                                 # only the best by probe-loss gain is fused
    fused_calls.clear()
    probes = {"candidates": {"A": {"loss": 1.5}, "B": {"loss": 0.5}}, "backbone": {"loss": 2.0}}
    scores.update({("alone", "tb"): 0.8, ("fused", "tb"): 0.8})
    answers.update({("alone", "tb"): ["x"], ("fused", "tb"): ["x"]})
    rows, _ = FullStudy._sample_candidates(stub, "new", "temp", [_entry("A", ["ta"]), _entry("B", ["tb"])], probes)
    assert [r.host_id for r in rows] == ["B"] and fused_calls == ["sample-new-into-B"]


def test_new_task_check_measures_the_chosen_host_on_its_own_sample():
    calls = []
    per = {"fused": [1.0, 1.0, 0.0, 1.0], "temp": [1.0, 1.0, 1.0, 1.0]}
    stub = types.SimpleNamespace(full=types.SimpleNamespace(sample_new_examples=4, sample_bootstrap=50,
                                                            equivalence=criteria.EQUIVALENCE),
                                 cfg=types.SimpleNamespace(seed=1), interval_scale=lambda task: False)

    def measure(delta, task, *, split, n, label):
        calls.append((delta, task, split, n))
        return {"per_example_primary": per["fused" if delta == "F" else "temp"]}
    stub._measure = measure
    out = FullStudy._new_task_check(stub, "new", "temp", "B", "F")
    assert out["host_id"] == "B" and out["retention"] == pytest.approx(0.75) and out["examples"] == 4
    assert {c[3] for c in calls} == {4} and {c[2] for c in calls} == {fs.SplitName.SUPPORT}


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
        tasks={t: types.SimpleNamespace(primary_score="exact_match") for t in ("tn", "to", "tx")})
    for name in ("_read_predictions", "_first_predictions", "_sample_split"):
        setattr(stub, name, types.MethodType(getattr(FullStudy, name), stub))
    stub.selected = types.SimpleNamespace(name="S-e")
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
    _, rest_new = FullStudy._sample_split(stub, "tn", ["e0", "e1", "e2", "e3"])
    fused_new = {"e0": 1.0, "e1": 1.0, "e2": 0.0, "e3": 1.0}
    assert row.retention == pytest.approx(sum(fused_new[i] for i in rest_new) / 2)
    sample_old, rest_old = FullStudy._sample_split(stub, "to", ["e0", "e1", "e2", "e3"])
    fused_old = {"e0": 1.0, "e1": 0.0, "e2": 1.0, "e3": 1.0}     # the host alone scores 1.0 on all four
    assert row.sample_forgetting == pytest.approx(1.0 - sum(fused_old[i] for i in sample_old) / len(sample_old))
    assert row.forgetting == pytest.approx(1.0 - sum(fused_old[i] for i in rest_old) / len(rest_old))
    assert row.host_tasks == ("to",) and len(row.features) == 4


# ---------------------------------------------------------------------------------------- 7. reuse
def test_phase5_and_streams_reuse_the_sampled_fusion():
    measure = inspect.getsource(FullStudy._measure_option)
    assert 'getattr(self, "_sampled_fusions", None)' in measure and "sampled.pop(candidate_id)" in measure
    task = inspect.getsource(FullStudy.phase5_task)
    assert 'decided.pop("sampled_fusions"' in task and '"sample": decided["sample"]' in task
    stream = inspect.getsource(sequential_stream.run_stream)
    assert 'decided.get("sampled_fusions")' in stream and 'decision["prebuilt"] = ' in stream
