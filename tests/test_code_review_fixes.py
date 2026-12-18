"""The fixes from code_review.md (2026-12-18), each against the defect it describes: a re-compressed
adapter crashed the stream (#1), the gradient probe had no memory rule (#3), the both-roles holdout
leaked a fused host's second task (#5), stream adapters lost their merge count (#2), the baselines
measured longform forgetting differently (#7), the gate draws defaulted to CREATE (#9), federated
fusion read other clients' rows and logged one round several times (#10), a 0.0 distance sorted last
(#6), actual runs could start without a backbone (#11), training left input-gradient hooks behind
(#12), and every measurement rewrote the whole checkpoint (#13).  Plus the 3A caching: capped
streams start from their uncapped twin, and compress_val's measured fusion is the one executed."""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.continual.sequential_stream import compress_pair, compressed_id, run_stream
from amaun.continual.study2 import Study2, pair_distance
from amaun.continual.full_study import FullStudy
from amaun.data.splits import SplitName
from amaun.manager.utility_cv import Holdout
from tests.conftest import make_delta, make_metadata

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# #1 compressed ids, and a stub study around the real run_stream (#1, #2, 3A)
# --------------------------------------------------------------------------------------

def test_compressed_ids_have_no_plus_and_pairs_parse_against_stored_ids():
    assert "+" not in compressed_id("random_amaun_v2_cap_8", 17)
    ids = ["seed-sum", "seed-qa", "stream-old-compressed-03-seed-a+seed-b"]
    assert compress_pair("seed-sum+seed-qa", ids) == ("seed-sum", "seed-qa")
    assert compress_pair("stream-old-compressed-03-seed-a+seed-b+seed-sum", ids) == \
        ("stream-old-compressed-03-seed-a+seed-b", "seed-sum")
    with pytest.raises(ValueError):
        compress_pair("seed-sum+missing", ids)


class _Ckpt:
    def __init__(self):
        self.units: dict = {}

    def unit(self, key):
        return copy.deepcopy(self.units.get(key))

    def has_unit(self, key):
        return key in self.units

    def save_unit(self, key, value, *, elapsed=None):
        self.units[key] = copy.deepcopy(value)


class _StubStudy:
    """The parts of a Study 2 run_stream touches; scores are a fixed function of (adapter, task)."""

    def __init__(self, tmp_path: Path, tasks: list[str], compress_plan: dict[int, str] | None = None):
        self.full = SimpleNamespace(stream={"order": tasks, "reevaluate_all_each_step": False})
        self.ckpt = _Ckpt()
        self.tracker = SimpleNamespace(paths=SimpleNamespace(adapters=str(tmp_path)))
        self.runner = SimpleNamespace(ensure_representation=lambda t: None, repository=None)
        self.seed_by_task = {t: f"seed-{t}" for t in tasks}
        self._entries = {f"seed-{t}": AdapterEntry(delta=make_delta(i, f"seed-{t}"),
                                                   metadata=make_metadata(f"seed-{t}", tasks_served=[t]))
                         for i, t in enumerate(tasks)}
        self.repository = SimpleNamespace(retrieve=lambda adapter_id: self._entries[adapter_id])
        self.tasks = {t: SimpleNamespace(primary_score="rougeL") for t in tasks}
        self.stream_test_engine = "hf_stream"
        self.selected = "selected"
        self.backbone = SimpleNamespace(device="cpu")
        self.compress_plan = compress_plan or {}
        self.fusions: list[str] = []

    def _measure(self, delta, task_id, *, split, n, label, engine=None):
        key = (delta.content_hash() if delta is not None else "backbone") + task_id
        return {"primary_score": (sum(map(ord, key)) % 97) / 100}

    def _examples(self, kind, task_id):
        return 4

    def _elapsed(self):
        return 0.0

    def scoring_label(self, engine):
        return engine

    def _fuse_with(self, selected, old, new_delta, task_id, fused_id):
        self.fusions.append(fused_id)
        layers = {k: dataclasses.replace(v, A=v.A + new_delta.layers[k].A) for k, v in old.delta.layers.items()}
        return AdapterDelta(layers=layers, adapter_id=fused_id), {"wall_seconds": 0.0, "stored_bytes": 0,
                                                                   "alpha_summary": {}}

    def compress_val_decision(self, *, task_id, index, own_delta, entries, name):
        ids = [e.adapter_id for e in entries]
        plan = self.compress_plan.get(index)
        if plan is None:
            return {"option": criteria.BACKBONE, "reason": "stub"}
        keep, merged = [i for i in ids if i.startswith(plan[0])][0], [i for i in ids if i.startswith(plan[1])][0]
        option = f"{criteria.COMPRESS}:{keep}+{merged}"
        by_id = {e.adapter_id: e for e in entries}
        fused, record = self._fuse_with(self.selected, by_id[keep], by_id[merged].delta, task_id, f"cval-{index}")
        return {"option": option, "reason": "stub", "prebuilt": {"option": option, "delta": fused, "fusion": record}}


TASKS = ["t0", "t1", "t2", "t3", "t4", "t5"]


def test_a_compressed_adapter_can_be_compressed_again_and_merge_counts_follow(tmp_path):
    # Cap 2: step 2 compresses the two seeds; step 3 compresses that result with t2's adapter.
    study = _StubStudy(tmp_path, TASKS[:5], compress_plan={2: ("seed-t0", "seed-t1"),
                                                            3: ("stream-", "seed-t2")})
    result = run_stream(study, policy="compress_val", cap=2, name="random_compress_val_cap_2", order=TASKS[:5])
    events = result["compression_events"]
    assert [e["step"] for e in events] == [2, 3]
    assert events[1]["kept"] == compressed_id("random_compress_val_cap_2", 2)
    final = {i["adapter_id"]: i for i in result["final_repository"]}
    twice = final[compressed_id("random_compress_val_cap_2", 3)]
    assert twice["merge_count"] == 2                      # (0 + 0 + 1) + 0 + 1, as the repository counts
    assert sorted(twice["tasks_served"]) == ["t0", "t1", "t2"]
    # 3A: the stream executed compress_val's measured fusions; it fused nothing itself.
    assert study.fusions == ["cval-2", "cval-3"]


def test_a_capped_stream_started_from_its_uncapped_twin_equals_one_run_whole(tmp_path):
    order = TASKS
    whole = _StubStudy(tmp_path / "whole", order)
    alone = run_stream(whole, policy="always_separate", cap=3, name="r_always_separate_cap_3", order=order)

    forked = _StubStudy(tmp_path / "forked", order)
    run_stream(forked, policy="always_separate", cap=None, name="r_always_separate_no_cap", order=order,
               fork_into=[("r_always_separate_cap_3", 3)])
    start = forked.ckpt.unit("P6:r_always_separate_cap_3:state")
    assert start["fork_step"] == 3 and start["forked_from"] == "r_always_separate_no_cap"
    capped = run_stream(forked, policy="always_separate", cap=3, name="r_always_separate_cap_3", order=order)
    assert capped["fork_step"] == 3
    for key in ("final_scores", "arrival_scores", "forgetting", "decision_counts", "final_repository_size"):
        assert capped[key] == alone[key], key
    assert [d["executed"] for d in capped["decisions"].values()] == \
        [d["executed"] for d in alone["decisions"].values()]


def test_no_fork_when_its_point_passed_before_this_session(tmp_path):
    order = TASKS
    study = _StubStudy(tmp_path, order)
    run_stream(study, policy="always_separate", cap=None, name="u", order=order[:4])     # an older run
    state = study.ckpt.unit("P6:u:state")
    assert state["step"] == 4
    run_stream(study, policy="always_separate", cap=None, name="u", order=order, fork_into=[("c", 2)])
    assert not study.ckpt.has_unit("P6:c:state")          # the cap bound at step 2, before this session


# --------------------------------------------------------------------------------------
# #3 the gradient probe's memory rule
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"])
def test_the_gradient_probe_gives_the_same_gradients_with_the_memory_rule(name):
    from amaun.features.extractor import probe_gradients
    from tests.test_output_loss import _batch, _delta, _lora
    backbone, model = _lora(name)
    delta = _delta(model, seed=21)
    batch = _batch(backbone)
    torch.manual_seed(0)
    plain = probe_gradients(model, delta, batch, backbone.device)
    torch.manual_seed(0)
    ruled = probe_gradients(model, delta, batch, backbone.device, gradient_checkpointing=True, loss_chunk=3)
    assert plain.keys() == ruled.keys() and plain
    for key in plain:
        assert torch.allclose(plain[key], ruled[key], atol=1e-6, rtol=1e-4), key
    assert not backbone.model.is_gradient_checkpointing


def test_study2_switches_the_probe_rule_on_and_adds_the_probe_preflight():
    from amaun.continual.decision_study import DecisionStudy
    assert DecisionStudy._extra_preflight_checks(SimpleNamespace()) == ()
    assert Study2._extra_preflight_checks(SimpleNamespace()) == ("probe_step", "eval_loss_step")
    runner_source = (ROOT / "src/amaun/continual/runner.py").read_text()
    assert "self.probe_checkpointing = False" in runner_source and "self.probe_loss_chunk: int | None = None" in runner_source


# --------------------------------------------------------------------------------------
# #5 both-roles holdout, #9 gate draws, #6 pair distance
# --------------------------------------------------------------------------------------

def test_both_roles_holdout_drops_a_fused_host_serving_the_held_out_task_second():
    from amaun.features.base import FeatureVector
    from amaun.manager.targets import SupervisionExample
    vector = FeatureVector(names=["a"], values=[0.5], family_slices={"semantic": (0, 1)})
    targets = {"primary_score": 1.0, "forgetting": 0.0, "confidence": 0.5, "memory": 1.0, "communication": 1.0,
               "long_term_loss": 1.0}

    def example(new, hosts):
        return SupervisionExample(candidate_id="h", task_id=new, features=vector, targets=targets, proxy=False,
                                  proxy_steps=None, beneficial=True, host_task=hosts[0], host_tasks=tuple(hosts))
    examples = [example("qa", ["sum", "instr"]), example("instr", ["sum"]), example("sum", ["qa"]),
                example("dialog", ["sum", "qa"])]
    for held_out, train, _test in Holdout("both_roles").folds(examples):
        assert all(held_out not in e.all_host_tasks() and e.task_id != held_out for e in train), held_out
    folds = {h: train for h, train, _ in Holdout("both_roles").folds(examples)}
    assert example("qa", ["sum", "instr"]).task_id not in [e.task_id for e in folds["instr"]]


def test_gate_draws_take_fuse_from_the_utilities_when_the_main_decision_stopped_early():
    pool, n = 8, 4
    stub = SimpleNamespace(
        full=SimpleNamespace(probe_examples=n, equivalence=0.98),
        s2=SimpleNamespace(draw_pool=pool),
        splits={"qa": {SplitName.SUPPORT: list(range(pool))}},
        cfg=SimpleNamespace(seed=1, run_mode=SimpleNamespace(value="dummy")),
        _temp=lambda t: {"delta": None},
        _measure=lambda delta, t, **kw: {"per_example_primary": [0.0 if "backbone" in kw["label"] else 1.0] * pool},
        _acceptability_table=lambda *a: {},
        runner=SimpleNamespace(reuse_gate_features=lambda *a, **k: None),
        reuse_gate=SimpleNamespace(decide=lambda f, run_mode: SimpleNamespace(fired=False, adapter_id=None)),
        models={"amaun": SimpleNamespace(thresholds=SimpleNamespace(tau_u=0.5))},
        _family=FullStudy._family,
        interval_scale=lambda task_id: False,
    )
    decided = {"decisions": {"amaun_v2": {"option": "BACKBONE", "step": 2}},
               "utilities": {"amaun": {"seed-sum": 0.9, "seed-qa": 0.2}}}
    out = Study2.gate_draws(stub, "qa", decided, {}, [], 3)
    assert {row["option"] for row in out["draws"]} == {"FUSE:seed-sum"}     # was CREATE before the fix
    decided["utilities"]["amaun"]["seed-sum"] = 0.1
    assert {row["option"] for row in Study2.gate_draws(stub, "qa", decided, {}, [], 3)["draws"]} == {"CREATE"}


def test_post_training_step_is_amaun_v2s_own_steps_3_and_4():
    for utilities, expected in (({"a": 0.9, "b": 0.3}, "FUSE:a"), ({"a": 0.1}, criteria.CREATE), (None, criteria.CREATE)):
        assert criteria.post_training_step(utilities, 0.5)["option"] == expected
        assert criteria.amaun_v2_order(reuse_choice=None, backbone={"score": 0.0}, temp={"score": 1.0},
                                       utilities=utilities, tau_u=0.5)["option"] == expected


def test_an_exact_zero_distance_is_the_closest_pair():
    def entry(embedding):
        return SimpleNamespace(metadata=SimpleNamespace(task_embedding=embedding))
    assert pair_distance(entry([1.0, 2.0]), entry([1.0, 2.0])) == 0.0
    assert pair_distance(entry([1.0, 2.0]), entry(None)) == float("inf")
    assert pair_distance(entry([1.0, 2.0]), entry([1.0, 2.0])) < pair_distance(entry([0.0, 0.0]), entry([0.1, 0.0]))


# --------------------------------------------------------------------------------------
# #7 baselines' forgetting, #10 federated
# --------------------------------------------------------------------------------------

def test_baselines_and_streams_share_the_d027_forgetting_rule():
    from amaun.continual.sequential_stream import stream_forgetting
    study = SimpleNamespace(tasks={"longform": SimpleNamespace(primary_score="bertscore_f1"),
                                   "qa": SimpleNamespace(primary_score="f1")},
                            _examples=lambda kind, t: 10, stream_test_engine="hf_stream",
                            _measure=lambda delta, t, **kw: {"primary_score": -0.10})
    # Negative BERTScore: gain retention over zero-shot, not a ratio of negative scores.
    assert stream_forgetting(study, "s", "longform", -0.02, -0.06) == pytest.approx(criteria.gain_drop(-0.02, -0.06, -0.10))
    assert stream_forgetting(study, "s", "qa", 0.6, 0.5) == pytest.approx(criteria.relative_drop(0.6, 0.5))
    source = (ROOT / "src/amaun/baselines/continual_lora.py").read_text()
    assert "stream_forgetting(study, name, t" in source and "criteria.relative_drop" not in source


def test_federated_fusion_reads_only_the_clients_shards_and_restores_them():
    from amaun.federated.study2_federated import _client_data, client_view
    from amaun.data.splits import SplitRatios, TaskSplits

    def splits(task):
        return TaskSplits(task_id=task, splits={SplitName.TRAIN: [f"{task}-{i}" for i in range(6)],
                                                 SplitName.VALIDATION: [f"{task}-v"]}, seed=0,
                          ratios=SplitRatios(train=0.8, validation=0.1, support=0.1), provenance={})
    study = SimpleNamespace(splits={"a": splits("a"), "b": splits("b")})
    originals = dict(study.splits)
    own = {"a": client_view(study.splits["a"], [0, 1]), "b": client_view(study.splits["b"], [])}
    with _client_data(study, own):
        assert study.splits["a"][SplitName.TRAIN] == ["a-0", "a-1"]
        assert study.splits["b"][SplitName.TRAIN] == []          # a host task the client holds no rows of
    assert study.splits == originals


def test_one_server_round_per_round_index():
    from amaun.federated.study2_federated import _round
    calls = []

    class Server:
        config = {"compatibility": {"key": "task_id"}}

        def run_round(self, index, updates, target_rank=None):
            calls.append((index, len(updates)))
            from amaun.federated.compatibility import group_updates
            groups = group_updates(updates, config=self.config["compatibility"])
            return [SimpleNamespace(group_key=g.key, aggregated=SimpleNamespace(delta=g.updates[0].entry.delta))
                    for g in groups], None

    def entry(cid, task):
        return AdapterEntry(delta=make_delta(hash((cid, task)) % 100, f"{cid}-{task}"),
                            metadata=make_metadata(f"{cid}-{task}", tasks_served=[task]))
    clients = [SimpleNamespace(client_id=c) for c in ("c0", "c1")]
    repos = {c: [entry(c, "a"), entry(c, "b")] for c in ("c0", "c1")}
    serving = {c: {"a": f"{c}-a", "b": f"{c}-b"} for c in ("c0", "c1")}
    views = {(c, t): {SplitName.TRAIN: [1, 2]} for c in ("c0", "c1") for t in ("a", "b")}
    study = SimpleNamespace(runner=SimpleNamespace(lora_spec=SimpleNamespace(r=4)))
    report = _round(study, Server(), clients, repos, serving, views, arm="gated", index=3, name="fed")
    assert calls == [(3, 4)]                         # one round, both groups (was one call per group)
    assert report["n_averaged_groups"] == 2 and report["adapters_replaced"] == 4


# --------------------------------------------------------------------------------------
# #11 backbone required, #12 hooks, #13 throttled checkpoint
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("script", ["scripts/run_study2.py", "scripts/run_federated_study2.py"])
def test_an_actual_run_needs_a_backbone(script):
    out = subprocess.run([sys.executable, str(ROOT / script), "--config", "configs/experiments/study2.yaml",
                          "--run-mode", "actual", "--seed", "1234"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode != 0 and "--backbone is required" in out.stderr


def test_training_leaves_no_input_gradient_hooks(session_cfg, backbone, tasks, splits, lora_spec):
    from amaun.data.splits import trainer_guard
    from amaun.training.lora_trainer import TrainingConfig, train_adapter
    train_cfg = dataclasses.replace(TrainingConfig.from_config(session_cfg.section("training")),
                                    gradient_checkpointing=True, max_steps=1)
    embedding = backbone.model.get_input_embeddings()
    before = len(embedding._forward_hooks)
    for _ in range(2):
        train_adapter(backbone=backbone, task=tasks[0], guard=trainer_guard(splits[tasks[0].task_id]),
                      lora_spec=lora_spec, train_cfg=train_cfg, resolved=session_cfg, adapter_id="hooks")
    assert len(embedding._forward_hooks) == before


@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"])
def test_checkpointed_loops_leave_no_input_gradient_hooks(name):
    from amaun.training.checkpointing import _input_embeddings, checkpointing
    from tests.test_output_loss import _lora
    backbone, _ = _lora(name)
    before = sum(len(m._forward_hooks) for m in _input_embeddings(backbone.model))
    for _ in range(3):
        with checkpointing(backbone.model, True):
            assert sum(len(m._forward_hooks) for m in _input_embeddings(backbone.model)) > before
    assert sum(len(m._forward_hooks) for m in _input_embeddings(backbone.model)) == before


def test_measurement_saves_are_throttled_but_units_save_at_once(tmp_path, monkeypatch):
    from amaun.continual.study_state import StudyCheckpoint as StudyState
    import amaun.continual.study_state as module
    writes = []
    state = StudyState.__new__(StudyState)
    state.path, state.elapsed_before = tmp_path / "state.json", 0.0
    state.state = {"units": {}, "caches": {}, "phases": {}}
    real = module.atomic_write_text            # state.json is written atomically (restart safety)
    monkeypatch.setattr(module, "atomic_write_text", lambda path, text: (writes.append(Path(path).name), real(path, text))[1])
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    state.save_soon()                 # first save
    now[0] = 10.0
    state.save_soon()                 # 10 s later: skipped
    now[0] = 70.0
    state.save_soon()                 # 70 s after the first: saved
    now[0] = 71.0
    state.save_unit("u", 1)           # a unit: saved at once
    assert len(writes) == 3
    assert json.loads(state.path.read_text())["units"] == {"u": 1}


# --------------------------------------------------------------------------------------
# Section 1: the projection's work items, each on the path it runs
# --------------------------------------------------------------------------------------

STUDY1_PRICED = {"train_step", "gen_example", "loss_example", "fusion_step", "probe_candidate", "quality_example"}


def _build_study2():
    from amaun.config import load_config, resolve
    from amaun.continual.decision_study import StudyConfig
    from amaun.continual.full_study import FullStudyConfig
    from amaun.continual.study2 import Study2Config
    from amaun.experiment import prepare_data
    from amaun.training.lora_trainer import TrainingConfig
    raw = load_config(ROOT / "configs" / "experiments" / "study2.yaml", config_root=ROOT / "configs")
    cfg = resolve(raw, run_mode="dummy", experiment_id="pytest-s2-workload")
    data = prepare_data(cfg)
    study = Study2.__new__(Study2)
    study.cfg, study.splits = cfg, data.splits
    study.tasks = {t.task_id: t for t in data.tasks}
    study.study = StudyConfig.from_config(cfg)
    train_cfg = TrainingConfig.from_config(cfg.section("training"))
    study.full = FullStudyConfig.from_config(cfg, lora_learning_rate=train_cfg.learning_rate)
    study.s2 = Study2Config.from_config(cfg.section("study2"))
    layer = SimpleNamespace(lora_A={"default": torch.nn.Linear(8, 2)}, lora_B={"default": torch.nn.Linear(2, 8)})
    # A backbone of 4 linear layers (4 x 64 x 64 weights), an embedding table and a vision tower:
    # only the text path's linear weights price a branch.
    study.peft_model = torch.nn.ModuleDict({
        "embed": torch.nn.Embedding(1000, 64),
        "layers": torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(4)]),
        "vision_tower": torch.nn.Linear(64, 64), "multi_modal_projector": torch.nn.Linear(64, 64),
        "multimodal_projector": torch.nn.Linear(64, 64), "audio_tower": torch.nn.Linear(64, 64)})
    study.runner = SimpleNamespace(train_cfg=train_cfg)
    study.backbone = SimpleNamespace(frozen_tensor_count=7)             # a tensor count: never a size
    import amaun.adapters.lora as lora_module
    return study, cfg, layer, lora_module


def test_study2_workload_prices_every_item_on_its_path(monkeypatch):
    from amaun.continual.time_projection import KINDS
    study, cfg, layer, lora_module = _build_study2()
    monkeypatch.setattr(lora_module, "iter_lora_modules", lambda model: [("l0", layer)])
    items = study._workload()
    assert {i.kind for i in items} <= set(KINDS)
    p6 = [i for i in items if i.phase == "P6"]
    # Phase 6 TEST is scored on the stream's engine, never priced as the evaluator's generation.
    assert not [i for i in p6 if "TEST" in i.note and i.kind != "stream_gen_example"]
    # Stored-pair predictions (amaun_v2 at the cap only): the merged adapter's probes once each.
    eq17 = [i for i in p6 if "Eq. 17" in i.note]
    assert eq17 and {i.kind for i in eq17} == {"probe_task", "probe_candidate"}
    assert not [i for i in p6 if i.note == "cap event VALIDATION / re-evaluation"]
    # Every fusion is priced with its one-off set-up.
    assert sum(i.count for i in items if i.kind == "fusion_setup") > 0
    # Baseline branches cost more as frozen branches accumulate: each frozen branch adds its weights
    # over the backbone's linear weights (32 / 16 384 here), not its weights over a tensor count.
    assert study._branch_compute_ratio() == 32 / (4 * 64 * 64)
    olora = [i.count / study._training_steps(i.task) for i in p6 if i.note == "olora branch"]
    per_order = len(study.stream_order(study.active_orders()[0]))
    first = olora[:per_order]                     # one order's stream: branch i trains through i branches
    assert first == sorted(first) and first[-1] > first[0]
    assert first[-1] == 1 + (per_order - 1) * 32 / (4 * 64 * 64) < 1.1
    # SAPT scores arrival TEST through i branches and final TEST through all of them (review 3.1).
    ratio = study._branch_compute_ratio()
    sapt_final = [i for i in p6 if i.note == "sapt final TEST"]
    if sapt_final:
        assert all(i.count == study._examples("test", i.task) * (1 + (per_order - 1) * ratio)
                   for i in sapt_final[:per_order])
    # Phase 2: one set-up per fusion, the zero-step variants' included (review 3.2).
    n_pairs = len(study.full.fusion_pair_adapters) * (len(study.full.fusion_pair_adapters) - 1)
    assert sum(i.count for i in items if i.phase == "P2" and i.kind == "fusion_setup") == \
        len(study.full.fusion_grid) * n_pairs


def test_study1_workload_uses_only_kinds_its_probe_prices():
    from tests.test_merged_evaluation import _full_study_workload
    _, items = _full_study_workload()
    assert {i.kind for i in items} <= STUDY1_PRICED
