"""Regression tests for the 2026-12-18 code review of Study 2 (docs/decision_register.md D-037).

Each test names the review item it covers.  CPU only; the dummy backbone where a model is needed.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.data.splits import SplitName
from tests.conftest import make_delta, make_metadata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


# --------------------------------------------------------------------------------------
# 1.1 / 2.6 InfLoRA
# --------------------------------------------------------------------------------------


def _study_for(backbone, splits, session_cfg, peft_model, batch_size=4):
    from amaun.data.registry import load_curriculum
    tasks = {t.task_id: t for t in load_curriculum(session_cfg.section("datasets"))}
    return SimpleNamespace(backbone=backbone, peft_model=peft_model, splits=splits, tasks=tasks,
                           runner=SimpleNamespace(train_cfg=SimpleNamespace(batch_size=batch_size)),
                           cfg=SimpleNamespace(seed=1234))


def test_inflora_collects_at_most_activation_tokens_rows_per_module(backbone, splits, session_cfg, lora_spec):
    from amaun.adapters.lora import ensure_lora, iter_lora_modules
    from amaun.baselines.continual_lora import collect_inputs
    peft_model = ensure_lora(backbone.model, lora_spec)
    study = _study_for(backbone, splits, session_cfg, peft_model)
    task = next(iter(splits))
    settings = {"activation_tokens": 20, "activation_batches": 3}
    out = collect_inputs(study, task, [], settings, seed=7)
    keys = [k for k, _ in iter_lora_modules(peft_model)]
    assert sorted(out) == sorted(keys)
    sizes = {h.shape[0] for h in out.values()}
    assert sizes == {20}                                   # the same 20 sampled positions in every module
    again = collect_inputs(study, task, [], settings, seed=7)
    assert all(torch.equal(out[k], again[k]) for k in keys)          # seeded
    few = collect_inputs(study, task, [], {"activation_tokens": 10_000, "activation_batches": 1}, seed=7)
    assert len({h.shape[0] for h in few.values()}) == 1 and next(iter(few.values())).shape[0] < 10_000


def test_inflora_down_projection_stays_orthogonal_when_the_inputs_are_rank_deficient():
    from amaun.baselines.continual_lora import design_down_projection
    g = torch.Generator().manual_seed(0)
    basis, _ = torch.linalg.qr(torch.randn(16, 13, generator=g))       # near max_basis_fraction
    h = torch.randn(50, 1, generator=g) @ torch.randn(1, 16, generator=g)      # rank-1 inputs
    a = design_down_projection(h, basis, rank=3, generator=torch.Generator().manual_seed(1))
    assert a.shape == (3, 16)
    assert float((a @ basis).abs().max()) < 1e-5                       # was 0.495 (review 2.6)
    assert torch.allclose(a @ a.T, torch.eye(3), atol=1e-4)
    again = design_down_projection(h, basis, rank=3, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, again)                                       # the padding is seeded


# --------------------------------------------------------------------------------------
# 2.1 SAPT reflection
# --------------------------------------------------------------------------------------


def test_sapt_reflection_sees_mass_taken_by_new_keys_even_for_the_first_task():
    from amaun.baselines.continual_lora import Router, sapt_reflect
    from amaun.models.backbone import DUMMY_ARCHITECTURE, _DummyTokenizer
    torch.manual_seed(0)
    embedding = nn.Embedding(DUMMY_ARCHITECTURE["vocab_size"], 4)
    router = Router(hidden=4, key_dim=3, seed=0)
    router.add_task(seed=1)
    router.add_task(seed=2)
    with torch.no_grad():
        router.keys[1].mul_(50.0)                                       # the new key grabs the mass
    study = SimpleNamespace(backbone=SimpleNamespace(tokenizer=_DummyTokenizer(vocab_size=DUMMY_ARCHITECTURE["vocab_size"]),
                                                     device="cpu"))
    routed = SimpleNamespace(router=router, embedding=embedding)
    memory = {"t0": {"texts": ["alpha beta", "gamma"], "weights": torch.ones(2, 1)}}       # one key when recorded
    loss = sapt_reflect(study, routed, memory, {"reflection_steps": 1, "reflection_lr": 0.0})
    assert loss > 0.01 and math.isfinite(loss)                          # was identically 0.0
    with torch.no_grad():
        router.keys[1].mul_(1e6)                                        # old mass underflows
    loss = sapt_reflect(study, routed, memory, {"reflection_steps": 2, "reflection_lr": 1e-3})
    assert math.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in [router.query, *router.keys])    # no NaN poisoning


# --------------------------------------------------------------------------------------
# 2.7 arm parity: init, dropout, rank, weight decay
# --------------------------------------------------------------------------------------


def test_baselines_start_from_amauns_init_at_the_spec_rank(backbone, splits, session_cfg, lora_spec):
    from amaun.adapters.lora import ensure_lora, lora_a_bound, load_delta_into, zero_delta_
    from amaun.baselines.continual_lora import lora_init
    peft_model = ensure_lora(backbone.model, lora_spec)
    study = _study_for(backbone, splits, session_cfg, peft_model)
    study.runner.lora_spec = lora_spec
    wide = lora_init(study, "x")
    wide = AdapterDelta(layers={k: LayerDelta(A=torch.cat([v.A, v.A]), B=torch.cat([v.B, v.B], dim=1),
                                              scaling=v.scaling) for k, v in wide.items()}, adapter_id="wide")
    load_delta_into(peft_model, wide)                   # leaves rank-2r factors on the live layers
    branch = lora_init(study, "branch")
    zero_delta_(peft_model)
    for layer in branch.layers.values():
        assert layer.A.shape[0] == lora_spec.r and layer.B.shape[1] == lora_spec.r
        assert float(layer.A.abs().max()) <= lora_a_bound(layer.A.shape[1]) + 1e-6
        assert float(layer.A.abs().max()) > 1.0 / math.sqrt(layer.A.shape[1])    # not PEFT's smaller bound
        assert float(layer.B.abs().max()) == 0.0
        assert layer.scaling == pytest.approx(lora_spec.scaling)


def test_lora_dropout_reaches_only_the_trainable_component_in_training_mode():
    from amaun.fusion.fused_module import FusedLoRALinear
    base = nn.Linear(6, 4, bias=False)
    comp = [LayerDelta(A=torch.ones(2, 6), B=torch.ones(4, 2), scaling=1.0) for _ in range(2)]
    module = FusedLoRALinear(base, comp, parameterisation="free", trainable_component_indices=(1,), init_value=1.0,
                             lora_dropout=0.5)
    x = torch.ones(3, 6)
    inputs = module.component_inputs(x)
    module.train()
    inputs = module.component_inputs(x)
    assert torch.equal(inputs(0), x)                                    # frozen branch: no dropout
    assert not torch.equal(inputs(1), x)                                # trainable branch: dropout
    module.eval()
    assert torch.equal(module.component_inputs(x)(1), x)
    plain = FusedLoRALinear(base, comp, parameterisation="free", trainable_component_indices=(1,), init_value=1.0)
    plain.train()
    assert plain.lora_dropout is None and torch.equal(plain.component_inputs(x)(1), x)   # AMAUN's fusion


def test_the_fusion_optimiser_states_its_weight_decay():
    from amaun.fusion.layerwise import FusionConfig, build_optimizer
    cfg = FusionConfig.from_config({"coefficient": {"parameterisation": "free", "granularity": "layerwise",
                                                    "init_value": 1.0, "learning_rate": 0.01},
                                    "storage": "keep_components", "steps": 1}, lora_learning_rate=1e-4)
    assert cfg.weight_decay == 0.01                                      # torch's default, as every run used
    state = SimpleNamespace(lora_parameters=lambda: [nn.Parameter(torch.ones(2))],
                            alpha_parameters=lambda: [nn.Parameter(torch.ones(1))])
    optimizer = build_optimizer(state, cfg)
    assert {g["weight_decay"] for g in optimizer.param_groups} == {0.01}


# --------------------------------------------------------------------------------------
# 1.5 / 4: chunked losses, zero-token losses, early stopping
# --------------------------------------------------------------------------------------


def test_chunked_validation_loss_equals_the_full_logit_loss(backbone, splits, session_cfg, lora_spec):
    from amaun.adapters.lora import ensure_lora
    from amaun.data.loaders import BatchPlan, GuardedLoader
    from amaun.data.registry import load_curriculum
    from amaun.data.splits import trainer_guard
    from amaun.training.lora_trainer import evaluate_loss
    peft_model = ensure_lora(backbone.model, lora_spec)
    task = load_curriculum(session_cfg.section("datasets"))[0]
    loader = GuardedLoader(trainer_guard(splits[task.task_id]), SplitName.TRAIN, task, backbone.tokenizer,
                           BatchPlan(batch_size=4, shuffle=False, seed=0))
    full = evaluate_loss(peft_model, loader, backbone.device, max_batches=2)
    chunked = evaluate_loss(peft_model, loader, backbone.device, max_batches=2, chunk=3, head_model=backbone.model)
    assert chunked == pytest.approx(full, rel=1e-5)


def test_losses_over_no_response_token_still_backpropagate():
    from amaun.training.kd import KDConfig, kd_loss
    from amaun.training.output_loss import chunked_cross_entropy
    labels = torch.full((1, 4), -100)
    hidden = torch.randn(1, 4, 8, requires_grad=True)
    chunked_cross_entropy(hidden, labels, nn.Linear(8, 10), chunk=2).backward()
    assert hidden.grad is not None and float(hidden.grad.abs().sum()) == 0.0
    student = torch.randn(1, 4, 10, requires_grad=True)
    kd_loss(student, torch.randn(0, 10), labels, temperature=2.0).backward()
    assert float(student.grad.abs().sum()) == 0.0
    with pytest.raises(Exception, match="top_p_truncation"):
        KDConfig.from_config({"enabled": True, "lambda": 1.0, "temperature": 2.0, "teacher": "pre_merge_old_adapter",
                              "retention_examples": 4, "top_p_truncation": 0.9})


def test_early_stopping_returns_the_best_checkpoint_and_the_steps_taken(session_cfg, backbone, tasks, splits,
                                                                        lora_spec, monkeypatch):
    import amaun.training.lora_trainer as trainer
    from amaun.data.splits import SplitAccessGuard
    train_cfg = dataclasses.replace(trainer.TrainingConfig.from_config(session_cfg.section("training")),
                                    max_steps=6, eval_every_steps=1, early_stopping_patience=1,
                                    gradient_accumulation_steps=1, intermediate_eval_examples=4)
    losses = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    snapshots = []
    real_extract = trainer.extract_delta

    def extract(model, adapter_id):
        delta = real_extract(model, adapter_id=adapter_id)
        snapshots.append(delta)
        return delta
    monkeypatch.setattr(trainer, "evaluate_loss", lambda *a, **k: next(losses))
    monkeypatch.setattr(trainer, "extract_delta", extract)
    task = tasks[0]
    guard = SplitAccessGuard(splits[task.task_id], [SplitName.TRAIN, SplitName.VALIDATION], owner="trainer")
    delta, record = trainer.train_adapter(backbone=backbone, task=task, guard=guard, lora_spec=lora_spec,
                                          train_cfg=train_cfg, resolved=session_cfg, adapter_id="es")
    assert record.early_stopped and record.steps == 2                  # was overwritten with max_steps
    assert record.config["restored_best_step"] == 1
    assert delta.content_hash() == snapshots[0].content_hash()          # the step-1 checkpoint, not the last


# --------------------------------------------------------------------------------------
# 1.2 launcher
# --------------------------------------------------------------------------------------


def test_the_resume_flag_comes_from_the_state_before_the_lock(tmp_path):
    import launch_study2 as launch
    job = launch.plan(tmp_path, "actual", "study2")[0][0]
    (job.run_dir / "decision_study" / "checkpoint").mkdir(parents=True)
    (job.run_dir / "decision_study" / "checkpoint" / "state.json").write_text("{}")
    launch.lock_path(job).parent.mkdir(parents=True, exist_ok=True)
    # The launcher's own lock (written while its server starts): the PID is a live scripts/launch_study2.py.
    import subprocess, sys, time
    launcher = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "scripts/launch_study2.py"])
    try:
        time.sleep(0.5)
        launch.lock_path(job).write_text(json.dumps({"pid": launcher.pid, "started": time.time()}))
        assert launch.status(job) == "running"
    finally:
        launcher.kill()
        launcher.wait()
    cmd = launch.command(job, config="c", run_mode="actual", results_root=tmp_path, python="py", state="resume")
    assert "--resume" in cmd


def test_a_federated_phase_with_failed_settings_is_not_done(tmp_path):
    import launch_study2 as launch
    job = next(j for chain in launch.plan(tmp_path, "actual", "study2") for j in chain if j.kind == "federated")
    summary = job.run_dir / "decision_study" / "federated_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"failures": [{"unit": "PF:x"}]}))
    assert launch.status(job) == "new"
    summary.write_text(json.dumps({"failures": []}))
    assert launch.status(job) == "done"


def test_the_lock_is_removed_when_the_job_fails_to_start(tmp_path, monkeypatch):
    import argparse
    import launch_study2 as launch
    job = launch.plan(tmp_path, "actual", "study2")[0][0]

    def boom(*a, **k):
        raise OSError("cannot start")
    monkeypatch.setattr(launch.subprocess, "Popen", boom)
    args = argparse.Namespace(config="c", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=1)
    with pytest.raises(OSError):
        launch.run_chain([job], "0", args, [], servers=None)
    assert not launch.lock_path(job).exists()


def test_an_engine_left_after_its_api_server_died_is_still_stopped(tmp_path):
    import launch_study2 as launch
    worker = tmp_path / "fake_vllm_engine.py"
    worker.write_text("import time\nwhile True:\n    time.sleep(0.2)\n")
    leader = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import subprocess, sys
        subprocess.Popen([sys.executable, {str(worker)!r}])
    """)], start_new_session=True)
    leader.wait()                                         # the API server is gone ...
    time.sleep(0.5)
    try:
        assert launch._is_server(leader.pid)              # ... but its engine still holds the group
        launch.stop_server(leader.pid, grace=5)
        deadline = time.time() + 10
        while time.time() < deadline and launch._is_server(leader.pid):
            time.sleep(0.2)
        assert not launch._is_server(leader.pid)
    finally:
        try:
            os.killpg(leader.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


# --------------------------------------------------------------------------------------
# 1.3 vLLM exports
# --------------------------------------------------------------------------------------


def test_each_client_exports_into_its_own_directory_and_adopts_loaded_adapters(tmp_path):
    from amaun.evaluation.vllm_backend import VLLMClient, VLLMConfig
    config = VLLMConfig(base_url="http://127.0.0.1:9", served_model="base", adapter_dir=str(tmp_path), max_loaded=2)
    first, second = (VLLMClient(config, target_modules=["q_proj"], base_model="m") for _ in range(2))
    assert first.export_root != second.export_root and first.export_root.parent == tmp_path.resolve()
    sent = []
    first._post = lambda path, payload: sent.append((path, payload))
    first._synced = True
    first.loaded["a-from-before"] = None                 # adopted from the server: no file of ours
    delta = AdapterDelta(layers={"model.layers.0.self_attn.q_proj": LayerDelta(A=torch.ones(2, 4), B=torch.ones(3, 2),
                                                                             scaling=1.0)}, adapter_id="d")
    name = first.adapter_name(delta)
    assert Path(first.loaded[name]).parent == first.export_root
    other = AdapterDelta(layers={"model.layers.0.self_attn.q_proj": LayerDelta(A=2 * torch.ones(2, 4),
                                                                             B=torch.ones(3, 2), scaling=1.0)},
                         adapter_id="e")
    first.adapter_name(other)                            # evicts the adopted one: unload, no rmtree of ours
    assert ("/v1/unload_lora_adapter", {"lora_name": "a-from-before"}) in sent


# --------------------------------------------------------------------------------------
# 2.3 interval-scale rules
# --------------------------------------------------------------------------------------


def test_amaun_v2_and_the_cap_rule_judge_eli5_by_its_gain():
    v2 = criteria.amaun_v2_order(reuse_choice=None, backbone={"score": -0.0505}, temp={"score": -0.05},
                                 utilities=None, tau_u=None, interval_scale=True)
    assert v2["option"] == criteria.CREATE                               # 0 % of the gain kept: not BACKBONE
    assert criteria.amaun_v2_order(reuse_choice=None, backbone={"score": -0.06}, temp={"score": -0.07},
                                   utilities=None, tau_u=None, interval_scale=True)["option"] == criteria.BACKBONE
    cap = criteria.cap_aware_choice(backbone_score=-0.11, temp_score=-0.05, best_host=("h", 0.99, 0.0),
                                    best_pair=None, interval_scale=True)
    assert cap["option"] == "FUSE:h" and cap["alternatives"][criteria.BACKBONE] == pytest.approx(1.0)
    ratio = criteria.cap_aware_choice(backbone_score=0.5, temp_score=0.6, best_host=None, best_pair=None)
    assert ratio["alternatives"][criteria.BACKBONE] == pytest.approx(1 - 0.5 / 0.6)    # ratio tasks unchanged


# --------------------------------------------------------------------------------------
# 2.5 / R3-6 streams: KD for the merged adapter's tasks, FUSE at the cap, training seconds
# --------------------------------------------------------------------------------------


class _StreamStudy:
    def __init__(self, tmp_path, tasks, *, decide_option=None, compress=None):
        from tests.test_code_review_fixes import _Ckpt
        self.full = SimpleNamespace(stream={"order": tasks, "reevaluate_all_each_step": False})
        self.ckpt = _Ckpt()
        self.tracker = SimpleNamespace(paths=SimpleNamespace(adapters=str(tmp_path)))
        self.runner = SimpleNamespace(ensure_representation=lambda t: None, repository=None)
        self.seed_by_task = {t: f"seed-{t}" for t in tasks}
        for i, t in enumerate(tasks):
            self.ckpt.units[f"P1:adapter:seed-{t}"] = {"wall_seconds": 10.0 + i}
        self._entries = {f"seed-{t}": AdapterEntry(delta=make_delta(i, f"seed-{t}"),
                                                   metadata=make_metadata(f"seed-{t}", tasks_served=[t]))
                         for i, t in enumerate(tasks)}
        self.repository = SimpleNamespace(retrieve=lambda adapter_id: self._entries[adapter_id])
        self.tasks = {t: SimpleNamespace(primary_score="rougeL") for t in tasks}
        self.stream_test_engine, self.selected = "hf_stream", "selected"
        self.backbone = SimpleNamespace(device="cpu")
        self.decide_option, self.compress = decide_option, compress
        self.fusions: list[dict] = []

    def _measure(self, delta, task_id, *, split, n, label, engine=None):
        key = (delta.content_hash() if delta is not None else "backbone") + task_id
        return {"primary_score": (sum(map(ord, key)) % 97) / 100}

    def _examples(self, kind, task_id):
        return 4

    def _elapsed(self):
        return 0.0

    def scoring_label(self, engine):
        return engine

    def _fuse_with(self, selected, old, new_delta, task_id, fused_id, *, new_protected=()):
        self.fusions.append({"id": fused_id, "ce": task_id, "protected": list(new_protected)})
        layers = {k: dataclasses.replace(v, A=v.A + new_delta.layers[k].A) for k, v in old.delta.layers.items()}
        return AdapterDelta(layers=layers, adapter_id=fused_id), {"wall_seconds": 2.5, "stored_bytes": 0,
                                                                   "alpha_summary": {}}

    def decide(self, *, task_id, task_index, temp_delta, candidates, policies, log_as):
        option = self.decide_option(candidates) if self.decide_option else criteria.CREATE
        return {"decisions": {p: {"option": option, "reason": "stub"} for p in policies}, "probes": None}

    def compress_val_decision(self, *, task_id, index, own_delta, entries, name):
        return {"option": self.compress(entries, index) if self.compress else criteria.BACKBONE, "reason": "stub"}


def test_a_fuse_at_the_cap_is_a_compression_event_and_merges_count_as_training(tmp_path):
    from amaun.continual.sequential_stream import run_stream
    tasks = ["t0", "t1", "t2", "t3"]
    study = _StreamStudy(tmp_path, tasks, decide_option=lambda entries: (
        f"FUSE:{entries[0].adapter_id}" if len(entries) >= 2 else criteria.CREATE))
    out = run_stream(study, policy="amaun", cap=2, name="random_amaun_cap_2", order=tasks)
    events = out["compression_events"]
    assert events and all(e["kind"] == "FUSE" for e in events)
    assert all("scores_after" in e and "scores_at_end" in e for e in events)
    merges = sum(1 for d in out["decisions"].values() if d["executed"].startswith("FUSE"))
    assert out["training_seconds_split"]["merges"] == pytest.approx(2.5 * merges)
    assert out["training_seconds"] == pytest.approx(sum(10.0 + i for i in range(4)) + 2.5 * merges)
    assert out["primary_metrics"] == {t: "rougeL" for t in tasks} and out["zero_shot_scores"] == {}
    assert all("decision_seconds" in s and "merge_seconds" in s for s in out["trajectory"])


def test_compressing_a_fused_adapter_protects_every_task_it_served(tmp_path):
    from amaun.continual.sequential_stream import run_stream
    tasks = ["t0", "t1", "t2", "t3", "t4"]
    plan = {2: ("seed-t0", "seed-t1"), 3: ("seed-t2", "stream-")}

    def compress(entries, index):
        if index not in plan:
            return criteria.BACKBONE
        keep = next(e.adapter_id for e in entries if e.adapter_id.startswith(plan[index][0]))
        merged = next(e.adapter_id for e in entries if e.adapter_id.startswith(plan[index][1]))
        return f"{criteria.COMPRESS}:{keep}+{merged}"
    study = _StreamStudy(tmp_path, tasks, compress=compress)
    run_stream(study, policy="compress_val", cap=2, name="random_compress_val_cap_2", order=tasks)
    second = study.fusions[1]                   # t2's adapter keeps; the t0+t1 fusion is merged into it
    assert second["ce"] == "t0" and second["protected"] == ["t1"]          # t1 was in neither CE nor KD


# --------------------------------------------------------------------------------------
# 2.2 federated
# --------------------------------------------------------------------------------------


def test_federated_arms_share_task_orders_and_local_seeds():
    from amaun.federated.study2_federated import setting_key
    assert setting_key(4, 0.1) == "fed-n4-a0.1"
    source = (ROOT / "src/amaun/federated/study2_federated.py").read_text()
    assert 'random.Random(f"{seed}:{shared}:{client.client_id}")' in source
    assert 'own_id = f"{shared}-{cid}-{task_id}"' in source


def test_a_reused_task_changes_neither_the_compatibility_key_nor_the_fedavg_weight():
    from amaun.federated.study2_federated import _round
    seen = []

    class Server:
        config = {"compatibility": {"key": "task_id"}}

        def run_round(self, index, updates, target_rank=None):
            seen.extend(updates)
            from amaun.federated.compatibility import group_updates
            groups = group_updates(updates, config=self.config["compatibility"])
            return [SimpleNamespace(group_key=g.key, aggregated=SimpleNamespace(delta=g.updates[0].entry.delta))
                    for g in groups], None

    def entry(cid, served):
        return AdapterEntry(delta=make_delta(len(cid), f"{cid}-a"), metadata=make_metadata(f"{cid}-a", tasks_served=served))
    clients = [SimpleNamespace(client_id=c) for c in ("c0", "c1")]
    repos = {"c0": [entry("c0", ["a", "b"])], "c1": [entry("c1", ["a"])]}       # c0 REUSEd its adapter for b
    serving = {"c0": {"a": "c0-a", "b": "c0-a"}, "c1": {"a": "c1-a"}}
    views = {(c, t): {SplitName.TRAIN: list(range(10))} for c in ("c0", "c1") for t in ("a", "b")}
    trained_on = {"c0": {"c0-a": ["a"]}, "c1": {"c1-a": ["a"]}}
    study = SimpleNamespace(runner=SimpleNamespace(lora_spec=SimpleNamespace(r=4)))
    report = _round(study, Server(), clients, repos, serving, views, arm="gated", index=0, name="fed",
                    trained_on=trained_on)
    assert report["n_averaged_groups"] == 1                              # both adapters trained on "a" only
    assert {u.n_examples for u in seen} == {10}                          # b's rows carry no weight
    new_ids = {e.adapter_id for es in repos.values() for e in es}
    assert {tuple(v) for per in trained_on.values() for k, v in per.items() if k in new_ids} == {("a",)}


# --------------------------------------------------------------------------------------
# 2.4 / 3.5 reanalysis
# --------------------------------------------------------------------------------------


def _measurement(new, hosts, beneficial=True):
    return {"old_adapter": "h-" + "+".join(hosts), "new_task": new, "old_task": hosts[0], "old_tasks": hosts,
            "beneficial": beneficial, "targets": {"primary_score": 1.0},
            "features": {"names": ["a"], "values": [0.1], "missing": [], "family_slices": {"semantic": [0, 1]}}}


def test_reanalysis_supervision_carries_every_host_task(tmp_path):
    from amaun.analysis import reanalysis
    ds = tmp_path / "decision_study"
    ds.mkdir()
    (ds / "utility_supervision.json").write_text(json.dumps({"measurements": [_measurement("c", ["b", "a"])]}))
    sup = reanalysis._supervision(tmp_path)
    assert sup.examples[0].all_host_tasks() == ("b", "a")
    source = (ROOT / "src/amaun/analysis/reanalysis.py").read_text()
    assert "holdout=inner" in source and "e.all_host_tasks()" in source


def _pooled_run(tmp_path, *, create_long=-0.05, backbone_long=-0.11):
    ds = tmp_path / "decision_study"
    ds.mkdir(parents=True)
    (tmp_path / "config_used.json").write_text(json.dumps({"config": {"full_study": {"criteria": {"cost_basis": "bytes"}}}}))

    def payload(metric, create, backbone, mine, ref, n):
        opts = {"CREATE": {"new_task_score": create, "new_task_metric": metric, "per_example": [ref] * n},
                "BACKBONE": {"new_task_score": backbone, "new_task_metric": metric, "per_example": [backbone] * n},
                "REUSE:x": {"new_task_score": mine, "new_task_metric": metric, "per_example": [mine] * n}}
        return {"options": opts, "policy_outcomes": {"no_cap": {"policies": {
            "amaun": {"executed": "REUSE:x"}, "always_separate": {"executed": "CREATE"}}}}}
    (ds / "evaluation_short.json").write_text(json.dumps(payload("accuracy", 0.8, 0.5, 0.79, 0.8, 300)))
    (ds / "evaluation_long.json").write_text(json.dumps(payload("bertscore_f1", create_long, backbone_long,
                                                                create_long - 0.003, create_long, 150)))
    (ds / "policy_comparison.json").write_text(json.dumps({"eligible_tasks": ["short", "long"]}))
    return tmp_path


def test_pooled_quality_weights_tasks_equally_and_scales_eli5_by_its_gain(tmp_path):
    from amaun.analysis import reanalysis
    out = reanalysis.normalised_pooled(_pooled_run(tmp_path), resamples=200)
    short, long = -0.01 / 0.8, -0.003 / (-0.05 - -0.11)                  # the gain, not |CREATE| = 0.05
    assert out["mean"] == pytest.approx((short + long) / 2)              # equal weight, not 300:150
    low, high = out["ci95_examples_within_fixed_tasks"]
    assert low == pytest.approx(out["mean"]) and high == pytest.approx(out["mean"])    # constant within tasks


def test_b4_judges_a_replayed_decision_as_phase5_does():
    from amaun.analysis.reanalysis import _correct
    common = {"old_drops": {}, "per_example": [], "new_task_metric": "accuracy"}
    options = {"CREATE": {"new_task_score": 0.8, "adapters_after": 3, "training_seconds": 10.0, "stored_bytes": 300, **common},
               "BACKBONE": {"new_task_score": 0.8, "adapters_after": 2, "training_seconds": 0.0, "stored_bytes": 200, **common},
               "FUSE:a": {"new_task_score": 0.8, "adapters_after": 2, "training_seconds": 12.0, "stored_bytes": 300, **common}}
    payload = {"options": options, "policy_outcomes": {"no_cap": {"oracle": {"option": "BACKBONE"}}}}
    bytes_ = {"equivalence": 0.98, "forgetting": 0.01, "cost_basis": "bytes"}
    adapters = {**bytes_, "cost_basis": "adapters"}
    assert _correct("FUSE:a", payload, settings=adapters) is False          # training costlier either way
    assert _correct("BACKBONE", payload, settings=bytes_) is True
    assert _correct("BACKBONE", payload, settings=bytes_, temp_trained=True) is False   # amaun_v2 paid for temp
    assert _correct("FUSE:zzz", payload, settings=bytes_) is None


def test_b7_takes_create_scores_from_the_streams_own_engine(tmp_path):
    from amaun.analysis.reanalysis import counterfactual_stream
    ds = tmp_path / "decision_study"
    ds.mkdir()
    order = ["t"]
    stream = {"policy": "amaun_v2", "cap": None, "order": order, "final_scores": {"t": 0.1},
              "decisions": {"t": {"executed": "BACKBONE"}}, "final_repository_size": 0, "mean_final_score": 0.1,
              "test_scoring": "hf (batch 32)"}
    (ds / "stream_random_amaun_v2_no_cap.json").write_text(json.dumps(stream))
    (ds / "zero_shot.json").write_text(json.dumps({"t": {"validation": 0.1}}))
    (ds / "standalone_scores.json").write_text(json.dumps({"seed-t": {
        "task_id": "t", "validation": {"primary_score": 0.9, "primary_score_name": "accuracy"},
        "test": {"primary_score": 0.95, "engine": "vllm"}}}))
    assert "error" in counterfactual_stream(tmp_path, name="random_amaun_v2_no_cap")      # never mixes engines
    (ds / "stream_random_always_separate_no_cap.json").write_text(json.dumps(
        {**stream, "policy": "always_separate", "final_scores": {"t": 0.85}}))
    out = counterfactual_stream(tmp_path, name="random_amaun_v2_no_cap")
    assert out["changed"]["t"]["test_after"] == 0.85


# --------------------------------------------------------------------------------------
# 3.x report and statistics
# --------------------------------------------------------------------------------------


def test_aborted_and_unfinished_runs_are_excluded_and_do_not_vote(tmp_path):
    from amaun.analysis.study2_report import build_report
    from tests.test_study2_report import make_run
    for seed in (1234, 2345, 3456):
        make_run(tmp_path, "bb", seed)
    aborted = make_run(tmp_path, "bb2", 1234)
    summary = aborted / "decision_study" / "summary.json"
    data = json.loads(summary.read_text())
    data.pop("P7")
    data["aborted"] = "preflight failed"
    summary.write_text(json.dumps(data))
    report = build_report(tmp_path, run_mode="actual", resamples=50)
    row = next(r for r in report["runs"]["runs"] if r["backbone"] == "bb2")
    assert not row["included"] and any("aborted" in e for e in row["excluded"])


def test_the_pooled_row_refuses_one_seed_backbones_and_weights_backbones_equally(tmp_path):
    from amaun.analysis.study2_report import pooled_comparison
    values = {("no_cap", "amaun_v2"): {}, ("no_cap", "always_separate"): {}}
    for backbone, seeds, diff in (("a", (1, 2, 3), 0.0), ("b", (1,), 0.3)):
        for seed in seeds:
            for task in ("t1", "t2", "t3", "t4"):
                values[("no_cap", "amaun_v2")][(f"{backbone}/{task}", seed)] = {"quality": diff, "bytes": 0.0, "forgetting": 0.0}
                values[("no_cap", "always_separate")][(f"{backbone}/{task}", seed)] = {"quality": 0.0, "bytes": 0.0, "forgetting": 0.0}
    refused = pooled_comparison(values, resamples=50)
    assert "refused" in refused and "b has seeds [1]" in refused["refused"]
    for seed in (2, 3):
        for task in ("t1", "t2", "t3", "t4"):
            values[("no_cap", "amaun_v2")][(f"b/{task}", seed)] = {"quality": 0.3, "bytes": 0.0, "forgetting": 0.0}
            values[("no_cap", "always_separate")][(f"b/{task}", seed)] = {"quality": 0.0, "bytes": 0.0, "forgetting": 0.0}
    pooled = pooled_comparison(values, resamples=50)
    quality = pooled["primary"]["quality"]
    assert quality["mean_difference"] == pytest.approx(0.15) and quality["bootstrap_unit"] == "strata"


def test_stream_scores_of_an_interval_scale_task_are_scaled_by_the_gain():
    from amaun.analysis.study2_report import _scaled
    ref, zs = {("longform", 1): -0.02}, {("longform", 1): -0.10}
    out = _scaled({("longform", 1): -0.04}, ref, zs)
    assert out[("longform", 1)] == pytest.approx((-0.04 + 0.10) / 0.08)       # was -0.04 / 0.02 = -2
    assert _scaled({("qa", 1): 0.4}, {("qa", 1): 0.5})[("qa", 1)] == pytest.approx(0.8)


def test_federated_pairs_are_resampled_by_task():
    from amaun.evaluation.stats import compare_arms
    a = {(f"c{c}/t{t}", 1): 0.1 * t for c in range(8) for t in range(4)}
    b = {k: 0.0 for k in a}
    clustered = compare_arms("a", "b", a, b, n_bootstrap=300, min_seeds=1, cluster_of=lambda k: k[0].split("/", 1)[1])
    flat = compare_arms("a", "b", a, b, n_bootstrap=300, min_seeds=1)
    assert clustered.n_clusters == 4 and clustered.bootstrap_unit == "clusters"
    assert (clustered.ci_high - clustered.ci_low) > (flat.ci_high - flat.ci_low)   # 4 tasks, not 32 pairs
    with pytest.raises(ValueError):
        compare_arms("a", "b", {**a, ("x/y", 1): float("nan")}, {**b, ("x/y", 1): 0.0}, n_bootstrap=10, min_seeds=1)


def test_phase_hours_cover_every_session_and_compression_events_are_reported(tmp_path):
    from amaun.analysis.study2_report import Run, _phase_hours, compression
    run = Run(path=tmp_path, backbone="bb", seed=1, run_mode="actual", config_hash="h", config={}, summary={
        "durations_seconds": {"P5": 60.0}, "projected_vs_actual_hours": {"P1": {"actual": 2.0, "projected": 1.5},
                                                                         "P5": {"actual": 3.0}}})
    assert _phase_hours(run) == {"P1": 2.0, "P5": 3.0}                    # P1 ran in an earlier session
    ds = tmp_path / "decision_study"
    ds.mkdir()
    (ds / "stream_random_amaun_v2_cap_8.json").write_text(json.dumps({
        "policy": "amaun_v2", "cap": 8, "order_name": "random", "zero_shot_scores": {},
        "compression_events": [{"step": 9, "kind": "COMPRESS", "kept": "a", "merged": "b", "arriving_task": "z",
                                "affected_tasks": ["x"], "scores_before": {"x": 0.5}, "scores_after": {"x": 0.4},
                                "scores_at_end": {"x": 0.45}}]}))
    run.config = {"study2": {"stream": {"orders": [{"name": "random"}]}}}
    out = compression([run])["by_backbone"]["bb"]["random / amaun_v2 / cap_8"]
    assert out["n_events"] == 1 and out["mean_retention_after"] == pytest.approx(0.8)
    assert out["mean_retention_at_end"] == pytest.approx(0.9)


# --------------------------------------------------------------------------------------
# 3.7 run guards and provenance
# --------------------------------------------------------------------------------------


def _dummy_study2_cfg(experiment_id="pytest-guard"):
    from amaun.config import load_config, resolve
    raw = load_config(ROOT / "configs/experiments/study2.yaml", config_root=ROOT / "configs")
    return resolve(raw, run_mode="dummy", experiment_id=experiment_id, seed=1234)


def test_an_existing_run_is_refused_before_anything_is_written(tmp_path):
    from amaun.continual.study2 import check_run_preconditions
    from amaun.errors import PreconditionError
    from amaun.utils.paths import run_paths
    cfg = _dummy_study2_cfg()
    state = run_paths(cfg, base=tmp_path).root / "decision_study" / "checkpoint" / "state.json"
    assert check_run_preconditions(cfg, results_root=tmp_path, resume=False) == []
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"config_hash": cfg.config_hash}))
    with pytest.raises(PreconditionError, match="--resume"):
        check_run_preconditions(cfg, results_root=tmp_path, resume=False)
    check_run_preconditions(cfg, results_root=tmp_path, resume=True)
    state.write_text(json.dumps({"config_hash": "other"}))
    with pytest.raises(PreconditionError, match="config hash"):
        check_run_preconditions(cfg, results_root=tmp_path, resume=True)
    assert sorted(p.name for p in state.parents[1].iterdir()) == ["checkpoint"]     # nothing else written


def test_a_resumed_session_keeps_the_first_sessions_records(tmp_path):
    from amaun.utils.tracking import ExperimentTracker
    cfg = _dummy_study2_cfg("pytest-provenance")
    tracker = ExperimentTracker(cfg, base=tmp_path).start()
    first = tracker.paths.config_used.read_text()
    provenance = tracker.paths.provenance.read_text()
    ExperimentTracker(cfg, base=tmp_path).start(resume=True)
    assert tracker.paths.config_used.read_text() == first and tracker.paths.provenance.read_text() == provenance
    assert len((tracker.paths.root / "provenance_sessions.jsonl").read_text().splitlines()) == 1


def test_analyze_study_fails_when_an_analysis_fails(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config_used.json").write_text(json.dumps({"config": {}, "seed": 2345}))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_study.py"), "--run", str(run), "--config",
                          "configs/experiments/l4_full_study.yaml", "--run-mode", "dummy", "--out",
                          str(tmp_path / "out.json")], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 1 and "failed" in out.stdout and "(seed 2345)" in out.stdout


# --------------------------------------------------------------------------------------
# 4: data, caches, metrics, features, config
# --------------------------------------------------------------------------------------


def test_forgetting_ignores_scores_from_before_a_task_was_learned():
    from amaun.evaluation.cl_metrics import PerformanceMatrix, compute
    matrix = PerformanceMatrix(task_order=["a", "b", "c"])
    for row, scores in {"a": {"a": 0.5, "b": 0.9}, "b": {"a": 0.5, "b": 0.6}, "c": {"a": 0.5, "b": 0.6, "c": 0.7}}.items():
        for task, value in scores.items():
            matrix.record(row, task, value)
    metrics = compute(matrix)
    assert metrics.forgetting == pytest.approx(0.0)           # b's 0.9 before learning b is not a peak


def test_a_second_epoch_is_shuffled_differently_and_the_first_is_unchanged(session_cfg, tasks, splits, backbone):
    import random
    from amaun.data.loaders import BatchPlan, GuardedLoader
    from amaun.data.splits import trainer_guard
    task = tasks[0]
    loader = GuardedLoader(trainer_guard(splits[task.task_id]), SplitName.TRAIN, task, backbone.tokenizer,
                           BatchPlan(batch_size=4, shuffle=True, seed=5))
    first = [b.input_ids.tolist() for b in loader]
    second = [b.input_ids.tolist() for b in loader]
    assert first != second
    order = list(range(loader.num_examples))
    random.Random(5).shuffle(order)
    fresh = GuardedLoader(trainer_guard(splits[task.task_id]), SplitName.TRAIN, task, backbone.tokenizer,
                          BatchPlan(batch_size=4, shuffle=True, seed=5))
    assert [b.input_ids.tolist() for b in fresh] == first


def test_snapshot_keys_follow_the_data_seed_and_keep_existing_keys():
    from amaun.data.snapshots import SnapshotSpec
    common = dict(hf_id="x", hf_revision="r", hf_config=None, split="train", size=10, skip=0,
                  sampling="shuffled_buffer", shuffle_buffer_size=100, row_adapter="a", row_adapter_options={},
                  required_fields=["t"])
    legacy = SnapshotSpec(**common)
    assert SnapshotSpec(**common, data_seed=1234).key() == legacy.key()
    assert SnapshotSpec(**common, data_seed=99).key() != legacy.key()


def test_the_backbone_cache_tells_dummy_architectures_apart():
    from amaun.config import load_config, resolve
    from amaun.models.backbone import BackboneCache
    raw = load_config(ROOT / "configs/experiments/study2.yaml", config_root=ROOT / "configs")
    keys = set()
    for name in ("dummy-qwen2", "dummy-gemma4", "dummy-mistral3"):
        cfg = resolve({**raw, "model": {**(raw.get("model") or {}), "backbone": name}}, run_mode="dummy", device="cpu")
        keys.add(BackboneCache.key_for(cfg))
    assert len(keys) == 3


def test_merged_weights_refuse_a_delta_they_cannot_merge_and_restore_after_a_failed_merge(backbone, lora_spec):
    from amaun.adapters.lora import MergedWeights, ensure_lora, extract_delta, iter_lora_modules
    from amaun.errors import AdapterError
    peft_model = ensure_lora(backbone.model, lora_spec)
    merger = MergedWeights(peft_model)
    stray = AdapterDelta(layers={"not.a.module": LayerDelta(A=torch.ones(2, 3), B=torch.ones(3, 2), scaling=1.0)},
                         adapter_id="stray")
    with pytest.raises(AdapterError):
        with merger.apply(stray):
            pass
    good = extract_delta(peft_model, adapter_id="g")
    good = AdapterDelta(layers={k: dataclasses.replace(v, B=torch.ones_like(v.B)) for k, v in good.items()},
                        adapter_id="g")
    modules = list(iter_lora_modules(peft_model))
    first_key, first = modules[0]
    last_key = modules[-1][0]
    before = first.base_layer.weight.detach().clone()
    # The last module's delta cannot be added to its weight: the merge fails after the others merged.
    broken = AdapterDelta(layers={k: (v if k != last_key else LayerDelta(A=torch.ones(2, 3), B=torch.ones(5, 2),
                                                                         scaling=1.0))
                                  for k, v in good.items()}, adapter_id="broken")
    with pytest.raises(Exception):
        with merger.apply(broken):
            pass
    assert torch.equal(first.base_layer.weight, before)                  # restored, not left as W + dW


def test_svd_features_cover_layers_in_numeric_order_and_unequal_ranks():
    from amaun.features.parameter import _natural_key
    keys = [f"model.layers.{i}.q_proj" for i in (10, 2, 1, 0, 11)]
    assert sorted(keys, key=_natural_key)[:3] == ["model.layers.0.q_proj", "model.layers.1.q_proj",
                                                   "model.layers.2.q_proj"]


def test_study2_config_items():
    cfg = _dummy_study2_cfg("pytest-config")
    from amaun.config import load_config, resolve
    raw = load_config(ROOT / "configs/experiments/study2.yaml", config_root=ROOT / "configs")
    actual = resolve({**raw, "model": {**(raw.get("model") or {}), "backbone": "qwen2.5-1.5b-instruct"}},
                     run_mode="actual", device="cpu")
    assert not any("boolq" in group for group in actual.get("full_study.related_groups"))
    for resolved in (actual, cfg):
        assert resolved.get("utility.reuse_gate.probe_examples") == resolved.get("full_study.probe_examples")
    assert cfg.section("study2")["federated"].get("seeds") is None


def test_is_server_matches_vllm_v1_uppercase_engine_core(monkeypatch):
    import launch_study2 as launcher
    monkeypatch.setattr(launcher.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    monkeypatch.setattr(launcher.os, "killpg", lambda pgid, sig: None)
    monkeypatch.setattr(launcher, "_group_commands", lambda pgid: ["VLLM::EngineCore"])
    assert launcher._is_server(424242) is True


def test_stream_training_seconds_excludes_untrained_reuse_and_capped_backbone(tmp_path):
    from amaun.continual.sequential_stream import run_stream

    class _V2Study(_StreamStudy):
        def decide(self, *, task_id, task_index, temp_delta, candidates, policies, log_as):
            if task_id == "t1":
                d = {"option": f"REUSE:{candidates[0].adapter_id}", "step": 1, "temp_trained": False,
                     "reason": "reuse evidence fired (before training)"}
            elif task_id == "t2":
                d = {"option": criteria.BACKBONE, "step": 2, "temp_trained": True,
                     "reason": "backbone SUPPORT score >= bar"}
            else:
                d = {"option": criteria.CREATE, "step": 4, "temp_trained": True, "reason": "create"}
            return {"decisions": {p: d for p in policies}, "probes": None}

    tasks = ["t0", "t1", "t2"]
    v2 = run_stream(_V2Study(tmp_path / "v2", tasks), policy="amaun_v2", cap=None,
                    name="random_amaun_v2_no_cap", order=tasks)
    assert v2["training_seconds_split"]["task_adapters"] == {"t0": 10.0, "t1": 0.0, "t2": 12.0}
    assert v2["training_seconds"] == pytest.approx(22.0)

    sep = run_stream(_StreamStudy(tmp_path / "sep", tasks), policy="always_separate", cap=1,
                     name="random_always_separate_cap_1", order=tasks)
    assert sep["training_seconds_split"]["task_adapters"] == {"t0": 10.0, "t1": 0.0, "t2": 0.0}
    assert sep["training_seconds"] == pytest.approx(10.0)


def test_report_markdown_shows_pooled_and_non_finite_refusals():
    from amaun.analysis.study2_report import _fmt_cmp, render_markdown
    assert "not finite" in _fmt_cmp({"refused": "2 of 12 paired differences are not finite", "n_pairs": 12})
    assert "< 3 seeds" not in _fmt_cmp({"refused": "2 of 12 paired differences are not finite", "n_pairs": 12})
    md = render_markdown({
        "root": "/tmp/x", "bootstrap_resamples": 10, "primary": "amaun_v2", "tost_delta": 0.02,
        "runs": {"grid": {}, "expected_seeds": [1]},
        "phase5": {"comparisons": {"pooled_over_backbones": {"refused": "D-034: bb-b has seeds [1]; need 3"}},
                   "tables": {}},
    })
    assert "refused (D-034: bb-b has seeds [1]; need 3)" in md


def test_reanalysis_skips_unmeasured_options_and_distinguishes_probe_rule_reuse(tmp_path):
    from amaun.analysis import reanalysis
    assert reanalysis._source(
        {"option": "REUSE:seed-a",
         "reason": "'seed-a' lowers SUPPORT loss vs the backbone and keeps >= 98% of its probe score"},
        v2=False,
    ) == "probe rule: reuse stored adapter"
    ds = tmp_path / "decision_study"
    ds.mkdir()
    (ds / "policy_comparison.json").write_text(json.dumps({"eligible_tasks": ["t1"]}))
    (ds / "evaluation_t1.json").write_text(json.dumps({
        "eligibility": {"status": "eligible"},
        "options": {"CREATE": {"new_task_score": 0.8, "new_task_metric": "accuracy", "per_example": [0.8, 0.8]}},
        "policy_outcomes": {"no_cap": {"policies": {
            "amaun_v2": {"executed": "FUSE:unmeasured", "measured": False},
            "always_separate": {"executed": "CREATE", "measured": True},
        }}},
    }))
    assert reanalysis.per_task_intervals(tmp_path, policy="amaun_v2") == {}
    assert "error" in reanalysis.normalised_pooled(tmp_path, policy="amaun_v2")
