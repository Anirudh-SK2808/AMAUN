"""Units and paths review of 0f700ef (2026-12-18): the validation loss in chunks, the quality probe
timed as the runs call it, and the backbone's frozen counts named for what they count."""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.config import load_config, resolve
from amaun.continual.full_study import FullStudy
from amaun.continual.study2 import Study2

ROOT = Path(__file__).resolve().parents[1]


def _dummy_data():
    from amaun.experiment import prepare_data
    raw = load_config(ROOT / "configs" / "experiments" / "study2.yaml", config_root=ROOT / "configs")
    cfg = resolve(raw, run_mode="dummy", experiment_id="pytest-review-units")
    return cfg, prepare_data(cfg)


# --------------------------------------------------------------------------------------
# 1.1 the validation loss follows training.output_loss_chunk
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"])
def test_validation_loss_in_chunks_equals_the_full_logits(name):
    from amaun.manager.bootstrap import _validation_loss
    from tests.test_output_loss import _delta, _lora
    backbone, model = _lora(name)
    _, data = _dummy_data()
    task = next(t for t in data.tasks if t.task_id == "sum")
    delta = _delta(model, seed=7)
    args = (model, delta, task, data.splits["sum"], backbone.tokenizer, backbone.device)
    full = _validation_loss(*args, max_examples=6, batch_size=4)
    chunked = _validation_loss(*args, max_examples=6, batch_size=4, chunk=3)
    assert full == pytest.approx(chunked, rel=1e-5, abs=1e-6) and full == full


def test_full_study_loss_passes_the_output_loss_chunk(monkeypatch):
    import amaun.continual.full_study as full_study
    seen = {}
    monkeypatch.setattr(full_study, "_validation_loss", lambda *a, **kw: seen.update(kw) or 1.5)

    def stub(chunk):
        return SimpleNamespace(
            ckpt=SimpleNamespace(cache=lambda name, _c={}: _c), _delta_key=lambda d: "k", tasks={"sum": None},
            splits={"sum": None}, peft_model=None, backbone=SimpleNamespace(tokenizer=None, device="cpu"),
            study=SimpleNamespace(supervision_loss_examples=8), cfg=SimpleNamespace(get=lambda key: 16),
            _output_loss_chunk=lambda: chunk)

    assert FullStudy._loss(stub(1024), None, "sum") == 1.5 and seen["chunk"] == 1024 and seen["batch_size"] == 16
    FullStudy._loss(stub(None), None, "sum")            # Study 1: no chunk, the registered path
    assert seen["chunk"] is None


# --------------------------------------------------------------------------------------
# 1.2 the quality probe is timed on pairs, as the runs call it; 2.3 syncs
# --------------------------------------------------------------------------------------

def test_timing_probe_times_the_quality_probe_on_pairs_and_the_chunked_loss(monkeypatch):
    import amaun.features.extractor as extractor
    import amaun.manager.bootstrap as bootstrap
    from amaun.adapters.lora import LoRASpec
    from amaun.continual.decision_study import StudyConfig
    from amaun.continual.full_study import FullStudyConfig
    from amaun.training.lora_trainer import TrainingConfig
    from tests.test_output_loss import _lora

    cfg, data = _dummy_data()
    backbone, model = _lora("dummy-qwen2")
    train_cfg = TrainingConfig.from_config(cfg.section("training"))
    study = Study2.__new__(Study2)
    study.cfg, study.splits = cfg, data.splits
    study.tasks = {t.task_id: t for t in data.tasks if t.task_id == "sum"}
    study.study = StudyConfig.from_config(cfg)
    study.full = FullStudyConfig.from_config(cfg, lora_learning_rate=train_cfg.learning_rate)
    study.peft_model, study.backbone, study.vllm, study.stream_test_engine = model, backbone, None, "hf_stream"
    study.stream_evaluator = SimpleNamespace(generation=SimpleNamespace(batch_size=4))
    study.runner = SimpleNamespace(train_cfg=train_cfg, lora_spec=LoRASpec.from_config(cfg.section("lora")),
                                   ensure_representation=lambda t: None,
                                   _build_contexts=lambda t, i, d, candidates: {})
    study._generation_cap = lambda task_id: 8
    study._eval_model = lambda delta: contextlib.nullcontext(model)
    study._timed_generate = lambda m, prompts, k: 0.01 * k

    monkeypatch.setattr(FullStudy, "_timing_probe",
                        lambda self: {"costs": {t: {"loss_example": 0.5, "gen_example": 1.0} for t in self.tasks}})
    quality_batches, loss_calls = [], []
    monkeypatch.setattr(extractor, "probe_quality",
                        lambda m, d, batches, device, ece_bins: quality_batches.extend(len(b.input_ids) for b in batches))
    monkeypatch.setattr(bootstrap, "_validation_loss", lambda *a, **kw: loss_calls.append(kw) or 1.0)

    costs = study._timing_probe()["costs"]["sum"]
    n_val = len(list(__import__("amaun.data.splits", fromlist=["utility_guard"]).utility_guard(
        data.splits["sum"]).get(__import__("amaun.data.splits", fromlist=["SplitName"]).SplitName.VALIDATION)))
    assert quality_batches and max(quality_batches) <= 2                      # pairs, never batch 16
    features = cfg.section("features")
    per_call = max(int(features.get("semantic", {}).get("hidden_probe_examples", 8)),
                   int(features.get("performance", {}).get("max_eval_examples", 8)))
    assert sum(quality_batches) == min(per_call, n_val)                       # runner._build_contexts' count
    assert costs["quality_example"] != 0.5                                    # not Study 1's batch-16 probe
    assert loss_calls == [{"max_examples": min(train_cfg.batch_size, n_val), "batch_size": train_cfg.batch_size,
                           "chunk": train_cfg.output_loss_chunk}]
    assert train_cfg.output_loss_chunk                                         # the dummy tier sets 4
    assert costs["gen_example_hf"] == pytest.approx(costs["loss_example"] + 0.5)   # derived from Study 1's probe


# --------------------------------------------------------------------------------------
# 2.1 the backbone's frozen counts
# --------------------------------------------------------------------------------------

def test_frozen_counts_name_tensors_and_weights_apart():
    from amaun.models.backbone import freeze_backbone
    model = torch.nn.Sequential(torch.nn.Embedding(10, 4), torch.nn.Linear(4, 3))
    tensors, weights = freeze_backbone(model)
    assert (tensors, weights) == (3, 10 * 4 + 4 * 3 + 3)
    assert not any(p.requires_grad for p in model.parameters())
