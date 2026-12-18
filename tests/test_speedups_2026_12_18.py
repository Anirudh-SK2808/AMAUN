"""Speed review of the Phase 0 projection (2026-12-18): each speedup gives the same numbers.

Bit for bit: the quality probe's statistics on the CPU, the loss without checkpoint's wrapper when no
gradient is taken, the fusion coefficients read in one transfer, and the stream evaluator's scores and
predictions without the loss pass.  On a GPU the quality statistics move from CPU to GPU arithmetic
(rounding only; checked on the run host)."""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn

from amaun.adapters.lora import ensure_lora
from amaun.data.preprocess import IGNORE_INDEX
from amaun.data.splits import evaluator_guard
from amaun.evaluation.evaluator import Evaluator
from amaun.features.performance import confidence_entropy_ece
from amaun.models.generation import GenerationConfig
from tests.conftest import make_delta


def _ece_before(logits: torch.Tensor, labels: torch.Tensor, *, bins: int) -> dict[str, float]:
    """The implementation before the speedup, verbatim: all positions, softmax, then the mask."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = labels[:, 1:] != IGNORE_INDEX
    if mask.sum() == 0:
        return {"confidence": float("nan"), "entropy": float("nan"), "ece": float("nan"),
                "token_accuracy": float("nan")}
    probabilities = torch.softmax(shift_logits, dim=-1)
    max_prob, predicted = probabilities.max(dim=-1)
    log_probabilities = torch.log_softmax(shift_logits, dim=-1)
    entropy = -(probabilities * log_probabilities).sum(dim=-1)
    flat_mask = mask.reshape(-1)
    confidence = max_prob.reshape(-1)[flat_mask]
    correct = (predicted.reshape(-1)[flat_mask] == shift_labels.reshape(-1)[flat_mask]).float()
    entropy_masked = entropy.reshape(-1)[flat_mask]
    total = confidence.numel()
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        in_bin = (confidence > low) & (confidence <= high) if index > 0 else (confidence <= high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(float(correct[in_bin].mean()) - float(confidence[in_bin].mean()))
    return {"confidence": float(confidence.mean()), "entropy": float(entropy_masked.mean()),
            "ece": float(ece), "token_accuracy": float(correct.mean())}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab", [50, 4096])
def test_quality_statistics_on_the_answer_rows_are_bit_identical_on_the_cpu(dtype, vocab):
    generator = torch.Generator().manual_seed(vocab)
    logits = (3 * torch.randn(3, 17, vocab, generator=generator)).to(dtype)
    labels = torch.randint(0, vocab, (3, 17), generator=generator)
    labels[:, :9] = IGNORE_INDEX                  # prompts
    labels[1, :13] = IGNORE_INDEX                 # a shorter answer
    labels[2, 15:] = IGNORE_INDEX                 # padding after the answer
    labels[0, 10] = int(logits[0, 9].float().argmax())  # one correct prediction at least
    assert confidence_entropy_ece(logits, labels, bins=10) == _ece_before(logits, labels, bins=10)
    labels[:] = IGNORE_INDEX
    assert all(v != v for v in confidence_entropy_ece(logits, labels, bins=10).values())


@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"])
@torch.no_grad()
def test_quality_statistics_of_real_logits_are_unchanged(name):
    from tests.test_output_loss import _batch, _lora
    backbone, model = _lora(name)
    batch = _batch(backbone)
    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
    assert confidence_entropy_ece(logits, batch.labels, bins=10) == _ece_before(logits.cpu(), batch.labels.cpu(), bins=10)


@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"])
def test_the_loss_without_a_backward_pass_skips_the_checkpoint_bit_for_bit(name):
    from amaun.training.output_loss import lm_loss
    from tests.test_output_loss import _batch, _lora
    backbone, model = _lora(name)
    head = model.get_base_model()
    batch = _batch(backbone)
    model.eval()
    with torch.enable_grad():
        checkpointed = lm_loss(head, batch, chunk=3, call=model).detach()
    with torch.inference_mode():
        direct = lm_loss(head, batch, chunk=3, call=model)
    assert torch.equal(checkpointed, direct.clone())


def test_fusion_coefficients_read_in_one_transfer_equal_the_per_module_values():
    from amaun.fusion.layerwise import FusionConfig, build_fused_model, build_optimizer, teardown_fused_model

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = nn.Linear(8, 6, bias=False)
            self.l1 = nn.Linear(8, 6, bias=False)

    components = [make_delta(s, f"c{s}", rank=4, layers=2, d_in=8, d_out=6) for s in (1, 2)]
    for component in components:
        component.layers = {k: component.layers[k] for k in ("l0", "l1")}
    for parameterisation in ("softmax_k", "free"):
        cfg = FusionConfig(parameterisation=parameterisation, granularity="layerwise", init_value=0.5,
                           alpha_learning_rate=0.05, storage="keep_components", refactorize_rank=None,
                           train_lora_params=True, freeze_source_adapters=True, steps=3, lora_learning_rate=0.01)
        model = Tiny()
        state = build_fused_model(model, components, cfg)
        try:
            optimizer = build_optimizer(state, cfg)
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                (model.l0(torch.randn(4, 8)).pow(2).mean() + model.l1(torch.randn(4, 8)).pow(2).mean()).backward()
                optimizer.step()
            assert state.alpha_by_layer() == {k: m.alpha_values() for k, m in state.modules.items()}
        finally:
            teardown_fused_model(state)


def test_the_stream_evaluator_skips_only_a_loss_no_metric_reads(session_cfg, backbone, tasks, splits, lora_spec):
    model = ensure_lora(backbone.model, lora_spec)
    generation = GenerationConfig.from_config(session_cfg.section("generation"))
    plain = Evaluator(backbone, generation, max_examples=2, batch_size=2)
    lean = Evaluator(backbone, generation, max_examples=2, batch_size=2)
    lean.loss_only_for_perplexity = True
    task = tasks[1]
    assert "perplexity" not in task.metrics
    a = plain.evaluate(task, evaluator_guard(splits[task.task_id]), model=model, adapter_id=None)
    b = lean.evaluate(task, evaluator_guard(splits[task.task_id]), model=model, adapter_id=None)
    assert a.metrics == b.metrics and a.primary_score == b.primary_score and a.per_example == b.per_example
    assert a.mean_token_loss is not None and b.mean_token_loss is None
    # A task that reports perplexity keeps its loss pass.
    with_ppl = dataclasses.replace(task, metrics=list(task.metrics) + ["perplexity"])
    c = lean.evaluate(with_ppl, evaluator_guard(splits[task.task_id]), model=model, adapter_id=None)
    assert c.mean_token_loss == a.mean_token_loss and "perplexity" in c.metrics


def test_only_study2_turns_the_stream_loss_off():
    from types import SimpleNamespace

    from amaun.continual.full_study import FullStudy
    from amaun.continual.study2 import Study2
    assert FullStudy._stream_loss_only_for_perplexity(SimpleNamespace()) is False
    assert Study2._stream_loss_only_for_perplexity(SimpleNamespace()) is True
