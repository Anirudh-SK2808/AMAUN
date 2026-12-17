"""D-034: gradient checkpointing gives the same gradients on every Study 2 training path, on the
three dummy architectures -- plain LoRA, the fused modules the O-LoRA / InfLoRA branches train
through, SAPT's routed model (router weights read inside the layers), and fusion + KD end to end."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.lora import LoRASpec, ensure_lora, iter_lora_modules, zero_delta_
from amaun.baselines.continual_lora import Router, RoutedModel
from amaun.config import load_config, resolve
from amaun.data.preprocess import TokenizedBatch
from amaun.fusion.layerwise import FusionConfig, build_fused_model, teardown_fused_model
from amaun.fusion.optimize import run_fusion_kd
from amaun.models.backbone import _load, assert_fingerprint_unchanged
from amaun.training.checkpointing import checkpointing
from amaun.training.kd import KDConfig

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"]
_LOADED: dict[str, object] = {}


def _cfg(name: str):
    raw = load_config(ROOT / "configs" / "experiments" / "main_bootstrap.yaml", config_root=ROOT / "configs")
    raw["model"] = {**raw.get("model", {}), "backbone": name}
    return resolve(raw, run_mode="dummy", experiment_id=f"pytest-gc-{name}")


def _lora(name: str):
    if name not in _LOADED:
        _LOADED[name] = _load(_cfg(name))
    backbone = _LOADED[name]
    return backbone, ensure_lora(backbone.model, LoRASpec.from_config(_cfg(name).section("lora")))


def _delta(model, *, seed: int, scale: float = 0.05) -> AdapterDelta:
    generator = torch.Generator().manual_seed(seed)
    layers = {}
    for key, module in iter_lora_modules(model):
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        layers[key] = LayerDelta(A=scale * torch.randn(a.shape, generator=generator),
                                 B=scale * torch.randn(b.shape, generator=generator), scaling=2.0)
    return AdapterDelta(layers=layers, adapter_id=f"d{seed}")


def _batch(backbone, rows: int = 2) -> TokenizedBatch:
    ids = torch.tensor([[5, 17, 42, 9, 3, 77, 120, 64, 11, 30, 8, 2]] * rows, dtype=torch.long, device=backbone.device)
    labels = ids.clone()
    labels[:, :6] = -100
    return TokenizedBatch(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, prompt_lengths=[6] * rows)


def _grads(model, params, step, enabled: bool) -> list[torch.Tensor]:
    for p in params:
        p.grad = None
    torch.manual_seed(0)                       # same dropout masks in both runs
    model.train()
    with checkpointing(model, enabled):
        step().backward()
    model.eval()
    return [p.grad.detach().clone() for p in params]


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> None:
    assert len(a) == len(b) and a
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-5), float((x - y).abs().max())


@pytest.mark.parametrize("name", ARCHS)
def test_plain_lora_gradients_match(name):
    backbone, model = _lora(name)
    zero_delta_(model)
    from amaun.adapters.lora import load_delta_into
    load_delta_into(model, _delta(model, seed=1))
    params = [p for p in model.parameters() if p.requires_grad]
    batch = _batch(backbone)
    step = lambda: model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels).loss  # noqa: E731
    _same(_grads(backbone.model, params, step, False), _grads(backbone.model, params, step, True))
    assert not backbone.model.is_gradient_checkpointing        # switched off again
    zero_delta_(model)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="gc plain")


@pytest.mark.parametrize("name", ARCHS)
def test_fused_branch_gradients_match(name):
    """The O-LoRA / InfLoRA branch path: earlier branches frozen, the last one trained."""
    backbone, model = _lora(name)
    zero_delta_(model)
    cfg = FusionConfig(parameterisation="free", granularity="layerwise", init_value=1.0, alpha_learning_rate=0.0,
                       storage="keep_components", refactorize_rank=None, train_lora_params=True,
                       freeze_source_adapters=True, steps=0, lora_learning_rate=1e-3)
    state = build_fused_model(backbone.model, [_delta(model, seed=2), _delta(model, seed=3)], cfg)
    try:
        params = []
        for module in state.modules.values():
            module.fusion_logit.requires_grad_(False)
            params += [module.component_A(1), module.component_B(1)]
        for p in params:
            p.requires_grad_(True)
        batch = _batch(backbone)
        step = lambda: backbone.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,  # noqa: E731
                                      labels=batch.labels).loss
        _same(_grads(backbone.model, params, step, False), _grads(backbone.model, params, step, True))
    finally:
        teardown_fused_model(state)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="gc fused")


def test_sapt_routed_gradients_match_including_the_router():
    """SAPT: the router's weights are computed outside the layers and read inside them."""
    backbone, model = _lora("dummy-qwen2")
    zero_delta_(model)
    hidden = backbone.model.get_input_embeddings().weight.shape[1]
    router = Router(hidden, 8, seed=4)
    router.add_task(seed=5)
    router.add_task(seed=6)
    routed = RoutedModel(SimpleNamespace(backbone=backbone), [_delta(model, seed=7), _delta(model, seed=8)], router,
                         trainable_last=True)
    try:
        params = [m.component_A(1) for m in routed.modules.values()] + \
                 [m.component_B(1) for m in routed.modules.values()] + [router.query, *router.keys]
        batch = _batch(backbone)
        step = lambda: routed(input_ids=batch.input_ids, attention_mask=batch.attention_mask,  # noqa: E731
                              labels=batch.labels).loss
        off, on = _grads(backbone.model, params, step, False), _grads(backbone.model, params, step, True)
        _same(off, on)
        assert float(on[-3].abs().sum()) > 0          # the router's query received a gradient
    finally:
        routed.teardown()
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="gc sapt")


@pytest.mark.parametrize("name", ARCHS)
def test_fusion_kd_is_unchanged_by_checkpointing(name):
    backbone, model = _lora(name)
    zero_delta_(model)
    old, new = _delta(model, seed=9), _delta(model, seed=10)
    fusion = FusionConfig(parameterisation="free", granularity="layerwise", init_value=1.0, alpha_learning_rate=1e-2,
                          storage="keep_components", refactorize_rank=None, train_lora_params=True,
                          freeze_source_adapters=True, steps=3, lora_learning_rate=1e-3)
    kd = KDConfig(enabled=True, lam=0.1, temperature=2.0, teacher="pre_merge_old_adapter", retention_examples=2,
                  top_p_truncation=None)
    out = {}
    for enabled in (False, True):
        torch.manual_seed(0)
        fused, record = run_fusion_kd(backbone=backbone, peft_model=model, components=[old, new],
                                      task_batches=[_batch(backbone)], retention_batches=[_batch(backbone, 1)],
                                      fusion_cfg=fusion, kd_cfg=kd, fused_adapter_id=f"gc-{enabled}",
                                      gradient_checkpointing=enabled)
        out[enabled] = (fused, [row["L_total"] for row in record.loss_trajectory])
        assert not backbone.model.is_gradient_checkpointing
    (off, off_losses), (on, on_losses) = out[False], out[True]
    assert off_losses == pytest.approx(on_losses, rel=1e-5, abs=1e-6)
    for key in off.layers:
        assert torch.allclose(off.layers[key].dense(), on.layers[key].dense(), atol=1e-6, rtol=1e-5)
    zero_delta_(model)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="gc fusion")


def test_checkpointing_is_off_for_study1_and_follows_training_for_study2():
    from amaun.continual.decision_study import DecisionStudy
    from amaun.continual.study2 import Study2
    stub = SimpleNamespace(runner=SimpleNamespace(train_cfg=SimpleNamespace(gradient_checkpointing=True)))
    assert DecisionStudy._fusion_checkpointing(stub) is False
    assert Study2._fusion_checkpointing(stub) is True
