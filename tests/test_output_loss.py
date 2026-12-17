"""D-034: the chunked output layer + loss (``amaun.training.output_loss``) gives the loss and the
gradients of the full-logit path on every Study 2 training path, on the three dummy architectures:
plain LoRA (and the adapter trainer end to end), the fused branches O-LoRA / InfLoRA train, SAPT's
routed model with its router, and fusion + KD end to end.  Gemma's soft-capping is reproduced; the
output layer never sees a prompt position or more than one chunk at once; Study 1 stays off."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.lora import LoRASpec, ensure_lora, iter_lora_modules, load_delta_into, zero_delta_
from amaun.baselines.continual_lora import Router, RoutedModel, _task_loss
from amaun.config import load_config, resolve
from amaun.data.preprocess import TokenizedBatch, masked_cross_entropy
from amaun.data.splits import trainer_guard
from amaun.errors import PreconditionError
from amaun.fusion.layerwise import FusionConfig, build_fused_model, teardown_fused_model
from amaun.fusion.optimize import backward_fusion_losses, run_fusion_kd
from amaun.models.backbone import _load, assert_fingerprint_unchanged
from amaun.training.checkpointing import checkpointing
from amaun.training.kd import KDConfig
from amaun.training.lora_trainer import TrainingConfig, train_adapter
from amaun.training.output_loss import lm_loss

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"]
_LOADED: dict[str, object] = {}


def _cfg(name: str):
    raw = load_config(ROOT / "configs" / "experiments" / "main_bootstrap.yaml", config_root=ROOT / "configs")
    raw["model"] = {**raw.get("model", {}), "backbone": name}
    return resolve(raw, run_mode="dummy", experiment_id=f"pytest-chunk-{name}")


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


def _batch(backbone, rows: int = 3) -> TokenizedBatch:
    """Rows with different prompt lengths and right padding, as the collator builds them."""
    ids = torch.tensor([[5, 17, 42, 9, 3, 77, 120, 64, 11, 30, 8, 2],
                        [6, 18, 43, 10, 4, 78, 121, 65, 12, 31, 0, 0],
                        [7, 19, 44, 11, 5, 79, 122, 66, 13, 32, 9, 0]][:rows], dtype=torch.long,
                       device=backbone.device)
    mask = (ids != 0).long()
    mask[0] = 1
    labels = ids.clone()
    for row, prompt in enumerate([6, 4, 7][:rows]):
        labels[row, :prompt] = -100
    labels[mask == 0] = -100
    return TokenizedBatch(input_ids=ids, attention_mask=mask, labels=labels, prompt_lengths=[6, 4, 7][:rows])


def _loss_and_grads(model, params, step) -> tuple[float, list[torch.Tensor]]:
    for p in params:
        p.grad = None
    torch.manual_seed(0)                       # the same dropout masks in every run
    model.train()
    with checkpointing(model, True):           # the registered Study 2 setting
        loss = step()
        loss.backward()
    model.eval()
    return float(loss.detach()), [p.grad.detach().clone() for p in params]


def _same(a: tuple[float, list[torch.Tensor]], b: tuple[float, list[torch.Tensor]]) -> None:
    assert a[0] == pytest.approx(b[0], rel=1e-5, abs=1e-6)
    assert len(a[1]) == len(b[1]) and a[1]
    for x, y in zip(a[1], b[1]):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-4), float((x - y).abs().max())


@pytest.mark.parametrize("chunk", [1, 3, 1024])
@pytest.mark.parametrize("name", ARCHS)
def test_plain_lora_loss_and_gradients_match(name, chunk):
    backbone, model = _lora(name)
    zero_delta_(model)
    load_delta_into(model, _delta(model, seed=1))
    params = [p for p in model.parameters() if p.requires_grad]
    batch = _batch(backbone)
    full = _loss_and_grads(backbone.model, params, lambda: masked_cross_entropy(
        model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits, batch.labels))
    own = _loss_and_grads(backbone.model, params, lambda: model(
        input_ids=batch.input_ids, attention_mask=batch.attention_mask, labels=batch.labels).loss)
    chunked = _loss_and_grads(backbone.model, params, lambda: lm_loss(backbone.model, batch, chunk=chunk, call=model))
    _same(full, chunked)
    _same(own, chunked)                        # the model's own loss, which the baselines used
    assert not backbone.model.get_output_embeddings()._forward_pre_hooks     # the hook is gone
    zero_delta_(model)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="chunk plain")


def test_gemma_soft_capping_is_reproduced():
    """The real Gemma 4 caps its logits (30.0); the dummy does not, so one is set here, small
    enough to change the loss."""
    backbone, model = _lora("dummy-gemma4")
    zero_delta_(model)
    load_delta_into(model, _delta(model, seed=2, scale=0.5))
    text = backbone.model.config.get_text_config()
    params = [p for p in model.parameters() if p.requires_grad]
    batch = _batch(backbone)
    full = lambda: masked_cross_entropy(model(input_ids=batch.input_ids,  # noqa: E731
                                              attention_mask=batch.attention_mask).logits, batch.labels)
    try:
        uncapped = _loss_and_grads(backbone.model, params, full)
        text.final_logit_softcapping = 0.5
        capped = _loss_and_grads(backbone.model, params, full)
        chunked = _loss_and_grads(backbone.model, params, lambda: lm_loss(backbone.model, batch, chunk=2, call=model))
    finally:
        text.final_logit_softcapping = None
        zero_delta_(model)
    assert abs(capped[0] - uncapped[0]) > 1e-3          # the cap matters at this size
    _same(capped, chunked)


def test_unreproduced_logit_scaling_is_refused():
    backbone, model = _lora("dummy-qwen2")
    text = backbone.model.config.get_text_config()
    text.logit_scale = 0.25
    try:
        with pytest.raises(PreconditionError, match="logit_scale"):
            lm_loss(backbone.model, _batch(backbone), chunk=4, call=model)
    finally:
        del text.logit_scale
    assert not backbone.model.get_output_embeddings()._forward_pre_hooks


def test_the_output_layer_sees_only_answer_positions_one_chunk_at_a_time():
    backbone, model = _lora("dummy-qwen2")
    zero_delta_(model)
    batch = _batch(backbone)
    answers = int((batch.labels[:, 1:] != -100).sum())
    rows: list[int] = []
    head = backbone.model.get_output_embeddings()
    handle = head.register_forward_hook(lambda _m, args, _o: rows.append(args[0].reshape(-1, args[0].shape[-1]).shape[0]))
    try:
        model.train()
        lm_loss(backbone.model, batch, chunk=4, call=model).backward()
        model.eval()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    model_call, chunks = rows[0], rows[1:]
    assert model_call == batch.input_ids.shape[0]          # the model's own call: one position per row
    assert max(chunks) <= 4
    assert sum(chunks) == 2 * answers                      # every answer position, once more in backward
    assert answers < batch.input_ids.numel()


@pytest.mark.parametrize("name", ARCHS)
def test_fused_branch_loss_and_gradients_match(name):
    """O-LoRA / InfLoRA: ``_task_loss`` off (the model's own loss) and on, earlier branch frozen."""
    backbone, model = _lora(name)
    zero_delta_(model)
    cfg = FusionConfig(parameterisation="free", granularity="layerwise", init_value=1.0, alpha_learning_rate=0.0,
                       storage="keep_components", refactorize_rank=None, train_lora_params=True,
                       freeze_source_adapters=True, steps=0, lora_learning_rate=1e-3)
    state = build_fused_model(backbone.model, [_delta(model, seed=3), _delta(model, seed=4)], cfg)
    try:
        params = []
        for module in state.modules.values():
            module.fusion_logit.requires_grad_(False)
            params += [module.component_A(1), module.component_B(1)]
        for p in params:
            p.requires_grad_(True)
        batch = _batch(backbone)
        off = _loss_and_grads(backbone.model, params, lambda: _task_loss(
            backbone.model, batch, SimpleNamespace(output_loss_chunk=None)))
        on = _loss_and_grads(backbone.model, params, lambda: _task_loss(
            backbone.model, batch, SimpleNamespace(output_loss_chunk=3)))
        _same(off, on)
    finally:
        teardown_fused_model(state)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="chunk fused")


@pytest.mark.parametrize("name", ARCHS)
def test_sapt_routed_loss_and_gradients_match_including_the_router(name):
    backbone, model = _lora(name)
    zero_delta_(model)
    hidden = backbone.model.get_input_embeddings().weight.shape[1]
    router = Router(hidden, 8, seed=5)
    router.add_task(seed=6)
    router.add_task(seed=7)
    routed = RoutedModel(SimpleNamespace(backbone=backbone), [_delta(model, seed=8), _delta(model, seed=9)], router,
                         trainable_last=True)
    try:
        params = [m.component_A(1) for m in routed.modules.values()] + \
                 [m.component_B(1) for m in routed.modules.values()] + [router.query, *router.keys]
        batch = _batch(backbone)
        off = _loss_and_grads(backbone.model, params, lambda: _task_loss(
            backbone.model, batch, SimpleNamespace(output_loss_chunk=None), routed=routed))
        on = _loss_and_grads(backbone.model, params, lambda: _task_loss(
            backbone.model, batch, SimpleNamespace(output_loss_chunk=2), routed=routed))
        _same(off, on)
        assert float(on[1][-3].abs().sum()) > 0          # the router's query received a gradient
    finally:
        routed.teardown()
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="chunk sapt")


@pytest.mark.parametrize("name", ARCHS)
def test_one_fusion_step_has_the_same_gradients(name):
    """``backward_fusion_losses``: L_new chunked or not, L_KD unchanged; coefficients and both components."""
    backbone, model = _lora(name)
    zero_delta_(model)
    cfg = FusionConfig(parameterisation="free", granularity="layerwise", init_value=1.0, alpha_learning_rate=1e-2,
                       storage="keep_components", refactorize_rank=None, train_lora_params=True,
                       freeze_source_adapters=False, steps=1, lora_learning_rate=1e-3)
    kd = KDConfig(enabled=True, lam=0.1, temperature=2.0, teacher="pre_merge_old_adapter", retention_examples=2,
                  top_p_truncation=None)
    state = build_fused_model(backbone.model, [_delta(model, seed=10), _delta(model, seed=11)], cfg)
    try:
        params = [p for p in backbone.model.parameters() if p.requires_grad]
        batch, retention = _batch(backbone), _batch(backbone, 1)
        with torch.no_grad():
            teacher = backbone.model(input_ids=retention.input_ids, attention_mask=retention.attention_mask).logits
        runs = {}
        for chunk in (None, 3):
            for p in params:
                p.grad = None
            torch.manual_seed(0)
            backbone.model.train()
            with checkpointing(backbone.model, True):
                losses = backward_fusion_losses(backbone.model, batch, retention, teacher, kd_cfg=kd,
                                                output_loss_chunk=chunk)
            backbone.model.eval()
            runs[chunk] = ([float(x) for x in losses], [p.grad.detach().clone() for p in params])
        assert runs[None][0] == pytest.approx(runs[3][0], rel=1e-5, abs=1e-6)
        _same((runs[None][0][0], runs[None][1]), (runs[3][0][0], runs[3][1]))
    finally:
        teardown_fused_model(state)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="chunk fusion step")


@pytest.mark.parametrize("name", ARCHS)
def test_fusion_kd_end_to_end_with_the_chunked_task_loss(name):
    """Three steps of fusion + KD.  The losses agree; the fused adapters agree to Adam's resolution:
    a gradient component that is zero up to rounding still moves its parameter by about the learning
    rate, in either direction, so parameters are compared at that scale (1e-3 x 3 steps)."""
    backbone, model = _lora(name)
    zero_delta_(model)
    old, new = _delta(model, seed=10), _delta(model, seed=11)
    fusion = FusionConfig(parameterisation="free", granularity="layerwise", init_value=1.0, alpha_learning_rate=1e-2,
                          storage="keep_components", refactorize_rank=None, train_lora_params=True,
                          freeze_source_adapters=True, steps=3, lora_learning_rate=1e-3)
    kd = KDConfig(enabled=True, lam=0.1, temperature=2.0, teacher="pre_merge_old_adapter", retention_examples=2,
                  top_p_truncation=None)
    out = {}
    for chunk in (None, 3):
        torch.manual_seed(0)
        fused, record = run_fusion_kd(backbone=backbone, peft_model=model, components=[old, new],
                                      task_batches=[_batch(backbone)], retention_batches=[_batch(backbone, 1)],
                                      fusion_cfg=fusion, kd_cfg=kd, fused_adapter_id=f"chunk-{chunk}",
                                      gradient_checkpointing=True, output_loss_chunk=chunk)
        out[chunk] = (fused, [row["L_total"] for row in record.loss_trajectory])
    (off, off_losses), (on, on_losses) = out[None], out[3]
    assert off_losses == pytest.approx(on_losses, rel=1e-4, abs=1e-5)
    worst = max(float((off.layers[k].dense() - on.layers[k].dense()).abs().max()) for k in off.layers)
    assert worst < 3e-3 * 2.0 * 0.1, worst        # 3 steps x lr x scaling x |the other factor| (<= 0.1)
    zero_delta_(model)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase="chunk fusion")


def test_the_adapter_trainer_gives_the_same_adapter(session_cfg, backbone, tasks, splits, lora_spec):
    train_cfg = TrainingConfig.from_config(session_cfg.section("training"))
    assert train_cfg.output_loss_chunk is None                 # the shared configs stay off
    task = tasks[0]
    deltas, records = {}, {}
    for chunk in (None, 3):
        deltas[chunk], records[chunk] = train_adapter(
            backbone=backbone, task=task, guard=trainer_guard(splits[task.task_id]), lora_spec=lora_spec,
            train_cfg=dataclasses.replace(train_cfg, output_loss_chunk=chunk), resolved=session_cfg,
            adapter_id="chunk-trainer")             # the seed derives from the adapter id: keep it
    off = [row["loss"] for row in records[None].loss_trajectory]
    on = [row["loss"] for row in records[3].loss_trajectory]
    assert off and off == pytest.approx(on, rel=1e-5, abs=1e-6)
    for key in deltas[None].layers:
        assert torch.allclose(deltas[None].layers[key].dense(), deltas[3].layers[key].dense(), atol=1e-6, rtol=1e-4)


def test_off_for_study1_and_following_training_for_study2():
    from amaun.continual.decision_study import DecisionStudy
    from amaun.continual.study2 import Study2
    stub = SimpleNamespace(runner=SimpleNamespace(train_cfg=SimpleNamespace(output_loss_chunk=1024)))
    assert DecisionStudy._output_loss_chunk(stub) is None
    assert Study2._output_loss_chunk(stub) == 1024
    section = {"learning_rate": 1e-4, "epochs": 1, "batch_size": 16, "gradient_accumulation_steps": 1,
               "warmup_ratio": 0.0, "weight_decay": 0.0, "max_grad_norm": 1.0, "scheduler": "cosine",
               "gradient_checkpointing": True, "log_every_steps": 10}
    assert TrainingConfig.from_config(section).output_loss_chunk is None
    assert TrainingConfig.from_config({**section, "output_loss_chunk": 1024}).output_loss_chunk == 1024
