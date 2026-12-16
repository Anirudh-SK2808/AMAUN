"""C0 (D-031): every pipeline stage on every Study 2 architecture, on tiny random models.

Parametrised over the dummy tier's three architectures: the original Qwen2, a Gemma 4 multimodal
wrapper (sliding and global layers with different head dims; the last layers share KV and have
no k_proj / v_proj) and a Mistral 3 multimodal wrapper whose Pixtral vision tower has modules
named like the decoder's.  Specs: specs/rineng_study2_backbones/.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.lora import (
    LoRASpec,
    MergedWeights,
    ensure_lora,
    extract_delta,
    iter_lora_modules,
    load_delta_into,
    lora_scope_of,
    zero_delta_,
)
from amaun.config import load_config, resolve
from amaun.errors import ConfigError
from amaun.fusion.layerwise import FusionConfig, build_fused_model, collapse, teardown_fused_model
from amaun.models.backbone import (
    DUMMY_ARCHITECTURE,
    DUMMY_ARCHITECTURES,
    _load,
    assert_fingerprint_unchanged,
    backbone_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHS = ["dummy-qwen2", "dummy-gemma4", "dummy-mistral3"]
SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _cfg(name: str):
    raw = load_config(ROOT / "configs" / "experiments" / "main_bootstrap.yaml", config_root=ROOT / "configs")
    raw["model"] = {**raw.get("model", {}), "backbone": name}
    return resolve(raw, run_mode="dummy", experiment_id=f"pytest-{name}")


_LOADED: dict[str, object] = {}


def _backbone(name: str):
    """One instance per architecture for this module (outside the single-slot cache, which holds
    the session's Qwen2; tiny models only)."""
    if name not in _LOADED:
        _LOADED[name] = _load(_cfg(name))
    return _LOADED[name]


def _spec(name: str) -> LoRASpec:
    return LoRASpec.from_config(_cfg(name).section("lora"))


def _lora(name: str):
    backbone = _backbone(name)
    return backbone, ensure_lora(backbone.model, _spec(name))


def _expected_modules(name: str) -> int:
    if name == "dummy-qwen2":
        return len(SEVEN) * DUMMY_ARCHITECTURE["num_hidden_layers"]
    text = DUMMY_ARCHITECTURES[name.split("-")[1]]["text"]
    shared = text.get("num_kv_shared_layers", 0)
    return len(SEVEN) * text["num_hidden_layers"] - 2 * shared


def _random_delta(model, *, seed: int, scale: float = 0.1) -> AdapterDelta:
    generator = torch.Generator().manual_seed(seed)
    layers = {}
    for key, module in iter_lora_modules(model):
        a = module.lora_A["default"].weight
        b = module.lora_B["default"].weight
        layers[key] = LayerDelta(A=scale * torch.randn(a.shape, generator=generator),
                                 B=scale * torch.randn(b.shape, generator=generator), scaling=2.0)
    return AdapterDelta(layers=layers, adapter_id=f"random-{seed}")


def _ids(backbone):
    return torch.tensor([[5, 17, 42, 9, 3, 77, 120, 64, 11, 30]], dtype=torch.long, device=backbone.device)


@pytest.mark.parametrize("name", ARCHS)
def test_text_config_access(name):
    backbone = _backbone(name)
    if name == "dummy-qwen2":
        assert backbone.num_layers == DUMMY_ARCHITECTURE["num_hidden_layers"]
        assert backbone.hidden_size == DUMMY_ARCHITECTURE["hidden_size"]
    else:
        text = DUMMY_ARCHITECTURES[name.split("-")[1]]["text"]
        assert backbone.num_layers == text["num_hidden_layers"]
        assert backbone.hidden_size == text["hidden_size"]


@pytest.mark.parametrize("name", ARCHS)
def test_dummy_is_deterministic(name):
    assert backbone_fingerprint(_load(_cfg(name)).model) == _backbone(name).fingerprint


@pytest.mark.parametrize("name", ARCHS)
def test_lora_adapts_only_the_decoder(name):
    backbone, model = _lora(name)
    keys = [key for key, _ in iter_lora_modules(model)]
    assert len(keys) == _expected_modules(name) == model._amaun_adapted_modules
    scope = lora_scope_of(backbone.model)
    if name == "dummy-qwen2":
        assert scope is None
    else:
        assert scope == "model.language_model"
        assert all(key.startswith("model.language_model.layers.") for key in keys)
        assert not any("vision" in key or "audio" in key for key in keys)


def test_vision_tower_has_target_named_modules_that_stay_unadapted():
    """The reason for the scope: Pixtral's attention modules carry the decoder's names."""
    backbone, model = _lora("dummy-mistral3")
    tower = [n for n, m in backbone.model.named_modules()
             if "vision_tower" in n and isinstance(m, torch.nn.Linear) and n.split(".")[-1] in SEVEN]
    assert tower, "the tiny Pixtral tower should contain q_proj-style Linear modules"
    adapted = {key for key, _ in iter_lora_modules(model)}
    assert not any(t.replace("base_model.model.", "") in adapted for t in tower)


def test_gemma_kv_shared_layers_have_no_kv_modules():
    _, model = _lora("dummy-gemma4")
    text = DUMMY_ARCHITECTURES["gemma4"]["text"]
    layers, shared = text["num_hidden_layers"], text["num_kv_shared_layers"]
    keys = {key for key, _ in iter_lora_modules(model)}
    for index in range(layers):
        has_kv = any(f".layers.{index}.self_attn.k_proj" in k for k in keys)
        assert has_kv == (index < layers - shared)


def test_gemma_delta_shapes_differ_between_sliding_and_global_layers():
    _, model = _lora("dummy-gemma4")
    q_shapes = {module.base_layer.weight.shape for key, module in iter_lora_modules(model) if key.endswith("q_proj")}
    assert len(q_shapes) == 2


@pytest.mark.parametrize("name", ARCHS)
def test_delta_round_trip(name):
    _, model = _lora(name)
    delta = _random_delta(model, seed=11)
    load_delta_into(model, delta)
    back = extract_delta(model, adapter_id="back")
    zero_delta_(model)
    assert set(back.layers) == set(delta.layers)
    for key, layer in delta.items():
        assert torch.allclose(back.layers[key].dense(), layer.dense(), atol=1e-6)


@pytest.mark.parametrize("name", ARCHS)
@torch.no_grad()
def test_merged_matches_unmerged(name):
    backbone, model = _lora(name)
    model.eval()
    delta, ids = _random_delta(model, seed=12), _ids(backbone)
    zero_delta_(model)
    plain = model(input_ids=ids).logits
    load_delta_into(model, delta)
    installed = model(input_ids=ids).logits
    with MergedWeights(model).apply(delta) as merged_model:
        merged = merged_model(input_ids=ids).logits
    zero_delta_(model)
    assert not torch.allclose(installed, plain, atol=1e-4)
    assert torch.allclose(merged, installed, atol=1e-4, rtol=1e-4)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase=f"merged test {name}")


@pytest.mark.parametrize("name", ARCHS)
@torch.no_grad()
def test_fusion_matches_its_collapsed_delta(name):
    """The fused modules compute exactly what their collapsed (stored) adapter computes."""
    backbone, model = _lora(name)
    model.eval()
    old, new = _random_delta(model, seed=21), _random_delta(model, seed=22)
    cfg = FusionConfig(parameterisation="softmax_k", granularity="layerwise", init_value=0.5,
                       alpha_learning_rate=0.0, storage="keep_components", refactorize_rank=None,
                       train_lora_params=False, freeze_source_adapters=True, steps=0,
                       lora_learning_rate=0.0)
    ids = _ids(backbone)
    zero_delta_(model)
    state = build_fused_model(backbone.model, [old, new], cfg)   # as run_fusion_kd does
    try:
        fused_logits = model(input_ids=ids).logits
        stored, _ = collapse(state, [old, new], cfg, adapter_id="fused")
    finally:
        teardown_fused_model(state)
    assert len(state.modules) == _expected_modules(name)
    load_delta_into(model, stored)
    installed = model(input_ids=ids).logits
    zero_delta_(model)
    assert torch.allclose(fused_logits, installed, atol=1e-4, rtol=1e-4)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase=f"fusion test {name}")


@pytest.mark.parametrize("name", ARCHS)
def test_training_steps_move_only_lora_and_keep_the_fingerprint(name):
    backbone, model = _lora(name)
    zero_delta_(model)
    delta = _random_delta(model, seed=31, scale=0.01)
    load_delta_into(model, delta)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    optimiser = torch.optim.AdamW(params, lr=1e-2)
    ids = _ids(backbone)
    for _ in range(3):
        optimiser.zero_grad()
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        assert all(p.grad is not None for p in params)
        optimiser.step()
    after = extract_delta(model, adapter_id="after")
    zero_delta_(model)
    assert any(not torch.allclose(after.layers[k].dense(), delta.layers[k].dense()) for k in delta.layers)
    assert_fingerprint_unchanged(backbone.model, backbone.fingerprint, phase=f"training test {name}")


class _TemplatedTokenizer:
    """Records the template arguments and renders whatever text the test asks for."""

    def __init__(self, rendered: str):
        self.rendered, self.calls = rendered, []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self.rendered.replace("{content}", messages[0]["content"])


def test_chat_template_arguments_and_thinking_guard():
    from amaun.data.preprocess import build_chat_prompt, configure_chat_template

    ok = _TemplatedTokenizer("<user>{content}<assistant>")
    configure_chat_template(ok, {"enable_thinking": False}, ("<|think|>",))
    assert build_chat_prompt(ok, "hi") == "<user>hi<assistant>"
    assert ok.calls[-1]["enable_thinking"] is False

    thinking = _TemplatedTokenizer("<|think|><user>{content}<assistant>")
    configure_chat_template(thinking, {}, ("<|think|>",))
    with pytest.raises(ConfigError):
        build_chat_prompt(thinking, "hi")


def test_configured_template_failures_are_raised_not_swallowed():
    from amaun.data.preprocess import build_chat_prompt, configure_chat_template

    class Broken:
        def apply_chat_template(self, messages, **kwargs):
            raise ValueError("bad template")

    unconfigured = Broken()
    assert build_chat_prompt(unconfigured, "hi") == "hi"     # pre-D-031 behaviour kept
    configured = Broken()
    configure_chat_template(configured, {}, ())
    with pytest.raises(ValueError):
        build_chat_prompt(configured, "hi")


@pytest.mark.parametrize("name", ARCHS)
def test_loader_records_registry_settings(name):
    backbone = _backbone(name)
    assert getattr(backbone.model, "_amaun_backbone_name") == name
    assert backbone.spec.name == name
