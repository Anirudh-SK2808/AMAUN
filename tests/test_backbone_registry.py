"""C0 (D-031, FR-B1–FR-B4): the backbone registry keyed by name."""

from __future__ import annotations

from pathlib import Path

import pytest

from amaun.config import (
    BACKBONE_REGISTRY,
    RUN_MODE_DEFAULT_BACKBONE,
    ResolvedConfig,
    RunMode,
    load_config,
    resolve,
)
from amaun.errors import ConfigError

ROOT = Path(__file__).resolve().parents[1]
STUDY1 = ROOT / "configs" / "experiments" / "l4_full_study.yaml"

# Config hashes recorded before D-031 (Study 1's local_smoke hash equals its config_used.json).
PRE_D031_HASHES = {
    ("l4_full_study.yaml", "local_smoke"): "f863ed09eb6da336def927d01d2e4595ca75039a091eeeeca451bc60f33e8a8f",
    ("l4_full_study.yaml", "dummy"): "8980ae9d048478f4e49617a64f898744980400a2da2835e802fa555a67f9e2ea",
    ("l4_decision_study.yaml", "local_smoke"): "dda0030311c2ba855af45f7872916e25b143acec4216b12316301b90626c971c",
    ("l4_full_study_ablations.yaml", "local_smoke"): "a36d4cd7552f3ddc2f19e639e508de9be79239def9342d574d97bf5ec1a46445",
}


def _raw(path=STUDY1, **model):
    raw = load_config(path, config_root=ROOT / "configs")
    if model:
        raw["model"] = {**raw.get("model", {}), **model}
    return raw


@pytest.mark.parametrize("key", sorted(PRE_D031_HASHES))
def test_pre_d031_configs_keep_their_hash(key):
    name, mode = key
    cfg = resolve(_raw(ROOT / "configs" / "experiments" / name), run_mode=mode, device="cpu")
    assert cfg.config_hash == PRE_D031_HASHES[key]


def test_run_mode_keys_still_index_the_registry():
    for mode in RunMode:
        assert mode in BACKBONE_REGISTRY
        assert BACKBONE_REGISTRY[mode] is BACKBONE_REGISTRY[RUN_MODE_DEFAULT_BACKBONE[mode]]


def test_default_resolution_matches_the_run_mode_default():
    cfg = resolve(_raw(), run_mode="local_smoke", device="cpu")
    assert cfg.backbone.name == "qwen2.5-1.5b-instruct"
    assert cfg.backbone.model_id == "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.mark.parametrize("name, model_id, loader", [
    ("gemma-4-e4b-it", "google/gemma-4-E4B-it", "causal_lm"),
    ("ministral-3-8b-instruct", "mistralai/Ministral-3-8B-Instruct-2512-BF16", "image_text_to_text"),
    ("qwen2.5-1.5b-instruct", "Qwen/Qwen2.5-1.5B-Instruct", "causal_lm"),
])
def test_study2_backbones_resolve_by_name(name, model_id, loader):
    cfg = resolve(_raw(backbone=name), run_mode="local_smoke", device="cpu")
    assert (cfg.backbone.name, cfg.backbone.model_id, cfg.backbone.loader) == (name, model_id, loader)
    assert cfg.to_config_used()["backbone"]["name"] == name


def test_multimodal_backbones_scope_lora_and_turn_thinking_off():
    gemma = BACKBONE_REGISTRY["gemma-4-e4b-it"]
    ministral = BACKBONE_REGISTRY["ministral-3-8b-instruct"]
    assert gemma.lora_scope == ministral.lora_scope == "model.language_model"
    assert gemma.template_kwargs() == {"enable_thinking": False}
    assert gemma.thinking_markers and ministral.thinking_markers


def test_explicit_backbone_changes_the_hash():
    default = resolve(_raw(), run_mode="local_smoke", device="cpu").config_hash
    gemma = resolve(_raw(backbone="gemma-4-e4b-it"), run_mode="local_smoke", device="cpu").config_hash
    assert default != gemma


def test_dummy_and_real_entries_are_mode_checked():
    with pytest.raises(ConfigError):
        resolve(_raw(backbone="dummy-gemma4"), run_mode="local_smoke", device="cpu")
    with pytest.raises(ConfigError):
        resolve(_raw(backbone="gemma-4-e4b-it"), run_mode="dummy", device="cpu")
    with pytest.raises(ConfigError):
        resolve(_raw(backbone="no-such-backbone"), run_mode="dummy", device="cpu")


def test_actual_refuses_an_unpinned_revision():
    """FR-B3: checked when loading, so fetch_backbone.py can still resolve and fetch the sha."""
    import dataclasses

    from amaun.models.backbone import _load

    spec = dataclasses.replace(BACKBONE_REGISTRY["gemma-4-e4b-it"], revision=None)
    cfg = ResolvedConfig(run_mode=RunMode.ACTUAL, backbone=spec, experiment_id="x", seed=0,
                         raw=_raw(backbone="gemma-4-e4b-it"), device="cpu")
    with pytest.raises(ConfigError, match="pinned"):
        _load(cfg)


@pytest.mark.parametrize("name", ["qwen2.5-1.5b-instruct", "gemma-4-e4b-it", "ministral-3-8b-instruct"])
def test_study2_backbones_are_pinned_to_a_full_commit_sha(name):
    """T-11: every Study 2 backbone names the exact checkpoint its adapters are trained against."""
    import re

    assert re.fullmatch(r"[0-9a-f]{40}", BACKBONE_REGISTRY[name].revision or "")
