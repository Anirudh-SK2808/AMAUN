"""M0 -- configuration, run-mode resolution, and the single backbone registry.

This module is the *only* place in the codebase where a model checkpoint id or an
experiment-affecting numeric default may appear, and even here the numerics live in YAML
under ``configs/``.  See ``docs/system_specification.md`` M0.

Key contract (idea.md S0.1): ``run_mode`` is required and has **no default**.
"""

from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping

import yaml

from amaun.errors import (
    ConfigError,
    MissingRunModeError,
    QuantizationUnavailableError,
)

# --------------------------------------------------------------------------------------
# Run modes
# --------------------------------------------------------------------------------------


class RunMode(str, enum.Enum):
    """Backbone tier.  See docs/decision_register.md D-001.

    ``dummy`` is a *test fixture* tier, not a research tier: it builds a tiny randomly
    initialised Qwen2 locally so the full pipeline can be exercised offline in seconds.
    It is hard-blocked from producing any reportable metric.
    """

    DUMMY = "dummy"
    LOCAL_SMOKE = "local_smoke"
    ACTUAL = "actual"

    @property
    def is_reportable(self) -> bool:
        """Only ``actual`` runs may populate result tables (idea.md S0.1.1)."""
        return self is RunMode.ACTUAL


class Quantization(str, enum.Enum):
    NONE = "none"
    INT8 = "int8"
    NF4 = "nf4"

    @property
    def requires_cuda(self) -> bool:
        return self is not Quantization.NONE


#: Backbone loader classes (``BackboneSpec.loader``).
LOADERS = ("causal_lm", "image_text_to_text")
#: Tiny in-process architectures of the dummy tier (``BackboneSpec.dummy_architecture``);
#: ``None`` is the original tiny Qwen2.
DUMMY_ARCHITECTURES_AVAILABLE = (None, "gemma4", "mistral3")


@dataclass(frozen=True)
class BackboneSpec:
    """Everything backbone-specific, resolved from the registry entry a run selects.

    A run selects an entry with ``model.backbone``; without it, the run mode's default entry
    (``RUN_MODE_DEFAULT_BACKBONE``) is used, exactly as before multi-backbone support (D-031).
    """

    model_id: str | None  # None => built locally (dummy tier)
    dtype: str
    max_seq_len: int
    attn_implementation: str
    quantization: Quantization
    device_preference: tuple[str, ...]
    is_reportable: bool
    notes: str = ""
    # The exact upstream commit the checkpoint was downloaded at (D-001 asks for the tag to be
    # pinned once chosen).  ``None`` means "not pinned": either the tier builds its backbone
    # locally (dummy) or the checkpoint has not yet been fetched on this host.
    revision: str | None = None
    # ---- multi-backbone fields (D-031).  Their defaults describe the original Qwen2 entries,
    # and fields at their default are left out of the config hash, so every pre-D-031 config
    # keeps its hash (FR-B1).
    name: str = ""
    loader: str = "causal_lm"
    # Regex prefix of the decoder in a multimodal checkpoint (``model.language_model``): LoRA is
    # injected only below it, so vision/audio towers stay unadapted.  ``None`` = whole model.
    lora_scope: str | None = None
    # Extra keyword arguments for ``tokenizer.apply_chat_template`` (e.g. enable_thinking=False).
    chat_template_kwargs: tuple[tuple[str, Any], ...] = ()
    # Substrings whose presence in a rendered prompt means thinking mode is on (an error).
    thinking_markers: tuple[str, ...] = ()
    dummy_architecture: str | None = None
    # Extra keyword arguments for ``AutoTokenizer.from_pretrained`` (e.g. fix_mistral_regex=True).
    tokenizer_kwargs: tuple[tuple[str, Any], ...] = ()
    # A fixed system message sent with every prompt.  ``None`` keeps the template's own default,
    # if it has one (Qwen2.5's; Gemma 4 has none).  Set where that default would make prompts
    # depend on the date or swallow the input budget (Ministral 3, D-032).
    system_prompt: str | None = None
    # The token every training target ends with: the one the chat template closes an assistant
    # turn with.  ``None`` = the tokenizer's EOS, which is that token for Qwen2.5 (<|im_end|>) and
    # Ministral 3 (</s>); Gemma 4's EOS is <eos> but its turns close with <turn|> (D-032).
    target_end_token: str | None = None

    def template_kwargs(self) -> dict[str, Any]:
        return dict(self.chat_template_kwargs)

    def hash_view(self) -> dict[str, Any]:
        """The spec as it enters the config hash: legacy fields, plus multi-backbone fields
        only where they differ from their defaults.  ``name`` is a label, not an identity
        (the checkpoint is identified by model id and revision), so it never enters."""
        view = {**asdict(self), "quantization": self.quantization.value}
        view.pop("name", None)
        for key, default in _MULTI_BACKBONE_DEFAULTS.items():
            if view.get(key) == default:
                view.pop(key, None)
        return view


_MULTI_BACKBONE_DEFAULTS: dict[str, Any] = {
    "loader": "causal_lm",
    "lora_scope": None,
    "chat_template_kwargs": (),
    "thinking_markers": (),
    "dummy_architecture": None,
    "tokenizer_kwargs": (),
    "system_prompt": None,
    "target_end_token": None,
}


class _BackboneRegistry(dict):
    """Backbone entries by name.  Indexing with a :class:`RunMode` returns that mode's default
    entry, so code and tests written before D-031 keep working unchanged."""

    def _key(self, key: Any) -> Any:
        return RUN_MODE_DEFAULT_BACKBONE[key] if isinstance(key, RunMode) else key

    def __getitem__(self, key: Any) -> BackboneSpec:
        return super().__getitem__(self._key(key))

    def __contains__(self, key: Any) -> bool:
        return super().__contains__(self._key(key))

    def get(self, key: Any, default: Any = None) -> Any:
        return super().get(self._key(key), default)


_DUMMY_BASE = dict(
    model_id=None,
    dtype="float32",
    max_seq_len=128,
    attn_implementation="eager",
    quantization=Quantization.NONE,
    device_preference=("cpu",),
    is_reportable=False,
    revision=None,  # nothing is downloaded: the tier has no upstream checkpoint to pin.
)
_MULTIMODAL_DECODER = "model.language_model"

# The one and only checkpoint table (idea.md S0.1 BACKBONE_REGISTRY), keyed by backbone name.
BACKBONE_REGISTRY: _BackboneRegistry = _BackboneRegistry({
    "dummy-qwen2": BackboneSpec(
        **_DUMMY_BASE,
        notes="Tiny randomly-initialised Qwen2 built in-process. Offline. Never reportable.",
        name="dummy-qwen2",
    ),
    "dummy-gemma4": BackboneSpec(
        **_DUMMY_BASE,
        notes="Tiny randomly-initialised Gemma 4 (multimodal wrapper, sliding/global layers, "
              "KV sharing) built in-process. Offline. Never reportable.",
        name="dummy-gemma4",
        lora_scope=_MULTIMODAL_DECODER,
        dummy_architecture="gemma4",
    ),
    "dummy-mistral3": BackboneSpec(
        **_DUMMY_BASE,
        notes="Tiny randomly-initialised Mistral 3 (multimodal wrapper with a Pixtral vision "
              "tower) built in-process. Offline. Never reportable.",
        name="dummy-mistral3",
        lora_scope=_MULTIMODAL_DECODER,
        dummy_architecture="mistral3",
    ),
    "qwen2.5-1.5b-instruct": BackboneSpec(
        name="qwen2.5-1.5b-instruct",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        dtype="bfloat16",
        max_seq_len=1024,
        attn_implementation="sdpa",
        quantization=Quantization.NONE,
        device_preference=("mps", "cuda", "cpu"),
        is_reportable=False,
        notes="Pipeline validation only (idea.md S0.1). No quantisation: bitsandbytes has no MPS backend.",
        # Pinned to the commit actually downloaded by scripts/fetch_backbone.py on 2026-09-22;
        # see results/local_smoke/main_bootstrap/backbone_cache.json for the download record
        # (10 files, 3_098_973_447 bytes). A differing sha now raises rather than loading a
        # silently different checkpoint (FR-1.4).
        revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    ),
    "qwen2.5-7b-instruct": BackboneSpec(
        name="qwen2.5-7b-instruct",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        dtype="bfloat16",
        max_seq_len=2048,
        attn_implementation="sdpa",
        quantization=Quantization.NF4,
        device_preference=("cuda",),
        is_reportable=True,
        notes="The only reportable tier. QLoRA requires CUDA (D-008).",
        # Unpinned on purpose: the 7B checkpoint cannot be fetched or verified from this
        # non-CUDA host, so pinning a sha here would record a value nobody measured (D-001).
        revision=None,
    ),
    # ---- Study 2 backbones (D-031).  bf16, no quantisation, the same max_seq_len as the
    # Qwen2.5-1.5B entry so every backbone sees identically truncated inputs.  Revisions were
    # pinned from scripts/fetch_backbone.py on the test VM (2026-12-17, T-11); an unpinned entry
    # is refused by an ``actual`` run (FR-B3).
    "gemma-4-e4b-it": BackboneSpec(
        name="gemma-4-e4b-it",
        model_id="google/gemma-4-E4B-it",
        dtype="bfloat16",
        max_seq_len=1024,
        attn_implementation="sdpa",
        quantization=Quantization.NONE,
        device_preference=("cuda",),
        is_reportable=True,
        notes="Gemma 4 E4B, instruction-tuned, text only (vision/audio towers loaded, frozen, "
              "unadapted). Thinking off. AutoModelForCausalLM maps gemma4 to "
              "Gemma4ForConditionalGeneration.",
        revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        loader="causal_lm",
        lora_scope=_MULTIMODAL_DECODER,
        chat_template_kwargs=(("enable_thinking", False),),
        thinking_markers=("<|think|>", "<|channel>thought"),
        # <eos> after an answer costs the backbone ~22 nats; its turns close with <turn|> (T-11).
        target_end_token="<turn|>",
    ),
    "ministral-3-8b-instruct": BackboneSpec(
        name="ministral-3-8b-instruct",
        model_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
        dtype="bfloat16",
        max_seq_len=1024,
        attn_implementation="sdpa",
        quantization=Quantization.NONE,
        device_preference=("cuda",),
        is_reportable=True,
        notes="Ministral 3 8B Instruct, BF16 release (the main Instruct repo is FP8), text only "
              "(Pixtral vision tower loaded, frozen, unadapted). No thinking mode.",
        revision="fb3313d27dd71163eb24636a1845883489b542f2",
        loader="image_text_to_text",
        lora_scope=_MULTIMODAL_DECODER,
        thinking_markers=("[THINK]",),
        # Without a system message the template inserts Mistral's ~530-token default, which
        # states today's date (T-11, D-032).
        system_prompt="You are a helpful assistant.",
        # The repo's tokenizer.json ships a wrong pre-tokenizer regex; transformers fixes it.
        tokenizer_kwargs=(("fix_mistral_regex", True),),
    ),
})

#: The entry a run mode uses when ``model.backbone`` is absent (the pre-D-031 behaviour).
RUN_MODE_DEFAULT_BACKBONE: dict[RunMode, str] = {
    RunMode.DUMMY: "dummy-qwen2",
    RunMode.LOCAL_SMOKE: "qwen2.5-1.5b-instruct",
    RunMode.ACTUAL: "qwen2.5-7b-instruct",
}


def backbone_for(mode: RunMode, name: str | None) -> BackboneSpec:
    """The registry entry for ``name`` (or the mode's default), checked against the mode."""
    key = name or RUN_MODE_DEFAULT_BACKBONE[mode]
    if key not in BACKBONE_REGISTRY:
        raise ConfigError(f"model.backbone '{key}' is not in BACKBONE_REGISTRY; known: "
                          + ", ".join(sorted(dict.keys(BACKBONE_REGISTRY))))
    spec = BACKBONE_REGISTRY[key]
    is_dummy_entry = spec.model_id is None
    if (mode is RunMode.DUMMY) != is_dummy_entry:
        raise ConfigError(
            f"model.backbone '{key}' cannot run in run_mode={mode.value}: in-process dummy "
            f"backbones run only in the dummy tier, and checkpoints only outside it")
    if spec.loader not in LOADERS:
        raise ConfigError(f"backbone '{key}' has unknown loader '{spec.loader}'")
    if spec.dummy_architecture not in DUMMY_ARCHITECTURES_AVAILABLE:
        raise ConfigError(f"backbone '{key}' has unknown dummy architecture '{spec.dummy_architecture}'")
    return spec


# --------------------------------------------------------------------------------------
# Config tree
# --------------------------------------------------------------------------------------


class _Missing:
    """Sentinel distinguishing "no default supplied" from ``default=None``."""

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return "<required>"


MISSING = _Missing()


@dataclass
class ResolvedConfig:
    """A fully resolved, validated, hashable configuration.

    ``raw`` keeps the merged YAML exactly as loaded so ``config_used.json`` can reproduce
    the run without reference to any code default.
    """

    run_mode: RunMode
    backbone: BackboneSpec
    experiment_id: str
    seed: int
    raw: dict[str, Any]
    device: str = "cpu"

    # ---- convenience accessors (never invent defaults for experiment-affecting keys) --
    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name)
        if value is None:
            raise ConfigError(f"missing required config section '{name}'")
        if not isinstance(value, dict):
            raise ConfigError(f"config section '{name}' must be a mapping, got {type(value)}")
        return value

    def get(self, dotted: str, default: Any = MISSING) -> Any:
        """Read ``a.b.c``.  Omitting ``default`` makes the key mandatory.

        Mandatory-by-default is deliberate: an experiment-affecting value must never be
        silently substituted by a code default (master_prompt constraint 14).
        """
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node or node[part] is None:
                if isinstance(default, _Missing):
                    raise ConfigError(
                        f"missing required config key '{dotted}'; AMAUN provides no default "
                        f"for experiment-affecting values"
                    )
                return default
            node = node[part]
        return node

    @property
    def config_hash(self) -> str:
        """Stable sha256 over the canonical form of the resolved configuration."""
        payload = {
            "run_mode": self.run_mode.value,
            "backbone": self.backbone.hash_view(),
            "experiment_id": self.experiment_id,
            "seed": self.seed,
            "raw": self.raw,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_config_used(self) -> dict[str, Any]:
        """The payload written to ``config_used.json`` (idea.md S0.1.1)."""
        from amaun.utils.provenance import collect_provenance

        return {
            "schema_version": 1,
            "run_mode": self.run_mode.value,
            "is_reportable": self.run_mode.is_reportable,
            "experiment_id": self.experiment_id,
            "seed": self.seed,
            "device": self.device,
            "config_hash": self.config_hash,
            "backbone": {
                **asdict(self.backbone),
                "quantization": self.backbone.quantization.value,
            },
            "config": self.raw,
            "provenance": collect_provenance(),
        }



# --------------------------------------------------------------------------------------
# Loading and resolution
# --------------------------------------------------------------------------------------


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open() as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a mapping at top level")
    return data


def load_config(
    path: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    config_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load a YAML config, resolving an optional ``includes:`` list relative to ``config_root``.

    ``includes`` are merged in order, then the including file's own keys win, then
    ``overrides`` win.  This keeps experiment files small without hiding values.
    """
    path = Path(path)
    root = Path(config_root) if config_root is not None else path.parent.parent
    data = load_yaml(path)
    merged: dict[str, Any] = {}
    for include in data.pop("includes", []) or []:
        merged = _deep_merge(merged, load_config(root / include, config_root=root))
    merged = _deep_merge(merged, data)
    if overrides:
        merged = _deep_merge(merged, overrides)
    return merged


def _select_device(spec: BackboneSpec, requested: str | None) -> str:
    """Pick a device, honouring ``device_preference`` and availability."""
    import torch

    def available(name: str) -> bool:
        if name == "cpu":
            return True
        if name == "cuda":
            return torch.cuda.is_available()
        if name == "mps":
            return torch.backends.mps.is_available()
        return False

    if requested is not None and requested != "auto":
        if not available(requested):
            raise ConfigError(f"requested device '{requested}' is not available")
        return requested
    for candidate in spec.device_preference:
        if available(candidate):
            return candidate
    return "cpu"


def resolve(
    raw: Mapping[str, Any],
    *,
    run_mode: str | RunMode | None = None,
    experiment_id: str | None = None,
    seed: int | None = None,
    device: str | None = None,
) -> ResolvedConfig:
    """Validate a raw config tree and resolve it against the backbone registry.

    ``run_mode`` may come from the config or from the caller (CLI), but must come from
    somewhere: there is no default (idea.md S0.1).
    """
    raw = dict(raw)

    mode_value = run_mode if run_mode is not None else raw.get("run_mode")
    if mode_value is None:
        raise MissingRunModeError(
            "run_mode is required and has no default; set it in the config or pass --run-mode. "
            "Allowed: " + ", ".join(m.value for m in RunMode)
        )
    mode = RunMode(mode_value) if not isinstance(mode_value, RunMode) else mode_value
    raw["run_mode"] = mode.value

    # Per-run-mode overlay: allows local_smoke to use smaller volumes without duplicating
    # the whole tree, while keeping every value visible in config_used.json.
    overlays = raw.get("run_mode_overrides") or {}
    if mode.value in overlays:
        raw = _deep_merge(raw, overlays[mode.value])

    # The backbone entry: ``model.backbone`` if set (after the overlay), else the mode's default.
    spec = backbone_for(mode, (raw.get("model") or {}).get("backbone"))

    exp_id = experiment_id or raw.get("experiment_id")
    if not exp_id:
        raise ConfigError("experiment_id is required (it names the results directory)")

    seeds = raw.get("experiment", {}).get("seeds")
    if seed is None:
        if not seeds:
            raise ConfigError(
                "experiment.seeds must list at least one seed (D-012); no default is provided"
            )
        seed = int(seeds[0])

    # Quantisation feasibility -- never silently downgrade (D-008).
    quant_override = raw.get("model", {}).get("quantization")
    quantization = Quantization(quant_override) if quant_override else spec.quantization
    resolved_device = _select_device(spec, device or raw.get("model", {}).get("device"))
    if quantization.requires_cuda and resolved_device != "cuda":
        raise QuantizationUnavailableError(
            f"quantization={quantization.value} requires CUDA but the resolved device is "
            f"'{resolved_device}'. AMAUN refuses to silently downgrade precision because that "
            f"would misreport the training recipe (docs/decision_register.md D-008). "
            f"Either run on a CUDA host or set model.quantization: none explicitly."
        )
    spec = BackboneSpec(**{**asdict(spec), "quantization": quantization})

    # Optional explicit model override, recorded loudly.
    model_override = raw.get("model", {}).get("model_id")
    if model_override:
        spec = BackboneSpec(**{**asdict(spec), "model_id": model_override,
                               "notes": spec.notes + f" [OVERRIDDEN to {model_override}]"})

    # Optional explicit revision override.  A checkpoint's *identity* is (model_id, revision),
    # so an override here is as consequential as overriding the id and is recorded the same way.
    revision_override = raw.get("model", {}).get("revision")
    if revision_override:
        spec = BackboneSpec(**{**asdict(spec), "revision": str(revision_override),
                               "notes": spec.notes + f" [REVISION OVERRIDDEN to {revision_override}]"})

    if raw.get("model", {}).get("max_seq_len"):
        spec = BackboneSpec(**{**asdict(spec), "max_seq_len": int(raw["model"]["max_seq_len"])})

    return ResolvedConfig(
        run_mode=mode,
        backbone=spec,
        experiment_id=str(exp_id),
        seed=int(seed),
        raw=raw,
        device=resolved_device,
    )
