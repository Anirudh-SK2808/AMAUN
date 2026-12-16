# rineng_study2_backbones — Design (C0)

## 1. Registry

`src/amaun/config.py`

- `BackboneSpec` gains: `name`, `loader` (`"causal_lm"` | `"image_text_to_text"`), `lora_scope`
  (regex prefix or `None`), `chat_template_kwargs` (mapping), `thinking_markers` (tuple of
  strings), `dummy_architecture` (`None` | `"qwen2"` | `"gemma4"` | `"mistral3"`).
- `BACKBONE_REGISTRY: dict[str, BackboneSpec]`, keyed by name:

| Name | Model id | Loader | LoRA scope | Chat args | Thinking markers |
|---|---|---|---|---|---|
| `dummy-qwen2` | — | built in-process | — | — | — |
| `dummy-gemma4` | — | built in-process | `model.language_model` | — | — |
| `dummy-mistral3` | — | built in-process | `model.language_model` | — | — |
| `qwen2.5-1.5b-instruct` | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa79…` | causal_lm | — | — | — |
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` (NF4, as before) | causal_lm | — | — | — |
| `gemma-4-e4b-it` | `google/gemma-4-E4B-it` | causal_lm (maps to `Gemma4ForConditionalGeneration`) | `model.language_model` | `enable_thinking: false` | `<\|think\|>`, `<\|channel>thought` |
| `ministral-3-8b-instruct` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | image_text_to_text | `model.language_model` | — | `[THINK]` |

- `RUN_MODE_DEFAULT_BACKBONE = {dummy: dummy-qwen2, local_smoke: qwen2.5-1.5b-instruct,
  actual: qwen2.5-7b-instruct}`. `resolve()` reads `model.backbone` if present, else the default.
  The resolved name is recorded in `config_used.json` **outside** the hashed tree, so configs
  without the key keep their hash (FR-B1).
- A dummy entry is valid only in `dummy` mode, and a real entry only outside it.
- `actual` mode + `revision is None` → `ConfigError` (FR-B3).

## 2. Loading

`src/amaun/models/backbone.py`

- `_load_pretrained` picks `AutoModelForCausalLM` or `AutoModelForImageTextToText` from
  `spec.loader`; tokenizer via `AutoTokenizer` (Ministral's tokenizer is checked on day 1; if
  `AutoTokenizer` cannot load it, the fallback is decided then and recorded).
- `Backbone.num_layers` / `hidden_size` read `model.config.get_text_config()`.
- `_build_dummy` dispatches on `spec.dummy_architecture`:
  - `qwen2`: unchanged (`DUMMY_ARCHITECTURE`), so existing tests are untouched.
  - `gemma4`: tiny `Gemma4ForConditionalGeneration`; text config with 12 layers (sliding ×5,
    global, sliding ×5, global), `num_kv_shared_layers = 4`, per-layer input size 16, tiny vision
    and audio configs.
  - `mistral3`: tiny `Mistral3ForConditionalGeneration` with a 2-layer `Ministral3Config` and a
    1-layer Pixtral vision config.
  Sizes live in `DUMMY_ARCHITECTURES` beside `DUMMY_ARCHITECTURE`, not inline.

## 3. LoRA scope

`src/amaun/adapters/lora.py`

- `LoRASpec.target_modules` stays the list of leaf names (it is recorded in metadata and used by
  federated compatibility).
- `inject_lora(model, spec, scope=None)`: with a scope, `LoraConfig.target_modules` is the regex
  `^(?:base_model\.model\.)?{scope}\.layers\.\d+\..*\.(name1|name2|…)$`; without one, the list as
  today.
- After injection: count adapted modules; assert every adapted path matches the scope; log the
  count and store it on the backbone record (FR-B6, FR-B11).
- Callers pass `backbone.spec.lora_scope`: `continual/runner.py`, `continual/full_study.py`,
  `scripts/train_adapter.py`, `scripts/train_all_adapters.py`, `scripts/run_smoke.py`,
  `scripts/run_federated_experiment.py`.

## 4. Heterogeneous adapters (Gemma 4)

Deltas are already keyed by module path, so missing k/v modules in KV-shared layers need no
special case as long as nothing assumes "7 modules per layer" or one ΔW shape per adapter. Audit:

- `fusion/fused_module.py` docstring and any count assumptions; `fusion/layerwise.py` takes the
  intersection of component keys (fine; both components come from one backbone).
- `features/parameter.py`: per-layer statistics aggregated over whatever modules exist.
- Merged-weight evaluation (D-026) and `load_delta_into`: per-module shapes.

## 5. Chat template

`src/amaun/data/preprocess.py`

- `build_chat_prompt(tokenizer, prompt, template_kwargs)` and `encode_prompt(...)` pass the
  entry's `chat_template_kwargs` to `apply_chat_template`; the `_CONTENT_SENTINEL` split is done
  on the prompt rendered with the same arguments.
- After rendering: any `thinking_markers` substring in the rendered prompt → `ConfigError`.
- The resolved config carries the arguments (they are part of the hashed `model` section only for
  configs that set `model.backbone`, so old hashes are unchanged).

## 6. Provenance

`config_used.json`, `provenance.json`, adapter `metadata.json`: backbone name, model id, revision,
adapted-module count. `federated/compatibility.py`: the grouping key gains the backbone name.

## 7. Tests

- `tests/test_backbone_registry.py`: resolution, defaults, Study 1 hash unchanged, dummy/real mode
  checks, unpinned refusal in `actual`.
- `tests/test_multi_arch.py`, parametrised over the three dummy architectures: inject → train →
  extract → install round trip; fusion vs dense reference; KD step order; merged vs unmerged
  evaluation; fingerprint unchanged; scope assertion (no tower module adapted); Gemma KV-shared
  module count; thinking-marker guard; a short dummy decision study end to end.
