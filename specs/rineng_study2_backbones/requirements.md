# rineng_study2_backbones — Requirements (C0)

Source: `docs/rineng_revision_plan.md` §5 (C0) and `docs/decision_register.md` D-031. Study 2 runs
the full pipeline on three backbones; until now the code assumed one Qwen2 checkpoint per run
mode. This feature makes the backbone a per-run choice and makes every pipeline stage work on
all three architectures, verified on CPU with tiny random models before any H100 run.

Backbones (D-031): `Qwen/Qwen2.5-1.5B-Instruct`, `google/gemma-4-E4B-it`,
`mistralai/Ministral-3-8B-Instruct-2512-BF16`. Instruction-tuned, thinking off, greedy, bf16,
frozen, text only.

## Facts this spec relies on (checked 2026-12-16 with transformers 5.17.0, peft 0.21.0)

- `AutoModelForCausalLM` maps `gemma4` to `Gemma4ForConditionalGeneration` and has **no** mapping
  for `mistral3`; `Mistral3ForConditionalGeneration` is reached through
  `AutoModelForImageTextToText`.
- Both multimodal checkpoints keep layer count and hidden size in `config.text_config`;
  `config.get_text_config()` returns it.
- In both, the decoder lives under `model.language_model.layers.<i>`. Ministral 3's vision tower
  (Pixtral) has modules named `q_proj`, `k_proj`, `v_proj`, `o_proj`, so a plain list of target
  names adapts the vision tower too (tiny model: 21 modules by name list vs 14 by
  language-model pattern).
- Gemma 4's last `num_kv_shared_layers` layers (18 of 42 in E4B) have **no** `k_proj` / `v_proj`
  modules; they reuse KV from earlier layers. LoRA on E4B therefore adapts 42 × 7 − 18 × 2 = 258
  modules. Every adapted module receives a gradient (tiny model: 0 zero-gradient LoRA factors).
- Gemma 4 global-attention layers use a larger head dimension than sliding layers, so ΔW shapes
  differ between layers of one adapter.
- Gemma 4's chat template enables thinking only with `enable_thinking=True` / `<|think|>`;
  Ministral 3 Instruct and Qwen2.5 Instruct have no thinking mode.

## Requirements

| ID | Requirement |
|---|---|
| FR-B1 | `model.backbone` names the backbone. The registry is keyed by backbone name. A config without `model.backbone` resolves to its run mode's previous backbone, so every existing config (Study 1 included) resolves to exactly the spec it had, with an unchanged config hash. |
| FR-B2 | Registry entries for `qwen2.5-1.5b-instruct`, `gemma-4-e4b-it`, `ministral-3-8b-instruct` (and the existing `qwen2.5-7b-instruct`), each with: model id, pinned revision (or `None` until fetched), dtype, attention implementation, loader class, LoRA scope, chat-template arguments, thinking markers. |
| FR-B3 | A run in `actual` mode refuses to start with an unpinned revision. `scripts/fetch_backbone.py` fetches any registry entry by name and prints the sha to pin. |
| FR-B4 | The loader uses the entry's class (`causal_lm` or `image_text_to_text`); `trust_remote_code` is never set. |
| FR-B5 | Layer count and hidden size come from the text config for every backbone. |
| FR-B6 | When an entry has a LoRA scope, LoRA is injected only into modules under it, matched by the configured leaf names. Injection verifies and logs the adapted-module count; any adapted module outside the scope is an error. The vision and audio towers stay frozen and unadapted. |
| FR-B7 | Adapters, deltas, fusion, KD, merged-weight evaluation, probes and every feature family handle adapters whose modules differ per layer (Gemma 4 KV-shared layers) and whose ΔW shapes differ per layer. |
| FR-B8 | Prompts are rendered with the entry's chat-template arguments (`enable_thinking=False` where the template supports it). A rendered prompt containing one of the entry's thinking markers is an error. |
| FR-B9 | The backbone fingerprint covers every parameter of the loaded checkpoint, towers included, and is unchanged after training, fusion and evaluation on every backbone. |
| FR-B10 | The `dummy` tier offers a tiny random model for each architecture: `dummy-qwen2` (default, unchanged), `dummy-gemma4` (multimodal wrapper, sliding and global layers, KV sharing, different head dims) and `dummy-mistral3` (multimodal wrapper with a vision tower). Same byte-level tokenizer; offline; deterministic. |
| FR-B11 | Every artefact records the backbone name, model id, revision and adapted-module count (`config_used.json`, `provenance.json`, adapter metadata). Federated compatibility includes the backbone name. |

## Acceptance

- The whole existing suite passes unchanged (`.venv/bin/python -m pytest -q`).
- For each of `dummy-qwen2`, `dummy-gemma4`, `dummy-mistral3`: LoRA inject → train a few steps →
  extract delta → install delta round-trips exactly; fusion equals the dense reference; KD step
  order holds; merged-weight evaluation matches unmerged; a short dummy decision study runs end
  to end; fingerprint unchanged.
- `dummy-mistral3`: no vision-tower module is adapted. `dummy-gemma4`: KV-shared layers have no
  k/v LoRA modules and the delta has 7L − 2S modules.
- Study 1's `configs/experiments/l4_full_study.yaml` resolves to the same backbone spec and the
  same config hash as before.
