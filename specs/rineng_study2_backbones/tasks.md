# rineng_study2_backbones — Tasks (C0)

Ordered. `P` = `.venv/bin/python`. Run `P -m pytest -q` after each group; the whole suite must stay
green. Each task names its requirements and its completion test.

## Group 0 — Baseline

- [x] T-00 Record the current suite result before any change: 438 passed in 4 m 20 s (VM, committed `master`).

## Group 1 — Registry and resolution (FR-B1, FR-B2, FR-B3)

- [x] T-01 `BackboneSpec` fields; `BACKBONE_REGISTRY` by name; `RUN_MODE_DEFAULT_BACKBONE`;
  `model.backbone` resolution outside the hashed tree. *Test:* `test_backbone_registry.py`
  (defaults, explicit names, Study 1 config hash unchanged).
- [x] T-02 Dummy/real mode checks; `actual` refuses an unpinned revision; `fetch_backbone.py` by
  name. *Test:* `test_backbone_registry.py::test_actual_refuses_an_unpinned_revision`, `::test_dummy_and_real_entries_are_mode_checked`.

## Group 2 — Loading and dummy architectures (FR-B4, FR-B5, FR-B10)

- [x] T-03 Loader dispatch (`causal_lm` / `image_text_to_text`); text-config access for layer
  count and hidden size. *Test:* `test_multi_arch.py::test_text_config_access[*]`.
- [x] T-04 `DUMMY_ARCHITECTURES` and `_build_dummy` for `gemma4` and `mistral3`, deterministic
  across processes. *Test:* `test_multi_arch.py::test_dummy_is_deterministic[*]`.

## Group 3 — LoRA scope (FR-B6, FR-B11)

- [x] T-05 Scoped regex injection; adapted-module count; out-of-scope assertion; callers pass the
  scope. *Test:* `test_multi_arch.py::test_lora_adapts_only_the_decoder[*]`,
  `::test_vision_tower_has_target_named_modules_that_stay_unadapted`, `::test_gemma_kv_shared_layers_have_no_kv_modules`.

## Group 4 — Pipeline on every architecture (FR-B7, FR-B9)

- [x] T-06 Audit and fix any per-layer count or single-shape assumption (fusion, parameter
  features, merged evaluation, `load_delta_into`). *Test:* `test_multi_arch.py::test_delta_round_trip[*]`,
  `::test_fusion_matches_its_collapsed_delta[*]`, `::test_merged_matches_unmerged[*]`, `::test_gemma_delta_shapes_differ_between_sliding_and_global_layers`.
- [x] T-07 Fingerprint unchanged after training on every architecture. *Test:*
  `test_multi_arch.py::test_training_steps_move_only_lora_and_keep_the_fingerprint[*]`. Fusion with KD on every
  architecture is exercised end to end by T-10 (no per-architecture KD unit test).

## Group 5 — Chat template (FR-B8)

- [x] T-08 Template arguments passed through `build_chat_prompt` / `encode_prompt`; thinking-marker
  guard. *Test:* `test_multi_arch.py::test_chat_template_arguments_and_thinking_guard`, `::test_configured_template_failures_are_raised_not_swallowed`.

## Group 6 — End to end and provenance (FR-B11)

- [x] T-09 Provenance: backbone name in `config_used.json` (BackboneSpec), on the loaded model, and with the
  adapted-module count in every study summary. Federated grouping already requires the same backbone fingerprint.
  *Test:* `test_multi_arch.py::test_loader_records_registry_settings[*]`, `test_backbone_registry.py::test_study2_backbones_resolve_by_name[*]`.
- [x] T-10 A short dummy decision study end to end on each dummy architecture (VM GPU: `dummy-mistral3` P0–P7 clean; `dummy-gemma4` P0–P5 clean, its P6 failed only because code was synced mid-run). *Check:* `scripts/run_full_study.py --run-mode dummy --backbone <dummy-…>` (not a pytest test; ~15 min each).

## Day 1 on the H100 (not dummy tier)

- [x] T-11 Fetch and pin the three real revisions; load each; adapted-module count (E4B expected
  258); one forward/backward; check Ministral's tokenizer loads with `AutoTokenizer`; record peak
  memory. Results go to the decision register.
  Done on the test VM, CPU (2026-12-17; `scripts/check_backbone.py`, D-032 "Real backbones"): both
  pinned and loaded offline; E4B 258 adapted modules (18 KV-shared layers), Ministral 238; towers
  unadapted; forward/backward with gradients on every LoRA B; Ministral's tokenizer loads with
  `AutoTokenizer` (`fix_mistral_regex=True`). Found and fixed: Ministral's dated default system
  prompt (now a fixed system message), Gemma's target ending (now `<turn|>`). GPU peak memory on the
  test VM's H100 (2026-12-18, `--batch-size 16 --seq-len 1024`, D-034's memory rule): Qwen 8.0,
  Gemma 25.2, Ministral 28.5 GiB max allocated; the chunked output loss matches the full-logit loss
  on all three (exit 0). Re-run on the run host on day one.
