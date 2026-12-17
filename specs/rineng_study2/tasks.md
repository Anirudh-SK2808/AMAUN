# rineng_study2 — Tasks

`P` = `.venv/bin/python`. Ticked only when verified as stated.

## Rules and scoring (C1, C2, C3 rule, C4, C5)

- [x] `amaun_v2_order`, cost basis, training charge, at-cap option, `cap_aware_choice`,
  `validation_rule_choice`, gate tie-break, `Holdout`, `nested_evaluation`. *Test:*
  `tests/test_study2_rules.py` (passes on the VM).
- [x] Study 1 tables unchanged under defaults: `tests/test_study_criteria.py`, `test_utility_cv.py`,
  `test_utility_revision.py`, `test_reuse_gate.py`, `test_ablations.py` pass on the VM.

## Task pool (C9)

- [x] Candidates checked on the Hub (`scripts/verify_tasks.py`, 2026-12-16): revisions, licences,
  gating, splits, columns. Multi-News and WNUT-17 replaced (no usable parquet).
- [x] Curriculum entries; adapter options; `numeric_match`; task types; synthetic shapes.
- [x] `--prepare-only` for all 24 tasks (test VM, 2026-12-16, 9.4 min, streamed): every task at its
  designed size, none blocked; leakage audit clean (4 560 pairs; the only content overlaps are the
  designed qa/qa-B and sentiment/sentiment-B TEST rows). The 11 tasks shared with Study 1 have
  byte-identical split digests and revisions to `l4_full_study` (`topic` is new). Repeat on the H100
  host before launch (same revisions, so the digests must match these).

## Driver, streams, baselines, federated

- [x] Dummy Study 2, P0–P7, `dummy-qwen2`, no failures (VM, 2026-12-16; baselines not yet enabled).
- [x] Dummy Study 2 with O-LoRA, InfLoRA, SAPT in Phase 6: P0–P7 then the federated phase, no
  failures (VM GPU, 2026-12-16, 0.15 h; after the SAPT pseudo-input-order and reflection fixes).
- [x] Dummy federated phase (gated, fedavg_lora, none): all three arms, no failures
  (VM GPU, 2026-12-16, `scripts/run_federated_study2.py --resume` after the baseline-check run).
- [x] Baseline building blocks: `tests/test_continual_lora_baselines.py`, including the SAPT
  reflection regression (pooled prompts detached; the input-grad hook had left them a graph).

## Scoring path (C6)

- [x] PEFT export reproduces the installed adapter on all three dummy architectures:
  `tests/test_vllm_export.py`.
- [ ] vLLM 0.35.0 in `.venv-vllm` on the run host; server starts for each backbone.
  On the test VM (2026-12-16): installed, imports with torch 2.14.0 / transformers 5.25.1, every
  flag of `scripts/vllm_server.sh` and the runtime LoRA load/unload routes exist. Qwen2.5-1.5B
  server started and served (GPU0 at 9 %, 1.31 GiB KV cache). Gemma 4 and Ministral 3 not yet.
- [ ] `scripts/validate_vllm_scoring.py` per backbone; adopt only on PASS (D-032's noise-referenced
  rule, adopted 2026-12-16; `evaluation.vllm.validation`).
  Qwen2.5-1.5B on the test VM (2026-12-16; backbone + synthetic r16/r32; sentiment, qa, sum, gsm8k;
  n = 100 VALIDATION): **FAIL** under the first thresholds (|diff| ≤ 0.01, ≥ 95 % identical). Short outputs agree (sentiment
  99–100 % identical, qa 93–100 %, score diff ≤ 0.003); long greedy outputs diverge after the first
  flipped token (sum 35–42 % identical, diff ≤ 0.003; gsm8k 38–48 %, diff 0.01–0.04). Speed-up
  2–34×. The LoRA path itself is correct (adapters change HF predictions and vLLM matches them).
  Report: `results/vllm_validation/qwen2.5-1.5b_testvm_2026-12-16.json` (local, gitignored).
  HF noise floor (2026-12-16, backbone, same examples; gsm8k n = 300): HF batch 8 vs HF batch 1
  disagrees as much as HF batch 8 vs vLLM (gsm8k 41 % vs 42 % identical, diff 0.023 vs 0.020; sum
  39 % vs 40 %; qa 95 % vs 97 %; sentiment 99 % vs 98 %); no systematic direction (sign test
  p = 0.18). HF b1 on gsm8k n = 300 took 59 min, HF b8 12 min, vLLM 46 s. Reports:
  `results/vllm_validation/noise_{gsm8k,short}_testvm_2026-12-16.json` (local, gitignored).
  Rule adopted by the authors (2026-12-16): vLLM no further from HF b8 than HF b1 is (identical −
  0.05, |diff| + 0.01, sign test p ≥ 0.05 on 0/1 metrics); gsm8k at n = 300 for every adapter.
  Script and `amaun.evaluation.vllm_backend.noise_referenced_failures` implement it; tests in
  `tests/test_vllm_export.py`. Qwen2.5-1.5B under the rule (test VM, 2026-12-17): **PASS 12/12**
  (backbone rows reuse the noise-floor passes; gsm8k adapters at n = 300: gaps 0.013 and 0.007,
  floor 0.023 + 0.01; closest row sum r16, 35 % identical vs floor 34 %). Report:
  `results/vllm_validation/qwen2.5-1.5b_rule_testvm_2026-12-17.json` (local, gitignored).
  Open: Gemma 4 E4B and Ministral 3 8B on the H100 (real checkpoints).
- [x] One engine per comparison in the stream (found 2026-12-16): SAPT's routed model has no vLLM
  path, so every Phase 6 TEST score (policies, O-LoRA, InfLoRA, SAPT) stays on HF
  (`evaluation.stream_test_backend: hf`, D-032); the engine is part of `_measure`'s cache key (a
  phase-5 vLLM score is never reused in Phase 6); stream files record `test_scoring`. Tests:
  `tests/test_vllm_export.py` (cache and routing). Cost estimate in D-032 (about 5 h per order on
  the shared test VM for Qwen2.5-1.5B).

## Analyses (Workstream B)

- [x] `scripts/analyze_study.py` on Study 1: all ten analyses; `docs/study1_reanalysis.md`.

## Reporting — combining the runs (D-033, FR-SR.1–9)

- [x] D-033 registered as `PROPOSED` (2026-12-17), before any Study 2 run: which runs count,
  per-backbone seed aggregates, paired (task, seed) bootstrap, primary `amaun_v2` vs
  `always_separate` with TOST δ = 0.02, everything else secondary. Authors to review.
- [x] `scripts/analyze_study.py` on a Study 2 run: `amaun_v2` and its random-order stream by default;
  B4 keeps `amaun_v2`'s steps 1–2 and reads the selected model's utilities. *Test:*
  `tests/test_study2_report.py::test_study_defaults_*`, `::test_tau_sensitivity_keeps_amaun_v2_*`.
- [x] `src/amaun/analysis/study2_report.py`, `scripts/report_study2.py`: run discovery and health,
  seed aggregates, Phase 5 comparisons and TOST, FUSE grid by stratum, attribution, reuse-gate
  draws, utility, streams, federated, costs, Markdown. *Test:* `tests/test_study2_report.py`
  (14 tests on hand-built runs with known answers; local and test VM, 2026-12-17).
- [x] Dummy end to end (local CPU, 2026-12-17, `configs/experiments/study2.yaml`): three dummy-qwen2
  seeds, each Study 2 then `run_federated_study2.py --resume`, all exit 0; `analyze_study.py` on each
  (B4 and B5 report "nothing to analyse": dummy scores are 0, so no task is eligible);
  `report_study2.py` on the three: 3/3 included, every section built, streams (5 arms incl. O-LoRA,
  InfLoRA, SAPT) and federated (3 arms) compared over 3 seeds; Phase 5 comparisons empty for the same
  reason. The hand-built tests cover the numbers.
- [x] Authors review D-033; mark `RESOLVED` (approved 2026-12-17, before any Study 2 run).
- [x] `scripts/launch_study2.py`: the 9 runs + 3 federated phases as one queue over the GPU slots,
  longest first (Ministral, Gemma, Qwen; seed 1234 first), Qwen's federated chained to its study;
  restart-safe (done skipped, unfinished resumed, a live lock never doubled). *Test:*
  `tests/test_launch_study2.py` (4 tests; local, 2026-12-17).

## Reduced design (D-034)

- [x] D-034 registered (2026-12-17, decided by the authors): Qwen2.5-1.5B 3 seeds, Gemma 4 E4B and
  Ministral 3 8B seed 1234; adversarial orders on Qwen only, without baselines; stream policies
  `amaun_v2`, `amaun`, `always_separate`, `compress_val`; K = 10; federated seed 1234, 12 settings.
  About 216 dedicated-H100 hours projected (was 736).
- [x] Config and code: `study2.seeds_by_backbone`, `study2.federated.seeds`, per-order `backbones` /
  `baselines`; the launcher plans 5 studies and 1 federated phase; the report's grid and seed
  threshold follow the registration. *Test:* `tests/test_study2_registration.py` (7 tests),
  `tests/test_study2_report.py::test_registered_seeds_*`, `::test_a_missing_seed_*`,
  `tests/test_launch_study2.py::test_plan_keeps_registered_seeds_only` (local, 2026-12-17).
- [x] Memory rule (authors, 2026-12-17; D-034): gradient checkpointing on every training loop.
  Measured on the test VM: batch 16 needs 73 / 184 / 176 GiB without it, 12 / 40 / 28 with it. The
  baselines and fusion + KD honour the flag (`amaun.training.checkpointing`; Study 1 unchanged).
  *Test:* `tests/test_gradient_checkpointing.py` (11 tests: same gradients with it on and off).
  Day one: `scripts/check_backbone.py --batch-size 16 --seq-len 1024` with checkpointing on.
- [x] Memory rule, second part (authors, 2026-12-18; D-034): the output layer + task loss in chunks
  of 1 024 answer positions (`training.output_loss_chunk`, `amaun.training.output_loss`) in every
  Study 2 training loop (adapters, fusion's task loss, O-LoRA, InfLoRA, SAPT, the preflight's
  training check); Study 1 unchanged. Test VM H100 at batch 16 (peak reserved, full logits →
  chunked): Qwen 21.0 → 8.2, Gemma 56.5 → 25.4, Ministral 36.0 → 28.8 GiB at the worst shape;
  losses agree to 6 digits; gradients within the full-logit path's own run-to-run noise (D-034).
  `check_backbone.py`'s new match check passes on all three checkpoints. *Test:*
  `tests/test_output_loss.py` (26 tests).
- [x] Full suite on the VM after these changes: 555 passed (CPU, 2026-12-17); one dummy Study 2 seed
  plus its federated phase locally, exit 0, no failures.

## Before any Study 2 TEST read

- [x] Full suite green on the final code: 592 passed (macOS CPU, 2026-12-18, after D-034's chunked
  output loss; 592 on the test VM, CPU, the same day). One dummy Study 2 seed plus its federated phase
  locally with it on, exit 0, no failures. Rerun after any further change.
- [x] Real-model peak memory with checkpointing on (test VM GPU, 2026-12-18, one forward + backward
  at batch 16, plain LoRA). `check_backbone.py --batch-size 16 --seq-len 1024` (512 answer tokens,
  an upper bound no task reaches): 20.7 / 55.7 / 35.5 GiB (Qwen / Gemma / Ministral), exit 0. The
  real worst-case rows (peak reserved): 768 + 128 (billsum, sum, domain) 13.3 / 42.5 / 28.8;
  512 + 256 (instr) 13.8 / 42.0 / 29.3; 256 + 512 (longform) 19.6 / 52.0 / 34.3. Fusion + KD keeps
  one graph alive at a time (task batch, then a 2-row retention batch), so it peaks near these.
- [x] Gemma's GPU share (D-034, resolved 2026-12-18): with checkpointing alone, longform's 52.0 GiB
  + the vLLM server at 0.35 of an 80 GB H100 (27.9 GiB) + the CUDA context was about 1 GiB over the
  card. Fixed by the memory rule's second part: Gemma's worst shape now peaks at 25.4 GiB, so about
  53 GiB with the vLLM server; the share stays 0.35.
- [x] Real backbones fetched and pinned (T-11 of `specs/rineng_study2_backbones/tasks.md`; test VM,
  2026-12-17): Gemma 4 E4B and Ministral 3 8B pinned and checked on CPU (D-032 "Real backbones");
  Ministral's fixed system prompt, Gemma's `<turn|>` target ending and Ministral's tokenizer fix
  adopted. GPU peak memory measured on the test VM's H100 (2026-12-18, above).
  Gemma's numerics (2026-12-18): a row's logits never depend on the other rows' content (exactly
  0.0), but the batch size changes the fp32 LoRA matmuls' kernels and Gemma amplifies that rounding
  (row alone vs in a batch of 4, real text: max logit difference 7.0, greedy argmax 99.9 % the same;
  Qwen 0.44). Expect Gemma's HF noise floor in `validate_vllm_scoring.py` to be wider than Qwen's.
- [x] Stream scoring batch chosen (2026-12-17): HF batch 32 for every Phase 6 TEST score, SAPT's
  included (`evaluation.stream_test_batch_size`; D-032, measured on Qwen2.5-1.5B).
- [ ] Day-one time projection per backbone; fallback decision (D-031). Rough estimates before it
  (2026-12-17, Study 2 workload counted from the config, priced with Study 1's measured L4 costs and
  its actual/projected ratios; Gemma ×2.7 and Ministral ×5.3 Qwen, from model size): one L4 about
  4 000 GPU-hours (Qwen 420, Gemma 1 130, Ministral 2 220, federated 280), and Gemma and Ministral
  fit only with Study 1's L4 settings and HF scoring; one H100 about 740 GPU-hours with vLLM and stream
  scoring at batch 32 (±40 %; 850 at batch 8), about 15 days on two. Seed 1234 (three stream orders) likely exceeds the 96 h per-run budget on Gemma and
  Ministral, and the registered fallback covers only seeds 2345 and 3456. Per-run cap raised to
  240 h (authors, 2026-12-17; D-032 "Per-run time cap"), above Ministral seed 1234's ~215 h.
- [x] Authors review D-032; mark `RESOLVED` (2026-12-17).
