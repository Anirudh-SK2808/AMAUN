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
  server started and served (GPU0 at 9 %, 1.31 GiB KV cache). Gemma 4 E4B and Ministral 3 8B
  (2026-12-18, share 0.35, `--language-model-only`): started and served the whole validation
  (weights 16.65 / 18.59 GiB, KV cache 55 733 / 47 104 tokens). Open: the dedicated run host.
- [x] `scripts/validate_vllm_scoring.py` per backbone; adopt only on PASS (D-032's noise-referenced
  rule, adopted 2026-12-16, amended 2026-12-18; `evaluation.vllm.validation`). All three pass 12/12
  under the amended rule (below).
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
  Gemma 4 E4B and Ministral 3 8B under the rule (test VM H100, real checkpoints, 2026-12-18):
  **FAIL**, Gemma 8/12 rows pass and Ministral 6/12. Every failing row fails on the identical-text
  criterion alone; every row passes the score, sign-test and adapter criteria. Failing rows: sum
  (all three adapters on both; identical 31–38 % against floors of 47 % and 45 %; HF b1 vs b8 is
  itself only 52 % and 50 %), gsm8k backbone on both (60.3 % vs 61.7 %; 57.0 % vs 58.3 %), and
  Ministral's gsm8k r16 and r32 (54.0 % and 54.7 % vs 58.3 %). Two rows sit exactly on the score
  bound at n = 300 (Gemma gsm8k r32: 4/300 against 1/300 + 0.01; Ministral gsm8k r16: 6/300 against
  3/300 + 0.01); their sign tests show no direction (p 0.34, 0.24). Sentiment scores 0.0 on every
  row of both: zero-shot and synthetic-adapter outputs are not the bare label ("Sentiment:
  **Positive", "The sentiment of this"), so its score check is vacuous here; its texts are 99–100 %
  identical. Speed-up 2–28×. Reports: `results/vllm_validation/{gemma-4-e4b,ministral-3-8b}_rule_testvm_2026-12-18.json`
  (local, gitignored).
  Rule amended by the authors (2026-12-18, before any Study 2 run or TEST read; D-032): identical
  text is reported, not judged. Re-judged with `--resume` from the kept passes (nothing regenerated):
  Gemma **PASS 12/12**, Ministral **PASS 12/12**; Qwen's 12/12 stands (the rule only got looser).
  `NoiseRule` refuses a config that still sets `identical_margin`. Reports:
  `results/vllm_validation/{gemma-4-e4b,ministral-3-8b}_rule_amended_testvm_2026-12-18.json`
  (local, gitignored). *Test:* `tests/test_vllm_export.py::test_identical_text_is_reported_not_judged`.
- [x] `evaluation.backend: vllm` for the registered runs (2026-12-18; dummy runs stay on `hf`).
  `scripts/launch_study2.py` starts each job's server before the job: the job's backbone from its
  pinned snapshot (`model.cache_dir`), on the slot's GPU, on the slot's own ports (slot i: 8100 + 10 i
  to + 9), share `--vllm-share` 0.35; the job starts once `/v1/models` serves exactly that snapshot,
  gets the address in `AMAUN_VLLM_URL` (outside the config, so `--resume`'s config hash is unchanged),
  and the server is stopped when the job ends. A watchdog follows the job's lock and stops the server
  if the lock stops standing for it (launcher died, job taken over by a later launcher, job over), so
  a killed launcher leaves no server holding a card. The run refuses a server that does not serve
  its backbone (`serves_backbone`). Exported adapters are deleted when evicted from the server (a
  run scores hundreds, 130–270 MB each on the 8B backbones). *Test:* `tests/test_launch_study2.py`
  (server start, wrong model, early exit, missing snapshot, watchdog cases, handed to the run and
  stopped, failed server stops the chain, dry run lists the servers), `tests/test_vllm_export.py`
  (address override, backbone check, eviction deletes the export, actual vllm / dummy hf).
  Test VM H100 (2026-12-18, real `vllm_server.sh` and Qwen2.5-1.5B snapshot, the launcher's
  `run_chain` with a stand-in job): server served in 55 s on slot 3's port, the job read its
  address, confirmed the backbone and generated through it, the server stopped with the job; with
  the launcher killed mid-job the server stayed up for the job and the watchdog stopped it when the
  job ended. Nothing left running.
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
  `tests/test_launch_study2.py` (4 tests; local, 2026-12-17). Each job's vLLM scoring server since
  2026-12-18 (see Scoring path). `--stop-after P0` (run script and launcher, 2026-12-18): Phase 0
  (preflight and time projection) for every run before any training, resumable from Phase 1 under
  the same config hash (dummy: stopped after P0 in 12 s, then `--resume` ran P1-P7 with P0 kept, no
  failures); federated phases wait; `--first-slot` gives a second launcher its own ports. *Test:*
  `tests/test_stop_after.py`, `tests/test_launch_study2.py`.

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

## Code review fixes (D-035, code_review.md)

- [x] Crashes: re-compression of a compressed adapter (#1), the gradient probe's memory (#3; the
  memory rule now covers it, and the preflight checks it), and the Phase 0 projection priced per
  path (section 1). *Test:* `tests/test_code_review_fixes.py`.
- [x] Methodology: both-roles holdout over every host task (#5), stream merge counts (#2), the
  baselines' longform forgetting by D-027 (#7, streams only), gate draws' post-training outcome (#9),
  federated fusion on the client's own shards and one server round per index (#10).
- [x] Smaller: exact module paths in the PEFT export (#4), 0.0 distance (#6), `--backbone` required
  for actual runs (#11), input-gradient hooks removed after every checkpointed loop (#12),
  throttled measurement saves (#13).
- [x] 3A caching: capped streams start from their uncapped twin (dummy Study 2: all 16 Phase 6
  streams identical with and without it), Eq. 17 merged-adapter probes once per step,
  compress_val executes its measured fusion.
- [x] Suite 616 passed (macOS CPU and the test VM, 2026-12-18); dummy Study 2 seed 1234 plus its
  federated phase, exit 0, projection with every kind priced.
- [x] Real-model memory of the fixed probes (test VM H100, 2026-12-18, peak reserved, worst shapes
  256 + 512 and 768 + 128). Study 2 resolves `features.gradient.reference_batch_size` to 4 (the
  review's 8 is `configs/utility/default.yaml`'s, which Study 2 does not use), so the probe ran at 4:
  gradient probe with the memory rule 20.1 / 18.3 GiB (Gemma), 19.9 / 19.7 (Ministral); divergence
  probe on 2 rows 31.2 / 33.7 (Gemma), 25.2 / 26.6 (Ministral). Gemma's 33.7 + the vLLM server's
  27.9 + the CUDA context is about 63 GiB of the 80 GB card. Reports:
  `results/memory/probe_{gemma-4-e4b,ministral-3-8b}_testvm_2026-12-18.json` (local, gitignored).
- [x] #7 and #8 decided (D-036, 2026-12-18). #7: ELI5 (the only interval-scale task) judged by its
  gain over zero-shot in Phase 3 (labels, utility targets, reuse gap), Phase 5's FUSE forgetting
  and `compress_val`'s relative scores; ratio tasks and Study 1 unchanged; the federated phase has
  no ELI5. #8: divergence kept on the first 2 probe examples, verified identical in Study 1's run
  commits (`e5a413c`–`4c84ec5`); to be described as such. *Test:* `tests/test_interval_scale_rules.py`.
- [ ] Section 3B cuts on day one (`compress_val` random order only; federated 4 clients only).

## Before any Study 2 TEST read

- [x] Full suite green on the final code: 592 passed (macOS CPU, 2026-12-18, after D-034's chunked
  output loss; 592 on the test VM, CPU, the same day). One dummy Study 2 seed plus its federated phase
  locally with it on, exit 0, no failures. Rerun after any further change. Since: 616 after D-035
  (macOS and the test VM), 617 after D-032's rule amendment, 626 with the launcher's scoring servers
  (macOS, 2026-12-18).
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
  Phase 0 on the run host (test VM, `/root/amaun-study2`, `--stop-after P0`, 2026-12-18), all five
  registered runs. Attempt 1 (15:40-17:00, `d21639e`): every run aborted, its memory checks passed
  (vLLM shares 0.37 / 0.45), but BERTScore's encoder (`FacebookAI/roberta-large@722cf37`) was not on
  the host, so the BERTScore check and the timing probe failed. Fetched (weights, config, tokenizer;
  sha256 of the weights equals the Hub's LFS id; offline load ok; only the unused pooler is missing).
  Attempt 2 (18:01, shares 0.41 / 0.55): Qwen seed 1234 passed every check but the projection,
  P1 1.5 h, P2 2.5 h, P3 13.6 h, P5 10.8 h, P7 0.2 h and **P6 4.75 M h**: the baselines' branch cost
  divided LoRA weights by `frozen_parameter_count`, which counts tensors (338), not weights (ratio
  54 629 instead of 0.012 on Qwen). Fixed: the ratio uses the backbone's linear-layer weights
  (embeddings and vision / audio towers excluded). *Test:*
  `tests/test_code_review_fixes.py::test_study2_workload_prices_every_item_on_its_path`.
  Attempt 3 (18:33-19:58, `0f700ef`, shares 0.36 / 0.55): all five passed every check and fit the
  cap: Gemma 128.3 h, Ministral 118.5 h, Qwen s1234 100.6 h, s2345 65.9 h, s3456 57.6 h (provisional:
  the quality probe was timed at batch 16, below). A units-and-paths review of `0f700ef` (pasted,
  2026-12-18), each point checked in the code: the validation loss (`_validation_loss`, P0-P3) built
  full logits at batch 16 (Gemma 4's 262k vocabulary beside the vLLM server; it survived Phase 0
  on GPU0) and now follows `training.output_loss_chunk`; `quality_example` reused Study 1's
  `probe_quality` on one batch of 16 while the runs probe pairs, so it was underpriced, and is now
  timed on pairs over the runner's per-call count; timed blocks sync the GPU; Phase 2 prices one
  fusion set-up per fusion (zero-step variants included); SAPT's final TEST is priced through every
  branch; the ratio's tower filter names `projector` / `multimodal` and counts logical weights; the
  backbone reports `frozen_tensor_count` and `frozen_weight_count` (check_backbone's
  `frozen_parameters` said 338 on Qwen); SAPT's router bytes use the element size. Unchanged:
  `memory_limit_gb` is decimal GB (69.85 GiB, conservative). *Test:*
  `tests/test_review_units_2026_12_18.py` (chunked loss = full logits on the three dummy
  architectures; Study 1 / Study 2 chunk; the real `Study2._timing_probe` probes pairs; frozen
  counts), `tests/test_code_review_fixes.py` (towers, SAPT final TEST, Phase 2 set-ups).
  Speed review of the projection (pasted, 2026-12-18), each item checked in the code. Attempt 3's
  hours by kind of work: fusion steps 37-48 % of a run, training steps 11-26 %, the quality probe
  8-15 % (underpriced), Phase 6 TEST generation 7-10 %. Applied, each tested for equal results:
  the quality probe's statistics on the answer rows only, on the model's device (bit-identical on
  the CPU; on the H100 fp32 rounding only: confidence / ECE ~3e-6, entropy ~1e-4 on ~12, token
  accuracy identical; the statistics step 40-166x faster); Phase 6's HF evaluator skips the
  teacher-forced loss pass unless the task reports `perplexity` (longform keeps it; scores and
  predictions identical, Phase 6 reads only primary scores); the chunked loss skips
  `checkpoint()` when no gradient is taken (bit-identical); the fusion loop reads every module's
  coefficients in one transfer per step (identical values). Not applied: `_validation_loss` at
  batch 32 (a batch-size change moves Gemma's logits, not exact); probe caching (the gradient
  probe runs with dropout in train mode, so a cached value is not the recomputed one); vectorised
  frozen branches (changes the summation order of the fused module AMAUN's fusion shares);
  teacher and tokenisation caches (exact but under 0.5 h and ~4 min a run; the teacher cache would
  hold full-vocabulary logits of 12 seeds). *Test:* `tests/test_speedups_2026_12_18.py`.
- [x] Run host restarts (2026-12-18, owner approval). The test VM is a Docker container; it restarts
  every odd date at 06:18-06:23 IST (20 boots logged since 2026-11-09 in
  `/root/early_stop/auto_recover.log`; 2026-12-07 10:57 was a host reboot) and keeps its disk, but
  every process dies. The container's restart hook (`/root/.bashrc` PID-1 shell and
  `/etc/default/ssh` -> `/root/early_stop/auto_recover.sh`, once per boot) no longer relaunches the
  owner's finished projects (kept as `auto_recover_legacy_2026-12-18.sh`); it starts the CUDA MPS
  daemon, then `/root/amaun-study2/relaunch.sh`: one launcher over both GPUs, longest first, vLLM
  share 0.40, which resumes every unfinished run and does nothing while a Study 2 launcher is alive;
  each session's commit goes to the run folders' `COMMITS.log` (no git on the host). The launcher
  retries a scoring server that cannot start (its share still held) every 5 min for 2 h instead of
  failing the job; a missing snapshot fails at once. Every file a resumed run reads back (adapters,
  metadata, repository index, Phase 4 models, gate, normaliser, baseline step files, `decision_study`
  JSONs) is written atomically, the bytes unchanged (`amaun.utils.atomic`). The full queue starts at
  the 2026-12-19 restart (machine free); this boot is marked recovered so nothing starts before.
  *Test:* `tests/test_restart_safety.py`, `tests/test_launch_study2.py` (retry, missing snapshot).
  Review of `a6aac73` (pasted, 2026-12-18), each point checked: (1) real -- a lock's PID was taken
  as its owner whenever alive, but PIDs restart from 1 in a restarted container, so a run killed at
  one restart could be skipped at the next ("running under another launcher"); a lock now counts
  only if its PID is this job's `scripts/run_*.py` or `scripts/launch_study2.py` and started no
  later than the lock was written, and the relaunch script (now `scripts/relaunch_study2.sh`,
  linked as `<deploy>/relaunch.sh`) moves stale locks aside when nothing of Study 2 is alive;
  (2) Gemma's Phase 0 peak is 33.9 GiB (Ministral 28.6, Qwen 13.0): with a 0.5 share (39.8 GiB)
  about 4-5 GiB of a free card remain, untested by Phase 0 (it ran at 0.36); the share is
  `VLLM_SHARE`, lowered to 0.40 by the owner (about 14 GiB clear of Gemma's peak); (3) no zombies (`poll()` and `stop_server` reap);
  lock writes now atomic; (4) `fsync` before every atomic rename and of the directory after it
  (a host crash, not only a restart); orphaned vLLM export folders (`client-*`, up to ~2 GB per
  killed job; 241 MB from attempt 2 found) are removed by the relaunch script when nothing is alive.
- [x] Answer-format amendment (D-038, 2026-12-19). The evening run of 2026-12-18 (Ministral and Qwen
  seed 1234, Phases 0-2, commit `041c56a`) showed zero-shot label answers cut off before the label
  (Ministral IMDb 0.003); measured on VALIDATION on the running servers, one answer-format line fixes
  it for label, extractive-QA, FinQA and dialogue prompts, and a 512-token cap fixes GSM8K's
  truncation. Overrides in `study2.yaml` only (Study 1 untouched). The changed tasks' train /
  validation / support splits are drawn afresh (the split hash includes the prompt); TEST rows stay.
  All runs restart from Phase 0; the evening run is archived. *Test:* `tests/test_answer_format_d038.py`.
- [x] `--prepare-only` on the run host with D-038 (2026-12-19, `e96961d`): all 24 tasks built, none blocked,
  leakage audit clean; irony 2062/400/400 and GSM8K 5973/750/750 at their designed sizes. Split digests
  changed for exactly the 16 tasks whose prompts changed; the 8 others (sum, xsum, billsum, instr,
  longform, ner, fewnerd, gsm8k) are byte-identical to before. The pre-D-038 runs are archived on the
  host (`results/actual/pre-d038-041c56a`, `adapters/actual/pre-d038-041c56a`).
- [x] Sampling, overlap and truncation amendment (D-039, 2026-12-19). DBpedia's TRAIN / VALIDATION /
  SUPPORT were Company-only (class-sorted upstream, 25 000-row window); SQuAD v2's window covered a
  quarter of its articles and held SQuAD v1.1 rows that qa / qa-B train on. Whole-split windows for both,
  qa / qa-B rows removed from squad_v2's pool, middle truncation for all 24 tasks, label caps 8 (DBpedia
  10). Code: frozen-backbone task embedding (LoRA bypassed), SAPT reflects the current task too, ELI5
  left out of the pooled stream comparison when its reference has no gain, train-first decisions
  charged for the discarded adapter. *Test:* `tests/test_d039.py`.
- [x] `--prepare-only` on the run host with D-039 (2026-12-19): EXIT=0, none blocked, leakage and content
  audits clean. DBpedia has all 14 classes in every split (largest 7.9-10 %); squad_v2 dropped 1 416 pool
  rows held by qa / qa-B and none remain in TRAIN / VALIDATION / SUPPORT (unanswerable share 38-39 %, up
  from 33 % upstream because only answerable rows leave; TEST, from v2's validation split, keeps 4 rows
  that are also qa TEST rows -- no training on either). Suite: 720 passed (macOS). The D-038 Qwen runs
  of 02:38 (Phase 0 only) are archived (`results/actual/pre-d039-e96961d`); every run restarts.
- [x] Out-of-memory retry (D-040, 2026-12-20). Another user's recurring job on GPU 1 made Gemma's Phase 3
  pairs fail in ~10 s each (57 lost across four bursts; Ministral 2). Phase 2 / Phase 3 units (no side
  effects) now wait 180 s and retry up to 10 times on `torch.OutOfMemoryError`; retries are recorded in
  the checkpoint state. Gemma restarted in place with its vLLM server kept. *Test:* `tests/test_d040.py`;
  suite 728 passed (macOS).
- [x] Longer out-of-memory retry, Phases 5 and 6 (D-041, 2026-12-20). The other user's job held GPU 1 for
  over an hour (Gemma lost 2 more pairs) and a second one took GPU 0's free memory ahead of Ministral's
  next Phase 5 training. The retry now waits up to 8 hours (160 × 180 s) and covers each Phase 5 task and
  option and each Phase 6 unit; Phase 6 streams load and save their state as a copy, so neither a retry
  nor a resume sees a half-finished step. Both runs restarted in place with their vLLM servers kept.
  *Test:* `tests/test_d041.py`; suite 733 passed (macOS).
- [ ] AMAUN's fuse step from samples of the fused hosts; `amaun_v0`'s constant features get z = 0 (D-042,
  DRAFT 2026-12-20). The registered utility network fused every Ministral arrival into fragile hosts
  (2 of 4 eligible tasks acceptable). With `full_study.fuse_step: sample_correction`, each candidate is
  fused and its old tasks sampled on 32 SUPPORT examples; a logistic forgetting model (chosen on Phase 3 by
  out-of-fold Brier score) picks the host; the new task is checked on that host's own 128-example sample
  (paired-bootstrap SE); FUSE if P(forgetting ok) × P(retention ok) ≥ 0.5. Phase 4 fits the model from
  Phase 3's stored per-example predictions; Phase 5 and the streams reuse the sampled fusion; a
  `sample_rule` policy reports the simple rule. First version pushed as `866556c` (it never fused on
  Ministral's 12 tasks); this revision is local. Not deployed. `scripts/switch_fuse_step.py` switches a stopped run
  in place (fuse-step keys only; registered outputs archived; Phase 3, Phase 5 options and untouched streams
  kept). Open: the authors' approval to deploy. *Test:* `tests/test_d042.py`, `tests/test_d042_switch.py`
  (and `tests/test_utility_revision.py`'s
  legacy-normaliser check, now z = 0); dummy-tier Study 2 through Phase 6 with the step on; Ministral's
  stored Phase 3 gives 162 of 162 rows.
- [x] Authors review D-032; mark `RESOLVED` (2026-12-17).
