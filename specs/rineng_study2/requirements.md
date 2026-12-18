# rineng_study2 — Requirements (C1–C5, C9, Study 2 driver, streams)

Source: `docs/rineng_revision_plan.md` §5–§6 and `docs/decision_register.md` D-031. Multi-backbone
support (C0) is `specs/rineng_study2_backbones/`. Baselines (C7), federated (C8) and the vLLM
scoring path (C6) have their own sections below because they are separate code paths.

Every Study 1 behaviour stays reproducible: each change is behind a config key whose absence gives
the Study 1 behaviour, and the D-030 replay identity checks keep passing.

## C1 — BACKBONE held to the CREATE tolerance

| ID | Requirement |
|---|---|
| FR-S1.1 | Policy `amaun_v2`: REUSE gate (before training) → temporary adapter → BACKBONE only if the backbone's SUPPORT probe score reaches the equivalence bar of the temporary adapter's SUPPORT probe score → FUSE if U* ≥ τu → CREATE. |
| FR-S1.2 | A decision made after training the temporary adapter records `temp_trained: true`; the scored cost of an executed BACKBONE or REUSE under such a decision includes the temporary adapter's training time. Study 1 policies are scored exactly as before. |

## C2 — Cost in bytes

| ID | Requirement |
|---|---|
| FR-S2.1 | `full_study.criteria.cost_basis: adapters | bytes` (absent = `adapters`, Study 1). With `bytes`, the oracle, decision correctness and cost excess rank options by stored bytes, then training time. Cost excess always reports adapters, bytes and seconds. |
| FR-S2.2 | `full_study.fusion_selection.require_byte_saving: true` makes only fusion variants whose stored fused adapter is no larger than one rank-r adapter eligible in Phase 2 (so a FUSE can save bytes over CREATE). Absent = Study 1 rule. |
| FR-S2.3 | Sensitivity margins `full_study.criteria.sensitivity: [[eq, forgetting], ...]` re-score every task under each pair; reported beside the primary table, labelled secondary. |

## C3 — Compression and cap-aware decisions (streams)

| ID | Requirement |
|---|---|
| FR-S3.1 | At the cap, `amaun_v2` chooses among BACKBONE for the new task, FUSE the new task into a host, and COMPRESS two stored adapters then CREATE, by the smallest predicted worst-task degradation: BACKBONE `1 − probe(backbone)/probe(temp)`; FUSE `max(1 − r̂, f̂)` of the best host; COMPRESS `max(1 − r̂, f̂)` of the best stored pair (Eq. 17), where r̂ and f̂ are the utility model's relative-new and forgetting heads. Ties go to BACKBONE. |
| FR-S3.2 | Policy `compress_val`: the simple rule R3 asks for. At the cap it measures, on VALIDATION, the top-k FUSE hosts and top-k stored pairs (k configurable) and executes the option with the highest minimum relative score over every affected task (new and old). |
| FR-S3.3 | Every compression event logs the merged pair, the scores of every task served by the merged adapter immediately after the event, and again at the end of the stream. |

## C4 — Reuse gate

| ID | Requirement |
|---|---|
| FR-S4.1 | `utility.reuse_gate.tie_break: id | similarity` (absent = `id`). `similarity` breaks equal predicted gaps by the smaller task-representation distance, then by id. |
| FR-S4.2 | Probe size from `full_study.probe_examples` (Study 2: 64). |
| FR-S4.3 | `full_study.reuse_gate_draws: K` re-runs the gate and the BACKBONE probe rule on K independent SUPPORT draws per held-out task (seeded); reports the selection frequency of every candidate and the share of draws whose selected option is acceptable on the measured TEST options. |

## C5 — Utility cross-validation

| ID | Requirement |
|---|---|
| FR-S5.1 | `full_study.utility_cv.holdout: new_task | both_roles` (absent = `new_task`). `both_roles` holds out a task group (a task and its duplicates) as the incoming task **and** removes every training pair in which the group is the host. |
| FR-S5.2 | `full_study.utility_cv.nested_selection: true` additionally runs the whole selection — model family, hyperparameter and τu — inside each outer fold and reports the out-of-fold thresholded decision accuracy (FUSE chosen iff a beneficial merge exists, and of the right host). The final model is still fitted on all pairs by the registered rule. |
| FR-S5.3 | Supervision examples record the host task, so the holdout can find a pair's host. |

## C9 — Task pool

| ID | Requirement |
|---|---|
| FR-S9.1 | Every Study 2 task is a curriculum entry with a pinned revision, licence note, row adapter, prompt, metrics and volumes; no code change is needed for tasks the existing row adapters handle. |
| FR-S9.2 | New row adapter `final_answer` (GSM8K: the text after `####`), and metric `numeric_match` (numbers compared after normalisation). |
| FR-S9.3 | `scripts/verify_tasks.py` fetches a few rows of every configured task on the run host and checks fields, labels and revisions, before any registration. |

## Study 2 driver

| ID | Requirement |
|---|---|
| FR-SD.1 | `Study2(FullStudy)` with config `configs/experiments/study2.yaml`; selected per backbone with `--backbone` and per seed with `--seed`. |
| FR-SD.2 | Phase 3 adds `study2.fused_host_pairs` supervision pairs whose host is an already-fused adapter (seeded choice of (A, B, C): fuse A into B, then measure C into the fused host). |
| FR-SD.3 | Phase 5 measures FUSE into every candidate (`full_study.fuse_top_k: null` = all), unless the pre-registered fallback (`study2.fuse_fallback`) applies to this seed. |
| FR-SD.4 | Phase 6 runs every configured arrival order (`study2.stream.orders`: random with a seed, `related_first`, `unrelated_first`) × cap × policy, and the baselines of C7 on the same orders. An order may be limited to `seeds` and `backbones`, and `baselines: false` runs it without the C7 baselines (D-034). |
| FR-SD.6 | `study2.seeds_by_backbone` registers each backbone's seeds and `study2.federated.seeds` the federated phase's; a run whose (backbone, seed) is not registered refuses to start; a backbone the map omits is not limited (D-034). |
| FR-SD.5 | Every artefact records backbone, seed, order and the code-path switches above. |
| FR-SD.7 | Memory rule (D-034): every Study 2 training loop (adapters, fusion's task loss, O-LoRA, InfLoRA, SAPT, the preflight's training check) and the feature extraction's gradient probe (D-035) apply `training.gradient_checkpointing` and `training.output_loss_chunk` (the output layer + loss in chunks of answer positions, recomputed in the backward pass); the loss is the full-logit loss up to floating-point summation order, unsupported logit post-processing is refused, and Study 1's paths are unchanged. `scripts/check_backbone.py` verifies the match on each real checkpoint. |
| FR-SD.8 | Phase 0's projection (D-035) prices every work item on the path it runs: validation loss, quality probe, generation on the scoring engine, Phase 6 TEST at the stream batch, feature extraction per call and per candidate, fusion set-up; no item is unpriced. A capped stream starts from its uncapped twin's state where its cap first binds. |

## Reporting — combining the runs (D-033)

Reads finished run directories only; never loads a model and never re-scores anything.

| ID | Requirement |
|---|---|
| FR-SR.1 | `scripts/analyze_study.py` runs on a Study 2 run: the policy is `amaun_v2` and the B7 stream is `random_amaun_v2_no_cap` when the run's config has a `study2` section (Study 1 unchanged); B4 keeps the decisions the utility cannot change (`amaun`: step 1; `amaun_v2`: steps 1–2) and reads `amaun_v2`'s utilities from the selected model (`amaun`). |
| FR-SR.2 | `scripts/report_study2.py` finds every run under a results root by its `summary.json` and lists the (backbone, seed) grid against the registered seeds (D-034; a run of an unregistered seed is excluded). A run enters the tables only if it is the run mode asked for, has no failures and no skipped phase, and its design (config without backbone and seed) matches the first run's; every excluded run is listed with the reason. Non-`actual` output is labelled as not reportable. |
| FR-SR.3 | Run-level numbers (Phase 5 policy rows, stream rows, federated rows, costs, utility fit, repeatability) are reported per backbone as mean ± sample SD over seeds with n; a cell from one run (the adversarial orders) is shown as one value, labelled, and never compared. |
| FR-SR.4 | Paired comparisons use `amaun.evaluation.stats.compare_arms` (D-012): pairs are (task, seed) within a backbone; refused below the backbone's registered seed count, capped at 3 (D-034: one-seed backbones resample tasks and are labelled "no seed variance"). Phase 5 quality per pair is (executed option's TEST score − reference's) / \|CREATE's score\| on eligible tasks; bytes per pair are the stored bytes after the executed option. |
| FR-SR.5 | Primary (one per backbone): `amaun_v2` vs `always_separate`, no cap: quality with TOST at δ = 0.02 (equivalent when the 90 % bootstrap CI lies in (−δ, δ)) and bytes. Secondary, unadjusted and labelled: `amaun_v2` vs every other Phase 5 policy, at each cap; the pooled row over backbones (pairs keyed by backbone and task). |
| FR-SR.6 | Streams: per backbone × order × cap, every policy and baseline's final bytes, mean final score, mean and max forgetting, training seconds; on the random order, `amaun_v2` vs every other arm at the same cap on per-(task, seed) final scores. |
| FR-SR.7 | Federated: per (clients, α) × arm, mean final score, max forgetting, upload and download bytes, repository bytes per client; `gated` vs `fedavg_lora` and vs `none` on per-(client·task, seed) final scores. |
| FR-SR.8 | FUSE grid by stratum (near-domain, look-alike, unrelated): share of measured FUSE options acceptable and share harmful (host forgetting above the criterion), the oracle option's kind, and `amaun_v2`'s choice; seeds under the registered fallback are flagged. |
| FR-SR.9 | Writes one JSON (every number, with the inputs' run directories and config hashes) and one Markdown file with the main tables. |

## Acceptance

- Whole suite green, Study 1 config hashes unchanged, D-030 replay checks pass.
- Unit tests on hand-built numbers for every new rule (C1, C2, C3 rule, C4 tie-break, C5 holdout).
- A dummy-tier Study 2 runs end to end on `dummy-qwen2` with a reduced task list, including one
  stream with a cap that forces compression.
