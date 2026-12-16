# Results in Engineering revision plan (RINENG-D-26-27171)

Started 2026-12-16; decisions locked the same day (Section 1). The journal's deadline is
2027-01-04; the authors are requesting an extension. Working target: results in late January,
revised manuscript by mid-February 2027. Hardware: 2 × H100 (80 GB) from 2026-12-17.

This plan answers every point from the handling editor, Reviewer 1 (R1) and Reviewer 3 (R3).
Section 10 maps each point to the work items.

---

## 0. Strategy

The reviewers' central objection is correct: Study 1 shows no case where the learned utility did
anything except block fusion. τu (0.903) was above every predicted utility, so every correct
decision came from the reuse gate or from defaulting to CREATE.

- **Study 1** is the existing L4 run (`docs/l4_full_study_results.md`). It is kept, re-analysed
  offline (Workstream B) and described correctly in the revised paper.
- **Study 2** is a new, pre-registered study on the H100s. Method fixes suggested by Study 1
  (Workstream C) are fixed before Study 2 reads any TEST row, and are judged only on held-out tasks
  whose TEST split has never been read. Study 2 is reported whatever it shows.
- **The manuscript is rewritten once, after Study 2** (Workstream A), and submitted as a revision
  of the same submission: a clean manuscript, a version with changes highlighted, a point-by-point
  response letter and the editor's declarations. No new submission; the author list does not change.

---

## 1. Locked decisions (2026-12-16)

| Topic | Decision |
|---|---|
| Paper | Edited once, after Study 2. Revision of the same submission. |
| Deadline | Authors draft and send the extension request. |
| Backbones | `Qwen/Qwen2.5-1.5B-Instruct`, `google/gemma-4-E4B-it`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`. All instruction-tuned, thinking off, greedy decoding, bf16, frozen. Text only. |
| Seeds | 3 seeds on every backbone (9 full study runs). A seed fixes adapter-training randomness and data sampling. |
| Tasks | 12 seed tasks (at least two per family) and 12 fresh held-out tasks in three strata (Section 5.1). |
| Combinations | All 132 ordered seed pairs measured as supervision merges, plus about 30 with an already-fused host or a larger repository. FUSE into every seed measured for every held-out task (12 × 12). |
| Utility | Fitted separately for each backbone (ridge and small network, D-029 protocol). Both-role, nested CV. Cross-backbone transfer reported as an extra analysis. |
| Baselines | O-LoRA, InfLoRA and SAPT, in the shared trainer and evaluator, on every backbone. Plus Study 1's policies. |
| Streams | One random arrival order per seed, plus two adversarial orders on seed 1 ("related tasks first", "unrelated tasks first"). Every policy and baseline runs on each. |
| Federated | Small simulation: 4–8 clients, Dirichlet task split, Qwen2.5-1.5B, 3 seeds. |
| Speed-up | H100 settings (bigger batches, gradient checkpointing off, small-model runs sharing a GPU) and vLLM multi-adapter generation for scoring. vLLM must match the Hugging Face path on a validation sample before it is used, and is fixed as a decision before Study 2 reads TEST. |
| Fallback | If the day-one projection exceeds the available GPU time: full FUSE grid on seed 1 of each backbone; top-4 candidates plus every policy's choice on seeds 2–3. Nothing else is cut. |
| Compute services | Open-weight models on our own GPUs only. Managed fine-tuning (Vertex AI Gemini tuning, Bedrock) cannot expose adapter weights, gradients or logits, so it cannot run AMAUN. |

---

## 2. Backbone notes (from the model cards, 2026-12-16)

| | Qwen2.5-1.5B-Instruct | Gemma 4 E4B (it) | Ministral 3 8B (Instruct, BF16) |
|---|---|---|---|
| Licence | Apache 2.0 | Apache 2.0 | Apache 2.0 |
| Size | 1.5B; 28 layers | 4.5B effective, 8B with per-layer embeddings; 42 layers, hidden 2560 | 8.4B language model + 0.4B vision encoder; 34 layers, hidden 4096 |
| transformers class | `Qwen2ForCausalLM` | `Gemma4ForConditionalGeneration` (saved with 5.5.0.dev0) | `Mistral3ForConditionalGeneration` (saved with 5.0.0.dev0) |
| Extra encoders in the checkpoint | none | vision (~150M) and audio (~300M) | vision (Pixtral, ~0.4B) |
| Attention | full | sliding window 512, every 6th layer global; 18 layers reuse KV from earlier layers | full; YaRN position scaling |
| Thinking | none | off unless enabled (`enable_thinking=False`) | none in Instruct |
| Must handle | — | LoRA limited to the text decoder; check that LoRA on the KV-sharing layers' k/v projections trains, otherwise exclude them from LoRA, fusion and features | LoRA limited to the language model; use the BF16 repo, not the FP8 main repo |

Every backbone revision is pinned to a commit before Study 2 starts.

---

## 3. Workstream A: the single rewrite (after Study 2)

Corrections that Study 1's description needs, applied in the one rewrite:

| ID | Correction | Evidence |
|---|---|---|
| A1 | The selected utility model is ridge regression (λ = 100) on 32 features, not an "MLP [32, 32], 100 epochs". Sections III-D and IV; Tables V, XII, XIV. | D-029; `src/amaun/manager/utility_cv.py` |
| A2 | Disclose D-029: revised after the first fit's out-of-fold results, before any TEST row was read. `amaun_v0` is the pre-registered model (1/4). | D-029 |
| A3 | The stream saving: two of the three saved adapters came from cold-start BACKBONE decisions (qa 0.416 vs 0.855; sentiment 0.897 vs 0.953). | `stream_amaun_no_cap.json` |
| A4 | The utility only ever produced CREATE (τu above every utility); add a decision-attribution table. | results report §9 |
| A5 | A lossless fused adapter is 148 MB (rank 2r), so FUSE leaves the same bytes as CREATE; state the cost model. | results report §8 |
| A6 | Algorithm 1 must show BACKBONE decided from SUPPORT probes before training (as in the code). | `study_criteria.py:351` |
| A7 | Compression was never executed in Study 1; the cap turned CREATE into BACKBONE. | D-018, D-030 |
| A8 | Report ELI5 as a failure case: AMAUN CREATE (−0.155, +74 MB); backbone −0.097; oracle REUSE `seed-dialog` −0.017. | results report §8 |
| A9 | The 28 % forgetting under the cap comes from `amaun_v0`, `fixed_rule` and `always_merge`; AMAUN never fused there. | results report §9 |
| A10 | Editor items: scope paragraph (engineering budgets for many LLM specialisations); novelty and 2021–2026 literature; CRediT; data availability (repo and adapters; consider Research Elements); ORCID and institutional e-mails; DOIs in references; generative-AI declaration; reformat to the journal's template; author list as in the RINENG record; confirm no parallel review at IEEE Access. | Editor letter |

Then: Study 2 becomes the main evidence; Study 1 is presented as the pilot that motivated the
method fixes. Claims are written to match Study 2's results.

---

## 4. Workstream B: offline re-analyses of Study 1 (CPU)

Inputs are on disk in `results/local_smoke/l4_full_study/decision_study/`. The same code becomes
Study 2's analysis code.

| ID | Analysis | Answers |
|---|---|---|
| B1 | Decision-attribution table (gate / probe / utility / cap) for Phase 5 and both streams. | R3-1 |
| B2 | Both-role leave-one-task-out CV (duplicate groups held out together); τu and model choice nested inside the outer fold. | R3-2 |
| B3 | Learning curve over 2–5 training tasks. | R1-3 |
| B4 | Sensitivity of decisions to utility weights w and to τu. | R1-3 |
| B5 | Per-task CIs; pooling relative to CREATE; TOST equivalence with δ = 2 %; state the CI's population. | R3-4 |
| B6 | Per-action wall-clock, peak memory and bytes. | R3-7, R3-8 |
| B7 | Counterfactual stream with BACKBONE held to 0.98 × CREATE. | R3 D-8 |
| B8 | Lossless vs SVD storage in bytes; inference latency of fused adapters. | R3-8 |

---

## 5. Workstream C: code changes (before the matching Study 2 phase)

Each change gets a decision-register entry, a spec under `specs/rineng_study2/` and dummy-tier tests.

| ID | Change | Needed by |
|---|---|---|
| C0 | **Multi-backbone support.** A backbone registry keyed by name (the three backbones above), selected per run; LoRA target modules restricted to the language model by a per-backbone pattern; chat template with thinking off; KV-sharing check for Gemma 4; dummy-tier tiny random models of each architecture so the whole pipeline is tested on CPU for all three. | Day 1 (H100 bring-up) |
| C1 | **BACKBONE held to the CREATE tolerance.** REUSE gate (before training) → train temporary adapter → BACKBONE only if its SUPPORT score is ≥ 0.98 × the temporary adapter's → FUSE if U ≥ τu → CREATE. Training cost reported. | Study 2 Phase 5 |
| C2 | **Cost in bytes**, then training time; fused-adapter storage form (lossless vs SVD to rank r) joins the Phase 2 grid with a pre-registered rule. | Study 2 Phase 2 |
| C3 | **Compression and cap-aware decisions** (Eq. 17), with a simple validation-score compression rule as the baseline; host scores logged after every compression event and at the end. | Study 2 streams |
| C4 | **Reuse gate**: probes 16 → 64; tie-break by task-representation similarity, then ID; K = 20 independent SUPPORT draws. | Study 2 Phase 5 |
| C5 | **Utility model**: both-role nested CV; τu and model choice nested; honest naming. | Study 2 Phase 4 |
| C6 | **H100 speed-up**: batch sizes, no gradient checkpointing, shared-GPU runs; vLLM multi-adapter scoring validated against Hugging Face `generate` on a sample (score agreement reported). | Day 2 |
| C7 | **Baselines O-LoRA, InfLoRA, SAPT** in the shared trainer, data, step budget and evaluator. State the inference assumption (AMAUN routes by task identity). | Study 2 streams |
| C8 | **Federated study driver** on the existing `federated/` package: resolve D-011 (Dirichlet task split), clients, rounds, arms (gated aggregation, FedAvg-LoRA, none), communication bytes. | After the core runs start |
| C9 | **New tasks**: data loaders, prompts, metrics and licence checks for every new dataset; preferably datasets the existing row adapters and metrics already handle. | Before Phase 1 |

---

## 6. Workstream D: Study 2

### 6.1 Task pool (registered before any Study 2 TEST row is read)

**Seeds (12):** Study 1's 11 tasks plus at least one more family member, so every family has two
or more members (Study 1 had only 2 related pairs out of 30).

**Held-out (12 fresh tasks, three strata fixed by design):**

| Stratum | Purpose | Candidates (verify HF id, licence, revision) |
|---|---|---|
| Near-domain shift of a seed | fusion should be the cheapest acceptable option | Yelp polarity, Amazon polarity, Rotten Tomatoes (vs sentiment); AdversarialQA, TriviaQA rc (vs qa); Multi-News (vs sum); WNUT-17 (vs ner) |
| Look-alike, different semantics | fusion should hurt the host | TweetEval irony or hate (vs sentiment); SQuAD v2 with unanswerable questions (vs qa); headline generation (vs sum) |
| Unrelated | CREATE expected | GSM8K, AG News (avoid tasks that need code execution) |

Optional VALIDATION screening before registration (disclosed): dedicated adapter and fusion into
the nearest seed on VALIDATION only, to make sure the final set has at least 3 fusion-acceptable
and at least 3 harmful look-alike tasks. Screening measurements never enter the supervision set.

### 6.2 Per backbone and seed (9 runs)

Phases as in Study 1 with C1–C5: preflight → 12 seed adapters → fusion selection on VALIDATION
(including storage form) → ≈ 162 measured merges → utility fit → every option on TEST for every
held-out task (CREATE, BACKBONE, 12 REUSE, 12 FUSE with host checks) → streams → repeatability
audit. Reuse-gate draws (K = 20) and the per-action cost table come from the same runs.

### 6.3 Streams and baselines

About 24 tasks arriving into an empty repository. Orders: one random order per seed, plus the two
adversarial orders on seed 1 (5 orders per backbone). Caps: none, and a tight cap that forces
compression. Policies: AMAUN (revised), Study 1's rules, always_separate, probe_rule, fixed_rule,
the compression baseline, O-LoRA, InfLoRA, SAPT. Reported per order: final bytes, arrival and final
score of every task, forgetting, host scores after each compression event, GPU time per action.

### 6.4 Federated

Qwen2.5-1.5B, 3 seeds; 4–8 clients; Dirichlet task split (α ∈ {0.1, 1.0}); each client runs AMAUN;
arms: compatibility-gated aggregation, FedAvg-LoRA (FedIT-style), no aggregation. Metrics:
per-client quality, forgetting, communication bytes per round, repository bytes per client.

---

## 7. Compute

**Measured first:** on day one, the dummy-tier suite, then `scripts/estimate_decision_study_time.py`
on the H100 for each backbone. Its projection replaces the estimates below.

**Rough estimate (assumes H100 ≈ 5× L4, cost ∝ model size):**

| Share | What |
|---|---|
| ~55–60 % | Generating answers to score options: ≈ 640 scoring passes of 300 examples per run, ≈ 1.7M generations over 9 runs |
| ~20 % | Fusions: ≈ 300 per run |
| ~20 % | Adapter training: 24 per run, 216 in total |
| on top | Baseline streams (each re-scores earlier tasks after every arrival); federated runs |

Total without speed-ups: roughly 400–500 H100-hours, Ministral being more than half of the main
study. With C6: perhaps 150–250 H100-hours. Placement: Qwen runs share GPU 0 (two or three at a
time); Gemma and Ministral run one per GPU; baselines and federated fill the gaps.

---

## 8. Order of work

1. **Today (no GPU):** branch `rineng-study2`; this plan; decision-register entries; C0 on CPU with
   tiny random models of each architecture; start B1–B8 and C9 (task pool, licences).
2. **Day 1:** H100 environment and dummy suite; load the three real backbones; KV-sharing check on
   Gemma 4; time projection per backbone.
3. **Days 2–4:** C6 (vLLM validation), C1–C5; register the full Study 2 design and the task pool.
4. **Then:** Qwen runs (3 seeds) start as soon as C1–C5 pass; Gemma and Ministral follow; C7 and C8
   are built while the core runs train.
5. **After all runs:** reviewer-agent audit; analysis; the single rewrite (Workstream A); response
   letter; editor declarations; co-author review; submission.

---

## 9. To verify on day one

- transformers 5.17 and PEFT 0.21 load and adapt Gemma 4 and Ministral 3 (classes exist; CPU check
  today with tiny random configs).
- vLLM's LoRA support for `gemma4` and `mistral3`, and the maximum LoRA rank it accepts (lossless
  fused adapters have rank 32).
- Whether Gemma 4's KV-sharing layers give k/v projections any gradient.
- Peak memory of fusion + KD at 8B on 80 GB.

---

## 10. Traceability: every reviewer point → work items

| Point | Work items |
|---|---|
| Editor: scope, novelty, 5-year literature, citations | A10 |
| Editor: CRediT, data availability, ORCID, DOIs, AI declaration, author list | A10 |
| R1 Intro, R1-1: novelty vs O-LoRA, InfLoRA, SAPT | C7, §6.3, A10 |
| R1 Methods, R1-3: 30 pairs; sensitivity to weights, sample size, thresholds | B2–B4, C5, §6.2 (≈ 162 pairs per run) |
| R1 Results, R1-2: one backbone, 4 tasks, longer sequences | §1 (three backbones, 1.5B–8.4B), §6.1, §6.3 |
| R1-4: no FUSE; feature ablations identical | §6.1 (fusion strata), full FUSE grid, ablations re-run in Study 2 |
| R1-5, R1 Discussion: federated, overhead, scalability | C8, §6.4; B6 and the Study 2 cost table |
| R3-1 (Intro): gate vs utility vs cap | B1, A4 |
| R3-2: host-role leakage; nested screening and τ | B2, C5 |
| R3-3, R3-9: saturated probes, ties, support draws | C4 |
| R3-4: pooled metrics, CI population, equivalence margin | B5 |
| R3-5, R3-1 (list): beneficial and harmful merges | §6.1, full FUSE grid |
| R3-6 (Results), R3-3 (list): ELI5 | A8 |
| R3-7, R3-7 (list): time and memory per action | B6, A6, cost table |
| R3-8 (list): fused-adapter storage and inference | A5, B8, C2 |
| R3 D-8, R3-5 (list): arrival orders; BACKBONE vs CREATE | B7, C1, §6.3 |
| R3 D-9, R3-6 (list): compression under a cap | A7, A9, C3, §6.3 |
