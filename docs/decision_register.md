# AMAUN — Decision Register

Every research decision that `idea.md` or the master brief leaves open, or where the two
sources **conflict**, is recorded here. Nothing in this register may be resolved by an
implementation agent. Status is one of:

- `OPEN` — needs an explicit human decision. Code must expose all options with **no default**.
- `RESOLVED` — a human picked an option; the choice, the date, and the decider are recorded.
- `PROVISIONAL` — implemented behind a config flag so work can proceed, but the scientific
  choice is still open and **must not appear in a reported result** until resolved.

> Authority order when sources disagree: (1) explicit live user instruction,
> (2) `idea.md`, (3) the master brief, (4) agent inference. Agent inference never wins.

---

## D-001 — Backbone tier and checkpoint pinning

**Status:** `PROVISIONAL`

**Conflict.** The master brief §3 names `Qwen2.5-7B-Instruct` as *the* model for all six
initial adapters. `idea.md` §0.1 defines a two-tier scheme: `local_smoke` → "Qwen 1.5B",
`actual` → "Qwen 7B", with base (non-Instruct) names in the illustrative registry and an
explicit instruction to *pin the exact checkpoint tags once chosen*.

**Alternatives.**

| Option | Description | Trade-off |
|---|---|---|
| **O1 (implemented, provisional)** | Three tiers: `dummy` → locally-constructed tiny random Qwen2 config (no download, for tests); `local_smoke` → `Qwen/Qwen2.5-1.5B-Instruct`; `actual` → `Qwen/Qwen2.5-7B-Instruct` | Satisfies both sources. Adds a third tier beyond `idea.md`, needed because CI/unit tests cannot download 1.5B weights. |
| O2 | Two tiers exactly as `idea.md`, base (non-Instruct) checkpoints | Non-Instruct base is a worse fit: all six tasks are prompt/response formatted, so an instruct-tuned backbone is the honest baseline. |
| O3 | Single tier, 7B-Instruct only | Matches brief §3 literally, but makes local iteration impossible on the 24 GB dev box and violates `idea.md` §14's "smoke first" gate. |

**Recommendation:** O1. The `dummy` tier is a *test fixture*, not a research tier: it is
hard-blocked from producing any reportable metric (see `src/amaun/config.py`
`RunMode.is_reportable`).

**Blast radius:** every result table. Reported numbers may only come from `actual`.

**Decision:** _pending user sign-off_.

---

## D-002 — Repository initialisation: parallel bootstrap vs. empty sequential

**Status:** `OPEN` — **blocks the headline experiment's interpretation.**

**Conflict — this is the most consequential one.**

- Master brief §1 requires an **initial adapter repository of exactly six** LoRA adapters,
  each trained **independently** from the same frozen `θ₀` (explicit fan-out diagram,
  explicit prohibition on `Base → A1 → A2 → …`), and only *then* future tasks arriving
  incrementally through REUSE / FUSE / CREATE.
- `idea.md` §3 requires `R_c⁰ = ∅` and streams LoRA-1..6 **through** the merge-or-create
  decision. Under that protocol the repository may never contain six adapters — merging
  is the expected outcome, so the final count is an experimental *observable*, not a given.

These protocols answer different questions and produce different headline tables.

**Note on a false conflict:** "independently trained" is *not* in tension with sequential
arrival. Because the backbone is frozen for the entire lifecycle (`θ_{k+1} = θ_k = θ_0`),
every temporary adapter `A_temp` is trained from `θ₀` by construction. Sequential *arrival*
does not create sequential *training*. The real difference is only whether the six seed
adapters bypass the decision module.

**Alternatives.**

| Option | Protocol | What the headline table then means |
|---|---|---|
| **O1** | `bootstrap_six`: Phase A trains 6 adapters independently from `θ₀`, inserting all six into `R_c` unconditionally. Phase B streams new tasks `T₇…` through REUSE/FUSE/CREATE. | Measures decision quality **against a populated, diverse repository**. Directly matches the brief. Requires ≥2 genuinely new tasks beyond the six to have anything to decide about. |
| O2 | `empty_sequential`: exactly `idea.md` §3. | Measures **repository growth control from scratch**. Adapter-count-vs-task-index is the primary result. But with only 6 maximally-dissimilar tasks, CREATE is the a-priori correct answer every time, so the decision module is barely exercised. |
| O3 | Both, as separate registered experiments (`main_bootstrap`, `main_sequential`). | Costs ~2× compute. Strongest paper: O1 shows decision quality, O2 shows growth control. |

**Recommendation:** O3, with O1 as the primary experiment. O2 alone cannot support the
research question, because the core question asks whether the system can *choose* among
reuse/fuse/create — and a six-task curriculum of maximally distinct task types offers
almost no genuine reuse opportunity.

**Consequence if O1 is chosen:** the curriculum **must be extended past LoRA-6** with tasks
that plausibly overlap existing adapters (e.g. XSum → overlaps Summarization;
a second extractive QA set → overlaps QA; a second dialogue set → overlaps Dialogue).
`idea.md` §0.2 already declares the curriculum extensible for exactly this reason.
Without such tasks, a REUSE or FUSE decision can never be *correct*, and the experiment
cannot falsify H2/H3. **This is a required specification addition, not an optimisation.**

**Implemented as:** `configs/experiments/*.yaml` → `curriculum.repository_init ∈
{bootstrap_six, empty_sequential}`, **no default**.

**Decision:** _pending user sign-off_.

---

## D-003 — Two-way (MERGE / CREATE) vs three-way (REUSE / FUSE / CREATE) decision

**Status:** `OPEN` — **methodology addition beyond `idea.md`.**

**Conflict.** The brief §9 mandates three outcomes. `idea.md` §5.2 defines two:
`Merge(A_temp, A_i*)` if `U_i* ≥ τ_u`, else `CreateNew(A_temp)`. Under `idea.md` a
temporary adapter is *always* trained first, so there is no outcome in which the system
avoids paying training cost by simply reusing an existing adapter.

**Why this matters scientifically.** REUSE is the only outcome that reduces both adapter
count *and* training cost. If it is absent, the framework's efficiency claim rests solely
on merging, and the brief's falsification question 7 ("is REUSE actually reducing adapter
growth?") is unanswerable.

**Alternatives.**

| Option | Mechanism | Cost |
|---|---|---|
| **O1** | Three-way head. A cheap **pre-screen** runs on the support/calibration set *before* any temporary training: if some existing adapter (or fused set) already meets a utility bar, emit REUSE and train nothing. Otherwise train `A_temp` and run the `idea.md` decision, which yields FUSE or CREATE. | Cheapest. Deviates from `idea.md` §5.4 line 1 ("train `A_temp` first, always"). |
| O2 | Keep `idea.md`'s always-train-first order; add REUSE as a third utility-head outcome where `A_temp` is *discarded* and `R_c` is unchanged. | Faithful to `idea.md`; no training-cost saving, only storage saving. Honest but weaker efficiency claim. |
| O3 | Two-way only, as `idea.md`. Report REUSE as out of scope. | Contradicts the brief and the stated research question. |

**Recommendation:** O1 **and** O2 as configurable decision orders
(`manager.decision_order ∈ {prescreen_then_train, train_then_decide}`), reporting both.
O1's training-cost saving is a headline efficiency result; O2 isolates the storage effect
without the confound of differing training budgets. Reporting both also directly answers
falsification question 14 (is the gain from the mechanism or from differing compute?).

**Decision (2026-10-22, user instruction "add a step for reuse before training"):** O1 is
implemented as a stage-1 REUSE gate (`src/amaun/manager/reuse_gate.py`). With
`manager.decision_order: prescreen_then_train` and a fitted gate, REUSE is decided from temp-free
SUPPORT features **before** `A_temp` is trained; if the gate does not fire, the `idea.md` order
runs (train `A_temp` -> utility network -> FUSE | CREATE) with post-training REUSE disabled. O2
(`train_then_decide`) remains selectable, and the L4 decision study reports both orders on the
same measured options (`amaun` vs `amaun_train_first`). Because `prescreen_then_train` is the
default in `configs/utility/default.yaml`, every arm whose bootstrap fits a gate now skips
training when the gate fires; before this change the setting was accepted but ignored.

---

## D-004 — Fusion arity: pairwise vs top-k

**Status:** `PROVISIONAL` (safe generalisation — reduces exactly to `idea.md`)

**Conflict.** Brief §10: `ΔW_l = Σ_k α_{l,k} ΔW_{l,k}` over top-k adapters.
`idea.md` §6.1: strictly pairwise, `ΔW_merge_l = α_l·ΔW_old_l + (1-α_l)·ΔW_temp_l`,
with `α_l = sigmoid(a_l)` and `α_l⁽⁰⁾ = 0.5`.

**Resolution (mathematically exact).** Parameterise `m` contributing deltas per layer with
per-layer logits `a_l ∈ R^m` and `α_l = softmax(a_l)`, initialising all logits to `0` so
every `α_{l,k}⁽⁰⁾ = 1/m`. For `m = 2` this gives `α⁽⁰⁾ = (0.5, 0.5)` and
`softmax([a₁,a₂])₁ = sigmoid(a₁ - a₂)`, i.e. **the `idea.md` pairwise sigmoid form is the
exact `m = 2` case** of the general rule, including its initialisation. Normalisation
(`Σ_k α_{l,k} = 1`) and boundedness (`α ∈ (0,1)`) are preserved for all `m`.

`configs/fusion/*.yaml` → `coefficient.parameterisation ∈ {softmax_k, sigmoid_pair}` with
`sigmoid_pair` available for exact `idea.md` reproduction, plus
`coefficient.granularity ∈ {layerwise, global}` for ablation A8.

**Decision:** provisionally accepted as a strict generalisation. Flag if you disagree.

---

## D-005 — What "validation" selects `τ_u`

**Status:** `OPEN`

`idea.md` §10 says `τ_u` is "selected via validation" without saying which validation.
Selecting `τ_u` on the same task stream that is later reported is selection on test data
(brief development rule 4, `idea.md` §16.6).

**Alternatives.** (a) A disjoint **decision-development task stream** — tasks reserved
purely for tuning the manager, never evaluated. (b) Per-task support/calibration sets only,
with `τ_u` chosen by cross-validation over *historical* task events. (c) Fixed `τ_u` from
the first `k` task events, frozen thereafter.

**Recommendation:** (a) primary, (b) as a cheaper fallback; both must be declared per run.
Implemented as `manager.threshold.selection ∈ {dev_stream, historical_cv, fixed}` with
`no default`. Test splits are hard-blocked from the selection code path.

**Decision:** _pending user sign-off_.

---

## D-006 — Dataset pinning, availability, and licensing

**Status:** `RESOLVED` — 2026-09-22.

**Decided by:** the user, on 2026-09-22, **relayed to the planning agent by the coordinating
orchestrator agent rather than typed directly into this session.** That provenance is recorded
here deliberately: an agent relay is not itself authority. If the attribution is wrong, revert
this entry to `OPEN` *before any `actual` run* — these two rows determine what Adapters 3 and 5
**are**, and the blast radius is every result table.

`idea.md` §0.2 and brief §4 name six datasets loosely. Final pinned table (schemas and commit
shas verified against the live HF API on 2026-09-22):

| Task | HF id | Revision | License | Note |
|---|---|---|---|---|
| Summarization | `abisee/cnn_dailymail` | commit sha; `hf_config: 3.0.0` | Apache-2.0 (scripts), news content under fair-use research terms | `3.0.0` is a **config name, not a git ref** — the repo has only `main`/`script` branches |
| QA | `rajpurkar/squad` | commit sha; `hf_config: plain_text` | CC BY-SA 4.0 | share-alike applies to derivatives |
| Instruction following | **`databricks/databricks-dolly-15k`** (B1) | commit sha | CC BY-SA 3.0 | share-alike reaches derivatives. **One split only** (`train`, 15 011 rows) → TEST must be offset-carved, see D-015 and `specs/local-smoke-data-bootstrap/design.md` §4 |
| Dialogue | `li2017dailydialog/daily_dialog` | `refs/convert/parquet` + its resolved sha | CC BY-NC-SA 4.0 | **non-commercial only**, must be stated in any release. `main` holds only a loading script, which `datasets` ≥ 4 cannot execute; the parquet conversion is the *same* dataset, mechanically converted |
| Long-form generation | **`Pavithree/eli5`** (B2) | commit sha | **none declared on the mirror**; content Reddit-derived | `eli5_category` was rejected: its legacy script-loading format no longer loads. The undeclared license is a **residual publication risk** — a data statement must disclose it |
| Domain-specific | `dreamerdeo/finqa` | commit sha | MIT (per source repo) | re-verified 2026-09-22. No `context` column; see D-015 (b) |

**B1 — resolved to `databricks/databricks-dolly-15k`.** Rejected alternatives were
`Muennighoff/flan` and `SirNeural/flan_v2` (much larger, mixture composition harder to state
precisely). Consequence: Adapter 3 is an *instruction-following* adapter over a 15 k
human-authored set, not a FLAN-mixture adapter; the paper must say so rather than "FLAN-style".
Real schema is `instruction`, `context`, `response`, `category` — **not** the
`instruction`/`input`/`output` originally assumed in `configs/datasets/curriculum.yaml`.
`context` is empty for many rows; an empty value is valid input, not a missing field.

**B2 — resolved to `Pavithree/eli5`.** A community mirror of the original ELI5 with proper
`train`/`validation`/`test` splits (216 147 / 3 020 / 10 000). Real schema is `title`,
`selftext`, `document`, `subreddit`, `url`, `answers{a_id,score,text}` — **not** the
`question`/`answer` originally assumed. Which answer becomes the target is a live sub-decision
(D-015 (c)).

**Remaining consequence:** "pinned" in this repo means *a specific revision*. Five of the six
rows previously carried no revision at all; `specs/local-smoke-data-bootstrap/` pins all six to
a 40-hex commit sha and adds a test that enforces the format, so "pinned but floating on
`main`" cannot recur.

---

## D-015 — Row→example adaptation for multi-field / list-valued upstream schemas

**Status:** `RESOLVED` — 2026-09-22. All three sub-parts decided as recommended:

| Sub-part | Chosen | Config |
|---|---|---|
| (a) `dialog` turn segmentation | **`dialog_last_turn`** | `datasets.tasks.dialog.row_adapter: dialog_last_turn` |
| (b) `domain` context composition | **`finqa_pre_table_post`**, `table_format: markdown` | `datasets.tasks.domain.row_adapter: finqa_pre_table_post` + `row_adapter_options.table_format: markdown` |
| (c) `longform` target selection | **`highest_score`** | `datasets.tasks.longform.row_adapter_options.list_target_pick: highest_score` |

**Decided by:** the user, on 2026-09-22, **relayed by the coordinating orchestrator agent**
rather than typed into the planning session — the same provenance caveat as D-006 applies. If
the attribution is wrong, revert to `OPEN` before any `actual` run: (a) and (b) change what
Adapters 4 and 6 *are*, and (c) changes Adapter 5's targets.

**Consequences to state in the paper.** `dialog` yields one example per dialogue (~11 k train),
not one per turn prefix, so its volume is comparable to the other tasks. `domain`'s context is
FinQA's original `pre_text` + markdown-serialised `table` + `post_text`, which is long against
`max_input_tokens: 768` — truncation rates must be measured, not assumed. `longform`'s target
is the highest-scored ELI5 answer, **not** `answers.text[0]`; any earlier synthetic-data run is
therefore not comparable at the target level.

The **mechanism** stays as designed: the rule is named per task in config with no code default,
and an unset or unknown name still raises `UnresolvedRowAdapterError`. Resolving the decision
selects a value; it does not remove the guard.

The alternatives considered, retained for the record:

Three of the pinned datasets do not expose the fields the task contract needs, so a rule must
map an upstream row to `(prompt fields, target)`. Each rule changes **what the adapter learns**,
so none may be chosen by an agent. Every option is reachable by config
(`datasets.tasks.<id>.row_adapter` + `row_adapter_options`) with **no default**; an unset value
raises `UnresolvedRowAdapterError` and the task is skipped and reported, never guessed.

**(a) `dialog` — DailyDialog turn segmentation.** Upstream row is `dialog: list[str]`
(+ `act`, `emotion`); the task contract wants `history` and `response`.

| Option | Rule | Trade-off |
|---|---|---|
| **`dialog_last_turn`** | `history` = all but the last utterance; `target` = last utterance | One example per dialogue (~11 k train). The **only** reading consistent with the already-configured prompt template ("Continue the conversation naturally… Response:") |
| `dialog_all_prefixes` | one example per prefix of ≥ 1 turn | ~7× more examples, shifts the context-length distribution, and changes the effective training volume relative to every other task |

*Recommendation:* `dialog_last_turn` — lowest risk, matches the existing template, keeps
per-task volumes comparable.

**(b) `domain` — FinQA context composition.** Upstream row has `pre_text`, `post_text`,
`table` (list of rows), `question`, `answer`; the task contract wants `context`.

| Option | Rule | Trade-off |
|---|---|---|
| **`finqa_pre_table_post`** | `context` = `pre_text` + serialised `table` + `post_text`; `table_format ∈ {markdown, pipe_rows}` | Faithful to FinQA's original input. Table serialisation format is itself a choice, and tables inflate input length against `max_input_tokens: 768` |
| `finqa_text_only` | table dropped | Shorter inputs, but many FinQA answers are unanswerable without the table — the task becomes materially easier/incoherent |

*Recommendation:* `finqa_pre_table_post` with `table_format: markdown`.

**(c) `longform` — which ELI5 answer is the target.** `answers` is
`{a_id: [...], score: [...], text: [...]}`. Today's provider silently takes `text[0]`.

| Option | Rule | Trade-off |
|---|---|---|
| `first` | `text[0]` | Status quo; arbitrary, and the ordering is not documented upstream |
| **`highest_score`** | `text[argmax(score)]` | Uses the signal the dataset provides; a higher-quality, better-motivated target |

*Recommendation (chosen):* `highest_score`. Exposed as `row_adapter_options.list_target_pick`,
set explicitly in config so the choice is never hidden in code.

---

## D-016 — Sub-corpus sampling policy under a volume cap

**Status:** `RESOLVED` — 2026-09-22. Chosen: **`shuffled_buffer`**
(`data.sampling: shuffled_buffer`), for every tier including `local_smoke`.

**Decided by:** the user, on 2026-09-22, relayed by the coordinating orchestrator agent — same
provenance caveat as D-006/D-015.

**Two conditions the choice imposes**, both now part of the contract:

1. `data.shuffle_buffer_size` must be set explicitly (still **no default**) and must be
   `≥ max(train_pool, test)` for the task, or the shuffle window is smaller than the sample and
   the shuffle does nothing. It is logged in `config_used.json` and in every snapshot manifest,
   because the buffer size determines how near-random the sample actually is.
2. The shuffle seed is derived deterministically from `data.seed` and must be **identical across
   both loads of the same task**. `skip`-based TEST carving from a single-split corpus (`instr`,
   invariant `I2.6`) is a disjointness guarantee only if the two streams are shuffled into the
   same order; a per-call random seed would silently break it. `assert_disjoint` remains the
   independent check.

The alternatives considered, retained for the record:

`idea.md` §0.2 gives `actual` volumes as ranges and brief §4 forbids blindly processing entire
datasets, so every load is capped. Neither source says **which** rows the cap selects. The
existing provider streams and stops, i.e. it takes the *head* of the file — a systematically
non-random sample (CNN/DailyMail is date-ordered; SQuAD is grouped by article title).

| Option | Mechanism | Trade-off |
|---|---|---|
| `head_of_stream` | stream and stop | Cheapest; status quo. Biased in any corpus with meaningful row order — not defensible for a reported number |
| **`shuffled_buffer`** | `IterableDataset.shuffle(buffer_size)` then take | Near-random at bounded memory; the buffer size is itself a knob and must be logged |
| `full_then_seeded_subsample` | download the corpus, then sample with the run seed | Unbiased, but downloads whole corpora — directly against brief §4 |

*Recommendation (chosen):* `shuffled_buffer`. Implemented as `data.sampling` with **no default**
at base level plus `data.shuffle_buffer_size`, so a run that omits either still fails loudly —
resolving the decision supplies the value, it does not remove the guard.
`head_of_stream` stays implemented and selectable, but is no longer used by any configured arm.

---

## D-007 — Named literature baselines (LoRM, FedALoRA, FedZKD)

**Status:** `OPEN`

The brief §14 names LoRM, FedALoRA, FedZKD and "an appropriate federated continual-learning
baseline". `idea.md` §12.4 instead specifies four *method classes*
(task-specific adapters, fixed fusion, simple averaging, similarity-based selection).

**I have not verified the LoRM / FedALoRA / FedZKD references and will not reconstruct a
method from its name.** Guessing an algorithm and labelling it with a published method's
name would fabricate a baseline — prohibited by brief development rule 1 and `idea.md` §16.1.

**Implemented now:** the four reproducible classes from `idea.md` §12.4, plus sequential
full fine-tuning and separate-LoRA-per-task from brief §14 — all six are fully specified by
the two source documents and are implementable faithfully.

**Not implemented:** LoRM, FedALoRA, FedZKD. Each has a registry entry that raises
`BaselineRequiresCitationError` with the exact information needed (paper, official code,
hyperparameters, budget) to implement it fairly.

**Decision needed:** supply the three references (or drop them from the comparison set).

---

## D-008 — QLoRA is unavailable on the development machine

**Status:** `RESOLVED` (technical fact, not a research choice) — 2026-09-19, agent-verified

`bitsandbytes` 4-bit quantisation requires CUDA. The dev box is Apple Silicon (MPS, 24 GB,
no CUDA). Therefore:

- `actual` tier (7B, QLoRA) **must** run on a CUDA host. The code supports it and the
  config validates it, but it cannot be executed here.
- `local_smoke` (1.5B) runs on MPS in bf16 **without** quantisation.
- `dummy` runs on CPU.

`config.resolve()` raises `QuantizationUnavailableError` rather than silently downgrading
to bf16, because a silent downgrade would change the reported training recipe.

---

## D-009 — "Accuracy" is undefined for generative tasks

**Status:** `PROVISIONAL`

`idea.md` §4.4/§4.5 use `Acc_i`, and §12.3 asks for accuracy/precision/recall/F1. Five of
the six tasks are open-ended generation, where accuracy does not exist.

**Resolution:** each task declares a single `primary_score ∈ [0,1]` (higher is better) in
its dataset config — ROUGE-L for summarization, token-F1 for QA, etc. All
continual-learning metrics (`avg_performance`, `forgetting`, `FWT`, `BWT`) and all utility
targets are computed over `primary_score`, never over "accuracy". The term "accuracy" is
banned from result tables unless the task genuinely has one.

Auxiliary metrics are still logged per task; only the scalar used for *decisions* is
constrained. Per-task `primary_score` choice is in `configs/datasets/*.yaml`.

---

## D-010 — Utility-network supervision is O(n²) and needs a sampling policy

**Status:** `PROVISIONAL`

`idea.md` §9 requires *actually performing* the merge for each historical candidate pair to
observe `y_i`. With `n` adapters and `T` task events this is `O(T·n)` full fusion+KD runs
for the bootstrap, and `O(n²)` for compression supervision — the dominant cost of the whole
project at 7B scale.

**Implemented policy** (all config-driven, all logged):
`utility.supervision.max_pairs_per_event`, `utility.supervision.pair_sampling ∈
{all, random, stratified_by_feature}`, `utility.supervision.proxy_steps` (a truncated
fusion+KD run used as a cheap proxy target), and
`utility.supervision.proxy_validation_frac` (fraction of sampled pairs also run to full
convergence, to measure proxy bias).

**Open question for the user:** is a truncated-proxy target acceptable as the supervision
signal, given that its bias must then be measured and reported? If not, the bootstrap must
be run at full convergence and the budget grows by roughly `proxy_steps⁻¹`.

---

## D-011 — Federated × continual factorisation

**Status:** `OPEN`

`idea.md` §7.3 and brief §13 both forbid assuming `one client = one task`, but neither
specifies the actual partition. The four axes — TASK, CLIENT, ADAPTER, ROUND — must be
pinned per experiment.

**Alternatives:** (a) every client sees the same task sequence, disjoint data shards (IID
across clients, sequential across tasks) — isolates the continual axis;
(b) non-IID: clients see overlapping but different task subsets — the realistic FCL setting,
confounds the two axes; (c) label/domain-skewed Dirichlet partition per task.

**Recommendation:** (a) as the controlled primary experiment, (b) as the realistic
secondary. Implemented as `federated.partition ∈ {iid_shards, disjoint_task_subsets,
dirichlet}` with `federated.dirichlet_alpha`, **no default**.

**Decision:** _pending user sign-off._

---

## D-012 — Statistical protocol

**Status:** `OPEN`

Neither source specifies seed count or a significance test, yet brief falsification
question 12 demands statistical meaningfulness.

**Recommendation:** ≥3 seeds for every reported arm (5 preferred); report mean ± std;
compare arms with a paired bootstrap over per-task scores (paired by task and seed); report
effect size alongside any p-value; never report a single-seed number as a gain.
At 7B with QLoRA this multiplies `actual` compute by the seed count — a real budget
decision, hence `OPEN`.

Implemented as `experiment.seeds: [int]` (list, no default) and
`src/amaun/evaluation/stats.py`.

For Study 2 the recommendation is adopted, with the primary comparison and the run-inclusion rules,
by D-033 (resolved 2026-12-17).

---

## D-013 — Storage form of a fused adapter

**Status:** `PROVISIONAL`

`idea.md` §6.1 explicitly requires documenting whether a fused adapter is stored as a dense
effective update or re-factorised to low rank, but does not choose.

**Implemented:** `fusion.storage ∈ {dense_delta, refactorize_svd, keep_components}`.
`refactorize_svd` records the relative Frobenius reconstruction error per layer in the
fusion log, so the approximation cost is measured rather than assumed. `keep_components`
stores the components plus `α`, which is exact but grows linearly in `m`.

**Recommendation:** `refactorize_svd` at `rank = r` for the reported runs (keeps adapter
size constant, making the storage claim honest), with the error reported.

**l4_full_study (2026-10-23):** run 1 measured the truncation error at 0.36–0.48 mean, 0.58 max
per layer, so this run fuses with `keep_components` (exact, stored bytes recorded as they are)
and logs the error `refactorize_svd` *would* have had. F-0 keeps `refactorize_svd` as the
run-1 reference. The storage claim is therefore measured, not assumed, and is worse than
`refactorize_svd` would suggest.

---

## D-014 — Adapter-count accounting under fusion

**Status:** `OPEN`

If FUSE replaces `A_i*` with `A_merge` (`idea.md` §7.1), adapter count stays flat while the
*merged adapter now serves two tasks*. Reporting "adapter count" alone can therefore make
fusion look free. The honest accounting must report, per task index: adapter count,
**tasks-served-per-adapter**, total stored parameters, and per-task performance — so that a
count reduction bought by performance loss is visible.

**Recommendation:** all four reported jointly; adapter count never reported alone.

---

## D-017 — Installed fused adapters ran at `alpha/r` times their value (finding)

**Status:** `RESOLVED` 2026-10-23 (code defect; fixed, not a methodology choice)

`fuse_to_delta` folds every scaling into `B` and returns `LayerDelta(scaling=1.0)`, so the
fused update is `B·A`. `load_delta_into` copied `A` and `B` into the PEFT LoRA layer without
looking at `delta.scaling`, and PEFT multiplies by its own `lora_alpha / r = 2.0`. Every fused
adapter in run 1 (`results/local_smoke/l4_decision_study/`) was therefore **evaluated, loss-measured
and probed at twice its intended update**: with α ≈ 0.5 / 0.5 the installed update was close to
`ΔW_old + ΔW_new`, not their average. Trained adapters were unaffected (their scaling equals the
layer's). Run 1's fusion numbers must be read with this in mind; the run-1 code path is not
re-run except as F-0, which uses the corrected installer.

**Fix:** `load_delta_into` installs `B · (delta.scaling / layer.scaling)`, so the installed update
is exactly `delta.scaling · B · A`. It also installs factors of any rank (needed by
`keep_components`, D-013), and `reset_lora_parameters` restores the spec rank before training.
Tested in `tests/test_full_study_fusion.py`.

---

## D-018 — Acceptability, oracle, decision quality, and the adapter cap (l4_full_study)

**Status:** `PROVISIONAL` (the definitions are fixed by `docs/l4_next_run_prompt.md` items 5–7;
the cap fallback below is an agent choice the prompt does not make)

- **Acceptable:** new ≥ 0.98 × CREATE and every old task's relative drop ≤ 1 %, on point
  estimates. **Inconclusive:** the paired bootstrap 95 % CI of (option − 0.98 × CREATE) contains 0.
- **Oracle:** cheapest acceptable option — fewest adapters after, then least training seconds, then
  higher new-task score; CREATE if none is acceptable.
- **Per policy:** `decision_correct`, `quality_shortfall = max(0, 0.98·CREATE − chosen)`,
  `cost_excess` (adapters, seconds vs the oracle), `forgetting` (max relative old drop). Run 1's
  `average_performance`, `oracle_option` and `regret_vs_oracle` remain as secondary fields.
- **Cap (`max_adapters`):** at the cap CREATE is infeasible. *Choice made here:* every policy's
  CREATE becomes **BACKBONE** ("no room: serve the task with the frozen backbone"), the same rule
  for every policy so the comparison stays fair. The capped oracle is the cheapest acceptable
  *feasible* option; if none, the feasible option with the highest new-task score among those with
  ≤ 1 % forgetting (BACKBONE always qualifies). *Alternative not taken:* a policy-specific fallback
  (e.g. `amaun` → FUSE with its best-U candidate), which would mix the decision rule with the cap
  rule. Switch by changing `study_criteria.cap_fallback`.

---

## D-019 — Measured labels and the utility network's supervision (l4_full_study)

**Status:** `PROVISIONAL` (prompt items 9, 12–14)

- Labels use the measured task metric on VALIDATION: 150 generations for qa / qa-B / sentiment,
  100 for sum / instr / dialog (`decision_study.label_examples`). `beneficial` =
  fused/standalone ≥ 0.98 and max relative old drop ≤ 1 %. The loss-proxy label is kept as
  `beneficial_loss_proxy` and agreement is reported.
- Head targets: `primary_score` = fused / standalone new-task metric; `forgetting` = max relative
  old drop; `memory` = `communication` = stored MB; `confidence` and `long_term_loss` keep run 1's
  loss-based definitions (measured, not proxied, but not task metrics — the prompt names only the
  first four). Every head is z-scored on the fit split.
- Leave-one-new-task-out CV (6 folds); τ_u from out-of-fold utilities; refit on all pairs.
- Fit only with ≥ 20 pairs and 20–80 % beneficial; otherwise `amaun` and `amaun_train_first` use
  `probe_rule` and the reason is written to `utility_supervision.json`.
- Reuse-gate target: relative measured gap `s(A_cand)/s(A_dedicated) − 1`, tolerance 0.02.

---

## D-020 — The `amaun` decision order, BACKBONE, and the simple policies (l4_full_study)

**Status:** `PROVISIONAL` (prompt items 8, 15–17)

`amaun`: (1) the reuse gate fires → REUSE; else backbone probe score ≥ 0.98 × best candidate's →
BACKBONE; (2) max U ≥ τ_u → FUSE with the best-U candidate; (3) CREATE.
`amaun_train_first` (*interpretation made here*): the same order, where step (1)'s REUSE comes
from the post-training evidence instead of the pre-training gate — U ≥ τ_reuse and the support
pre-screen (candidate support loss ≤ A_temp's) — and step (1)'s BACKBONE check is unchanged.
Probes are 16 SUPPORT examples: teacher-forced loss and greedy-generation primary metric.
`probe_rule`, REUSE-only (best probe score), FUSE-only (best probe loss gain), `always_merge`
(nearest `semantic.d_task_sq`) and `fixed_rule` (run-1 B4) as in the prompt.

---

## D-021 — Tasks added for l4_full_study

**Status:** `PROVISIONAL` (prompt items 19–25; revisions resolved 2026-10-23 from the Hub API,
to be re-verified on the VM)

- `xsum`: EdinburghNLP/xsum @ `7d4d486c2f8ef850b1a11aead99b894ff3dd7da9` (parquet on `main`);
  TEST from upstream `test`. License declared `unknown` on the card (BBC articles; research use).
- `ner`: eriktks/conll2003, `main` holds only a loading script, so pinned to
  `refs/convert/parquet` @ `ce85b39f9dd99f552d0739d456814e95fb6a39b0` (the D-006 FR-2.6
  mechanism), `hf_config: null` (the conversion exposes only `default`; verified on the VM
  2026-10-23: 14 041 train / 3 453 test rows, tag order as `tag_names`). Row adapter `conll_entities`: sentence = tokens joined by spaces; target = one
  `TYPE: span` line per entity in order, `none` when the sentence has none; `-DOCSTART-` rows
  emit nothing. *Metric definition chosen here:* `entity_f1` is exact (type, span) F1 **per
  sentence, averaged over sentences** (an empty prediction for an empty reference scores 1), so
  per-example bootstrap CIs are possible; corpus micro F1 is reported as `entity_f1_micro`.
- `qa-B`, `sentiment-B`: the original's shuffled stream after `train_offset: 9000`, minus every
  content hash in the original's pool; TEST identical to the original's.
- FinQA (`domain`): exact-count split **5 656** / 250 / 250 / 300 (ratios cannot fill
  TRAIN + 250 + 250 from so small a pool). *Revised 2026-10-23 on the VM:* the prompt's 5 700 /
  250 / 250 needs 6 200 rows, but of FinQA's 6 203 usable rows 47 repeat another row exactly
  (6 156 distinct), and exact-count mode keeps one copy of each. TRAIN was cut to every distinct
  row left after VALIDATION and SUPPORT (5 656 = 6 156 − 500); VALIDATION stays 250 (item F13).
  Training: 353 optimiser steps instead of 356.
- ELI5 (`longform`): primary metric rescaled BERTScore-F1 — roberta-large @
  `722cf37b1afa9454edce342e7895e588b6ff1d59`, layer 17, no idf, baseline F = 0.83122575
  (bert_score 0.3.13 `rescale_baseline/en/roberta-large.tsv`). BERTScore was **not** implemented
  before this change (the prompt's "already implemented" was incorrect: `task_metrics.py` listed it
  as unimplemented); `amaun.evaluation.bertscore` re-implements bert_score's greedy matching.
- Per-task `max_new_tokens` = `max_target_tokens` (the global cap is raised to 512).

---

## D-022 — Evidence that run 1's splits are reproduced

**Status:** `RESOLVED` 2026-10-23 (finding + check)

Run 1's `decision_study/data.json` records snapshot keys and split sizes but **no per-row hashes**,
so "row hashes match run 1" cannot be checked literally. Preflight therefore checks the strongest
evidence run 1 recorded: (a) the data config of sum / qa / sentiment equals run 1's
`config_used.json`; (b) every load's snapshot key equals run 1's; (c) split sizes are equal;
(d) each seed adapter's TRAIN token count (prompt + target after truncation, the quantity run 1
logged as `tokens_seen` over exactly one epoch) equals run 1's `initial_adapters.json`. This run
writes per-split row digests (`split_digests`) into its own `data.json`, so later runs can compare
rows exactly.

---

## D-023 — Feasibility rules and determinism (l4_full_study)

**Status:** `PROVISIONAL` (prompt items 11, 26)

R1 (standalone scores once), R2 (a stream CREATE reuses the adapter trained for that task — same
adapter id, hence the same derived seed), R3 (re-evaluate only changed tasks, then all at the end).
Evaluations are cached by (adapter content hash, task, split, example count), so R1 and R3 are
equalities by construction; dummy-tier tests compare them with the naive computation.
`deterministic: true` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and strict deterministic algorithms
before the backbone loads; an op without a deterministic kernel raises in preflight rather than
silently running nondeterministically.

---

## D-024 — Left out of l4_full_study to fit ~30 h (future work)

**Status:** `OPEN` (deferred by `docs/l4_next_run_prompt.md`)

More seeds (the run has one, 1234; no seed-to-seed variance is measured); ablations A3 (fixed α)
and A8 (global α) inside the run (both remain selectable: `parameterisation: free` with
`learning_rate: 0`, `granularity: global`); 300-step fusion; GSM8K; `probe_rule` and the other
baselines in the sequential stream (they are compared in Phase 5).

---

## D-025 — Training-pool rows that repeat a TEST row of the same task

**Status:** `RESOLVED` 2026-10-23 (user decision, after `--prepare-only` failed on the VM)

Some corpora repeat rows across their upstream splits. DailyDialog has 9 dialogues in both its
`train` split (dialog's training pool) and its `validation` split (dialog's TEST), so the
disjointness check (invariant I2.1) stopped `prepare_data`. Decision: for **every** task, a
training-pool row whose content hash (prompt + target) equals one of the same task's TEST rows is
dropped from the pool before the split. TEST is never changed. The split is assigned per row from
its own content, so every other row keeps its split; the TRAIN cap may then take a few different
rows to fill 6 000. The number dropped is recorded per task as
`provenance.excluded_pool_rows_in_test`. sum, qa and sentiment had no such rows in run 1 (it
passed the same check), so their splits are unchanged and D-022's run-1 check still applies.
Alternative considered: replacing DailyDialog; rejected because other corpora (e.g. CoNLL-2003)
can repeat short rows across splits too. Test: `tests/test_pool_test_overlap.py`.

---

## D-026 — Merged-weight, batched evaluation (overrides prompt rule 7)

**Status:** `RESOLVED` 2026-10-23 (user decision, after the first L4 preflight projected 78.4 h)

**Why.** The first launch stopped in Phase 0: projected 78.4 h against the 32 h budget (69 h on
this host's probe costs alone), ~58 h of it greedy generation. Measured on the L4: the backbone
decodes at 35 ms/token, but with the LoRA branch installed at 78 ms/token (the KV cache is in
use; the cost is the adapter's extra matmuls on every adapted module at every token), and the
evaluator generated one example at a time. `docs/l4_next_run_prompt.md` rule 7 ("no speed
optimisations") is overridden for evaluation only.

**Decision.**
1. `evaluation.merged_weights: true` — every generating evaluation of the full study (TEST,
   VALIDATION labels, eligibility, SUPPORT probes, the Phase 7 audit) runs with the adapter merged
   into the base weights, `W + scaling * B @ A` summed in fp32 and stored in bf16, with the LoRA
   branch disabled (`amaun.adapters.lora.MergedWeights`). Base weights are restored by copying
   back a pristine CPU snapshot, never by subtraction, so the backbone is bit-for-bit unchanged
   (the run's fingerprint check proves it). Loss-only paths (features, validation loss, fusion,
   training) keep the LoRA branch.
2. `generation.batch_size: 4` — 4 prompts per `generate` call, left-padded, grouped by prompt
   length, predictions returned in example order. Default 1 elsewhere (run 1's path).

**Evidence** (L4, run-1 seed adapters, VALIDATION, current path vs merged vs merged + batch):

| Task | Path | Time | Score | Outputs identical to current |
|---|---|---|---|---|
| sum (32, ROUGE-L) | current | 130 s | 0.2379 | — |
| | merged | 64 s | 0.2443 | 17/32 |
| | merged + batch 4 | 23 s | 0.2370 | 15/32 |
| | merged + batch 8 | 13 s | 0.2226 | 15/32 |
| qa (64, token F1) | current | 27 s | 0.8645 | — |
| | merged / + batch 4 / + batch 8 | 13 / 7 / 5 s | 0.8645 | 64/64 each |

Short outputs are unchanged; long greedy outputs can diverge after one rounding difference, with
the score moving by about as much as the current path's own rounding sensitivity. Batch 8 moved
the sum score by −0.015 and was not adopted. Every option of the run is evaluated the same way,
so within-run comparisons stay like for like; run 1's stored numbers are not comparable at the
level of individual outputs (F-0 re-runs run 1's setting under this run's evaluation).

**Projection fixes made at the same time** (no measured value changes): generation is timed on
the evaluator's own path (merged, batch 4, expected decode length = the longest target in a
batch); run 1's per-example generation costs are not used, as they belong to the old path;
fusion step cost is `(3 steps − 1 step) / 2`, so first-step set-up is not counted per step; the
`always_separate` stream runs add no generation (every evaluation is cached from phases 1 and 5);
old-task TEST of FUSE options is spread over the seed tasks at their own costs instead of all at
`sum`'s. Phase 3's repeat of Phase 2's pairs is still counted: fusion is not seeded, so its
result (and the cache key) can differ between repetitions.

**Latent bug fixed on the way.** `_set_rank` (resizing LoRA factors for a rank-2r fused delta)
created its new parameters as inference tensors when called from `_validation_loss`, which runs
under `torch.inference_mode`; every later in-place install then failed. Run 1's path never hit it
because evaluation installed each fused delta first, outside inference mode. The resize now
always creates normal tensors.

**Memory fix found at the first passing preflight.** Phase 0 loads the BERTScore encoder after
its memory checks, and the encoder then stayed on the GPU for the whole run: roberta-large in
fp32 (~1.3 GiB) on top of FinQA's 20.4 GiB fusion peak exceeds the 22.5 GB limit. It is now held
on CPU and moved to the GPU only inside each ELI5 scoring call (same computation, same values).
The run was stopped early in Phase 1 and resumed with the fix (`--resume`; config hash unchanged).

Tests: `tests/test_merged_evaluation.py`, `tests/test_bertscore.py`.

---

## D-027 — ELI5 is judged by gain retention (rescaled BERTScore has no meaningful zero)

**Status:** `RESOLVED` 2026-10-24 (user decision; made before Phase 5 read any ELI5 VALIDATION or
TEST row)

**Finding.** Rescaled BERTScore-F1 subtracts roberta-large's baseline (F = 0.831), so ordinary
ELI5 answers score below zero. Measured on the L4 on 16 ELI5 **TRAIN** rows: backbone mean
−0.106 (14/16 negative), `seed-sum` −0.084 (11/16). Every relative rule of the study is a ratio,
and ratios are undefined on a scale without a meaningful zero; on negative scores they flip:
"≥ 0.98 × CREATE" demands beating CREATE, eligibility becomes a sign test, a drop from a
negative score is always 0. Every other task's primary metric has a true zero (ROUGE, F1,
accuracy, exact match) and is unaffected.

**Decision.** Metrics in `study_criteria.INTERVAL_SCALE_METRICS` (`bertscore_f1`) are judged by
**gain retention** over the zero-shot score that the BACKBONE option measures on the same TEST
examples:

- equivalence bar = zero-shot + 0.98 × (CREATE − zero-shot): an option must keep 98 % of CREATE's
  gain; the paired CI uses the per-example bar; quality shortfall is measured from the bar;
- forgetting of ELI5 (Phase 6 stream) = share of the adapter's gain lost (`gain_drop`).

The rule follows from the metric, not from a new config key, so the config hash is unchanged
and the run resumes. Two comparisons have no CREATE score to anchor a gain and are made
**sign-safe** instead (identical for every non-negative score): eligibility divides by
|zero-shot|; the SUPPORT probe comparisons (`probe_rule`, `amaun`'s BACKBONE step) use
`reference − 2 % × |reference|`. Options considered: sign-safe ratios everywhere (still depends on
the scale's zero), raw BERTScore or ROUGE-L as primary (config change → full restart; raw is
compressed, ROUGE-L was non-discriminating in run 1), a fixed metric-unit margin or a
non-inferiority test (a new threshold to choose). Limitation: ELI5's "within 2 %" is 2 % of a
gain, not of a score, so it is stricter than for the other tasks; reported as such.

Tests: `tests/test_study_criteria.py` (D-027 block).

---

## D-028 — Phase 4 crash: utility-CV fold split name (run resumed)

**Status:** `RESOLVED` 2026-10-24 (bug fix; no methodology change)

Phase 3 gave 30 pairs, 33 % beneficial — inside the fit gate, so the network was fitted for the
first time (the dummy tier's supervision is one-class and always fell back). Each leave-one-out
fold fitted its normaliser under the name `utility_train_minus_<task>`, which the normaliser's
leakage guard rejects; the run stopped at the start of Phase 4 (2026-10-23 23:12 UTC) with
Phases 0–3 checkpointed. Each fold now fits under its parent split's name (`utility_train`; the
held-out task is recorded per fold). Checked by `tests/test_utility_cv.py` (reproduces the crash
without the fix), a replay of Phase 4 on the run's real Phase 3 measurements, and a dummy study
with the fit gate forced open (Phases 4–6 with a fitted network). The run resumed with
`--resume`; the gap is recorded in the checkpoint's `resumes`.

---

## D-029 — Revised utility models, decided during the run (first-fit network kept as `amaun_v0`)

**Status:** `RESOLVED` 2026-10-24 (user decision, after Phase 4's first fit and before any Phase 5
decision)

**Why.** Phase 4's first fit (D-019 settings: `[64, 64]`, 200 epochs, batch 32, all 54 features)
memorised its 30 pairs: training MSE 0.03 (z units) against an out-of-fold primary-score MSE of
4.8 (predicting the mean scores 1.0), and out-of-fold it picked the best candidate for 2 of 6
tasks (chance 1 in 5). 22 of the 54 features are constant on the 30 pairs (the continual,
historical and repository-cost families have no history yet). Separately, a **defect**: the
normaliser divides by `std + 1e-8`, so a feature that was constant when fitted becomes ~±1e8 when
it later differs -- certain in the Phase 6 stream (repository size 1-11, fused adapters with
twice the parameters, growing `TasksServed`), where `amaun`'s decisions would be noise.

**Decision.** `full_study.utility_models` adds two smaller models fitted on the features that
vary (`FeatureNormalizer.fit(drop_constant=True)`; inactive features are left out of the input):

- `nn_small`: one hidden layer of 8, batch 4, **at most 20 epochs**; early stopping = the epoch
  with the lowest held-out loss, chosen by an inner leave-one-task-out loop;
- `ridge`: closed-form ridge, the same z-scored heads and utility read-out as the network; lambda
  from {0.1, 1, 10, 100} by the same inner loop.

Both are evaluated by **nested** leave-one-new-task-out CV (an outer fold's held-out task never
reaches its inner loop). The selected model is fixed by a rule written before either was
evaluated (`utility_cv.SELECTION_RULE`): higher out-of-fold decision accuracy; tie -> lower
out-of-fold primary-score MSE; tie -> ridge. It is `amaun` / `amaun_train_first`, drives the
Phase 6 stream, and takes tau_u from its own out-of-fold utilities. The first-fit network is
refitted identically (deterministic, same settings) and kept as policy **`amaun_v0`** in Phase 5,
as the pre-registered reference.

**How the run continues.** The config change alters the config hash, so
`scripts/checkpoint_surgery_d029.py` overrides the resume guard on the record: it refuses while
the study runs and unless every changed key is under `full_study.policies` /
`full_study.utility_models` (nothing phases 0-3 read); backs up the checkpoint; renames phase-4+
outputs with `.pre_d029`; removes phase 4+ completion and Phase 5's per-task decision units; and
keeps every measurement (Phase 5 adapters, measured options, evaluation and loss caches). The
surgery is recorded in the checkpoint's `surgeries`.

**Caveat.** The revised models were chosen after seeing the first fit's out-of-fold results,
hence `amaun_v0` stays in every Phase 5 table. With 30 noisy pairs from 6 tasks, a large gain is
not expected; the comparison with `probe_rule` and `fixed_rule` on TEST is the test.

Tests: `tests/test_utility_revision.py`.

---

## D-030 — Ablations of the finished l4_full_study, against its own measurements

**Status:** `RESOLVED` 2026-10-26 (user decision; recorded before any ablation result was computed)

The ablations declared in `docs/experiment_matrix.md` that the run did not include are run as an
**add-on analysis**: `configs/experiments/l4_full_study_ablations.yaml`,
`scripts/run_ablations.py`, `amaun.continual.ablations`. The frozen run
(`results/local_smoke/l4_full_study`) is only read; outputs go to
`results/local_smoke/l4_full_study_ablations/`. The run's criteria, D-029 selection rule,
evaluation path and chosen fusion config (F-c) are inherited unchanged; nothing is re-selected.

- **A1** (semantic features only), **A6** (no historical), **A7** (no resource), **A12**
  (`token_stats` task representation: `d_task_sq`, `d_task_l2`, `cos_task` recomputed from the
  SUPPORT rows of the new task and of the candidate's task) are **replayed offline**: the utility
  model is refitted by the D-029 protocol on the run's 30 Phase 3 pairs with the variant's
  features, and `amaun` / `amaun_train_first` re-decide each Phase 5 task from the logged gate
  verdict, SUPPORT probes, prescreen and candidate features, then are scored on the measured TEST
  options. Expected beforehand: A6 equals the run (its 8 historical features were constant, so the
  D-029 models already dropped them).
- **A3** (alpha fixed at its initial 1.0; the fused LoRA still trains) and **A8** (one global alpha
  per component) are F-c variants measured on the six Phase 2 pairs on VALIDATION, beside the run's
  F-c and F-e rows.
- Any FUSE option a variant executes that the run did not measure is measured on TEST with the
  frozen F-c config, then included.

**Gates.** Two identity checks run first and stop everything on failure: replaying with the run's
frozen models must reproduce its logged utilities (to 1e-6) and decisions; re-scoring its logged
decisions with the shared scoring code (`amaun.continual.study_scoring`, factored out of the study
unchanged) must reproduce its stored tables exactly. Both pass on the run's data (utility
difference at most 1.2e-7; zero differences in the tables).

**Not covered.** The Phase 6 stream (its decisions depend on live features of a changing
repository), A5 (the study has no compression mechanism to switch off), more seeds. Results are
reported in `docs/l4_full_study_ablations.md`, separately from the run's verdicts.

---

## D-031 — Study 2: scope of the revision study for Results in Engineering

**Status:** `RESOLVED` 2026-12-17 — its condition is met: the full Study 2 design, including the task
pool and the scoring path, was registered as D-032 before Study 2 read any TEST row (recorded
2026-12-16 as `PROVISIONAL`, from user decisions made before any Study 2 code, run or measurement).
Seeds, orders, baselines and federated seeds amended by D-034 (2026-12-17).

**Why.** The reviews of RINENG-D-26-27171 (R1, R3) object that the learned utility never ranked a
fusion above τu, that the evaluation has one backbone and four eligible tasks, and that
multi-client federated results are missing. Study 1 (`l4_full_study`) is kept; a new, pre-registered
**Study 2** on 2 × H100 provides the evidence. The manuscript is rewritten once, after Study 2.
Plan: `docs/rineng_revision_plan.md`.

**Decided.**

- **Backbones:** `Qwen/Qwen2.5-1.5B-Instruct`, `google/gemma-4-E4B-it`,
  `mistralai/Ministral-3-8B-Instruct-2512-BF16`; instruction-tuned, thinking off, greedy, bf16,
  frozen, text only; revisions pinned before Study 2 starts.
- **Seeds:** 3 per backbone (9 full study runs).
- **Tasks:** 12 seed tasks (≥ 2 per family) and 12 held-out tasks never read on TEST, in three
  strata (near-domain shift, look-alike with different semantics, unrelated).
- **Combinations:** all ordered seed pairs measured as supervision merges, plus pairs with an
  already-fused host; FUSE into every seed measured for every held-out task.
- **Baselines:** O-LoRA, InfLoRA, SAPT in the shared trainer and evaluator, plus Study 1's policies.
- **Streams:** one random arrival order per seed, plus "related first" and "unrelated first" on
  seed 1; every policy and baseline on each.
- **Federated:** 4–8 simulated clients, Dirichlet task split, Qwen2.5-1.5B, 3 seeds (resolves the
  scope of D-011; the partition parameters are registered with the design).
- **Speed-up:** H100 settings and vLLM multi-adapter scoring, accepted only after matching the
  Hugging Face `generate` path on a validation sample; one scoring path for every policy.
- **Fallback, fixed now:** if the measured projection exceeds the available GPU time, the full FUSE
  grid runs on seed 1 of each backbone and the top-4 candidates plus every policy's choice on seeds
  2–3; nothing else is cut.
- **Method changes** to be specified and registered before the matching phase: BACKBONE held to the
  CREATE tolerance; cost in bytes; compression and cap-aware decisions; larger reuse probes with a
  defined tie-break; both-role nested utility CV.

**Not decided here.** The exact task pool and dataset revisions, the partition parameters, the
scoring path's validation threshold, and the specs of each method change; each gets its own entry
before use.

---

## D-032 — Study 2 design as implemented (registered)

**Status:** `RESOLVED` 2026-12-17 — reviewed by the authors and registered before any Study 2 run
or TEST read (written with the code 2026-12-16 as `PROVISIONAL`). Stream policies, adversarial orders, baselines
per order and the gate draws amended by D-034. What remains for the run host
applies this entry without changing it: the vLLM validation of Gemma 4 and Ministral 3 under the
noise-referenced rule, GPU peak memory, and the day-one projection with the D-031 fallback. Config:
`configs/experiments/study2.yaml`. Specs: `specs/rineng_study2/`, `specs/rineng_study2_backbones/`.

**Task pool (C9).** Seeds (12): sum, xsum, qa, qa-B, domain, sentiment, sentiment-B, instr,
longform, dialog, ner, topic (AG News). Held-out (12), strata fixed by design: near-domain shift —
yelp, rotten, adv_qa, billsum, fewnerd; look-alike with different semantics — irony, hate, squad_v2,
dbpedia; unrelated — gsm8k, nli, boolq. Every revision is a `main` commit resolved 2026-12-16
(`scripts/verify_tasks.py`); all parquet, none gated. Multi-News and WNUT-17 were dropped (no
usable parquet; the viewer returns 501) in favour of BillSum (CC0) and Few-NERD coarse types.
Small upstream splits use exact counts (irony 2 062/400/400, GSM8K 5 973/750/750). TEST from
upstream validation where test labels are missing or empty (adv_qa, squad_v2, boolq). New: row
adapter options `empty_list_target` (squad_v2 → "unanswerable"), `skip_labels` (SNLI −1),
`scheme: io` (Few-NERD); metric `numeric_match` (GSM8K final number); task types
`text_classification`, `math_reasoning`.

**Criteria (C2).** Primary 0.98 / 1 % unchanged. Cost ranked by stored bytes, then training time.
Phase 2 eligibility requires a byte-saving fused adapter (`refactorize_svd` to rank r); the lossless
configs are still measured and reported. Secondary margins 0.95 / 2 % and 0.99 / 0.5 %. Phase 5 cap
= 12 (the seeds).

**Decision order (C1).** `amaun_v2`: gate before training → temporary adapter → BACKBONE only if the
backbone's SUPPORT score reaches 0.98 × the temporary adapter's (sign-safe bar) → FUSE if U ≥ τu →
CREATE. Training before a BACKBONE/REUSE decision is charged to the policy, and such a decision is
correct only if its cost including that training does not exceed the oracle's.

**Cap-aware choice (C3).** At the cap `amaun_v2` takes the smallest predicted worst-task degradation
among BACKBONE (`1 − probe(backbone)/probe(temp)`), FUSE into the best host (`max(1 − r̂, f̂)`) and
COMPRESS the best stored ordered pair (Eq. 17, same measure) then CREATE; ties → BACKBONE, then FUSE.
Baseline rule `compress_val`: measure on VALIDATION the top-3 FUSE hosts (probe-loss gain), the 3 most
similar stored pairs (task-embedding distance) and BACKBONE; take the highest minimum relative score
over affected tasks. Compression fuses j into i with j's first task as the CE task and KD on i.

**Reuse gate (C4).** 64 SUPPORT probes; equal predicted gaps broken by smaller d_task_sq, then id;
K = 20 draws of 64 rows from a fixed pool of the first 256 SUPPORT rows.

**Utility CV (C5).** Both-role holdout with duplicate groups; model family, λ / epochs and τu chosen
inside each outer fold for the reported thresholded accuracy; the final model is fitted on all pairs
by the D-029 rule. 30 fused-host supervision pairs per run, triples drawn with seed
`seed · 7919 + 31`.

**Streams.** 24 tasks; orders: one random per seed, `related_first` and `unrelated_first` on seed
1234 (blocks of mutually related tasks in config order); caps none and 8; policies amaun_v2, amaun,
always_separate, probe_rule, fixed_rule, compress_val (cap only).

**Baselines (C7).** Same data, steps, optimiser, schedule, rank and evaluator as AMAUN adapters.
O-LoRA λ_orth 0.5, no L2; InfLoRA 512 sampled input tokens per module from 8 TRAIN batches, GPM
energy 0.95, basis ≤ 90 % of d_in, only B trained; SAPT key dim 64, router lr 1e-3, 8 pseudo-inputs
per task generated by the frozen backbone from the task's own instruction (top-p 0.95, 64 tokens),
50 reflection steps aligning router weights by KL. Inference without task identity (stated).

**Federated (C8).** Qwen2.5-1.5B only; 4 and 8 clients; Dirichlet α 0.1 and 1.0 over each task's TRAIN
rows; 13 tasks; a client works on a task with ≥ 300 rows; rounds every 2 arrival steps; arms gated
(`svd_refactor_fedavg`, rank r), FedAvg-LoRA (A and B averaged separately, as FedIT — an external
baseline, not an AMAUN option, so idea.md S16.3 is not breached), none. SUPPORT and VALIDATION are
shared development sets; fusion's CE term reads the client's rows only.

**H100 settings and scoring (C6).** Batch 16 × 1 (same effective batch as Study 1), no gradient
checkpointing, generation batch 8 on the HF path. vLLM 0.35.0 in its own environment; adopted per
backbone only if `scripts/validate_vllm_scoring.py` passes. The rule first written here (|score
difference| ≤ 0.01 and ≥ 95 % identical predictions on 100 VALIDATION examples per (task, adapter))
was replaced on 2026-12-16 by the noise-referenced rule below, before any Study 2 run, and amended on
2026-12-18 (identical text reported, not judged; below).

**Decoding on both paths (C6, added 2026-12-16).** Generation stops on the tokenizer's EOS followed by
every EOS id in the checkpoint's `generation_config` (`amaun.models.generation.stop_token_ids`). Gemma 4
E4B's tokenizer EOS is 1 but its generation_config ends turns on `[1, 106, 50]`: stopping on 1 alone
would let the untrained backbone run past its answer to the token cap and depress every BACKBONE
score. Qwen2.5 gains 151643 next to 151645; Ministral 3 and the dummy backbones are unchanged (one id).
Training targets end with the token the chat template closes a turn with (see "Real backbones"
below). The vLLM server runs with
`--generation-config vllm` and each request sends every field the HF path sets (greedy, top-p 1,
top-k off, `repetition_penalty` from the config): Qwen2.5's checkpoint default 1.1 would otherwise
apply on the vLLM path only. Each adapter checked must also change some HF prediction from the
backbone's on at least one task (otherwise an ignored adapter would agree trivially; checked per
adapter, since a small adapter may flip no label of a 4-token task); before training, two seeded
random adapters (ranks r and 2r, ‖ΔW‖ = 0.02 ‖W‖ per layer) stand in.

**The HF path's own noise floor (C6, measured 2026-12-16; rule adopted the same day).** Qwen2.5-1.5B
failed the first thresholds (sum 35–42 % identical, gsm8k 38–48 %, gsm8k score diff up to 0.04 at n = 100). To
see whether that is vLLM or bf16 greedy decoding itself, the backbone was scored on the same
VALIDATION examples by HF at batch 8 (the registered path), HF at batch 1 and vLLM (gsm8k n = 300,
the others n = 100):

| Task | HF b8 vs vLLM: identical / score diff | HF b8 vs HF b1: identical / score diff |
|---|---|---|
| sentiment | 0.98 / 0.000 | 0.99 / 0.000 |
| qa | 0.97 / −0.000 | 0.95 / +0.007 |
| sum | 0.40 / +0.001 | 0.39 / +0.002 |
| gsm8k | 0.42 / +0.020 (14 flips, 10:4, sign test p = 0.18) | 0.41 / +0.023 (19 flips, 13:6, p = 0.17) |

HF disagrees with itself across batch sizes as much as it disagrees with vLLM: once one token flips,
a long greedy output differs from there on. No engine change can meet ≥ 95 % identical on long
outputs, and HF itself misses |diff| ≤ 0.01 on gsm8k. The registered thresholds are therefore
mis-calibrated; vLLM shows no systematic direction. Neither engine is run-to-run exact either (HF b8:
the last partial batch pads differently; vLLM: batch composition varies with concurrent requests).
**Adopted by the authors (2026-12-16; set after seeing the Qwen VALIDATION data above, before any
Study 2 run or TEST read; `evaluation.vllm.validation`):** a row passes when vLLM is no further from HF b8 than HF b1 is, measured
per task on the backbone with the same examples: identical(vLLM, HF b8) ≥ identical(HF b1, HF b8) −
0.05; |score(vLLM) − score(HF b8)| ≤ |score(HF b1) − score(HF b8)| + 0.01; and, for 0/1 metrics, an
exact two-sided sign test on the vLLM/HF b8 discordant pairs gives p ≥ 0.05. gsm8k is checked at
n = 300 for every adapter (at n = 100 one example is 0.01). Multiple seeds absorb the random part
of the disagreement (it is inside the seed-to-seed spread the paired tests use) but not a systematic
one, which would repeat in every seed; the rule is there for the systematic part (the repetition
penalty and stop-token faults fixed above were of that kind). Absolute Qwen scores are not compared
with Study 1's (HF-scored) at finer than the noise floor. Qwen2.5-1.5B passed 12/12 under this rule on
the test VM (2026-12-17; backbone + synthetic r16/r32 on sentiment, qa, sum, gsm8k): gsm8k gaps 0.020,
0.013, 0.007 against a floor of 0.023 + 0.01, flips 10:4, 11:15, 9:11 (no common direction); the
closest row is sum r16 (35 % identical against a floor of 34 %). The backbone rows reuse the passes of
the noise-floor measurement.

**Amended by the authors (2026-12-18; after the Gemma 4 E4B and Ministral 3 8B validations, before any
Study 2 run or TEST read): identical predictions are reported, not judged.** On the test VM's H100
(real checkpoints, the same tasks, adapters and example counts as Qwen's) Gemma failed 4 of 12 rows
and Ministral 6 of 12, each on the identical-text criterion alone; every row met the score criterion,
the sign test and the adapter check. Greedy decoding repeats exactly on one engine at one batch size,
but bf16 summation order differs between engines and batch sizes, so a near-tied token flips and a
long output differs from there on: HF batch 1 against batch 8 gives the same summary for only 52 %
(Gemma) and 50 % (Ministral) of the articles, and vLLM's 31–38 % comes with scores at most 0.003 from
HF's. Text identity measures that arithmetic order, not whether the two paths score alike, which is
what the study reports; the score criterion and the sign test carry the rule's purpose (catching a
systematic departure, as the repetition-penalty and stop-token faults were). A row now passes when
|score(vLLM) − score(HF b8)| ≤ |score(HF b1) − score(HF b8)| + 0.01 and, for 0/1 metrics, the exact
sign test gives p ≥ 0.05; each adapter must still change some HF prediction on some task. Under it
Qwen2.5-1.5B passes 12/12 (it passed the stricter rule), Gemma 12/12 and Ministral 12/12 (re-judged
by `validate_vllm_scoring.py --resume` from the kept passes, nothing regenerated). Two gsm8k rows sit
exactly on the score limit at n = 300 (Gemma r32: 4/300 against 1/300 + 0.01; Ministral r16: 6/300
against 3/300 + 0.01), with no direction (sign test p = 0.34 and 0.24). Sentiment scores 0.0 on every
row of both: untrained outputs are not the bare label ("Sentiment: **Positive", "The sentiment of
this"), so the score check says nothing there, and the texts are 99–100 % identical. vLLM is
adopted for all three backbones (`evaluation.backend: vllm`, 2026-12-18; dummy runs stay on HF):
`scripts/launch_study2.py` gives each run its own server (the run's backbone from its pinned
snapshot, on the run's GPU, share 0.35) and the run refuses a server that serves another checkpoint.

**One engine per comparison: the stream's TEST scores stay on HF (C6, adopted 2026-12-16).** An
engine offset cancels between arms only if every arm is scored by the same engine. SAPT mixes its
blocks per input through the router, which a vLLM server (one static adapter per request) cannot
serve, so SAPT is scored on HF. Every TEST score of Phase 6 -- each policy's arrival, re-evaluation
and final scores, the zero-shot score behind interval-scale forgetting, and O-LoRA's and InfLoRA's
-- is therefore scored on HF too (`evaluation.stream_test_backend: hf`); phases 1-5 and every
VALIDATION/SUPPORT score (all decisions, the gate, the utility targets) use vLLM once validated. The
engine is part of each measurement's cache key, so a phase-5 vLLM score is never reused in Phase 6,
and each stream file records `test_scoring`. Federated arms are compared only with each other and
keep the default engine. Cost: Study 1's stream was cheap (0.31 h) because its scores were cached
from phases 1 and 5; on HF they are measured again. On the test VM's shared H100 one HF pass over the
24 stream tasks' TEST sets takes about 35 min for Qwen2.5-1.5B (vLLM about 4 min), and an order needs
about 9 such passes (each task's own adapter and the backbone, O-LoRA's and InfLoRA's arrival and
final scores, the fused and compressed adapters) -- about 5 h per order, against about 0.5 h on vLLM,
so about 24 h more per backbone over its five orders, more on the larger backbones. The day-one
projection already prices every stream TEST score at the HF path's cost, so the D-031 fallback test
is unchanged.

**Stream scoring batch (C6, chosen 2026-12-17).** Every Phase 6 TEST score, SAPT's included, is
generated on HF at batch 32 (`evaluation.stream_test_batch_size`); batch 8 stays the registered HF
path everywhere else, so the Qwen vLLM validation stands. Measured on Qwen2.5-1.5B, backbone, the C6
VALIDATION examples (gsm8k n = 300, others n = 100), against batch 8 under the noise-referenced rule:

| Batch | gsm8k identical / diff / flips (p) | sum identical | speed-up vs batch 8 |
|---|---|---|---|
| 16 | 0.48 / 0.020 / 10:4 (0.18) | 0.49 | 1.4-2.2x |
| 32 | 0.47 / 0.017 / 12:7 (0.36) | 0.46 | 2.0-3.3x |
| 64 | 0.47 / 0.030 / 14:5 (0.06) | 0.40 | 2.6-4.4x |

All pass on every task; batch 8 re-run against itself matched only 0.43 of gsm8k and 0.34 of sum
predictions, so these differences are the HF path's own noise. Batch 64 adds 1.0-1.3x over batch 32,
sits at the sign test's edge on gsm8k and needs the largest KV cache on the 8B backbone; batch 32 is
the choice. Generation memory stayed below the evaluator's teacher-forced loss pass (batch 16) at
every batch size. The engine and batch are part of each measurement's cache key, and each stream file
records `test_scoring` ("hf (batch 32)").

**Real backbones (T-11, checked 2026-12-17 on the test VM, CPU).** Pinned: Gemma 4 E4B
`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (16.0 GB), Ministral 3 8B BF16
`fb3313d27dd71163eb24636a1845883489b542f2` (17.9 GB; the repo's second copy of the weights in the
mistral-inference layout, `consolidated.safetensors`, is not fetched -- neither transformers nor vLLM's
HF-format load reads it), Qwen2.5-1.5B unchanged; offline loads verified. `scripts/check_backbone.py`:
Gemma has 42 decoder layers, 18 of them KV-shared without k/v projections, so 258 adapted modules as
designed; Ministral 34 layers, 238; no tower module adapted on either; every LoRA B receives a
gradient; the backbone stays frozen and its fingerprint unchanged; both stop on their own (Gemma on
`<turn|>`, Ministral on `</s>`). GPU peak memory is measured on the H100. Three settings follow
(adopted by the authors, 2026-12-17):
1. Ministral 3 gets a fixed system message, "You are a helpful assistant." Without one its template
   inserts Mistral's default system prompt (about 530 tokens, stating today's date): prompts would
   change from day to day and lose half the 1,024-token budget. With it the check prompt is 37 tokens
   instead of 571, and no date. Qwen keeps its built-in default (as in Study 1); Gemma has none. A
   rendered prompt that contains today's date is now an error.
2. Training targets end with the token the chat template closes an assistant turn with: the
   tokenizer's EOS for Qwen (`<|im_end|>`) and Ministral (`</s>`), unchanged; for Gemma 4 `<turn|>`
   (106) instead of its EOS `<eos>`, which after an answer costs the backbone 22 nats against about 0
   for `<turn|>` and would inflate every Gemma loss and loss-based feature. The loader checks that the
   ending is in the stop set.
3. Ministral's tokenizer loads with `fix_mistral_regex=True`: transformers warns that the repo's
   pre-tokenizer regex otherwise tokenizes incorrectly.

**Per-run time cap (authors, 2026-12-17).** `decision_study.time_budget_hours` 96 → 240. It is a
safety cap, not a design choice: preflight refuses a run projected above it, and a phase that would
start after it is skipped and recorded, which would cut work without a decision. The rough
projection puts seed 1234 (three stream orders) at about 110 H100-hours for Gemma 4 E4B and 215 for
Ministral 3 8B, above 96. The registered fallback (D-031) is unchanged: it is tied to the total GPU
time available, not to this cap.

---

## D-033 — Study 2 reporting protocol: combining the nine runs (resolves D-012 for Study 2)

**Status:** `RESOLVED` 2026-12-17 — approved by the authors before any Study 2 run (registered the
same day as `PROPOSED`). Fixed before Study 2 reads a TEST row; any later change is a new entry.

**Why.** D-012 (seeds and significance) was left open; D-031 fixed 3 seeds × 3 backbones but not how
the runs are combined or which comparison carries the claim. Fixing both now, before any result,
keeps the analysis from being chosen after the numbers are seen.
Code: `src/amaun/analysis/study2_report.py`, `scripts/report_study2.py` (FR-SR.1–9).

**Rules.**

1. **Unit of replication: the run** (backbone, seed). Every number comes from the run's own files;
   nothing is re-scored.
2. **Which runs count.** A run enters the tables only if it is `actual`, has no failures and no
   skipped phase, and its design (config without backbone and seed) matches the other runs'.
   Excluded and missing runs are listed with the reason; nothing is silently dropped or replaced.
3. **Per backbone first.** Run-level numbers are mean ± sample SD over the seeds, with n. A cell
   from one run (the `related_first` and `unrelated_first` orders, seed 1234 only) is one value,
   labelled, and never compared. The pooled row over the three backbones is secondary.
4. **Paired comparisons (D-012's recommendation, adopted).** Pairs are (task, seed) within a
   backbone; paired bootstrap of the mean difference (10 000 resamples, percentile 95 % CI,
   two-sided p), Cohen's d on the differences; refused below 3 seeds. Phase 5 quality per pair is
   (TEST score of the executed option − the reference's) / |CREATE's TEST score|, so 0.01 is 1 % of
   CREATE on every metric (the task-level form of B5).
5. **Primary comparison, one per backbone:** `amaun_v2` vs `always_separate` (a new adapter for
   every task), no cap, on the eligible held-out tasks: quality by TOST with δ = 0.02 (equivalent
   when the 90 % CI lies inside ±0.02) and stored bytes (paired difference). Each backbone is its own
   claim; no claim is made from the pooled row alone.
6. **Secondary, labelled and unadjusted:** `amaun_v2` vs each other Phase 5 policy, and at the cap;
   the secondary margins (0.95 / 2 %, 0.99 / 0.5 %); streams on the random order (`amaun_v2` vs each
   policy and baseline at the same cap, per (task, seed) final score; final bytes, forgetting);
   federated (`gated` vs `fedavg_lora` and vs `none`, per (client·task, seed) final score within
   each (clients, α) setting; communication bytes); the FUSE grid by stratum (share of measured FUSE
   options acceptable and harmful).
7. **Fallback disclosure.** A seed that ran under the registered FUSE fallback is flagged, and FUSE
   shares are computed on measured options only.

Rule 4's seed threshold is amended by D-034 (backbones registered with one seed). Rules 4-6 are
amended by D-037 (interval-scale quality scale, backbone-balanced pooled row, task-clustered federated bootstrap).

---

## D-034 — Study 2 reduced to what the review asks for (amends D-031, D-032, D-033)

**Status:** `RESOLVED` 2026-12-17 — decided by the authors before any Study 2 run or TEST read.

**Why.** The registered design projected to about 736 dedicated-H100 hours (about 15 days on two
H100s). Mapped point by point against the reviews of RINENG-D-26-27171, several parts answer no
review point: repeated seeds (D-012 and D-031 chose them; no reviewer asked), adversarial orders
on every backbone, the baselines on the adversarial orders, two Study 1 rules in the streams, and
twice the gate draws a frequency needs. Cutting those keeps every review point.

**Decided.**

| Cut | Was | Now | Review point it still answers |
|---|---|---|---|
| Seeds | 3 per backbone | Qwen2.5-1.5B 1234, 2345, 3456; Gemma 4 E4B and Ministral 3 8B 1234 only | None asked for seeds; three where they are cheap measure seed-to-seed spread |
| Adversarial orders | `related_first`, `unrelated_first` on seed 1234 of every backbone | Qwen2.5-1.5B seed 1234 only | R3-8 "several arrival orders": Qwen has five (three random, two adversarial) |
| Continual-LoRA baselines | every order | the random order of every run, not the adversarial orders | R1-1 / R1 list 1: O-LoRA, InfLoRA, SAPT compared on every backbone |
| Stream policies | `amaun_v2`, `amaun`, `always_separate`, `probe_rule`, `fixed_rule`, `compress_val` | without `probe_rule` and `fixed_rule` (both stay in Phase 5, where they cost nothing) | R3-8 (`amaun` vs `amaun_v2`), R3-9 / R3 list 6 (`compress_val`) |
| Reuse-gate draws | K = 20 | K = 10 | R3-9 / R3 list 9: how often the choice changes across independent draws |
| Federated | 3 seeds | seed 1234 only; all 12 settings (4 and 8 clients, α 0.1 and 1.0, three arms) | R1-5 (multi-client, non-IID, communication), R1 Discussion (scalability) |

**Kept unchanged, because each answers a point:** three backbones of different architectures and
scales (R1-2); the 24-task streams (R1, longer sequences); 12 held-out tasks in three strata and
the full FUSE grid (R1-4, R3-5); about 162 supervision merges and the sensitivity analyses (R1-3);
both-role nested CV (R3-2); 64 probe examples and the tie-break (R3-9); the cap of 8 with
`compress_val` and scores after each compression event (R3-9); TEST sizes 300 / 150 (R3-4's
equivalence margin needs the interval width); per-action time and memory on dedicated GPUs (R3-7,
"comparable conditions"); the 240 h per-run cap and the fallback (D-031, unchanged).

**Projection.** About 216 dedicated-H100 hours (Qwen 57, Gemma 48, Ministral 94, federated 16),
about 4½ days on two, before gradient checkpointing (about 245 with it, below); from the counted workload priced with Study 1's measured L4 costs, Gemma and
Ministral at 2.7× and 5.3× Qwen (estimated from size, not measured). The day-one projection
replaces it.

**Amendment to D-033 rule 4.** The seed threshold follows the registration: 3 for Qwen2.5-1.5B; for
a backbone registered with one seed the pairs are its held-out tasks within that seed, and every
such result is labelled "no seed variance". A missing seed of a 3-seed backbone still refuses its
comparison. The pooled row (secondary) keeps the 3-seed rule.

**Memory at the registered training settings (measured 2026-12-17, test VM, one forward and
backward of 896 tokens, 768 prompt + 128 answer, scaled to batch 16; loss identical in every
variant).** LoRA keeps the gradients and optimiser states small (18.5M / 34.9M / 44.6M trainable
parameters), but backpropagation to the adapters in every layer stores every layer's activations,
as in full fine-tuning; PEFT also keeps the adapters in fp32 and casts each adapted input to fp32,
and the logits cover the full vocabulary at every prompt position.

| GiB at batch 16 | Qwen2.5-1.5B | Gemma 4 E4B | Ministral 3 8B |
|---|---|---|---|
| Weights | 2.9 | 14.9 | 16.8 |
| Registered (no checkpointing, fp32 adapters, full logits) | 73 | 184 | 176 |
| Logits on answer positions only (same values) | 68 | 170 | 171 |
| bf16 adapters (changes the numerics) | 59 | 157 | 140 |
| Gradient checkpointing (same gradients) | 12 | 40 | 28 |
| Gradient checkpointing + answer-only logits | 8 | 26 | 27 |

The registered settings (D-032: batch 16, no gradient checkpointing) do not fit Gemma or Ministral
on an 80 GB H100, and leave Qwen no room for the vLLM server on the same GPU.

**Memory rule (authors, 2026-12-17): gradient checkpointing on every backbone and every training
loop** (`training.gradient_checkpointing: true`) — the adapters' training, fusion + KD, and the
O-LoRA, InfLoRA and SAPT branch training, which now honour the flag through
`amaun.training.checkpointing` (Study 1's paths unchanged: `DecisionStudy._fusion_checkpointing` is
off, `Study2`'s follows the flag). Batch 16 and every other training setting are unchanged; the
gradients are the same (`tests/test_gradient_checkpointing.py`: plain LoRA, fused branches, SAPT's
routed model with its router, fusion + KD, on the three dummy architectures). Measured directly at
batch 16 on the test VM (2026-12-18, peak reserved): 13.3 / 42.5 / 28.8 GiB on the 768 + 128 rows
(the table's shape), but the longform task's 256 + 512 rows peak at 19.6 / 52.0 / 34.3 GiB, because
its 512 answer positions each carry a full-vocabulary fp32 loss (Gemma's vocabulary is 262k). Beside
the vLLM server (0.35 of the GPU, 27.9 GiB) Gemma was about 1 GiB over an 80 GB H100 on longform.
Checkpointing cannot help there: the output layer (the projection onto the vocabulary) and the loss
come after the last decoder layer, outside every checkpoint. Measured split of Gemma's longform step
(51.0 GiB): weights 14.9, checkpointed decoder layers 8.0, output layer + loss on answer positions
23.6, output layer on prompt positions 4.5 (Qwen 2.9 / 3.9 / 11.1 / 1.3; Ministral 16.8 / 9.1 / 6.5 / 1.1).

**Memory rule, second part (authors, 2026-12-18): the output layer + task loss in chunks of answer
positions** (`training.output_loss_chunk: 1024`, `amaun.training.output_loss`). The model runs as
usual but its output layer is handed one position; the final hidden state is kept, and the output
layer, the model's own logit post-processing (Gemma's soft-capping at 30) and the cross-entropy run
on 1 024 answer positions at a time, each chunk recomputed in the backward pass. Prompt positions
get no logits. The loss is the same mean over the same positions, up to floating-point summation
order; a model whose logits are post-processed in another way (`logit_scale`, `logits_scaling`) is
refused. Every Study 2 training loop uses it: the adapters' training, fusion's task loss (KD runs on
two-row retention batches and is unchanged), O-LoRA, InfLoRA and SAPT (whose router weights are set
from the prompt tokens first, as before), and the preflight's training check. Study 1 is unchanged:
the key is absent from its configs, and `DecisionStudy._output_loss_chunk` is None.
Peak reserved GiB at batch 16 with both parts, test VM H100 (2026-12-18), full logits → chunked:

| Rows (prompt + answer) | Qwen2.5-1.5B | Gemma 4 E4B | Ministral 3 8B |
|---|---|---|---|
| 256 + 512 (longform) | 19.6 → 7.0 | 51.6 → 23.2 | 34.1 → 26.2 |
| 768 + 128 (billsum, sum, domain) | 13.5 → 7.7 | 42.7 → 24.4 | 29.3 → 27.7 |
| 512 + 256 (instr) | 13.7 → 7.0 | 41.7 → 23.2 | 29.0 → 26.2 |
| 512 + 512 (`check_backbone.py`, no task) | 21.0 → 8.2 | 56.5 → 25.4 | 36.0 → 28.8 |

With the vLLM server beside it, the worst case is Gemma at about 25 + 28 GiB of the 79.6 GiB card.
Chunks of 512 used the same memory as 1 024. Losses agree to 6 digits on every row shape and
backbone. Gradients on the real bf16 checkpoints (4 rows, 288 + 512, eval mode, random adapters)
differ from the full-logit path by 0.4 / 2.1 / 0.3 % (Qwen / Gemma / Ministral; cosine ≥ 0.99987),
the same as repeating the full-logit step itself (GPU nondeterminism: 0.2 / 1.4 / 0.4 %) and below
splitting the batch into halves (1.0 / 28.8 / 1.2 %) or changing the dropout seed (7.7 / 109 / 12 %).
Gemma's large batch-split figure is Gemma's, not the change's: it is the same with checkpointing
off; another row's content never changes a row's logits (exactly 0.0), while the batch size changes
the fp32 LoRA matmuls' kernels and Gemma amplifies that rounding (a row's logits alone vs in a batch
of 4 on real text: max 7.0, greedy argmax 99.9 % the same; Qwen max 0.44). Step time was unchanged
within the shared GPU's noise (one Gemma longform timing 34 % slower against its own reference, but
equal to the same-length instr rows), so the projection stays about 245 dedicated-H100 hours
(235–255), to be re-timed on day one.
Tests: `tests/test_output_loss.py` (26: loss and gradients against the full-logit path and the model's
own loss on the three dummy architectures, chunk 1, 3 and 1 024; Gemma's soft-capping; unsupported
scaling refused; the output layer sees only answer positions, one chunk at a time; fused branches;
SAPT with its router; one fusion step; fusion + KD end to end; the adapter trainer end to end; Study 1
off). `scripts/check_backbone.py` checks the match on each real checkpoint (exit 1 if not) and
measures the training shape with both parts.

Cost of the first part: +20–40 % per training step (single-step timings on the shared GPU), about
245 dedicated-H100 hours in all instead of 216 (235–255). Not adopted: micro-batching (the loss would
average per micro-batch rather than over the batch), bf16 adapters (changes the training numerics), a
larger batch (training length is set in epochs, so a larger batch halves the updates without halving
the compute), and lowering Gemma's vLLM share to 0.30 (it would have left about 3 GiB spare).

**Code.** `study2.seeds_by_backbone` and `study2.federated.seeds` (a run not registered refuses to
start); per-order `backbones` and `baselines` keys; `scripts/launch_study2.py` plans the registered
runs only (5 studies and 1 federated phase); `scripts/report_study2.py` builds its grid from the
registration and applies the threshold above; `amaun.training.checkpointing` and
`amaun.training.output_loss` (`training.output_loss_chunk`) carry the memory rule. Tests:
`tests/test_study2_registration.py`, `tests/test_study2_report.py`, `tests/test_launch_study2.py`,
`tests/test_gradient_checkpointing.py`, `tests/test_output_loss.py`.

---

## D-035 — Code review fixes before launch (code_review.md)

**Status:** `RESOLVED` 2026-12-18 — the authors approved fixing sections 1 and 2 of `code_review.md`
(an external review of commit `2f435d6`, saved untracked in the repository root) and its 3A caching
items, and left three things open (below). Every claim was checked against the code first; this
entry records what was found and changed. No Study 2 run or TEST read had happened.

**Would have broken the run.**
- **#3 Gradient probe memory.** `probe_gradients` (feature extraction, every candidate from Phase 3
  on) ran a batch-8 backward with no checkpointing and full logits: about 99 GiB on Gemma 4 and
  97 GiB on Ministral 3, past an 80 GB H100 before the vLLM server. It now takes D-034's memory rule
  (Study 2 only: `runner.probe_checkpointing`, `runner.probe_loss_chunk`; Study 1's probes
  unchanged), and the preflight gains a `probe_step` check (gradient probe at the reference batch,
  divergence probe), Study 2 only.
- **#1 Re-compression crash.** A compressed adapter's id contained `+`, so a later
  `COMPRESS:keep+merged` naming it failed in `target.split("+")` (Phase 6 at the cap, `compress_val`
  and `amaun_v2`). Compressed ids are now `stream-<name>-compressed-<step>`, and targets are parsed
  against the stored ids.
- **Section 1, projection.** Phase 0 aborts a run projected over the 240 h cap. Study 2's probe now
  prices each kind of work on the path it runs: validation losses on their GPU path (the inherited
  probe timed the quality probe, whose ECE runs on the CPU), generation on the scoring engine (vLLM
  once adopted; it always timed HF at batch 8), Phase 6 TEST on HF at the stream batch,
  feature extraction timed through `_build_contexts` per call and per candidate (it was charged
  twice the temporary adapter's probes per candidate), and each fusion's one-off set-up. The
  workload drops `amaun`'s phantom cap fusions and VALIDATION (its cap fallback is BACKBONE), prices
  `amaun_v2`'s cap as stored-pair predictions plus one merge, `compress_val` as 2k fusions with
  its VALIDATION, at most one merge per arrival as an upper bound, final TEST, and the baselines'
  extra branches (each frozen branch adds its LoRA compute; SAPT also scores through all of them,
  plus its pseudo-inputs). Study 1's projection is numerically unchanged (its probe prices
  `quality_example` with the same measurement as `loss_example`). Study 2 has no reference run, so
  the review's L4-priced 380 h figure is not what Phase 0 computes on the run host.

**Methodology (would have biased results).**
- **#5** The both-roles holdout (C5) checked only a host's first task; a fused host serving the
  held-out task second stayed in training. Supervision examples now carry every host task.
- **#2** Stream adapters were rebuilt from their base task's metadata, so a fused or compressed one
  showed merge count 0 while the utility model was trained on fused hosts with 1. The stream now
  carries merge counts as the repository does (fuse +1, compress i + j + 1). Use counts stay as in
  training (zero), where the model saw no other value.
- **#7 (baselines)** The continual-LoRA baselines measured longform's forgetting as a plain ratio;
  AMAUN's streams use D-027's gain retention. Both now use `stream_forgetting`.
- **#9** Gate draws labelled CREATE every draw that passed step 2 when the main decision had stopped
  at REUSE or BACKBONE; they now take steps 3–4 from that decision's utilities
  (`criteria.post_training_step`, shared with `amaun_v2_order`).
- **#10** A federated client's fusion read its old tasks' KD rows (TRAIN) from the global split,
  other clients' shards included; every task's rows now come from the client's shards. The gated arm
  ran one server round per group under one index; it now runs one round per index.

**Smaller.** #4 the PEFT export lists the exact adapted module paths (PEFT no longer adds LoRA to
vision-tower modules on reload; vLLM reads modules from the weight file); #6 an exact 0.0 task
distance sorts as the closest pair; #11 an actual run needs `--backbone`; #12 every checkpointed
loop left transformers' input-gradient hooks on the embedding (worse than reported: one per
fusion, branch, probe and training), now removed on exit; #13 the measurement cache saves at most
once a minute (units and phases still save at once).

**3A caching (same results).** A capped stream starts from its uncapped twin's state at the first
step its cap binds (before it the decisions are the same); verified on the dummy Study 2: all 16
Phase 6 streams identical with and without it, the capped ones skipping 3–6 steps. Stored-pair
predictions (Eq. 17) compute the merged adapter's own probes once per step, not once per pair.
`compress_val` executes the adapter it measured on VALIDATION instead of fusing it again. (The
gradient probe runs in train mode, so its dropout draws depend on the call order, as before.)

**Not changed, open for the authors.** #7 for Phases 3 and 5 and the federated phase (longform's
forgetting is a plain ratio there, inherited from Study 1; D-027 covered the stream) and #8 the
divergence feature uses the first 2 probe examples (inherited; more costs compute): both decided
on 2026-12-18 in D-036 (#7 fixed, #8 kept); section 3B's
config cuts, to be decided on day one from the real projection (the two that keep every review
point: `compress_val` on the random order only, federated with 4 clients only). #6's single CE task
and pair direction are D-032's registered design.

**Code and tests.** `sequential_stream.py` (ids, merge counts, fork, `stream_forgetting`, reuse),
`study2.py` (probe rule, preflight check, gate draws, Eq. 17, compress_val, projection),
`study_criteria.py`, `features/extractor.py`, `runner.py`, `utility_cv.py`, `targets.py`,
`study2_federated.py`, `vllm_backend.py`, `checkpointing.py`, `lora_trainer.py`, `study_state.py`,
`time_projection.py`, the two Study 2 run scripts. Tests: `tests/test_code_review_fixes.py` (24),
`tests/test_vllm_export.py` (reload adapts exactly the exported modules).

---

## D-036 — ELI5 judged by its gain in every Study 2 rule; the divergence probe kept (code review #7, #8)

**Status:** `RESOLVED` 2026-12-18 — decided by the authors before any Study 2 run or TEST read.

**#7: D-027's gain rule wherever a rule reads ELI5.** `longform` (ELI5) is the only Study 2 task whose
primary metric is on an interval scale (rescaled BERTScore-F1; Study 1's dedicated adapter scored
−0.13 against the backbone's −0.11). D-027 judged it by its gain over zero-shot in Phase 5's
equivalence bar and in the streams; three other rules still used ratios, which on this scale read
the metric's arbitrary zero rather than the task: a drop from a score ≤ 0 is always 0 (a fusion
that damages ELI5 shows no forgetting), a drop from a small positive score is magnified, and a
retention check against a score ≤ 0 is pass/fail. In Study 1 ELI5 was a held-out task, never a
host, so these rules never read it; in Study 2 it is a seed adapter (`seed-longform`), so they do:

- Phase 3 (`_pair_entries`): 22 of the 132 supervision pairs (11 with ELI5 as host, 11 as the new
  task), plus any fused-host pair that includes it: their labels (D-019), the utility model's
  targets (`primary_score`, `forgetting`) and the reuse gate's measured gap. (Phase 2 shares the
  code but pairs only sum, qa and sentiment.)
- Phase 5 (`_measure_option`): the forgetting of a FUSE option into a host that serves ELI5, which
  enters each held-out task's acceptability and oracle.
- Phase 6 `compress_val` (`compress_val_decision`): the relative score of every task it measures.

Each now uses `criteria.task_retention` / `task_drop`: for an interval-scale metric, the share of
the reference's gain over the backbone's score on the same examples (`gain_retention`, `gain_drop`;
retention ≥ 0.98 is exactly D-027's equivalence bar, and drop = max(0, 1 − retention)); with no gain
(reference ≤ zero-shot), sign-safe against |reference|, as `gain_drop` already was. Every
ratio-scale task is unchanged, and so is Study 1 (no interval-scale host or pair). The zero-shot
score is one cached backbone measurement per (task, split, example count); Phase 3 records it in
`measured_validation.zero_shot`, Phase 5 in `old_task_zero_shot`. The federated phase has no
interval-scale task (its 13 tasks exclude `longform`), so it is unaffected. *Test:*
`tests/test_interval_scale_rules.py` (the rules against D-027's bar; Phase 3 with ELI5 as host and
as new task; ratio tasks unchanged and no zero-shot measured for them; Phase 5's FUSE into the ELI5
adapter; compress_val).

**#8: the divergence features stay on the first probe batch (2 examples).** `d_hidden` and `D_out`
(idea.md S4.1) are averaged over the first 2-example SUPPORT probe batch, not the 16 that
`features.semantic.hidden_probe_examples` and the formula's N suggest. Kept because Study 1 computed
them the same way: `probe_semantic_divergence(..., probe[:1], ...)` over 2-example batches is in
every commit of Study 1's run (`e5a413c` to `4c84ec5`), unchanged since the first commit
(`2344e25`), and the function is unchanged since. Study 2 therefore tests the AMAUN that Study 1
reported. The effect is noise in two features, the same for every candidate, so it favours no
option; if anything it weakens AMAUN's decisions, not the baselines' (which use no features). Both
studies must describe it as computed on 2 probe examples.

## D-037 — Second code review fixes before launch; reporting protocol amended (amends D-033, D-034)

**Status:** `RESOLVED` 2026-12-18 — the authors asked for every item of a second external review of
`228db6d` (pasted in the session, not saved in the repository) to be fixed, and decided its four
judgement calls (below). Each claim was checked against the code first. No Study 2 run or TEST
read had happened. Tests: `tests/test_review_2026_12_18.py` (38).

**Decided by the authors (2026-12-18).**
1. *Arm parity goes towards AMAUN* (review 2.7): the O-LoRA, InfLoRA and SAPT branches now start from
   AMAUN's initialisation (A uniform in ±√(6/fan_in), `lora.lora_a_bound`; it is Kaiming with a = 0, not
   the a = √5 an old comment claimed, so 2.45× PEFT's bound) and train with the LoRA spec's dropout (0.05)
   on the new branch's input, as every AMAUN adapter does. AMAUN is unchanged, so Study 2's AMAUN is Study
   1's: fusion keeps AdamW's default weight decay 0.01 (now written out, `FusionConfig.weight_decay`), and
   the shared scheduler keeps LR 0 on step 0 for every arm (documented in `_build_scheduler`).
2. *The divergence probe stays on 2 examples* (review 4): D-036 stands.
3. *COMPRESS of an already-fused adapter* (review 2.5): the tasks `merged` already serves get KD with
   `merged` as their teacher (`_fuse_with(new_protected=...)`, `run_fusion_kd(extra_teachers=...)`; the
   retention budget is spread over every protected task). The single CE task and the pair direction stay
   as D-032 registered them (D-035).
4. *Reporting protocol amended* (review 3.5), before any result: see "Statistics" below.

**Would have broken the run.**
- **1.1 InfLoRA input collection.** The boolean attention mask was moved to the CPU while the activations
  were on the GPU (a cross-device index error on any GPU run), and every attended token of 8 batches was
  buffered in fp32 before subsampling (about 133 GB on Qwen2.5-1.5B, 367 GB on Ministral 3 8B at batch 16).
  `collect_inputs` now draws the uniform sample of `activation_tokens` positions from the batches' masks
  first, so each hook keeps only its sampled rows, indexed on the activations' device.
- **1.2 Launcher.** `command()` re-read the job's status after the launcher had written its own lock, saw
  `running`, and dropped `--resume`: every resumed job would refuse its checkpoint. The status is now
  taken before the lock. The lock is removed in `finally`; a server whose API process died while its
  engine workers live is still found (process group) and stopped; the snapshot path is compared resolved;
  a federated phase whose settings failed is not `done`, and `run_federated_study2.py` exits 1 then.
- **1.3 vLLM exports.** Concurrent jobs shared `results/vllm_adapters/<content name>`: one job's LRU clean-up
  could delete another's export mid-load (the zero delta of every timing probe has the same name). Each
  client now exports into its own directory, removed at exit, and adopts the adapters a reused server
  already holds (`sync_loaded`).
- **1.4 Baseline resume.** InfLoRA's `bases.pt` and SAPT's `sapt.pt` were overwritten before the step's
  checkpoint unit: a stop during the arrival evaluation resumed SAPT with one router key too many (crash)
  and InfLoRA with the redone task already in its basis. Each step now writes its own file, named in the
  unit (the commit point); loads use `map_location="cpu"`.
- **1.5 Full-vocabulary logits.** The trainer's intermediate validation loss (every 125 steps) and the
  evaluator's teacher-forced loss built `[16, T, 262 144]` logits on Gemma 4 beside the vLLM server. Both
  now follow `training.output_loss_chunk` in Study 2 (Study 1 unchanged), and the preflight gains an
  `eval_loss_step` check.

**Methodology.**
- **2.1 SAPT reflection** sliced the router to the old keys and renormalised: identically 0 for the first
  task, blind to mass taken by new keys, and 0/0 = NaN once the old mass underflowed. KL is now taken over
  every current key against the recorded weights zero-padded, from `log_softmax`.
- **2.2 Federated arms** differed in more than the arm: the arm was in the seed of every client's task order
  and of every locally trained adapter, so `gated`, `fedavg_lora` and `none` saw different orders and
  initialisations. Both now derive from `setting_key(n_clients, alpha)`. A REUSE no longer changes an
  adapter's compatibility key or FedAvg weight: rounds use the tasks it was trained or fused on
  (`trained_on`; `grouping_value` prefers the update's `task_ids`).
- **2.3 ELI5 (interval scale)** — D-036 missed two rules and the report: `amaun_v2`'s BACKBONE step and the
  cap rule's BACKBONE shortfall now use the gain over the backbone's score on the same SUPPORT examples (the
  temporary adapter is CREATE there; BACKBONE wins only when the adapter gains nothing, which is Phase 5's
  acceptability for BACKBONE); `cap_aware_choice` read a shortfall of 0 for any temporary score ≤ 0, so
  BACKBONE always won at the cap on ELI5. The report's scales are in "Statistics". Study 1's `amaun_order`,
  `backbone_suffices` and `probe_rule` keep D-027's sign-safe bar (they compare with stored adapters, not
  CREATE: D-027 decided this explicitly).
- **2.4 B2/B3 leakage.** The reanalysis rebuilt supervision examples with the first host task only, so a
  both-roles fold kept fused hosts serving the held-out task second (D-035's #5, in the reanalysis); B3
  also ignored the second task and selected its ridge λ by new-task inner CV. Both fixed.
- **2.6 InfLoRA's A_t** could take SVD vectors with zero singular value, which may lie inside the old
  subspace (measured: max |A_t·basis| = 0.495), and padded with unseeded, unprojected random rows. Only
  non-negligible singular vectors are taken; the rest are seeded and projected onto the complement. The GPM
  basis is updated from the inputs seen after the task is learned (a second collection pass), as GPM does.
- **2.7 Rank pollution.** `_layout` read the rank from the live PEFT layers, which a rank-2r evaluation
  leaves wider: later branches started at 2r (and with unmerged evaluation, 4r, ...). It now reads the spec.

**Statistics — D-033 amended (before any Study 2 result).**
- **Interval-scale quality** (rules 4, 6): for an interval-scale metric the per-pair quality is in units of
  CREATE's *gain over zero-shot* (`reanalysis.task_scale`; the BACKBONE option's TEST score in Phase 5, the
  zero-shot TEST score on the stream's engine in Phase 6), so δ = 0.02 is 2 % of the gain, as in D-027.
  Dividing by |CREATE| near 0 magnified ELI5 10-100× in every pooled mean.
- **Pooled row** (rule 5): backbones weighted equally (bootstrap stratified by backbone), and D-034's rule
  that the pooled row keeps the 3-seed threshold is applied per backbone: Qwen's three seeds no longer lift
  the gate for the one-seed backbones. Under the registration the pooled row is therefore refused (it is
  secondary; no claim rests on it).
- **Federated** (rule 6): pairs are resampled by task (each task's one shared TEST set, with all its clients
  and seeds), not as up to 104 independent (client·task, seed) pairs.
- **B5** (reanalysis): tasks weighted equally (a 150-example long task as much as a 300-example short one),
  and the "within fixed tasks" interval resamples examples within each task (it resampled the flat list).
- A NaN difference is refused (it read as significant at p = 1/(B+1)).

**Reporting.** Aborted or unfinished runs (no Phase 7) are excluded and do not vote on the design;
per-phase hours and failures cover every session of a resumed run (`phase_seconds`, failures of finished
phases persisted); every stream reports `training_seconds` (each task's adapter + the stream's merges);
`compression_events` include a FUSE taken at the cap and are rendered (retention right after and at the
end, R3-6/R3-9); the utility table reports the nested both-roles accuracy (unbiased) beside the selected
model's OOF accuracy; B4 judges replayed decisions with Phase 5's own rule (cost basis, `temp_trained`
charge; unmeasured FUSE is undecidable, not wrong); B6 adds decision, merge and baseline-branch costs; B7
takes the dedicated adapters' TEST scores from the stream's own engine (D-032) or refuses; InfLoRA's GPM
bases count in its stored bytes. `analyze_study.py` uses the run's seed and backbone and exits 1 when an
analysis fails. The run scripts check the registration, the reportable-run gate (now enforced for Study 2:
a dirty git tree refuses an `actual` run unless `experiment.allow_dirty_git`) and the checkpoint *before*
writing anything; a resumed session keeps the first session's `config_used.json`, `provenance.json` and
`data.json` (refusing changed splits) and appends its provenance to `provenance_sessions.jsonl`.

**Smaller.** `boolq` left `related_groups` (it is registered `unrelated`); `utility.reuse_gate.probe_examples`
equals the probes' 64; the dummy tier's federated seeds are unrestricted; snapshot keys include `data.seed`
when it is not the legacy 1234 (existing keys unchanged); the backbone cache key includes the name,
revision, dummy architecture, quantisation and dtype; `MergedWeights` refuses deltas it cannot merge
(stray or no shared modules, quantised bases) and restores after a failed merge; early stopping returns
the best checkpoint and the steps taken; the trainer cleans up in `finally`; zero-token KD and chunked
losses stay on the graph; `kd.top_p_truncation` (never implemented) is refused; forgetting ignores rows
before a task was learned; a second epoch reshuffles (the first pass is unchanged, so every 1-epoch run
is); `validate_vllm_scoring.py` scores longform with BERTScore and keys `--resume` parts by backbone,
revision and adapter content; `verify_tasks.py` lists billsum and fewnerd. **Feature measurements
(Study 2 differs from Study 1 here, to be stated):** the latency probe synchronises the device; the SVD
features take the first 32 modules in numeric layer order (lexicographic order took layers 0, 1, 10-12)
and zero-pad the shorter spectrum of unequal-rank pairs.

**Not changed.** The divergence probe (D-036). The gradient features' gauge dependence and their `None`
for unequal ranks: idea.md S4.3 defines them on each adapter's own LoRA parameters, which have no common
basis or size across ranks; a gauge-invariant version would redefine the feature (stated as a
limitation). `compress_val`'s pair direction (D-032, D-035). **Open for day one:** irony (2 862 rows) and
GSM8K (7 473) use their whole training pools with zero slack, so one duplicate or train/TEST overlap
aborts `build_splits`; run `scripts/run_study2.py --prepare-only` on the run host before launch (not run
here: it downloads the datasets).

## D-038 — Answer-format lines for Study 2's label, span, number and dialogue tasks; GSM8K's answer cap

**Status:** `RESOLVED` 2026-12-19 — decided by the authors after the zero-shot answers were measured on
VALIDATION; before any hypothesis-bearing phase (Phases 3-7) of any Study 2 run.

**Finding.** The registered prompts name the labels but never ask for the label alone, and label tasks
cap the answer at 4 tokens: an instruct model that opens with a sentence is cut off before the label.
Ministral 3 8B answered "The sentiment of this" and "The topic of this" (zero-shot IMDb accuracy 0.003,
AG News 0.07 on TEST in the evening run of 2026-12-18); Gemma 4 E4B failed the same way in the C6
vLLM validation of 2026-12-18 ("Sentiment: **Positive", 0.0 on every row), and Qwen2.5-1.5B on topic,
hate and dbpedia ("The topic of the", "Label: Hateful"). Generative tasks had the same fault: FinQA
answers were a calculation cut off at 128 tokens before the number, extractive QA answers were full
sentences, Ministral's dialogue turns were stage directions, and 55-65 % of zero-shot GSM8K solutions
ran past the 256-token cap before "####". The backbone-alone option (BACKBONE) was therefore
artificially weak, by a different amount on each backbone -- a confound of exactly the cross-backbone
comparison Study 2 answers, and an implausible zero-shot baseline for any reader.

**Measured (VALIDATION only, 2026-12-19, the running vLLM servers; the study's own prompt rendering,
caps, stop tokens and metric code; registered prompt -> with the line).** Ministral / Qwen, 40 examples
per label task, 20 per generative task:

| Task | Line | Ministral | Qwen |
|---|---|---|---|
| sentiment | label | 0.00 -> 0.85 | 0.85 -> 0.85 |
| topic | label | 0.05 -> 0.78 | 0.23 -> 0.78 |
| yelp | label | 0.05 -> 0.90 | 0.75 -> 0.93 |
| irony | label | 0.00 -> 0.53 | 0.50 -> 0.48 |
| hate | label | 0.00 -> 0.78 | 0.35 -> 0.55 |
| dbpedia | label | 0.33 -> 0.88 | 0.55 -> 0.83 |
| nli | label | 0.68 -> 0.78 | 0.63 -> 0.70 |
| boolq | label | 0.80 -> 0.80 | 0.73 -> 0.75 |
| domain (FinQA) | number | 0.015 -> 0.358 | 0.016 -> 0.127 |
| qa | span | 0.58 -> 0.78 | 0.55 -> 0.86 |
| squad_v2 | span | 0.48 -> 0.70 | 0.47 -> 0.74 |
| adv_qa | span | 0.45 -> 0.53 | 0.21 -> 0.23 |
| dialog | next line | 0.04 -> 0.09 | 0.10 -> 0.12 |
| gsm8k | cap 256 -> 512 | 0.50 -> 0.85 | 0.35 -> 0.75 |

**Decision.** One line appended to the first sentence of the prompt (`study2.yaml`
`datasets.tasks`; Study 1's prompts untouched): "Answer with only the label, nothing else." for the ten
label tasks (sentiment, sentiment-B, topic, yelp, rotten, irony, hate, dbpedia, nli, boolq); "Answer
with only the final number." for domain; "Answer with a short span copied from the context." for qa,
qa-B and adv_qa ("Otherwise answer ...", after its unanswerable rule, for squad_v2); "Reply with only
the next line of the conversation." for dialog. GSM8K keeps its prompt and gets a 512-token answer cap
(a brevity line also helped, but changes how the model reasons; the cap only removes the truncation).
Unchanged: metrics, targets, every other cap and prompt (sum, xsum, billsum, instr, longform, ner,
fewnerd: their outputs were style, not a format failure), AMAUN, the criteria. Trained adapters learn
the target format either way; the change matters for the backbone-alone option and every zero-shot
score, in every phase that generates (Phase 1, Phase 5's options and gate probes, amaun_v2's
backbone step, Phase 6). Gemma 4 was not probed (no server free that night); the C6 validation showed
the same failure.

**Consequences.** Split assignment hashes the rendered prompt (`Example.example_id`), so the changed
tasks' train / validation / support examples are drawn afresh (TEST rows are chosen by index and stay
the same); the six changed tasks Study 2 shares with Study 1 (qa, qa-B, sentiment, sentiment-B, domain,
dialog) no longer have Study 1's split digests. The config hash changes: every run starts again from
Phase 0 (the evening run of 2026-12-18, Phases 0-2, is archived, not reported). Disclosed in the paper
as a protocol amendment with this table.

## D-039 — Whole-split sampling windows for ordered corpora; SQuAD v2 rows held by qa; middle truncation and label slack for every Study 2 task; four code faults

**Status:** `RESOLVED` 2026-12-19 — decided by the authors after the checks below; before any
hypothesis-bearing phase (Phases 3-7) of any Study 2 run.

**Findings (run host, 2026-12-19, commit `e96961d`'s splits and tokenizers).**

1. *DBpedia's training data was one class.* Rows are drawn through a 25 000-row streaming shuffle window;
   DBpedia-14's single upstream shard is sorted by class (40 000 rows per class in train, 5 000 in test).
   TRAIN, VALIDATION and SUPPORT were 100 % `Company` (6 000 / 750 / 750 rows) and TEST held 5 of the 14
   classes. The adapter would learn one answer, and every VALIDATION-based decision for the task was
   meaningless (D-038's DBpedia row above was measured on Company-only rows). The label balance of the
   other nine label tasks is normal (largest class 50-63 %, as upstream).
2. *SQuAD v2's window covered a quarter of its articles* (upstream grouped by article): TRAIN had 24 %
   unanswerable questions against 33 % upstream. Its answerable rows are SQuAD v1.1's, which `qa` and
   `qa-B` train on under another instruction, so squad_v2's SUPPORT and VALIDATION held rows the
   `seed-qa` adapters had memorised -- a bias towards REUSE on exactly the look-alike trap built to
   tempt it. The content audit missed it: it hashes the rendered prompt, instruction included.
3. *Eight tasks cut an over-long prompt at its head* (nli, irony, hate, dbpedia, topic, rotten, fewnerd,
   gsm8k), dropping the question and the chat template's assistant header. Rows over the cap: at most
   0.22 % per task on every backbone except hate (Qwen 1.15 %, 20 of 300 TEST rows; Ministral 7 of 300).
4. *Label caps.* Every label fits its cap on every tokenizer (longest: Ministral "EducationalInstitution"
   5 of 6 tokens, "Sci/Tech" 4 of 4); on Qwen (live, 150 VALIDATION rows per task) the scores at the
   caps equal those at 16 tokens. No fault, but no slack for a decorated answer.
5. *NER format* (review claim): not confirmed -- no bullets or markdown in 300 Qwen answers, 2-3 in 450
   Ministral answers; the zero-shot failures are content (reversed `span: TYPE`, invented types, "None"
   on sentences with entities). No change.
6. *Code faults found in review:* (a) the task embedding (`backbone_mean_hidden`) ran through the
   run's one in-place LoRA injection with whichever adapter was loaded last, not the frozen backbone;
   (b) SAPT's reflection excluded the task just trained, so every step pushed its own key's weight
   down before its arrival score; (c) the stream report divided an interval-scale task whose reference
   arm did not beat zero-shot (Qwen's ELI5) by |reference| (~5x); (d) Phase 5 did not charge
   `amaun_train_first` (or a probe-first FUSE / CREATE turned into BACKBONE / REUSE at the cap) for the
   temporary adapter it trained and discarded.

**Decision.** `study2.yaml` only (Study 1 untouched): `data.task_shuffle_buffer_size` (DBpedia 600 000,
SQuAD v2 140 000: windows over the whole upstream split); `data.exclude_rows_of: {squad_v2: [qa, qa-B]}`
(rows whose prompt minus its instruction line, and target, match a qa / qa-B row leave squad_v2's pool;
TEST untouched; squad_v2's `train_pool` 9 000 -> 10 500 for slack); `prompt_truncation: middle` for the
eight tasks (all 24 now cut in the middle); label caps 4 -> 8 (sentiment, sentiment-B, topic, yelp,
rotten, irony, hate, nli, boolq) and DBpedia 6 -> 10 (zero cost when the model stops after the label).
Code: (a) the embedding sets every LoRA layer's bypass flag for its forward (as `MergedWeights.apply`);
(b) SAPT reflects past and current pseudo-samples jointly (Zhao et al., ACL 2024, S3.3); (c) such a task
is left out of the pooled stream comparison; (d) those decisions are charged. *Test:* `tests/test_d039.py`.

**Consequences.** DBpedia and SQuAD v2 are re-drawn (new snapshots, streamed once from the Hub); the
config hash changes, so every run starts again from Phase 0 (the D-038 restart of 2026-12-19 02:38,
Phase 0 only, is discarded). Not changed, recorded for the paper: billsum's 128-token target cap cuts
72 % of references and 99.9 % of its prompts exceed 768 tokens (middle-cut); sum / domain prompts exceed
their caps 83-84 % (as Study 1); `compress_val`'s `training_seconds` counts only the executed fusion,
not the up-to-6 candidates it trained (recomputable from the logged `decision_seconds`); fused adapters
keep their host's task embedding and only `MergeCount` / `TasksServed` change after Phase 1; FinQA has
1.9 % yes/no targets; `effect_size_d` ignores clustering and the 1-seed caveat is missing from the
Gemma / Ministral TOST rows of the markdown report (reporting, fixable after the runs).

## D-040 — A Phase 2 or Phase 3 unit that runs out of GPU memory waits and retries

**Status:** `RESOLVED` 2026-12-20 — approved by the authors; deployed to the running Gemma run mid-Phase 3.

**Finding (run host, 2026-12-19/20, commit `154e77d`).** The H100s are shared with other users' containers.
Another user's job, about 12-16 GiB and a new process each time it starts, repeatedly took GPU 1's
free memory while Gemma's run needed 0.6-1.1 GiB more (the semantic-divergence probe or a fusion).
Each such unit raised `torch.OutOfMemoryError`, was logged as a failure in about 10 s, and the loop went
on, so one burst of a few minutes lost every unit it reached: Gemma lost 9 Phase 3 pairs at 18:51,
5 at 21:38, and 43 more between 01:13 and 06:15 after a resume had redone the first 14. Ministral lost
2 (GPU 0). A failed unit is redone only when the run resumes while its phase is unfinished; Phase 3
is marked done with missing units and Phase 4 fits on what is there, so a burst near a phase's end
loses units for good.

**Decision.** `FullStudy._unit(..., retry_oom=True)` reruns the unit's computation after an
out-of-memory error: garbage is collected (the cache the run holds is not released), it waits 180 s,
and it tries again, up to 10 times (30 minutes; the longest burst seen was 7 minutes). Any other error,
or the last out-of-memory error, fails the unit as before. Retries per unit are recorded in the
checkpoint state (`oom_retries`). Used only for units with no side effects: Phase 2's grid units,
Phase 3's pairs and Study 2's fused-host pairs (each builds its fused adapters in memory and measures
them). Phases 1, 5, 6 and 7 change saved state part-way through a unit and are unchanged. The constants
are in the code, not the config, so a resumed run keeps its config hash. *Test:* `tests/test_d040.py`.

**Consequences.** Results are unchanged: a retried unit runs the same computation from the start. Its
`wall_seconds` covers the successful attempt only, and measurements memoised during a failed attempt
are reused, so a retried unit's wall time can read short. Gemma s1234 was restarted in place (its vLLM
server kept) to redo its missing Phase 3 pairs under the retry; Ministral s1234 (Phase 5 by then) picks
the code up at its next session.

## D-041 — The out-of-memory retry waits up to 8 hours and covers Phases 5 and 6

**Status:** `RESOLVED` 2026-12-20 — approved by the authors; deployed to both running runs (Ministral
mid-Phase 5, Gemma mid-Phase 3).

**Finding (run host, 2026-12-20, commit `3b9df27`).** D-040's 30-minute window was too short. The other
user's job (about 17 GiB) held GPU 1 from about 09:17 to past 10:40, so Gemma lost two more Phase 3
pairs after ten retries each (qa-B → sum at 09:49, qa-B → xsum at 10:21). A second such job appeared on
GPU 0 and took the memory Ministral's run had returned after BERTScore scoring (`torch.cuda.empty_cache`),
leaving about 3 GiB free when Ministral's next Phase 5 task would train its temporary adapter
(billsum's took about 29 GiB; the run held 19.6). Phase 5 did not retry: each task would have failed in
seconds, Phase 5 would have been marked done without them, and no resume redoes a finished phase.
Ministral's run was paused (`SIGSTOP`, during billsum's untimed scoring) until this change was
deployed.

**Decision.**
1. `OOM_RETRY_ATTEMPTS` is 160 (8 hours at 180 s); the wait is unchanged.
2. `retry_oom=True` on each Phase 5 task (`P5:<task>`) and each Phase 5 option (`P5:<task>:option:<key>`),
   and on each Phase 6 unit (Study 1's streams; Study 2's streams and continual-LoRA baselines). A
   retried task reruns from the start and reads back its finished inner units (the temporary adapter,
   each measured option), as a resume does. An option's own retry runs first; only once it is spent is
   the option logged as failed, as before.
3. A Phase 6 stream edits its state in place during a step. The state is now loaded as a copy of the
   checkpointed unit and saved as a copy at the end of each step (`run_stream`, `run_baseline_stream`),
   so the checkpoint always holds the state as of the last finished step. Before, the checkpoint unit
   was the live object: a whole-checkpoint save mid-step (cached measurements call `save_soon`) wrote a
   half-finished step to disk, which a resume would then repeat on top of (a baseline stream would
   append the same branch twice), and a retry would do the same in memory.

Phases 1 and 7 and the federated settings are unchanged. *Test:* `tests/test_d041.py`.

**Consequences.** Results are unchanged: a retried unit runs the same computation, and a stream resumes
from its last finished step as before. While another user's job holds a card, the run waits instead of
losing units, for up to 8 hours per unit. A retried Phase 5 task logs its policy decisions again in
`decisions.jsonl`, as a resume already does (nothing reads that log; `evaluation_<task>.json` holds the
decisions of the attempt that finished). Both runs were restarted in place (vLLM servers kept): Gemma
redoes its lost Phase 3 pairs now, and Ministral repeats only billsum's unsaved steps (eligibility,
decisions, gate draws, scoring).

## D-042 — AMAUN's fuse step decides from a sample of the fused adapter; v0's constant features get z = 0

**Status:** `DRAFT` 2026-12-20 — design frozen before any Gemma 4 or Qwen 2.5 Phase 5 result is seen.
Implemented and tested locally; not deployed. The running Study 2 runs keep the registered method; this
applies to the reruns after them, with the authors' approval. A revision, not a pre-registered method:
it was designed after Ministral's first Phase 5 results.

**Finding (Ministral 3 8B, Phase 5 tasks 1–6, run on `62ba033`).** The registered utility network fused
every arrival and was acceptable on 2 of the 4 eligible tasks, fusing into the most fragile hosts
(summarisation, 7–11 % forgetting). Diagnosis (offline, stored results only):
1. *Bug (also Study 1).* `historical.Age_i` is constant in Phase 3 (std 0). `amaun_v0`'s normaliser
   keeps constant features, so in Phase 5 the feature's z-score is about 10^8 × the task index, every
   head saturates and U = 2 ln 2 = 1.386 for every host. Study 1's `amaun_v0` shows the same 1.386 on all
   5 tasks, so its reported `amaun_v0` results come from this bug.
2. *Read-out (as D-019 specified).* `memory` and `communication` are both the stored size (constant), and
   `confidence` and `long_term_loss` are both the new task's post-fusion loss. In Phase 5 those two loss
   heads add about +1.0 to every host's U, above τ_u = 0.363.
3. *No host signal.* On held-out tasks the forgetting head is no better than the mean and the score head
   is worse. Whether a host's answers survive fusion is not among the 54 features: sentiment and topic
   hosts lose under 0.5 % on all 6 tasks; dialogue, summarisation and instruction hosts lose 2–18 %.
4. *Phase 3 is unlike real arrivals.* Phase 5's adapters sit 4–6 SD outside Phase 3's feature range, and
   the dialogue host, safe in Phase 3, loses 5–18 % in Phase 5.
5. *Noisy label.* An option's acceptability on one random half of the TEST examples agrees with the other
   half 78 % of the time.

Offline pilots on stored per-example predictions (a sample drawn at random from the stored evaluation
examples, the decision judged on the remaining examples, 20–50 draws; acceptable / share fused on the
eligible tasks). First, a ridge correction of the sample's retention and forgetting with one σ per output
(commit `866556c`): on Ministral's first 6 tasks 3.9/4, 12 %, but on all 12 tasks (8 eligible, 3 decided
at the reuse/BACKBONE step) it never fused (8.0/8, 0 %). It chose the robust host every time, but its
P(acceptable) stayed between 0.34 and 0.43: one σ (0.147 for retention, 0.067 for forgetting) is set by
fragile hosts and noisy long-text tasks and is far wider than the 1 % bar. The registered threshold
procedure on Phase 3 picked τ = 0.17, which fuses every arrival (6.5/8). The design was then chosen on
Phase 3 alone (out of fold, both-roles holdout, Brier score):

| P(forgetting ≤ 1 %) | Brier | | P(retention ≥ 98 %) | Brier |
|---|---|---|---|---|
| logistic ridge (chosen) | 0.170 | | base rate (constant) | 0.182 |
| correction, case-dependent σ | 0.207 | | logistic on a 64-example sample | 0.226 |
| correction, one σ (`866556c`) | 0.223 | | statistical test, sample + remainder SE | 0.230 |
| base rate (constant) | 0.249 | | correction head (`866556c`) | 0.232 |

On Phase 3's 100–150 validation examples nothing predicts the new-task side better than the base rate,
so that side is measured on the chosen host with no fitted parameter. Two looks at Ministral's 12 Phase 5
tasks, agreed with the authors in advance: the logistic model with the Phase 3 base rate for retention
fused every arrival into a robust host (P(forgetting ok) ≈ 0.85) and was acceptable on 6.6/8 (fewnerd,
where the new task loses 5–8 %, never); with the 128-example new-task check below, 7.0/8 at 57 % (fewnerd
fused 10 % of the time), against the simple rule's 7.4/8 at 38 % on the same draws. About a third of
either rule's fusions are unacceptable on the held-out examples, most of them borderline on the 1 % bar.
Not adopted: pooling training pairs across backbones (no clear gain, and one run would depend on another),
early rejection after 16 sample examples (catches 10–16 % of unacceptable hosts, saves 6–12 % of the
sampling), and the one-hidden-layer network (8 units, Study 1's settings), which tied ridge.

**Decision.**
1. *Correction.* `FeatureNormalizer.transform` gives z = 0 to a feature whose training standard deviation
   is at most `CONSTANT_STD` (1e-12). The revised models already drop such features, so only `amaun_v0`
   changes. Study 1's `amaun_v0` results are re-scored with it.
2. *Fuse step* (`full_study.fuse_step: sample_correction`; `utility_network`, the default, keeps the
   registered step):
   1. For each candidate host (every one, or only the `sample_hosts` with the best SUPPORT probe-loss
      gain when that is set), fuse the temporary adapter into the host with the selected fusion variant
      and generate `sample_step.examples` (32) SUPPORT examples of each task the host serves, with the
      fused adapter and with the host alone.
   2. Four features: log(1 + mean answer words) and the share of answers of at most 3 words (the host's
      own sample answers), the share of those answers fusion leaves unchanged (lowest over its tasks), and
      the sample forgetting (largest over its tasks; D-027 on an interval-scale metric).
   3. The forgetting model is logistic ridge on 1[forgetting ≤ 1 %]: inputs z-scored on the training
      pairs, constant ones dropped, clipped to [−3, 3]; the penalty from {0.1, 1, 10, 100} by out-of-fold
      Brier score over the study's task holdout (C5). Training pairs are every Phase 3 pair (seed and fused
      hosts) from their stored per-example VALIDATION predictions: a seeded 32-example subset of each task
      is the sample, and the label is the forgetting on the rest. Phase 4 fits it and saves it to
      `utility_network/sample_model.json`.
   4. The host is the candidate with the highest P(forgetting ok). On that host alone, generate
      `sample_step.new_task_examples` (128) SUPPORT examples of the new task with the fused and with the
      temporary adapter; P(retention ≥ 98 %) = Φ((r − 0.98) / SE), r the sample retention and SE its
      paired-bootstrap standard error (400 resamples, seeded).
   5. FUSE into that host if P(forgetting ok) × P(retention ok) ≥ 0.5 (`sample_step.threshold`), else
      CREATE.
   6. The steps before the fuse step are unchanged (reuse gate, BACKBONE). `amaun_train_first`'s REUSE
      evidence and `amaun_v0` keep the registered models. `amaun_v2`'s fuse step uses the new rule, and the
      FUSE host of its cap-aware choice is the chosen host with its measured sample retention and
      forgetting; its prediction for COMPRESSing a stored pair keeps the registered heads (nothing is
      sampled for stored pairs). The fused adapter the decision sampled is the one Phase 5 measures and
      Phase 6 executes, with no second fusion.
   7. A Phase 5 policy `sample_rule` reports the simple rule on the same samples: among hosts with sample
      forgetting ≤ 1 %, the one whose answers change least; FUSE if the new task's retention on its own
      128-example sample is at least 100 %.
3. Reported beside it: the registered network (from the current runs), `amaun_v0` with the correction,
   `sample_rule`, and offline the one-hidden-layer network.

*Test:* `tests/test_d042.py`, `tests/test_d042_switch.py`; a dummy-tier Study 2 through Phase 6 with the step on, and a registered one switched after Phase 6 and resumed; Ministral's stored
Phase 3 gives 162 of 162 training rows (λ = 10, out-of-fold Brier 0.168, base rate 0.249).


**Consequences.** Ministral's result under this design is post hoc; Gemma's and Qwen's reruns are the
prospective test. A decision now fuses into every candidate and generates 32 SUPPORT examples per task the host serves,
plus 128 of the new task on the chosen host (a few minutes per decision on Ministral, whose fusions take
about 4 s; Gemma's selected variant runs 100 steps, a median of 10 minutes per fusion). In Phase 5 every
FUSE option is fused for the oracle anyway and reuses the decision's fusion, so the sampling adds only the
SUPPORT generations; in the streams `sample_hosts` caps the cost. The design changes
`full_study`, hence the config hash, which a resume refuses. `scripts/switch_fuse_step.py`
(`amaun.continual.fuse_step_switch`) switches a stopped run in place: it refuses any config change outside
`full_study.fuse_step`, `full_study.sample_step` and `full_study.policies`, copies the outputs a rerun
overwrites (`decision_study/*.json`, `utility_network/`, the checkpoint) to `decision_study/archive/`, removes
from `--redo-from` (default P4) the phase records, Phase 5's task decisions and the streams of `amaun`,
`amaun_v2` and `amaun_train_first`, keeps every other unit and cache (Phase 3 pairs, Phase 5's measured
options and temporary adapters, the other streams and baselines), and records the change in the
checkpoint. The run then continues with `--resume`. Planned use: Qwen's runs start under the new config;
Gemma is switched before its Phase 4 (only the hash changes); Ministral, once its run ends, is switched
from Phase 4, its registered results kept in the archive. On a dummy-tier run switched after Phase 6, the
resume redid no Phase 5 option and no other stream.

## Summary

| ID | Topic | Status | Blocks |
|---|---|---|---|
| D-001 | Backbone tiers | PROVISIONAL | reported results |
| D-002 | bootstrap_six vs empty_sequential | **OPEN** | **headline experiment** |
| D-003 | 3-way vs 2-way decision | O1 IMPLEMENTED 2026-10-22 (O2 retained) | report both orders |
| D-004 | top-k fusion | PROVISIONAL | — |
| D-005 | τ_u selection source | **OPEN** | leakage validity |
| D-006 | dataset pinning (B1 → dolly-15k, B2 → Pavithree/eli5) | RESOLVED 2026-09-22 (relayed attribution — see entry) | — |
| D-007 | LoRM / FedALoRA / FedZKD citations | **OPEN** | baseline completeness |
| D-008 | QLoRA needs CUDA | RESOLVED | local `actual` runs |
| D-009 | primary_score not "accuracy" | PROVISIONAL | — |
| D-010 | utility supervision cost | PROVISIONAL | budget |
| D-011 | federated partition | **OPEN** | federated experiments |
| D-012 | seeds / significance | **OPEN** (resolved for Study 2 by D-033) | any claimed gain |
| D-013 | fused-adapter storage | PROVISIONAL | — |
| D-014 | adapter-count accounting | **OPEN** | efficiency claim |
| D-015 | row→example adaptation (a `dialog_last_turn`, b `finqa_pre_table_post`/markdown, c `highest_score`) | RESOLVED 2026-09-22 (relayed attribution — see entry) | — |
| D-016 | sub-corpus sampling (`shuffled_buffer`) | RESOLVED 2026-09-22 (relayed attribution — see entry) | — |
| D-017 | fused adapters installed at `alpha/r` × their value (run 1) | RESOLVED 2026-10-23 (fixed) | reading run-1 fusion numbers |
| D-018 | acceptability / oracle / cap fallback | PROVISIONAL | l4_full_study tables |
| D-019 | measured labels, utility CV, fallback | PROVISIONAL | l4_full_study utility claims |
| D-020 | `amaun` order, BACKBONE, simple policies | PROVISIONAL | — |
| D-021 | xsum, ner, duplicates, FinQA counts, BERTScore | PROVISIONAL (verify revisions on VM) | l4_full_study run |
| D-022 | run-1 split evidence (no row hashes in run 1) | RESOLVED 2026-10-23 | — |
| D-023 | R1–R3, determinism | PROVISIONAL | — |
| D-024 | items left out of l4_full_study | **OPEN** (future work) | — |
| D-025 | training-pool rows repeating a TEST row: dropped from the pool | RESOLVED 2026-10-23 | — |
| D-026 | merged-weight, batched (4) evaluation; projection fixes | RESOLVED 2026-10-23 | — |
| D-027 | ELI5 judged by gain retention over zero-shot; sign-safe probes and eligibility | RESOLVED 2026-10-24 | — |
| D-028 | Phase 4 crash (utility-CV fold split name); run resumed | RESOLVED 2026-10-24 | — |
| D-029 | revised utility models (small NN / ridge, nested CV, constant features dropped); `amaun_v0` kept | RESOLVED 2026-10-24 | — |
| D-030 | ablations A1 / A3 / A6 / A7 / A8 / A12 of the finished run, against its measurements | RESOLVED 2026-10-26 | — |
| D-031 | Study 2 scope for the RINENG revision (3 backbones × 3 seeds, 24 tasks, baselines, federated, speed-up, fallback) | RESOLVED 2026-12-17 (D-032 registered) | — |
| D-032 | Study 2 design as implemented: task pool, criteria, amaun_v2, cap-aware rule, gate, CV, streams, baselines, federated, scoring path | RESOLVED 2026-12-17 (reviewed by the authors; vLLM rule amended 2026-12-18: identical text not judged) | — |
| D-033 | Study 2 reporting protocol: which runs count, seed aggregates, paired (task, seed) bootstrap, primary `amaun_v2` vs `always_separate` with TOST δ = 0.02 | RESOLVED 2026-12-17 (approved by the authors; rule 4 amended by D-034) | — |
| D-034 | Study 2 reduced to the review's points: seeds per backbone (Qwen 3, Gemma and Ministral 1), adversarial orders on Qwen only, baselines on the random order, 4 stream policies, K = 10, federated seed 1234; memory rule: gradient checkpointing and the output loss in chunks | RESOLVED 2026-12-17 (decided by the authors; memory rule's second part 2026-12-18) | — |
| D-035 | Code review fixes before launch: gradient-probe memory, re-compression crash, projection priced per path, both-roles holdout, stream merge counts, baselines' longform forgetting, gate draws, federated shards; 3A caching | RESOLVED 2026-12-18 (approved by the authors; #7 and #8 decided in D-036; 3B open for day one) | — |
| D-036 | ELI5 judged by its gain over zero-shot in Phase 3, Phase 5's forgetting and compress_val (review #7); divergence features kept on 2 probe examples, as in Study 1 (review #8) | RESOLVED 2026-12-18 (decided by the authors) | — |
| D-037 | Second review fixes: InfLoRA memory/device, launcher resume, vLLM export dirs, baseline resume, chunked eval losses, SAPT reflection, federated arm parity, ELI5 in amaun_v2/cap rule/report, B2-B7, baseline parity (AMAUN's init and dropout); D-033 amended (backbone-balanced pooled row, per-backbone seed gate, task-clustered federated bootstrap, gain scale for ELI5) | RESOLVED 2026-12-18 (decided by the authors; irony/GSM8K slack open for day one) | — |
| D-038 | Answer-format lines for the label, extractive-QA, FinQA and dialogue prompts; GSM8K's answer cap 512 (zero-shot answers ran past the cap or missed the metric's format) | RESOLVED 2026-12-19 (decided by the authors on VALIDATION measurements; all runs restart) | — |
| D-039 | Whole-split windows for DBpedia / SQuAD v2, SQuAD v2 rows held by qa removed, middle truncation and label slack for all Study 2 tasks; frozen task embedding, SAPT joint reflection, ELI5 scaling, train-first charge | RESOLVED 2026-12-19 (decided by the authors; all runs restart) | — |
| D-040 | Phase 2 / Phase 3 units retry after running out of GPU memory (180 s wait, up to 10 times; shared GPUs) | RESOLVED 2026-12-20 (approved by the authors; Gemma restarted in place) | — |
| D-041 | Out-of-memory retry for up to 8 h, also in Phases 5 and 6; stream state checkpointed as a copy | RESOLVED 2026-12-20 (approved by the authors; both runs restarted in place) | — |
| D-042 | AMAUN's fuse step decides from samples of the fused hosts (logistic forgetting model chooses the host; 128-example new-task check on it; P(forgetting ok) × P(retention ok) ≥ 0.5); `amaun_v0`'s constant features get z = 0 | DRAFT 2026-12-20 (frozen before Gemma/Qwen Phase 5; not deployed) | reruns of AMAUN |
