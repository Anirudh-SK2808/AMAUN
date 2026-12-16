# Study 1 re-analysis (Workstream B, D-031)

Read from the finished L4 run (`results/local_smoke/l4_full_study`) by `scripts/analyze_study.py`
(`src/amaun/analysis/reanalysis.py`); full output in `results/analysis/study1_reanalysis.json`.
Computed 2026-12-16 on CPU. Nothing was re-run on a GPU and no TEST row was read again beyond the
logged per-example scores. These numbers feed the single manuscript rewrite after Study 2.

## B1 — Which rule made each decision (R3-1)

| Where | Decisions |
|---|---|
| Phase 5, `amaun` (5 tasks incl. ELI5) | reuse gate before training: 1 (sentiment-B); learned utility below τu → CREATE: 4 |
| Stream, no cap (11 tasks) | empty repository: 1; probe rule (backbone vs the only stored adapter): 2 (qa, sentiment); reuse gate: 1; utility below τu → CREATE: 7 |
| Stream, cap 6 | as above, and 2 CREATEs executed as BACKBONE by the cap rule (FinQA, NER) |

The learned utility never produced anything but CREATE.

## B2 — Utility cross-validation with the host-role leak removed (R3-2)

| Holdout | Ridge OOF decision accuracy | Ridge OOF MSE (primary) | Small network |
|---|---|---|---|
| Incoming task only (the run's folds) | 0.333 | 3.69 | 0.000 / 2.53 |
| Both roles (task never seen as incoming or host; duplicates held out together) | 0.333 | 2.39 | 0.000 / 2.54 |

Selection still picks ridge. With model choice, λ and τu all chosen inside each outer fold, the
thresholded decision (FUSE into the best host if U ≥ τu, else CREATE) is right for 3 of 6 held-out
tasks; it fuses for 1 of 6; 4 of 6 tasks had at least one beneficial host.

## B3 — Learning curve (R1-3)

Ridge, both roles, all subsets of k training task groups:

| k | subsets | decision accuracy (mean ± sd) | MSE primary (mean ± sd) |
|---|---|---|---|
| 2 | 4 (6 skipped: constant features) | 0.08 ± 0.14 | 7.50 ± 3.27 |
| 3 | 10 | 0.18 ± 0.19 | 4.63 ± 5.14 |
| 4 | 5 | 0.00 ± 0.00 | 2.78 ± 3.27 |

Error falls with more tasks; ranking accuracy does not rise. Five task groups do not give enough
supervision to rank candidates — the reason Study 2 measures about 160 pairs per run.

## B4 — Sensitivity (R1-3)

- **τu**: across a sweep from below to above every logged utility, correct decisions range from 1 to
  4 of 4 eligible tasks; 4/4 only where τu exceeds every utility (always CREATE unless the gate
  fires). Up to 2 tasks per τu would fuse into a candidate the run never measured (counted as
  unmeasured, not as wrong).
- **Head weights** (200 Dirichlet draws, τu re-selected in-sample per draw): 4/4 correct in 33 draws,
  3/4 in 4, 2/4 in 134, 1/4 in 29; 83.5 % of draws fuse at least once. The 4/4 of the run depends on
  the particular weights and threshold.

## B5 — Intervals and equivalence (R3-4)

Per task, `amaun` minus `always_separate` on the task's own metric: FinQA, XSum, NER identical
(same option); sentiment-B −0.007 [−0.030, +0.013].

Pooled after dividing each example by its task's CREATE mean (1.0 = CREATE quality on every metric):
mean −0.002; 95 % CI [−0.009, +0.004] resampling examples within the four tasks, [−0.011, +0.004]
resampling tasks then examples. TOST at ±2 % of CREATE: equivalent under both (90 % CIs
[−0.008, +0.004] and [−0.009, +0.003]). The first interval describes these four tasks' test examples
only; the second is a task-level interval but rests on four tasks.

## B6 — Costs per action on the L4 (R3-7, R1 discussion)

| Action | n | mean s | peak GiB |
|---|---|---|---|
| Train a seed adapter (375 steps) | 3 | 1 086 | 6.1 |
| Train a temporary adapter | 5 | 1 759 | 7.6 |
| Fusion + KD (100 steps) | 13 | 130 | 18.6 |
| SUPPORT probe (generation) | 54 | 10.6 | — |
| TEST evaluation of one option | 66 | 138.5 | — |

## B7 — Stream with BACKBONE held to the CREATE bar (R3 D-8)

Replacing the two cold-start BACKBONE decisions (qa, sentiment) by CREATE where the backbone's
VALIDATION score is below 0.98 × the dedicated adapter's: 10 adapters instead of 8 (always_separate:
11), mean final TEST score 0.509 instead of 0.464 (always_separate: 0.510). The quality-matched
saving is 1 adapter (9 %), not 27 %. Later decisions are kept as logged (approximation).

## B8 — Storage (R3-8)

A rank-16 adapter is 73.9 MB; a lossless fused adapter (`keep_components`) 147.7 MB, so a FUSE stored
that way occupies exactly the bytes of CREATE.
