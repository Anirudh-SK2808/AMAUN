# rineng_study2 — Design

Every Study 1 behaviour is the default; each Study 2 change is a config switch (D-031, D-032).

## Modules

| Module | What it does |
|---|---|
| `continual/study2.py` | `Study2(FullStudy)`: FUSE grid size and fallback (`fuse_k`), fused-host supervision pairs (Phase 3), reuse-gate draws (`phase5_extras`), stream orders, cap-aware decisions, `compress_val`, baselines in Phase 6, the Study 2 workload for the time projection, and the federated entry point `run_federated`. |
| `continual/study_criteria.py` | `COST_BASES`, `OptionMeasure.cost(basis)`, `amaun_v2_order`, `cap_aware_choice`, `predicted_degradation`, `validation_rule_choice`, `COMPRESS`. |
| `continual/study_scoring.py` | `cost_basis`; training charged to decisions flagged `temp_trained`; a policy's own `at_cap_option` under a cap. |
| `continual/full_study.py` | `amaun_v2` in `decide` (temporary-adapter probe, cap-aware choice), `predicted_heads`, `_pair_entries` (multi-task hosts), sensitivity tables, `fuse_k`/`phase5_extras` hooks, Phase 2 byte-saving eligibility, both-role holdout, vLLM path in `_evaluate`. |
| `continual/sequential_stream.py` | `order` argument, COMPRESS execution with event log (scores right after and at the end), `compress_val` and cap-aware `amaun_v2` at the cap. |
| `manager/utility_cv.py` | `Holdout` (new_task / both_roles with groups), `nested_evaluation`. |
| `manager/reuse_gate.py` | `tie_break`; probes on chosen SUPPORT rows (`indices`). |
| `baselines/continual_lora.py` | O-LoRA, InfLoRA, SAPT stream runners (C7). |
| `federated/study2_federated.py` | Multi-client simulation and FedIT factor-averaging baseline (C8). |
| `evaluation/vllm_backend.py` | PEFT export, vLLM client and evaluator, agreement report, the noise-referenced pass rule (C6, D-032). |
| `analysis/reanalysis.py` | Workstream B analyses, for Study 1 and every Study 2 run (`study_defaults` picks `amaun_v2` and its stream for a Study 2 run). |
| `analysis/study2_report.py` | D-033: run discovery and health, seed aggregates, paired comparisons and TOST, streams, federated, FUSE grid by stratum, Markdown tables. |
| `data/row_adapters.py`, `evaluation/task_metrics.py`, `data/registry.py`, `data/providers.py` | C9 additions (adapter options, `numeric_match`, task types, synthetic shapes). |

## Entry points

- `scripts/run_study2.py --config configs/experiments/study2.yaml --run-mode actual --backbone <name> --seed <s> [--resume]`
- `scripts/run_federated_study2.py` (same arguments; Qwen2.5-1.5B only)
- `scripts/launch_study2.py --gpus 0 1 [--dry-run]`: the nine runs and the three federated phases as one
  restart-safe queue, longest first (skips finished jobs, resumes unfinished ones, never starts a second copy)
- `scripts/verify_tasks.py` (stdlib; dataset revisions, licences, splits)
- `scripts/vllm_server.sh`, `scripts/validate_vllm_scoring.py`
- `scripts/analyze_study.py --run <run dir> --config <config> --run-mode <mode> --out <json>`
- `scripts/report_study2.py --root results/actual --run-mode actual --out results/analysis/study2`
  (after all runs; CPU, minutes)

Results: `results/<run_mode>/study2-<backbone>-s<seed>/`.
