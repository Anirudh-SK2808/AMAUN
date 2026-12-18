#!/usr/bin/env python
"""Run Study 2 (D-031) for one backbone and one seed: one resumable run, phases 0-7.

    .venv/bin/python scripts/run_study2.py --config configs/experiments/study2.yaml \
        --run-mode actual --backbone gemma-4-e4b-it --seed 2345 [--resume]

Results go to ``results/<run_mode>/<experiment_id>-<backbone>-s<seed>/`` unless ``--experiment-id``
is given, so the nine runs (three backbones x three seeds) never share a directory.

``--resume`` continues from decision_study/checkpoint/state.json after a restart (the config hash
must match).  ``--prepare-only`` builds and audits every split (including the cross-task content
audit and the duplicate tasks' provenance) and exits; it needs no GPU, and is how the dataset
revisions are verified on the run host before launch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amaun.config import resolve
from amaun.continual.study2 import Study2, check_data_unchanged, check_run_preconditions
from amaun.data.splits import SplitName
from amaun.experiment import add_common_arguments, prepare_data, resolve_from_args
from amaun.models.backbone import load_backbone
from amaun.utils.paths import smoke_label
from amaun.utils.seed import configure_determinism
from amaun.utils.tracking import ExperimentTracker


def main() -> int:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--prepare-only", action="store_true",
                        help="build, cap and audit the splits, print their sizes, and exit")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run recorded in decision_study/checkpoint/state.json")
    parser.add_argument("--stop-after", choices=("P0", "P1", "P2", "P3", "P4", "P5", "P6"), default=None,
                        help="end the session once this phase is done (P0: preflight and time projection only); "
                             "the run continues later with --resume")
    args = parser.parse_args()
    if args.run_mode == "actual" and not args.backbone:   # code review #11: the config's default
        # model is not a Study 2 backbone (dummy runs pick the tiny model themselves)
        parser.error("--backbone is required (one of study2.seeds_by_backbone's backbones)")

    cfg = resolve_from_args(args)
    if args.experiment_id is None:
        cfg = resolve(cfg.raw, run_mode=cfg.run_mode, seed=cfg.seed, device=args.device,
                      experiment_id=f"{cfg.experiment_id}-{cfg.backbone.name}-s{cfg.seed}")
    # Every guard before anything is written to the run directory (review 3.7).
    problems = check_run_preconditions(cfg, results_root=args.results_root, resume=args.resume,
                                       federated=False, strict=not args.prepare_only)
    for problem in problems:
        print(f"WARNING (prepare-only): {problem}")
    # Before any CUDA context exists: cuBLAS reads its workspace setting at initialisation.
    determinism = configure_determinism(bool(cfg.get("experiment.deterministic", False)))
    tracker = ExperimentTracker(cfg, base=args.results_root).start(resume=args.resume)
    data = prepare_data(cfg)
    split_sizes = {task_id: splits.counts() for task_id, splits in data.splits.items()}
    data_payload = {
        "split_sizes": split_sizes,
        "blocked": data.blocked,
        "leakage_audit": data.leakage_report,
        "provenance": {task_id: splits.provenance for task_id, splits in data.splits.items()},
        "determinism": determinism,
    }
    if not (args.resume and check_data_unchanged(tracker.paths.root / "decision_study" / "data.json", data_payload)):
        tracker.write_json("decision_study/data.json", data_payload)
    print(smoke_label(cfg.run_mode))
    for task_id, counts in split_sizes.items():
        print(f"  {task_id:<12} " + "  ".join(f"{name.value}={counts[name.value]}" for name in SplitName))
    if data.blocked:
        print(f"ERROR: blocked tasks {data.blocked}; the study needs every configured task.")
        return 2
    if args.prepare_only:
        print(f"\nsplits and audits written to {tracker.paths.root / 'decision_study' / 'data.json'}")
        return 0

    backbone = load_backbone(cfg)
    study = Study2(cfg=cfg, backbone=backbone, tasks=data.tasks, splits=data.splits, tracker=tracker,
                      resume=args.resume, data_payload=data_payload)
    summary = study.run(stop_after=args.stop_after)
    if summary.get("aborted"):
        print(f"\nABORTED: {summary['aborted']}")
        return 3
    if summary.get("stopped_after"):
        projection = (summary.get("P0") or {}).get("time_projection") or {}
        print(f"\nstopped after {summary['stopped_after']} as asked; continue with --resume. "
              f"Projected total: {projection.get('total_hours')} h (fits: {projection.get('fits')})")
        print(f"results: {tracker.paths.root}")
        return 0
    print(f"\nbackbone {cfg.backbone.name}, seed {cfg.seed}; policy comparison (descriptive):")
    print(json.dumps((summary.get("P5") or {}).get("policy_comparison"), indent=2, default=str))
    print(f"total wall time: {summary['total_wall_seconds'] / 3600:.2f} h (budget {summary['time_budget_hours']} h)")
    if summary["skipped"] or summary["failures"]:
        print(f"skipped: {len(summary['skipped'])}  failures: {len(summary['failures'])} "
              f"(see decision_study/summary.json)")
    print(f"results: {tracker.paths.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
