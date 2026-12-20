"""D-042: switch a STOPPED Study 2 run to another fuse step in place.

Takes the same arguments as ``run_study2.py`` (the NEW config).  Prints what it would do; with
``--apply --confirm-stopped`` it archives the outputs a rerun overwrites (``decision_study/archive/``),
removes the checkpoint entries the new fuse step changes (from ``--redo-from``: Phase 4's model, Phase 5's
task decisions, the streams of amaun / amaun_v2 / amaun_train_first) and records the change.  Then continue
with ``run_study2.py --resume`` and the same arguments.

    .venv/bin/python scripts/switch_fuse_step.py --config configs/experiments/study2_d042.yaml \\
        --run-mode actual --backbone gemma-4-e4b-it --seed 1234 --redo-from P4            # dry run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amaun.config import resolve  # noqa: E402
from amaun.continual.fuse_step_switch import apply_switch, plan_switch  # noqa: E402
from amaun.experiment import add_common_arguments, resolve_from_args  # noqa: E402
from amaun.utils.paths import run_paths  # noqa: E402


def main() -> int:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__,
                                                          formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--redo-from", choices=("P4", "P5", "P6"), default="P4",
                        help="first phase to redo under the new fuse step (default P4: refit, then decide again)")
    parser.add_argument("--apply", action="store_true", help="make the change (default: print the plan only)")
    parser.add_argument("--confirm-stopped", action="store_true",
                        help="required with --apply: the run's process is not running (it would overwrite the checkpoint)")
    args = parser.parse_args()
    if args.run_mode == "actual" and not args.backbone:
        parser.error("--backbone is required")
    cfg = resolve_from_args(args)
    if args.experiment_id is None:       # as run_study2.py does
        cfg = resolve(cfg.raw, run_mode=cfg.run_mode, seed=cfg.seed, device=args.device,
                      experiment_id=f"{cfg.experiment_id}-{cfg.backbone.name}-s{cfg.seed}")
    run_root = Path(run_paths(cfg, base=args.results_root).root)
    plan = plan_switch(run_root, cfg, redo_from=args.redo_from)
    print(json.dumps({k: v for k, v in plan.as_dict().items() if k != "removed_units"}, indent=2))
    print(f"units removed: {len(plan.removed_units)} -> {plan.removed_units[:12]}{' ...' if len(plan.removed_units) > 12 else ''}")
    if not args.apply:
        print("dry run: nothing changed (add --apply --confirm-stopped to switch)")
        return 0
    if not args.confirm_stopped:
        parser.error("--apply needs --confirm-stopped: stop the run's process first")
    plan = apply_switch(plan, cfg)
    print(f"switched {run_root.name}: {plan.old_hash[:12]} -> {plan.new_hash[:12]}; archive {plan.archive_dir}")
    print("continue with run_study2.py --resume and the same arguments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
