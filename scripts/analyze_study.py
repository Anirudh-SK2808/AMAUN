#!/usr/bin/env python
"""Workstream B (D-031): re-analyse a finished decision-study run from its own outputs.

    .venv/bin/python scripts/analyze_study.py --run results/local_smoke/l4_full_study \
        --config configs/experiments/l4_full_study.yaml --run-mode local_smoke \
        --out results/analysis/study1_reanalysis.json

CPU only.  The run directory is read, never written.  A Study 2 run (its config has a ``study2``
section) is analysed for ``amaun_v2`` and its random-order stream unless ``--policy`` / ``--stream``
say otherwise; ``scripts/report_study2.py`` then combines the runs (D-033).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amaun.analysis.reanalysis import run_all
from amaun.config import load_config, resolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-mode", required=True)
    parser.add_argument("--config-root", default="configs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--policy", default=None, help="default: amaun_v2 for a Study 2 run, else amaun")
    parser.add_argument("--stream", default=None,
                        help="B7 stream (stream_<name>.json); default: random_amaun_v2_no_cap or amaun_no_cap")
    args = parser.parse_args()
    # The run's own seed and backbone (review 3.6): the B2 / B4 refits seed their models from the
    # config's seed, so seeds 2345 and 3456 must not be re-analysed under the default 1234.
    used_path = Path(args.run) / "config_used.json"
    used = json.loads(used_path.read_text()) if used_path.exists() else {}
    raw = load_config(args.config, config_root=args.config_root)
    backbone = (used.get("backbone") or {}).get("name")
    if backbone:
        raw["model"] = {**(raw.get("model") or {}), "backbone": backbone}
    cfg = resolve(raw, run_mode=args.run_mode, device="cpu",
                  seed=int(used["seed"]) if used.get("seed") is not None else None)
    report = run_all(Path(args.run), cfg, policy=args.policy, stream=args.stream)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    failed = []
    for name, value in report.items():
        if isinstance(value, dict) and "error" in value:
            print(f"{name}: ERROR {value['error']}")
            failed.append(name)
        elif isinstance(value, dict):
            print(f"{name}: ok")
    print(f"report: {args.out} (seed {cfg.seed})")
    if failed:
        print(f"{len(failed)} analysis/analyses failed: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
