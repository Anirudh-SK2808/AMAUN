#!/usr/bin/env python
"""Workstream B (D-031): re-analyse a finished decision-study run from its own outputs.

    .venv/bin/python scripts/analyze_study.py --run results/local_smoke/l4_full_study \
        --config configs/experiments/l4_full_study.yaml --run-mode local_smoke \
        --out results/analysis/study1_reanalysis.json

CPU only.  The run directory is read, never written.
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
    args = parser.parse_args()
    cfg = resolve(load_config(args.config, config_root=args.config_root), run_mode=args.run_mode, device="cpu")
    report = run_all(Path(args.run), cfg)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    for name, value in report.items():
        if isinstance(value, dict) and "error" in value:
            print(f"{name}: ERROR {value['error']}")
        elif name != "run":
            print(f"{name}: ok")
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
