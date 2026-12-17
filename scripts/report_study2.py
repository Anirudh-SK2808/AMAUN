#!/usr/bin/env python
"""Combine Study 2's runs into the reported tables (D-033; FR-SR.2-9).

    .venv/bin/python scripts/report_study2.py --root results/actual --run-mode actual \
        --out results/analysis/study2

Reads every Study 2 run directly under ``--root`` (``<experiment>-<backbone>-s<seed>/``, federated
outputs included) and writes ``<out>/study2_report.json`` (every number, with the run directories
and config hashes) and ``<out>/study2_report.md`` (the main tables).  CPU only; the run
directories are read, never written.  Run ``scripts/analyze_study.py`` on each run for B1-B8.

Exit status 1 when no run is included, so a wrong root or run mode is not mistaken for a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amaun.analysis.study2_report import BOOTSTRAP, DESIGN_IGNORED, build_report, render_markdown
from amaun.config import RunMode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="the directory holding the run directories")
    parser.add_argument("--run-mode", default=RunMode.ACTUAL.value, choices=[m.value for m in RunMode],
                        help="only runs of this mode are included (default: actual)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP)
    parser.add_argument("--ignore-key", action="append", default=[],
                        help="a dotted config key allowed to differ between runs (recorded in the report); "
                             f"always ignored: {', '.join(DESIGN_IGNORED)}")
    args = parser.parse_args()

    report = build_report(Path(args.root), run_mode=args.run_mode, resamples=args.resamples,
                          ignored=(*DESIGN_IGNORED, *args.ignore_key))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study2_report.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "study2_report.md").write_text(render_markdown(report))

    runs = report["runs"]["runs"]
    included = [r for r in runs if r["included"]]
    print(f"runs found: {len(runs)}, included: {len(included)}")
    for r in runs:
        if not r["included"]:
            print(f"  excluded {r['backbone']}/s{r['seed']}: {'; '.join(r['excluded'])}")
    for backbone, row in report["runs"]["grid"].items():
        missing = [s for s, state in row.items() if state == "missing"]
        if missing:
            print(f"  missing {backbone}: seeds {', '.join(missing)}")
    for name, value in report.items():
        if isinstance(value, dict) and "error" in value:
            print(f"{name}: ERROR {value['error']}")
    if report.get("label"):
        print(report["label"])
    print(f"report: {out / 'study2_report.md'}")
    return 0 if included else 1


if __name__ == "__main__":
    raise SystemExit(main())
