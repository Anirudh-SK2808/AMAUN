"""`scripts/run_study2.py --stop-after P0`: the preflight and time projection only, resumable from P1."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dummy_study2_stops_after_phase0_and_is_resumable(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_study2.py"), "--config",
                           "configs/experiments/study2.yaml", "--run-mode", "dummy", "--seed", "1234", "--device", "cpu",
                           "--results-root", str(tmp_path), "--stop-after", "P0"],
                          capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "stopped after P0" in done.stdout
    (run,) = (tmp_path / "dummy").iterdir()
    state = json.loads((run / "decision_study" / "checkpoint" / "state.json").read_text())
    summary = json.loads((run / "decision_study" / "summary.json").read_text())
    assert state["phases"] == {"P0": "done"}
    assert summary["stopped_after"] == "P0" and "P1" not in summary and "aborted" not in summary
    assert summary["P0"]["time_projection"]["fits"] is True
