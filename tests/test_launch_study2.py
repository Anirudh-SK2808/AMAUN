"""scripts/launch_study2.py: queue order, restart safety (skip done, resume unfinished, never a second copy)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("launch_study2", ROOT / "scripts" / "launch_study2.py")
launch = importlib.util.module_from_spec(_spec)
sys.modules["launch_study2"] = launch          # @dataclass looks the module up by name
_spec.loader.exec_module(launch)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_plan_is_longest_first_with_federated_chained_to_qwen(tmp_path: Path):
    items = launch.plan(tmp_path, "actual", "study2")
    names = [[job.name for job in chain] for chain in items]
    assert names[0] == ["ministral-3-8b-instruct-s1234-study"]
    assert names[3] == ["gemma-4-e4b-it-s1234-study"]
    assert names[6] == ["qwen2.5-1.5b-instruct-s1234-study", "qwen2.5-1.5b-instruct-s1234-federated"]
    assert len(items) == 9 and sum(len(chain) for chain in items) == 12
    assert items[0][0].run_dir == tmp_path / "actual" / "study2-ministral-3-8b-instruct-s1234"


def test_status_and_resume_flag(tmp_path: Path):
    study, federated = launch.plan(tmp_path, "actual", "study2")[6]
    ds = study.run_dir / "decision_study"
    assert launch.status(study) == "new"
    _write(ds / "checkpoint" / "state.json", {})
    assert launch.status(study) == "resume"
    cmd = launch.command(study, config="c.yaml", run_mode="actual", results_root=tmp_path, python="py")
    assert cmd[-1] == "--resume" and "--backbone" in cmd and "qwen2.5-1.5b-instruct" in cmd
    _write(ds / "summary.json", {"P6": {}, "aborted": None})
    assert launch.status(study) == "resume"                        # no P7 yet: not finished
    _write(ds / "summary.json", {"P7": {"verdict": "stable"}, "failures": []})
    assert launch.status(study) == "done"
    assert launch.status(federated) == "resume"
    assert launch.command(federated, config="c.yaml", run_mode="actual", results_root=tmp_path,
                          python="py")[1] == "scripts/run_federated_study2.py"
    _write(ds / "federated_summary.json", {"failures": []})
    assert launch.status(federated) == "done"


def test_live_lock_means_running_and_stale_lock_is_ignored(tmp_path: Path):
    job = launch.plan(tmp_path, "actual", "study2")[0][0]
    _write(launch.lock_path(job), {"pid": os.getpid()})
    assert launch.status(job) == "running"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    _write(launch.lock_path(job), {"pid": dead.pid})
    assert launch.status(job) == "new"


def test_dry_run_prints_the_plan(tmp_path: Path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "launch_study2.py"), "--gpus", "0", "1",
                           "--results-root", str(tmp_path), "--dry-run"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().splitlines()
    # D-034: Ministral and Gemma on seed 1234; Qwen on three seeds, its federated phase on seed 1234 only
    assert [line.split()[0] for line in lines] == [
        "ministral-3-8b-instruct-s1234-study", "gemma-4-e4b-it-s1234-study", "qwen2.5-1.5b-instruct-s1234-study",
        "qwen2.5-1.5b-instruct-s2345-study", "qwen2.5-1.5b-instruct-s3456-study"]
    assert "qwen2.5-1.5b-instruct-s1234-federated" in lines[2] and all("federated" not in l for l in lines[3:])


def test_plan_keeps_registered_seeds_only(tmp_path: Path):
    items = launch.plan(tmp_path, "actual", "study2",
                        seeds_by_backbone={"gemma-4-e4b-it": [1234], "qwen2.5-1.5b-instruct": [1234, 2345]},
                        federated_seeds=[2345])
    names = [[job.name for job in chain] for chain in items]
    assert ["gemma-4-e4b-it-s1234-study"] in names and ["gemma-4-e4b-it-s2345-study"] not in names
    assert sum(1 for chain in names if chain[0].startswith("ministral")) == 3        # not in the map: not limited
    assert ["qwen2.5-1.5b-instruct-s1234-study"] in names
    assert ["qwen2.5-1.5b-instruct-s2345-study", "qwen2.5-1.5b-instruct-s2345-federated"] in names
