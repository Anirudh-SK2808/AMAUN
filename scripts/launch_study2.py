#!/usr/bin/env python
"""Run Study 2's registered runs and the federated phase as a queue over the GPUs given (D-034).

    .venv/bin/python scripts/launch_study2.py --gpus 0 1 --dry-run        # print the plan
    nohup .venv/bin/python scripts/launch_study2.py --gpus 0 1 > launch.log 2>&1 &

- The registered runs only (D-034): each backbone's seeds from ``study2.seeds_by_backbone`` and
  the federated phase's from ``study2.federated.seeds`` (``--backbones`` / ``--seeds`` narrow them).
- Longest first: Ministral 3 8B, then Gemma 4 E4B, then Qwen2.5-1.5B; within a backbone seed 1234
  first (it also runs the adversarial orders).  Each free GPU slot takes the next job, so the long
  runs start at once and the short ones fill in.
- Qwen2.5-1.5B's federated phase (D-031) runs right after that seed's study, in the same slot (it
  reuses Phases 0-4 from the run's checkpoint).
- Restart-safe: a finished job is skipped, an unfinished one is resumed (``--resume`` when its
  checkpoint exists), and a job whose lock names a live process is left alone, so running the
  launcher again after a reboot or a crash never starts a second copy of a run.
- A job that fails is logged and left for a person; the queue goes on.

``--gpus 0 0 1`` gives GPU 0 two slots (e.g. for the small Qwen runs once the large ones are done).
Logs: ``<results-root>/<run-mode>/launcher/``.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Longest first: the rough H100 projection (D-032) puts Ministral at about 2x Gemma and 5x Qwen.
BACKBONES = ("ministral-3-8b-instruct", "gemma-4-e4b-it", "qwen2.5-1.5b-instruct")
FEDERATED_BACKBONES = ("qwen2.5-1.5b-instruct",)
SEEDS = (1234, 2345, 3456)


@dataclass(frozen=True)
class Job:
    backbone: str
    seed: int
    kind: str                     # "study" or "federated"
    run_dir: Path

    @property
    def name(self) -> str:
        return f"{self.backbone}-s{self.seed}-{self.kind}"

    @property
    def script(self) -> str:
        return "scripts/run_study2.py" if self.kind == "study" else "scripts/run_federated_study2.py"


def run_dir(results_root: Path, run_mode: str, experiment_id: str, backbone: str, seed: int) -> Path:
    """As ``scripts/run_study2.py`` names it."""
    return results_root / run_mode / f"{experiment_id}-{backbone}-s{seed}"


def status(job: Job) -> str:
    """``done`` | ``running`` | ``resume`` | ``new`` from the run directory alone."""
    ds = job.run_dir / "decision_study"
    lock = lock_path(job)
    if lock.exists():
        try:
            pid = int(json.loads(lock.read_text())["pid"])
            os.kill(pid, 0)
            return "running"
        except PermissionError:
            return "running"      # alive, owned by another user
        except (ValueError, KeyError, ProcessLookupError, json.JSONDecodeError):
            pass                  # stale: the process is gone
    if job.kind == "study":
        summary = ds / "summary.json"
        if summary.exists():
            data = json.loads(summary.read_text())
            if "P7" in data and not data.get("aborted"):
                return "done"
    elif (ds / "federated_summary.json").exists():
        return "done"
    return "resume" if (ds / "checkpoint" / "state.json").exists() else "new"


def lock_path(job: Job) -> Path:
    return job.run_dir.parent / "launcher" / f"{job.name}.lock"


def plan(results_root: Path, run_mode: str, experiment_id: str, backbones=BACKBONES, seeds=SEEDS,
         federated=FEDERATED_BACKBONES, *, seeds_by_backbone: dict[str, list[int]] | None = None,
         federated_seeds: list[int] | None = None) -> list[list[Job]]:
    """Queue items in order; an item is one slot's chain (a study, then its federated phase).
    ``seeds_by_backbone`` (D-034) limits each backbone to its registered seeds; ``seeds`` narrows."""
    items = []
    for backbone in backbones:
        registered = (seeds_by_backbone or {}).get(backbone)
        for seed in seeds:
            if registered is not None and seed not in registered:
                continue
            path = run_dir(results_root, run_mode, experiment_id, backbone, seed)
            chain = [Job(backbone, seed, "study", path)]
            if backbone in federated and (federated_seeds is None or seed in federated_seeds):
                chain.append(Job(backbone, seed, "federated", path))
            items.append(chain)
    return items


def command(job: Job, *, config: str, run_mode: str, results_root: Path, python: str) -> list[str]:
    cmd = [python, job.script, "--config", config, "--run-mode", run_mode, "--backbone", job.backbone,
           "--seed", str(job.seed), "--device", "cuda", "--results-root", str(results_root)]
    if job.kind == "federated" or status(job) == "resume":
        cmd.append("--resume")
    return cmd


def _log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def run_chain(chain: list[Job], gpu: str, args: argparse.Namespace, failures: list[str]) -> None:
    for job in chain:
        state = status(job)
        if state == "done":
            _log(f"[gpu {gpu}] {job.name}: done, skipped")
            continue
        if state == "running":
            _log(f"[gpu {gpu}] {job.name}: running under another launcher; chain left to it")
            return
        cmd = command(job, config=args.config, run_mode=args.run_mode, results_root=args.results_root,
                      python=args.python)
        logs = args.results_root / args.run_mode / "launcher"
        logs.mkdir(parents=True, exist_ok=True)
        _log(f"[gpu {gpu}] {job.name}: start ({state}) {' '.join(cmd[1:])}")
        with open(logs / f"{job.name}.log", "a") as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
            lock_path(job).write_text(json.dumps({"pid": process.pid, "gpu": gpu, "started": time.time()}))
            code = process.wait()
        lock_path(job).unlink(missing_ok=True)
        if code != 0 or status(job) != "done":
            failures.append(f"{job.name} (exit {code}, status {status(job)})")
            _log(f"[gpu {gpu}] {job.name}: FAILED (exit {code}); see {logs / (job.name + '.log')}; chain stopped")
            return                 # a federated phase needs its study
        summary = job.run_dir / "decision_study" / ("summary.json" if job.kind == "study" else "federated_summary.json")
        recorded = json.loads(summary.read_text())
        problems = {k: len(recorded.get(k) or []) for k in ("failures", "skipped") if recorded.get(k)}
        _log(f"[gpu {gpu}] {job.name}: done" + (f"; recorded {problems} (see {summary})" if problems else ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", nargs="+", required=True, help="one slot per entry, e.g. 0 1 (or 0 0 1)")
    parser.add_argument("--config", default="configs/experiments/study2.yaml")
    parser.add_argument("--run-mode", default="actual")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), help="in queue order")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and each job's status, run nothing")
    args = parser.parse_args()
    if not args.results_root.is_absolute():
        args.results_root = ROOT / args.results_root

    from amaun.config import load_config, resolve
    from amaun.continual.study2 import Study2Config
    resolved = resolve(load_config(ROOT / args.config, config_root=ROOT / "configs"), run_mode=args.run_mode,
                       device="cpu")
    registered = Study2Config.from_config(resolved.section("study2"))
    items = plan(args.results_root, args.run_mode, resolved.experiment_id, backbones=args.backbones,
                 seeds=args.seeds, seeds_by_backbone=registered.seeds_by_backbone,
                 federated_seeds=registered.federated_seeds)
    for chain in items:
        print("  " + "  ->  ".join(f"{job.name} [{status(job)}]" for job in chain))
    if args.dry_run:
        return 0

    work: queue.Queue = queue.Queue()
    for chain in items:
        work.put(chain)
    failures: list[str] = []

    def slot(gpu: str) -> None:
        while True:
            try:
                chain = work.get_nowait()
            except queue.Empty:
                return
            run_chain(chain, gpu, args, failures)

    threads = [threading.Thread(target=slot, args=(gpu,), daemon=False) for gpu in args.gpus]
    for i, thread in enumerate(threads):
        thread.start()
        time.sleep(5 if i < len(threads) - 1 else 0)     # stagger the first loads
    for thread in threads:
        thread.join()
    _log(f"queue finished; failures: {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
