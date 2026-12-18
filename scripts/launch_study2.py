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

With ``evaluation.backend: vllm`` each job gets its own scoring server (C6, D-032): before the job,
``scripts/vllm_server.sh`` starts the job's backbone from its pinned snapshot on the slot's GPU, on
a port of the slot's own range (slot i: 8100 + 10 i to + 9), with ``--vllm-share`` of the card
(0.35, D-034; two slots on one GPU need less).  The job starts once ``/v1/models`` serves exactly
that snapshot, is given the address in ``AMAUN_VLLM_URL`` (not in the config: ``--resume`` keeps
the config hash), and the server is stopped when the job ends.  A watchdog follows the job's lock:
if the launcher dies, the server is stopped when the process the lock names (the launcher while the
server starts, then the run) is gone, so no orphaned server keeps its share of a card.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amaun.utils.atomic import atomic_write_text  # noqa: E402  (after the path insert)

#: Longest first: the rough H100 projection (D-032) puts Ministral at about 2x Gemma and 5x Qwen.
BACKBONES = ("ministral-3-8b-instruct", "gemma-4-e4b-it", "qwen2.5-1.5b-instruct")
FEDERATED_BACKBONES = ("qwen2.5-1.5b-instruct",)
SEEDS = (1234, 2345, 3456)
#: Slot i's scoring servers listen on VLLM_BASE_PORT + 10 i ... + 9 (a range, so a port still held
#: by something else does not stop the slot, and two slots never pick the same port).
VLLM_BASE_PORT = 8100
VLLM_PORTS_PER_SLOT = 10


class LaunchError(RuntimeError):
    """A scoring server that could not be started.  ``retryable``: waiting may help (the card's
    memory is held by others, a slow load); a missing snapshot will not come back by waiting."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class ServerSpec:
    """What a job's scoring server serves: the backbone's pinned snapshot, at a share of the card."""
    model_path: Path
    revision: str
    share: float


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


def _command_line(pid: int) -> str:
    proc = Path(f"/proc/{pid}/cmdline")
    try:
        if proc.exists():
            return proc.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""
    return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout


def _process_start(pid: int) -> float | None:
    """When ``pid`` started (epoch seconds), or None if it does not exist / cannot be read."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])          # field 22, starttime
        boot = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime "))
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    try:
        return time.mktime(time.strptime(out, "%a %b %d %H:%M:%S %Y")) if out else None
    except ValueError:
        return None


def lock_owner_alive(held: dict, job: Job) -> bool:
    """Whether the process a lock names is still the one that wrote it.  After a container restart PIDs
    start again from 1, so a dead job's PID is soon another process's (sshd, MPS, the hook, a vLLM
    server, ...): the owner must be alive, be this job's run script or a launcher, and have started no
    later than the lock was written.  A process of a later boot fails the last test."""
    pid = int(held["pid"])
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                      # alive, another user's: judged by its command line and start below
    line = _command_line(pid)
    if not (job.script in line or "scripts/launch_study2.py" in line):     # not e.g. tests/test_launch_study2.py
        return False
    started, began = held.get("started"), _process_start(pid)
    return started is None or began is None or began <= float(started) + 5.0


def status(job: Job) -> str:
    """``done`` | ``running`` | ``resume`` | ``new`` from the run directory alone."""
    ds = job.run_dir / "decision_study"
    lock = lock_path(job)
    if lock.exists():
        try:
            if lock_owner_alive(json.loads(lock.read_text()), job):
                return "running"
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass                  # stale: the process is gone, or the PID is another process's now
    if job.kind == "study":
        summary = ds / "summary.json"
        if summary.exists():
            data = json.loads(summary.read_text())
            if "P7" in data and not data.get("aborted"):
                return "done"
    elif (ds / "federated_summary.json").exists():
        # A federated phase whose settings recorded failures is not done (review 3.7): resuming
        # retries the failed settings (finished ones are checkpoint units and are skipped).
        if not json.loads((ds / "federated_summary.json").read_text()).get("failures"):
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


def phase_done(job: Job, phase: str) -> bool:
    """Whether the job's checkpoint records ``phase`` as done (a session stopped with --stop-after)."""
    state = job.run_dir / "decision_study" / "checkpoint" / "state.json"
    try:
        return json.loads(state.read_text()).get("phases", {}).get(phase) == "done"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def command(job: Job, *, config: str, run_mode: str, results_root: Path, python: str,
            state: str | None = None, stop_after: str | None = None) -> list[str]:
    """The job's command line.  ``state`` is the job's :func:`status` taken *before* this launcher
    wrote its lock (review 1.2): once the lock names the launcher, ``status`` reads ``running``, and
    a resumable job would start without ``--resume`` and refuse its own checkpoint."""
    state = status(job) if state is None else state
    cmd = [python, job.script, "--config", config, "--run-mode", run_mode, "--backbone", job.backbone,
           "--seed", str(job.seed), "--device", "cuda", "--results-root", str(results_root)]
    if job.kind == "federated" or state == "resume":
        cmd.append("--resume")
    if stop_after is not None and job.kind == "study":
        cmd += ["--stop-after", stop_after]
    return cmd


def _log(message: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def server_spec(raw: dict, backbone: str, run_mode: str, share: float) -> ServerSpec:
    """The job's backbone as the study loads it: ``model.cache_dir``'s snapshot of the pinned revision."""
    from amaun.config import resolve

    cfg = resolve({**raw, "model": {**(raw.get("model") or {}), "backbone": backbone}}, run_mode=run_mode,
                  device="cpu")
    model_id, revision = cfg.backbone.model_id, cfg.backbone.revision
    if not model_id or not revision:
        raise LaunchError(f"{backbone}: no pinned checkpoint (model id and revision) to serve")
    cache = Path(cfg.get("model.cache_dir", None) or "data/models")
    cache = cache if cache.is_absolute() else ROOT / cache
    return ServerSpec(cache / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision, revision, share)


def server_command(spec: ServerSpec, port: int) -> list[str]:
    return ["bash", str(ROOT / "scripts" / "vllm_server.sh"), str(spec.model_path), spec.revision, str(port),
            str(spec.share)]


def free_port(slot: int, host: str = "127.0.0.1") -> int:
    """The first port of the slot's range nothing listens on."""
    first = VLLM_BASE_PORT + VLLM_PORTS_PER_SLOT * slot
    for port in range(first, first + VLLM_PORTS_PER_SLOT):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
                return port
            except OSError:
                continue
    raise LaunchError(f"slot {slot}: ports {first}-{first + VLLM_PORTS_PER_SLOT - 1} are all in use")


def served_root(url: str) -> str | None:
    """``/v1/models``'s root for the served name ``base``; None until the server answers."""
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=5) as response:
            models = json.loads(response.read().decode()).get("data") or []
    except Exception:
        return None
    return next((m.get("root") for m in models if m.get("id") == "base"), None)


def _command_line(pid: int) -> str:
    proc = Path(f"/proc/{pid}/cmdline")
    if proc.exists():
        try:
            return proc.read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            return ""
    return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout


def _group_commands(pgid: int) -> list[str]:
    """Command lines of every live process in process group ``pgid``."""
    listing = subprocess.run(["ps", "-A", "-o", "pgid=,command="], capture_output=True, text=True).stdout
    out = []
    for line in listing.splitlines():
        head, _, command = line.strip().partition(" ")
        if head.isdigit() and int(head) == pgid:
            out.append(command)
    return out


def _is_server(pid: int) -> bool:
    """Whether ``pid``'s server is still running: the server (started in its own session, so its
    process group is ``pid``) or any process left in that group -- vLLM's engine workers hold the GPU
    share and can outlive the API server (review 1.2).  A process that merely reused a dead leader's
    pid is not counted: while any member of the group lives the pid cannot be reused, and a group
    with no vLLM process is not ours."""
    try:
        os.kill(pid, 0)
        leader_alive = True
    except ProcessLookupError:
        leader_alive = False
    except PermissionError:
        return False                     # another user's process: never ours
    if leader_alive:
        try:
            own_group = os.getpgid(pid) == pid
        except ProcessLookupError:
            own_group = False
        if "vllm" in _command_line(pid).lower():
            return True
        if not own_group:
            return False                 # a reused pid outside the server's group
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return any("vllm" in line.lower() for line in _group_commands(pid))


def stop_server(pid: int, grace: float = 60.0) -> None:
    """SIGTERM the server's process group (the API server and its engine), SIGKILL after ``grace``.
    Also when only the engine is left: the group is signalled, not the (possibly dead) leader."""
    if not _is_server(pid):
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace
    while time.time() < deadline:
        try:
            os.waitpid(pid, os.WNOHANG)      # reap it if it is our child (a zombie still counts as alive)
        except ChildProcessError:
            pass
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass                             # macOS: a group whose last member is exiting
        time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _lock_vouches(lock: Path, server_pid: int) -> bool:
    """Whether the job's lock still stands for this server: it exists, names this server, and the
    process it names (the launcher while the server loads, then the run) is alive."""
    try:
        held = json.loads(lock.read_text())
        pid = int(held["pid"])
    except FileNotFoundError:
        return False                     # job over (the launcher stops its server before this)
    except (ValueError, KeyError, json.JSONDecodeError):
        return True                      # mid-write: look again
    if held.get("server_pid") != server_pid:
        return False                     # a later launcher took the job over with its own server
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False


def watch_server(lock: Path, server_pid: int, poll: float = 15.0) -> None:
    """The watchdog's loop: stop the server once the lock no longer stands for it."""
    while _is_server(server_pid):
        if not _lock_vouches(lock, server_pid):
            stop_server(server_pid)
            return
        time.sleep(poll)


def start_server(job: Job, gpu: str, slot: int, spec: ServerSpec, log_dir: Path, *, timeout: float,
                 poll: float = 5.0) -> tuple[subprocess.Popen, str]:
    """Start the job's server and wait until it serves ``spec``'s snapshot; returns it and its URL."""
    if not spec.model_path.is_dir():
        raise LaunchError(f"{spec.model_path} is missing: fetch and pin the backbone first (check_backbone.py)",
                          retryable=False)
    port = free_port(slot)
    url = f"http://127.0.0.1:{port}"
    log = open(log_dir / f"{job.name}.vllm.log", "a")
    process = subprocess.Popen(server_command(spec, port), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, start_new_session=True)
    log.close()
    lock = lock_path(job)
    atomic_write_text(lock, json.dumps({"pid": os.getpid(), "gpu": gpu, "started": time.time(),
                                        "server_pid": process.pid, "server_url": url}))
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--watch-server", str(lock), str(process.pid)],
                     cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise LaunchError(f"the vLLM server exited with {process.returncode} before serving")
        root = served_root(url)
        if root is not None:
            if Path(root).resolve() != spec.model_path.resolve():      # data/models may be a symlink
                stop_server(process.pid)
                raise LaunchError(f"{url} serves {root}, not {spec.model_path}")
            return process, url
        time.sleep(poll)
    stop_server(process.pid)
    raise LaunchError(f"the vLLM server did not serve within {timeout:.0f} s")


def run_chain(chain: list[Job], gpu: str, args: argparse.Namespace, failures: list[str], slot: int = 0,
              servers: dict[str, ServerSpec] | None = None) -> None:
    """Run a chain on one slot; ``servers`` (backbone -> spec) gives each job a scoring server.
    With ``--stop-after`` a study job succeeds once that phase is done, and federated phases wait."""
    stop_after = getattr(args, "stop_after", None)
    for job in chain:
        state = status(job)
        if state == "done":
            _log(f"[gpu {gpu}] {job.name}: done, skipped")
            continue
        if stop_after is not None and job.kind == "federated":
            _log(f"[gpu {gpu}] {job.name}: not run (--stop-after {stop_after})")
            continue
        if stop_after is not None and phase_done(job, stop_after):
            _log(f"[gpu {gpu}] {job.name}: {stop_after} already done, skipped")
            continue
        if state == "running":
            _log(f"[gpu {gpu}] {job.name}: running under another launcher; chain left to it")
            return
        logs = args.results_root / args.run_mode / "launcher"
        logs.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
        server, lock = None, {}
        if servers is not None:
            _log(f"[gpu {gpu}] {job.name}: starting its vLLM server")
            # After a container restart the card may still be held by others' jobs (or ours may be
            # loading): wait and retry rather than give the slot up (vllm_retry_minutes).
            give_up = time.time() + 60 * float(getattr(args, "vllm_retry_minutes", 0.0))
            every = float(getattr(args, "vllm_retry_every", 300.0))
            attempt = 0
            while True:
                attempt += 1
                try:
                    server, url = start_server(job, gpu, slot, servers[job.backbone], logs,
                                               timeout=args.vllm_start_timeout)
                    break
                except LaunchError as exc:
                    lock_path(job).unlink(missing_ok=True)
                    if exc.retryable and time.time() + every <= give_up:
                        _log(f"[gpu {gpu}] {job.name}: vLLM server did not start (attempt {attempt}: {exc}); "
                             f"retrying in {every:.0f} s")
                        time.sleep(every)
                        continue
                    failures.append(f"{job.name} (vLLM server: {exc})")
                    _log(f"[gpu {gpu}] {job.name}: FAILED, vLLM server: {exc} (attempt {attempt}); see "
                         f"{logs / (job.name + '.vllm.log')}; chain stopped")
                    return
            env["AMAUN_VLLM_URL"] = url
            lock = {"server_pid": server.pid, "server_url": url}
            _log(f"[gpu {gpu}] {job.name}: vLLM server {url} (pid {server.pid})")
        code: int | None = None
        try:
            cmd = command(job, config=args.config, run_mode=args.run_mode, results_root=args.results_root,
                          python=args.python, state=state, stop_after=stop_after)
            _log(f"[gpu {gpu}] {job.name}: start ({state}) {' '.join(cmd[1:])}")
            with open(logs / f"{job.name}.log", "a") as log:
                process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
                atomic_write_text(lock_path(job), json.dumps({"pid": process.pid, "gpu": gpu,
                                                              "started": time.time(), **lock}))
                code = process.wait()
        finally:
            if server is not None:
                stop_server(server.pid)
                server.wait()
            # Never leave a lock naming this (live) launcher behind, even if the job failed to start.
            lock_path(job).unlink(missing_ok=True)
        finished = status(job) == "done" or (stop_after is not None and phase_done(job, stop_after))
        if code != 0 or not finished:
            failures.append(f"{job.name} (exit {code}, status {status(job)})")
            _log(f"[gpu {gpu}] {job.name}: FAILED (exit {code}); see {logs / (job.name + '.log')}; chain stopped")
            return                 # a federated phase needs its study
        summary = job.run_dir / "decision_study" / ("summary.json" if job.kind == "study" else "federated_summary.json")
        recorded = json.loads(summary.read_text())
        problems = {k: len(recorded.get(k) or []) for k in ("failures", "skipped") if recorded.get(k)}
        stopped = f" (stopped after {recorded['stopped_after']})" if recorded.get("stopped_after") else ""
        _log(f"[gpu {gpu}] {job.name}: done{stopped}" + (f"; recorded {problems} (see {summary})" if problems else ""))


def main() -> int:
    if sys.argv[1:2] == ["--watch-server"]:          # the watchdog start_server spawns
        watch_server(Path(sys.argv[2]), int(sys.argv[3]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", nargs="+", required=True, help="one slot per entry, e.g. 0 1 (or 0 0 1)")
    parser.add_argument("--config", default="configs/experiments/study2.yaml")
    parser.add_argument("--run-mode", default="actual")
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), help="in queue order")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and each job's status, run nothing")
    parser.add_argument("--vllm-share", type=float, default=0.35,
                        help="each scoring server's share of its GPU (D-034: 0.35; less for two slots on one GPU)")
    parser.add_argument("--vllm-start-timeout", type=float, default=1800.0,
                        help="seconds a scoring server may take to load before its job fails")
    parser.add_argument("--vllm-retry-minutes", type=float, default=120.0,
                        help="keep retrying a scoring server that does not start (e.g. its share of the card is "
                             "held right after a container restart) for this long before failing the job")
    parser.add_argument("--vllm-retry-every", type=float, default=300.0, help="seconds between those retries")
    parser.add_argument("--stop-after", choices=("P0", "P1", "P2", "P3", "P4", "P5", "P6"), default=None,
                        help="end each study once this phase is done (P0: preflight and time projection); "
                             "federated phases wait; launching again without it resumes the runs")
    parser.add_argument("--first-slot", type=int, default=0,
                        help="number of this launcher's first slot (its servers' port range), so two "
                             "launchers on one host, one per GPU, never pick the same port")
    args = parser.parse_args()
    if not args.results_root.is_absolute():
        args.results_root = ROOT / args.results_root

    from amaun.config import load_config, resolve
    from amaun.continual.study2 import Study2Config
    raw = load_config(ROOT / args.config, config_root=ROOT / "configs")
    resolved = resolve(raw, run_mode=args.run_mode, device="cpu")
    registered = Study2Config.from_config(resolved.section("study2"))
    items = plan(args.results_root, args.run_mode, resolved.experiment_id, backbones=args.backbones,
                 seeds=args.seeds, seeds_by_backbone=registered.seeds_by_backbone,
                 federated_seeds=registered.federated_seeds)
    for chain in items:
        print("  " + "  ->  ".join(f"{job.name} [{status(job)}]" for job in chain))
    servers = None
    if str(resolved.get("evaluation.backend", "hf")) == "vllm":
        servers = {chain[0].backbone: server_spec(raw, chain[0].backbone, args.run_mode, args.vllm_share)
                   for chain in items}
        for backbone, spec in servers.items():
            present = "" if spec.model_path.is_dir() else "  [MISSING: fetch it first]"
            print(f"  vLLM server for {backbone}: {' '.join(server_command(spec, VLLM_BASE_PORT)[1:])}{present}")
    if args.dry_run:
        return 0

    work: queue.Queue = queue.Queue()
    for chain in items:
        work.put(chain)
    failures: list[str] = []

    def slot(gpu: str, index: int) -> None:
        while True:
            try:
                chain = work.get_nowait()
            except queue.Empty:
                return
            run_chain(chain, gpu, args, failures, slot=args.first_slot + index, servers=servers)

    threads = [threading.Thread(target=slot, args=(gpu, index), daemon=False) for index, gpu in enumerate(args.gpus)]
    for i, thread in enumerate(threads):
        thread.start()
        time.sleep(5 if i < len(threads) - 1 else 0)     # stagger the first loads
    for thread in threads:
        thread.join()
    _log(f"queue finished; failures: {failures or 'none'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
