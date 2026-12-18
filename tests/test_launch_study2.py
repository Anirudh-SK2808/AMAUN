"""scripts/launch_study2.py: queue order, restart safety (skip done, resume unfinished, never a second copy),
and each job's own vLLM scoring server (started, checked, handed to the run, stopped; never orphaned)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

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
    # The job's own run script, started before its lock was written: running.
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "scripts/run_study2.py"])
    try:
        time.sleep(0.5)
        _write(launch.lock_path(job), {"pid": owner.pid, "started": time.time()})
        assert launch.status(job) == "running"
        # The same PID, but the process started after the lock was written (a later boot's): stale.
        _write(launch.lock_path(job), {"pid": owner.pid, "started": time.time() - 3600})
        assert launch.status(job) == "new"
    finally:
        owner.kill()
        owner.wait()
    # A live PID that is another program now (after a container restart PIDs start again from 1).
    _write(launch.lock_path(job), {"pid": os.getpid(), "started": time.time()})
    assert launch.status(job) == "new"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    _write(launch.lock_path(job), {"pid": dead.pid})
    assert launch.status(job) == "new"


def test_the_relaunch_script_is_valid_bash():
    script = ROOT / "scripts" / "relaunch_study2.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    text = script.read_text()
    assert "--vllm-retry-minutes" in text and "stale-locks" in text and "client-*" in text


def test_dry_run_prints_the_plan(tmp_path: Path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "launch_study2.py"), "--gpus", "0", "1",
                           "--results-root", str(tmp_path), "--dry-run"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.strip().splitlines() if "vLLM server for" not in line]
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


# --------------------------------------------------------------------------------------
# Scoring servers (C6): a stand-in for `vllm serve` that answers /v1/models with a root
# --------------------------------------------------------------------------------------

FAKE_SERVER = textwrap.dedent("""
    import http.server, json, sys, time
    root, port, delay, code = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    time.sleep(delay)
    if code:
        sys.exit(code)
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "base", "root": root}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a):
            pass
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
""")


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    """Point the launcher at the stand-in; ``settings`` sets what it serves, its delay and exit code."""
    script = tmp_path / "fake_vllm_server.py"            # "vllm" in the command line, as the real one
    script.write_text(FAKE_SERVER)
    settings = {"root": None, "delay": 0.0, "code": 0}

    def command(spec, port):
        return [sys.executable, str(script), settings["root"] or str(spec.model_path), str(port),
                str(settings["delay"]), str(settings["code"])]

    monkeypatch.setattr(launch, "server_command", command)
    return settings


def _spec(tmp_path: Path):
    snapshot = tmp_path / "models" / "models--google--gemma-4-E4B-it" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    return launch.ServerSpec(snapshot, "abc123", 0.35)


def _in_slot(url: str, slot: int) -> bool:
    first = launch.VLLM_BASE_PORT + launch.VLLM_PORTS_PER_SLOT * slot
    return int(url.rsplit(":", 1)[1]) in range(first, first + launch.VLLM_PORTS_PER_SLOT)


def _gone(pid: int, wait: float = 10.0) -> bool:
    deadline = time.time() + wait
    while time.time() < deadline:
        if not launch._is_server(pid):
            return True
        time.sleep(0.2)
    return False


def test_free_port_skips_a_port_in_use():
    import socket
    first = launch.VLLM_BASE_PORT + launch.VLLM_PORTS_PER_SLOT * 41
    with socket.socket() as held:
        held.bind(("127.0.0.1", first))
        held.listen()
        assert launch.free_port(41) == first + 1


def test_server_serves_its_snapshot_then_stops(tmp_path, fake_server):
    spec = _spec(tmp_path)
    job = launch.plan(tmp_path, "actual", "study2")[3][0]
    launch.lock_path(job).parent.mkdir(parents=True)
    process, url = launch.start_server(job, "0", 42, spec, tmp_path, timeout=30, poll=0.2)
    try:
        assert _in_slot(url, 42)            # the slot's own range (a port held by anything else is skipped)
        assert launch.served_root(url) == str(spec.model_path)
        assert json.loads(launch.lock_path(job).read_text())["server_pid"] == process.pid
    finally:
        launch.stop_server(process.pid, grace=5)
    assert _gone(process.pid)


def test_a_server_serving_another_model_or_dying_is_refused(tmp_path, fake_server):
    spec = _spec(tmp_path)
    job = launch.plan(tmp_path, "actual", "study2")[3][0]
    launch.lock_path(job).parent.mkdir(parents=True)
    fake_server["root"] = str(tmp_path / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / "abc123")
    with pytest.raises(launch.LaunchError, match="serves"):
        launch.start_server(job, "0", 43, spec, tmp_path, timeout=30, poll=0.2)
    fake_server.update(root=None, code=3)
    with pytest.raises(launch.LaunchError, match="exited with 3"):
        launch.start_server(job, "0", 43, spec, tmp_path, timeout=30, poll=0.2)
    with pytest.raises(launch.LaunchError, match="missing"):
        launch.start_server(job, "0", 43, launch.ServerSpec(tmp_path / "none", "x", 0.35), tmp_path, timeout=30)


def test_watchdog_stops_the_server_once_the_lock_no_longer_stands_for_it(tmp_path, fake_server):
    spec = _spec(tmp_path)
    lock = tmp_path / "job.lock"
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    for case in ("owner gone", "taken over", "lock gone"):
        server = subprocess.Popen(launch.server_command(spec, launch.free_port(44)), start_new_session=True)
        try:
            lock.write_text(json.dumps({"pid": os.getpid(), "server_pid": server.pid}))   # stands for it
            watcher = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "launch_study2.py"),
                                        "--watch-server", str(lock), str(server.pid)])
            time.sleep(1.5)
            assert watcher.poll() is None and launch._is_server(server.pid), case
            watcher.kill()
            watcher.wait()
            if case == "owner gone":
                lock.write_text(json.dumps({"pid": dead.pid, "server_pid": server.pid}))
            elif case == "taken over":
                lock.write_text(json.dumps({"pid": os.getpid(), "server_pid": server.pid + 1}))
            else:
                lock.unlink()
            launch.watch_server(lock, server.pid, poll=0.1)
            server.wait(timeout=10)
        finally:
            launch.stop_server(server.pid, grace=2)


FAKE_RUN = textwrap.dedent("""
    import json, os, sys, pathlib
    out, run_dir, lock = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
    held = json.loads(lock.read_text())
    pathlib.Path(out).write_text(json.dumps({"url": os.environ.get("AMAUN_VLLM_URL"),
                                             "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "lock": held}))
    ds = run_dir / "decision_study"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "summary.json").write_text(json.dumps({"P7": {}, "failures": []}))
""")


def test_run_chain_hands_the_job_its_server_and_stops_it_after(tmp_path, fake_server, monkeypatch):
    spec = _spec(tmp_path)
    job = launch.plan(tmp_path, "actual", "study2")[3][0]
    run, out = tmp_path / "fake_run.py", tmp_path / "seen.json"
    run.write_text(FAKE_RUN)

    def command(job, **_):
        return [sys.executable, str(run), str(out), str(job.run_dir), str(launch.lock_path(job))]

    monkeypatch.setattr(launch, "command", command)
    args = argparse.Namespace(config="c.yaml", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=30)
    failures: list[str] = []
    launch.run_chain([job], "7", args, failures, slot=45, servers={job.backbone: spec})
    seen = json.loads(out.read_text())
    assert failures == []
    assert _in_slot(seen["url"], 45) and seen["gpu"] == "7"
    assert seen["lock"]["server_url"] == seen["url"] and seen["lock"]["pid"] != os.getpid()
    assert _gone(seen["lock"]["server_pid"]) and not launch.lock_path(job).exists()
    # Without servers (backend hf) nothing is started and the run gets no address.
    (job.run_dir / "decision_study" / "summary.json").unlink()
    launch.run_chain([job], "7", args, [], slot=45, servers=None)
    assert json.loads(out.read_text())["url"] is None


def test_a_server_that_does_not_start_fails_the_job_and_stops_the_chain(tmp_path, fake_server, monkeypatch):
    spec = _spec(tmp_path)
    study, federated = launch.plan(tmp_path, "actual", "study2")[6]
    monkeypatch.setattr(launch, "command", lambda job, **_: pytest.fail("no job may start without its server"))
    fake_server["code"] = 1
    args = argparse.Namespace(config="c.yaml", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=30)
    failures: list[str] = []
    launch.run_chain([study, federated], "0", args, failures, slot=46, servers={study.backbone: spec})
    assert len(failures) == 1 and "vLLM server" in failures[0] and not launch.lock_path(study).exists()


def test_dry_run_lists_each_backbones_server_when_vllm_scores(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "launch_study2.py"), "--gpus", "0", "1",
                           "--results-root", str(tmp_path), "--dry-run"], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    servers = [line for line in done.stdout.splitlines() if "vLLM server for" in line]
    assert [line.split()[3].rstrip(":") for line in servers] == list(launch.BACKBONES)
    assert all("/snapshots/" in line and " 8100 0.35" in line for line in servers)


# --------------------------------------------------------------------------------------
# --stop-after: Phase 0 (the time projection) for every run before any training
# --------------------------------------------------------------------------------------

STOPPED_RUN = textwrap.dedent("""
    import json, sys, pathlib
    run_dir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.write_text(json.dumps(sys.argv[3:]))
    ds = run_dir / "decision_study"
    (ds / "checkpoint").mkdir(parents=True, exist_ok=True)
    (ds / "checkpoint" / "state.json").write_text(json.dumps({"phases": {"P0": "done"}}))
    (ds / "summary.json").write_text(json.dumps({"P0": {"ok": True}, "stopped_after": "P0", "failures": []}))
""")


def test_stop_after_is_passed_to_studies_only(tmp_path):
    study, federated = launch.plan(tmp_path, "actual", "study2")[6]
    cmd = launch.command(study, config="c.yaml", run_mode="actual", results_root=tmp_path, python="py",
                         stop_after="P0")
    assert cmd[-2:] == ["--stop-after", "P0"]
    assert "--stop-after" not in launch.command(federated, config="c.yaml", run_mode="actual",
                                                results_root=tmp_path, python="py", stop_after="P0")
    assert "--stop-after" not in launch.command(study, config="c.yaml", run_mode="actual", results_root=tmp_path,
                                                python="py")


def test_a_study_stopped_after_p0_succeeds_and_its_federated_phase_waits(tmp_path, monkeypatch):
    study, federated = launch.plan(tmp_path, "actual", "study2")[6]
    run, out = tmp_path / "stopped_run.py", tmp_path / "argv.json"
    run.write_text(STOPPED_RUN)
    started, real_command = [], launch.command

    def command(job, **kw):
        started.append(job.name)
        return [sys.executable, str(run), str(job.run_dir), str(out), "--stop-after", kw["stop_after"]]

    monkeypatch.setattr(launch, "command", command)
    args = argparse.Namespace(config="c.yaml", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=30, stop_after="P0")
    failures: list[str] = []
    launch.run_chain([study, federated], "0", args, failures)
    assert failures == [] and started == [study.name]                    # federated not started
    assert launch.phase_done(study, "P0") and launch.status(study) == "resume"
    launch.run_chain([study, federated], "0", args, failures)          # P0 done: nothing to start again
    assert started == [study.name] and failures == []
    # Without --stop-after the same job is resumed (Phase 1 on), as any unfinished run.
    assert "--resume" in real_command(study, config="c.yaml", run_mode="actual", results_root=tmp_path, python="py")


def test_first_slot_moves_a_second_launchers_ports():
    assert launch.free_port(47) >= launch.VLLM_BASE_PORT + 470


# --------------------------------------------------------------------------------------
# After a container restart: wait for the card instead of giving the slot up
# --------------------------------------------------------------------------------------

def test_a_server_that_fails_its_first_start_is_retried_then_the_job_runs(tmp_path, monkeypatch):
    spec = _spec(tmp_path)
    job = launch.plan(tmp_path, "actual", "study2")[3][0]
    fake = tmp_path / "fake_vllm_server.py"
    fake.write_text(FAKE_SERVER)
    flag = tmp_path / "fail-once"
    flag.write_text("1")
    wrapper = tmp_path / "fake_vllm_wrapper.py"
    wrapper.write_text(textwrap.dedent(f"""
        import os, sys, pathlib
        flag = pathlib.Path({str(flag)!r})
        if flag.exists():
            flag.unlink(); sys.exit(1)            # the card is still held: vLLM exits
        os.execv(sys.executable, [sys.executable, {str(fake)!r}, *sys.argv[1:]])
    """))
    monkeypatch.setattr(launch, "server_command", lambda spec, port: [sys.executable, str(wrapper), str(spec.model_path),
                                                                      str(port), "0", "0"])
    run, out = tmp_path / "fake_run.py", tmp_path / "seen.json"
    run.write_text(FAKE_RUN)
    monkeypatch.setattr(launch, "command", lambda job, **_: [sys.executable, str(run), str(out), str(job.run_dir),
                                                            str(launch.lock_path(job))])
    args = argparse.Namespace(config="c.yaml", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=30, vllm_retry_minutes=1.0, vllm_retry_every=0.2)
    failures: list[str] = []
    launch.run_chain([job], "0", args, failures, slot=48, servers={job.backbone: spec})
    assert failures == [] and not flag.exists()
    assert _in_slot(json.loads(out.read_text())["url"], 48)


def test_a_missing_snapshot_is_not_retried(tmp_path, fake_server, monkeypatch):
    job = launch.plan(tmp_path, "actual", "study2")[3][0]
    monkeypatch.setattr(launch, "command", lambda job, **_: pytest.fail("no job may start without its server"))
    args = argparse.Namespace(config="c.yaml", run_mode="actual", results_root=tmp_path, python=sys.executable,
                              vllm_start_timeout=30, vllm_retry_minutes=60.0, vllm_retry_every=30.0)
    failures: list[str] = []
    start = time.time()
    launch.run_chain([job], "0", args, failures, slot=49,
                     servers={job.backbone: launch.ServerSpec(tmp_path / "absent", "x", 0.5)})
    assert len(failures) == 1 and "missing" in failures[0] and time.time() - start < 10
