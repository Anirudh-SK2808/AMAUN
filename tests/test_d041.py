"""D-041: the out-of-memory retry waits up to 8 hours and covers Phases 5 and 6; a Phase 6 stream's
checkpointed state is a copy as of its last finished step."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from amaun.baselines.continual_lora import run_baseline_stream
from amaun.continual import full_study
from amaun.continual.full_study import FullStudy
from amaun.continual.sequential_stream import run_stream
from amaun.continual.study2 import Study2


@pytest.fixture(autouse=True)
def no_cleanup(monkeypatch):
    monkeypatch.setattr(full_study, "cleanup", lambda device, **kw: None)


def test_registered_wait_outlasts_the_longest_hold_seen():
    # 2026-12-20: another user's job held GPU 1 from about 09:17 to past 10:40, beyond D-040's 30 minutes.
    assert full_study.OOM_RETRY_WAIT_SECONDS == 180.0
    assert full_study.OOM_RETRY_ATTEMPTS == 160
    assert full_study.OOM_RETRY_ATTEMPTS * full_study.OOM_RETRY_WAIT_SECONDS == 8 * 3600


def test_phase5_and_phase6_units_retry():
    assert "retry_oom=True" in inspect.getsource(FullStudy.phase5_evaluation)       # each task
    assert "retry_oom=True" in inspect.getsource(FullStudy.phase5_task)             # each option
    assert "retry_oom=True" in inspect.getsource(FullStudy.phase6_stream)
    study2_streams = inspect.getsource(Study2.phase6_stream)
    assert study2_streams.count("retry_oom=True") == 2                              # streams and baselines


def test_phases_1_and_7_and_federated_do_not_retry():
    for method in (FullStudy.phase1_seeds, FullStudy.phase7_audit, Study2.phase_federated):
        assert "retry_oom" not in inspect.getsource(method), method.__qualname__


class _Ckpt:
    def __init__(self):
        self.state, self.saved = {"units": {}}, {}

    def has_unit(self, key):
        return key in self.saved

    def unit(self, key):
        return self.saved.get(key)

    def save_unit(self, key, result, elapsed):
        self.saved[key] = result


def _study():
    return SimpleNamespace(ckpt=_Ckpt(), backbone=SimpleNamespace(device="cuda"), _elapsed=lambda: 0.0)


def test_a_retried_task_reads_back_its_finished_inner_units(monkeypatch):
    monkeypatch.setattr(full_study, "OOM_RETRY_WAIT_SECONDS", 0.0)
    # A Phase 5 task: the temporary adapter is a unit of its own; a later step runs out of memory once.
    study, calls = _study(), {"train": 0, "score": 0}

    def train():
        calls["train"] += 1
        return {"adapter": "temp-x"}

    def task():
        temp = FullStudy._unit(study, "P5:train:x", train)
        calls["score"] += 1
        if calls["score"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory.")
        return {"temp": temp["adapter"]}

    assert FullStudy._unit(study, "P5:x", task, retry_oom=True) == {"temp": "temp-x"}
    assert calls == {"train": 1, "score": 2}
    assert study.ckpt.state["oom_retries"] == {"P5:x": 1}


@pytest.mark.parametrize("function", [run_stream, run_baseline_stream])
def test_stream_state_is_checkpointed_as_a_copy(function):
    # The step edits ``state`` in place; the checkpoint (saved mid-step by cached measurements, and read
    # by a retry) must hold the state as of the last finished step, not the half-finished one.
    source = inspect.getsource(function)
    assert "state = copy.deepcopy(study.ckpt.unit(state_key))" in source
    assert "study.ckpt.save_unit(state_key, copy.deepcopy(state)" in source
    assert "save_unit(state_key, state," not in source
