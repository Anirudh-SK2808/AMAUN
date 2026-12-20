"""D-040: a Phase 2 or Phase 3 unit that runs out of GPU memory waits and runs again instead of failing."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from amaun.continual import full_study
from amaun.continual.full_study import FullStudy, compute_with_oom_retry, is_cuda_oom
from amaun.continual.study2 import Study2


class _Flaky:
    """Raises ``error`` on the first ``failures`` calls, then returns ``result``."""

    def __init__(self, failures: int, error: Exception, result="ok"):
        self.failures, self.error, self.result, self.calls = failures, error, result, 0

    def __call__(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return self.result


@pytest.fixture
def cleanups(monkeypatch):
    calls = []
    monkeypatch.setattr(full_study, "cleanup", lambda device, **kw: calls.append((device, kw)))
    return calls


def test_out_of_memory_is_recognised():
    assert is_cuda_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.12 GiB."))
    assert is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 590.00 MiB."))
    assert not is_cuda_oom(RuntimeError("shape mismatch"))
    assert not is_cuda_oom(ValueError("out of memory"))


def test_retries_after_out_of_memory_then_returns(cleanups):
    sleeps = []
    flaky = _Flaky(3, torch.OutOfMemoryError("CUDA out of memory."))
    result, retries = compute_with_oom_retry("P3:a->b", flaky, "cuda", attempts=10, wait=5, sleep=sleeps.append)
    assert (result, retries, flaky.calls) == ("ok", 3, 4)
    assert sleeps == [5, 5, 5]
    # Garbage is collected between attempts, but the cache the run holds is not released.
    assert cleanups == [("cuda", {})] * 3


def test_other_errors_propagate_at_once(cleanups):
    sleeps = []
    flaky = _Flaky(1, KeyError("seed-sum"))
    with pytest.raises(KeyError):
        compute_with_oom_retry("P3:a->b", flaky, "cuda", attempts=10, wait=5, sleep=sleeps.append)
    assert flaky.calls == 1 and sleeps == [] and cleanups == []


def test_gives_up_after_the_last_attempt(cleanups):
    sleeps = []
    flaky = _Flaky(99, RuntimeError("CUDA out of memory."))
    with pytest.raises(RuntimeError, match="out of memory"):
        compute_with_oom_retry("P3:a->b", flaky, "cuda", attempts=2, wait=1, sleep=sleeps.append)
    assert flaky.calls == 3 and sleeps == [1, 1]


class _Ckpt:
    def __init__(self):
        self.state, self.saved = {"units": {}}, {}

    def has_unit(self, key):
        return key in self.saved

    def unit(self, key):
        return self.saved[key]

    def save_unit(self, key, result, elapsed):
        self.saved[key] = result


def _study():
    return SimpleNamespace(ckpt=_Ckpt(), backbone=SimpleNamespace(device="cuda"), _elapsed=lambda: 0.0)


def test_unit_records_its_retries_and_saves_once(monkeypatch, cleanups):
    monkeypatch.setattr(full_study, "OOM_RETRY_WAIT_SECONDS", 0.0)
    study = _study()
    flaky = _Flaky(2, torch.OutOfMemoryError("CUDA out of memory."), result={"beneficial": True})
    assert FullStudy._unit(study, "P3:a->b", flaky, retry_oom=True) == {"beneficial": True}
    assert study.ckpt.saved == {"P3:a->b": {"beneficial": True}}
    assert study.ckpt.state["oom_retries"] == {"P3:a->b": 2}
    # A stored unit is returned without computing again.
    assert FullStudy._unit(study, "P3:a->b", flaky, retry_oom=True) == {"beneficial": True}
    assert flaky.calls == 3


def test_unit_without_the_flag_fails_as_before(cleanups):
    study = _study()
    flaky = _Flaky(1, torch.OutOfMemoryError("CUDA out of memory."))
    with pytest.raises(torch.OutOfMemoryError):
        FullStudy._unit(study, "P5:x", flaky)
    assert flaky.calls == 1 and "oom_retries" not in study.ckpt.state and study.ckpt.saved == {}


def test_phase2_and_phase3_units_retry():
    # Phase 2's grid, Phase 3's pairs and Study 2's fused-host pairs.  D-041 adds Phases 5 and 6
    # (tests/test_d041.py), and holds the registered wait.
    assert "retry_oom=True" in inspect.getsource(FullStudy.phase2_fusion_selection)
    assert "retry_oom=True" in inspect.getsource(FullStudy.phase3_supervision)
    assert "retry_oom=True" in inspect.getsource(Study2.phase3_supervision)
