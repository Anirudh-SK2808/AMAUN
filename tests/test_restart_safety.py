"""The run host restarts its container every odd date and kills every process wherever it is: a
file a resumed run reads back is the old one or the new one, never torn (amaun.utils.atomic)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from amaun.adapters.delta import AdapterDelta
from amaun.utils import atomic
from amaun.utils.atomic import atomic_open, atomic_torch_save, atomic_write_text
from tests.conftest import make_delta


def test_atomic_writes_give_the_same_bytes(tmp_path: Path):
    payload = {"a": torch.arange(10, dtype=torch.float32), "b": [1, 2, 3]}
    (tmp_path / "plain").mkdir(), (tmp_path / "atomic").mkdir()
    torch.save(payload, tmp_path / "plain" / "delta.pt")          # torch names the archive after the stem,
    atomic_torch_save(payload, tmp_path / "atomic" / "delta.pt")  # so compare files of the same name
    assert (tmp_path / "plain" / "delta.pt").read_bytes() == (tmp_path / "atomic" / "delta.pt").read_bytes()
    atomic_write_text(tmp_path / "x.json", '{"k": 1}\n')
    assert (tmp_path / "x.json").read_text() == '{"k": 1}\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == ["atomic", "plain", "x.json"]           # no temporaries
    assert [p.name for p in (tmp_path / "atomic").iterdir()] == ["delta.pt"]


def test_a_write_killed_midway_leaves_the_previous_file(tmp_path: Path, monkeypatch):
    path = tmp_path / "seed-sum" / "delta.pt"
    first, second = make_delta(1, "seed-sum"), make_delta(2, "seed-sum")
    first.save(path)

    def dies_midway(obj, target):
        Path(target).write_bytes(b"PK\x03\x04 partial")   # some bytes reach the disk, then the process dies
        raise KeyboardInterrupt("container restart")

    monkeypatch.setattr(torch, "save", dies_midway)
    with pytest.raises(KeyboardInterrupt):
        second.save(path)
    monkeypatch.undo()
    assert AdapterDelta.load(path).content_hash() == first.content_hash()
    assert [p.name for p in path.parent.iterdir()] == ["delta.pt"]

    with pytest.raises(RuntimeError):
        with atomic_open(tmp_path / "state.json") as handle:
            handle.write('{"half": ')
            raise RuntimeError("killed")
    assert not (tmp_path / "state.json").exists() and not list(tmp_path.glob(".state.json.tmp-*"))


def test_every_file_a_resume_reads_back_is_written_atomically():
    root = Path(__file__).resolve().parents[1] / "src" / "amaun"
    sources = {
        "adapters/delta.py": "atomic_torch_save(payload, path)",
        "adapters/metadata.py": "with atomic_open(path) as handle:",
        "adapters/repository.py": "with atomic_open(path) as handle:",
        "features/normalizer.py": "with atomic_open(path) as handle:",
        "manager/reuse_gate.py": "atomic_write_text(path,",
        "manager/utility_network.py": "atomic_torch_save(",
        "utils/tracking.py": "with atomic_open(target) as handle:",
        "continual/full_study.py": 'atomic_write_text(paths / "fixed_rule_threshold.json"',
        "baselines/continual_lora.py": "atomic_torch_save(bases, method_file[1])",
    }
    for name, marker in sources.items():
        text = (root / name).read_text()
        assert marker in text, name
    assert "torch.save(" not in (root / "adapters/delta.py").read_text().replace("atomic_torch_save(", "")
