"""Atomic file writes: a file a resumed run reads back is either the old one or the new one, never torn.

The run host restarts its container every odd date (~06:20 IST) and every process dies wherever it
is; a resumed run reads back adapters, their metadata, the repository index, the frozen Phase 4
models and every ``decision_study`` JSON.  Each is written to a temporary file in the same directory
and moved over the target with ``os.replace`` (atomic on one filesystem), after an ``fsync``, as
``StudyCheckpoint`` writes ``state.json``.  The bytes written are unchanged.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def _temporary(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def _fsync(path: Path) -> None:
    """Flush ``path`` (a file or a directory) to the disk; a no-op where the platform refuses."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


@contextmanager
def atomic_open(path: str | Path, mode: str = "w") -> Iterator[Any]:
    """``open(path, mode)`` whose result appears at ``path`` only once the block finishes."""
    path = Path(path)
    tmp = _temporary(path)
    try:
        with tmp.open(mode) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())        # on the disk before the rename (a host crash, not only a restart)
        os.replace(tmp, path)
        _fsync(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_text(path: str | Path, text: str) -> None:
    with atomic_open(path, "w") as handle:
        handle.write(text)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    """``torch.save(obj, path)``, atomically.  ``torch.save`` names the archive's top folder after the
    file's stem, so the file is written under its own name in a temporary folder beside the target
    (same filesystem) and then moved: the bytes equal a direct ``torch.save`` to ``path``."""
    import shutil

    import torch

    path = Path(path)
    folder = path.with_name(f".{path.name}.tmpdir-{os.getpid()}")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(obj, folder / path.name)
        _fsync(folder / path.name)
        os.replace(folder / path.name, path)
        _fsync(path.parent)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
