"""D-042: switch a STOPPED Study 2 run to another fuse step in place, keeping everything still valid.

A resume refuses a run whose checkpoint was written under another config hash.  The fuse step changes
only Phase 4's model and the decisions taken from it; Phases 0-3, Phase 5's measured options and the
streams of policies that never use it stay valid.  This module checks that the new config differs from
the run's only in the fuse-step keys, archives the outputs a rerun would overwrite, removes exactly the
checkpoint entries the new step changes, and records the change in the checkpoint.  The run then
continues with ``run_study2.py --resume`` under the new config.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from amaun.errors import PreconditionError
from amaun.utils.atomic import atomic_write_text

PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")
#: The only config keys a switch may change (at the top level or under ``run_mode_overrides.<mode>``).
ALLOWED_KEYS = ("full_study.fuse_step", "full_study.sample_step", "full_study.policies")
#: Study 2 stream units of the policies whose fuse step D-042 replaces: ``P6:<order>_<policy>_<cap>``.
SAMPLE_STREAM = re.compile(r"^P6:.+_(amaun_train_first|amaun_v2|amaun)_(no_cap|cap_\d+)(:state)?$")
#: A Phase 5 task's own unit (its decisions and scoring); its options and temporary adapter are kept.
P5_TASK = re.compile(r"^P5:[^:]+$")


def config_diff(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Dotted paths at which two raw configs differ (dicts recursively; anything else compared whole)."""
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        out: list[str] = []
        for key in sorted(set(old) | set(new), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in old or key not in new:
                out.append(path)
            else:
                out += config_diff(old[key], new[key], path)
        return out
    return [] if old == new else [prefix]


def allowed(path: str) -> bool:
    """A changed path is allowed if it is, or lies under, a fuse-step key (top level or a run-mode override)."""
    padded = f".{path}."
    return any(f".{key}." in padded for key in ALLOWED_KEYS)


@dataclass
class SwitchPlan:
    run_root: str
    old_hash: str
    new_hash: str
    changed_keys: list[str]
    redo_from: str
    reset_phases: list[str]
    removed_units: list[str]
    kept_unit_count: int
    archive_dir: str | None = None
    applied_utc: str | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _paths(run_root: Path) -> tuple[Path, Path]:
    state = run_root / "decision_study" / "checkpoint" / "state.json"
    used = run_root / "config_used.json"
    if not state.exists():
        raise PreconditionError(f"no checkpoint at {state}")
    if not used.exists():
        raise PreconditionError(f"no config_used.json at {used}")
    return state, used


def plan_switch(run_root: Path | str, new_cfg: Any, *, redo_from: str = "P4") -> SwitchPlan:
    """What switching ``run_root`` to ``new_cfg`` would do; raises if the switch is not allowed."""
    if redo_from not in ("P4", "P5", "P6"):
        raise PreconditionError(f"redo_from must be P4, P5 or P6 (Phases 0-3 do not depend on the fuse step), not {redo_from}")
    run_root = Path(run_root)
    state_path, used_path = _paths(run_root)
    state = json.loads(state_path.read_text())
    used = json.loads(used_path.read_text())
    old_hash = state.get("config_hash")
    if old_hash != used.get("config_hash"):
        raise PreconditionError("the checkpoint and config_used.json disagree on the config hash; resolve that first")
    for name, have, want in (("experiment_id", used.get("experiment_id"), new_cfg.experiment_id),
                             ("seed", used.get("seed"), new_cfg.seed),
                             ("run_mode", used.get("run_mode"), new_cfg.run_mode.value)):
        if have != want:
            raise PreconditionError(f"{name} differs ({have!r} -> {want!r}): that is another run, not a switch")
    backbone = used.get("backbone") or {}
    if (backbone.get("model_id"), backbone.get("revision")) != (new_cfg.backbone.model_id, new_cfg.backbone.revision):
        raise PreconditionError("the backbone differs: that is another run, not a switch")
    # config_used.json holds the config as JSON (integer keys become strings): compare in that form.
    changed = config_diff(used.get("config") or {}, json.loads(json.dumps(new_cfg.raw, default=str)))
    refused = [k for k in changed if not allowed(k)]
    if refused:
        raise PreconditionError(f"the new config changes keys a switch may not touch: {refused[:10]}"
                                f" (allowed: {list(ALLOWED_KEYS)})")
    if new_cfg.config_hash == old_hash:
        raise PreconditionError("the new config resolves to the run's own config hash: nothing to switch")
    later = PHASES[PHASES.index(redo_from):]
    removed = [f"phase:{p}" for p in later if f"phase:{p}" in state.get("units", {})]
    for key in state.get("units", {}):
        if ("P5" in later and P5_TASK.match(key)) or ("P6" in later and SAMPLE_STREAM.match(key)):
            removed.append(key)
    reset = [p for p in later if state.get("phases", {}).get(p)]
    return SwitchPlan(run_root=str(run_root), old_hash=old_hash, new_hash=new_cfg.config_hash, changed_keys=changed,
                      redo_from=redo_from, reset_phases=reset, removed_units=sorted(set(removed)),
                      kept_unit_count=len(state.get("units", {})) - len(set(removed)))


def apply_switch(plan: SwitchPlan, new_cfg: Any, *, now: datetime | None = None) -> SwitchPlan:
    """Archive, edit the checkpoint, and record the change.  The run must be stopped."""
    run_root = Path(plan.run_root)
    state_path, _ = _paths(run_root)
    state = json.loads(state_path.read_text())
    if state.get("config_hash") != plan.old_hash:
        raise PreconditionError("the checkpoint changed since the plan was made; plan again")
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    archive = run_root / "decision_study" / "archive" / f"{plan.old_hash[:12]}-{stamp}"
    archive.mkdir(parents=True, exist_ok=False)
    for item in sorted((run_root / "decision_study").glob("*.json")):
        shutil.copy2(item, archive / item.name)
    if (run_root / "utility_network").exists():
        shutil.copytree(run_root / "utility_network", archive / "utility_network")
    shutil.copy2(state_path, archive / "state.json")
    atomic_write_text(archive / "config_new.json", json.dumps(new_cfg.raw, indent=2, default=str))
    for key in plan.removed_units:
        state["units"].pop(key, None)
    for phase in plan.reset_phases:
        state["phases"].pop(phase, None)
    plan.archive_dir = str(archive.relative_to(run_root))
    plan.applied_utc = stamp
    state.setdefault("config_changes", []).append(
        {"from_hash": plan.old_hash, "to_hash": plan.new_hash, "utc": stamp, "decision": "D-042",
         "changed_keys": plan.changed_keys, "redo_from": plan.redo_from, "reset_phases": plan.reset_phases,
         "removed_units": len(plan.removed_units), "archive": plan.archive_dir})
    state["config_hash"] = plan.new_hash
    atomic_write_text(state_path, json.dumps(state))
    atomic_write_text(archive / "switch_plan.json", json.dumps(plan.as_dict(), indent=2))
    return plan
