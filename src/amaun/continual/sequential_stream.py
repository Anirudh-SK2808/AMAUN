"""Phase 6 of the l4_full_study: tasks arriving one after another into a repository that each
decision changes (``main_sequential`` semantics, frozen Phase-4 settings).

Starts empty.  At each arrival the policy decides against the *current* repository, the decision
is executed, and TEST scores are recorded:

- REUSE j   -> the task is served by j; the repository is unchanged;
- BACKBONE  -> the task is served by the frozen backbone;
- FUSE j    -> j and the task's adapter are fused with the frozen config (trained fresh in each
               stream run); the fused adapter replaces j and serves j's tasks and the new one;
- CREATE    -> the task's adapter joins the repository -- or, at ``max_adapters``, the task is
               served by the backbone (D-018);
- COMPRESS i+j (Study 2, C3) -> j is fused into i (the fused adapter serves both), then the new
               task's adapter joins the repository.  Chosen at the cap by ``amaun_v2``'s cap-aware
               rule or by ``compress_val``; every event logs the affected tasks' scores right after
               it, and the final evaluation covers them again (FR-S3.3).

Feasibility rules (D-023):

- **R2** the "temporary adapter" of task t is the adapter trained for t in Phase 1 (seed tasks) or
  Phase 5 (evaluation tasks): same task, rows and adapter id, hence the same derived seed;
- **R3** after a step only the new task and the tasks whose serving adapter changed are evaluated;
  every task is evaluated again on the final repository.  Evaluations are cached by adapter
  content, so this equals evaluating everything every step (``reevaluate_all_each_step`` runs the
  naive loop; the dummy-tier test compares the two).

Each step is checkpointed (fused adapters are written to disk), so a restart resumes mid-stream.
"""

from __future__ import annotations

import copy
import dataclasses
import time
from pathlib import Path
from typing import Any, Sequence

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.metadata import AdapterOrigin
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.data.splits import SplitName
from amaun.utils.logging import get_logger
from amaun.utils.resources import cleanup

log = get_logger("continual.sequential_stream")


class _RepositoryView:
    """What feature extraction reads from a repository (size, bytes, entries), for the stream's own
    repository rather than the study's seed repository."""

    def __init__(self, entries: list[AdapterEntry]) -> None:
        self._entries = entries

    def entries(self) -> list[AdapterEntry]:
        return list(self._entries)

    def memory_bytes(self) -> int:
        return sum(e.delta.storage_bytes() for e in self._entries)

    def __len__(self) -> int:
        return len(self._entries)


def task_adapter(study: Any, task_id: str) -> tuple[AdapterDelta, AdapterEntry]:
    """R2: the adapter already trained for ``task_id`` (Phase 1 seed or Phase 5 temporary)."""
    seed_id = study.seed_by_task.get(task_id)
    if seed_id is not None:
        entry = study.repository.retrieve(seed_id)
        return entry.delta, entry
    temp = study._temp(task_id)
    return temp["delta"], temp["entry"]


def _materialise(study: Any, item: dict[str, Any]) -> AdapterEntry:
    source = item["source"]
    if source.startswith("file:"):
        delta = AdapterDelta.load(source[len("file:"):])
        base_task = item["metadata_from"]
        _, base = task_adapter(study, base_task)
    else:
        delta, base = task_adapter(study, source[len("task:"):])
    metadata = copy.deepcopy(base.metadata)
    metadata.adapter_id = item["adapter_id"]
    metadata.tasks_served = list(item["tasks_served"])
    if source.startswith("file:"):
        metadata.origin = AdapterOrigin.FUSED.value
    if "merge_count" in item:      # code review #2: as the repository counts merges (fuse +1, compress i+j+1)
        metadata.merge_count = int(item["merge_count"])
    return AdapterEntry(delta=delta, metadata=metadata)


def _reuse(prebuilt: dict[str, Any] | None, executed: str, fused_id: str) -> tuple[AdapterDelta, dict] | None:
    """compress_val's own fusion of the option it chose and now executes, renamed for the stream:
    the adapter it measured on VALIDATION, instead of a second fusion of the same inputs."""
    if not prebuilt or prebuilt["option"] != executed:
        return None
    return dataclasses.replace(prebuilt["delta"], adapter_id=fused_id), prebuilt["fusion"]


def stream_forgetting(study: Any, name: str, task_id: str, arrival: float, final: float) -> float:
    """Forgetting of one task over a stream: D-027's gain retention for an interval-scale metric
    (over the zero-shot TEST score, on the stream's engine), else the relative drop.  Every Phase 6
    arm uses it, the continual-LoRA baselines included (code review #7)."""
    if study.tasks[task_id].primary_score in criteria.INTERVAL_SCALE_METRICS:      # D-027
        zero_shot = study._measure(None, task_id, split=SplitName.TEST, n=study._examples("test", task_id),
                                   label=f"stream:{name}:{task_id}:zero_shot",
                                   engine=study.stream_test_engine)["primary_score"]
        return criteria.gain_drop(arrival, final, zero_shot)
    return criteria.relative_drop(arrival, final)


def _trained_adapter(policy: str, decision: Mapping[str, Any], executed: str) -> bool:
    """Whether the policy trains a task adapter for this step (R3-7).

    Pre-training REUSE (amaun_v2 step 1), Study 1 probe-only REUSE/BACKBONE (step 1), and
    always_separate falling back to BACKBONE at the cap incur zero task-adapter training.
    amaun_v2 BACKBONE (step 2) and post-training FUSE/CREATE/COMPRESS do train the adapter."""
    if "temp_trained" in decision:
        return bool(decision["temp_trained"])
    if policy == "always_separate":
        return executed.partition(":")[0] == criteria.CREATE
    if policy == "compress_val":
        return True
    if decision.get("step") == 1:
        return False
    chosen = (decision.get("option") or decision.get("chosen") or "").partition(":")[0]
    if policy == "amaun_v2":
        return chosen != "REUSE"
    if policy in ("amaun", "amaun_v0"):
        return chosen not in ("REUSE", criteria.BACKBONE)
    return executed.partition(":")[0] in (criteria.CREATE, "FUSE", criteria.COMPRESS)


def _training_seconds(study: Any, task_id: str) -> float | None:
    """Wall seconds of the training of ``task_id``'s adapter (R2: Phase 1's seed or Phase 5's)."""
    seed_id = study.seed_by_task.get(task_id)
    if seed_id is not None:
        record = study.ckpt.unit(f"P1:adapter:{seed_id}") or {}
        return record.get("wall_seconds")
    return (study._temp(task_id)["record"] or {}).get("wall_seconds")


def stream_scale(study: Any, name: str, order: Sequence[str]) -> dict[str, Any]:
    """What the report needs to put each task's scores on one scale (review 2.3): the primary metric
    of every task, and for an interval-scale metric its zero-shot TEST score on the stream's engine
    (the same cached measurement :func:`stream_forgetting` uses)."""
    metrics = {t: study.tasks[t].primary_score for t in order}
    zero_shot = {t: study._measure(None, t, split=SplitName.TEST, n=study._examples("test", t),
                                   label=f"stream:{name}:{t}:zero_shot", engine=study.stream_test_engine)["primary_score"]
                 for t, metric in metrics.items() if metric in criteria.INTERVAL_SCALE_METRICS}
    return {"primary_metrics": metrics, "zero_shot_scores": zero_shot}


def compressed_id(name: str, index: int) -> str:
    """The id of the adapter a stream's compression at step ``index`` produces: one compression per
    step, and no '+', so a later ``COMPRESS:keep+merged`` naming it stays parseable (code review #1)."""
    return f"stream-{name}-compressed-{index:02d}"


def compress_pair(target: str, ids: Sequence[str]) -> tuple[str, str]:
    """``(keep, merged)`` of a ``COMPRESS:keep+merged`` target, matched against the stored adapter ids
    (an id from an earlier run may itself contain '+')."""
    matches = [(a, b) for a in ids for b in ids if a != b and f"{a}+{b}" == target]
    if len(matches) != 1:
        raise ValueError(f"COMPRESS target {target!r} matches {len(matches)} stored pairs")
    return matches[0]


def run_stream(study: Any, *, policy: str, cap: int | None, name: str,
               order: list[str] | None = None, fork_into: Sequence[tuple[str, int]] = ()) -> dict[str, Any]:
    """One stream of ``order`` under ``policy``.  ``fork_into`` (uncapped streams only): for each
    ``(capped_name, cap)``, the state at the first step whose repository already holds ``cap``
    adapters is written as that capped stream's starting state.  Until then the capped stream would
    make the same decisions (the cap has not bound), so it starts there instead of repeating them."""
    cfg = study.full.stream
    order = list(order if order is not None else cfg["order"])
    naive = bool(cfg.get("reevaluate_all_each_step", False))
    state_key = f"P6:{name}:state"
    # D-041: the checkpoint holds a copy of the state as of the last finished step.  The step below
    # edits ``state`` in place, and a checkpoint save mid-step (a cached measurement) or a retry after
    # running out of GPU memory must not see a half-finished step.
    state = copy.deepcopy(study.ckpt.unit(state_key)) or {"step": 0, "entries": [], "serving": {}, "trajectory": [],
                                                          "arrival": {}, "decisions": {}, "compressions": []}
    state.setdefault("compressions", [])
    stream_dir = Path(study.tracker.paths.adapters) / "_stream" / name

    def serving_delta(task_id: str, entries: list[AdapterEntry]) -> AdapterDelta | None:
        adapter_id = state["serving"].get(task_id)
        if adapter_id is None:
            return None
        return next(e.delta for e in entries if e.adapter_id == adapter_id)

    def evaluate(task_id: str, entries: list[AdapterEntry]) -> float:
        return study._measure(serving_delta(task_id, entries), task_id, split=SplitName.TEST,
                              n=study._examples("test", task_id),
                              label=f"stream:{name}:{task_id}:{state['serving'].get(task_id) or 'backbone'}",
                              engine=study.stream_test_engine)["primary_score"]

    pending_forks = [(n, c) for n, c in fork_into
                     if not study.ckpt.has_unit(f"P6:{n}:state") and not study.ckpt.has_unit(f"P6:{n}")]

    def size_at_start(step: int) -> int:
        if step == state["step"]:
            return len(state["entries"])
        return state["trajectory"][step - 1]["repository_size"] if step else 0

    def fork(at_step: int) -> None:
        """Hand each pending capped stream this state if ``at_step`` is the first step its cap binds
        (or the stream ended with the cap never binding).  A fork point that passed before this
        session (a run resumed from an older checkpoint) forks nothing: that capped stream runs whole."""
        for capped, capped_cap in list(pending_forks):
            first = next((i for i in range(min(at_step, len(order) - 1) + 1) if size_at_start(i) >= capped_cap), None)
            if first is not None and first < at_step:
                pending_forks.remove((capped, capped_cap))
            elif first == at_step or (first is None and at_step == len(order)):
                study.ckpt.save_unit(f"P6:{capped}:state", {**copy.deepcopy(state), "forked_from": name,
                                                            "fork_step": at_step}, elapsed=study._elapsed())
                pending_forks.remove((capped, capped_cap))

    for index in range(state["step"], len(order)):
        task_id = order[index]
        fork(index)
        study.runner.ensure_representation(task_id)
        entries = [_materialise(study, item) for item in state["entries"]]
        own_delta, own_entry = task_adapter(study, task_id)
        at_cap = cap is not None and len(entries) >= cap
        decision_started = time.perf_counter()
        if policy == "always_separate" or not entries or (policy == "compress_val" and not at_cap):
            decision = {"option": criteria.CREATE,
                        "reason": "repository empty" if not entries else f"policy {policy}: create"}
        else:
            seeds = study.runner.repository
            study.runner.repository = _RepositoryView(entries)
            try:
                if policy == "compress_val":
                    decision = study.compress_val_decision(task_id=task_id, index=index, own_delta=own_delta,
                                                           entries=entries, name=name)
                else:
                    decided = study.decide(task_id=task_id, task_index=index, temp_delta=own_delta,
                                           candidates=entries, policies=[policy], log_as=f"stream:{name}")
                    decision = dict(decided["decisions"][policy])
                    if at_cap and policy == "amaun_v2" and decision["option"] == criteria.CREATE:
                        capped = study.cap_aware_stream(task_id=task_id, index=index, decided=decided,
                                                        entries=entries)
                        if capped is not None:
                            decision["at_cap_option"], decision["at_cap"] = capped["option"], capped
                    # D-042: the stream executes the fused adapter the decision sampled, not a second fusion.
                    sampled = decided.get("sampled_fusions") or {}
                    to_run = (decision.get("at_cap_option") if at_cap and decision.get("at_cap_option")
                              and decision["option"].partition(":")[0] == criteria.CREATE else decision["option"])
                    if to_run and to_run.startswith("FUSE:") and to_run.partition(":")[2] in sampled:
                        delta, fusion = sampled[to_run.partition(":")[2]]
                        decision["prebuilt"] = {"option": to_run, "delta": delta, "fusion": fusion}
                    if decided.get("sample") is not None:
                        decision["sample_choice"] = decided["sample"]["choice"]
                    del decided, sampled
            finally:
                study.runner.repository = seeds
        # None when nothing was decided (an empty repository, always_separate, compress_val below its cap).
        decision_seconds = (time.perf_counter() - decision_started
                            if entries and policy != "always_separate" and not (policy == "compress_val" and not at_cap)
                            else None)
        prebuilt = decision.pop("prebuilt", None)     # compress_val's measured fusion of its choice
        if at_cap and decision.get("at_cap_option") and decision["option"].partition(":")[0] == criteria.CREATE:
            executed = decision["at_cap_option"]
        elif decision["option"].partition(":")[0] in (criteria.COMPRESS, criteria.BACKBONE, "FUSE", "REUSE"):
            executed = decision["option"]
        else:
            executed = criteria.executed_option(decision["option"], at_cap=at_cap)
        outcome, _, target = executed.partition(":")
        changed: list[str] = []
        compression: dict[str, Any] | None = None
        merge_seconds = 0.0
        if outcome == criteria.COMPRESS:
            keep_id, merged_id = compress_pair(target, [i["adapter_id"] for i in state["entries"]])
            keep_item = next(i for i in state["entries"] if i["adapter_id"] == keep_id)
            merged_item = next(i for i in state["entries"] if i["adapter_id"] == merged_id)
            keep = next(e for e in entries if e.adapter_id == keep_id)
            merged = next(e for e in entries if e.adapter_id == merged_id)
            fused_id = compressed_id(name, index)
            # j's first task supplies the CE term (D-032); KD protects i's tasks with i as the teacher
            # and j's other tasks with j as theirs (Algorithm 2 with j as "new"; review 2.5).
            fused, fusion = _reuse(prebuilt, executed, fused_id) or study._fuse_with(
                study.selected, keep, merged.delta, merged.metadata.tasks_served[0], fused_id,
                new_protected=merged.metadata.tasks_served[1:])
            path = stream_dir / fused_id / "delta.pt"
            fused.save(path)
            changed = [t for t, a in state["serving"].items() if a in (keep_id, merged_id)]
            position = state["entries"].index(keep_item)
            base_task = keep_item.get("metadata_from") or keep_item["source"].partition(":")[2]
            state["entries"][position] = {"adapter_id": fused_id, "source": f"file:{path}", "metadata_from": base_task,
                                          "tasks_served": keep_item["tasks_served"] + merged_item["tasks_served"],
                                          "merge_count": int(keep.metadata.merge_count or 0)
                                          + int(merged.metadata.merge_count or 0) + 1,
                                          "fusion": {k: fusion[k] for k in ("wall_seconds", "stored_bytes",
                                                                             "alpha_summary")}}
            state["entries"].remove(merged_item)
            for t in changed:
                state["serving"][t] = fused_id
            state["entries"].append({"adapter_id": own_entry.adapter_id, "source": f"task:{task_id}",
                                     "tasks_served": [task_id]})
            state["serving"][task_id] = own_entry.adapter_id
            compression = {"step": index, "kind": criteria.COMPRESS, "arriving_task": task_id, "kept": keep_id,
                           "merged": merged_id, "fused_adapter": fused_id, "affected_tasks": list(changed),
                           "fusion_wall_seconds": fusion["wall_seconds"]}
            state["fusion_seconds"] = state.get("fusion_seconds", 0.0) + float(fusion["wall_seconds"])
            merge_seconds = float(fusion["wall_seconds"])
            del fused
            cleanup(study.backbone.device)
        elif outcome == criteria.CREATE:
            state["entries"].append({"adapter_id": own_entry.adapter_id, "source": f"task:{task_id}",
                                     "tasks_served": [task_id]})
            state["serving"][task_id] = own_entry.adapter_id
        elif outcome == criteria.BACKBONE:
            state["serving"][task_id] = None
        elif outcome == "REUSE":
            item = next(i for i in state["entries"] if i["adapter_id"] == target)
            item["tasks_served"].append(task_id)
            state["serving"][task_id] = target
        else:   # FUSE
            item = next(i for i in state["entries"] if i["adapter_id"] == target)
            old = next(e for e in entries if e.adapter_id == target)
            fused_id = f"stream-{name}-fused-{index:02d}-{task_id}"
            fused, fusion = _reuse(prebuilt, executed, fused_id) or study._fuse_with(
                study.selected, old, own_delta, task_id, fused_id)
            path = stream_dir / fused_id / "delta.pt"
            fused.save(path)
            changed = [t for t, a in state["serving"].items() if a == target]
            position = state["entries"].index(item)
            base_task = item.get("metadata_from") or item["source"].partition(":")[2]
            state["entries"][position] = {"adapter_id": fused_id, "source": f"file:{path}",
                                          "metadata_from": base_task,
                                          "tasks_served": item["tasks_served"] + [task_id],
                                          "merge_count": int(old.metadata.merge_count or 0) + 1,
                                          "fusion": {k: fusion[k] for k in ("wall_seconds", "stored_bytes",
                                                                             "alpha_summary")}}
            for t in changed + [task_id]:
                state["serving"][t] = fused_id
            state["fusion_seconds"] = state.get("fusion_seconds", 0.0) + float(fusion["wall_seconds"])
            merge_seconds = float(fusion["wall_seconds"])
            if at_cap:
                # A FUSE taken at the cap is a compression event too (it keeps the repository at the
                # cap): its affected tasks are logged right after it and at the end (R3-6, R3-9).
                compression = {"step": index, "kind": "FUSE", "arriving_task": task_id, "kept": target,
                               "merged": task_id, "fused_adapter": fused_id, "affected_tasks": list(changed),
                               "fusion_wall_seconds": fusion["wall_seconds"]}
            del fused
            cleanup(study.backbone.device)
        entries = [_materialise(study, item) for item in state["entries"]]
        to_evaluate = [t for t in order[: index + 1]] if naive else [task_id] + changed
        scores_now = {t: evaluate(t, entries) for t in to_evaluate}
        state["arrival"][task_id] = scores_now[task_id]
        if compression is not None:
            compression["arriving_task_score"] = scores_now[task_id]
            compression["scores_after"] = {t: scores_now[t] for t in compression["affected_tasks"]}
            compression["scores_before"] = {t: state["trajectory_scores"].get(t) for t in compression["affected_tasks"]} \
                if "trajectory_scores" in state else {}
            state["compressions"].append(compression)
        state.setdefault("trajectory_scores", {}).update(scores_now)
        state["decisions"][task_id] = {"chosen": decision["option"], "executed": executed,
                                       "reason": decision.get("reason"), "fallback": decision.get("fallback"),
                                       "trained_adapter": _trained_adapter(policy, decision, executed),
                                       **({"sample_choice": decision["sample_choice"]}
                                          if decision.get("sample_choice") is not None else {})}
        state["trajectory"].append({
            "step": index, "task_id": task_id, "chosen": decision["option"], "executed": executed,
            "repository_size": len(entries), "repository_bytes": sum(e.delta.storage_bytes() for e in entries),
            "reevaluated": to_evaluate, "scores": scores_now,
            "decision_seconds": decision_seconds, "merge_seconds": merge_seconds,
        })
        state["step"] = index + 1
        study.ckpt.save_unit(state_key, copy.deepcopy(state), elapsed=study._elapsed())

    fork(len(order))     # a cap the uncapped stream never reached: the capped stream is this one
    entries = [_materialise(study, item) for item in state["entries"]]
    final = {t: evaluate(t, entries) for t in order}
    forgetting = {t: stream_forgetting(study, name, t, state["arrival"][t], final[t]) for t in order}
    # R3-7: the training this stream's decisions actually cost -- only steps where the policy trains
    # a task adapter (e.g. amaun_v2's pre-training REUSE and always_separate's capped BACKBONE pay
    # 0.0; amaun_v2's post-training BACKBONE pays its temporary adapter) plus the stream's merges.
    adapter_seconds = {
        t: (_training_seconds(study, t)
            if state["decisions"][t].get("trained_adapter", _trained_adapter(policy, state["decisions"][t],
                                                                             state["decisions"][t]["executed"]))
            else 0.0)
        for t in order
    }
    compressions = [{**event, "scores_at_end": {t: final[t] for t in event["affected_tasks"]}}
                    for event in state.get("compressions", [])]
    counts: dict[str, int] = {}
    for d in state["decisions"].values():
        outcome = d["executed"].partition(":")[0]
        counts[outcome] = counts.get(outcome, 0) + 1
    return {
        "policy": policy, "cap": cap, "order": order,
        "fallback": next((d["fallback"] for d in state["decisions"].values() if d.get("fallback")), None),
        "trajectory": state["trajectory"], "decisions": state["decisions"],
        "arrival_scores": state["arrival"], "final_scores": final, "forgetting": forgetting,
        "mean_final_score": sum(final.values()) / len(final),
        "decision_counts": counts,
        "final_repository": [{k: v for k, v in item.items() if k != "source"} for item in state["entries"]],
        "final_repository_size": len(entries),
        "final_repository_bytes": sum(e.delta.storage_bytes() for e in entries),
        "reevaluation": "naive (every task every step)" if naive else "R3 (new + changed tasks, then all at the end)",
        "test_scoring": study.scoring_label(study.stream_test_engine),
        "training_seconds": (sum(v for v in adapter_seconds.values() if v is not None)
                             + float(state.get("fusion_seconds", 0.0))),
        "training_seconds_split": {"task_adapters": adapter_seconds,
                                   "merges": float(state.get("fusion_seconds", 0.0))},
        **stream_scale(study, name, order),
        **({"compression_events": compressions} if compressions else {}),
        # Steps before ``fork_step`` are the uncapped stream's own (the cap had not bound); their
        # decisions are logged under that stream's name.
        **({"forked_from": state["forked_from"], "fork_step": state["fork_step"]} if "forked_from" in state else {}),
    }
