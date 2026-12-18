"""C8 (D-031): Study 2's multi-client simulation (R1-5).

Clients hold Dirichlet-skewed shares of each task's TRAIN rows (``federated.client.partition_clients``
with ``partition: dirichlet``); a client works on the tasks whose share is at least
``min_client_rows``, in its own seeded order.  At every arrival the client runs ``amaun_v2`` against
its *own* repository with an adapter trained on its own shard (fusion's CE term also reads only the
client's shard).  Every ``round_every`` arrival steps the clients upload their adapters and one of
three arms runs:

- ``gated``: AMAUN's compatibility-gated aggregation -- only adapters with the same task set, rank,
  target modules and backbone are averaged, at the level of the effective update dW = sBA
  (``federated.server.FederatedServer``; ``svd_refactor_fedavg`` keeps the rank, and so the payload,
  constant);
- ``fedavg_lora``: the FedIT-style baseline -- the same groups, but the A and B factors are averaged
  separately (not equal to averaging dW; included as the prior-work baseline, not as an AMAUN option);
- ``none``: no communication.

SUPPORT and VALIDATION are treated as small shared development sets (the reuse probes and the
eligibility check read them); TEST is the shared evaluation set.  Reported per setting: every
client's arrival and final TEST scores, forgetting, upload and download bytes per round, repository
bytes per client, and decision counts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import random
from typing import Any, Mapping, Sequence

import torch

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.metadata import AdapterOrigin
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.continual.sequential_stream import _RepositoryView
from amaun.data.splits import SplitName, TaskSplits, trainer_guard
from amaun.errors import FederatedError
from amaun.federated.client import partition_clients
from amaun.federated.comm import build_payload
from amaun.federated.compatibility import ClientUpdate, group_updates
from amaun.federated.server import FederatedServer
from amaun.training.lora_trainer import train_adapter
from amaun.utils.logging import get_logger
from amaun.utils.resources import cleanup

log = get_logger("federated.study2")

ARMS = ("gated", "fedavg_lora", "none")


def client_view(splits: TaskSplits, shard: Sequence[int]) -> TaskSplits:
    """The client's TRAIN rows only; the other splits are the shared development and test sets."""
    train = splits[SplitName.TRAIN]
    view = dict(splits.splits)
    view[SplitName.TRAIN] = [train[i] for i in shard]
    return dataclasses.replace(splits, splits=view, provenance={**splits.provenance, "client_shard": len(shard)})


def factor_fedavg(entries: Sequence[AdapterEntry], weights: Sequence[float], adapter_id: str) -> AdapterDelta:
    """FedIT-style baseline: average A and B separately.  sum w B_c * sum w A_c != sum w B_c A_c."""
    if len({e.delta.rank for e in entries}) != 1:
        raise FederatedError("factor averaging needs equal ranks")
    keys = set(entries[0].delta.layers)
    for entry in entries[1:]:
        keys &= set(entry.delta.layers)
    layers = {}
    for key in sorted(keys):
        a = sum(w * e.delta.layers[key].A for w, e in zip(weights, entries))
        b = sum(w * e.delta.layers[key].scaling * e.delta.layers[key].B for w, e in zip(weights, entries))
        layers[key] = LayerDelta(A=a, B=b, scaling=1.0)
    return AdapterDelta(layers=layers, adapter_id=adapter_id)


@contextlib.contextmanager
def _client_data(study: Any, views: Mapping[str, TaskSplits]):
    """Inside this block every read of these tasks' splits is the client's: fusion's CE batches and its
    KD retention rows (TRAIN) come from the client's own shards (code review #10)."""
    originals = {task_id: study.splits[task_id] for task_id in views}
    study.splits.update(views)
    try:
        yield
    finally:
        study.splits.update(originals)


def setting_key(n_clients: int, alpha: float) -> str:
    """The part of a setting's name the three arms share: everything the clients' data, task orders
    and local training depend on.  The arm is deliberately not in it (review 2.2)."""
    return f"fed-n{n_clients}-a{alpha}"


def run_setting(study: Any, *, n_clients: int, alpha: float, arm: str, tasks: Sequence[str],
                round_every: int, min_rows: int, method: str, name: str) -> dict[str, Any]:
    """One (clients, alpha, arm) setting.  The three arms of a (clients, alpha) pair see the same
    shards, the same task order per client and the same seeds for every locally trained adapter
    (both derive from :func:`setting_key`, not from ``name``), so they differ only by the arm."""
    if arm not in ARMS:
        raise FederatedError(f"unknown federated arm '{arm}'; expected one of {ARMS}")
    seed = study.cfg.seed
    shared = setting_key(n_clients, alpha)
    clients = partition_clients({t: study.splits[t] for t in tasks},
                                config={"partition": "dirichlet", "num_clients": n_clients, "dirichlet_alpha": alpha},
                                seed=seed)
    streams: dict[str, list[str]] = {}
    for client in clients:
        held = [t for t in client.task_ids if len(client.shards.get(t, [])) >= min_rows]
        random.Random(f"{seed}:{shared}:{client.client_id}").shuffle(held)
        streams[client.client_id] = held
    views = {(c.client_id, t): client_view(study.splits[t], c.shards[t]) for c in clients for t in streams[c.client_id]}
    repos: dict[str, list[AdapterEntry]] = {c.client_id: [] for c in clients}
    serving: dict[str, dict[str, str | None]] = {c.client_id: {} for c in clients}
    arrival: dict[str, dict[str, float]] = {c.client_id: {} for c in clients}
    decisions: dict[str, dict[str, str]] = {c.client_id: {} for c in clients}
    #: The tasks each stored adapter was trained or fused on (review 2.2).  ``tasks_served`` also lists
    #: tasks a REUSE routed to it; those carried none of the adapter's training, so they neither join
    #: its compatibility key nor weigh in FedAvg.
    trained_on: dict[str, dict[str, list[str]]] = {c.client_id: {} for c in clients}
    server = FederatedServer({"compatibility": {"key": "task_id", "require_same_rank": True,
                                                "require_same_target_modules": True, "require_same_backbone": True},
                              "aggregation": {"method": method}})
    rounds: list[dict[str, Any]] = []
    n_steps = max((len(s) for s in streams.values()), default=0)

    def delta_of(client_id: str, task_id: str) -> AdapterDelta | None:
        adapter_id = serving[client_id].get(task_id)
        if adapter_id is None:
            return None
        return next(e.delta for e in repos[client_id] if e.adapter_id == adapter_id)

    def score(client_id: str, task_id: str, label: str) -> float:
        return study._measure(delta_of(client_id, task_id), task_id, split=SplitName.TEST,
                              n=study._examples("test", task_id), label=label)["primary_score"]

    for step in range(n_steps):
        for client in clients:
            cid = client.client_id
            if step >= len(streams[cid]):
                continue
            task_id = streams[cid][step]
            view = views[(cid, task_id)]
            study.runner.ensure_representation(task_id)
            own_id = f"{shared}-{cid}-{task_id}"[:150]          # the same adapter (and seed) in every arm
            delta, record = train_adapter(backbone=study.backbone, task=study.tasks[task_id], guard=trainer_guard(view),
                                          lora_spec=study.runner.lora_spec, train_cfg=study.runner.train_cfg,
                                          resolved=study.cfg, adapter_id=own_id, budget=study.runner.budget)
            own = AdapterEntry(delta=delta, metadata=study.runner._metadata_for(
                own_id, study.tasks[task_id], delta, record.as_dict(), AdapterOrigin.TRAINED, [task_id]))
            entries = repos[cid]
            if entries:
                seeds_repo = study.runner.repository
                study.runner.repository = _RepositoryView(entries)
                try:
                    decided = study.decide(task_id=task_id, task_index=step, temp_delta=delta, candidates=entries,
                                           policies=["amaun_v2"], log_as=f"federated:{name}:{cid}")
                finally:
                    study.runner.repository = seeds_repo
                option = decided["decisions"]["amaun_v2"]["option"]
            else:
                option = criteria.CREATE
            outcome, _, target = option.partition(":")
            if outcome == criteria.CREATE:
                entries.append(own)
                serving[cid][task_id] = own.adapter_id
                trained_on[cid][own.adapter_id] = [task_id]
            elif outcome == criteria.BACKBONE:
                serving[cid][task_id] = None
            elif outcome == "REUSE":
                entry = next(e for e in entries if e.adapter_id == target)
                entry.metadata.tasks_served = list(entry.metadata.tasks_served) + [task_id]
                serving[cid][task_id] = target
            else:   # FUSE, with the client's own rows for the CE term
                old = next(e for e in entries if e.adapter_id == target)
                fused_id = f"{name}-{cid}-fused-{step:02d}-{task_id}"[:150]
                # The CE term on the new task and KD on the host's tasks, all from this client's shards
                # (a task the client holds no rows of contributes none).
                own = {t: views.get((cid, t)) or client_view(study.splits[t], [])
                       for t in dict.fromkeys([task_id, *old.metadata.tasks_served])}
                with _client_data(study, own):
                    fused, _ = study._fuse_with(study.selected, old, delta, task_id, fused_id)
                metadata = dataclasses.replace(old.metadata, adapter_id=fused_id,
                                               tasks_served=list(old.metadata.tasks_served) + [task_id],
                                               origin=AdapterOrigin.FUSED.value,
                                               merge_count=int(old.metadata.merge_count or 0) + 1)
                entries[entries.index(old)] = AdapterEntry(delta=fused, metadata=metadata)
                for t, a in list(serving[cid].items()):
                    if a == target:
                        serving[cid][t] = fused_id
                serving[cid][task_id] = fused_id
                trained_on[cid][fused_id] = trained_on[cid].pop(target, list(old.metadata.tasks_served)) + [task_id]
            decisions[cid][task_id] = option
            arrival[cid][task_id] = score(cid, task_id, f"fed:{name}:{cid}:{task_id}:arrival")
            cleanup(study.backbone.device)
        if arm != "none" and (step + 1) % round_every == 0:
            rounds.append(_round(study, server, clients, repos, serving, views, arm=arm, index=len(rounds), name=name,
                                 trained_on=trained_on))

    final = {c.client_id: {t: score(c.client_id, t, f"fed:{name}:{c.client_id}:{t}:final")
                           for t in streams[c.client_id]} for c in clients}
    # D-027 wherever a task's metric is interval-scale (none of the configured tasks is; a zero-shot
    # score is measured only for such a task).
    zero_shot = {t: study._zero_shot(t, split=SplitName.TEST, n=study._examples("test", t))
                 for t in {t for per in final.values() for t in per}}
    forgetting = {cid: {t: criteria.task_drop(arrival[cid][t], final[cid][t], zero_shot.get(t)) for t in final[cid]}
                  for cid in final}
    scores = [v for per in final.values() for v in per.values()]
    counts: dict[str, int] = {}
    for per in decisions.values():
        for option in per.values():
            outcome = option.partition(":")[0]
            counts[outcome] = counts.get(outcome, 0) + 1
    return {
        "setting": {"n_clients": n_clients, "alpha": alpha, "arm": arm, "round_every": round_every,
                    "min_client_rows": min_rows, "aggregation_method": method if arm == "gated" else
                    ("factor averaging (FedIT)" if arm == "fedavg_lora" else None)},
        "clients": [{**c.as_dict(), "stream": streams[c.client_id]} for c in clients],
        "shared_by_arms": shared,
        "decisions": decisions, "decision_counts": counts,
        "arrival_scores": arrival, "final_scores": final, "forgetting": forgetting,
        "mean_final_score": sum(scores) / len(scores) if scores else None,
        "max_forgetting": max((v for per in forgetting.values() for v in per.values()), default=0.0),
        "rounds": rounds,
        "upload_bytes_total": sum(r["upload_bytes"] for r in rounds),
        "download_bytes_total": sum(r["download_bytes"] for r in rounds),
        "repository_bytes": {cid: sum(e.delta.storage_bytes() for e in repos[cid]) for cid in repos},
    }


def _round(study: Any, server: FederatedServer, clients: Sequence[Any], repos: dict[str, list[AdapterEntry]],
           serving: dict[str, dict[str, str | None]], views: Mapping[tuple[str, str], TaskSplits], *, arm: str,
           index: int, name: str, trained_on: dict[str, dict[str, list[str]]] | None = None) -> dict[str, Any]:
    updates = []
    trained_on = trained_on if trained_on is not None else {}
    for client in clients:
        cid = client.client_id
        for entry in repos[cid]:
            # The tasks the adapter was trained or fused on: its compatibility key and FedAvg weight.
            tasks = (trained_on.get(cid) or {}).get(entry.adapter_id) or list(entry.metadata.tasks_served)
            n = sum(len(views[(cid, t)][SplitName.TRAIN]) for t in tasks if (cid, t) in views)
            updates.append(ClientUpdate(client_id=cid, entry=entry, n_examples=max(1, n),
                                        task_ids=list(tasks), round_index=index))
    upload = sum(build_payload(client_id=u.client_id, delta=u.entry.delta, metadata=u.entry.metadata).size_bytes()
                 for u in updates)
    groups = group_updates(updates, config=server.config["compatibility"])
    averaged = [g for g in groups if len(g.updates) >= 2]
    gated: list[Any] = []
    if arm == "gated" and averaged:
        # One server round per round index (code review #10): the server regroups these updates into
        # the same groups, in the same order (grouping is per update and sorted).
        results, _ = server.run_round(index, [u for g in averaged for u in g.updates],
                                      target_rank=study.runner.lora_spec.r)
        if [r.group_key for r in results] != [g.key for g in averaged]:
            raise FederatedError(f"round {index}: the server grouped the updates differently")
        gated = [r.aggregated.delta for r in results]
    replaced, download = 0, 0
    for position_in_round, group in enumerate(averaged):
        total = sum(u.n_examples for u in group.updates)
        weights = [u.n_examples / total for u in group.updates]
        aggregated_id = f"{name}-global-r{index}-{group.key.replace('|', '_')}"[:150]
        if arm == "gated":
            new_delta = gated[position_in_round]
        else:
            new_delta = factor_fedavg([u.entry for u in group.updates], weights, aggregated_id)
        for update in group.updates:
            cid = update.client_id
            position = next(i for i, e in enumerate(repos[cid]) if e.adapter_id == update.entry.adapter_id)
            old_id = update.entry.adapter_id
            new_id = f"{aggregated_id}@{cid}"[:160]
            metadata = dataclasses.replace(update.entry.metadata, adapter_id=new_id,
                                           origin=AdapterOrigin.AGGREGATED.value)
            repos[cid][position] = AdapterEntry(delta=new_delta, metadata=metadata)
            if cid in trained_on and old_id in trained_on[cid]:
                trained_on[cid][new_id] = trained_on[cid].pop(old_id)
            for t, a in list(serving[cid].items()):
                if a == old_id:
                    serving[cid][t] = new_id
            download += build_payload(client_id=cid, delta=new_delta, metadata=metadata).size_bytes()
            replaced += 1
    return {"round": index, "n_updates": len(updates), "n_groups": len(groups),
            "n_averaged_groups": sum(1 for g in groups if len(g.updates) > 1), "adapters_replaced": replaced,
            "upload_bytes": upload, "download_bytes": download}
