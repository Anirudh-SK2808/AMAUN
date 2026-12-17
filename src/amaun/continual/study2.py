"""Study 2 (D-031): the pre-registered revision study, built on the l4_full_study driver.

Specification: ``specs/rineng_study2/`` (C1-C5, Study 2 driver, streams) and
``specs/rineng_study2_backbones/`` (C0).  Plan: ``docs/rineng_revision_plan.md``.

What Study 2 adds to :class:`~amaun.continual.full_study.FullStudy` (everything else -- phases,
checkpoints, leakage order, scoring code -- is inherited unchanged):

- **Phase 3**: supervision pairs whose host is an already-fused adapter (FR-SD.2), so the
  historical and repository features vary across the supervision set.
- **Phase 5**: FUSE measured into every candidate (FR-SD.3, with the pre-registered fallback for
  later seeds), ``amaun_v2`` decisions (C1, FR-S1), K independent SUPPORT draws of the reuse gate
  and the BACKBONE rule (C4, FR-S4.3), secondary margins (C2, FR-S2.3).
- **Phase 6**: every configured arrival order x cap x policy (FR-SD.4), with compression at the cap
  (C3): ``amaun_v2``'s cap-aware rule and the ``compress_val`` baseline rule.  An order may be
  limited to some seeds and backbones, and may run without the continual-LoRA baselines (D-034).
- **Seeds per backbone** (D-034): a run whose (backbone, seed) is not registered in
  ``study2.seeds_by_backbone`` (or, for the federated phase, ``study2.federated.seeds``) refuses to
  start.

Run: ``scripts/run_study2.py --config configs/experiments/study2.yaml --backbone <name> --seed <s>``.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.metadata import AdapterOrigin
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.continual.full_study import FullStudy, predicted_heads
from amaun.data.splits import SplitName
from amaun.errors import PreconditionError
from amaun.manager.reuse_gate import _squared_distance
from amaun.utils.logging import get_logger
from amaun.utils.resources import cleanup

log = get_logger("continual.study2")

ORDER_KINDS = ("random", "related_first", "unrelated_first", "fixed")


@dataclass
class StreamOrder:
    name: str
    kind: str
    seeds: list[int] | None = None        # run only for these study seeds (None = every seed)
    tasks: list[str] | None = None        # ``fixed`` only
    backbones: list[str] | None = None    # run only on these backbones (None = every backbone; D-034)
    baselines: bool = True                # run the continual-LoRA baselines on this order (D-034)

    @classmethod
    def from_config(cls, item: Mapping[str, Any]) -> "StreamOrder":
        kind = str(item["kind"])
        if kind not in ORDER_KINDS:
            raise PreconditionError(f"unknown stream order kind '{kind}'; expected one of {ORDER_KINDS}")
        return cls(name=str(item.get("name", kind)), kind=kind,
                   seeds=[int(s) for s in item["seeds"]] if item.get("seeds") is not None else None,
                   tasks=list(item["tasks"]) if item.get("tasks") else None,
                   backbones=[str(b) for b in item["backbones"]] if item.get("backbones") is not None else None,
                   baselines=bool(item.get("baselines", True)))

    def applies_to(self, *, seed: int, backbone: str) -> bool:
        return ((self.seeds is None or seed in self.seeds)
                and (self.backbones is None or backbone in self.backbones))


@dataclass
class Study2Config:
    fused_host_pairs: int = 0
    fuse_fallback_enabled: bool = False
    fuse_fallback_seeds: list[int] = field(default_factory=list)
    fuse_fallback_top_k: int | None = None
    stream_tasks: list[str] = field(default_factory=list)
    orders: list[StreamOrder] = field(default_factory=list)
    stream_policies: list[str] = field(default_factory=list)
    stream_caps: list[int | None] = field(default_factory=list)
    baselines: list[str] = field(default_factory=list)
    validation_top_k: int = 3
    draw_pool: int = 256
    seeds_by_backbone: dict[str, list[int]] = field(default_factory=dict)   # D-034 (empty = no limit)
    federated_seeds: list[int] | None = None                               # D-034 (None = every seed)

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "Study2Config":
        fallback = section.get("fuse_fallback") or {}
        stream = section.get("stream") or {}
        compression = section.get("compression") or {}
        return cls(
            fused_host_pairs=int(section.get("fused_host_pairs", 0)),
            fuse_fallback_enabled=bool(fallback.get("enabled", False)),
            fuse_fallback_seeds=[int(s) for s in fallback.get("seeds") or []],
            fuse_fallback_top_k=int(fallback["top_k"]) if fallback.get("top_k") is not None else None,
            stream_tasks=list(stream.get("tasks") or []),
            orders=[StreamOrder.from_config(o) for o in stream.get("orders") or []],
            stream_policies=list(stream.get("policies") or []),
            stream_caps=[None if c is None else int(c) for c in stream.get("caps") or [None]],
            baselines=list(stream.get("baselines") or []),
            validation_top_k=int(compression.get("validation_top_k", 3)),
            draw_pool=int(section.get("reuse_gate_draw_pool", 256)),
            seeds_by_backbone={str(b): [int(s) for s in seeds]
                               for b, seeds in (section.get("seeds_by_backbone") or {}).items()},
            federated_seeds=([int(s) for s in (section.get("federated") or {})["seeds"]]
                             if (section.get("federated") or {}).get("seeds") is not None else None),
        )

    def check_seed(self, backbone: str, seed: int) -> None:
        """D-034: only registered (backbone, seed) runs; a backbone the map omits is not limited."""
        registered = self.seeds_by_backbone.get(backbone)
        if registered is not None and seed not in registered:
            raise PreconditionError(
                f"seed {seed} is not registered for backbone '{backbone}' (study2.seeds_by_backbone: "
                f"{registered}; docs/decision_register.md D-034)")

    def check_federated_seed(self, seed: int) -> None:
        if self.federated_seeds is not None and seed not in self.federated_seeds:
            raise PreconditionError(
                f"the federated phase is registered for seeds {self.federated_seeds} only, not {seed} "
                f"(study2.federated.seeds; docs/decision_register.md D-034)")


class Study2(FullStudy):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.s2 = Study2Config.from_config(self.cfg.section("study2"))
        self.s2.check_seed(self.cfg.backbone.name, self.cfg.seed)

    def _fusion_checkpointing(self) -> bool:
        """D-034: fusion + KD follows ``training.gradient_checkpointing`` like every other training loop."""
        return bool(self.runner.train_cfg.gradient_checkpointing)

    def _output_loss_chunk(self) -> int | None:
        """D-034: fusion's task loss follows ``training.output_loss_chunk`` like every other training loop."""
        return self.runner.train_cfg.output_loss_chunk

    def active_orders(self) -> list[StreamOrder]:
        """The stream orders this run executes (its seed and backbone; D-034)."""
        return [o for o in self.s2.orders if o.applies_to(seed=self.cfg.seed, backbone=self.cfg.backbone.name)]

    # -- Phase 5: how many FUSE options (FR-SD.3) -----------------------------------------
    def fuse_k(self, n_candidates: int) -> int:
        """Every candidate, except under the pre-registered fallback for the listed seeds."""
        if (self.s2.fuse_fallback_enabled and self.cfg.seed in self.s2.fuse_fallback_seeds
                and self.s2.fuse_fallback_top_k is not None):
            return min(n_candidates, self.s2.fuse_fallback_top_k)
        return super().fuse_k(n_candidates)

    # -- time projection: Study 2's workload ---------------------------------------------
    def _workload(self):
        """Study 1's work items for phases 0-5 and 7, priced for Study 2's FUSE set, plus the
        fused-host pairs, the temporary-adapter probes, the K reuse-gate draws, every configured
        stream (order x policy x cap, compression events) and the continual-LoRA baselines."""
        from amaun.continual.time_projection import WorkItem

        seeds = list(self.study.initial_adapters)
        n = len(seeds)
        saved_k, saved_projection, saved_stream = self.full.fuse_top_k, dict(self.full.projection), self.full.stream
        self.full.fuse_top_k = self.fuse_k(n)
        self.full.projection = {**saved_projection, "fuse_options_per_task": self.fuse_k(n)}
        self.full.stream = {**saved_stream, "policies": []}          # Study 2's streams are priced below
        try:
            items = [item for item in super()._workload() if item.phase != "P6"]
        finally:
            self.full.fuse_top_k, self.full.projection, self.full.stream = saved_k, saved_projection, saved_stream

        def add(phase: str, kind: str, task: str, count: float, note: str = "") -> None:
            if count:
                items.append(WorkItem(phase, kind, task, float(count), note))

        steps = max((v.fusion.steps for v in self.full.fusion_grid if not v.reference), default=0)
        loss_n, probe_n = self.study.supervision_loss_examples, self.full.probe_examples
        by_id = {a.adapter_id: a.task_id for a in seeds}
        for a, b, c in self.fused_host_triples():
            t_a, t_b, t_c = by_id[a], by_id[b], by_id[c]
            add("P3", "fusion_step", t_a, steps, "build the fused host")
            add("P3", "fusion_step", t_c, steps, "fused-host supervision pair")
            add("P3", "gen_example", t_c, 2 * self._examples("label", t_c), "fused + reuse on the new task")
            for t in (t_b, t_a):
                add("P3", "gen_example", t, 2 * self._examples("label", t), "host tasks before/after")
                add("P3", "loss_example", t, loss_n)
            add("P3", "loss_example", t_c, 2 * loss_n + 2 * probe_n)
            add("P3", "probe_candidate", t_c, 1)
        draws, pool = self.full.reuse_gate_draws, self.s2.draw_pool
        for spec in self.study.evaluation_tasks:
            t = spec.task_id
            add("P5", "gen_example", t, probe_n, "temporary adapter SUPPORT probe (amaun_v2)")
            if draws:
                add("P5", "gen_example", t, 2 * pool, "draw pool: backbone and temporary adapter")
                add("P5", "loss_example", t, draws * (n + 1) * probe_n, "gate features per draw")
        k_val = self.s2.validation_top_k
        for order in self.active_orders():
            sequence = self.stream_order(order)
            for policy in self.s2.stream_policies:
                for cap in self.s2.stream_caps:
                    if policy == "compress_val" and cap is None:
                        continue
                    for i, t in enumerate(sequence):
                        if policy != "always_separate":
                            size = min(i, cap if cap is not None else i)
                            add("P6", "gen_example", t, (size + 2) * probe_n, "SUPPORT probes (+ temporary)")
                            add("P6", "loss_example", t, (size + 1) * probe_n, "gate features")
                            add("P6", "probe_candidate", t, size, "utility features")
                            add("P6", "gen_example", t, self._examples("test", t), "arrival TEST (upper bound)")
                            if cap is not None and i >= cap:
                                pairs = size * (size - 1) if policy == "amaun_v2" else 0
                                add("P6", "probe_candidate", t, pairs, "stored-pair predictions (Eq. 17)")
                                fusions = 2 * k_val if policy == "compress_val" else 1
                                add("P6", "fusion_step", t, (fusions + 1) * steps, "cap event fusions")
                                add("P6", "gen_example", t, (fusions * 3 + 2) * self._examples("label", t),
                                    "cap event VALIDATION / re-evaluation")
            for _method in (self.s2.baselines if order.baselines else []):
                for t in sequence:
                    add("P6", "train_step", t, self._training_steps(t), f"{_method} branch")
                    add("P6", "gen_example", t, 2 * self._examples("test", t), f"{_method} arrival + final TEST")
        return items

    # -- Phase 3: pairs with an already-fused host (FR-SD.2) ------------------------------
    def fused_host_triples(self) -> list[tuple[str, str, str]]:
        """Seeded (A, B, C): fuse A into B, then measure C into the fused host.  A, B, C distinct."""
        ids = [a.adapter_id for a in self.study.initial_adapters]
        triples = list(itertools.permutations(ids, 3))
        random.Random(self.cfg.seed * 7919 + 31).shuffle(triples)
        return triples[: self.s2.fused_host_pairs]

    def _fused_host(self, a: str, b: str) -> AdapterEntry:
        """B with A fused in (the selected config), as an entry serving B's tasks then A's."""
        new, old = self.repository.retrieve(a), self.repository.retrieve(b)
        fused_id = f"host-{a}-into-{b}"
        fused, fusion = self._fuse_with(self.selected, old, new.delta, new.metadata.tasks_served[0], fused_id)
        metadata = self.runner._metadata_for(fused_id, self.tasks[old.metadata.tasks_served[0]], fused,
                                             {"fusion": fusion}, AdapterOrigin.FUSED,
                                             list(old.metadata.tasks_served) + list(new.metadata.tasks_served),
                                             parents=[b, a])
        metadata.merge_count = int(old.metadata.merge_count or 0) + 1
        return AdapterEntry(delta=fused, metadata=metadata)

    def phase3_supervision(self) -> dict[str, Any]:
        summary = super().phase3_supervision()
        extra = []
        for a, b, c in self.fused_host_triples():
            key = f"P3:fused:{c}->({a}+{b})"

            def measure(a=a, b=b, c=c) -> dict[str, Any]:
                host = self._fused_host(a, b)
                try:
                    out = self._pair_entries(self.selected, self.repository.retrieve(c), host, "supf", supervision=True)
                finally:
                    del host
                    cleanup(self.backbone.device)
                out["fused_host"] = {"merged": a, "into": b}
                return out
            try:
                extra.append(self._unit(key, measure))
            except Exception as exc:
                self.failures.append({"phase": "P3", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                log.exception("fused-host supervision pair %s failed", key)
                cleanup(self.backbone.device)
        summary["n_fused_host_pairs"] = len(extra)
        summary["fused_host_beneficial_fraction"] = (sum(m["beneficial"] for m in extra) / len(extra)) if extra else None
        return summary

    def _supervision_measurements(self) -> list[dict[str, Any]]:
        out = super()._supervision_measurements()
        for a, b, c in self.fused_host_triples():
            key = f"P3:fused:{c}->({a}+{b})"
            if self.ckpt.has_unit(key):
                out.append(self.ckpt.unit(key))
        return out

    # -- Phase 5: K independent SUPPORT draws (C4, FR-S4.3) --------------------------------
    def phase5_extras(self, task_id: str, decided: Mapping[str, Any], options: Mapping[str, Any],
                      candidates: Sequence[AdapterEntry]) -> dict[str, Any]:
        k = self.full.reuse_gate_draws
        if k <= 0 or self.reuse_gate is None:
            return {}
        return {"reuse_gate_draws": self.gate_draws(task_id, decided, options, candidates, k)}

    def gate_draws(self, task_id: str, decided: Mapping[str, Any], options: Mapping[str, Any],
                   candidates: Sequence[AdapterEntry], k: int) -> dict[str, Any]:
        """Re-run the gate and the amaun_v2 BACKBONE rule on K draws of ``probe_examples`` SUPPORT rows
        from a fixed pool.  Probe scores come from per-example scores on the pool (one generation pass
        per adapter); gate features are recomputed on each draw.  The post-training outcome (FUSE or
        CREATE) does not depend on the draw and is taken from the main decision."""
        n, pool = self.full.probe_examples, self.s2.draw_pool
        support = len(self.splits[task_id][SplitName.SUPPORT])
        pool = min(pool, support)
        if pool < n:
            raise PreconditionError(f"{task_id}: SUPPORT has {support} rows, fewer than the {n} a draw needs")
        temp = self._temp(task_id)["delta"]
        per_example = {
            "backbone": self._measure(None, task_id, split=SplitName.SUPPORT, n=pool,
                                      label=f"draws:{task_id}:backbone")["per_example_primary"],
            "temp": self._measure(temp, task_id, split=SplitName.SUPPORT, n=pool,
                                  label=f"draws:{task_id}:temp")["per_example_primary"],
        }
        main = decided["decisions"].get("amaun_v2") or {}
        after_training = main.get("option") if main.get("step", 0) >= 3 else criteria.CREATE
        acceptability = self._acceptability_table(task_id, options, candidates)
        rows = []
        for draw in range(k):
            rng = random.Random(self.cfg.seed * 104729 + draw)
            indices = sorted(rng.sample(range(pool), n))
            features = self.runner.reuse_gate_features(task_id, candidates, probe_examples=n, indices=indices)
            gate = self.reuse_gate.decide(features, run_mode=self.cfg.run_mode.value)
            score = {name: sum(values[i] for i in indices) / n for name, values in per_example.items()}
            decision = criteria.amaun_v2_order(
                reuse_choice=gate.adapter_id if gate.fired else None, backbone={"score": score["backbone"]},
                temp={"score": score["temp"]}, utilities=None, tau_u=None, equivalence=self.full.equivalence)
            option = decision["option"] if decision["step"] <= 2 else after_training
            rows.append({"draw": draw, "gate_fired": gate.fired, "gate_choice": gate.adapter_id,
                         "backbone_score": score["backbone"], "temp_score": score["temp"], "option": option,
                         "acceptable": acceptability.get(option)})
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["option"]] = counts.get(row["option"], 0) + 1
        judged = [r for r in rows if r["acceptable"] is not None]
        return {"k": k, "probe_examples": n, "pool": pool, "selection_frequency": counts,
                "acceptable_share": (sum(r["acceptable"] for r in judged) / len(judged)) if judged else None,
                "main_decision": main.get("option"), "draws": rows}

    def _acceptability_table(self, task_id: str, options: Mapping[str, Any],
                             candidates: Sequence[AdapterEntry]) -> dict[str, bool]:
        scored = self._score_task(task_id, {}, options, candidates, None)
        return {key: bool(value["acceptable"]) for key, value in (scored.get("acceptability") or {}).items()}

    # -- Phase 6: orders, caps, compression (FR-SD.4, C3) -----------------------------------
    def stream_order(self, order: StreamOrder) -> list[str]:
        tasks = list(self.s2.stream_tasks) or [t.task_id for t in self.tasks.values()]
        if order.kind == "fixed":
            return list(order.tasks or tasks)
        if order.kind == "random":
            shuffled = list(tasks)
            random.Random(self.cfg.seed * 2_654_435_761 % (2**31) + len(tasks)).shuffle(shuffled)
            return shuffled
        related = [t for t in tasks if any(t2 != t and self.pair_type(t, t2) != "unrelated" for t2 in tasks)]
        blocks: list[list[str]] = []
        for t in related:              # contiguous blocks of mutually related tasks, in config order
            for block in blocks:
                if any(self.pair_type(t, other) != "unrelated" for other in block):
                    block.append(t)
                    break
            else:
                blocks.append([t])
        related_order = [t for block in blocks for t in block]
        unrelated = [t for t in tasks if t not in related]
        return related_order + unrelated if order.kind == "related_first" else unrelated + related_order

    def phase6_stream(self) -> dict[str, Any]:
        from amaun.continual.sequential_stream import run_stream

        runs: dict[str, Any] = {}
        for order in self.active_orders():
            sequence = self.stream_order(order)
            for policy in self.s2.stream_policies:
                for cap in self.s2.stream_caps:
                    if policy == "compress_val" and cap is None:
                        continue                      # a cap rule: without a cap it is always_separate
                    name = f"{order.name}_{policy}_{self._cap_label(cap)}"
                    key = f"P6:{name}"
                    try:
                        runs[name] = self._unit(key, lambda p=policy, c=cap, n=name, s=sequence: run_stream(
                            self, policy=p, cap=c, name=n, order=s))
                    except Exception as exc:
                        self.failures.append({"phase": "P6", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                        log.exception("stream run %s failed", name)
                        cleanup(self.backbone.device)
                        continue
                    runs[name]["order_name"] = order.name
                    self._write(f"stream_{name}.json", runs[name])
            for baseline in (self.s2.baselines if order.baselines else []):
                name = f"{order.name}_{baseline}"
                key = f"P6:{name}"
                try:
                    from amaun.baselines.continual_lora import run_baseline_stream

                    runs[name] = self._unit(key, lambda b=baseline, n=name, s=sequence: run_baseline_stream(
                        self, method=b, name=n, order=s))
                except Exception as exc:
                    self.failures.append({"phase": "P6", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                    log.exception("baseline stream %s failed", name)
                    cleanup(self.backbone.device)
                    continue
                self._write(f"stream_{name}.json", runs[name])
        return {name: {k: r.get(k) for k in ("policy", "method", "cap", "order", "decision_counts",
                                             "final_repository_size", "final_repository_bytes", "mean_final_score")}
                for name, r in runs.items()}

    # -- C8: the multi-client simulation (separate entry point) ----------------------------
    def run_federated(self) -> dict[str, Any]:
        """Phases 0-4 of this backbone and seed (reused when already done), then every configured
        federated setting (``study2.federated``).  Entry point: scripts/run_federated_study2.py."""
        self.s2.check_federated_seed(self.cfg.seed)
        self._restore("all")
        for phase, function in (("P0", self.phase0_preflight), ("P1", self.phase1_seeds),
                                ("P2", self.phase2_fusion_selection), ("P3", self.phase3_supervision),
                                ("P4", self.phase4_utility)):
            if self.ckpt.phase_done(phase):
                continue
            result = function()
            if phase == "P0" and not result["ok"]:
                raise PreconditionError("preflight failed: see decision_study/preflight_full.json")
            self.ckpt.save_unit(f"phase:{phase}", result, elapsed=self._elapsed())
            self.ckpt.mark_phase(phase, elapsed=self._elapsed())
        summary = self.phase_federated()
        self._write("federated_summary.json", summary)
        return summary

    def phase_federated(self) -> dict[str, Any]:
        from amaun.federated.study2_federated import run_setting

        fed = self.cfg.section("study2").get("federated") or {}
        tasks = list(fed.get("tasks") or self.s2.stream_tasks)
        summary: dict[str, Any] = {}
        for n_clients in fed.get("clients") or [4]:
            for alpha in fed.get("alphas") or [1.0]:
                for arm in fed.get("arms") or ["gated", "fedavg_lora", "none"]:
                    name = f"fed-n{n_clients}-a{alpha}-{arm}"
                    key = f"PF:{name}"
                    try:
                        result = self._unit(key, lambda n=int(n_clients), a=float(alpha), m=arm, nm=name: run_setting(
                            self, n_clients=n, alpha=a, arm=m, tasks=tasks, round_every=int(fed.get("round_every", 2)),
                            min_rows=int(fed.get("min_client_rows", 200)),
                            method=str(fed.get("aggregation", "svd_refactor_fedavg")), name=nm))
                    except Exception as exc:
                        self.failures.append({"phase": "PF", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                        log.exception("federated setting %s failed", name)
                        cleanup(self.backbone.device)
                        continue
                    self._write(f"federated_{name}.json", result)
                    summary[name] = {k: result[k] for k in ("mean_final_score", "max_forgetting", "decision_counts",
                                                           "upload_bytes_total", "download_bytes_total")}
        summary["failures"] = [f for f in self.failures if f["phase"] == "PF"]
        return summary

    def cap_aware_stream(self, *, task_id: str, index: int, decided: Mapping[str, Any],
                         entries: Sequence[AdapterEntry]) -> dict[str, Any] | None:
        """amaun_v2 at the cap in a stream: FUSE host vs COMPRESS a stored pair vs BACKBONE (FR-S3.1)."""
        frozen = self.models.get("amaun")
        if frozen is None:
            return None
        probes = decided["probes"]
        vectors = {cid: _vector(v) for cid, v in (decided.get("features") or {}).items()}
        heads = predicted_heads(frozen, vectors, run_mode=self.cfg.run_mode.value) if vectors else {}
        host = max(heads, key=lambda c: (heads[c]["utility"], c)) if heads else None
        best_pair = self.stored_pair_prediction(entries, index)
        return criteria.cap_aware_choice(
            backbone_score=probes["backbone"]["score"], temp_score=probes["temp"]["score"],
            best_host=(host, heads[host]["primary_score"], heads[host]["forgetting"]) if host else None,
            best_pair=best_pair)

    def stored_pair_prediction(self, entries: Sequence[AdapterEntry], index: int) -> tuple[str, str, float, float] | None:
        """Eq. 17: the ordered stored pair (keep, merged) with the smallest predicted degradation."""
        frozen = self.models.get("amaun")
        if frozen is None or len(entries) < 2:
            return None
        best: tuple[float, str, str, float, float] | None = None
        for keep, merged in itertools.permutations(entries, 2):
            task = merged.metadata.tasks_served[0]
            self.runner.ensure_representation(task)
            contexts = self.runner._build_contexts(task, index, merged.delta, candidates=[keep])
            vector = self.runner.extractor.extract(contexts[keep.adapter_id])
            del contexts
            h = predicted_heads(frozen, {keep.adapter_id: vector}, run_mode=self.cfg.run_mode.value)[keep.adapter_id]
            loss = criteria.predicted_degradation(h["primary_score"], h["forgetting"])
            item = (loss, keep.adapter_id, merged.adapter_id, h["primary_score"], h["forgetting"])
            if best is None or item[:3] < best[:3]:
                best = item
        cleanup(self.backbone.device)
        return None if best is None else best[1:]

    def compress_val_decision(self, *, task_id: str, index: int, own_delta: AdapterDelta,
                              entries: Sequence[AdapterEntry], name: str) -> dict[str, Any]:
        """FR-S3.2: measure on VALIDATION the top-k FUSE hosts, the top-k stored pairs (most similar
        tasks) and BACKBONE; execute the option with the highest minimum relative score."""
        k = self.s2.validation_top_k
        probes = self.probes(task_id, entries)
        hosts = criteria.top_k_by_loss_gain(probes["candidates"], probes["backbone"]["loss"], k)
        by_id = {e.adapter_id: e for e in entries}

        def val(delta: AdapterDelta | None, task: str, label: str) -> float:
            return self._measure(delta, task, split=SplitName.VALIDATION, n=self._examples("label", task),
                                 label=label)["primary_score"]

        def relative(post: float, pre: float) -> float:
            return criteria.relative_score(post, pre)

        new_alone = val(own_delta, task_id, f"cval:{name}:{task_id}:temp")
        measured: dict[str, dict[str, float]] = {
            criteria.BACKBONE: {task_id: relative(val(None, task_id, f"cval:{name}:{task_id}:backbone"), new_alone)}}
        for host in hosts:
            entry = by_id[host]
            fused, _ = self._fuse_with(self.selected, entry, own_delta, task_id, f"cval-{name}-{index:02d}-{host}")
            scores = {task_id: relative(val(fused, task_id, f"cval:{name}:{host}:{task_id}"), new_alone)}
            for t in entry.metadata.tasks_served:
                scores[t] = relative(val(fused, t, f"cval:{name}:{host}:{t}"), val(entry.delta, t, f"cval:{name}:{host}:{t}:pre"))
            measured[f"FUSE:{host}"] = scores
            del fused
            cleanup(self.backbone.device)
        pairs = sorted(itertools.combinations(entries, 2), key=lambda p: (
            _squared_distance(p[0].metadata.task_embedding, p[1].metadata.task_embedding) or float("inf"),
            p[0].adapter_id, p[1].adapter_id))[:k]
        for keep, merged in pairs:
            fused, _ = self._fuse_with(self.selected, keep, merged.delta, merged.metadata.tasks_served[0],
                                       f"cval-{name}-{index:02d}-{keep.adapter_id}+{merged.adapter_id}")
            scores = {task_id: 1.0}
            for source in (keep, merged):
                for t in source.metadata.tasks_served:
                    scores[t] = relative(val(fused, t, f"cval:{name}:{keep.adapter_id}+{merged.adapter_id}:{t}"),
                                         val(source.delta, t, f"cval:{name}:{source.adapter_id}:{t}:pre"))
            measured[f"{criteria.COMPRESS}:{keep.adapter_id}+{merged.adapter_id}"] = scores
            del fused
            cleanup(self.backbone.device)
        choice = criteria.validation_rule_choice(measured)
        return {"option": choice["option"], "reason": choice["reason"], "measured": measured,
                "min_relative_score": choice.get("min_relative_score")}


def _vector(payload: Mapping[str, Any]):
    """A FeatureVector from the logged ``{"values": {name: value}, "missing": [...]}`` form."""
    from amaun.features.base import FeatureVector

    values = payload["values"]
    names = list(values)
    return FeatureVector(names=names, values=[values[n] for n in names], missing=list(payload.get("missing") or []),
                         family_slices={})
