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
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.metadata import AdapterOrigin
from amaun.adapters.repository import AdapterEntry
from amaun.continual import study_criteria as criteria
from amaun.continual.full_study import SAMPLE_STEP, FullStudy, predicted_heads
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
        # D-034's memory rule also covers the gradient probe of feature extraction (code review #3).
        self.runner.probe_checkpointing = bool(self.runner.train_cfg.gradient_checkpointing)
        self.runner.probe_loss_chunk = self.runner.train_cfg.output_loss_chunk
        # ... and every evaluator's teacher-forced loss (review 1.5): same mean, no full-vocabulary
        # logits at batch 16 (Gemma 4's 262k vocabulary, beside the vLLM server).
        for evaluator in {id(e): e for e in (self.final_evaluator, self.check_evaluator,
                                             self.stream_evaluator)}.values():
            evaluator.loss_chunk = self.runner.train_cfg.output_loss_chunk

    def _fusion_checkpointing(self) -> bool:
        """D-034: fusion + KD follows ``training.gradient_checkpointing`` like every other training loop."""
        return bool(self.runner.train_cfg.gradient_checkpointing)

    def _stream_loss_only_for_perplexity(self) -> bool:
        """Phase 6 reads only each TEST score's primary metric; the teacher-forced loss feeds only
        ``perplexity`` (longform's secondary metric), so other tasks skip that pass (speed review)."""
        return True

    def _output_loss_chunk(self) -> int | None:
        """D-034: fusion's task loss follows ``training.output_loss_chunk`` like every other training loop."""
        return self.runner.train_cfg.output_loss_chunk

    def _extra_preflight_checks(self) -> tuple[str, ...]:
        """Code review #3: the gradient and divergence probes of feature extraction, at their batch sizes;
        review 1.5: the chunked validation and teacher-forced losses at the training batch."""
        return ("probe_step", "eval_loss_step")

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
        # Section 1: the inherited items priced on the paths Study 2 runs -- the temporary adapter's own
        # probes once per feature extraction (probe_task), and each fusion's one-off set-up.
        for item in list(items):
            if item.kind == "probe_candidate":
                add(item.phase, "probe_task", item.task, item.count if item.phase == "P3" else 1,
                    "temporary adapter's own probes")
            if item.kind == "fusion_step" and steps and item.phase != "P2":
                add(item.phase, "fusion_setup", item.task, item.count / steps, "one-off set-up per fusion")
        # Phase 2 runs every grid variant on every ordered pair: one set-up per fusion, zero-step
        # variants (fusion_step count 0, so no item above) included (review 3.2).
        by_seed = {a.adapter_id: a.task_id for a in seeds}
        for variant in self.full.fusion_grid:
            for new_id, _ in itertools.permutations(self.full.fusion_pair_adapters, 2):
                add("P2", "fusion_setup", by_seed[new_id], 1, f"one-off set-up ({variant.name})")
        by_id = {a.adapter_id: a.task_id for a in seeds}
        for a, b, c in self.fused_host_triples():
            t_a, t_b, t_c = by_id[a], by_id[b], by_id[c]
            for t, note in ((t_a, "build the fused host"), (t_c, "fused-host supervision pair")):
                add("P3", "fusion_step", t, steps, note)
                add("P3", "fusion_setup", t, 1, note)
            add("P3", "gen_example", t_c, 2 * self._examples("label", t_c), "fused + reuse on the new task")
            for t in (t_b, t_a):
                add("P3", "gen_example", t, 2 * self._examples("label", t), "host tasks before/after")
                add("P3", "loss_example", t, loss_n)
            add("P3", "loss_example", t_c, 2 * loss_n, "validation losses")
            add("P3", "quality_example", t_c, 2 * probe_n, "gate features")
            add("P3", "probe_candidate", t_c, 1)
            add("P3", "probe_task", t_c, 1)
        draws, pool = self.full.reuse_gate_draws, self.s2.draw_pool
        for spec in self.study.evaluation_tasks:
            t = spec.task_id
            add("P5", "gen_example", t, probe_n, "temporary adapter SUPPORT probe (amaun_v2)")
            if draws:
                add("P5", "gen_example", t, 2 * pool, "draw pool: backbone and temporary adapter")
                add("P5", "quality_example", t, draws * (n + 1) * probe_n, "gate features per draw")
        k_val = self.s2.validation_top_k
        ratio = self._branch_compute_ratio()
        for order in self.active_orders():
            sequence = self.stream_order(order)
            for policy in self.s2.stream_policies:
                if policy == "always_separate":
                    continue        # own adapters (TEST cached across streams) or, at the cap, the backbone
                for cap in self.s2.stream_caps:
                    if policy == "compress_val" and cap is None:
                        continue
                    # A capped stream starts from its uncapped twin where its cap first binds (3A); where
                    # that is is not known in advance, so every step is priced (an upper bound).
                    for i, t in enumerate(sequence):
                        size, test = (min(i, cap) if cap is not None else i), self._examples("test", t)
                        at_cap = cap is not None and i >= cap
                        if policy == "compress_val":
                            if at_cap:      # below the cap it CREATEs: nothing new to score
                                add("P6", "gen_example", t, (size + 1) * probe_n, "SUPPORT probes (host choice)")
                                add("P6", "quality_example", t, (size + 1) * probe_n, "gate features")
                                add("P6", "fusion_step", t, 2 * k_val * steps, "top-k hosts and pairs (the chosen one is executed)")
                                add("P6", "fusion_setup", t, 2 * k_val, "top-k hosts and pairs")
                                add("P6", "gen_example", t, (6 * k_val + 2) * self._examples("label", t),
                                    "VALIDATION of every measured option")
                                add("P6", "stream_gen_example", t, 2 * test, "re-evaluation of the affected tasks")
                            continue
                        add("P6", "gen_example", t, (size + 2) * probe_n, "SUPPORT probes (+ temporary)")
                        add("P6", "quality_example", t, (size + 1) * probe_n, "gate features")
                        add("P6", "probe_task", t, 1, "utility features: temporary adapter")
                        add("P6", "probe_candidate", t, size, "utility features")
                        add("P6", "stream_gen_example", t, test, "arrival TEST (upper bound)")
                        if size:            # at most one FUSE or COMPRESS per arrival (upper bound)
                            add("P6", "fusion_step", t, steps, "merge (upper bound: one per arrival)")
                            add("P6", "fusion_setup", t, 1, "merge (upper bound)")
                            add("P6", "stream_gen_example", t, 2 * test, "re-evaluation after the merge (upper bound)")
                        if policy == "amaun_v2" and at_cap:      # amaun's cap fallback is BACKBONE: no extra work
                            add("P6", "probe_task", t, size, "stored-pair predictions (Eq. 17): merged adapter")
                            add("P6", "probe_candidate", t, size * (size - 1), "stored-pair predictions (Eq. 17)")
                    for t in sequence:
                        add("P6", "stream_gen_example", t, self._examples("test", t), "final TEST (upper bound)")
            for method in (self.s2.baselines if order.baselines else []):
                from amaun.baselines.continual_lora import baseline_settings
                settings = baseline_settings(self.cfg, method)
                for i, t in enumerate(sequence):
                    # Branch i trains through i frozen branches; SAPT also scores through all of them.
                    add("P6", "train_step", t, self._training_steps(t) * (1 + i * ratio), f"{method} branch")
                    # SAPT scores through every branch present: i at arrival, all of them at the end.
                    n_test = self._examples("test", t)
                    add("P6", "stream_gen_example", t, n_test * (1 + i * ratio if method == "sapt" else 1),
                        f"{method} arrival TEST")
                    add("P6", "stream_gen_example", t,
                        n_test * (1 + (len(sequence) - 1) * ratio if method == "sapt" else 1), f"{method} final TEST")
                    if method == "sapt":
                        add("P6", "gen_example", t, int(settings.get("pseudo_samples_per_task", 0)), "SAPT pseudo-inputs")
        return items

    def _branch_compute_ratio(self) -> float:
        """Compute of one extra LoRA branch relative to the backbone's (weights multiplied per token):
        what each frozen branch adds to an O-LoRA / InfLoRA / SAPT step.  The backbone's side is its
        linear layers' weights -- embeddings are lookups, and the vision / audio towers of Gemma 4 and
        Ministral 3 do not run on text.  (``backbone.frozen_parameter_count`` counts parameter
        *tensors*, not weights: dividing by it priced a branch at ~10^4 backbone steps.)"""
        import torch

        from amaun.adapters.lora import iter_lora_modules
        lora = sum(m.lora_A["default"].weight.numel() + m.lora_B["default"].weight.numel()
                   for _, m in iter_lora_modules(self.peft_model))
        skip = ("lora_", "vision", "audio", "multi_modal", "multimodal", "projector")
        base = sum(m.in_features * m.out_features for name, m in self.peft_model.named_modules()
                   if isinstance(m, torch.nn.Linear) and not any(k in name for k in skip))
        if base <= 0:
            raise PreconditionError("no backbone linear layers to price a LoRA branch against")
        return lora / base

    def _timing_probe(self) -> dict[str, Any]:
        """Study 1's probe, re-priced for the paths Study 2 runs (code_review.md section 1): validation
        losses on their own GPU path (Study 1's probe timed the quality probe, whose ECE runs on the CPU);
        generation on the scoring engine (vLLM once adopted, else HF at the evaluator's batch); Phase 6
        TEST at the stream's batch; feature extraction timed on its own code path, per call and per
        candidate."""
        from amaun.adapters.delta import AdapterDelta as _Delta
        from amaun.adapters.lora import extract_delta, zero_delta_
        from amaun.adapters.metadata import AdapterMetadata
        from amaun.data.preprocess import IGNORE_INDEX, encode_prompt, tokenize_example
        from amaun.data.splits import utility_guard
        import torch

        from amaun.data.preprocess import collate
        from amaun.features.extractor import probe_quality
        from amaun.manager.bootstrap import _validation_loss
        probe = super()._timing_probe()
        costs = probe["costs"]
        device = self.backbone.device

        def sync() -> None:
            # Timed blocks start and end with the GPU idle, as _timed_generate's do (review 2.3).
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

        features_cfg = self.cfg.section("features")
        ece_bins = int(features_cfg.get("performance", {}).get("ece_bins", 10))
        # As many examples as runner._build_contexts probes per call (max of the two feature counts).
        quality_n = max(int(features_cfg.get("semantic", {}).get("hidden_probe_examples", 8)),
                        int(features_cfg.get("performance", {}).get("max_eval_examples", 8)))
        factor = float(self.full.projection.get("generation_length_factor", 1.25))
        probe_tokens = int(self.full.projection.get("probe_decode_tokens", 16))
        batch_size = int(self.cfg.get("training.batch_size"))
        width = max(1, int(self.stream_evaluator.generation.batch_size))
        fresh = extract_delta(self.peft_model, adapter_id="probe-old")
        engines = {"generation": "vllm" if self.vllm is not None else "hf", "stream_test": self.stream_test_engine,
                   "stream_batch_size": width}
        for task_id, task in self.tasks.items():
            c = costs[task_id]
            val = list(utility_guard(self.splits[task_id]).get(SplitName.VALIDATION))
            quality = c["loss_example"]       # Study 1's probe: probe_quality on one training batch
            # The quality probe as the runs call it (review 1.2): probe_quality over pairs of examples
            # (runner._probe_batches, support_probe_batches), not one batch of training.batch_size, which
            # is cheaper per example and, on Gemma 4, a [16, T, 262k] logit spike.
            pairs = [collate(self.backbone.tokenizer, val[i : i + 2], max_input_tokens=task.max_input_tokens,
                             max_target_tokens=task.max_target_tokens, prompt_truncation=task.prompt_truncation)
                     for i in range(0, min(quality_n, len(val)), 2)]
            zero_delta_(self.peft_model)
            sync()
            start = time.perf_counter()
            probe_quality(self.peft_model, None, pairs, device, ece_bins=ece_bins)
            sync()
            c["quality_example"] = (time.perf_counter() - start) / max(1, min(quality_n, len(val)))
            n_loss = min(batch_size, len(val))
            sync()
            start = time.perf_counter()
            _validation_loss(self.peft_model, fresh, task, self.splits[task_id], self.backbone.tokenizer,
                             device, max_examples=n_loss, batch_size=batch_size, chunk=self._output_loss_chunk())
            sync()
            c["loss_example"] = loss = (time.perf_counter() - start) / max(1, n_loss)
            c["gen_example_hf"] = loss + max(0.0, c["gen_example"] - quality)
            prompts = [encode_prompt(self.backbone.tokenizer, e.prompt, max_input_tokens=task.max_input_tokens,
                                     truncation=task.prompt_truncation) for e in val[:64]]
            cap = self._generation_cap(task_id)
            k = max(2, min(probe_tokens, cap))
            with self._eval_model(fresh) as model:
                self._timed_generate(model, prompts[:width], 1)                       # warm-up
                prefill = self._timed_generate(model, prompts[:width], 1)
                per_token = max(0.0, (self._timed_generate(model, prompts[:width], k) - prefill) / (k - 1))
            targets = [sum(1 for label in tokenize_example(
                self.backbone.tokenizer, e, max_input_tokens=task.max_input_tokens,
                max_target_tokens=task.max_target_tokens, prompt_truncation=task.prompt_truncation)[1]
                if label != IGNORE_INDEX) for e in val[:64]]
            order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
            groups = [order[i : i + width] for i in range(0, len(order), width)] or [[]]
            expected = sum(min(float(cap), factor * max((targets[i] for i in g), default=0)) for g in groups) / len(groups)
            # The stream evaluator runs the teacher-forced loss pass only for a perplexity task.
            c["stream_gen_example"] = ((loss if "perplexity" in task.metrics else 0.0)
                                       + (prefill + expected * per_token) / width)
            if self.vllm is not None:
                for _ in range(2):          # the first call exports and loads the adapter
                    result = self.vllm.evaluate(task, utility_guard(self.splits[task_id]), delta=fresh,
                                                split=SplitName.VALIDATION, max_examples=64)
                c["gen_example"] = result.wall_seconds / max(1, result.n_examples)
            else:
                c["gen_example"] = c["gen_example_hf"]
            metadata = dict(task_name=task.task_name, task_type=task.task_type.value, dataset=str(task.hf_id),
                            dataset_revision=task.hf_revision, model_version="probe",
                            backbone_fingerprint=self.backbone.fingerprint, run_mode=self.cfg.run_mode.value,
                            lora_rank=self.runner.lora_spec.r, target_modules=list(self.runner.lora_spec.target_modules),
                            tasks_served=[task_id])
            candidates = [AdapterEntry(delta=_Delta(layers=fresh.layers, adapter_id=f"probe-c{i}"),
                                       metadata=AdapterMetadata(adapter_id=f"probe-c{i}", **metadata)) for i in (1, 2)]
            self.runner.ensure_representation(task_id)
            timings = []
            for count in (1, 2):
                sync()
                start = time.perf_counter()
                contexts = self.runner._build_contexts(task_id, 0, fresh, candidates=candidates[:count])
                sync()
                timings.append(time.perf_counter() - start)
                del contexts
            c["probe_candidate"] = max(0.0, timings[1] - timings[0])
            c["probe_task"] = max(0.0, timings[0] - c["probe_candidate"])
            zero_delta_(self.peft_model)
        del fresh
        cleanup(self.backbone.device)
        probe["engines"] = engines
        probe["note"] = ("probe costs on this host, each on its own path (code_review.md section 1): loss_example "
                         "= validation loss (chunked output loss), quality_example = quality probe on pairs of "
                         "examples as the runs call it, gen_example = the scoring engine, "
                         "stream_gen_example = HF at the stream batch, probe_task/probe_candidate = feature extraction")
        return probe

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
                extra.append(self._unit(key, measure, retry_oom=True))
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
        CREATE) does not depend on the draw: the main decision's, or its utilities' when it stopped
        before step 3."""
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
        if main.get("step", 0) >= 3:
            after_training = main.get("option")
        else:   # the main decision stopped at REUSE or BACKBONE: steps 3-4 from its utilities (code review #9)
            frozen = self.models.get(self._family("amaun_v2"))
            after_training = criteria.post_training_step(
                (decided.get("utilities") or {}).get(self._family("amaun_v2")),
                frozen.thresholds.tau_u if frozen is not None else None)["option"]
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
                temp={"score": score["temp"]}, utilities=None, tau_u=None, equivalence=self.full.equivalence,
                interval_scale=self.interval_scale(task_id))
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
                    # 3A: an uncapped stream hands each capped twin its state where that cap first binds.
                    forks = [(f"{order.name}_{policy}_{self._cap_label(c)}", c)
                             for c in self.s2.stream_caps if cap is None and c is not None]
                    try:
                        runs[name] = self._unit(key, lambda p=policy, c=cap, n=name, s=sequence, f=forks: run_stream(
                            self, policy=p, cap=c, name=n, order=s, fork_into=f), retry_oom=True)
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
                        self, method=b, name=n, order=s), retry_oom=True)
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
        probes = decided["probes"]
        if self.full.fuse_step == SAMPLE_STEP:
            # D-042: the FUSE host and its predicted outcome come from the sample-correction model; the
            # stored-pair (COMPRESS) prediction keeps the registered utility model's heads.
            choice = (decided.get("sample") or {}).get("choice")
            best_host = (choice["host_id"], choice["retention"], choice["forgetting"]) if choice else None
        else:
            frozen = self.models.get("amaun")
            if frozen is None:
                return None
            vectors = {cid: _vector(v) for cid, v in (decided.get("features") or {}).items()}
            heads = predicted_heads(frozen, vectors, run_mode=self.cfg.run_mode.value) if vectors else {}
            host = max(heads, key=lambda c: (heads[c]["utility"], c)) if heads else None
            best_host = (host, heads[host]["primary_score"], heads[host]["forgetting"]) if host else None
        best_pair = self.stored_pair_prediction(entries, index)
        return criteria.cap_aware_choice(
            backbone_score=probes["backbone"]["score"], temp_score=probes["temp"]["score"],
            best_host=best_host, best_pair=best_pair, interval_scale=self.interval_scale(task_id))

    def stored_pair_prediction(self, entries: Sequence[AdapterEntry], index: int) -> tuple[str, str, float, float] | None:
        """Eq. 17: the ordered stored pair (keep, merged) with the smallest predicted degradation."""
        frozen = self.models.get("amaun")
        if frozen is None or len(entries) < 2:
            return None
        best: tuple[float, str, str, float, float] | None = None
        # Every ordered pair (keep, merged); the merged adapter's own probes (it plays A_temp) are
        # computed once per merged adapter, not once per pair (3A).  The minimum is order-independent.
        for merged in entries:
            keeps = [e for e in entries if e is not merged]
            task = merged.metadata.tasks_served[0]
            self.runner.ensure_representation(task)
            contexts = self.runner._build_contexts(task, index, merged.delta, candidates=keeps)
            vectors = {keep.adapter_id: self.runner.extractor.extract(contexts[keep.adapter_id]) for keep in keeps}
            del contexts
            heads = predicted_heads(frozen, vectors, run_mode=self.cfg.run_mode.value)
            for keep in keeps:
                h = heads[keep.adapter_id]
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

        def relative(post: float, pre: float, task: str) -> float:
            # D-027 (code review #7): an interval-scale task keeps a share of its gain over zero-shot.
            zero_shot = self._zero_shot(task, split=SplitName.VALIDATION, n=self._examples("label", task))
            return criteria.task_retention(post, pre, zero_shot)

        built: dict[str, tuple[AdapterDelta, dict[str, Any]]] = {}
        new_alone = val(own_delta, task_id, f"cval:{name}:{task_id}:temp")
        measured: dict[str, dict[str, float]] = {
            criteria.BACKBONE: {task_id: relative(val(None, task_id, f"cval:{name}:{task_id}:backbone"), new_alone,
                                                  task_id)}}
        for host in hosts:
            entry = by_id[host]
            fused, record = self._fuse_with(self.selected, entry, own_delta, task_id, f"cval-{name}-{index:02d}-{host}")
            scores = {task_id: relative(val(fused, task_id, f"cval:{name}:{host}:{task_id}"), new_alone, task_id)}
            for t in entry.metadata.tasks_served:
                scores[t] = relative(val(fused, t, f"cval:{name}:{host}:{t}"), val(entry.delta, t, f"cval:{name}:{host}:{t}:pre"),
                                     t)
            measured[f"FUSE:{host}"] = scores
            built[f"FUSE:{host}"] = (fused, record)
            del fused
            cleanup(self.backbone.device)
        pairs = sorted(itertools.combinations(entries, 2),
                       key=lambda p: (pair_distance(p[0], p[1]), p[0].adapter_id, p[1].adapter_id))[:k]
        for keep, merged in pairs:
            # As the stream executes a COMPRESS: merged's first task gives the CE term (D-032), KD protects
            # keep's tasks and merged's other tasks (review 2.5).
            fused, record = self._fuse_with(self.selected, keep, merged.delta, merged.metadata.tasks_served[0],
                                            f"cval-{name}-{index:02d}-{keep.adapter_id}+{merged.adapter_id}",
                                            new_protected=merged.metadata.tasks_served[1:])
            scores = {task_id: 1.0}
            for source in (keep, merged):
                for t in source.metadata.tasks_served:
                    scores[t] = relative(val(fused, t, f"cval:{name}:{keep.adapter_id}+{merged.adapter_id}:{t}"),
                                         val(source.delta, t, f"cval:{name}:{source.adapter_id}:{t}:pre"), t)
            measured[f"{criteria.COMPRESS}:{keep.adapter_id}+{merged.adapter_id}"] = scores
            built[f"{criteria.COMPRESS}:{keep.adapter_id}+{merged.adapter_id}"] = (fused, record)
            del fused
            cleanup(self.backbone.device)
        choice = criteria.validation_rule_choice(measured)
        chosen = built.get(choice["option"])
        del built
        # 3A: the stream executes the very adapter measured here (``prebuilt``, never checkpointed).
        return {"option": choice["option"], "reason": choice["reason"], "measured": measured,
                "min_relative_score": choice.get("min_relative_score"),
                **({"prebuilt": {"option": choice["option"], "delta": chosen[0], "fusion": chosen[1]}} if chosen else {})}


def check_run_preconditions(cfg: Any, *, results_root: Any, resume: bool, federated: bool = False,
                            strict: bool = True) -> list[str]:
    """Every guard of a Study 2 session, before it writes anything into the run directory (review 3.7):
    the (backbone, seed) registration (D-034), the reportable-run gate for ``actual`` runs (seeds,
    a clean git tree unless ``experiment.allow_dirty_git``, ``curriculum.repository_init``), and the
    checkpoint: an existing run is continued only with ``--resume`` and under its own config hash.
    Returns the reportable-run problems (raised when ``strict``)."""
    import json
    from pathlib import Path

    from amaun.experiment import check_reportable_preconditions
    from amaun.utils.paths import run_paths

    registered = Study2Config.from_config(cfg.section("study2"))
    registered.check_seed(cfg.backbone.name, cfg.seed)
    if federated:
        registered.check_federated_seed(cfg.seed)
    problems = check_reportable_preconditions(cfg, strict=strict)
    state = Path(run_paths(cfg, base=results_root).root) / "decision_study" / "checkpoint" / "state.json"
    if state.exists():
        if not resume:
            raise PreconditionError(f"a checkpoint already exists at {state}; pass --resume to continue that run "
                                    "(nothing was written)")
        recorded = json.loads(state.read_text()).get("config_hash")
        if recorded != cfg.config_hash:
            raise PreconditionError(f"refusing to resume: {state} was written under config hash "
                                    f"{str(recorded)[:12]}, this session resolves to {cfg.config_hash[:12]} "
                                    "(nothing was written)")
    return problems


def check_data_unchanged(path: Any, payload: Mapping[str, Any]) -> bool:
    """On a resume: the splits must be the ones the run started with.  True when ``path`` already holds
    the same split sizes (the file is then kept as the first session wrote it)."""
    import json
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return False
    before = json.loads(path.read_text()).get("split_sizes")
    if before != json.loads(json.dumps(payload.get("split_sizes"))):
        raise PreconditionError(f"the splits differ from the ones this run started with ({path}); refusing to resume")
    return True


def pair_distance(a: AdapterEntry, b: AdapterEntry) -> float:
    """Task-embedding distance of a stored pair for compress_val; a missing embedding sorts last, and an
    exact 0.0 is the closest pair, not a missing one (code review #6)."""
    d = _squared_distance(a.metadata.task_embedding, b.metadata.task_embedding)
    return float("inf") if d is None else d


def _vector(payload: Mapping[str, Any]):
    """A FeatureVector from the logged ``{"values": {name: value}, "missing": [...]}`` form."""
    from amaun.features.base import FeatureVector

    values = payload["values"]
    names = list(values)
    return FeatureVector(names=names, values=[values[n] for n in names], missing=list(payload.get("missing") or []),
                         family_slices={})
