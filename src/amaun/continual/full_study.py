"""The l4_full_study: one resumable run that tests the whole AMAUN decision method.

Specification: docs/l4_next_run_prompt.md.  Requirements, design and task list:
specs/l4_full_study/.  Decisions the prompt leaves open: docs/decision_register.md D-017 - D-024.

Phases (each unit of work is checkpointed, see :mod:`amaun.continual.study_state`):

0. **Preflight** -- run-1 split integrity (D-022), content leakage audit, worst-case memory with
   the most memory-hungry fusion setting (22.5 GB limit), a timing probe and the full-run time
   projection (fails above ``time_budget_hours``), BERTScore encoder loadable.
1. **Seeds** -- load seed-sum / seed-qa / seed-sentiment from run 1, train the others; zero-shot and
   standalone VALIDATION and TEST scores, computed once (R1).
2. **Fusion selection** -- the fusion grid on the run-1 pairs, on VALIDATION; one config chosen by
   :func:`amaun.continual.study_criteria.select_fusion_config`.
3. **Supervision** -- every ordered pair of seeds with the selected config; measured labels.
4. **Utility** -- gate, leave-one-new-task-out CV, tau from out-of-fold, refit; reuse gate and the
   fixed-rule threshold on the same measurements.  Everything is frozen here.
5. **Evaluation tasks** -- temp adapter, eligibility (VALIDATION), every policy's decision (SUPPORT
   only, logged), then TEST: CREATE, BACKBONE, REUSE x n, the measured FUSE set; policy tables
   without and with the adapter cap.
6. **Sequential stream** -- see :mod:`amaun.continual.sequential_stream`.
7. **Memory audit and repeatability** -- one identical fusion repeated; memory and score spread.

Leakage: phases 1-4 and every decision read TRAIN / VALIDATION / SUPPORT only.  TEST is read for
reporting in phase 1 and, per evaluation task, only after that task's decisions are logged.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.lora import MergedWeights, extract_delta, load_delta_into, zero_delta_
from amaun.adapters.metadata import AdapterMetadata, AdapterOrigin
from amaun.adapters.repository import AdapterEntry, AdapterRepository
from amaun.baselines.strategies import (
    AlwaysMergeStrategy,
    SimilarityConfig,
    SimilaritySelectionStrategy,
)
from amaun.config import ResolvedConfig, _deep_merge
from amaun.continual import study_criteria as criteria
from amaun.continual import study_scoring
from amaun.continual.data_integrity import load_reference, verify_reference_splits
from amaun.continual.decision_study import DecisionStudy, _Clock, worst_case_examples
from amaun.continual.study_state import StudyCheckpoint
from amaun.continual.time_projection import WorkItem, merge_costs, project, run1_unit_costs, summarise_items
from amaun.data.loaders import BatchPlan, GuardedLoader
from amaun.data.preprocess import IGNORE_INDEX, collate, encode_prompt, tokenize_example
from amaun.data.registry import TaskSpec
from amaun.data.splits import (
    SplitName,
    TaskSplits,
    evaluator_guard,
    manager_guard,
    trainer_guard,
    utility_guard,
)
from amaun.errors import PreconditionError
from amaun.evaluation.bertscore import BERTScoreConfig, BERTScorer
from amaun.features.base import FeatureVector
from amaun.features.extractor import probe_quality
from amaun.features.normalizer import FeatureNormalizer
from amaun.fusion.layerwise import FusionConfig
from amaun.fusion.optimize import run_fusion_kd
from amaun.manager.bootstrap import _loss_to_score, _validation_loss
from amaun.manager.decision import Thresholds
from amaun.manager.retrieval import score_candidates
from amaun.manager.sample_utility import (ForgettingModel, SampleRow, host_features, p_acceptable, retention_check,
                                          simple_rule_host, unchanged_share)
from amaun.manager.reuse_gate import GateExample, ReuseGate, ReuseGateConfig
from amaun.utils.atomic import atomic_write_text
from amaun.manager.targets import SupervisionExample, SupervisionSet, measure_outcome_targets
from amaun.manager.utility_cv import FitGate, Holdout, fit_revised, fit_with_cv, revised_specs
from amaun.manager.utility_network import load_utility_model
from amaun.models.backbone import assert_fingerprint_unchanged
from amaun.training.kd import KDConfig
from amaun.training.lora_trainer import TrainingConfig, train_adapter
from amaun.utils.logging import get_logger
from amaun.utils.paths import assert_write_allowed
from amaun.utils.resources import cleanup, memory_snapshot, stability_report

log = get_logger("continual.full_study")

FULL_POLICIES = ("amaun", "amaun_train_first", "amaun_v0", "probe_rule", "fixed_rule", "always_separate",
                 "always_merge", "reuse_only", "fuse_only", "amaun_v2", "sample_rule")
#: Policies that decide with a utility model (D-029: ``amaun_v0`` is the first-fit network;
#: D-031: ``amaun_v2`` is the Study 2 order, C1/C3).
UTILITY_POLICIES = ("amaun", "amaun_train_first", "amaun_v0", "amaun_v2")
#: Policies whose REUSE comes from the pre-training gate.
GATE_POLICIES = ("amaun", "amaun_v0", "amaun_v2")
#: D-042: ``full_study.fuse_step``.  ``utility_network`` is the registered step (U >= tau_u from the
#: frozen utility model); ``sample_correction`` decides FUSE from a sample of each fused host.
FUSE_STEPS = ("utility_network", "sample_correction")
SAMPLE_STEP = "sample_correction"
#: Policies whose fuse step D-042 replaces (``amaun_v0`` keeps the first-fit network).
SAMPLE_POLICIES = ("amaun", "amaun_train_first", "amaun_v2")
PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")

#: D-040: a unit with no side effects (Phase 2's grid, Phase 3's pairs) that runs out of GPU memory
#: waits and runs again instead of failing in seconds.  The run host's cards are shared, and another
#: user's job can take a card's free memory.  D-041: such a job held a card for over an hour, so a
#: unit now waits up to 8 hours (160 attempts 3 minutes apart), and Phases 5 and 6 retry too.  Module
#: constants, not config keys, so a resumed run keeps its config hash.
OOM_RETRY_ATTEMPTS = 160
OOM_RETRY_WAIT_SECONDS = 180.0


def is_cuda_oom(exc: BaseException) -> bool:
    """True for PyTorch's out-of-memory error on any device, or a RuntimeError that reports it."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def compute_with_oom_retry(key: str, compute, device: str, *, attempts: int | None = None,
                           wait: float | None = None, sleep=time.sleep) -> tuple[Any, int]:
    """Run ``compute``; on running out of GPU memory, collect garbage, wait and run it again, up to
    ``attempts`` more times.  Returns ``(result, retries)``.  Any other error, or the last
    out-of-memory error, propagates unchanged.  The cache is not released between attempts: the
    memory the run already holds stays its own."""
    attempts = OOM_RETRY_ATTEMPTS if attempts is None else attempts
    wait = OOM_RETRY_WAIT_SECONDS if wait is None else wait
    retries = 0
    while True:
        try:
            return compute(), retries
        except Exception as exc:
            if not is_cuda_oom(exc) or retries >= attempts:
                raise
            first_line = (str(exc).splitlines() or [""])[0][:200]
        # Outside the except block, so the traceback (and the tensors its frames hold) is gone
        # before garbage is collected.
        retries += 1
        log.warning("unit %s: out of GPU memory (%s); retry %d of %d in %.0f s",
                    key, first_line, retries, attempts, wait)
        cleanup(device)
        sleep(wait)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass
class FusionVariant:
    name: str
    reference: bool
    fusion: FusionConfig
    kd: KDConfig
    raw: dict[str, Any]


@dataclass
class FullStudyConfig:
    reference_run: str | None
    reuse_adapters_dir: str | None
    reuse_adapter_ids: list[str]
    reference_tasks: list[str]
    fusion_grid: list[FusionVariant]
    fusion_pair_adapters: list[str]
    label_examples: dict[str, int]
    eligibility_examples: dict[str, int]
    test_examples: dict[str, int]
    probe_examples: int
    fuse_top_k: int | None          # None (Study 2, FR-SD.3): FUSE into every candidate
    policies: list[str]
    caps: list[int | None]
    fit_gate: FitGate
    related_groups: list[list[str]]
    stream: dict[str, Any]
    memory_limit_bytes: int | None
    projection: dict[str, Any]
    equivalence: float
    forgetting: float
    eligibility_threshold: float
    bootstrap_resamples: int
    utility_models: dict[str, Any] | None = None
    # ---- Study 2 switches (D-031); absent = Study 1 behaviour --------------------------------
    cost_basis: str = "adapters"                                  # C2
    sensitivity: list[tuple[float, float]] = field(default_factory=list)   # C2: (eq, forgetting)
    require_byte_saving: bool = False                             # C2: Phase 2 eligibility
    utility_cv: dict[str, Any] = field(default_factory=dict)      # C5: holdout, nested_selection
    reuse_gate_draws: int = 0                                     # C4: K independent SUPPORT draws
    # ---- D-042: the fuse step; absent = the registered step ------------------------------------
    fuse_step: str = "utility_network"
    sample_examples: int = 32           # SUPPORT examples per served task in each fused host's old-task sample
    sample_new_examples: int = 128      # SUPPORT examples of the new task, on the chosen host only
    sample_hosts: int | None = None     # None: sample every candidate; k: the k best by probe-loss gain
    sample_threshold: float = 0.5       # FUSE when P(forgetting ok) x P(retention ok) >= this
    sample_bootstrap: int = 400         # paired-bootstrap resamples for the new task's retention SE

    @classmethod
    def from_config(cls, cfg: ResolvedConfig, *, lora_learning_rate: float) -> "FullStudyConfig":
        section = cfg.section("full_study")
        grid = []
        for item in section["fusion_grid"]:
            fusion_raw = _deep_merge(cfg.section("fusion"), item.get("fusion") or {})
            kd_raw = _deep_merge(cfg.section("kd"), item.get("kd") or {})
            grid.append(FusionVariant(
                name=str(item["name"]), reference=bool(item.get("reference", False)),
                fusion=FusionConfig.from_config(fusion_raw, lora_learning_rate=lora_learning_rate),
                kd=KDConfig.from_config(kd_raw), raw={"fusion": fusion_raw, "kd": kd_raw},
            ))
        if len({v.name for v in grid}) != len(grid):
            raise PreconditionError("full_study.fusion_grid has duplicate names")
        policies = list(section["policies"])
        unknown = [p for p in policies if p not in FULL_POLICIES]
        if unknown:
            raise PreconditionError(f"unknown full_study policies {unknown}; known: {list(FULL_POLICIES)}")
        sample = section.get("sample_step") or {}
        fuse_step = str(section.get("fuse_step", "utility_network"))
        if fuse_step not in FUSE_STEPS:
            raise PreconditionError(f"full_study.fuse_step must be one of {list(FUSE_STEPS)}, not {fuse_step!r}")
        if "sample_rule" in policies and fuse_step != SAMPLE_STEP:
            raise PreconditionError("the sample_rule policy needs full_study.fuse_step: sample_correction (D-042)")
        reuse = section.get("reuse_adapters") or {}
        limit = section.get("memory_limit_gb")
        rules = section.get("criteria") or {}
        return cls(
            reference_run=section.get("reference_run"),
            reuse_adapters_dir=reuse.get("dir"),
            reuse_adapter_ids=list(reuse.get("ids") or []),
            reference_tasks=list(section.get("reference_tasks") or []),
            fusion_grid=grid,
            fusion_pair_adapters=list(section["fusion_pair_adapters"]),
            label_examples={str(k): int(v) for k, v in section["label_examples"].items()},
            eligibility_examples={str(k): int(v) for k, v in section["eligibility_examples"].items()},
            test_examples={str(k): int(v) for k, v in section["test_examples"].items()},
            probe_examples=int(section["probe_examples"]),
            fuse_top_k=None if section["fuse_top_k"] is None else int(section["fuse_top_k"]),
            policies=policies,
            caps=[None if c is None else int(c) for c in section["caps"]],
            fit_gate=FitGate.from_config(section["utility_fit_gate"]),
            related_groups=[list(g) for g in section.get("related_groups") or []],
            stream=dict(section["stream"]),
            memory_limit_bytes=None if limit is None else int(float(limit) * 1e9),
            projection=dict(section.get("projection") or {}),
            equivalence=float(rules.get("equivalence", criteria.EQUIVALENCE)),
            forgetting=float(rules.get("forgetting", criteria.FORGETTING)),
            eligibility_threshold=float(rules.get("eligibility", criteria.ELIGIBILITY)),
            bootstrap_resamples=int(rules.get("bootstrap_resamples", 1000)),
            utility_models=dict(section["utility_models"]) if section.get("utility_models") else None,
            cost_basis=str(rules.get("cost_basis", "adapters")),
            sensitivity=[(float(eq), float(f)) for eq, f in (rules.get("sensitivity") or [])],
            require_byte_saving=bool((section.get("fusion_selection") or {}).get("require_byte_saving", False)),
            utility_cv=dict(section.get("utility_cv") or {}),
            reuse_gate_draws=int(section.get("reuse_gate_draws", 0)),
            fuse_step=fuse_step,
            sample_examples=int(sample.get("examples", 32)),
            sample_new_examples=int(sample.get("new_task_examples", 128)),
            sample_hosts=None if sample.get("hosts") is None else int(sample["hosts"]),
            sample_threshold=float(sample.get("threshold", 0.5)),
            sample_bootstrap=int(sample.get("bootstrap", 400)),
        )

    def variant(self, name: str) -> FusionVariant:
        return next(v for v in self.fusion_grid if v.name == name)


@dataclass
class UtilityModel:
    """A frozen utility model with the normaliser and thresholds it was fitted with."""

    model: Any
    normalizer: FeatureNormalizer
    thresholds: Thresholds


class _ResumableClock(_Clock):
    """The run-1 budget clock, counting the wall time spent before a resume."""

    def __init__(self, hours: float, *, elapsed_before: float) -> None:
        super().__init__(hours)
        self.elapsed_before = elapsed_before

    @property
    def elapsed(self) -> float:
        return self.elapsed_before + (time.perf_counter() - self.start)


def predicted_heads(frozen: "UtilityModel", vectors: Mapping[str, FeatureVector], *,
                    run_mode: str) -> dict[str, dict[str, float]]:
    """Per candidate: the scalar utility and every head in measured units (C3)."""
    ids = sorted(vectors)
    rows = [frozen.normalizer.transform(vectors[i], run_mode=run_mode) for i in ids]
    batch = torch.tensor(rows, dtype=torch.float32)
    model = frozen.model
    model.eval()
    with torch.no_grad():
        utility = model.utility(batch)
        raw = model.predict_outcomes_raw(batch)
    return {cid: {"utility": float(utility[i]),
                  **{head: float(raw[i, j]) for j, head in enumerate(model.heads)}}
            for i, cid in enumerate(ids)}


def _safe(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", label)[:180]


# --------------------------------------------------------------------------------------
# The study
# --------------------------------------------------------------------------------------


class FullStudy(DecisionStudy):
    def __init__(self, *, cfg: ResolvedConfig, backbone: Any, tasks: Sequence[TaskSpec],
                 splits: Mapping[str, TaskSplits], tracker: Any, resume: bool = False,
                 data_payload: Mapping[str, Any] | None = None) -> None:
        super().__init__(cfg=cfg, backbone=backbone, tasks=tasks, splits=splits, tracker=tracker)
        self.full = FullStudyConfig.from_config(cfg, lora_learning_rate=self.runner.train_cfg.learning_rate)
        self.data_payload = dict(data_payload or {})
        self.ckpt = StudyCheckpoint(tracker.paths.root / "decision_study" / "checkpoint" / "state.json",
                                    config_hash=cfg.config_hash, experiment_id=cfg.experiment_id, resume=resume)
        self.clock = _ResumableClock(self.study.time_budget_hours, elapsed_before=self.ckpt.elapsed_before)
        self.predictions_dir = tracker.paths.root / "decision_study" / "predictions"
        self._hash_memo: dict[int, tuple[AdapterDelta, str]] = {}
        self.temp: dict[str, dict[str, Any]] = {}            # task -> {"delta", "entry", "record"}
        self.seed_by_task: dict[str, str] = {a.task_id: a.adapter_id for a in self.study.initial_adapters}
        #: Frozen utility models by policy family: "amaun" (the D-029 selection, or the first-fit
        #: network without ``full_study.utility_models``) and "amaun_v0" (the first-fit network).
        self.models: dict[str, UtilityModel | None] = {"amaun": None, "amaun_v0": None}
        #: D-042: the forgetting model (``fuse_step: sample_correction``), fitted in Phase 4.
        self.sample_model: ForgettingModel | None = None
        #: D-042: fused adapters a Phase 5 decision sampled, reused when the same option is measured.
        self._sampled_fusions: dict[str, tuple[AdapterDelta, dict[str, Any]]] = {}
        self.reuse_gate = None
        self.selected: FusionVariant | None = None

        #: D-026: every generating evaluation runs with the adapter merged into the base weights.
        self.merger = MergedWeights(self.peft_model) if cfg.get("evaluation.merged_weights", False) else None

        scorer_cfg = cfg.get("evaluation.bertscore", None)
        self.bertscorer = (BERTScorer(BERTScoreConfig.from_config(scorer_cfg), device=backbone.device)
                           if scorer_cfg else None)
        if self.bertscorer is not None:
            for evaluator in (self.final_evaluator, self.check_evaluator):
                evaluator.scorers["bertscore_f1"] = self.bertscorer

        #: C6 (D-031): generation through a vLLM server, only once validated against this path.
        self.vllm = None
        #: D-032: the sequential stream's TEST scores stay on HF, since SAPT (compared there) has no
        #: vLLM path; every arm's are generated at ``evaluation.stream_test_batch_size``.
        backend = str(cfg.get("evaluation.stream_test_backend", "hf"))
        if backend not in ("hf", "vllm"):
            raise PreconditionError(f"evaluation.stream_test_backend must be hf or vllm, not {backend!r}")
        self.stream_test_engine = "hf_stream" if backend == "hf" else "vllm"
        registered = self.final_evaluator.generation
        stream_batch = int(cfg.get("evaluation.stream_test_batch_size", registered.batch_size))
        self.stream_evaluator = self.final_evaluator
        if stream_batch != registered.batch_size:
            self.stream_evaluator = copy.copy(self.final_evaluator)        # shares the scorers
            self.stream_evaluator.generation = replace(registered, batch_size=stream_batch)
        if self._stream_loss_only_for_perplexity():
            if self.stream_evaluator is self.final_evaluator:
                self.stream_evaluator = copy.copy(self.final_evaluator)
            self.stream_evaluator.loss_only_for_perplexity = True
        if str(cfg.get("evaluation.backend", "hf")) == "vllm":
            from amaun.evaluation.vllm_backend import VLLMClient, VLLMEvaluator, scoring_server_config, serves_backbone

            client = VLLMClient(scoring_server_config(cfg.get("evaluation.vllm")),
                                target_modules=self.runner.lora_spec.target_modules,
                                base_model=str(cfg.backbone.model_id))
            if not client.health():
                raise PreconditionError(f"evaluation.backend=vllm but no healthy server at {client.config.base_url}")
            root = client.served_root()
            if not serves_backbone(root, model_id=str(cfg.backbone.model_id), revision=cfg.backbone.revision):
                raise PreconditionError(f"the vLLM server at {client.config.base_url} serves {root!r}, not "
                                        f"{cfg.backbone.model_id}@{cfg.backbone.revision}")
            log.info("vLLM scoring server %s serving %s", client.config.base_url, root)
            generation = self.final_evaluator.generation
            if generation.do_sample or generation.num_beams != 1:
                raise PreconditionError("the vLLM scoring path is greedy only (do_sample false, num_beams 1)")
            self.vllm = VLLMEvaluator(backbone, client, max_new_tokens=generation.max_new_tokens,
                                      repetition_penalty=generation.repetition_penalty,
                                      scorers=self.final_evaluator.scorers)

        if self.ckpt.resumed:
            # Failures of phases already done are part of the run's record (review 3.3); those of an
            # unfinished phase are dropped, since that phase reruns its failed units.
            self.failures = [f for f in self.ckpt.state.get("failures", [])
                             if self.ckpt.phase_done(str(f.get("phase")))] + list(self.failures)
            self.repository = AdapterRepository.load(
                tracker.paths.adapters, backbone_fingerprint=backbone.fingerprint,
                journal_path=tracker.paths.repository_events)
            self.runner.repository = self.repository

    # -- writing ------------------------------------------------------------------
    def _elapsed(self) -> float:
        return self.clock.elapsed - self.ckpt.elapsed_before

    def _unit(self, key: str, compute, *, retry_oom: bool = False) -> Any:
        """Return a finished unit's stored result, or compute, store and return it.  ``retry_oom``
        (D-040, D-041) is only for units a retry can rerun from the start: no side effects, or only
        finished inner units and checkpointed state that the rerun picks up as a resume would."""
        if self.ckpt.has_unit(key):
            return self.ckpt.unit(key)
        if retry_oom:
            result, retries = compute_with_oom_retry(key, compute, self.backbone.device)
            if retries:
                self.ckpt.state.setdefault("oom_retries", {})[key] = retries
        else:
            result = compute()
        self.ckpt.save_unit(key, result, elapsed=self._elapsed())
        return result

    def _write_predictions(self, label: str, rows: Sequence[Mapping[str, Any]]) -> str:
        path = self.predictions_dir / f"{_safe(label)}.jsonl"
        assert_write_allowed(path, self.cfg.run_mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        return str(path.relative_to(self.tracker.paths.root))

    # -- measured primitives ------------------------------------------------------
    def _delta_key(self, delta: AdapterDelta | None) -> str:
        if delta is None:
            return "backbone"
        memo = self._hash_memo.get(id(delta))
        if memo is None or memo[0] is not delta:
            memo = (delta, delta.content_hash())
            self._hash_memo[id(delta)] = memo
        return memo[1]

    def _examples(self, kind: str, task_id: str) -> int:
        table = {"label": self.full.label_examples, "eligibility": self.full.eligibility_examples,
                 "test": self.full.test_examples}[kind]
        if task_id in table:
            return table[task_id]
        task = self.tasks[task_id]
        if task.duplicate_of and task.duplicate_of in table:
            return table[task.duplicate_of]
        raise PreconditionError(f"full_study.{kind}_examples has no entry for task '{task_id}'")

    def _engine(self, engine: str | None) -> str:
        """The path that scores one measurement: HF unless the vLLM backend is on (C6), where
        ``engine="hf"`` keeps it on HF; ``"hf_stream"`` is HF at the stream's batch size (D-032)."""
        if engine not in (None, "hf", "vllm", "hf_stream"):
            raise ValueError(f"engine must be hf, hf_stream or vllm, not {engine!r}")
        if engine == "hf_stream":
            return engine
        return "hf" if self.vllm is None else (engine or "vllm")

    def _engine_key(self, engine: str) -> str:
        """The cache-key suffix of an engine: none for the registered HF path, so Study 1's keys hold."""
        if engine == "vllm":
            return "|vllm"
        batch = self.stream_evaluator.generation.batch_size
        if engine == "hf_stream" and batch != self.final_evaluator.generation.batch_size:
            return f"|hf_b{batch}"
        return ""

    def scoring_label(self, engine: str | None) -> str:
        """How a measurement on ``engine`` is generated, as the result files record it."""
        engine = self._engine(engine)
        if engine == "vllm":
            return "vllm"
        evaluator = self.stream_evaluator if engine == "hf_stream" else self.final_evaluator
        return f"hf (batch {evaluator.generation.batch_size})"

    def _measure(self, delta: AdapterDelta | None, task_id: str, *, split: SplitName, n: int,
                 label: str, engine: str | None = None) -> dict[str, Any]:
        """Generate and score ``n`` examples of ``split`` with ``delta`` installed (None = backbone).

        Cached by (adapter content, task, split, n, engine) in the checkpoint: a frozen adapter's
        greedy output cannot change, so every reuse of a measurement is exact (R1, R3).  A vLLM score
        is never served where an HF one was asked for (D-032), so the engine is part of the key.
        """
        engine = self._engine(engine)
        key = f"{self._delta_key(delta)}|{task_id}|{split.value}|{n}" + self._engine_key(engine)
        cache = self.ckpt.cache("evaluations")
        if key in cache:
            return cache[key]
        task = self.tasks[task_id]
        guard = {SplitName.TEST: evaluator_guard, SplitName.SUPPORT: manager_guard}.get(
            split, utility_guard)(self.splits[task_id])
        self.monitor.record(f"eval:{label}:before")
        result = self._evaluate(delta, task, guard, split=split, n=n, engine=engine)
        self.monitor.record(f"eval:{label}:after")
        primary = task.primary_score
        record = {
            "task_id": task_id, "adapter_id": result.adapter_id, "split": split.value, "label": label,
            "engine": engine,
            "primary_score": result.primary_score, "primary_score_name": result.primary_score_name,
            "metrics": result.metrics, "mean_token_loss": result.mean_token_loss,
            "n_examples": result.n_examples, "wall_seconds": result.wall_seconds,
            "sample_predictions": result.sample_predictions,
            "per_example_primary": [row["scores"].get(primary) for row in result.per_example],
            "predictions_file": self._write_predictions(label, result.per_example),
        }
        self.tracker.log_metric(phase=f"decision_study:{label}", **{
            k: v for k, v in record.items() if k not in ("sample_predictions", "per_example_primary")})
        cache[key] = record
        self.ckpt.save_soon(elapsed=self._elapsed())
        return record

    def _evaluate(self, delta: AdapterDelta | None, task: TaskSpec, guard: Any, *, split: SplitName,
                  n: int, engine: str | None = None) -> Any:
        """Generate and score with ``delta`` (None = backbone): merged (D-026) or installed as LoRA,
        or through the vLLM server (C6) unless ``engine="hf"``."""
        engine = self._engine(engine)
        if engine == "vllm":
            return self.vllm.evaluate(task, guard, delta=delta, split=split, max_examples=n)
        evaluator = self.stream_evaluator if engine == "hf_stream" else self.final_evaluator
        with self._eval_model(delta) as model:
            return evaluator.evaluate(task, guard, model=model,
                                      adapter_id=None if delta is None else delta.adapter_id,
                                      split=split, max_examples=n)

    def _eval_model(self, delta: AdapterDelta | None):
        """Context yielding the model that generates with ``delta``: merged weights (D-026) or the
        delta installed as LoRA (run 1's path)."""
        if self.merger is not None:
            return self.merger.apply(delta)
        if delta is None:
            zero_delta_(self.peft_model)
        else:
            load_delta_into(self.peft_model, delta)
        return contextlib.nullcontext(self.peft_model)

    def _stream_loss_only_for_perplexity(self) -> bool:
        """Study 1: the stream evaluator keeps its teacher-forced loss pass on every task."""
        return False

    def _loss(self, delta: AdapterDelta, task_id: str) -> float:
        key = f"{self._delta_key(delta)}|{task_id}"
        cache = self.ckpt.cache("val_loss")
        if key not in cache:
            task = self.tasks[task_id]
            cache[key] = _validation_loss(
                self.peft_model, delta, task, self.splits[task_id], self.backbone.tokenizer,
                self.backbone.device, max_examples=self.study.supervision_loss_examples,
                batch_size=int(self.cfg.get("training.batch_size")), chunk=self._output_loss_chunk())
        return cache[key]

    def _retention(self, old: AdapterEntry, kd: KDConfig, *, per_task: int | None = None,
                   tasks: Sequence[str] | None = None) -> list:
        """KD ``D_rep`` -- none at all when the KD term is off (item 2).  ``tasks`` (default: every
        task ``old`` serves) and ``per_task`` (default: ``retention_examples`` spread over them)."""
        if not kd.enabled or kd.lam == 0.0 or kd.retention_examples <= 0:
            return []
        limit = int(kd.retention_examples)
        tasks = [t for t in (old.metadata.tasks_served if tasks is None else tasks) if t in self.tasks]
        if not tasks:
            return []
        per_task = per_task or max(1, -(-limit // len(tasks)))
        batches = []
        for task_id in tasks:
            task = self.tasks[task_id]
            examples = list(trainer_guard(self.splits[task_id]).get(self.study.retention_split))[:per_task]
            for start in range(0, len(examples), 2):
                batches.append(collate(self.backbone.tokenizer, examples[start : start + 2],
                                       max_input_tokens=task.max_input_tokens,
                                       max_target_tokens=task.max_target_tokens,
                                       prompt_truncation=task.prompt_truncation))
        return batches

    def _fuse_with(self, variant: FusionVariant, old: AdapterEntry, new_delta: AdapterDelta,
                   new_task_id: str, fused_id: str, *,
                   new_protected: Sequence[str] = ()) -> tuple[AdapterDelta, dict[str, Any]]:
        """Fusion + KD of ``(old, new_delta)`` under one fusion-grid variant.

        ``new_protected``: other tasks ``new_delta`` already serves (Study 2's COMPRESS of a fused
        adapter, review 2.5).  ``new_task_id`` gives the CE term as registered (D-032); these tasks
        get KD with ``new_delta`` as their teacher, as ``old``'s tasks get it with ``old``, the
        retention budget spread over every protected task.  Empty: Algorithm 2 unchanged."""
        new_task = self.tasks[new_task_id]
        loader = GuardedLoader(
            trainer_guard(self.splits[new_task_id]), SplitName.TRAIN, new_task, self.backbone.tokenizer,
            BatchPlan(batch_size=self.runner.train_cfg.batch_size, shuffle=True, seed=self.cfg.seed),
        )
        task_batches = list(itertools.islice(iter(loader), max(1, variant.fusion.steps)))
        extra_tasks = [t for t in dict.fromkeys(new_protected) if t != new_task_id and t in self.tasks]
        extra_teachers: list = []
        if extra_tasks:
            old_tasks = [t for t in old.metadata.tasks_served if t in self.tasks]
            per_task = max(1, -(-int(variant.kd.retention_examples) // max(1, len(old_tasks) + len(extra_tasks))))
            retention = self._retention(old, variant.kd, per_task=per_task)
            extra = self._retention(old, variant.kd, per_task=per_task, tasks=extra_tasks)
            extra_teachers = [(new_delta, extra)] if extra else []
        else:
            retention = self._retention(old, variant.kd)
        if self.backbone.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.monitor.record(f"fuse:{fused_id}:before")
        fused, record = run_fusion_kd(
            backbone=self.backbone, peft_model=self.peft_model, components=[old.delta, new_delta],
            task_batches=task_batches, retention_batches=retention, fusion_cfg=variant.fusion,
            kd_cfg=variant.kd, fused_adapter_id=fused_id, default_rank=self.runner.lora_spec.r,
            gradient_checkpointing=self._fusion_checkpointing(),
            output_loss_chunk=self._output_loss_chunk(),
            extra_teachers=extra_teachers,
        )
        peak = memory_snapshot(self.backbone.device, label=f"fuse:{fused_id}").get("gpu_peak_allocated_bytes")
        del task_batches, retention, extra_teachers
        cleanup(self.backbone.device)
        self.monitor.record(f"fuse:{fused_id}:after")
        payload = record.as_dict()
        self.tracker.write_json(f"fusion_logs/{fused_id}.json", {
            **payload, "variant": variant.name, "alpha_summary": record.alpha_summary(),
            "loss_trend": record.loss_trend()})
        refactor = record.refactorization
        return fused, {
            "fused_adapter_id": fused_id, "variant": variant.name, "steps": record.steps,
            "wall_seconds": record.wall_seconds, "kd": record.kd, "alpha_summary": record.alpha_summary(),
            "alpha_moved_from_init": record.alpha_moved_from_init, "loss_trend": record.loss_trend(),
            "storage": refactor.get("storage"), "stored_bytes": fused.storage_bytes(),
            "would_be_svd_mean_relative_error": refactor.get("would_be_svd_mean_relative_error"),
            "would_be_svd_max_relative_error": refactor.get("would_be_svd_max_relative_error"),
            "svd_mean_relative_error": refactor.get("mean_relative_error"),
            "peak_allocated_bytes": peak,
        }

    # -- phase 0: preflight -------------------------------------------------------
    def phase0_preflight(self) -> dict[str, Any]:
        report: dict[str, Any] = {}
        if self.full.reference_run:
            reference = load_reference(self.full.reference_run)
            report["data_integrity"] = verify_reference_splits(
                raw=self.cfg.raw, tasks=self.tasks, splits=self.splits, reference=reference,
                task_ids=self.full.reference_tasks, tokenizer=self.backbone.tokenizer)
        else:
            report["data_integrity"] = {"ok": True, "skipped": "full_study.reference_run is not set"}
        self._write("data_integrity.json", report["data_integrity"])
        leakage = self.data_payload.get("leakage_audit") or {}
        report["leakage_audit"] = {"ok": leakage.get("clean", True) and (leakage.get("content") or {}).get("clean", True),
                                   "content_audit_ran": "content" in leakage}

        try:
            memory = self.preflight()        # run 1's worst-case train / fusion / generation checks
        except Exception as exc:              # e.g. an op with no deterministic kernel
            memory = {"ok": False, "checks": [], "error": f"{type(exc).__name__}: {exc}"}
        limit = self.full.memory_limit_bytes
        over = [c for c in memory.get("checks", []) if limit and (c.get("peak_allocated_bytes") or 0) > limit]
        memory["limit_bytes"] = limit
        memory["over_limit"] = over
        memory["ok"] = bool(memory.get("ok")) and not over
        report["memory"] = memory

        try:
            probe = self._timing_probe()
        except Exception as exc:
            probe = {"error": f"{type(exc).__name__}: {exc}", "costs": {}}
        report["time_projection"] = self._time_projection(probe)
        self._write("time_projection.json", report["time_projection"])

        if self.bertscorer is not None:
            try:
                self.bertscorer.load()
                report["bertscore"] = {"ok": True, "model_id": self.bertscorer.config.model_id,
                                       "revision": self.bertscorer.config.revision}
            except Exception as exc:
                report["bertscore"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["ok"] = all([report["data_integrity"]["ok"], report["leakage_audit"]["ok"], memory["ok"],
                            report["time_projection"]["fits"], (report.get("bertscore") or {"ok": True})["ok"]])
        self._write("preflight_full.json", report)
        return report

    def _training_steps(self, task_id: str) -> int:
        cfg = self.runner.train_cfg
        if cfg.max_steps:
            return int(cfg.max_steps)
        batches = max(1, math.ceil(len(self.splits[task_id][SplitName.TRAIN]) / cfg.batch_size))
        return max(1, int(max(1, batches // cfg.gradient_accumulation_steps) * cfg.epochs))

    def _generation_cap(self, task_id: str) -> int:
        return min(int(self.final_evaluator.generation.max_new_tokens), self.tasks[task_id].max_target_tokens)

    @torch.no_grad()
    def _timed_generate(self, model: Any, rows: list[list[int]], tokens: int) -> float:
        """Wall time of one generate call over ``rows`` (left-padded, as the evaluator batches)."""
        tokenizer = self.backbone.tokenizer
        pad = getattr(tokenizer, "pad_token_id", None)
        pad = getattr(tokenizer, "eos_token_id", 0) if pad is None else pad
        width = max(len(r) for r in rows)
        input_ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], dtype=torch.long,
                                 device=self.backbone.device)
        attention = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long,
                                 device=self.backbone.device)
        kwargs = self.final_evaluator.generation.to_kwargs(
            pad_token_id=pad, eos_token_id=getattr(tokenizer, "eos_token_id", None))
        kwargs.update(max_new_tokens=tokens, min_new_tokens=tokens)
        if self.backbone.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.generate(input_ids=input_ids, attention_mask=attention, **kwargs)
        if self.backbone.device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    def _timing_probe(self) -> dict[str, Any]:
        """Measure this host's unit costs per task on TRAIN / VALIDATION data (never TEST)."""
        factor = float(self.full.projection.get("generation_length_factor", 1.25))
        probe_tokens = int(self.full.projection.get("probe_decode_tokens", 16))
        costs: dict[str, dict[str, float]] = {}
        expected: dict[str, float] = {}
        variant = self.full.fusion_grid[0]
        heaviest = next((v for v in self.full.fusion_grid if v.fusion.storage == "keep_components"
                         and v.kd.lam > 0 and v.fusion.steps > 0), variant)
        fresh = extract_delta(self.peft_model, adapter_id="probe-old")
        for task_id in self.tasks:
            task = self.tasks[task_id]
            val = list(utility_guard(self.splits[task_id]).get(SplitName.VALIDATION))
            batch = val[: self.runner.train_cfg.batch_size]
            zero_delta_(self.peft_model)
            if str(self.backbone.device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()        # time only this block's GPU work (review 2.3)
            start = time.perf_counter()
            probe_quality(self.peft_model, None, [collate(self.backbone.tokenizer, batch,
                                                          max_input_tokens=task.max_input_tokens,
                                                          max_target_tokens=task.max_target_tokens,
                                                          prompt_truncation=task.prompt_truncation)],
                          self.backbone.device, ece_bins=10)
            loss_example = (time.perf_counter() - start) / max(1, len(batch))
            # Generation is timed on the evaluator's own path: the same model context (merged
            # weights under D-026) and the same batch width, left-padded.
            width = max(1, int(self.final_evaluator.generation.batch_size))
            prompts = [encode_prompt(self.backbone.tokenizer, e.prompt, max_input_tokens=task.max_input_tokens,
                                     truncation=task.prompt_truncation) for e in val[:64]]
            cap = self._generation_cap(task_id)
            k = max(2, min(probe_tokens, cap))
            with self._eval_model(fresh) as model:
                self._timed_generate(model, prompts[:width], 1)                      # warm-up
                prefill = self._timed_generate(model, prompts[:width], 1)
                per_token = max(0.0, (self._timed_generate(model, prompts[:width], k) - prefill) / (k - 1))
            # Reference output length in tokens (the label positions), as trained adapters stop near it.
            # A batch decodes until its longest member stops, so the expected decode length of a batch
            # is the longest target among prompts the evaluator would group (sorted by prompt length).
            targets = [sum(1 for label in tokenize_example(
                self.backbone.tokenizer, e, max_input_tokens=task.max_input_tokens,
                max_target_tokens=task.max_target_tokens, prompt_truncation=task.prompt_truncation)[1]
                if label != IGNORE_INDEX) for e in val[:64]]
            order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i]), i))
            groups = [order[i : i + width] for i in range(0, len(order), width)]
            expected[task_id] = sum(min(float(cap), factor * max(targets[i] for i in g)) for g in groups) / max(1, len(groups))
            gen_example = loss_example + (prefill + expected[task_id] * per_token) / width

            probe_cfg = TrainingConfig(**{**asdict(self.runner.train_cfg), "max_steps": 2, "eval_every_steps": None})
            _, record = train_adapter(backbone=self.backbone, task=task, guard=trainer_guard(self.splits[task_id]),
                                      lora_spec=self.runner.lora_spec, train_cfg=probe_cfg, resolved=self.cfg,
                                      adapter_id=f"timing-probe-{task_id}")
            train_step = record.wall_seconds / max(1, record.steps)

            def fusion_variant(steps: int) -> FusionVariant:
                return FusionVariant(heaviest.name, False,
                                     FusionConfig(**{**asdict(heaviest.fusion), "steps": steps}), heaviest.kd, {})
            other = AdapterDelta(layers=fresh.layers, adapter_id="probe-new")
            entry = AdapterEntry(delta=fresh, metadata=AdapterMetadata(
                adapter_id="probe-old", task_name=task.task_name, task_type=task.task_type.value,
                dataset=str(task.hf_id), dataset_revision=task.hf_revision, model_version="probe",
                backbone_fingerprint=self.backbone.fingerprint, run_mode=self.cfg.run_mode.value,
                lora_rank=self.runner.lora_spec.r, target_modules=list(self.runner.lora_spec.target_modules),
                tasks_served=[task_id]))
            # (3 steps - 1 step) / 2: the first step's one-off set-up is not a per-step cost.
            _, one = self._fuse_with(fusion_variant(1), entry, other, task_id, f"timing-probe-fuse1-{task_id}")
            _, three = self._fuse_with(fusion_variant(3), entry, other, task_id, f"timing-probe-fuse3-{task_id}")
            fusion_step = max(0.0, (three["wall_seconds"] - one["wall_seconds"]) / 2)

            features_cfg = self.cfg.section("features")
            probe_n = int(features_cfg.get("semantic", {}).get("hidden_probe_examples", 8)) + \
                int(features_cfg.get("performance", {}).get("max_eval_examples", 8))
            costs[task_id] = {
                "loss_example": loss_example, "gen_example": gen_example, "train_step": train_step,
                "fusion_step": fusion_step,
                # The probe above is the quality probe; Study 1 prices validation losses with it too.
                "quality_example": loss_example,
                "fusion_setup": max(0.0, one["wall_seconds"] - fusion_step),
                # Feature extraction per (task, candidate): quality + divergence probes on
                # ``probe_n`` examples (x2: candidate and A_temp) and one gradient probe.
                "probe_candidate": 2 * probe_n * loss_example + train_step / self.runner.train_cfg.gradient_accumulation_steps,
            }
        del fresh
        cleanup(self.backbone.device)
        return {"costs": costs, "expected_generation_tokens_per_batch": expected,
                "generation": {"merged_weights": self.merger is not None,
                               "batch_size": int(self.final_evaluator.generation.batch_size)},
                "note": "probe costs on this host; probe_candidate is derived from measured loss and train costs"}

    def _time_projection(self, probe: Mapping[str, Any]) -> dict[str, Any]:
        sources = {"probe": probe.get("costs") or {}}
        if self.full.reference_run and Path(self.full.reference_run).exists():
            ref_cfg = (load_reference(self.full.reference_run).get("config_used") or {}).get("config") or {}
            ref_cap = int((ref_cfg.get("generation") or {}).get("max_new_tokens", 128))
            ref_tasks = (ref_cfg.get("datasets") or {}).get("tasks") or {}
            caps_then = {t: min(ref_cap, int(ref_tasks[t]["max_target_tokens"])) for t in ref_tasks
                         if "max_target_tokens" in ref_tasks[t]}
            caps_now = {t: self._generation_cap(t) for t in self.tasks}
            sources["run1_scaled"] = run1_unit_costs(self.full.reference_run, generation_caps_run1=caps_then,
                                                     generation_caps_now=caps_now)
        dropped = []
        if "run1_scaled" in sources and self._generation_differs_from_run1():
            # Run 1 generated unmerged, one example at a time; its per-example generation cost is not
            # a cost of this run's path (D-026), so only the probe prices generation.
            for task_costs in sources["run1_scaled"].values():
                if task_costs.pop("gen_example", None) is not None:
                    dropped.append("gen_example")
        costs = merge_costs(*sources.values())
        items = self._workload()
        projection = project(items, costs, budget_hours=self.study.time_budget_hours)
        projection.update({"sources": sources, "probe": {k: v for k, v in probe.items() if k != "costs"},
                           "workload": summarise_items(items),
                           "rule": "per (task, kind) the larger of the probe and run-1-scaled costs",
                           "run1_generation_costs_dropped": bool(dropped)})
        return projection

    def _generation_differs_from_run1(self) -> bool:
        return self.merger is not None or int(self.final_evaluator.generation.batch_size) > 1

    def _workload(self) -> list[WorkItem]:
        """The work every phase will do, counted from this configuration (time projection)."""
        f, items = self.full, []
        seeds = [a for a in self.study.initial_adapters]
        seed_tasks = [a.task_id for a in seeds]
        loss_n = self.study.supervision_loss_examples

        def add(phase: str, kind: str, task: str, count: float, note: str = "") -> None:
            if count:
                items.append(WorkItem(phase, kind, task, float(count), note))

        for a in seeds:
            if a.adapter_id not in f.reuse_adapter_ids:
                add("P1", "train_step", a.task_id, self._training_steps(a.task_id), f"train {a.adapter_id}")
            add("P1", "gen_example", a.task_id, 2 * self._examples("label", a.task_id)
                + 2 * self._examples("test", a.task_id), "zero-shot + standalone VALIDATION and TEST")
            add("P1", "loss_example", a.task_id, loss_n, "standalone validation loss")
        pair_ids = list(itertools.permutations(f.fusion_pair_adapters, 2))
        by_id = {a.adapter_id: a.task_id for a in seeds}
        for variant in f.fusion_grid:
            for new_id, old_id in pair_ids:
                t_new, t_old = by_id[new_id], by_id[old_id]
                add("P2", "fusion_step", t_new, variant.fusion.steps, variant.name)
                add("P2", "gen_example", t_new, self._examples("label", t_new))
                add("P2", "gen_example", t_old, self._examples("label", t_old))
                add("P2", "loss_example", t_new, loss_n)
                add("P2", "loss_example", t_old, loss_n)
        steps = max((v.fusion.steps for v in f.fusion_grid if not v.reference), default=0)
        for new, old in itertools.permutations(seeds, 2):
            add("P3", "fusion_step", new.task_id, steps, "selected config (max over the grid)")
            add("P3", "gen_example", new.task_id, 2 * self._examples("label", new.task_id), "fused + reuse on new task")
            add("P3", "gen_example", old.task_id, self._examples("label", old.task_id), "fused on old task")
            add("P3", "loss_example", new.task_id, 2 * loss_n, "validation losses")
            add("P3", "quality_example", new.task_id, 2 * f.probe_examples, "gate features")
            add("P3", "loss_example", old.task_id, loss_n)
            add("P3", "probe_candidate", new.task_id, 1)
        fuse_options = int(f.projection.get("fuse_options_per_task", f.fuse_top_k + 2))
        for spec in self.study.evaluation_tasks:
            t = spec.task_id
            add("P5", "train_step", t, self._training_steps(t), "temporary adapter")
            add("P5", "gen_example", t, 2 * self._examples("eligibility", t), "eligibility")
            add("P5", "gen_example", t, (len(seeds) + 1) * f.probe_examples, "SUPPORT probes")
            add("P5", "quality_example", t, (len(seeds) + 1) * f.probe_examples, "gate features")
            add("P5", "probe_candidate", t, len(seeds), "utility features")
            add("P5", "gen_example", t, (2 + len(seeds) + fuse_options) * self._examples("test", t),
                "TEST: CREATE, BACKBONE, REUSE, FUSE")
            add("P5", "fusion_step", t, fuse_options * steps, "measured FUSE set")
            # The fused candidates are chosen in the run, so their old tasks are not known here:
            # each seed task is equally likely, priced at its own TEST size and cost.
            for old in seed_tasks:
                add("P5", "gen_example", old, fuse_options * self._examples("test", old) / len(seed_tasks),
                    "old-task TEST of FUSE options (candidates spread evenly over the seeds)")
        stream = f.stream
        fusions = int(f.projection.get("stream_fusions_per_run", 4))
        order = list(stream["order"])
        for policy in stream["policies"]:
            for _cap in stream["caps"]:
                for i, t in enumerate(order):
                    # always_separate decides nothing and serves every task by its own adapter (R2)
                    # or, at the cap, the backbone -- both already measured on TEST in phases 1 and
                    # 5 and cached -- so its stream runs add no generation.
                    if policy != "always_separate":
                        k = min(i, len(seeds))
                        add("P6", "gen_example", t, (k + 1) * f.probe_examples, "SUPPORT probes")
                        add("P6", "quality_example", t, (k + 1) * f.probe_examples, "gate features")
                        add("P6", "probe_candidate", t, k, "utility features")
                        add("P6", "gen_example", t, self._examples("test", t), "arrival TEST (upper bound)")
                if policy != "always_separate":
                    add("P6", "fusion_step", order[-1], fusions * steps, "stream fusions (assumed count)")
                    add("P6", "gen_example", order[-1], fusions * 2 * self._examples("test", order[-1]),
                        "re-evaluation after fusions")
        cycles = self.study.memory_cycles
        add("P7", "fusion_step", seed_tasks[0], cycles * steps)
        add("P7", "gen_example", seed_tasks[0], cycles * 2 * self.study.memory_cycle_eval_examples)
        return items

    # -- phase 1: seeds -----------------------------------------------------------
    def _load_reused(self, adapter_id: str, task: TaskSpec) -> AdapterEntry:
        root = Path(str(self.full.reuse_adapters_dir)) / adapter_id
        delta = AdapterDelta.load(root / "delta.pt")
        metadata = AdapterMetadata.load(root / "metadata.json")
        if metadata.content_hash and delta.content_hash() != metadata.content_hash:
            raise PreconditionError(f"reused adapter {adapter_id}: weights do not match the recorded hash")
        if metadata.backbone_fingerprint != self.backbone.fingerprint:
            raise PreconditionError(f"reused adapter {adapter_id} was fitted to backbone "
                                    f"{metadata.backbone_fingerprint[:12]}, not this one")
        if metadata.tasks_served != [task.task_id]:
            raise PreconditionError(f"reused adapter {adapter_id} serves {metadata.tasks_served}, "
                                    f"not ['{task.task_id}']")
        return AdapterEntry(delta=delta, metadata=metadata)

    def phase1_seeds(self) -> dict[str, Any]:
        records = []
        for assignment in self.study.initial_adapters:
            task = self.tasks[assignment.task_id]
            self.runner.ensure_representation(task.task_id)

            def build(assignment=assignment, task=task) -> dict[str, Any]:
                reused = assignment.adapter_id in self.full.reuse_adapter_ids
                if assignment.adapter_id in self.repository:       # registered before a crash
                    entry = self.repository.retrieve(assignment.adapter_id)
                    record = dict(entry.metadata.training_configuration)
                elif reused:
                    entry = self._load_reused(assignment.adapter_id, task)
                    self.repository.register(entry, bootstrap=True, task_index=0)
                    record = dict(entry.metadata.training_configuration)
                else:
                    delta, trained = train_adapter(
                        backbone=self.backbone, task=task, guard=trainer_guard(self.splits[task.task_id]),
                        lora_spec=self.runner.lora_spec, train_cfg=self.runner.train_cfg, resolved=self.cfg,
                        adapter_id=assignment.adapter_id, budget=self.runner.budget)
                    record = trained.as_dict()
                    entry = AdapterEntry(delta=delta, metadata=self.runner._metadata_for(
                        assignment.adapter_id, task, delta, record, AdapterOrigin.TRAINED, [task.task_id]))
                    self.repository.register(entry, bootstrap=True, task_index=0)
                return {
                    "adapter_id": assignment.adapter_id, "task_id": task.task_id, "role": assignment.role,
                    "source": "loaded_from_run1" if reused else "trained",
                    "dataset": task.hf_id, "dataset_revision": task.hf_revision,
                    "train_rows": len(self.splits[task.task_id][SplitName.TRAIN]),
                    **{k: record.get(k) for k in ("steps", "epochs_completed", "final_train_loss", "loss_trajectory",
                                                   "validation_trajectory", "wall_seconds", "tokens_seen",
                                                   "peak_memory_bytes")},
                    "checkpoint": str(self.repository.retrieve(assignment.adapter_id).path),
                    "content_hash": self.repository.retrieve(assignment.adapter_id).delta.content_hash(),
                }
            records.append(self._unit(f"P1:adapter:{assignment.adapter_id}", build))

        content = {a.adapter_id: self.splits[a.task_id].content_hashes(SplitName.TRAIN) for a in self.study.initial_adapters}
        for item in records:
            mine = content[item["adapter_id"]]
            item["shares_training_rows_with"] = {other: len(mine & rows) for other, rows in content.items()
                                                 if other != item["adapter_id"] and mine & rows}
        self._write("initial_adapters.json", records)

        zero_shot, standalone = {}, {}
        for assignment in self.study.initial_adapters:
            t, delta = assignment.task_id, self.repository.retrieve(assignment.adapter_id).delta
            zero_shot[t] = {
                "validation": self._measure(None, t, split=SplitName.VALIDATION, n=self._examples("label", t),
                                            label=f"zero_shot:val:{t}")["primary_score"],
                "test": self._measure(None, t, split=SplitName.TEST, n=self._examples("test", t),
                                      label=f"zero_shot:test:{t}")["primary_score"]}
            standalone[assignment.adapter_id] = {
                "task_id": t,
                "validation": self._measure(delta, t, split=SplitName.VALIDATION, n=self._examples("label", t),
                                            label=f"standalone:val:{assignment.adapter_id}"),
                "test": self._measure(delta, t, split=SplitName.TEST, n=self._examples("test", t),
                                      label=f"standalone:test:{assignment.adapter_id}")}
        self._write("standalone_test_scores.json", {k: v["test"] for k, v in standalone.items()})
        self._write("standalone_scores.json", standalone)
        self._write("zero_shot.json", zero_shot)
        return {"initial_adapters": [{k: r[k] for k in ("adapter_id", "task_id", "source", "steps",
                                                       "final_train_loss", "wall_seconds",
                                                       "shares_training_rows_with")} for r in records],
                "zero_shot": zero_shot,
                "standalone": {k: {"validation": v["validation"]["primary_score"],
                                   "test": v["test"]["primary_score"]} for k, v in standalone.items()}}

    # -- shared pair measurement (phases 2 and 3) ----------------------------------
    def _root(self, task_id: str) -> str:
        return self.tasks[task_id].duplicate_of or task_id

    def pair_type(self, new_task: str, old_task: str) -> str:
        a, b = self._root(new_task), self._root(old_task)
        if a == b:
            return "same_task"
        if any(a in group and b in group for group in self.full.related_groups):
            return "related"
        return "unrelated"

    def _pair(self, variant: FusionVariant, new_id: str, old_id: str, prefix: str, *,
              supervision: bool) -> dict[str, Any]:
        """Fuse ``new`` into ``old`` under ``variant`` and measure it on VALIDATION (labels: D-019)."""
        return self._pair_entries(variant, self.repository.retrieve(new_id), self.repository.retrieve(old_id),
                                  prefix, supervision=supervision)

    def _zero_shot(self, task_id: str, *, split: SplitName, n: int) -> float | None:
        """The backbone's score on the same ``n`` examples, for a task whose primary metric is on an
        interval scale (D-027: retention and forgetting are shares of the gain over it); None for
        every other task, whose rules stay ratios."""
        if self.tasks[task_id].primary_score not in criteria.INTERVAL_SCALE_METRICS:
            return None
        return self._measure(None, task_id, split=split, n=n,
                             label=f"zero_shot:{split.value}:{task_id}")["primary_score"]

    def _pair_entries(self, variant: FusionVariant, new: AdapterEntry, old: AdapterEntry, prefix: str, *,
                      supervision: bool) -> dict[str, Any]:
        """:meth:`_pair` for any two entries.  An already-fused host (Study 2, FR-SD.2) serves several
        tasks: forgetting is the largest relative drop over all of them, each against the host's own
        score before this merge.  With one served task this is exactly Study 1's measurement.  A task on
        an interval-scale metric (ELI5's rescaled BERTScore) is judged by D-027's gain over zero-shot,
        as in Phase 5's equivalence bar and the streams (code review #7)."""
        new_id, old_id = new.adapter_id, old.adapter_id
        t_new, t_old = new.metadata.tasks_served[0], old.metadata.tasks_served[0]
        old_tasks = list(old.metadata.tasks_served)
        n_new, n_old = self._examples("label", t_new), self._examples("label", t_old)
        start = time.perf_counter()
        out: dict[str, Any] = {"new_adapter": new_id, "new_task": t_new, "old_adapter": old_id, "old_task": t_old,
                               "pair_type": self.pair_type(t_new, t_old), "same_task": t_new == t_old,
                               "variant": variant.name}
        if len(old_tasks) > 1:
            out["old_tasks"] = old_tasks
        if supervision:
            contexts = self.runner._build_contexts(t_new, 0, new.delta, candidates=[old])
            vector = self.runner.extractor.extract(contexts[old_id])
            del contexts
            out["features"] = asdict(vector)
            out["gate_features"] = self.runner.reuse_gate_features(
                t_new, [old], probe_examples=self.full.probe_examples)[old_id]
        fused, fusion = self._fuse_with(variant, old, new.delta, t_new, f"{prefix}-{new_id}-into-{old_id}")
        s_new = self._measure(new.delta, t_new, split=SplitName.VALIDATION, n=n_new, label=f"standalone:val:{new_id}")
        s_old = self._measure(old.delta, t_old, split=SplitName.VALIDATION, n=n_old, label=f"standalone:val:{old_id}")
        f_new = self._measure(fused, t_new, split=SplitName.VALIDATION, n=n_new,
                              label=f"{prefix}:{new_id}-into-{old_id}:new:{t_new}")
        f_old = self._measure(fused, t_old, split=SplitName.VALIDATION, n=n_old,
                              label=f"{prefix}:{new_id}-into-{old_id}:old:{t_old}")
        scale = float(self.cfg.get("utility.supervision.loss_to_score_scale"))
        pre_new, pre_old = self._loss(new.delta, t_new), self._loss(old.delta, t_old)
        post_new, post_old = self._loss(fused, t_new), self._loss(fused, t_old)
        zs_new = self._zero_shot(t_new, split=SplitName.VALIDATION, n=n_new)
        zero_shot = {t: z for t, z in ((t_new, zs_new),) if z is not None}
        relative_new = criteria.task_retention(f_new["primary_score"], s_new["primary_score"], zs_new)
        zs_old = self._zero_shot(t_old, split=SplitName.VALIDATION, n=n_old)
        if zs_old is not None:
            zero_shot[t_old] = zs_old
        old_drop = criteria.task_drop(s_old["primary_score"], f_old["primary_score"], zs_old)
        drops = {t_old: old_drop}
        for t in old_tasks[1:]:
            n_t = self._examples("label", t)
            pre_t = self._measure(old.delta, t, split=SplitName.VALIDATION, n=n_t, label=f"standalone:val:{old_id}:{t}")
            post_t = self._measure(fused, t, split=SplitName.VALIDATION, n=n_t,
                                   label=f"{prefix}:{new_id}-into-{old_id}:old:{t}")
            zs_t = self._zero_shot(t, split=SplitName.VALIDATION, n=n_t)
            if zs_t is not None:
                zero_shot[t] = zs_t
            drops[t] = criteria.task_drop(pre_t["primary_score"], post_t["primary_score"], zs_t)
        if len(drops) > 1:
            out["old_drops"] = drops
            old_drop = max(drops.values())
        forgetting_proxy = max(0.0, _loss_to_score(pre_old, scale=scale) - _loss_to_score(post_old, scale=scale))
        beneficial_proxy = (forgetting_proxy <= 1e-9
                            and _loss_to_score(post_new, scale=scale) >= _loss_to_score(pre_new, scale=scale) - 1e-9)
        out.update({
            "measured_validation": {
                "examples": {"new": n_new, "old": n_old},
                "new_standalone": s_new["primary_score"], "new_fused": f_new["primary_score"],
                "old_standalone": s_old["primary_score"], "old_fused": f_old["primary_score"],
                "metric": {"new": s_new["primary_score_name"], "old": s_old["primary_score_name"]},
                **({"zero_shot": zero_shot} if zero_shot else {}),
            },
            "relative_new": relative_new, "old_drop": old_drop,
            "beneficial": criteria.is_beneficial(relative_new, old_drop, equivalence=self.full.equivalence,
                                                 forgetting=self.full.forgetting),
            "beneficial_loss_proxy": beneficial_proxy, "forgetting_proxy": forgetting_proxy,
            "validation_loss": {"new_standalone": pre_new, "new_fused": post_new,
                                "old_standalone": pre_old, "old_fused": post_old},
            "fusion": fusion,
        })
        if supervision:
            reuse = self._measure(old.delta, t_new, split=SplitName.VALIDATION, n=n_new,
                                  label=f"reuse:val:{old_id}:{t_new}")
            out["reuse_on_new_task"] = reuse["primary_score"]
            out["reuse_gap_measured"] = criteria.task_retention(reuse["primary_score"], s_new["primary_score"],
                                                                zs_new) - 1.0
            out["reuse_gap_loss_proxy"] = (_loss_to_score(self._loss(old.delta, t_new), scale=scale)
                                           - _loss_to_score(pre_new, scale=scale))
            out["targets"] = {
                "primary_score": relative_new, "forgetting": old_drop,
                "confidence": _loss_to_score(post_new, scale=scale),
                "memory": fusion["stored_bytes"] / 1e6, "communication": fusion["stored_bytes"] / 1e6,
                "long_term_loss": post_new if post_new == post_new else 0.0,
            }
        del fused
        cleanup(self.backbone.device)
        out["wall_seconds"] = time.perf_counter() - start
        return out

    # -- phase 2: fusion selection ------------------------------------------------
    def phase2_fusion_selection(self) -> dict[str, Any]:
        pairs = list(itertools.permutations(self.full.fusion_pair_adapters, 2))
        rows: dict[str, list[dict[str, Any]]] = {}
        for variant in self.full.fusion_grid:
            for new_id, old_id in pairs:
                key = f"P2:{variant.name}:{new_id}->{old_id}"
                try:
                    rows.setdefault(variant.name, []).append(self._unit(
                        key, lambda v=variant, a=new_id, b=old_id: self._pair(v, a, b, f"sel-{v.name}", supervision=False),
                        retry_oom=True))
                except Exception as exc:
                    self.failures.append({"phase": "P2", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                    log.exception("fusion grid unit %s failed", key)
                    cleanup(self.backbone.device)
        ineligible = [v.name for v in self.full.fusion_grid if v.reference]
        if self.full.require_byte_saving:
            # C2 (FR-S2.2): a fused adapter must not store more than one rank-r adapter, or a FUSE
            # can never save bytes over CREATE.
            limit = max(self.repository.retrieve(a).delta.storage_bytes() for a in self.full.fusion_pair_adapters)
            ineligible += [name for name, items in rows.items()
                           if any(r["fusion"]["stored_bytes"] > limit for r in items) and name not in ineligible]
        selection = criteria.select_fusion_config(
            {name: [{"relative_new": r["relative_new"], "old_drop": r["old_drop"]} for r in items]
             for name, items in rows.items()},
            ineligible=ineligible, forgetting=self.full.forgetting, equivalence=self.full.equivalence)
        self.selected = self.full.variant(selection["chosen"])
        payload = {**selection, "rows": rows, "configs": {v.name: v.raw for v in self.full.fusion_grid},
                   "selected_on": "VALIDATION", "run1_reference": self._run1_fusion_reference()}
        self._write("fusion_selection.json", payload)
        return {"chosen": selection["chosen"], "fusion_viable": selection["fusion_viable"],
                "summary": selection["summary"]}

    def _run1_fusion_reference(self) -> list[dict[str, Any]] | None:
        """Run 1's stored generation checks for the same pairs (16 examples, loss-proxy era)."""
        if not self.full.reference_run:
            return None
        path = Path(self.full.reference_run) / "decision_study" / "utility_supervision.json"
        if not path.exists():
            return None
        out = []
        for item in json.loads(path.read_text()).get("measurements", []):
            check = item.get("generation_check_validation") or {}
            out.append({"new_adapter": item["new_adapter"], "old_adapter": item["old_adapter"], **check,
                        "note": "run 1: refactorize_svd, lambda 1, installed at 2x (D-017), 16 examples"})
        return out

    # -- phase 3: supervision -----------------------------------------------------
    def phase3_supervision(self) -> dict[str, Any]:
        ids = [a.adapter_id for a in self.study.initial_adapters]
        measurements = []
        for new_id, old_id in itertools.permutations(ids, 2):
            key = f"P3:{new_id}->{old_id}"
            try:
                measurements.append(self._unit(key, lambda a=new_id, b=old_id: self._pair(
                    self.selected, a, b, "sup", supervision=True), retry_oom=True))
            except Exception as exc:
                self.failures.append({"phase": "P3", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                log.exception("supervision pair %s failed", key)
                cleanup(self.backbone.device)
        by_type: dict[str, list[bool]] = {}
        for m in measurements:
            by_type.setdefault(m["pair_type"], []).append(m["beneficial"])
        agreement = [m["beneficial"] == m["beneficial_loss_proxy"] for m in measurements]
        return {
            "n_pairs": len(measurements),
            "beneficial_fraction": (sum(m["beneficial"] for m in measurements) / len(measurements)
                                    if measurements else None),
            "beneficial_fraction_by_pair_type": {k: {"n": len(v), "beneficial_fraction": sum(v) / len(v)}
                                                 for k, v in by_type.items()},
            "proxy_label_agreement": sum(agreement) / len(agreement) if agreement else None,
        }

    def _supervision_measurements(self) -> list[dict[str, Any]]:
        ids = [a.adapter_id for a in self.study.initial_adapters]
        return [self.ckpt.unit(f"P3:{a}->{b}") for a, b in itertools.permutations(ids, 2)
                if self.ckpt.has_unit(f"P3:{a}->{b}")]

    # -- phase 4: utility network, gate, thresholds -------------------------------
    def phase4_utility(self) -> dict[str, Any]:
        measurements = self._supervision_measurements()
        supervision = SupervisionSet(fit_split="utility_train")
        gate_examples = []
        for m in measurements:
            vector = FeatureVector(**{**m["features"],
                                      "family_slices": {k: tuple(v) for k, v in m["features"]["family_slices"].items()}})
            supervision.examples.append(SupervisionExample(
                candidate_id=m["old_adapter"], task_id=m["new_task"], features=vector, targets=m["targets"],
                proxy=False, proxy_steps=None, beneficial=m["beneficial"], host_task=m["old_task"],
                host_tasks=tuple(m.get("old_tasks") or [m["old_task"]])))
            gate_examples.append(GateExample(task_id=m["new_task"], candidate_id=m["old_adapter"],
                                             features=m["gate_features"], gap=m["reuse_gap_measured"]))
        supervision.n_pairs_considered = supervision.n_pairs_evaluated = len(measurements)

        cv = fit_with_cv(self.cfg, supervision, gate=self.full.fit_gate)
        revised = (fit_revised(self.cfg, supervision, gate=self.full.fit_gate,
                               specs=revised_specs(self.full.utility_models), holdout=self.holdout(),
                               nested_selection=bool(self.full.utility_cv.get("nested_selection", False)))
                   if self.full.utility_models else None)
        paths = self.tracker.paths.utility_network
        # With D-029 the first-fit network lives in v0/ and the selected revision at the top level.
        v0_dir = paths / "v0" if revised is not None else paths
        if cv.fitted:
            self._save_model(v0_dir, cv.network, cv.normalizer, cv.thresholds)
        if revised is not None and revised.fitted:
            self._save_model(paths, revised.model, revised.normalizer, revised.thresholds)
        gate_cfg = ReuseGateConfig.from_config(self.cfg.section("utility")["reuse_gate"])
        gate = ReuseGate.fit(gate_examples, gate_cfg, run_mode=self.cfg.run_mode.value)
        gate.save(paths / "reuse_gate.json")
        fixed = self._select_fixed_rule_threshold(supervision) if supervision.examples else {"threshold": None}
        atomic_write_text(paths / "fixed_rule_threshold.json", json.dumps(fixed, indent=2, default=str))
        sample_report = self._fit_sample_model(measurements, paths) if self.full.fuse_step == SAMPLE_STEP else None
        self._restore_frozen()
        report = {
            "measurements": measurements,
            "supervision": supervision.as_dict(),
            "label_definition": "measured metric on VALIDATION (D-019); loss proxy kept as beneficial_loss_proxy",
            "utility_network": cv.as_dict(),
            "revised_utility_models": revised.as_dict() if revised is not None else None,
            "amaun_uses": ((f"{revised.selected} (D-029 selection)" if revised is not None else "utility network")
                           if cv.fitted else "probe_rule (automatic fallback)"),
            "amaun_v0_uses": "first-fit utility network (D-029)" if revised is not None and cv.fitted else None,
            "fallback_reason": None if cv.fitted else cv.reason,
            "reuse_gate": {**gate.as_dict(), "target": "relative measured gap s(A_cand)/s(A_dedicated) - 1",
                           "in_sample": [{"task": e.task_id, "candidate": e.candidate_id, "measured_gap": e.gap,
                                          "predicted_gap": gate.predict(e.features)} for e in gate_examples]},
            "fixed_rule_threshold": fixed,
            **({"sample_model": sample_report} if sample_report is not None else {}),
        }
        self._write("utility_supervision.json", report)
        summary = {"fitted": cv.fitted, "reason": cv.reason,
                   "thresholds": cv.thresholds.as_dict() if cv.thresholds else None,
                   "oof_decision_accuracy": cv.oof_decision_accuracy, "per_head_oof_mse": cv.per_head_oof_mse,
                   "fixed_rule_threshold": fixed.get("threshold"), "reuse_gate_trained": gate.trained}
        if revised is not None:
            summary = {"v0": summary, "selected": revised.selected,
                       "thresholds": revised.thresholds.as_dict() if revised.thresholds else None,
                       "candidates": {c["name"]: {"oof_decision_accuracy": c["oof_decision_accuracy"],
                                                  "primary_score_oof_mse": c["per_head_oof_mse"].get("primary_score"),
                                                  c["hyper_name"]: c["final_hyper"],
                                                  "n_active_features": c["n_active_features"]}
                                      for c in revised.as_dict()["candidates"]},
                       "fitted": revised.fitted, "reason": revised.reason,
                       "fixed_rule_threshold": fixed.get("threshold"), "reuse_gate_trained": gate.trained}
        if sample_report is not None:
            summary["sample_model"] = {k: sample_report.get(k) for k in ("fitted", "reason", "n_rows", "skipped",
                                                                          "lambda", "brier", "brier_base_rate")}
        return summary

    def holdout(self) -> Holdout:
        """C5: the configured CV holdout; task groups join a task with its same-task duplicates."""
        mode = str(self.full.utility_cv.get("holdout", "new_task"))
        groups = {t: self._root(t) for t in self.tasks} if mode == "both_roles" else None
        return Holdout(mode=mode, groups=groups)

    def _save_model(self, directory: Path, model: Any, normalizer: FeatureNormalizer, thresholds: Thresholds) -> None:
        model.save(directory / "utility_network.pt", run_mode=self.cfg.run_mode.value,
                   feature_names=list(normalizer.feature_names))
        normalizer.save(directory / "normalizer.json")
        atomic_write_text(directory / "thresholds.json", json.dumps(thresholds.as_dict(), indent=2))

    def _load_model(self, directory: Path) -> "UtilityModel | None":
        if not (directory / "utility_network.pt").exists():
            return None
        mode = self.cfg.run_mode.value
        model, _ = load_utility_model(directory / "utility_network.pt", expected_run_mode=mode)
        return UtilityModel(model, FeatureNormalizer.load(directory / "normalizer.json", expected_run_mode=mode),
                            Thresholds(**json.loads((directory / "thresholds.json").read_text())))

    def _restore_frozen(self) -> None:
        """Reload everything Phase 4 froze (also after a resume)."""
        paths = self.tracker.paths.utility_network
        mode = self.cfg.run_mode.value
        self.models["amaun"] = self._load_model(paths)
        self.models["amaun_v0"] = self._load_model(paths / "v0") if self.full.utility_models else self.models["amaun"]
        self.reuse_gate = (ReuseGate.load(paths / "reuse_gate.json", expected_run_mode=mode)
                           if (paths / "reuse_gate.json").exists() else None)
        fixed = paths / "fixed_rule_threshold.json"
        self.fixed_rule_threshold = json.loads(fixed.read_text()) if fixed.exists() else {"threshold": None}
        sample = paths / "sample_model.json"
        self.sample_model = (ForgettingModel.load(sample, expected_run_mode=mode)
                             if self.full.fuse_step == SAMPLE_STEP and sample.exists() else None)

    # -- D-042: the sample-correction fuse step ------------------------------------
    def _read_predictions(self, label: str) -> dict[str, tuple[str, dict[str, float]]] | None:
        """A measurement's per-example rows by example id: ``{id: (answer, scores)}``; None if absent."""
        path = self.predictions_dir / f"{_safe(label)}.jsonl"
        if not path.exists():
            return None
        out = {}
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out[str(row["example_id"])] = (str(row.get("prediction", "")), dict(row.get("scores") or {}))
        return out

    def _first_predictions(self, labels: Sequence[str]) -> dict[str, tuple[str, dict[str, float]]] | None:
        """The first of ``labels`` whose per-example predictions are stored.  :meth:`_measure` writes a
        file under the label of a measurement's FIRST occurrence only, and an identical adapter (same
        content) is served from the cache: a Phase 3 pair that Phase 2 already fused with the selected
        variant is stored as ``sel-<variant>:...``, and a fused host's own outputs are its seed pair's."""
        for label in labels:
            found = self._read_predictions(label)
            if found is not None:
                return found
        return None

    def _record_answers(self, record: Mapping[str, Any]) -> list[str]:
        """The answers of one :meth:`_measure` record, in example order."""
        path = self.tracker.paths.root / record["predictions_file"]
        return [str(json.loads(line).get("prediction", "")) for line in path.read_text().splitlines() if line.strip()]

    def _sample_split(self, task_id: str, ids: Sequence[str]) -> tuple[list[str], list[str]]:
        """D-042 2(d): the seeded sample of a task's VALIDATION examples (the same for every pair) and
        the rest."""
        ordered = sorted(ids)
        random.Random(f"d042:{self.cfg.seed}:{task_id}").shuffle(ordered)
        k = self.full.sample_examples
        return ordered[:k], ordered[k:]

    def _sample_training_rows(self, measurements: Sequence[Mapping[str, Any]]) -> tuple[list[SampleRow], list[dict]]:
        """D-042 2(d): one training row per Phase 3 pair from its stored per-example VALIDATION
        predictions -- features on the seeded sample, the measured outcome on the remaining examples."""
        rows: list[SampleRow] = []
        skipped: list[dict] = []
        splits: dict[str, tuple[list[str], list[str]]] = {}

        def score(rows_by_id, ids, metric):
            return sum(rows_by_id[i][1][metric] for i in ids) / len(ids)

        def zero_shot(task, ids, fallback):
            if self.tasks[task].primary_score not in criteria.INTERVAL_SCALE_METRICS:
                return None
            per_example = self._read_predictions(f"zero_shot:validation:{task}")
            if per_example is not None and all(i in per_example for i in ids):
                return score(per_example, ids, self.tasks[task].primary_score)
            return fallback

        for m in measurements:
            prefix = "supf" if m.get("fused_host") else "sup"
            new_id, old_id, t_new = m["new_adapter"], m["old_adapter"], m["new_task"]
            old_tasks = [t for t in (m.get("old_tasks") or [m["old_task"]]) if t in self.tasks]
            pair = f"{prefix}:{new_id}-into-{old_id}"
            same = [pair] + ([f"sel-{self.selected.name}:{new_id}-into-{old_id}"]
                             if prefix == "sup" and getattr(self, "selected", None) is not None else [])
            zs_full = (m.get("measured_validation") or {}).get("zero_shot") or {}
            fused_new = self._first_predictions([f"{p}:new:{t_new}" for p in same])
            alone_new = self._read_predictions(f"standalone:val:{new_id}")
            olds = []
            for i, t in enumerate(old_tasks):
                own = [f"standalone:val:{old_id}" if i == 0 else f"standalone:val:{old_id}:{t}"]
                host = m.get("fused_host")
                if host:     # the fused host B<-A is its seed pair's fused adapter: B's task old, A's task new
                    seed_pair = f"sup:{host['merged']}-into-{host['into']}"
                    role = "old" if i == 0 else "new"
                    own += [f"{seed_pair}:{role}:{t}"] + ([f"sel-{self.selected.name}:{host['merged']}-into-"
                                                            f"{host['into']}:{role}:{t}"]
                                                           if getattr(self, "selected", None) is not None else [])
                olds.append((t, self._first_predictions([f"{p}:old:{t}" for p in same]), self._first_predictions(own)))
            if fused_new is None or alone_new is None or not olds or any(f is None or a is None for _, f, a in olds):
                skipped.append({"pair": pair, "reason": "per-example predictions not found"})
                continue
            try:
                metric_new = self.tasks[t_new].primary_score
                ids_new = [i for i in fused_new if i in alone_new]
                splits.setdefault(t_new, self._sample_split(t_new, ids_new))
                s_new, r_new = ([i for i in part if i in fused_new and i in alone_new] for part in splits[t_new])
                drops_s, drops_r, unchanged, answers = [], [], [], []
                for t, fused, alone in olds:
                    metric = self.tasks[t].primary_score
                    ids = [i for i in fused if i in alone]
                    splits.setdefault(t, self._sample_split(t, ids))
                    s_old, r_old = ([i for i in part if i in fused and i in alone] for part in splits[t])
                    if not s_old or not r_old:
                        raise ValueError(f"task {t}: empty sample or remainder")
                    drops_s.append(criteria.task_drop(score(alone, s_old, metric), score(fused, s_old, metric),
                                                      zero_shot(t, s_old, zs_full.get(t))))
                    drops_r.append(criteria.task_drop(score(alone, r_old, metric), score(fused, r_old, metric),
                                                      zero_shot(t, r_old, zs_full.get(t))))
                    unchanged.append(unchanged_share([alone[i][0] for i in s_old], [fused[i][0] for i in s_old]))
                    answers += [alone[i][0] for i in s_old]
                if not r_new:
                    raise ValueError(f"task {t_new}: empty remainder")
                retention_r = criteria.task_retention(score(fused_new, r_new, metric_new), score(alone_new, r_new, metric_new),
                                                      zero_shot(t_new, r_new, zs_full.get(t_new)))
                rows.append(SampleRow(task_id=t_new, host_id=old_id, host_tasks=tuple(old_tasks),
                                      features=[*host_features(answers), min(unchanged), max(drops_s)],
                                      forgetting=max(drops_r), retention=retention_r))
            except (KeyError, ValueError, ZeroDivisionError) as exc:
                skipped.append({"pair": pair, "reason": f"{type(exc).__name__}: {exc}"})
        return rows, skipped

    def _fit_sample_model(self, measurements: Sequence[Mapping[str, Any]], paths: Path) -> dict[str, Any]:
        """D-042: fit the forgetting model on Phase 3 and save it (``sample_model.json``)."""
        rows, skipped = self._sample_training_rows(measurements)
        report: dict[str, Any] = {"n_rows": len(rows), "skipped": len(skipped), "skipped_pairs": skipped[:20],
                                  "sample_examples": self.full.sample_examples, "holdout": self.holdout().mode}
        target = paths / "sample_model.json"
        try:
            model = ForgettingModel(forgetting_bar=self.full.forgetting)
            model.fit(rows, self.holdout().folds(rows), run_mode=self.cfg.run_mode.value)
        except PreconditionError as exc:
            if target.exists():
                target.unlink()
            log.warning("D-042 forgetting model not fitted: %s", exc)
            return {**report, "fitted": False, "reason": str(exc)}
        model.save(target)
        log.info("D-042 forgetting model: %d rows (%d skipped), lambda %s, out-of-fold Brier %.3f (base rate %.3f)",
                 len(rows), len(skipped), model.lam, model.cv["brier"][model.lam], model.cv["brier_base_rate"])
        return {**report, "fitted": True, "reason": None, "lambda": model.lam,
                "brier": model.cv["brier"][model.lam], "brier_base_rate": model.cv["brier_base_rate"],
                "model": model.as_dict()}

    def _sample_candidates(self, task_id: str, temp_delta: AdapterDelta, candidates: Sequence[AdapterEntry],
                           probes: Mapping[str, Any]) -> tuple[list[SampleRow], dict[str, tuple[AdapterDelta, dict]]]:
        """D-042: fuse ``temp_delta`` into each sampled host and measure the four features on a SUPPORT
        sample of each task the host serves.  Returns the rows and the fused adapters (kept for reuse,
        never checkpointed).  The new task is sampled later, on the chosen host only."""
        k = self.full.sample_examples
        hosts = list(candidates)
        if self.full.sample_hosts is not None:
            keep = set(criteria.top_k_by_loss_gain(probes["candidates"], probes["backbone"]["loss"],
                                                   self.full.sample_hosts))
            hosts = [e for e in candidates if e.adapter_id in keep]

        def zero_shot(task: str, label: str) -> float | None:
            if not self.interval_scale(task):
                return None
            return self._measure(None, task, split=SplitName.SUPPORT, n=k, label=label)["primary_score"]

        rows: list[SampleRow] = []
        fused_by_host: dict[str, tuple[AdapterDelta, dict]] = {}
        for entry in hosts:
            host = entry.adapter_id
            served = [t for t in entry.metadata.tasks_served if t in self.tasks]
            if not served:      # nothing of the host's to protect or to sample
                log.warning("D-042: host %s serves no known task; not sampled", host)
                continue
            fused, fusion = self._fuse_with(self.selected, entry, temp_delta, task_id, f"sample-{task_id}-into-{host}")
            drops, unchanged, answers = [], [], []
            for t in served:
                alone = self._measure(entry.delta, t, split=SplitName.SUPPORT, n=k, label=f"sample:host:{host}:{t}")
                post = self._measure(fused, t, split=SplitName.SUPPORT, n=k, label=f"sample:{task_id}:{host}:old:{t}")
                drops.append(criteria.task_drop(alone["primary_score"], post["primary_score"],
                                                zero_shot(t, f"sample:backbone:{t}")))
                alone_answers = self._record_answers(alone)
                unchanged.append(unchanged_share(alone_answers, self._record_answers(post)))
                answers += alone_answers
            rows.append(SampleRow(task_id=task_id, host_id=host, host_tasks=tuple(served),
                                  features=[*host_features(answers), min(unchanged), max(drops)]))
            fused_by_host[host] = (fused, fusion)
            cleanup(self.backbone.device)
        return rows, fused_by_host

    def _new_task_check(self, task_id: str, temp_delta: AdapterDelta, host: str, fused: AdapterDelta) -> dict[str, Any]:
        """D-042: the new task's retention on one fused host -- ``sample_new_examples`` SUPPORT examples
        with the fused and with the temporary adapter (and the backbone, on an interval-scale metric),
        P(retention >= the bar) from the paired-bootstrap standard error."""
        n = self.full.sample_new_examples

        def per_example(delta: AdapterDelta | None, label: str) -> list[float]:
            values = self._measure(delta, task_id, split=SplitName.SUPPORT, n=n, label=label)["per_example_primary"]
            if any(v is None for v in values):
                raise PreconditionError(f"{label}: a per-example score is missing")
            return [float(v) for v in values]

        zs = per_example(None, f"sample:backbone:{task_id}:new{n}") if self.interval_scale(task_id) else None
        check = retention_check(per_example(fused, f"sample:{task_id}:{host}:new{n}"),
                                per_example(temp_delta, f"sample:{task_id}:temp:new{n}"), zs,
                                resamples=self.full.sample_bootstrap, seed=f"d042:{self.cfg.seed}:{task_id}:{host}",
                                equivalence=self.full.equivalence)
        return {"host_id": host, **check}

    # -- decisions (phases 5 and 6) -------------------------------------------------
    @staticmethod
    def _family(policy: str) -> str:
        """Which frozen utility model a policy decides with."""
        return "amaun_v0" if policy == "amaun_v0" else "amaun"   # amaun_v2 uses the selected model

    def probes(self, task_id: str, candidates: Sequence[AdapterEntry]) -> dict[str, Any]:
        """SUPPORT probes: loss (gate features) and measured score for the backbone and candidates."""
        n = self.full.probe_examples
        gate_features = self.runner.reuse_gate_features(task_id, candidates, probe_examples=n)
        backbone = {"loss": next(iter(gate_features.values()))["base_loss"] if gate_features else float("nan"),
                    "score": self._measure(None, task_id, split=SplitName.SUPPORT, n=n,
                                           label=f"probe:{task_id}:backbone")["primary_score"]}
        if not gate_features:
            from amaun.manager.reuse_gate import support_probe_batches
            batches = support_probe_batches(self.backbone.tokenizer, self.tasks[task_id], self.splits[task_id], count=n)
            backbone["loss"] = probe_quality(self.peft_model, None, batches, self.backbone.device, ece_bins=10)["loss"]
        scores = {e.adapter_id: {"loss": gate_features[e.adapter_id]["cand_loss"],
                                 "score": self._measure(e.delta, task_id, split=SplitName.SUPPORT, n=n,
                                                        label=f"probe:{task_id}:{e.adapter_id}")["primary_score"]}
                  for e in candidates}
        return {"backbone": backbone, "candidates": scores, "gate_features": gate_features}

    def temp_probe(self, task_id: str, temp_delta: AdapterDelta) -> dict[str, Any]:
        """C1: the temporary adapter's SUPPORT probe score (same examples as the other probes)."""
        n = self.full.probe_examples
        return {"score": self._measure(temp_delta, task_id, split=SplitName.SUPPORT, n=n,
                                       label=f"probe:{task_id}:temp")["primary_score"]}

    def interval_scale(self, task_id: str) -> bool:
        """Whether the task's primary metric is on an interval scale (D-027: judged by gain over zero-shot)."""
        return self.tasks[task_id].primary_score in criteria.INTERVAL_SCALE_METRICS

    def cap_aware(self, *, task_id: str, backbone: Mapping[str, float], temp: Mapping[str, float],
                  vectors: Mapping[str, FeatureVector], pair_prediction: Any = None,
                  sample_choice: Mapping[str, Any] | None = None, use_sample: bool = False) -> dict[str, Any] | None:
        """C3: amaun_v2's choice at the cap from the frozen utility model's heads (FR-S3.1).

        ``pair_prediction`` (streams only) is the best stored pair ``(keep, merged, r_hat, f_hat)``;
        Phase 5 has no COMPRESS option measured, so it passes None.  ``use_sample`` (D-042): the FUSE
        host and its predicted retention and forgetting come from the sample-correction model's
        ``sample_choice`` instead (None: no host was sampled).
        """
        if use_sample:
            best_host = ((sample_choice["host_id"], sample_choice["retention"], sample_choice["forgetting"])
                         if sample_choice else None)
        else:
            frozen = self.models.get("amaun")
            if frozen is None or not vectors:
                return None
            heads = predicted_heads(frozen, vectors, run_mode=self.cfg.run_mode.value)
            host = max(heads, key=lambda c: (heads[c]["utility"], c))
            best_host = (host, heads[host]["primary_score"], heads[host]["forgetting"])
        return criteria.cap_aware_choice(
            backbone_score=backbone["score"], temp_score=temp["score"], best_host=best_host,
            best_pair=pair_prediction, interval_scale=self.interval_scale(task_id))

    def decide(self, *, task_id: str, task_index: int, temp_delta: AdapterDelta,
               candidates: Sequence[AdapterEntry], policies: Sequence[str], log_as: str) -> dict[str, Any]:
        """Every requested policy's choice for one arrival.  Reads SUPPORT only (no TEST)."""
        if not candidates:
            return {"decisions": {p: {"option": criteria.CREATE, "reason": "repository empty"} for p in policies},
                    "probes": None}
        started = time.perf_counter()
        probes = self.probes(task_id, candidates)
        backbone, cand = probes["backbone"], probes["candidates"]
        gate = None
        if self.reuse_gate is not None and any(p in policies for p in (*GATE_POLICIES, "sample_rule")):
            gate = self.reuse_gate.decide(probes["gate_features"], run_mode=self.cfg.run_mode.value)
        temp_probe = self.temp_probe(task_id, temp_delta) if "amaun_v2" in policies else None
        probed = time.perf_counter()
        vectors: dict[str, FeatureVector] = {}
        if any(p in policies for p in (*UTILITY_POLICIES, "fixed_rule", "always_merge")):
            contexts = self.runner._build_contexts(task_id, task_index, temp_delta, candidates=list(candidates))
            vectors = {cid: self.runner.extractor.extract(ctx) for cid, ctx in contexts.items()}
            del contexts
        # R3-7: what deciding costs (SUPPORT probes are cached across policies and phases, so a later
        # decision on the same adapters can cost less than the first).
        timing = {"probes_seconds": probed - started, "features_seconds": time.perf_counter() - probed,
                  "n_candidates": len(candidates)}
        utilities: dict[str, dict[str, float] | None] = {}
        for family in ("amaun", "amaun_v0"):
            frozen = self.models.get(family)
            utilities[family] = None
            if frozen is not None and vectors and any(self._family(p) == family for p in policies
                                                      if p in UTILITY_POLICIES):
                scored = score_candidates(network=frozen.model, normalizer=frozen.normalizer, vectors=vectors,
                                          run_mode=self.cfg.run_mode.value)
                utilities[family] = {s.adapter_id: s.utility for s in scored}
        # D-042: sample each fused host once for every policy that decides FUSE from the samples.
        sample: dict[str, Any] | None = None
        sampled: dict[str, tuple[AdapterDelta, dict]] = {}
        if self.full.fuse_step == SAMPLE_STEP and any(p in (*SAMPLE_POLICIES, "sample_rule") for p in policies):
            sample_started = time.perf_counter()
            sample_rows, sampled = self._sample_candidates(task_id, temp_delta, candidates, probes)
            checks: dict[str, dict[str, Any]] = {}

            def new_task(host: str) -> dict[str, Any]:
                if host not in checks:
                    checks[host] = self._new_task_check(task_id, temp_delta, host, sampled[host][0])
                return checks[host]

            choice = None
            if self.sample_model is not None and sample_rows and any(p in SAMPLE_POLICIES for p in policies):
                row, p_forgetting = self.sample_model.choose(sample_rows)
                check = new_task(row.host_id)
                p_acc = p_acceptable(p_forgetting, check["p_retention_ok"])
                choice = {"host_id": row.host_id, "p_forgetting_ok": p_forgetting,
                          "p_retention_ok": check["p_retention_ok"], "p_acceptable": p_acc,
                          "retention": check["retention"], "retention_se": check["se"],
                          "forgetting": row.sample_forgetting, "threshold": self.full.sample_threshold,
                          "fuse": p_acc >= self.full.sample_threshold}
            rule_row = simple_rule_host(sample_rows, forgetting=self.full.forgetting)
            rule_host = None
            if rule_row is not None and "sample_rule" in policies:
                rule_host = rule_row.host_id if criteria.at_least(new_task(rule_row.host_id)["retention"], 1.0) else None
            sample = {"rows": [r.as_dict() for r in sample_rows], "choice": choice, "rule_host": rule_host,
                      "rule_candidate": rule_row.host_id if rule_row else None, "new_task_checks": checks,
                      "model_fitted": self.sample_model is not None, "examples": self.full.sample_examples,
                      "new_task_examples": self.full.sample_new_examples}
            timing["sample_seconds"] = time.perf_counter() - sample_started
            timing["n_sampled_hosts"] = len(sample_rows)
        margin = float(self.cfg.get("manager.reuse_prescreen_margin", 0.0))
        prescreen = {cid: (v.as_dict().get("performance.L_val_gap") is not None
                           and v.as_dict()["performance.L_val_gap"] <= margin) for cid, v in vectors.items()}
        rule = criteria.probe_rule(backbone, cand, equivalence=self.full.equivalence)
        decisions: dict[str, dict[str, Any]] = {}
        for policy in policies:
            if policy in UTILITY_POLICIES:
                frozen, scores = self.models.get(self._family(policy)), utilities[self._family(policy)]
                use_sample = self.full.fuse_step == SAMPLE_STEP and policy in SAMPLE_POLICIES
                if use_sample and self.sample_model is None:
                    decisions[policy] = {**rule, "fallback": "probe_rule (sample-correction model not fitted)"}
                    continue
                if not use_sample and frozen is None:
                    decisions[policy] = {**rule, "fallback": "probe_rule (utility network not fitted)"}
                    continue
                if policy in GATE_POLICIES:
                    reuse = gate.adapter_id if gate is not None and gate.fired else None
                elif frozen is not None and scores:   # D-020: REUSE from the post-training evidence
                    best = max(scores, key=lambda c: (scores[c], c))
                    reuse = best if scores[best] >= frozen.thresholds.tau_reuse and prescreen.get(best) else None
                else:
                    reuse = None
                if use_sample:      # D-042: FUSE into the model's host if P(acceptable) >= the threshold
                    choice = sample["choice"]
                    fuse_scores = {choice["host_id"]: choice["p_acceptable"]} if choice else None
                    fuse_tau = self.full.sample_threshold
                else:
                    fuse_scores, fuse_tau = scores, frozen.thresholds.tau_u
                if policy == "amaun_v2":
                    decision = criteria.amaun_v2_order(
                        reuse_choice=reuse, backbone=backbone, temp=temp_probe, utilities=fuse_scores,
                        tau_u=fuse_tau, equivalence=self.full.equivalence,
                        interval_scale=self.interval_scale(task_id))
                    if decision["option"] == criteria.CREATE:
                        capped = self.cap_aware(task_id=task_id, backbone=backbone, temp=temp_probe,
                                                vectors=vectors, use_sample=use_sample,
                                                sample_choice=sample["choice"] if use_sample else None)
                        if capped is not None:
                            decision["at_cap_option"] = capped["option"]
                            decision["at_cap"] = capped
                else:
                    decision = criteria.amaun_order(
                        reuse_choice=reuse, backbone=backbone, candidates=cand, utilities=fuse_scores,
                        tau_u=fuse_tau, equivalence=self.full.equivalence)
                if use_sample:
                    decision["fuse_step"] = SAMPLE_STEP
                decisions[policy] = decision
            elif policy == "sample_rule":   # D-042 2(g): the simple rule on the same samples
                reuse = gate.adapter_id if gate is not None and gate.fired else None
                host = (sample or {}).get("rule_host")
                decision = criteria.amaun_order(
                    reuse_choice=reuse, backbone=backbone, candidates=cand,
                    utilities={host: 1.0} if host else None, tau_u=1.0, equivalence=self.full.equivalence)
                if decision.get("step") == 2:
                    decision["reason"] = "sample rule: fewest changed answers, sample forgetting <= 1 %, retention >= 100 %"
                elif decision.get("step") == 3:
                    decision["reason"] = "no sampled host passed the sample rule"
                decisions[policy] = decision
            elif policy == "probe_rule":
                decisions[policy] = rule
            elif policy == "always_separate":
                decisions[policy] = {"option": criteria.CREATE, "reason": "policy: always create"}
            elif policy == "reuse_only":
                best = criteria.best_by_probe_score(cand)
                decisions[policy] = {"option": f"REUSE:{best}", "reason": "best SUPPORT probe score"}
            elif policy == "fuse_only":
                best = criteria.best_by_loss_gain(cand, backbone["loss"])
                decisions[policy] = {"option": f"FUSE:{best}", "reason": "best SUPPORT probe loss gain"}
            elif policy == "always_merge":
                strategy = AlwaysMergeStrategy(self.study.merge_feature,
                                               higher_is_more_similar=self.study.merge_feature_higher_is_more_similar)
                ranked = strategy.score(vectors, run_mode=self.cfg.run_mode.value)
                decisions[policy] = {"option": f"FUSE:{ranked[0].adapter_id}",
                                     "reason": f"nearest by {self.study.merge_feature}"}
            elif policy == "fixed_rule":
                threshold = (self.fixed_rule_threshold or {}).get("threshold")
                if threshold is None:
                    decisions[policy] = {"option": None, "reason": "fixed-rule threshold unavailable",
                                         "measured": False}
                    continue
                sim = self.cfg.section("manager").get("similarity") or {}
                strategy = SimilaritySelectionStrategy(SimilarityConfig(
                    str(sim.get("feature", "semantic.d_task_sq")), float(threshold),
                    bool(sim.get("higher_is_more_similar", False))))
                decision = strategy.decide(task_id=task_id, task_index=task_index,
                                           scores=strategy.score(vectors, run_mode=self.cfg.run_mode.value),
                                           repository_size=len(candidates), temp_adapter_trained=True,
                                           config_hash=self.cfg.config_hash)
                decisions[policy] = {"option": self._option_key(decision), "reason": decision.reason}
        for policy, decision in decisions.items():
            self.tracker.log_decision(task_id=task_id, task_index=task_index, strategy=policy, study=log_as,
                                      option=decision.get("option"), reason=decision.get("reason"),
                                      fallback=decision.get("fallback"))
        return {"decisions": decisions, "timing": timing, "sample": sample,
                # D-042: the fused adapters the samples came from (not JSON; Phase 5 and 6 reuse them).
                "sampled_fusions": sampled,
                "probes": {"backbone": backbone, "candidates": cand, **({"temp": temp_probe} if temp_probe else {})},
                "gate": gate.as_dict() if gate is not None else None, "utilities": utilities,
                "prescreen": prescreen,
                "features": {cid: {"values": v.as_dict(), "missing": list(v.missing)} for cid, v in vectors.items()}}

    # -- phase 5: evaluation tasks ------------------------------------------------
    def _temp(self, task_id: str) -> dict[str, Any]:
        """The evaluation task's dedicated adapter (trained once; reloaded after a resume)."""
        if task_id in self.temp:
            return self.temp[task_id]
        temp_id = f"temp-{task_id}"
        task = self.tasks[task_id]

        def train() -> dict[str, Any]:
            delta, record = train_adapter(
                backbone=self.backbone, task=task, guard=trainer_guard(self.splits[task_id]),
                lora_spec=self.runner.lora_spec, train_cfg=self.runner.train_cfg, resolved=self.cfg,
                adapter_id=temp_id, budget=self.runner.budget)
            entry = AdapterEntry(delta=delta, metadata=self.runner._metadata_for(
                temp_id, task, delta, record.as_dict(), AdapterOrigin.TRAINED, [task_id]))
            self.repository.candidates.put(entry)       # candidate store: never part of R_c
            return {"adapter_id": temp_id, "path": str(entry.path), "steps": record.steps,
                    "wall_seconds": record.wall_seconds, "final_train_loss": record.final_train_loss,
                    "train_rows": len(self.splits[task_id][SplitName.TRAIN]),
                    "peak_memory_bytes": record.peak_memory_bytes, "loss_trajectory": record.loss_trajectory,
                    "content_hash": delta.content_hash()}

        record = self._unit(f"P5:train:{task_id}", train)
        path = Path(record["path"])
        delta = AdapterDelta.load(path / "delta.pt")
        metadata = AdapterMetadata.load(path / "metadata.json")
        if delta.content_hash() != record["content_hash"]:
            raise PreconditionError(f"temporary adapter {temp_id} on disk does not match its checkpoint record")
        entry = AdapterEntry(delta=delta, metadata=metadata, path=path)
        self.temp[task_id] = {"delta": delta, "entry": entry, "record": record}
        return self.temp[task_id]

    def phase5_task(self, spec: Any, index: int) -> dict[str, Any]:
        task_id = spec.task_id
        self.runner.ensure_representation(task_id)
        temp = self._temp(task_id)
        candidates = self.repository.entries()

        # 1. Eligibility on VALIDATION, before any TEST read.
        n_val = self._examples("eligibility", task_id)
        zs_val = self._measure(None, task_id, split=SplitName.VALIDATION, n=n_val, label=f"eligibility:{task_id}:zero_shot")
        temp_val = self._measure(temp["delta"], task_id, split=SplitName.VALIDATION, n=n_val,
                                 label=f"eligibility:{task_id}:dedicated")
        eligibility = criteria.eligibility(temp_val["primary_score"], zs_val["primary_score"],
                                           threshold=self.full.eligibility_threshold)

        # 2. Every policy decides (SUPPORT only) and is logged.
        decided = self.decide(task_id=task_id, task_index=index, temp_delta=temp["delta"], candidates=candidates,
                              policies=self.full.policies, log_as="phase5")
        decisions = decided["decisions"]
        # D-042: a FUSE option the decision already sampled is measured on that same fused adapter.
        self._sampled_fusions = dict(decided.pop("sampled_fusions", None) or {})

        # 3. TEST: the measured option set.
        probes = decided["probes"]
        top = criteria.top_k_by_loss_gain(probes["candidates"], probes["backbone"]["loss"], self.fuse_k(len(candidates)))
        # Every FUSE a policy may execute: its choice, and a cap-aware policy's choice at the cap
        # (``at_cap_option``, amaun_v2), which under the FUSE fallback can lie outside the top k (review 3.1).
        chosen_fuse = sorted({option.partition(":")[2] for d in decisions.values()
                              for option in (d.get("option"), d.get("at_cap_option"))
                              if option and option.startswith("FUSE:")})
        fuse_set = list(dict.fromkeys(top + chosen_fuse))
        keys = [criteria.CREATE, criteria.BACKBONE] + [f"REUSE:{e.adapter_id}" for e in candidates] + \
               [f"FUSE:{c}" for c in fuse_set]
        options: dict[str, dict[str, Any]] = {}
        for key in keys:
            unit = f"P5:{task_id}:option:{key}"
            try:
                options[key] = self._unit(unit, lambda k=key: self._measure_option(task_id, k, temp, candidates),
                                          retry_oom=True)
            except Exception as exc:
                self.failures.append({"phase": "P5", "unit": unit, "error": f"{type(exc).__name__}: {exc}"})
                log.exception("option %s for %s failed", key, task_id)
                cleanup(self.backbone.device)
        self._sampled_fusions = {}
        unmeasured = sorted({e.adapter_id for e in candidates} - set(fuse_set))
        unmeasured_chosen = [p for p, d in decisions.items()
                             for option in (d.get("option"), d.get("at_cap_option"))
                             if option and option.startswith("FUSE:") and option.partition(":")[2] in unmeasured]
        if unmeasured_chosen:
            raise PreconditionError(f"{task_id}: policies {unmeasured_chosen} chose an unmeasured FUSE option")

        tables = {self._cap_label(cap): self._score_task(task_id, decisions, options, candidates, cap)
                  for cap in self.full.caps}
        # C2 (FR-S2.3): the same decisions re-scored under each secondary margin pair.
        sensitivity = {f"{self._cap_label(cap)}|eq={eq}|forgetting={fg}": self._score_task(
            task_id, decisions, options, candidates, cap, equivalence=eq, forgetting=fg)
            for eq, fg in self.full.sensitivity for cap in self.full.caps}
        payload = {
            "task_id": task_id, "kind": spec.kind, "related_to": spec.related_to,
            "temporary_adapter": {k: v for k, v in temp["record"].items() if k != "loss_trajectory"},
            "eligibility": {**eligibility, "examples": n_val, "metric": temp_val["primary_score_name"]},
            "decisions": decisions, "decision_timing": decided.get("timing"), "probes": probes,
            **({"sample": decided["sample"]} if decided.get("sample") is not None else {}),
            "reuse_gate": decided["gate"],
            "utilities": decided["utilities"], "prescreen": decided["prescreen"], "features": decided["features"],
            "measured_fuse_set": {"top_k_by_probe_loss_gain": top, "chosen_by_policies": chosen_fuse,
                                  "not_measured": unmeasured, "no_policy_chose_an_unmeasured_option": True},
            "options": options,
            "policy_outcomes": tables,
            **({"policy_outcomes_sensitivity": sensitivity} if sensitivity else {}),
            **self.phase5_extras(task_id, decided, options, candidates),
        }
        self._write(f"evaluation_{task_id}.json", payload)
        return {"eligibility": eligibility["status"], "decisions": {p: d.get("option") for p, d in decisions.items()},
                "tables": {cap: {"oracle": t["oracle"]["option"],
                                 "policies": {p: {k: v for k, v in r.items() if k in
                                                  ("executed", "decision_correct", "quality_shortfall",
                                                   "cost_excess", "forgetting", "acceptable")}
                                              for p, r in t["policies"].items()}}
                           for cap, t in tables.items()}}

    def fuse_k(self, n_candidates: int) -> int:
        """How many FUSE options Phase 5 measures (by probe-loss gain, plus every policy's choice)."""
        return n_candidates if self.full.fuse_top_k is None else self.full.fuse_top_k

    def phase5_extras(self, task_id: str, decided: Mapping[str, Any], options: Mapping[str, Any],
                      candidates: Sequence[AdapterEntry]) -> dict[str, Any]:
        """Extra per-task Phase 5 results (Study 2 adds the reuse-gate draws); none in Study 1."""
        return {}

    @staticmethod
    def _cap_label(cap: int | None) -> str:
        return study_scoring.cap_label(cap)

    def _measure_option(self, task_id: str, key: str, temp: Mapping[str, Any],
                        candidates: Sequence[AdapterEntry]) -> dict[str, Any]:
        outcome, _, candidate_id = key.partition(":")
        n = self._examples("test", task_id)
        base_bytes = sum(e.delta.storage_bytes() for e in candidates)
        train_seconds = float(temp["record"]["wall_seconds"])
        option: dict[str, Any] = {"key": key, "outcome": outcome, "candidate_id": candidate_id or None,
                                  "old_task_scores": {}, "old_task_standalone": {}, "old_drops": {}, "fusion": None}
        if outcome == criteria.CREATE:
            new = self._measure(temp["delta"], task_id, split=SplitName.TEST, n=n, label=f"option:{task_id}:{key}")
            option.update(adapters_after=len(candidates) + 1, training_seconds=train_seconds,
                          stored_bytes=base_bytes + temp["delta"].storage_bytes())
        elif outcome == criteria.BACKBONE:
            new = self._measure(None, task_id, split=SplitName.TEST, n=n, label=f"option:{task_id}:{key}")
            option.update(adapters_after=len(candidates), training_seconds=0.0, stored_bytes=base_bytes)
        elif outcome == "REUSE":
            entry = next(e for e in candidates if e.adapter_id == candidate_id)
            new = self._measure(entry.delta, task_id, split=SplitName.TEST, n=n, label=f"option:{task_id}:{key}")
            option.update(adapters_after=len(candidates), training_seconds=0.0, stored_bytes=base_bytes)
        else:
            entry = next(e for e in candidates if e.adapter_id == candidate_id)
            sampled = getattr(self, "_sampled_fusions", None) or {}
            if candidate_id in sampled:      # D-042: the adapter the decision sampled
                fused, fusion = sampled.pop(candidate_id)
            else:
                fused, fusion = self._fuse_with(self.selected, entry, temp["delta"], task_id,
                                                f"eval-{task_id}-fuse-{candidate_id}")
            new = self._measure(fused, task_id, split=SplitName.TEST, n=n, label=f"option:{task_id}:{key}")
            for t in entry.metadata.tasks_served:
                post = self._measure(fused, t, split=SplitName.TEST, n=self._examples("test", t),
                                     label=f"option:{task_id}:{key}:old:{t}")["primary_score"]
                pre = self._measure(entry.delta, t, split=SplitName.TEST, n=self._examples("test", t),
                                    label=f"standalone:test:{entry.adapter_id}")["primary_score"]
                option["old_task_scores"][t] = post
                option["old_task_standalone"][t] = pre
                zs = self._zero_shot(t, split=SplitName.TEST, n=self._examples("test", t))   # D-027, review #7
                if zs is not None:
                    option.setdefault("old_task_zero_shot", {})[t] = zs
                option["old_drops"][t] = criteria.task_drop(pre, post, zs)
            option.update(adapters_after=len(candidates), training_seconds=train_seconds + fusion["wall_seconds"],
                          stored_bytes=base_bytes - entry.delta.storage_bytes() + fused.storage_bytes(),
                          fusion=fusion)
            del fused
            cleanup(self.backbone.device)
        create_seconds = train_seconds
        option.update(
            new_task_score=new["primary_score"], new_task_metric=new["primary_score_name"],
            new_task_loss=new["mean_token_loss"], metrics=new["metrics"], per_example=new["per_example_primary"],
            predictions_file=new["predictions_file"],
            training_seconds_spent=option["training_seconds"],
            training_seconds_saved_vs_create=create_seconds - option["training_seconds"],
        )
        return option

    def _score_task(self, task_id: str, decisions: Mapping[str, Mapping[str, Any]],
                    options: Mapping[str, Mapping[str, Any]], candidates: Sequence[AdapterEntry],
                    cap: int | None, *, equivalence: float | None = None,
                    forgetting: float | None = None) -> dict[str, Any]:
        """Items 6-7 for one task under one cap setting (:func:`study_scoring.score_task`)."""
        standalone = {t: self._measure(e.delta, t, split=SplitName.TEST, n=self._examples("test", t),
                                       label=f"standalone:test:{e.adapter_id}")["primary_score"]
                      for e in candidates for t in e.metadata.tasks_served}
        return study_scoring.score_task(
            options, decisions, cap=cap, n_candidates=len(candidates),
            interval=self.tasks[task_id].primary_score in criteria.INTERVAL_SCALE_METRICS, standalone=standalone,
            equivalence=equivalence if equivalence is not None else self.full.equivalence,
            forgetting=forgetting if forgetting is not None else self.full.forgetting,
            resamples=self.full.bootstrap_resamples, cost_basis=self.full.cost_basis)

    def phase5_evaluation(self) -> dict[str, Any]:
        results = {}
        for index, spec in enumerate(self.study.evaluation_tasks, start=1):
            key = f"P5:{spec.task_id}"
            try:
                # D-041: a retry reruns the task; its finished inner units (the temporary adapter, each
                # measured option) are read back, as on a resume.
                results[spec.task_id] = self._unit(key, lambda s=spec, i=index: self.phase5_task(s, i),
                                                   retry_oom=True)
            except Exception as exc:
                self.failures.append({"phase": "P5", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                log.exception("evaluation task %s failed", spec.task_id)
                cleanup(self.backbone.device)
        comparison = self._compare_full(results)
        self._write("policy_comparison.json", comparison)
        return {"tasks": results, "policy_comparison": comparison}

    def _compare_full(self, results: Mapping[str, Any]) -> dict[str, Any]:
        """Policy tables over the eligible tasks, per cap setting (:func:`study_scoring.compare_policies`)."""
        eligible = [t for t, r in results.items() if r.get("eligibility") == "eligible"]
        payloads = {t: json.loads((self.tracker.paths.root / "decision_study" / f"evaluation_{t}.json").read_text())
                    for t in eligible}
        return study_scoring.compare_policies(
            payloads, eligible=eligible, non_discriminating=[t for t in results if t not in eligible],
            policies=self.full.policies, caps=self.full.caps, resamples=self.full.bootstrap_resamples)

    # -- phase 6: sequential stream -----------------------------------------------
    def phase6_stream(self) -> dict[str, Any]:
        from amaun.continual.sequential_stream import run_stream

        runs = {}
        for policy in self.full.stream["policies"]:
            for cap in self.full.stream["caps"]:
                name = f"{policy}_{self._cap_label(cap)}"
                key = f"P6:{name}"
                try:
                    runs[name] = self._unit(key, lambda p=policy, c=cap, n=name: run_stream(self, policy=p, cap=c, name=n),
                                            retry_oom=True)
                except Exception as exc:
                    self.failures.append({"phase": "P6", "unit": key, "error": f"{type(exc).__name__}: {exc}"})
                    log.exception("stream run %s failed", name)
                    cleanup(self.backbone.device)
                    continue
                self._write(f"stream_{name}.json", runs[name])
        return {name: {k: r[k] for k in ("policy", "cap", "fallback", "decision_counts", "final_repository_size",
                                         "final_repository_bytes", "mean_final_score")}
                for name, r in runs.items()}

    # -- phase 7: memory audit and repeatability ----------------------------------
    def phase7_audit(self) -> dict[str, Any]:
        new_id, old_id = self.full.fusion_pair_adapters[0], self.full.fusion_pair_adapters[1]
        new, old = self.repository.retrieve(new_id), self.repository.retrieve(old_id)
        task_id = new.metadata.tasks_served[0]
        n = self.study.memory_cycle_eval_examples
        post_cleanup, cycles = [], []
        for cycle in range(self.study.memory_cycles):
            self.monitor.record("cycle:start", cycle=cycle)
            standalone = self._evaluate(new.delta, self.tasks[task_id], utility_guard(self.splits[task_id]),
                                        split=SplitName.VALIDATION, n=n)
            fused, fusion = self._fuse_with(self.selected, old, new.delta, task_id, f"cycle{cycle}-fused")
            self.monitor.record("cycle:fused", cycle=cycle)
            result = self._evaluate(fused, self.tasks[task_id], utility_guard(self.splits[task_id]),
                                    split=SplitName.VALIDATION, n=n)
            cycles.append({"cycle": cycle, "standalone_score": standalone.primary_score,
                           "fused_score": result.primary_score, "fused_content_hash": fused.content_hash(),
                           "fusion_wall_seconds": fusion["wall_seconds"],
                           "peak_allocated_bytes": fusion["peak_allocated_bytes"]})
            del fused
            cleanup(self.backbone.device)
            post_cleanup.append(self.monitor.record("cycle:after_cleanup", cycle=cycle, count_tensors=True))
        report = stability_report(post_cleanup, allocated_tolerance_bytes=self.study.allocated_tolerance_bytes,
                                  tensor_tolerance=self.study.tensor_tolerance) if post_cleanup else {"verdict": "not_run"}
        scores = [c["fused_score"] for c in cycles]
        report.update({
            "cycle_definition": "load adapter -> evaluate -> fuse+KD (selected config) -> evaluate fused -> release",
            "variant": self.selected.name if self.selected else None, "cycles": cycles,
            "fused_score_spread": (max(scores) - min(scores)) if scores else None,
            "identical_fused_adapters": len({c["fused_content_hash"] for c in cycles}) == 1 if cycles else None,
        })
        self._write("memory_audit.json", report)
        return {k: report.get(k) for k in ("verdict", "fused_score_spread", "identical_fused_adapters")}

    # -- orchestration ------------------------------------------------------------
    def _restore(self, upto: str) -> None:
        """After a resume, rebuild the in-memory state that completed phases left behind."""
        if self.ckpt.has_unit("phase:P2"):
            self.selected = self.full.variant(self.ckpt.unit("phase:P2")["chosen"])
        if self.ckpt.phase_done("P4"):
            self._restore_frozen()
        for assignment in self.study.initial_adapters:
            self.runner.ensure_representation(assignment.task_id)

    def run(self, stop_after: str | None = None) -> dict[str, Any]:
        """Phases 0-7, each skipped when its checkpoint says it is done.  ``stop_after`` ends the session
        once that phase is done (e.g. ``P0``: the time projection before any training), leaving the
        run resumable from the next phase under the same config hash."""
        if stop_after is not None and stop_after not in PHASES:
            raise ValueError(f"stop_after must be one of {PHASES}, not {stop_after!r}")
        summary: dict[str, Any] = {
            "run_mode": self.cfg.run_mode.value, "is_reportable": self.cfg.run_mode.is_reportable,
            "experiment_id": self.cfg.experiment_id, "seed": self.cfg.seed, "config_hash": self.cfg.config_hash,
            "backbone": self.cfg.backbone.model_id, "time_budget_hours": self.study.time_budget_hours,
            **({"backbone_name": self.cfg.backbone.name,
                "adapted_modules": getattr(self.peft_model, "_amaun_adapted_modules", None)}
               if self.cfg.backbone.name else {}),
            "assignments": {"initial_adapters": [a.__dict__ for a in self.study.initial_adapters],
                            "evaluation_tasks": [t.__dict__ for t in self.study.evaluation_tasks]},
        }
        self._write("assignments.json", summary["assignments"])
        self._restore("all")
        steps = (("P0", self.phase0_preflight), ("P1", self.phase1_seeds), ("P2", self.phase2_fusion_selection),
                 ("P3", self.phase3_supervision), ("P4", self.phase4_utility), ("P5", self.phase5_evaluation),
                 ("P6", self.phase6_stream), ("P7", self.phase7_audit))
        for phase, function in steps:
            if self.ckpt.phase_done(phase):
                summary[phase] = self.ckpt.unit(f"phase:{phase}")
                if phase == stop_after:
                    summary["stopped_after"] = phase
                    break
                continue
            if not self.clock.allows(phase):
                summary["aborted"] = f"time budget exhausted before {phase}"
                break
            self.monitor.record(f"{phase}:start", count_tensors=True)
            start = time.perf_counter()
            result = function()
            seconds = time.perf_counter() - start
            self.clock.record(phase, seconds)
            # Wall time per phase across sessions (a resumed phase adds its remaining time).
            spent = self.ckpt.state.setdefault("phase_seconds", {})
            spent[phase] = spent.get(phase, 0.0) + seconds
            summary[phase] = result
            if phase == "P0" and not result["ok"]:
                summary["aborted"] = "preflight failed: see decision_study/preflight_full.json; nothing was run"
                break
            self.ckpt.state["failures"] = list(self.failures)       # survives a resume (review 3.3)
            self.ckpt.save_unit(f"phase:{phase}", result, elapsed=self._elapsed())
            self.ckpt.mark_phase(phase, elapsed=self._elapsed())
            if phase == stop_after:
                summary["stopped_after"] = phase
                break
        if "aborted" not in summary:
            assert_fingerprint_unchanged(self.backbone.model, self.backbone.fingerprint, phase="full_study")
            summary["backbone_fingerprint_unchanged"] = True
        projection = (self.ckpt.unit("phase:P0") or summary.get("P0") or {}).get("time_projection") or {}
        summary["projected_vs_actual_hours"] = {
            phase: {"projected": (projection.get("per_phase_hours") or {}).get(phase),
                    "actual": self.ckpt.state.get("phase_seconds", {}).get(phase, 0.0) / 3600.0}
            for phase in PHASES}
        summary["resumes"] = self.ckpt.resumes
        self._finish(summary)
        return summary

    def _phase_durations(self) -> dict[str, float]:
        """Wall seconds per phase over every session of the run (review 3.3): a resumed run's own clock
        holds only this session's phases, so the checkpoint's cumulative ``phase_seconds`` wins."""
        return {**super()._phase_durations(), **self.ckpt.state.get("phase_seconds", {})}
