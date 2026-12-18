"""M7 -- bootstrapping the utility network's own supervision (idea.md S9).

The targets do not exist a priori.  This module generates them by **actually performing**
candidate integrations on a *decision-development* task stream and measuring the outcome:

    for each dev task:
        train A_temp
        for each sampled candidate A_i:
            extract z_i
            perform a (possibly truncated) fusion of (A_i, A_temp)
            MEASURE the post-integration outcome on VALIDATION  -> y_i
    fit the normaliser on these z          (never on TEST -- idea.md S16.5)
    train g_omega on (z, y)                (never on TEST -- idea.md S16.6)
    select tau from the observed (U, beneficial) pairs   (D-005 dev_stream)

Everything here reads TRAIN / VALIDATION / SUPPORT through a utility guard.  No TEST handle
exists in this module, so the leakage constraint holds structurally rather than by care.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.lora import load_delta_into
from amaun.adapters.repository import AdapterRepository
from amaun.config import ResolvedConfig
from amaun.training.output_loss import lm_loss
from amaun.data.preprocess import IGNORE_INDEX, collate, masked_cross_entropy
from amaun.data.registry import TaskSpec
from amaun.data.splits import SplitName, TaskSplits, manager_guard, trainer_guard, utility_guard
from amaun.errors import ManagerError
from amaun.features.extractor import CandidateContext, FeatureExtractor
from amaun.features.normalizer import FeatureNormalizer
from amaun.fusion.layerwise import FusionConfig
from amaun.fusion.optimize import run_fusion_kd
from amaun.manager.decision import Thresholds
from amaun.manager.targets import (
    PairSampling,
    SupervisionExample,
    SupervisionSet,
    estimate_proxy_bias,
    measure_outcome_targets,
    sample_pairs,
)
from amaun.manager.reuse_gate import (
    GateExample,
    ReuseGate,
    ReuseGateConfig,
    compute_gate_features,
    reuse_gap,
    support_probe_batches,
)
from amaun.manager.task_representation import build_task_representation
from amaun.manager.threshold import select_thresholds
from amaun.manager.utility_network import (
    OUTCOME_HEADS,
    UtilityNetwork,
    UtilityNetworkConfig,
    train_utility_network,
)
from amaun.training.kd import KDConfig
from amaun.training.lora_trainer import TrainingConfig, train_adapter
from amaun.utils.logging import get_logger

log = get_logger("manager.bootstrap")


@dataclass
class BootstrapResult:
    network: UtilityNetwork
    normalizer: FeatureNormalizer
    thresholds: Thresholds
    supervision: SupervisionSet
    training_record: dict[str, Any]
    feature_names: list[str]
    wall_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    #: Stage-1 REUSE gate (D-003 O1), fitted on the same dev measurements; None if not configured.
    reuse_gate: Any | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "reuse_gate": self.reuse_gate.as_dict() if self.reuse_gate is not None else None,
            "thresholds": self.thresholds.as_dict(),
            "supervision": self.supervision.as_dict(),
            "utility_training": self.training_record,
            "feature_dimension": len(self.feature_names),
            "feature_names": self.feature_names,
            "wall_seconds": self.wall_seconds,
            "notes": list(self.notes),
        }


@torch.inference_mode()
def _validation_loss(model: Any, delta: AdapterDelta, task: TaskSpec, splits: TaskSplits,
                     tokenizer: Any, device: str, *, max_examples: int, batch_size: int = 4,
                     chunk: int | None = None) -> float:
    """Token-level mean masked CE on VALIDATION with ``delta`` installed. Never touches TEST.

    ``chunk`` (``training.output_loss_chunk``, Study 2) computes each batch's loss with the output
    layer in chunks of answer positions (:func:`amaun.training.output_loss.lm_loss`, the same mean up
    to summation order): at batch 16 on Gemma 4's 262k vocabulary the full logits beside the vLLM
    server are the spike the training step and ``evaluate_loss`` avoid.  ``None``: full logits.

    Batched: the previous form collated all ``max_examples`` into ONE forward pass, so its
    logits tensor grew with the example count (it OOM'd on MPS at 32 examples, which is why
    ``features.performance.max_eval_examples`` had been lowered to 8 for local_smoke).  Each
    batch's mean is re-weighted by its response-token count, so the result is the same
    token-level mean the single pass computed.
    """
    guard = utility_guard(splits)
    examples = list(guard.get(SplitName.VALIDATION))[:max_examples]
    if not examples:
        return float("nan")
    load_delta_into(model, delta)
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(examples), max(1, batch_size)):
        rows = examples[start : start + max(1, batch_size)]
        batch = collate(
            tokenizer, rows,
            max_input_tokens=task.max_input_tokens, max_target_tokens=task.max_target_tokens,
            prompt_truncation=task.prompt_truncation,
        ).to(device)
        tokens = int((batch.labels[:, 1:] != IGNORE_INDEX).sum())
        if tokens:
            if chunk:
                head = model.get_base_model() if hasattr(model, "get_base_model") else model
                loss = lm_loss(head, batch, chunk=chunk, call=model)
            else:
                logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
                loss = masked_cross_entropy(logits, batch.labels)
                del logits
            total += float(loss) * tokens
            count += tokens
        del batch
    return total / count if count else float("nan")


def _loss_to_score(loss: float, *, scale: float) -> float:
    """Map a validation loss to a bounded score in (0,1] for the ``primary_score`` head.

    A proxy for task score during bootstrapping: generating and scoring text for every candidate
    pair would multiply the already-dominant bootstrap cost (D-010).  ``exp(-loss/scale)`` is a
    strictly monotone transform, so it preserves the *ordering* the utility head needs.

    ``scale`` is a config value (``utility.supervision.loss_to_score_scale``), not a literal:
    it changes how much utility differences compress at high loss, which is an
    experiment-affecting choice (development rule 7).  The fact that these targets are proxies is
    recorded in the bootstrap notes so they cannot be mistaken for measured task metrics.
    """
    import math

    if not math.isfinite(loss) or scale <= 0:
        return 0.0
    return float(math.exp(-max(0.0, loss) / scale))


def bootstrap_utility_network(
    *,
    cfg: ResolvedConfig,
    backbone: Any,
    peft_model: Any,
    repository: AdapterRepository,
    dev_tasks: Sequence[TaskSpec],
    splits: Mapping[str, TaskSplits],
    extractor: FeatureExtractor,
    all_tasks: Sequence[TaskSpec] | None = None,
) -> BootstrapResult:
    """Generate supervision, fit the normaliser, train ``g_omega``, and select thresholds.

    ``all_tasks`` lets forgetting be measured on a candidate's prior tasks even when those are
    not dev tasks (a bootstrapped seed adapter's task usually is not).  The previous lookup
    searched ``dev_tasks`` only, so forgetting on any other prior task was silently 0.0 and the
    integration could be labelled beneficial without having been measured.
    """
    if repository.is_empty:
        raise ManagerError(
            "utility bootstrapping needs a non-empty repository: there are no candidate pairs to "
            "observe. Run the bootstrap_six protocol first, or supply seed adapters."
        )
    if not dev_tasks:
        raise ManagerError(
            "no decision-development tasks supplied. Selecting thresholds on the evaluated "
            "stream would be selection on test data (docs/decision_register.md D-005)."
        )

    start = time.perf_counter()
    supervision_cfg = cfg.section("utility")["supervision"]
    lora_spec_cfg = cfg.section("lora")
    from amaun.adapters.lora import LoRASpec

    lora_spec = LoRASpec.from_config(lora_spec_cfg)
    train_cfg = TrainingConfig.from_config(cfg.section("training"))
    fusion_cfg = FusionConfig.from_config(cfg.section("fusion"), lora_learning_rate=train_cfg.learning_rate)
    kd_cfg = KDConfig.from_config(cfg.section("kd"))
    max_eval = int(cfg.get("features.performance.max_eval_examples", 8))
    score_scale = float(cfg.get("utility.supervision.loss_to_score_scale"))

    proxy_steps = int(supervision_cfg["proxy_steps"])
    proxy_validation_frac = float(supervision_cfg.get("proxy_validation_frac", 0.0))
    max_pairs = int(supervision_cfg["max_pairs_per_event"])
    sampling = PairSampling(supervision_cfg["pair_sampling"])

    supervision = SupervisionSet(fit_split="utility_train")
    full_examples: list[SupervisionExample] = []
    notes = [
        "primary_score targets during bootstrap are a monotone transform of VALIDATION loss, "
        "not a generated-text metric: scoring text for every candidate pair would multiply the "
        "dominant bootstrap cost (D-010). Ordering is preserved; absolute values are proxies.",
    ]

    task_lookup = {t.task_id: t for t in (all_tasks or ())}
    task_lookup.update({t.task_id: t for t in dev_tasks})
    n_unmeasured_forgetting = 0
    eval_batch = int(cfg.get("training.batch_size"))
    gate_section = cfg.section("utility").get("reuse_gate")
    gate_cfg = ReuseGateConfig.from_config(gate_section) if gate_section else None
    gate_examples: list[GateExample] = []

    for task in dev_tasks:
        task_splits = splits[task.task_id]
        temp_id = f"devtemp-{task.task_id}"
        temp_delta, _ = train_adapter(
            backbone=backbone, task=task, guard=trainer_guard(task_splits),
            lora_spec=lora_spec, train_cfg=train_cfg, resolved=cfg, adapter_id=temp_id,
        )
        temp_loss = _validation_loss(
            peft_model, temp_delta, task, task_splits, backbone.tokenizer, backbone.device,
            max_examples=max_eval, batch_size=eval_batch,
        )
        baseline_score = _loss_to_score(temp_loss, scale=score_scale)

        # Stage-1 gate evidence: temp-free features on SUPPORT, labelled with the measured gap
        # between each existing adapter and this task's dedicated adapter on VALIDATION.
        if gate_cfg is not None:
            representation = build_task_representation(
                task.task_id, manager_guard(task_splits), config=cfg.section("task_repr"),
                backbone=backbone, descriptor=task.description,
            )
            gate_features = compute_gate_features(
                model=peft_model, device=backbone.device,
                probe_batches=support_probe_batches(backbone.tokenizer, task, task_splits,
                                                    count=gate_cfg.probe_examples),
                task_embedding=representation.embedding, candidates=repository.entries(),
                ece_bins=int(cfg.get("features.performance.ece_bins", 10)),
            )

        # Features for every candidate (cheap relative to fusion).
        vectors = {}
        for entry in repository.entries():
            candidate_loss = _validation_loss(
                peft_model, entry.delta, task, task_splits, backbone.tokenizer,
                backbone.device, max_examples=max_eval, batch_size=eval_batch,
            )
            if gate_cfg is not None:
                gate_examples.append(GateExample(
                    task_id=task.task_id, candidate_id=entry.adapter_id,
                    features=gate_features[entry.adapter_id],
                    gap=reuse_gap(candidate_loss, temp_loss, scale=score_scale),
                ))
            ctx = CandidateContext(
                temp_id=temp_id, temp_delta=temp_delta,
                candidate_id=entry.adapter_id, candidate_delta=entry.delta,
                candidate_metadata=entry.metadata, task_index=0,
                total_events=max(1, len(dev_tasks)),
                candidate_task_embedding=entry.metadata.task_embedding,
                temp_quality={"loss": temp_loss},
                candidate_quality={"loss": candidate_loss},
                repository_bytes=float(repository.memory_bytes()),
                repository_size=len(repository),
            )
            vectors[entry.adapter_id] = extractor.extract(ctx)

        chosen = sample_pairs(
            vectors, policy=sampling, max_pairs=max_pairs, seed=cfg.seed
        )
        supervision.n_pairs_considered += len(vectors)

        guard = utility_guard(task_splits)
        task_examples = list(guard.get(SplitName.TRAIN))[:4]
        task_batches = [
            collate(
                backbone.tokenizer, task_examples[i : i + 2],
                max_input_tokens=task.max_input_tokens, max_target_tokens=task.max_target_tokens,
                prompt_truncation=task.prompt_truncation,
            )
            for i in range(0, len(task_examples), 2)
        ] or None
        if task_batches is None:
            raise ManagerError(f"dev task '{task.task_id}' has no TRAIN examples for fusion")
        retention = [task_batches[0]]

        for position, candidate_id in enumerate(chosen):
            entry = repository.retrieve(candidate_id)
            run_full = (
                proxy_validation_frac > 0.0
                and position < max(1, int(round(proxy_validation_frac * len(chosen))))
            )
            steps = fusion_cfg.steps if run_full else proxy_steps
            trial_cfg = FusionConfig(**{**fusion_cfg.__dict__, "steps": steps})

            fused_delta, record = run_fusion_kd(
                backbone=backbone, peft_model=peft_model,
                components=[entry.delta, temp_delta],
                task_batches=task_batches, retention_batches=retention,
                fusion_cfg=trial_cfg, kd_cfg=kd_cfg,
                fused_adapter_id=f"bootstrap-{candidate_id}-{task.task_id}",
                default_rank=lora_spec.r,
            )
            supervision.n_pairs_evaluated += 1

            # --- MEASURE the post-integration outcome (this is the supervision signal) -----
            post_loss = _validation_loss(
                peft_model, fused_delta, task, task_splits, backbone.tokenizer, backbone.device,
                max_examples=max_eval, batch_size=eval_batch,
            )
            candidate_prior_loss = _validation_loss(
                peft_model, entry.delta, task, task_splits, backbone.tokenizer, backbone.device,
                max_examples=max_eval, batch_size=eval_batch,
            )
            # Forgetting: how much worse the fused adapter is on the candidate's own prior
            # task(s) than the candidate was. Positive means capability was lost.
            forgetting = 0.0
            forgetting_measured = True
            prior_task_ids = list(entry.metadata.tasks_served)
            if prior_task_ids:
                drops = []
                for prior_id in prior_task_ids:
                    prior_task = task_lookup.get(prior_id)
                    if prior_task is None or prior_id not in splits:
                        forgetting_measured = False
                        continue
                    before = _loss_to_score(
                        _validation_loss(
                            peft_model, entry.delta, prior_task, splits[prior_id],
                            backbone.tokenizer, backbone.device, max_examples=max_eval, batch_size=eval_batch,
                        ),
                        scale=score_scale,
                    )
                    after = _loss_to_score(
                        _validation_loss(
                            peft_model, fused_delta, prior_task, splits[prior_id],
                            backbone.tokenizer, backbone.device, max_examples=max_eval, batch_size=eval_batch,
                        ),
                        scale=score_scale,
                    )
                    drops.append(max(0.0, before - after))
                forgetting = sum(drops) / len(drops) if drops else 0.0

            if not forgetting_measured:
                n_unmeasured_forgetting += 1
            targets, beneficial = measure_outcome_targets(
                primary_score_post=_loss_to_score(post_loss, scale=score_scale),
                forgetting_post=forgetting,
                confidence_post=_loss_to_score(post_loss, scale=score_scale),
                memory_bytes_post=fused_delta.storage_bytes(),
                communication_bytes_post=fused_delta.storage_bytes(),
                long_term_loss_post=post_loss if post_loss == post_loss else 0.0,
                primary_score_baseline=baseline_score,
            )
            # An integration whose forgetting could not be measured is never counted beneficial.
            beneficial = beneficial and forgetting_measured
            example = SupervisionExample(
                candidate_id=candidate_id, task_id=task.task_id,
                features=vectors[candidate_id], targets=targets,
                proxy=not run_full, proxy_steps=None if run_full else proxy_steps,
                beneficial=beneficial,
            )
            supervision.examples.append(example)
            if run_full:
                full_examples.append(example)

    if not supervision.examples:
        raise ManagerError("bootstrapping produced zero supervision examples")
    if n_unmeasured_forgetting:
        notes.append(
            f"{n_unmeasured_forgetting} integration(s) had a prior task without loadable splits, "
            f"so their forgetting was not measured; they are labelled NOT beneficial"
        )

    supervision.proxy_bias = estimate_proxy_bias(
        [e for e in supervision.examples if e.proxy], full_examples
    )
    if not full_examples and proxy_validation_frac > 0:
        notes.append(
            "no full-convergence pairs were run, so proxy bias could not be measured; "
            "utility targets are proxy-only (assumption A-12 unverified for this run)"
        )

    network, normalizer, thresholds, record, _ = fit_utility_model(cfg, supervision)
    reuse_gate = (ReuseGate.fit(gate_examples, gate_cfg, run_mode=cfg.run_mode.value)
                  if gate_cfg is not None else None)
    if reuse_gate is not None:
        notes.extend(f"reuse gate: {note}" for note in reuse_gate.notes)

    log.info(
        "utility bootstrap: %d examples (%d proxy), final L_U=%.5f, tau_u=%.4f tau_reuse=%.4f",
        len(supervision), sum(1 for e in supervision.examples if e.proxy),
        record.final_loss or float("nan"), thresholds.tau_u, thresholds.tau_reuse,
    )
    return BootstrapResult(
        network=network,
        normalizer=normalizer,
        thresholds=thresholds,
        supervision=supervision,
        training_record=record.as_dict(),
        feature_names=list(normalizer.feature_names),
        wall_seconds=time.perf_counter() - start,
        notes=notes,
        reuse_gate=reuse_gate,
    )


def fit_utility_model(
    cfg: ResolvedConfig, supervision: SupervisionSet
) -> tuple[UtilityNetwork, FeatureNormalizer, Thresholds, Any, list[float]]:
    """Fit the normaliser, train ``g_omega``, and select thresholds from measured supervision.

    Shared by :func:`bootstrap_utility_network` and the decision study, so both fit the
    utility model through exactly the same code.  Returns the in-sample utilities as well,
    because threshold selection is made on them.
    """
    # --- fit the normaliser on THIS split only (idea.md S4.7 / S16.5) --------------------
    normalizer = FeatureNormalizer(epsilon=float(cfg.get("utility.normalisation.epsilon", 1e-8)))
    normalizer.fit(
        [example.features for example in supervision.examples],
        split=str(cfg.get("utility.normalisation.fit_split", "utility_train")),
        run_mode=cfg.run_mode.value,
    )

    features, targets_tensor = supervision.tensors(normalizer, cfg.run_mode.value, OUTCOME_HEADS)
    network = UtilityNetwork(
        features.shape[1], UtilityNetworkConfig.from_config(cfg.section("utility")["network"])
    )
    record = train_utility_network(
        network, features, targets_tensor,
        config=cfg.section("utility")["training"],
        fit_split=supervision.fit_split, run_mode=cfg.run_mode.value, seed=cfg.seed,
    )

    # --- select thresholds from the observed (U, beneficial) pairs (D-005) ---------------
    network.eval()
    with torch.no_grad():
        utilities = [float(u) for u in network.utility(features)]
    thresholds = select_thresholds(
        cfg.section("manager")["threshold"],
        observed_utilities=utilities,
        beneficial_flags=[example.beneficial for example in supervision.examples],
    )
    return network, normalizer, thresholds, record, utilities
