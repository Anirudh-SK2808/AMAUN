"""M8 -- Algorithm 2: layer-wise learnable fusion with KD-guided joint optimisation.

Implements idea.md S6.7 literally, in order:

    1. compute Delta_W_old_l and Delta_W_temp_l for every layer     -> build_fused_model
    2. initialise alpha_l = 0.5                                     -> FusedLoRALinear
    3. Delta_W_merge_l = alpha_l Delta_W_old_l + (1-alpha_l) Delta_W_temp_l
    4. construct the merged model
    5. run A_old on D_rep and store q_old                           <- BEFORE step 6
    6-11. repeat: L_total = L_new(D_t) + lambda L_KD(D_rep); update phi_merge AND every a_l
    12. return the optimised merged adapter and [alpha_1 .. alpha_L]

Step 5 happens before the fused model is built, because once fusion is in place the model no
longer *is* ``A_old``.  The step order is asserted, not just documented (invariant I8.6).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from amaun.adapters.delta import AdapterDelta
from amaun.adapters.lora import load_delta_into
from amaun.data.preprocess import TokenizedBatch
from amaun.training.output_loss import lm_loss
from amaun.errors import FusionError
from amaun.fusion.layerwise import (
    FusionConfig,
    FusionState,
    assert_sources_unmutated,
    build_fused_model,
    build_optimizer,
    collapse,
    teardown_fused_model,
)
from amaun.fusion.refactorize import RefactorizationReport
from amaun.models.backbone import assert_backbone_frozen
from amaun.training.checkpointing import checkpointing
from amaun.training.kd import KDConfig, TeacherCache, capture_teacher, kd_loss, verify_teacher
from amaun.utils.logging import get_logger

log = get_logger("fusion.optimize")


@dataclass
class FusionRecord:
    """Everything observed during one fusion event, for the fusion log."""

    fused_adapter_id: str
    component_ids: list[str]
    steps: int = 0
    alpha_trajectory: list[dict[str, Any]] = field(default_factory=list)
    loss_trajectory: list[dict[str, float]] = field(default_factory=list)
    final_alpha_by_layer: dict[str, list[float]] = field(default_factory=dict)
    trainable_parameters: dict[str, int] = field(default_factory=dict)
    kd: dict[str, Any] = field(default_factory=dict)
    refactorization: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0
    sources_verified_unmutated: bool = False
    alpha_moved_from_init: bool = False

    def as_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    def loss_trend(self) -> dict[str, Any]:
        """Mean ``L_new`` / ``L_KD`` over the first and last 10 % of steps (at least one step each),
        so a reader sees at a glance whether KD dominated (run 1: L_KD fell 9-37x, L_new rose)."""
        if not self.loss_trajectory:
            return {}
        window = max(1, len(self.loss_trajectory) // 10)
        first, last = self.loss_trajectory[:window], self.loss_trajectory[-window:]

        def mean(rows: list[dict[str, float]], key: str) -> float:
            return sum(r[key] for r in rows) / len(rows)

        return {
            "window_steps": window,
            **{f"{key}_{edge}": mean(rows, key)
               for key in ("L_new", "L_KD") for edge, rows in (("first", first), ("last", last))},
        }

    def alpha_summary(self) -> dict[str, float]:
        """Mean coefficient per component across layers -- the interpretability signal of S6.6."""
        if not self.final_alpha_by_layer:
            return {}
        n_components = len(next(iter(self.final_alpha_by_layer.values())))
        summary = {}
        for index in range(n_components):
            values = [alphas[index] for alphas in self.final_alpha_by_layer.values()]
            summary[f"alpha_mean_component_{index}"] = sum(values) / len(values)
        return summary


def backward_fusion_losses(
    model: Any,
    batch: TokenizedBatch,
    retention: TokenizedBatch | None,
    teacher_logits: torch.Tensor | None,
    *,
    kd_cfg: KDConfig,
    output_loss_chunk: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate the gradient of ``L_new + lambda * L_KD`` with one backward pass per term.

    ``d(L_new + lambda L_KD) = dL_new + lambda dL_KD``, so two backward passes into the same
    ``.grad`` give the joint gradient (up to floating-point summation order) -- but the task
    graph is freed before the retention forward runs, so only one graph is alive at a time.
    Returns both losses, detached.  ``L_KD`` is zero when there is no retention batch.
    ``output_loss_chunk`` computes ``L_new``'s output layer + loss in chunks of answer positions
    (the same mean; Study 2, D-034); ``L_KD`` runs on two-row retention batches and is unchanged.
    """
    loss_new = lm_loss(model, batch, chunk=output_loss_chunk)
    loss_new.backward()
    loss_kd = torch.zeros((), device=loss_new.device)
    if retention is not None and teacher_logits is not None:
        student_logits = model(
            input_ids=retention.input_ids, attention_mask=retention.attention_mask
        ).logits
        loss_kd = kd_loss(student_logits, teacher_logits, retention.labels, temperature=kd_cfg.temperature)
        (kd_cfg.lam * loss_kd).backward()
        del student_logits
    return loss_new.detach(), loss_kd.detach()


def run_fusion_kd(
    *,
    backbone: Any,
    peft_model: Any,
    components: Sequence[AdapterDelta],
    task_batches: Sequence[TokenizedBatch],
    retention_batches: Sequence[TokenizedBatch],
    fusion_cfg: FusionConfig,
    kd_cfg: KDConfig,
    fused_adapter_id: str,
    default_rank: int | None = None,
    budget: Any | None = None,
    gradient_checkpointing: bool = False,
    output_loss_chunk: int | None = None,
    extra_teachers: Sequence[tuple[AdapterDelta, Sequence[TokenizedBatch]]] = (),
) -> tuple[AdapterDelta, FusionRecord]:
    """Run Algorithm 2 and return the optimised fused adapter.

    ``components[0]`` must be ``A_old`` (the selected repository adapter, which is also the
    KD teacher) and ``components[-1]`` is ``A_temp``.  ``extra_teachers`` adds ``(adapter,
    retention batches)`` pairs distilled the same way (Study 2: a COMPRESS whose merged adapter
    already serves several tasks protects those tasks with that adapter as their teacher; review
    2.5); their logits are captured before fusion too, and the KD term cycles over every teacher's
    batches.  ``gradient_checkpointing`` recomputes each
    layer's activations in the backward pass (same gradients, less memory; Study 2, D-034), and
    ``output_loss_chunk`` chunks the task loss's output layer + loss (see ``backward_fusion_losses``).
    """
    if len(components) < 2:
        raise FusionError("fusion requires at least A_old and A_temp")
    if not task_batches:
        raise FusionError("fusion needs at least one batch of current-task data (D_t)")

    old_adapter = components[0]
    record = FusionRecord(
        fused_adapter_id=fused_adapter_id,
        component_ids=[component.adapter_id for component in components],
    )
    start = time.perf_counter()
    device = backbone.device

    # ---- Step 5 (done first): capture the teacher while the model is still A_old ---------
    teacher: TeacherCache | None = None
    # lambda = 0 or a training-free fusion (steps = 0, the B3 uniform average) has no KD term, so
    # no teacher is captured and no retention batch is ever run (l4_full_study item 2).
    extra_teachers = [(delta, list(batches)) for delta, batches in extra_teachers if batches]
    if kd_cfg.enabled and kd_cfg.lam != 0.0 and fusion_cfg.steps > 0 and (retention_batches or extra_teachers):
        load_delta_into(peft_model, old_adapter)
        teacher = capture_teacher(
            peft_model,
            retention_batches,
            teacher_adapter_id=old_adapter.adapter_id,
            temperature=kd_cfg.temperature,
            device=device,
            top_p_truncation=kd_cfg.top_p_truncation,
        )
        verify_teacher(teacher, old_adapter.adapter_id)
        record.kd = {**teacher.as_dict(), "lambda": kd_cfg.lam, "enabled": True}
        for extra_adapter, extra_batches in extra_teachers:
            load_delta_into(peft_model, extra_adapter)
            extra = capture_teacher(peft_model, extra_batches, teacher_adapter_id=extra_adapter.adapter_id,
                                    temperature=kd_cfg.temperature, device=device,
                                    top_p_truncation=kd_cfg.top_p_truncation)
            teacher.batches.extend(extra.batches)
            teacher.logits.extend(extra.logits)
            record.kd.setdefault("extra_teachers", []).append(extra.as_dict())
        record.kd["num_batches"] = len(teacher.batches)
    else:
        if not kd_cfg.enabled:
            reason = "kd.enabled=false (ablation A4)"
        elif kd_cfg.lam == 0.0:
            reason = "kd.lambda=0: no KD term"
        elif fusion_cfg.steps <= 0:
            reason = "no optimisation steps (training-free fusion)"
        else:
            reason = "no retention data available for D_rep"
        record.kd = {"enabled": False, "reason": reason,
                     "lambda": kd_cfg.lam if kd_cfg.enabled else 0.0}

    # ---- Steps 1-4: build the fused model -----------------------------------------------
    base_model = backbone.model
    source_hashes_before = {c.adapter_id: c.content_hash() for c in components}
    state: FusionState = build_fused_model(base_model, list(components), fusion_cfg)
    record.trainable_parameters = state.trainable_parameter_count()

    initial_alpha = state.alpha_by_layer()
    record.alpha_trajectory.append({"step": 0, "alpha": initial_alpha})

    try:
        optimizer = build_optimizer(state, fusion_cfg)
        # The fused model must not have unfrozen anything in the backbone.
        assert_backbone_frozen(base_model, allow=set(
            name for name, param in base_model.named_parameters() if param.requires_grad
            and ("fusion_logit" in name or "lora_A_" in name or "lora_B_" in name)
        ))

        # ---- Steps 6-11: joint optimisation ---------------------------------------------
        base_model.train()
        with checkpointing(base_model, gradient_checkpointing):     # Study 2 (D-034)
            for step in range(1, fusion_cfg.steps + 1):
                batch = task_batches[(step - 1) % len(task_batches)].to(device)
                optimizer.zero_grad(set_to_none=True)

                retention = teacher_logits = None
                if teacher is not None and kd_cfg.lam != 0.0:
                    index = (step - 1) % len(teacher.batches)
                    retention = teacher.batches[index].to(device)
                    teacher_logits = teacher.logits[index]
                loss_new, loss_kd = backward_fusion_losses(
                    base_model, batch, retention, teacher_logits, kd_cfg=kd_cfg,
                    output_loss_chunk=output_loss_chunk,
                )

                total = loss_new + kd_cfg.lam * loss_kd
                optimizer.step()

                if budget is not None:
                    budget.add_steps()
                    budget.add_batch(tokens=int(batch.attention_mask.sum()), examples=len(batch))

                record.loss_trajectory.append(
                    {
                        "step": step,
                        "L_new": float(loss_new.detach()),
                        "L_KD": float(loss_kd.detach()),
                        "L_total": float(total.detach()),
                    }
                )
                record.alpha_trajectory.append({"step": step, "alpha": state.alpha_by_layer()})

        record.steps = fusion_cfg.steps
        record.final_alpha_by_layer = state.alpha_by_layer()

        # Invariant I8.5 in effect: if alpha never moved, the coefficients were not learning.
        record.alpha_moved_from_init = any(
            abs(final[i] - initial_alpha[key][i]) > 1e-9
            for key, final in record.final_alpha_by_layer.items()
            for i in range(len(final))
        )
        if fusion_cfg.steps > 0 and not record.alpha_moved_from_init:
            log.warning(
                "fusion coefficients did not move from initialisation after %d steps; alpha may "
                "be detached from the graph or the learning rate may be zero", fusion_cfg.steps,
            )

        # ---- Step 12: collapse to a storable adapter ------------------------------------
        fused_delta, report = collapse(
            state, list(components), fusion_cfg,
            adapter_id=fused_adapter_id, default_rank=default_rank,
        )
        record.refactorization = report.as_dict()
    finally:
        # Always restore the backbone, even if optimisation raised.
        teardown_fused_model(state)
        base_model.eval()

    # Invariant I8.4: the repository's adapters must be untouched.
    for component in components:
        if component.content_hash() != source_hashes_before[component.adapter_id]:
            from amaun.errors import FusionSourceMutatedError

            raise FusionSourceMutatedError(
                f"source adapter '{component.adapter_id}' was mutated during fusion"
            )
    record.sources_verified_unmutated = True
    record.wall_seconds = time.perf_counter() - start

    # Same MPS fragmentation issue as lora_trainer.train_adapter: a fresh optimiser per fusion
    # call, never explicitly released, left the caching allocator's high-water-mark climbing
    # across calls (observed: 480s -> 1059s on the second call alone). Drop it and reclaim.
    if "optimizer" in locals():
        del optimizer
    if device == "mps":
        torch.mps.empty_cache()

    log.info(
        "fused %s from %s in %d steps (%.1fs); mean alpha %s",
        fused_adapter_id, record.component_ids, record.steps, record.wall_seconds,
        {k: round(v, 4) for k, v in record.alpha_summary().items()},
    )
    return fused_delta, record
