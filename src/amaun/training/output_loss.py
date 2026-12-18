"""The output layer and the task loss in chunks of answer positions (D-034).

Gradient checkpointing recomputes the decoder layers, but the output layer (the projection onto the
vocabulary) and the cross-entropy come after the last layer, outside every checkpoint.  At batch 16
they keep several ``[positions x vocabulary]`` tensors alive at once -- on Gemma 4 (262 144 words)
23.6 GiB of a 51 GiB step on the longform task's 512-token answers (test VM, 2026-12-18).

Here the model runs as usual, but its output layer is handed only one position, and the final
hidden state it would have projected is kept instead.  The output layer, the model's own logit
post-processing (Gemma's soft-capping) and the cross-entropy then run on ``chunk`` answer positions
at a time, each chunk recomputed in the backward pass, so only one chunk's logits exist at once.
Prompt positions carry no loss and get no logits.

The loss is the same mean over the same positions as
:func:`amaun.data.preprocess.masked_cross_entropy`, up to floating-point summation order (a sum of
per-chunk sums divided by the count, instead of one mean); the gradients follow.  ``chunk=None``
is the registered path unchanged: the model's full logits and ``masked_cross_entropy``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
from torch.utils.checkpoint import checkpoint

from amaun.data.preprocess import IGNORE_INDEX, masked_cross_entropy
from amaun.errors import PreconditionError

# Logit post-processing this module does not reproduce: a model whose text config sets one of
# these is refused rather than trained on different logits.
_UNSUPPORTED_POSTPROCESSING = ("logit_scale", "logits_scaling", "output_multiplier_scale")


def logit_softcap(model: Any) -> float | None:
    """The model's final-logit soft-capping (Gemma), or None.  Refuses post-processing it does not
    reproduce, so the chunked logits are always the model's own."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    for name in _UNSUPPORTED_POSTPROCESSING:
        if getattr(config, name, None) not in (None, 1, 1.0):
            raise PreconditionError(
                f"training.output_loss_chunk: {type(model).__name__} scales its logits ({name}); the "
                "chunked output loss reproduces only soft-capping. Set training.output_loss_chunk: null.")
    cap = getattr(config, "final_logit_softcapping", None)
    return float(cap) if cap else None


@contextmanager
def final_hidden(model: Any) -> Iterator[dict[str, torch.Tensor]]:
    """Within the block, a forward pass hands the output layer one position only and stores the
    full final hidden state it was given under ``"hidden"``."""
    head = model.get_output_embeddings()
    if head is None:
        raise PreconditionError(f"{type(model).__name__} has no output layer to chunk")
    store: dict[str, torch.Tensor] = {}

    def keep_one_position(_module: Any, args: tuple) -> tuple:
        hidden = args[0]
        store["hidden"] = hidden
        return (hidden[:, -1:, :], *args[1:])

    handle = head.register_forward_pre_hook(keep_one_position)
    try:
        yield store
    finally:
        handle.remove()


def _chunk_loss_sum(head: Any, softcap: float | None, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = head(hidden)
    if softcap is not None:   # the same three operations, in the same dtype, as the model's forward
        logits = logits / softcap
        logits = torch.tanh(logits)
        logits = logits * softcap
    return torch.nn.functional.cross_entropy(logits.float(), targets, reduction="sum")


def chunked_cross_entropy(hidden: torch.Tensor, labels: torch.Tensor, head: Any, *, chunk: int,
                          softcap: float | None = None) -> torch.Tensor:
    """Next-token cross-entropy over the non-ignored positions, from the final hidden state.

    ``hidden[:, :-1]`` predicts ``labels[:, 1:]``, as in ``masked_cross_entropy``; only those
    positions are projected, ``chunk`` at a time, each chunk recomputed in the backward pass."""
    if chunk <= 0:
        raise ValueError("chunk must be a positive number of positions")
    shift_labels = labels[:, 1:]
    keep = shift_labels != IGNORE_INDEX
    selected = hidden[:, :-1, :][keep]
    targets = shift_labels[keep]
    count = targets.numel()
    if count == 0:
        # As masked_cross_entropy: NaN over no position, but on the graph (an empty selection's sum
        # divided by zero), so backward() runs and sends zero gradients instead of raising (review 4).
        return selected.float().sum() / 0.0
    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    # Without a backward pass (validation and evaluation losses) there is nothing to recompute: the
    # same function on the same chunks, without checkpoint's bookkeeping (speed review, 2026-12-18).
    grad = torch.is_grad_enabled()
    for start in range(0, count, chunk):
        part = (selected[start:start + chunk], targets[start:start + chunk])
        total = total + (checkpoint(_chunk_loss_sum, head, softcap, *part, use_reentrant=False) if grad
                         else _chunk_loss_sum(head, softcap, *part))
    return total / count


def lm_loss(model: Any, batch: Any, *, chunk: int | None, call: Callable[..., Any] | None = None) -> torch.Tensor:
    """The task loss of ``batch``: masked next-token cross-entropy over the answer positions.

    ``model`` is the Hugging Face model that owns the output layer; ``call`` runs the forward pass
    (default ``model``; a PEFT wrapper or SAPT's routed model).  ``chunk=None``: the model's full
    logits and ``masked_cross_entropy``, the registered path.  Otherwise the chunked output loss."""
    call = model if call is None else call
    if not chunk:
        logits = call(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
        return masked_cross_entropy(logits, batch.labels)
    softcap = logit_softcap(model)
    with final_hidden(model) as captured:
        call(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    if "hidden" not in captured:
        raise PreconditionError(f"{type(model).__name__}'s forward pass did not run its output layer")
    return chunked_cross_entropy(captured["hidden"], batch.labels, model.get_output_embeddings(),
                                 chunk=int(chunk), softcap=softcap)
