"""Gradient checkpointing for any training loop (D-034).

LoRA keeps the gradients and optimiser states small, but backpropagation to the adapters in every
layer stores every layer's activations, as full fine-tuning does: at batch 16 the registered
settings need 73 / 184 / 176 GiB on Qwen2.5-1.5B / Gemma 4 E4B / Ministral 3 8B (D-034).  With
checkpointing each decoder layer's activations are recomputed in the backward pass instead of
stored: 12 / 40 / 28 GiB, and the same gradients (the recompute replays the forward with the saved
RNG state, so dropout masks match).

Non-reentrant (transformers' default since 4.35, made explicit here): a wrapped module may read
tensors that are not inputs of the layer -- SAPT's router weights -- and they still get gradients.
``train_adapter`` keeps its own toggle (Study 1's path, unchanged); the continual-LoRA baselines
and fusion + KD use this one.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def checkpointing(model: Any, enabled: bool) -> Iterator[None]:
    """Enable gradient checkpointing on ``model`` (a transformers model) for the ``with`` block."""
    if not enabled or not hasattr(model, "gradient_checkpointing_enable"):
        yield
        return
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()
