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


def _input_embeddings(model: Any) -> list[Any]:
    """Every distinct input-embedding module of ``model`` and its sub-models (a multimodal wrapper
    and its language model), where transformers' ``enable_input_require_grads`` puts its hooks."""
    found: dict[int, Any] = {}
    for module in model.modules() if hasattr(model, "modules") else []:
        getter = getattr(module, "get_input_embeddings", None)
        if not callable(getter):
            continue
        try:
            embedding = getter()
        except (NotImplementedError, AttributeError):
            continue
        if embedding is not None and hasattr(embedding, "_forward_hooks"):
            found[id(embedding)] = embedding
    return list(found.values())


def embedding_hook_ids(model: Any) -> dict[int, set[int]]:
    """The forward hooks on ``model``'s input embeddings now, to restore with :func:`remove_new_embedding_hooks`."""
    return {id(m): set(m._forward_hooks) for m in _input_embeddings(model)}


def remove_new_embedding_hooks(model: Any, before: dict[int, set[int]]) -> int:
    """Remove the input-embedding forward hooks added since ``before``; returns how many.

    transformers' ``gradient_checkpointing_enable`` and ``enable_input_require_grads`` each register
    a hook that marks the embedding output as requiring grad, and ``gradient_checkpointing_disable``
    removes neither: every checkpointed loop left one behind, and every later forward pass ran them
    all (code review #12).  The hooks only set ``requires_grad``, so removing them after the loop
    changes no value."""
    removed = 0
    for module in _input_embeddings(model):
        known = before.get(id(module), set())
        for key in [k for k in module._forward_hooks if k not in known]:
            module._forward_hooks.pop(key, None)
            getattr(module, "_forward_hooks_with_kwargs", {}).pop(key, None)
            getattr(module, "_forward_hooks_always_called", {}).pop(key, None)
            removed += 1
    return removed


@contextmanager
def checkpointing(model: Any, enabled: bool) -> Iterator[None]:
    """Enable gradient checkpointing on ``model`` (a transformers model) for the ``with`` block; the
    input-gradient hooks it adds are removed on exit."""
    if not enabled or not hasattr(model, "gradient_checkpointing_enable"):
        yield
        return
    before = embedding_hook_ids(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()
        remove_new_embedding_hooks(model, before)
