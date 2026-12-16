"""Shared decoding configuration -- identical across every arm (invariant I12.2).

If AMAUN sampled and a baseline used greedy decoding, part of any measured difference would
be decoding, not method.  Every arm therefore builds its decoding parameters from this one
place, and the resolved parameters are logged with the results.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping


@dataclass(frozen=True)
class GenerationConfig:
    do_sample: bool
    num_beams: int
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    #: Prompts generated together (left-padded).  1 = one example at a time, as in run 1; >1 is
    #: the l4_full_study's batched evaluation (D-026), which can shift long outputs by rounding.
    batch_size: int = 1

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "GenerationConfig":
        required = ("do_sample", "num_beams", "max_new_tokens", "temperature", "top_p", "repetition_penalty")
        missing = [key for key in required if key not in section]
        if missing:
            raise ValueError(f"generation config missing keys: {missing}")
        return cls(
            do_sample=bool(section["do_sample"]),
            num_beams=int(section["num_beams"]),
            max_new_tokens=int(section["max_new_tokens"]),
            temperature=float(section["temperature"]),
            top_p=float(section["top_p"]),
            repetition_penalty=float(section["repetition_penalty"]),
            batch_size=int(section.get("batch_size", 1)),
        )

    def to_kwargs(self, *, pad_token_id: int | None, eos_token_id: int | list[int] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
        }
        if self.do_sample:
            # Passing temperature/top_p with do_sample=False triggers warnings and has no
            # effect; omitting them keeps the greedy path unambiguous.
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = self.top_p
        if pad_token_id is not None:
            kwargs["pad_token_id"] = pad_token_id
        if eos_token_id is not None:
            kwargs["eos_token_id"] = eos_token_id
        return kwargs

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def stop_token_ids(tokenizer: Any, model: Any | None = None) -> list[int]:
    """Token ids that end a generation, on every scoring path (D-032).

    The tokenizer's EOS first, then each EOS id the checkpoint's ``generation_config`` lists.
    Instruct checkpoints can end a turn with a token that is not the tokenizer's EOS (Gemma 4 E4B:
    tokenizer EOS 1, generation_config ``[1, 106, 50]``); stopping on the tokenizer's alone would let
    the untrained backbone run past its answer to the token cap.  Training targets end with the
    token the chat template closes a turn with (``preprocess.target_end_id``: Gemma 4's <turn|>,
    else the tokenizer's EOS), which the loader checks is in this set.
    """
    ids: list[int] = []
    sources = (getattr(tokenizer, "eos_token_id", None),
               getattr(getattr(model, "generation_config", None), "eos_token_id", None))
    for value in sources:
        for token in value if isinstance(value, (list, tuple)) else [value]:
            if token is not None and int(token) not in ids:
                ids.append(int(token))
    return ids


def eos_kwarg(tokenizer: Any, model: Any | None = None) -> int | list[int] | None:
    """``stop_token_ids`` as ``generate``'s ``eos_token_id``: an int when there is one id (as before)."""
    ids = stop_token_ids(tokenizer, model)
    return None if not ids else ids[0] if len(ids) == 1 else ids
