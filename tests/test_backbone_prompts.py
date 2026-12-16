"""T-11 follow-ups (D-032): a fixed system message, no date-dependent prompts, and training
targets that end with the token the chat template closes a turn with."""

from __future__ import annotations

import datetime

import pytest

from amaun.config import BACKBONE_REGISTRY
from amaun.data.preprocess import (IGNORE_INDEX, build_chat_prompt, configure_chat_template, configure_target_end,
                                   target_end_id, tokenize_example)
from amaun.data.splits import Example
from amaun.errors import ConfigError


class _Tokenizer:
    """A chat template in the shape of Ministral 3's: a dated default system prompt unless a
    system message comes first."""

    eos_token_id, unk_token_id = 2, 0
    vocab = {"</s>": 2, "<turn|>": 7}

    def __init__(self) -> None:
        self.seen = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        self.seen = messages
        system = (messages[0]["content"] if messages[0]["role"] == "system"
                  else f"Default prompt. The current date is {datetime.date.today().isoformat()}.")
        return f"[SYS]{system}[/SYS][INST]{messages[-1]['content']}[/INST]"

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(c) % 50) for c in text]

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


def _example(target: str = "yes") -> Example:
    return Example(prompt="Q?", target=target, task_id="t")


def test_a_fixed_system_prompt_is_sent_first_and_replaces_the_dated_default():
    tok = _Tokenizer()
    configure_chat_template(tok, {}, (), system_prompt="You are a helpful assistant.")
    rendered = build_chat_prompt(tok, "Q?")
    assert tok.seen[0] == {"role": "system", "content": "You are a helpful assistant."}
    assert datetime.date.today().isoformat() not in rendered


def test_a_prompt_that_carries_todays_date_from_the_template_is_refused():
    tok = _Tokenizer()
    configure_chat_template(tok, {}, ())
    with pytest.raises(ConfigError, match="today's date"):
        build_chat_prompt(tok, "Q?")


def test_targets_end_with_the_configured_turn_closing_token():
    tok = _Tokenizer()
    assert configure_target_end(tok, "<turn|>", stop_ids=[2, 7]) == 7
    ids, labels = tokenize_example(tok, _example(), max_input_tokens=64, max_target_tokens=8, use_chat_template=False)
    assert ids[-1] == 7 and labels[-1] == 7 and IGNORE_INDEX in labels


def test_without_a_turn_token_targets_end_with_eos_as_before():
    tok = _Tokenizer()
    assert configure_target_end(tok, None, stop_ids=[2]) == 2
    assert target_end_id(tok) == 2
    ids, _ = tokenize_example(tok, _example(), max_input_tokens=64, max_target_tokens=8, use_chat_template=False)
    assert ids[-1] == 2


def test_a_target_ending_generation_would_not_stop_on_is_refused():
    with pytest.raises(ConfigError, match="stop set"):
        configure_target_end(_Tokenizer(), "<turn|>", stop_ids=[2])
    with pytest.raises(ConfigError, match="not a token"):
        configure_target_end(_Tokenizer(), "<end_of_turn>", stop_ids=[2, 7])


def test_registry_entries_carry_the_t11_settings_and_qwen_is_unchanged():
    gemma, ministral, qwen = (BACKBONE_REGISTRY[n] for n in
                              ("gemma-4-e4b-it", "ministral-3-8b-instruct", "qwen2.5-1.5b-instruct"))
    assert gemma.target_end_token == "<turn|>" and gemma.system_prompt is None
    assert ministral.system_prompt == "You are a helpful assistant."
    assert dict(ministral.tokenizer_kwargs) == {"fix_mistral_regex": True}
    assert ministral.target_end_token is None
    for key in ("system_prompt", "target_end_token", "tokenizer_kwargs"):
        assert key not in qwen.hash_view()            # Study 1's config hash is unchanged (FR-B1)
    assert "system_prompt" in ministral.hash_view() and "target_end_token" in gemma.hash_view()
