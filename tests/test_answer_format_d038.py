"""D-038: Study 2's answer-format lines and GSM8K's cap; every other task and Study 1 unchanged."""

from __future__ import annotations

from pathlib import Path

from amaun.config import load_config, resolve
from amaun.data.registry import resolve_task_section

ROOT = Path(__file__).resolve().parents[1]
LABEL = " Answer with only the label, nothing else."
SPAN = " Answer with a short span copied from the context."
LINES = {**{t: LABEL for t in ("sentiment", "sentiment-B", "topic", "yelp", "rotten", "irony", "hate", "dbpedia",
                               "nli", "boolq")},
         "domain": " Answer with only the final number.", "qa": SPAN, "qa-B": SPAN, "adv_qa": SPAN,
         "squad_v2": " Otherwise answer with a short span copied from the context.",
         "dialog": " Reply with only the next line of the conversation."}
UNCHANGED = ("sum", "xsum", "billsum", "instr", "longform", "ner", "fewnerd", "gsm8k")


def _tasks(config: str):
    cfg = resolve(load_config(ROOT / "configs" / "experiments" / config, config_root=ROOT / "configs"),
                  run_mode="actual", device="cpu")
    return cfg.get("datasets.tasks")


def test_study2_label_span_number_and_dialog_tasks_carry_their_answer_format_line():
    study2, study1 = _tasks("study2.yaml"), _tasks("l4_full_study.yaml")
    for task, line in LINES.items():
        first = resolve_task_section(study2, task)["prompt_template"].split("\n", 1)[0]
        assert first.endswith(line), task
        if task in study1:      # the rest of the template is Study 1's, unchanged
            before = resolve_task_section(study1, task)["prompt_template"]
            assert resolve_task_section(study2, task)["prompt_template"] == before.replace(
                before.split("\n", 1)[0], before.split("\n", 1)[0] + line, 1), task


def test_gsm8k_gets_a_512_token_answer_cap_and_other_tasks_keep_their_prompts():
    study2 = _tasks("study2.yaml")
    assert resolve_task_section(study2, "gsm8k")["max_target_tokens"] == 512
    for task in UNCHANGED:
        first = resolve_task_section(study2, task)["prompt_template"].split("\n", 1)[0]
        assert not any(first.endswith(line) for line in set(LINES.values())), task


def test_study1_prompts_are_untouched():
    study1 = _tasks("l4_full_study.yaml")
    for task in ("sentiment", "qa", "domain", "dialog"):
        assert not any(line in resolve_task_section(study1, task)["prompt_template"] for line in set(LINES.values()))
