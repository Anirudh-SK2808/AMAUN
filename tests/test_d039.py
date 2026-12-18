"""D-039: whole-split windows for ordered corpora, SQuAD v2 rows held by qa / qa-B, middle truncation and
label caps for every Study 2 task, the frozen-backbone task embedding, SAPT's joint reflection, the
interval-scale scaling fallback and the train-first charge."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.config import load_config, resolve
from amaun.data.registry import load_curriculum
from amaun.data.splits import Example

ROOT = Path(__file__).resolve().parents[1]
LABEL_TASKS = ("sentiment", "sentiment-B", "topic", "yelp", "rotten", "irony", "hate", "nli", "boolq")


def _cfg(name: str = "study2.yaml"):
    return resolve(load_config(ROOT / "configs" / "experiments" / name, config_root=ROOT / "configs"),
                   run_mode="actual", device="cpu")


def test_every_study2_task_cuts_in_the_middle_and_label_caps_have_slack():
    tasks = {t.task_id: t for t in load_curriculum(_cfg().section("datasets"))}
    assert len(tasks) == 24
    assert {t.prompt_truncation for t in tasks.values()} == {"middle"}
    for task in LABEL_TASKS:
        assert tasks[task].max_target_tokens == 8, task
    assert tasks["dbpedia"].max_target_tokens == 10
    assert tasks["gsm8k"].max_target_tokens == 512


def test_study1_tasks_are_untouched():
    tasks = {t.task_id: t for t in load_curriculum(_cfg("l4_full_study.yaml").section("datasets"))}
    assert tasks["sentiment"].max_target_tokens == 4
    cfg = _cfg("l4_full_study.yaml")
    assert not cfg.get("data.task_shuffle_buffer_size", None) and not cfg.get("data.exclude_rows_of", None)


def test_ordered_corpora_get_a_window_over_their_whole_split():
    from amaun.experiment import _sampling_settings

    data = _cfg().section("data")
    assert data["task_shuffle_buffer_size"] == {"dbpedia": 600000, "squad_v2": 140000}
    assert data["exclude_rows_of"] == {"squad_v2": ["qa", "qa-B"]}
    volumes = {"train_pool": 9000, "test": 300}
    assert _sampling_settings(data, volumes, "dbpedia") == ("shuffled_buffer", 600000)    # 560 000 rows, sorted
    assert _sampling_settings(data, volumes, "topic") == ("shuffled_buffer", 25000)       # global window


def test_prompt_body_matches_rows_rendered_under_another_instruction():
    from amaun.experiment import prompt_body

    body = "\n\nContext:\nThe sky is blue.\n\nQuestion: What colour is the sky?\n\nAnswer:"
    v1 = Example(prompt="Answer the question using only the context. Answer with a short span." + body,
                 target="blue", task_id="qa")
    v2 = Example(prompt="Answer the question using only the context. If ... unanswerable." + body,
                 target="blue", task_id="squad_v2")
    other = Example(prompt=v2.prompt.replace("blue.", "grey."), target="grey", task_id="squad_v2")
    assert v1.content_hash != v2.content_hash          # what the content audit compares
    assert prompt_body(v1) == prompt_body(v2) != prompt_body(other)


def test_exclude_rows_of_removes_held_rows_from_the_pool_only(monkeypatch):
    """prepare_data drops the pool rows whose body another task already holds; TEST is kept."""
    import amaun.experiment as experiment

    body = lambda i: f"\n\nContext:\nc{i}\n\nQuestion: q{i}\n\nAnswer:"      # noqa: E731
    qa_rows = [Example(prompt="QA instruction" + body(i), target=f"a{i}", task_id="qa") for i in range(40)]
    v2_rows = [Example(prompt="V2 instruction" + body(i), target=f"a{i}", task_id="squad_v2") for i in range(20, 80)]
    v2_test = [Example(prompt="V2 instruction" + body(i), target=f"a{i}", task_id="squad_v2") for i in range(25, 30)]

    def fake_load(task, size, *, split, skip, **_):
        rows = {"qa": qa_rows, "squad_v2": v2_rows}[task.task_id]
        test = {"qa": qa_rows[:4], "squad_v2": v2_test}[task.task_id]
        report = SimpleNamespace(rows_consumed=len(rows), as_dict=lambda: {})
        return (rows if split == "train" else test), report

    tasks = [SimpleNamespace(task_id=t, duplicate_of=None, hf_id=t, hf_revision="x", hf_config=None,
                             hf_revision_resolved=None, row_adapter="a", row_adapter_options={},
                             require_pinned=lambda: None) for t in ("qa", "squad_v2")]
    monkeypatch.setattr(experiment, "load_curriculum", lambda section: tasks)
    monkeypatch.setattr(experiment, "resolve_row_adapter", lambda task: None)
    monkeypatch.setattr(experiment, "_load_pool", fake_load)
    data = {"provider": "huggingface", "split_ratios": {"train": 0.8, "validation": 0.1, "support": 0.1},
            "seed": 7, "sampling": "shuffled_buffer", "shuffle_buffer_size": 100,
            "volumes": {t: {"train_pool": 60, "test": 5, "test_split": "test"} for t in ("qa", "squad_v2")},
            "exclude_rows_of": {"squad_v2": ["qa"]}}
    cfg = SimpleNamespace(section=lambda name: data if name == "data" else {}, run_mode=None)
    prepared = experiment.prepare_data(cfg)
    held = {experiment.prompt_body(e) for e in qa_rows}
    v2 = prepared.splits["squad_v2"]
    pool = [e for split in ("train", "validation", "support") for e in v2[split]]
    assert pool and not any(experiment.prompt_body(e) in held for e in pool)
    assert v2.provenance["excluded_rows_held_by_other_tasks"] == 20     # rows 20-39
    assert [e.prompt for e in v2["test"]] == [e.prompt for e in v2_test]


def test_task_embedding_is_the_frozen_backbones_whatever_lora_is_loaded():
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel

    from amaun.manager.task_representation import _backbone_mean_hidden

    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=16, n_head=2, vocab_size=64, n_positions=32))

    class Tok:
        def __call__(self, text, return_tensors, truncation, max_length):
            ids = torch.tensor([[(ord(c) % 60) + 1 for c in text][:max_length]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    examples = [Example(prompt="hello world", target="x", task_id="t"), Example(prompt="abc", target="y", task_id="t")]
    backbone = SimpleNamespace(model=base, tokenizer=Tok(), device="cpu")
    frozen = _backbone_mean_hidden(backbone, examples, pooling="mean", max_tokens=16)

    peft = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True))
    with torch.no_grad():
        for name, param in peft.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 1.0)                    # a trained adapter left on the backbone
    flags = [m._disable_adapters for m in base.modules() if hasattr(m, "_disable_adapters")]
    out = _backbone_mean_hidden(backbone, examples, pooling="mean", max_tokens=16)
    assert out == pytest.approx(frozen, abs=1e-6)
    assert [m._disable_adapters for m in base.modules() if hasattr(m, "_disable_adapters")] == flags
    with torch.no_grad():                               # the adapter is live again afterwards
        ids = Tok()("hello world", return_tensors="pt", truncation=True, max_length=16)
        live = base(**ids, output_hidden_states=True).hidden_states[-1][0].float().mean(0).tolist()
    assert live != pytest.approx(frozen, abs=1e-3)


def test_sapt_reflects_the_current_task_with_the_earlier_ones(monkeypatch):
    import amaun.baselines.continual_lora as cl

    source = inspect.getsource(cl)
    assert "sapt_reflect(study, routed, memory, settings)" in source
    assert "if t != task_id}" not in source

    router = cl.Router(8, 4, seed=1)
    router.add_task(seed=2)
    router.add_task(seed=3)
    pooled = {"old": torch.randn(4, 8), "new": torch.randn(4, 8) + 3.0}
    optimizer = torch.optim.Adam([router.query, *router.keys], lr=0.05)
    for _ in range(200):                                # train the router to route each task to its key
        optimizer.zero_grad()
        loss = -(router.log_weights_for(pooled["old"])[:, 0].mean() + router.log_weights_for(pooled["new"])[:, 1].mean())
        loss.backward()
        optimizer.step()
    memory = {t: {"texts": [t], "weights": router.weights_for(p).detach()} for t, p in pooled.items()}
    names = list(pooled)
    monkeypatch.setattr(cl, "_encode_prompts", lambda study, texts: (torch.tensor([names.index(texts[0])]), None))
    monkeypatch.setattr(cl, "pooled_prompt", lambda embedding, ids, mask: pooled[names[int(ids[0])]])
    routed = SimpleNamespace(router=router, embedding=None)
    settings = {"reflection_steps": 50, "reflection_lr": 0.05}
    own = lambda: float(router.weights_for(pooled["new"])[:, 1].mean())     # noqa: E731
    before = own()
    cl.sapt_reflect(None, routed, memory, settings)
    assert own() == pytest.approx(before, abs=0.05)          # the current task keeps its own key


def test_interval_scale_task_without_reference_gain_is_left_out():
    from amaun.analysis.study2_report import _scaled

    out = _scaled({("longform", 1): -0.30, ("qa", 1): 0.4}, {("longform", 1): -0.19, ("qa", 1): 0.5},
                  {("longform", 1): -0.10})
    assert ("longform", 1) not in out and out[("qa", 1)] == pytest.approx(0.8)


def test_train_first_decisions_pay_for_the_adapter_they_discard():
    from amaun.continual.study_scoring import _temp_trained

    assert _temp_trained("amaun_train_first", {"option": "BACKBONE"})
    assert _temp_trained("amaun", {"option": "CREATE", "step": 3})
    assert not _temp_trained("amaun", {"option": "BACKBONE", "step": 1})
    assert not _temp_trained("amaun_v2", {"option": "REUSE:x", "temp_trained": False})
    assert not _temp_trained("always_merge", {"option": "FUSE:x"})
