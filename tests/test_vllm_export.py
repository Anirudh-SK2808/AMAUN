"""C6 (D-031, D-032): the PEFT export the vLLM path loads computes exactly the adapter it came from;
the validation's pass rule; and which path scores each measurement."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.lora import LoRASpec, ensure_lora, iter_lora_modules, load_delta_into, zero_delta_
from amaun.config import load_config, resolve
from amaun.data.splits import SplitName
from amaun.evaluation.evaluator import EvaluationResult
from amaun.evaluation.vllm_backend import (SERVER_URL_ENV, NoiseRule, VLLMClient, VLLMConfig, discordant, export_peft,
                                           noise_referenced_failures, scoring_server_config, serves_backbone,
                                           sign_test_p)
from amaun.models.backbone import _load
from amaun.models.generation import eos_kwarg, stop_token_ids

ROOT = Path(__file__).resolve().parents[1]


def _cfg(name: str):
    raw = load_config(ROOT / "configs" / "experiments" / "main_bootstrap.yaml", config_root=ROOT / "configs")
    raw["model"] = {**raw.get("model", {}), "backbone": name}
    return resolve(raw, run_mode="dummy", experiment_id=f"pytest-export-{name}")


@pytest.mark.parametrize("name", ["dummy-qwen2", "dummy-mistral3", "dummy-gemma4"])
@torch.no_grad()
def test_peft_export_reproduces_the_installed_delta(name, tmp_path):
    from peft import PeftModel

    cfg = _cfg(name)
    spec = LoRASpec.from_config(cfg.section("lora"))
    ours = _load(cfg)
    model = ensure_lora(ours.model, spec)
    generator = torch.Generator().manual_seed(5)
    delta = AdapterDelta(layers={key: LayerDelta(A=0.1 * torch.randn(m.lora_A["default"].weight.shape, generator=generator),
                                                 B=0.1 * torch.randn(m.lora_B["default"].weight.shape, generator=generator),
                                                 scaling=2.0)
                                 for key, m in iter_lora_modules(model)}, adapter_id="export-test")
    ids = torch.tensor([[5, 17, 42, 9, 3, 77, 120, 64]])
    model.eval()
    load_delta_into(model, delta)
    expected = model(input_ids=ids).logits
    zero_delta_(model)

    path = export_peft(delta, tmp_path / "adapter", target_modules=spec.target_modules, base_model="dummy")
    fresh = _load(cfg).model                       # the same deterministic tiny model, no LoRA
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = PeftModel.from_pretrained(fresh, str(path))
    assert not [w for w in caught if "missing adapter keys" in str(w.message)]
    # Exactly the exported modules are adapted: no vision or audio tower module (code review #4).
    adapted = {n.removeprefix("base_model.model.") for n, m in loaded.named_modules() if hasattr(m, "lora_A")
               and "default" in getattr(m, "lora_A", {})}
    assert adapted == set(delta.layers)
    loaded.eval()
    got = loaded(input_ids=ids).logits
    assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4)


def test_export_refuses_mixed_ranks(tmp_path):
    delta = AdapterDelta(layers={"a": LayerDelta(A=torch.zeros(2, 4), B=torch.zeros(3, 2), scaling=1.0),
                                 "b": LayerDelta(A=torch.zeros(4, 4), B=torch.zeros(3, 4), scaling=1.0)},
                         adapter_id="mixed")
    with pytest.raises(Exception, match="rank"):
        export_peft(delta, tmp_path / "x", target_modules=["q_proj"], base_model="dummy")


def _stub(tokenizer_eos, generation_eos):
    return (SimpleNamespace(eos_token_id=tokenizer_eos),
            SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=generation_eos)))


def test_stop_set_is_the_tokenizer_eos_then_the_checkpoints_eos_ids():
    # D-032: Gemma 4 E4B's tokenizer EOS is 1 but its generation_config ends turns on [1, 106, 50];
    # Qwen2.5 lists [151645, 151643] with tokenizer EOS 151645; Ministral 3 has the one id 2.
    assert stop_token_ids(*_stub(1, [1, 106, 50])) == [1, 106, 50]
    assert stop_token_ids(*_stub(151645, [151645, 151643])) == [151645, 151643]
    assert stop_token_ids(*_stub(2, 2)) == [2] and eos_kwarg(*_stub(2, 2)) == 2       # one id stays an int
    assert eos_kwarg(*_stub(1, [1, 106, 50])) == [1, 106, 50]
    assert stop_token_ids(SimpleNamespace(eos_token_id=7), None) == [7]               # no generation_config
    loaded = _load(_cfg("dummy-qwen2"))
    assert stop_token_ids(loaded.tokenizer, loaded.model) == [2]                      # dummy: unchanged


def test_vllm_request_sets_every_sampling_field_the_hf_path_sets(tmp_path):
    client = VLLMClient(VLLMConfig(base_url="http://x", served_model="base", adapter_dir=str(tmp_path)),
                        target_modules=["q_proj"], base_model="m")
    sent = []

    def post(path, payload):
        sent.append((path, payload))
        return {"choices": [{"index": i, "text": " ok "} for i in range(len(payload["prompt"]))]}

    client._post = post
    assert client.generate([[1, 2], [3]], model="base", max_tokens=5, stop_token_ids=[1, 106, None],
                           repetition_penalty=1.0) == ["ok", "ok"]
    path, payload = sent[0]
    assert path == "/v1/completions" and payload["stop_token_ids"] == [1, 106]
    assert payload["temperature"] == 0.0 and payload["repetition_penalty"] == 1.0
    assert payload["top_p"] == 1.0 and payload["top_k"] == -1 and payload["min_p"] == 0.0


def test_client_sends_the_server_an_absolute_adapter_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = VLLMClient(VLLMConfig(base_url="http://x", served_model="base", adapter_dir="results/vllm_adapters"),
                        target_modules=["q_proj"], base_model="m")
    sent = []
    client._post = lambda path, payload: sent.append((path, payload))
    delta = AdapterDelta(layers={"model.layers.0.self_attn.q_proj": LayerDelta(A=torch.ones(2, 4), B=torch.ones(3, 2),
                                                                             scaling=1.0)}, adapter_id="d")
    name = client.adapter_name(delta)
    path, payload = sent[0]
    assert path == "/v1/load_lora_adapter" and payload["lora_name"] == name
    assert Path(payload["lora_path"]).is_absolute() and Path(payload["lora_path"]).is_dir()


def test_an_evicted_adapters_export_is_deleted(tmp_path):
    client = VLLMClient(VLLMConfig(base_url="http://x", served_model="base", adapter_dir=str(tmp_path), max_loaded=1),
                        target_modules=["q_proj"], base_model="m")
    sent = []
    client._post = lambda path, payload: sent.append((path, payload))
    key = "model.layers.0.self_attn.q_proj"
    first, second = (AdapterDelta(layers={key: LayerDelta(A=v * torch.ones(2, 4), B=torch.ones(3, 2), scaling=1.0)},
                                  adapter_id=f"d{v}") for v in (1.0, 2.0))
    first_dir = Path(client.loaded.get(client.adapter_name(first)) or "")
    assert first_dir.is_dir()
    client.adapter_name(second)
    assert ("/v1/unload_lora_adapter", {"lora_name": first_dir.name}) in sent
    assert not first_dir.exists() and len(list(tmp_path.iterdir())) == 1


def test_the_launchers_server_address_replaces_the_configs_and_the_backbone_is_checked(monkeypatch):
    section = {"base_url": "http://127.0.0.1:8100", "served_model": "base", "adapter_dir": "a"}
    monkeypatch.delenv(SERVER_URL_ENV, raising=False)
    assert scoring_server_config(section).base_url == "http://127.0.0.1:8100"
    monkeypatch.setenv(SERVER_URL_ENV, "http://127.0.0.1:8113/")
    assert scoring_server_config(section).base_url == "http://127.0.0.1:8113"
    gemma = "/root/AMAUN/data/models/models--google--gemma-4-E4B-it/snapshots/4ecc2ba6"
    assert serves_backbone(gemma, model_id="google/gemma-4-E4B-it", revision="4ecc2ba6")
    assert not serves_backbone(gemma, model_id="Qwen/Qwen2.5-1.5B-Instruct", revision="4ecc2ba6")
    assert not serves_backbone(gemma, model_id="google/gemma-4-E4B-it", revision="0000000")
    assert serves_backbone("google/gemma-4-E4B-it", model_id="google/gemma-4-E4B-it", revision="4ecc2ba6")
    assert not serves_backbone(None, model_id="google/gemma-4-E4B-it", revision="4ecc2ba6")


# --------------------------------------------------------------------------------------
# D-032: the noise-referenced pass rule
# --------------------------------------------------------------------------------------


def _result(scores: list[float], metric: str = "exact_match") -> EvaluationResult:
    return EvaluationResult(task_id="t", adapter_id=None, metrics={metric: sum(scores) / len(scores)},
                            primary_score=sum(scores) / len(scores), primary_score_name=metric,
                            n_examples=len(scores), mean_token_loss=None, wall_seconds=1.0,
                            per_example=[{"prediction": str(v), "scores": {metric: v}} for v in scores])


def test_sign_test_matches_the_exact_binomial():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(0, 6) == pytest.approx(2 / 64)
    assert sign_test_p(4, 14) == pytest.approx(0.1796, abs=1e-4)      # Qwen gsm8k, vLLM vs HF b8
    assert sign_test_p(10, 14) == sign_test_p(4, 14)


def test_discordant_counts_one_sided_flips_of_a_binary_metric_only():
    hf, vllm = _result([1, 1, 0, 0, 1]), _result([1, 0, 1, 0, 0])
    assert discordant(hf, vllm) == {"first_only": 2, "second_only": 1, "sign_test_p": 1.0}
    assert discordant(_result([0.5, 1.0], "token_f1"), _result([0.4, 1.0], "token_f1")) is None


def test_the_measured_qwen_rows_pass_and_departures_beyond_the_noise_floor_fail():
    rule = NoiseRule()
    floor = {"identical_predictions": 0.413, "abs_score_diff": 0.0233}           # gsm8k HF b8 vs b1
    row = {"identical_predictions": 0.417, "abs_score_diff": 0.020,
           "discordant": {"first_only": 10, "second_only": 4, "sign_test_p": sign_test_p(4, 14)}}
    assert noise_referenced_failures(row, floor, rule) == []
    assert noise_referenced_failures({**row, "abs_score_diff": 0.04}, floor, rule)       # n = 100's 0.04
    one_sided = {**row, "discordant": {"first_only": 12, "second_only": 2, "sign_test_p": sign_test_p(2, 14)}}
    assert "sign test" in noise_referenced_failures(one_sided, floor, rule)[0]
    # A 0.01 difference (one example in 100) against a floor of 0 passes despite float error.
    exact = {"identical_predictions": 0.99, "abs_score_diff": 0.010000000000000009, "discordant": None}
    assert noise_referenced_failures(exact, {"identical_predictions": 1.0, "abs_score_diff": 0.0}, rule) == []


def test_identical_text_is_reported_not_judged():
    """D-032 amended 2026-12-18: Gemma 4's sum backbone row (31 % identical against HF b1's 52 %,
    scores 0.0002 apart) and Ministral's gsm8k r16 row (6/300 on a 3/300 + 0.01 limit) pass."""
    rule = NoiseRule()
    gemma_sum = {"identical_predictions": 0.31, "abs_score_diff": 0.0002, "discordant": None}
    assert noise_referenced_failures(gemma_sum, {"identical_predictions": 0.52, "abs_score_diff": 0.0032},
                                     rule) == []
    ministral_gsm8k = {"identical_predictions": 0.54, "abs_score_diff": abs(0.46 - 0.48),
                       "discordant": {"first_only": 12, "second_only": 6, "sign_test_p": sign_test_p(6, 18)}}
    assert noise_referenced_failures(ministral_gsm8k, {"identical_predictions": 0.633, "abs_score_diff": 3 / 300},
                                     rule) == []
    assert noise_referenced_failures({**ministral_gsm8k, "abs_score_diff": 7 / 300},
                                     {"identical_predictions": 0.633, "abs_score_diff": 3 / 300}, rule)
    with pytest.raises(ValueError, match="identical_margin"):
        NoiseRule.from_config({"identical_margin": 0.05})


def test_noise_rule_reads_the_registered_config():
    cfg = load_config(ROOT / "configs" / "experiments" / "study2.yaml", config_root=ROOT / "configs")
    section = cfg["evaluation"]["vllm"]["validation"]
    assert NoiseRule.from_config(section) == NoiseRule(1, 0.01, 0.05)
    assert section["n_for"] == {"gsm8k": 300}
    assert cfg["evaluation"]["stream_test_backend"] == "hf"
    assert cfg["evaluation"]["stream_test_batch_size"] == 32
    # vLLM adopted for the registered runs (all three backbones pass); dummy backbones have no server
    assert resolve(cfg, run_mode="actual", device="cpu").get("evaluation.backend") == "vllm"
    assert resolve(cfg, run_mode="dummy", device="cpu").get("evaluation.backend") == "hf"


# --------------------------------------------------------------------------------------
# D-032: which path scores a measurement, and the cache never crosses paths
# --------------------------------------------------------------------------------------


class _MeasureStub:
    from amaun.continual.full_study import FullStudy as _F

    _engine = _F._engine
    _engine_key = _F._engine_key
    _measure = _F._measure

    def __init__(self, vllm: object | None, stream_batch: int = 32) -> None:
        self.vllm, self.calls, self.store = vllm, [], {}
        self.final_evaluator = SimpleNamespace(generation=SimpleNamespace(batch_size=8))
        self.stream_evaluator = SimpleNamespace(generation=SimpleNamespace(batch_size=stream_batch))
        self.ckpt = SimpleNamespace(cache=lambda name: self.store, save=lambda elapsed: None,
                                    save_soon=lambda elapsed: None)
        self.tasks = {"t": SimpleNamespace(primary_score="exact_match")}
        self.splits = {"t": None}
        self.monitor = SimpleNamespace(record=lambda label: None)
        self.tracker = SimpleNamespace(log_metric=lambda **kw: None)

    def _delta_key(self, delta):
        return "backbone"

    def _elapsed(self):
        return 0.0

    def _write_predictions(self, label, rows):
        return None

    def _evaluate(self, delta, task, guard, *, split, n, engine=None):
        self.calls.append(self._engine(engine))
        return _result([1.0, 0.0])


def test_stream_scores_stay_on_hf_and_never_reuse_a_vllm_score(monkeypatch):
    import amaun.continual.full_study as full_study

    monkeypatch.setattr(full_study, "evaluator_guard", lambda splits: None)
    study = _MeasureStub(vllm=object())
    p5 = study._measure(None, "t", split=SplitName.TEST, n=2, label="option")
    p6 = study._measure(None, "t", split=SplitName.TEST, n=2, label="stream", engine="hf")
    assert (p5["engine"], p6["engine"]) == ("vllm", "hf") and study.calls == ["vllm", "hf"]
    study._measure(None, "t", split=SplitName.TEST, n=2, label="stream again", engine="hf")
    study._measure(None, "t", split=SplitName.TEST, n=2, label="option again")
    assert study.calls == ["vllm", "hf"]                          # each path's score is cached on its own
    with pytest.raises(ValueError):
        study._measure(None, "t", split=SplitName.TEST, n=2, label="x", engine="trt")


def test_without_vllm_every_request_is_hf_under_study_1s_cache_key(monkeypatch):
    import amaun.continual.full_study as full_study

    monkeypatch.setattr(full_study, "evaluator_guard", lambda splits: None)
    study = _MeasureStub(vllm=None)
    study._measure(None, "t", split=SplitName.TEST, n=2, label="option")
    study._measure(None, "t", split=SplitName.TEST, n=2, label="stream", engine="hf")
    assert study.calls == ["hf"] and list(study.store) == ["backbone|t|test|2"]


def test_stream_scores_use_the_stream_batch_with_their_own_cache_key(monkeypatch):
    import amaun.continual.full_study as full_study

    monkeypatch.setattr(full_study, "evaluator_guard", lambda splits: None)
    for vllm in (None, object()):                 # with or without the vLLM backend
        study = _MeasureStub(vllm=vllm)
        study._measure(None, "t", split=SplitName.TEST, n=2, label="option")
        record = study._measure(None, "t", split=SplitName.TEST, n=2, label="stream", engine="hf_stream")
        assert record["engine"] == "hf_stream" and study.calls[-1] == "hf_stream"
        assert "backbone|t|test|2|hf_b32" in study.store       # never a batch-8 or vLLM score
    same = _MeasureStub(vllm=None, stream_batch=8)                 # stream batch = registered batch
    same._measure(None, "t", split=SplitName.TEST, n=2, label="stream", engine="hf_stream")
    assert list(same.store) == ["backbone|t|test|2"]
