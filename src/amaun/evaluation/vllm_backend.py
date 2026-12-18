"""C6 (D-031): generation through a vLLM server with runtime LoRA loading.

Study 2 spends most of its GPU time generating answers to score options.  This backend sends the
*same prompt token ids* the Hugging Face evaluator builds (:func:`encode_prompt`, the task's
truncation policy, chat template with thinking off) to a vLLM OpenAI-compatible server, with the
adapter being scored loaded at runtime from a PEFT export of its :class:`AdapterDelta`; scoring then
runs the same metric code.  Greedy decoding, the task's ``max_target_tokens``, and the same strip of
the decoded text.  The teacher-forced loss is not computed on this path (``mean_token_loss=None``).

It is used only after ``scripts/validate_vllm_scoring.py`` shows that, on a VALIDATION sample, it is
no further from the Hugging Face path than that path is from itself at another batch size
(:func:`noise_referenced_failures`, D-032), and then for every policy alike -- except the sequential
stream's TEST scores, which stay on the Hugging Face path (``evaluation.stream_test_backend``): SAPT,
compared there, mixes adapters per input and has no vLLM path.

The server runs in its own environment (``.venv-vllm``; ``scripts/vllm_server.sh``) so the study's
pinned environment is untouched.  This module needs only the standard library to talk to it.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import time
import uuid
import urllib.error
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from amaun.adapters.delta import AdapterDelta
from amaun.data.preprocess import encode_prompt
from amaun.data.registry import TaskSpec
from amaun.data.splits import SplitAccessGuard, SplitName
from amaun.errors import EvaluationError
from amaun.evaluation.evaluator import EvaluationResult
from amaun.evaluation.task_metrics import compute_with_examples
from amaun.models.generation import stop_token_ids
from amaun.utils.logging import get_logger

log = get_logger("evaluation.vllm")


def export_peft(delta: AdapterDelta, directory: Path, *, target_modules: Sequence[str], base_model: str) -> Path:
    """Write ``delta`` as a standard PEFT LoRA adapter (``lora_alpha = r``, so PEFT's scaling is 1 and
    the delta's own scaling is folded into B).  Keys follow PEFT: ``base_model.model.<module>.lora_A.weight``.

    ``target_modules`` in the config lists the exact module paths the delta adapts, so a multimodal
    backbone's vision or audio tower (whose projections share the short names) gets no LoRA layer
    when PEFT reloads the adapter (code review #4).  vLLM reads the modules from the weight file.
    ``target_modules`` (the LoRA spec's short names) checks that every exported module is one of them."""
    from safetensors.torch import save_file

    ranks = {layer.rank for layer in delta.layers.values()}
    if len(ranks) != 1:
        raise EvaluationError(f"vLLM needs one LoRA rank per adapter; {delta.adapter_id} has ranks {sorted(ranks)}")
    names = set(target_modules)
    stray = sorted(key for key in delta.layers if key.rsplit(".", 1)[-1] not in names)
    if stray:
        raise EvaluationError(f"{delta.adapter_id} adapts modules outside the LoRA spec's targets: {stray[:3]}")
    rank = ranks.pop()
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for key, layer in delta.items():
        tensors[f"base_model.model.{key}.lora_A.weight"] = layer.A.detach().to(torch.float32).contiguous().cpu()
        tensors[f"base_model.model.{key}.lora_B.weight"] = (layer.scaling * layer.B.detach().to(torch.float32)).contiguous().cpu()
    save_file(tensors, str(directory / "adapter_model.safetensors"))
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank, "lora_dropout": 0.0,
              "bias": "none", "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
              "target_modules": sorted(delta.layers), "base_model_name_or_path": base_model,
              "inference_mode": True}
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return directory


@dataclass
class VLLMConfig:
    base_url: str
    served_model: str
    adapter_dir: str
    max_loaded: int = 8
    timeout_seconds: float = 600.0
    request_batch: int = 256

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "VLLMConfig":
        return cls(base_url=str(section["base_url"]).rstrip("/"), served_model=str(section["served_model"]),
                   adapter_dir=str(section["adapter_dir"]), max_loaded=int(section.get("max_loaded", 8)),
                   timeout_seconds=float(section.get("timeout_seconds", 600.0)),
                   request_batch=int(section.get("request_batch", 256)))


#: Set by ``scripts/launch_study2.py`` to the server it started for the run (one per GPU slot, the
#: run's backbone).  Not part of the config, so the config hash -- and ``--resume`` -- do not depend
#: on which port a run was given.
SERVER_URL_ENV = "AMAUN_VLLM_URL"


def scoring_server_config(section: Mapping[str, Any]) -> VLLMConfig:
    """``evaluation.vllm`` with the launcher's server address (``AMAUN_VLLM_URL``) if it set one."""
    config = VLLMConfig.from_config(section)
    url = os.environ.get(SERVER_URL_ENV, "").strip()
    return replace(config, base_url=url.rstrip("/")) if url else config


def serves_backbone(root: str | None, *, model_id: str, revision: str | None) -> bool:
    """Whether a server's model ``root`` (``/v1/models``) is this backbone: its pinned snapshot
    directory (``.../snapshots/<revision>``, as the launcher starts it), or the bare model id."""
    if not root:
        return False
    root = root.rstrip("/")
    if revision and Path(root).name == revision:
        return f"models--{model_id.replace('/', '--')}" in root
    return root == model_id


class VLLMClient:
    """Talks to ``vllm serve --enable-lora`` with ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``."""

    def __init__(self, config: VLLMConfig, *, target_modules: Sequence[str], base_model: str) -> None:
        self.config = config
        self.target_modules = list(target_modules)
        self.base_model = base_model
        #: name -> export path (None: loaded by an earlier client), least recently used first.
        self.loaded: OrderedDict[str, str | None] = OrderedDict()
        #: This client's own export directory under ``adapter_dir`` (review 1.3): concurrent jobs share
        #: ``adapter_dir``, and the same adapter content (the zero delta of every timing probe, say)
        #: has the same name in each, so one job's export or LRU clean-up must never touch another's.
        self.export_root = Path(config.adapter_dir).resolve() / f"client-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        atexit.register(shutil.rmtree, self.export_root, True)
        self._synced = False

    def _post(self, path: str, payload: Mapping[str, Any]) -> Any:
        request = urllib.request.Request(self.config.base_url + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = response.read().decode()
        except urllib.error.HTTPError as exc:
            raise EvaluationError(f"vLLM {path} failed: HTTP {exc.code}: {exc.read().decode()[:500]}") from exc
        return json.loads(body) if body.strip().startswith(("{", "[")) else body

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.config.base_url + "/health", timeout=10) as response:
                return response.status == 200
        except Exception:
            return False

    def served_root(self) -> str | None:
        """The model path or id the server serves as ``served_model`` (None if it serves none)."""
        with urllib.request.urlopen(self.config.base_url + "/v1/models", timeout=10) as response:
            models = json.loads(response.read().decode()).get("data") or []
        return next((m.get("root") for m in models if m.get("id") == self.config.served_model), None)

    def sync_loaded(self) -> list[str]:
        """Adopt the LoRA adapters the server already holds (a server reused across runs, review 1.3),
        so the LRU count matches the server's ``--max-loras`` slots and an adapter already loaded under
        its content name is reused, not loaded twice.  Their files belong to whoever exported them."""
        try:
            with urllib.request.urlopen(self.config.base_url + "/v1/models", timeout=10) as response:
                models = json.loads(response.read().decode()).get("data") or []
        except Exception:
            return []
        adopted = [m["id"] for m in models
                   if m.get("id") and m["id"] != self.config.served_model and m.get("parent") == self.config.served_model]
        for name in adopted:
            self.loaded.setdefault(name, None)
        self._synced = True
        return adopted

    def adapter_name(self, delta: AdapterDelta | None) -> str:
        """The served name for ``delta`` (None = the backbone), loading it if needed (LRU)."""
        if delta is None:
            return self.config.served_model
        if not self._synced:
            self.sync_loaded()
            self._synced = True
        name = "a" + delta.content_hash()[:20]
        if name in self.loaded:
            self.loaded.move_to_end(name)
            return name
        while len(self.loaded) >= self.config.max_loaded:
            old, old_path = self.loaded.popitem(last=False)
            self._post("/v1/unload_lora_adapter", {"lora_name": old})
            # The server read the files when it loaded them; a run scores hundreds of adapters
            # (130-270 MB each on the 8B backbones), so the export goes with its last use.
            if old_path is not None:
                shutil.rmtree(old_path, ignore_errors=True)
        # Absolute: the server resolves ``lora_path`` against its own working directory, not ours.
        path = export_peft(delta, self.export_root / name, target_modules=self.target_modules,
                           base_model=self.base_model)
        self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(path)})
        self.loaded[name] = str(path)
        return name

    def generate(self, prompts: Sequence[Sequence[int]], *, model: str, max_tokens: int,
                 stop_token_ids: Sequence[int], repetition_penalty: float = 1.0) -> list[str]:
        """Greedy completions for token-id prompts, in order.  Every sampling field the HF path sets is
        sent explicitly (the server also runs with ``--generation-config vllm``), so no checkpoint
        default -- Qwen2.5's ``repetition_penalty`` 1.1, say -- applies on one path only."""
        out: list[str] = []
        for begin in range(0, len(prompts), self.config.request_batch):
            chunk = [list(map(int, p)) for p in prompts[begin : begin + self.config.request_batch]]
            response = self._post("/v1/completions", {
                "model": model, "prompt": chunk, "max_tokens": int(max_tokens), "temperature": 0.0, "top_p": 1.0,
                "n": 1, "seed": 0, "stop_token_ids": [int(t) for t in stop_token_ids if t is not None],
                "repetition_penalty": float(repetition_penalty), "top_k": -1, "min_p": 0.0,
                "skip_special_tokens": True,
            })
            choices = sorted(response["choices"], key=lambda c: c["index"])
            if len(choices) != len(chunk):
                raise EvaluationError(f"vLLM returned {len(choices)} completions for {len(chunk)} prompts")
            out.extend(c["text"].strip() for c in choices)
        return out


class VLLMEvaluator:
    """The evaluator's generation-and-scoring path, with generation done by a vLLM server."""

    def __init__(self, backbone: Any, client: VLLMClient, *, max_new_tokens: int, repetition_penalty: float = 1.0,
                 scorers: Mapping[str, Any] | None = None, keep_samples: int = 5) -> None:
        self.backbone, self.client = backbone, client
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.scorers = dict(scorers or {})
        self.keep_samples = keep_samples

    def evaluate(self, task: TaskSpec, guard: SplitAccessGuard, *, delta: AdapterDelta | None,
                 split: SplitName | str = SplitName.TEST, max_examples: int | None = None) -> EvaluationResult:
        if SplitName(split) not in guard.permitted:
            raise EvaluationError(f"guard does not permit '{SplitName(split).value}'")
        examples = list(guard.get(split))
        if max_examples is not None:
            examples = examples[:max_examples]
        if not examples:
            raise EvaluationError(f"task '{task.task_id}' has no examples in split '{split}'")
        tokenizer = self.backbone.tokenizer
        start = time.perf_counter()
        prompts = [encode_prompt(tokenizer, e.prompt, max_input_tokens=task.max_input_tokens,
                                 truncation=task.prompt_truncation) for e in examples]
        model = self.client.adapter_name(delta)
        predictions = self.client.generate(prompts, model=model,
                                           max_tokens=min(self.max_new_tokens, task.max_target_tokens),
                                           stop_token_ids=stop_token_ids(tokenizer, getattr(self.backbone, "model", None)),
                                           repetition_penalty=self.repetition_penalty)
        references = [e.target for e in examples]
        metrics, per_metric = compute_with_examples(task.metrics, predictions, references, mean_token_loss=None,
                                                    scorers=self.scorers)
        if task.primary_score not in metrics:
            raise EvaluationError(f"task '{task.task_id}': primary score '{task.primary_score}' not computed")
        return EvaluationResult(
            task_id=task.task_id, adapter_id=None if delta is None else delta.adapter_id, metrics=metrics,
            primary_score=float(metrics[task.primary_score]), primary_score_name=task.primary_score,
            n_examples=len(examples), mean_token_loss=None, wall_seconds=time.perf_counter() - start,
            generation_config={"backend": "vllm", "model": model, "greedy": True,
                               "max_new_tokens": min(self.max_new_tokens, task.max_target_tokens)},
            sample_predictions=[{"prompt": e.prompt[:200], "reference": r[:200], "prediction": p[:200]}
                                for e, r, p in list(zip(examples, references, predictions))[: self.keep_samples]],
            per_example=[{"index": i, "example_id": e.example_id, "prediction": p, "reference": r,
                          "scores": {name: values[i] for name, values in per_metric.items()}}
                         for i, (e, r, p) in enumerate(zip(examples, references, predictions))],
        )


def compare(hf: EvaluationResult, vllm: EvaluationResult) -> dict[str, Any]:
    """Agreement of the two paths on the same examples (C6 validation)."""
    pairs = list(zip(hf.per_example, vllm.per_example))
    identical = sum(1 for a, b in pairs if a["prediction"] == b["prediction"])
    return {"task_id": hf.task_id, "adapter_id": hf.adapter_id, "n": len(pairs),
            "identical_predictions": identical / len(pairs) if pairs else None,
            "hf_score": hf.primary_score, "vllm_score": vllm.primary_score,
            "abs_score_diff": abs(hf.primary_score - vllm.primary_score),
            "hf_seconds": hf.wall_seconds, "vllm_seconds": vllm.wall_seconds,
            "speedup": (hf.wall_seconds / vllm.wall_seconds) if vllm.wall_seconds else None}


def sign_test_p(k: int, n: int) -> float:
    """Exact two-sided sign test: ``k`` of ``n`` discordant examples favour one side (p = 0.5)."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def discordant(first: EvaluationResult, second: EvaluationResult) -> dict[str, Any] | None:
    """For a 0/1 primary metric: the examples right on only one path, and the sign test on them.

    None for any other metric (token F1, ROUGE-L, ...): the rule's score bound covers those."""
    name = first.primary_score_name
    xs = [row["scores"].get(name) for row in first.per_example]
    ys = [row["scores"].get(name) for row in second.per_example]
    if not xs or any(v not in (0.0, 1.0) for v in xs + ys):
        return None
    first_only = sum(1 for x, y in zip(xs, ys) if x == 1.0 and y == 0.0)
    second_only = sum(1 for x, y in zip(xs, ys) if x == 0.0 and y == 1.0)
    return {"first_only": first_only, "second_only": second_only,
            "sign_test_p": sign_test_p(first_only, first_only + second_only)}


@dataclass(frozen=True)
class NoiseRule:
    """D-032's pass rule for one (task, adapter) row of the C6 validation (amended 2026-12-18).

    Identical predictions are reported but not judged: one flipped near-tie changes a long greedy
    output from there on, so text identity measures bf16 summation order, not scoring agreement
    (HF batch 1 vs batch 8 gives the same summary only about half the time)."""

    reference_batch_size: int = 1
    score_margin: float = 0.01
    sign_test_alpha: float = 0.05

    @classmethod
    def from_config(cls, section: Mapping[str, Any] | None) -> "NoiseRule":
        section = section or {}
        if "identical_margin" in section:
            raise ValueError("evaluation.vllm.validation.identical_margin was removed from D-032's rule "
                             "on 2026-12-18: identical predictions are reported, not judged")
        return cls(reference_batch_size=int(section.get("reference_batch_size", 1)),
                   score_margin=float(section.get("score_margin", 0.01)),
                   sign_test_alpha=float(section.get("sign_test_alpha", 0.05)))


def noise_referenced_failures(row: Mapping[str, Any], reference: Mapping[str, Any], rule: NoiseRule) -> list[str]:
    """Why vLLM is further from HF than HF is from itself on this row (empty: the row passes).

    ``row`` is :func:`compare` (HF at the registered batch size vs vLLM) plus ``discordant``;
    ``reference`` is :func:`compare` of HF at that batch size vs HF at ``rule.reference_batch_size``
    on the backbone, same task and examples: the HF path's own noise floor.  ``identical_predictions``
    is not judged (D-032, amended 2026-12-18)."""
    failures = []
    limit = reference["abs_score_diff"] + rule.score_margin
    if row["abs_score_diff"] > limit + 1e-9:
        failures.append(f"score diff {row['abs_score_diff']:.4f} > {limit:.4f}")
    split = row.get("discordant")
    if split is not None and split["sign_test_p"] < rule.sign_test_alpha:
        failures.append(f"one-sided flips {split['first_only']}:{split['second_only']} "
                        f"(sign test p {split['sign_test_p']:.3f} < {rule.sign_test_alpha})")
    return failures
