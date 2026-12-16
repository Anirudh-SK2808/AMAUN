#!/usr/bin/env python
"""T-11 (D-031): check a real Study 2 backbone before any run uses it.

Loads the pinned checkpoint through the project's loader, injects LoRA with the registry's scope,
and reports what the study depends on:

- the adapted LoRA modules: count, modules per decoder layer (Gemma 4's KV-shared layers have no
  k/v projections of their own) and that no vision or audio tower module is adapted;
- the decoder's layer count and hidden size, and the frozen parameter count;
- the tokenizer class (Ministral 3: ``AutoTokenizer`` must load it), the stop set both scoring
  paths use (:func:`amaun.models.generation.stop_token_ids`), and the checkpoint's
  ``generation_config`` defaults, which the study overrides on both paths;
- the chat template rendered with the entry's arguments (thinking off; a thinking marker raises);
- one forward/backward on a templated example: finite loss, LoRA gradients non-zero, the
  backbone frozen and its fingerprint unchanged;
- a short greedy generation with the stop set: whether the model stops on its own, and on which id;
- peak memory: CUDA max allocated (``--batch-size``/``--seq-len`` add a training-shaped
  forward/backward, e.g. 16 x 1024 on the H100), else the process's peak RSS.

    .venv/bin/python scripts/check_backbone.py --config configs/experiments/study2.yaml \\
        --run-mode actual --backbone gemma-4-e4b-it --device cpu --out results/backbone_checks/gemma.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amaun.adapters.lora import LoRASpec, ensure_lora, iter_lora_modules, lora_scope_of
from amaun.data.preprocess import IGNORE_INDEX, build_chat_prompt, encode_prompt, masked_cross_entropy, target_end_id
from amaun.experiment import add_common_arguments, resolve_from_args
from amaun.models.backbone import assert_backbone_frozen, assert_fingerprint_unchanged, load_backbone
from amaun.models.generation import GenerationConfig, eos_kwarg, stop_token_ids

CLASSIFY = ("Classify the sentiment of the review as positive or negative.\n\n"
            "Review: The film was a delight from start to finish.\nAnswer:")
ARITHMETIC = "What is 7 + 5? Answer with the number only."


def _peak(device: str) -> dict[str, float]:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # KiB on Linux, bytes on macOS
    out = {"peak_rss_gib": rss / (2**30 if sys.platform == "darwin" else 2**20)}
    if device == "cuda":
        out["cuda_max_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return out


def main() -> int:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=0, help="training-shaped batch for peak memory (0: skip)")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()
    cfg = resolve_from_args(args)
    report: dict = {"backbone": cfg.backbone.name, "model_id": cfg.backbone.model_id,
                    "revision": cfg.backbone.revision, "device": cfg.device}

    start = time.perf_counter()
    backbone = load_backbone(cfg, use_cache=False)
    model, tokenizer = backbone.model, backbone.tokenizer
    text = backbone.text_config
    report["load_seconds"] = round(time.perf_counter() - start, 1)
    report["decoder"] = {"layers": backbone.num_layers, "hidden_size": backbone.hidden_size,
                         "num_kv_shared_layers": getattr(text, "num_kv_shared_layers", None),
                         "layer_types": Counter(getattr(text, "layer_types", None) or []),
                         "vocab_size": getattr(text, "vocab_size", None)}
    report["frozen_parameters"] = backbone.frozen_parameter_count
    report["fingerprint"] = backbone.fingerprint

    # LoRA scope (FR-B6): every adapted module lies under the scope; per-layer module counts.
    peft_model = ensure_lora(model, LoRASpec.from_config(cfg.section("lora")))
    adapted = [key for key, _ in iter_lora_modules(peft_model)]
    per_layer: dict[int, list[str]] = {}
    for key in adapted:
        match = re.search(r"\.layers\.(\d+)\.(?:.+\.)?([^.]+)$", key)
        per_layer.setdefault(int(match.group(1)), []).append(match.group(2))
    towers = [k for k in adapted if re.search(r"vision|audio|multi_modal|projector", k)]
    report["lora"] = {"scope": lora_scope_of(model), "adapted_modules": len(adapted),
                      "modules_per_layer": dict(Counter(len(v) for v in per_layer.values())),
                      "layers_without_k_or_v": sorted(i for i, v in per_layer.items()
                                                      if "k_proj" not in v or "v_proj" not in v),
                      "tower_modules_adapted": len(towers), "example_key": adapted[0] if adapted else None}

    # Tokenizer, stop set, and the checkpoint's generation defaults the study overrides.
    gen_cfg = getattr(model, "generation_config", None)
    report["tokenizer"] = {"class": type(tokenizer).__name__, "eos_token": tokenizer.eos_token,
                           "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                           "stop_token_ids": stop_token_ids(tokenizer, model),
                           "target_end_id": target_end_id(tokenizer),
                           "system_prompt": getattr(tokenizer, "_amaun_system_prompt", None),
                           "stop_tokens": [tokenizer.convert_ids_to_tokens(i) if hasattr(tokenizer, "convert_ids_to_tokens")
                                           else str(i) for i in stop_token_ids(tokenizer, model)]}
    report["checkpoint_generation_config"] = None if gen_cfg is None else {
        k: getattr(gen_cfg, k, None) for k in ("eos_token_id", "do_sample", "temperature", "top_p", "top_k",
                                               "repetition_penalty")}

    # Chat template with the entry's arguments; build_chat_prompt raises on a thinking marker.
    rendered = build_chat_prompt(tokenizer, CLASSIFY)
    report["chat_template"] = {"kwargs": dict(getattr(tokenizer, "_amaun_chat_template_kwargs", {})),
                               "rendered": rendered,
                               "prompt_tokens": len(encode_prompt(tokenizer, CLASSIFY, max_input_tokens=10**6))}

    # One forward/backward on a templated example (training's masking and loss).
    device = backbone.device
    prompt_ids = encode_prompt(tokenizer, CLASSIFY, max_input_tokens=512)
    target_ids = tokenizer.encode("positive", add_special_tokens=False) + [target_end_id(tokenizer)]
    input_ids = torch.tensor([prompt_ids + target_ids], device=device)
    labels = torch.tensor([[IGNORE_INDEX] * len(prompt_ids) + target_ids], device=device)
    peft_model.train()
    start = time.perf_counter()
    loss = masked_cross_entropy(peft_model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits,
                                labels)
    loss.backward()
    grads = {name: p.grad for name, p in peft_model.named_parameters() if p.requires_grad}
    nonzero_b = sum(1 for n, g in grads.items() if "lora_B" in n and g is not None and g.abs().sum() > 0)
    assert_backbone_frozen(peft_model)
    assert_fingerprint_unchanged(peft_model, backbone.fingerprint, phase="check_backbone")
    value = float(loss.detach())
    report["forward_backward"] = {"loss": value, "finite": math.isfinite(value),
                                  "trainable_tensors": len(grads), "lora_B_with_gradient": nonzero_b,
                                  "seconds": round(time.perf_counter() - start, 1)}
    peft_model.zero_grad(set_to_none=True)

    # Greedy generation with the stop set (the LoRA branch is zero at injection: backbone output).
    peft_model.eval()
    generation = GenerationConfig.from_config(cfg.section("generation"))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    kwargs = generation.to_kwargs(pad_token_id=pad, eos_token_id=eos_kwarg(tokenizer, model))
    kwargs["max_new_tokens"] = args.max_new_tokens
    stops = set(stop_token_ids(tokenizer, model))
    report["generation"] = []
    for prompt in (ARITHMETIC, CLASSIFY):
        ids = torch.tensor([encode_prompt(tokenizer, prompt, max_input_tokens=512)], device=device)
        start = time.perf_counter()
        with torch.no_grad():
            out = peft_model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kwargs)
        new = out[0, ids.shape[1]:].tolist()
        report["generation"].append({"prompt": prompt, "new_token_ids": new,
                                     "text": tokenizer.decode(new, skip_special_tokens=False),
                                     "stopped_on": new[-1] if new and new[-1] in stops else None,
                                     "hit_token_cap": len(new) >= args.max_new_tokens and new[-1] not in stops,
                                     "seconds": round(time.perf_counter() - start, 1)})

    # Training-shaped peak memory (the H100 day: batch 16 x max_seq_len, no checkpointing).
    if args.batch_size:
        peft_model.train()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator().manual_seed(0)
        ids = torch.randint(100, int(report["decoder"]["vocab_size"] or 32000) - 100,
                            (args.batch_size, args.seq_len), generator=generator).to(device)
        masked = ids.clone()
        masked[:, : args.seq_len // 2] = IGNORE_INDEX
        start = time.perf_counter()
        masked_cross_entropy(peft_model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, masked).backward()
        report["training_shape"] = {"batch_size": args.batch_size, "seq_len": args.seq_len,
                                    "seconds": round(time.perf_counter() - start, 1), **_peak(device)}
        peft_model.zero_grad(set_to_none=True)
    report["peak_memory"] = _peak(device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "chat_template"}, indent=2, default=str))
    print("\nrendered prompt:\n" + rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
