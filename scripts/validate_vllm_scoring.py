#!/usr/bin/env python
"""C6 (D-031): does the vLLM scoring path agree with the Hugging Face path?

For each task, the backbone and each given adapter are scored on the same VALIDATION examples by
both paths, and the backbone once more on the HF path at ``reference_batch_size`` (1): how far the HF
path moves under a change that should not matter.  A row passes when vLLM is no further from HF than
that (D-032, ``evaluation.vllm.validation``; :func:`amaun.evaluation.vllm_backend.noise_referenced_failures`):
|score difference| at most the reference's plus ``score_margin``, and for a 0/1 metric no one-sided
flips (exact sign test p >= ``sign_test_alpha``).  Identical predictions are reported next to the
reference's but not judged (D-032, amended 2026-12-18: a long greedy output differs from its first
flipped near-tie on, on either engine).  Exit code 0 only if every row passes -- the condition for
setting ``evaluation.backend: vllm`` in a registered run.  ``--resume`` with every pass kept re-judges
a report under the current rule without generating anything.

    scripts/vllm_server.sh Qwen/Qwen2.5-1.5B-Instruct <revision> 8100 0.3 &
    .venv/bin/python scripts/validate_vllm_scoring.py --config configs/experiments/study2.yaml \
        --run-mode actual --backbone qwen2.5-1.5b-instruct --tasks sentiment qa sum \
        --adapters results/actual/study2-.../adapters/seed-sentiment ... \
        --vllm-url http://127.0.0.1:8100 --out results/vllm_validation_qwen.json

Before any adapter is trained, ``--synthetic-adapters 0.02`` adds two seeded random adapters (rank
r, and rank 2r as a lossless fused adapter is) whose per-layer ``||dW||_F`` is 2% of ``||W||_F``.
Each adapter must also change some HF prediction from the backbone's on at least one task
(``adapter_effect`` > 0): otherwise a server that ignored the adapter would agree trivially.

Example counts come from the config (``n``, and ``n_for: {gsm8k: 300}``: at n = 100 one GSM8K answer
moves the score by 0.01); ``--n`` and ``--n-for TASK=N`` override them.  ``--save-predictions`` keeps
every per-example prediction of every path in the report, which is rewritten after each row.  Every
finished pass (vLLM, HF, reference) is also kept in ``<out>.parts/``; ``--resume`` reuses them, so a
server lost on a shared GPU costs one pass.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amaun.adapters.delta import AdapterDelta, LayerDelta
from amaun.adapters.lora import LoRASpec, MergedWeights, ensure_lora, iter_lora_modules, zero_delta_
from amaun.data.splits import SplitName, utility_guard
from amaun.evaluation.bertscore import BERTScoreConfig, BERTScorer
from amaun.evaluation.evaluator import EvaluationResult, Evaluator
from amaun.evaluation.vllm_backend import (NoiseRule, VLLMClient, VLLMConfig, VLLMEvaluator, compare, discordant,
                                           noise_referenced_failures)
from amaun.experiment import add_common_arguments, prepare_data, resolve_from_args
from amaun.models.backbone import load_backbone
from amaun.models.generation import GenerationConfig
from amaun.utils.seed import configure_determinism


def synthetic_adapters(peft_model, rank: int, scale: float) -> list[AdapterDelta]:
    """Two seeded random adapters (ranks r and 2r) with ``||B @ A||_F = scale * ||W||_F`` per layer.

    They exercise the LoRA path (PEFT export, runtime loading, both ranks) before anything is
    trained; their scores mean nothing and are never reported."""
    adapters = []
    for index, r in enumerate((rank, 2 * rank)):
        generator = torch.Generator().manual_seed(1000 + index)
        layers = {}
        for key, module in iter_lora_modules(peft_model):
            weight = module.base_layer.weight.detach().float().cpu()
            d_out, d_in = weight.shape
            a = torch.randn(r, d_in, generator=generator) / math.sqrt(d_in)
            b = torch.randn(d_out, r, generator=generator)
            b *= scale * weight.norm() / (b @ a).norm().clamp_min(1e-12)
            layers[key] = LayerDelta(A=a, B=b, scaling=1.0)
        adapters.append(AdapterDelta(layers=layers, adapter_id=f"synthetic-r{r}"))
    return adapters


def main() -> int:
    parser = add_common_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--adapters", nargs="*", default=[], help="adapter directories (delta.pt inside)")
    parser.add_argument("--n", type=int, default=None, help="examples per task (default: the config's n)")
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic-adapters", type=float, default=None, metavar="SCALE",
                        help="also score two seeded random adapters (rank r and 2r) of relative size SCALE")
    parser.add_argument("--n-for", action="append", default=None, metavar="TASK=N",
                        help="examples for one task (repeatable; replaces the config's n_for)")
    parser.add_argument("--save-predictions", action="store_true",
                        help="keep every per-example prediction of every path in the report")
    parser.add_argument("--resume", action="store_true",
                        help="reuse the passes already kept in <out>.parts/")
    args = parser.parse_args()

    cfg = resolve_from_args(args)
    configure_determinism(bool(cfg.get("experiment.deterministic", False)))
    validation = cfg.get("evaluation.vllm.validation", {}) or {}
    rule = NoiseRule.from_config(validation)
    n_default = args.n if args.n is not None else int(validation.get("n", 100))
    if args.n_for is not None:
        n_for = {task: int(n) for task, n in (item.split("=", 1) for item in args.n_for)}
        unknown = sorted(set(n_for) - set(args.tasks))
        if unknown:
            parser.error(f"--n-for names tasks not in --tasks: {unknown}")
    else:
        n_for = {task: int(n) for task, n in (validation.get("n_for") or {}).items() if task in args.tasks}

    data = prepare_data(cfg, task_ids=args.tasks)          # only the tasks scored here
    tasks = {t.task_id: t for t in data.tasks}
    backbone = load_backbone(cfg)
    lora_spec = LoRASpec.from_config(cfg.section("lora"))
    peft_model = ensure_lora(backbone.model, lora_spec)
    zero_delta_(peft_model)
    merger = MergedWeights(peft_model)
    generation = GenerationConfig.from_config(cfg.section("generation"))
    hf = Evaluator(backbone, generation, batch_size=int(cfg.get("training.batch_size")))
    if rule.reference_batch_size == generation.batch_size:
        print(f"reference_batch_size {rule.reference_batch_size} equals the registered generation batch size")
        return 2
    reference = Evaluator(backbone, dataclasses.replace(generation, batch_size=rule.reference_batch_size),
                          batch_size=int(cfg.get("training.batch_size")))
    # longform's primary metric is rescaled BERTScore (review 4): every path scores it with the
    # study's own scorer, as FullStudy installs it, or the task cannot be validated at all.
    scorers = {}
    if cfg.get("evaluation.bertscore", None):
        scorers["bertscore_f1"] = BERTScorer(BERTScoreConfig.from_config(cfg.get("evaluation.bertscore")),
                                             device=backbone.device)
    for evaluator in (hf, reference):
        evaluator.scorers.update(scorers)
    client = VLLMClient(VLLMConfig(base_url=args.vllm_url, served_model="base",
                                   adapter_dir=str(Path(args.out).parent / "vllm_adapters")),
                        target_modules=lora_spec.target_modules, base_model=str(cfg.backbone.model_id))
    if generation.do_sample or generation.num_beams != 1:
        print("the vLLM scoring path is greedy only (do_sample false, num_beams 1)")
        return 2
    remote = VLLMEvaluator(backbone, client, max_new_tokens=generation.max_new_tokens,
                           repetition_penalty=generation.repetition_penalty, scorers=scorers)

    deltas = [None] + [AdapterDelta.load(Path(p) / "delta.pt") for p in args.adapters]
    if args.synthetic_adapters:
        deltas += synthetic_adapters(peft_model, lora_spec.r, args.synthetic_adapters)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(exist_ok=True)

    def cached(key: str, compute) -> EvaluationResult:
        path = parts / f"{key}.json"
        if args.resume and path.exists():
            print(f"  reusing {path.name}", flush=True)
            return EvaluationResult(**json.loads(path.read_text()))
        result = compute()
        path.write_text(json.dumps(dataclasses.asdict(result)))
        return result

    def hf_pass(evaluator, task_id, guard, delta, n):
        with merger.apply(delta) as model:
            return evaluator.evaluate(tasks[task_id], guard, model=model,
                                      adapter_id=None if delta is None else delta.adapter_id,
                                      split=SplitName.VALIDATION, max_examples=n)

    def write(rows, final_pass=None):
        report = {"backbone": cfg.backbone.name, "model_id": cfg.backbone.model_id, "revision": cfg.backbone.revision,
                  "rule": dataclasses.asdict(rule), "generation_batch_size": generation.batch_size,
                  "synthetic_adapter_scale": args.synthetic_adapters, "n_examples": n_default, "n_for": n_for,
                  "complete": final_pass is not None, "rows": rows}
        if final_pass is not None:
            report.update(final_pass)
        out.write_text(json.dumps(report, indent=2))
        return report

    def key_of(task_id, delta):
        # --resume reuses a part only for the same backbone checkpoint and the same adapter *content*
        # (review 4): an id alone can name another adapter after a retrain or on another backbone.
        content = "backbone" if delta is None else f"{delta.adapter_id}-{delta.content_hash()[:16]}"
        return (f"{cfg.backbone.name}__{str(cfg.backbone.revision)[:12]}__{task_id}__{content}"
                f"__n{n_for.get(task_id, n_default)}").replace("/", "_")

    # Every vLLM pass first (minutes in all): the server is needed only until this line prints, so
    # on a shared GPU it can be stopped while the slow HF passes run.
    remote_results = {}
    server_checked = False
    for task_id in args.tasks:
        guard = utility_guard(data.splits[task_id])
        for delta in deltas:
            # The server is needed only for a vLLM pass not already kept (a resumed run may need none).
            if not server_checked and not (args.resume and (parts / f"{key_of(task_id, delta)}__vllm.json").exists()):
                if not client.health():
                    print(f"no healthy vLLM server at {args.vllm_url}")
                    return 2
                server_checked = True
            remote_results[key_of(task_id, delta)] = cached(
                f"{key_of(task_id, delta)}__vllm",
                lambda: remote.evaluate(tasks[task_id], guard, delta=delta, split=SplitName.VALIDATION,
                                        max_examples=n_for.get(task_id, n_default)))
    print("all vLLM passes done; the server is no longer needed by this run", flush=True)

    rows = []
    for task_id in args.tasks:
        guard = utility_guard(data.splits[task_id])
        n = n_for.get(task_id, n_default)
        backbone_predictions, floor = None, None
        for delta in deltas:
            key = key_of(task_id, delta)
            b = remote_results[key]
            a = cached(f"{key}__hf_b{generation.batch_size}", lambda: hf_pass(hf, task_id, guard, delta, n))
            row = compare(a, b)
            row["adapter_id"] = "backbone" if delta is None else delta.adapter_id
            row["discordant"] = discordant(a, b)
            r = None
            if delta is None:
                # The task's noise floor: the backbone on the HF path at the reference batch size,
                # same examples.  Every row of this task is judged against it.
                r = cached(f"{key}__hf_b{rule.reference_batch_size}",
                           lambda: hf_pass(reference, task_id, guard, None, n))
                hf_vs_ref = compare(a, r)
                floor = {"batch_size": rule.reference_batch_size, "score": r.primary_score, "seconds": r.wall_seconds,
                         "identical_predictions": hf_vs_ref["identical_predictions"],
                         "abs_score_diff": hf_vs_ref["abs_score_diff"], "discordant": discordant(a, r)}
            row["reference"] = floor
            failures = noise_referenced_failures(row, floor, rule)
            if args.save_predictions:
                row["examples"] = [{"example_id": ea.get("example_id"), "reference": ea.get("reference"),
                                    "hf": ea["prediction"], "vllm": eb["prediction"],
                                    "scores": {"hf": ea.get("scores"), "vllm": eb.get("scores")},
                                    **({"hf_ref": er["prediction"], "hf_ref_scores": er.get("scores")}
                                       if er is not None else {})}
                                   for ea, eb, er in zip(a.per_example, b.per_example,
                                                         r.per_example if r is not None else [None] * len(a.per_example))]
            predictions = [e["prediction"] for e in a.per_example]
            if delta is None:
                backbone_predictions = predictions
                row["adapter_effect"] = None
            else:
                # Share of examples where the adapter changes the HF prediction: with none, the
                # row could not tell a working LoRA path from an ignored adapter.
                changed = sum(p != q for p, q in zip(predictions, backbone_predictions))
                row["adapter_effect"] = changed / len(predictions) if predictions else 0.0
            row["failures"] = failures
            row["pass"] = not failures
            rows.append(row)
            effect = "" if row["adapter_effect"] is None else f" effect={row['adapter_effect']:.2f}"
            split = "" if row["discordant"] is None else (
                f" flips={row['discordant']['first_only']}:{row['discordant']['second_only']}"
                f" p={row['discordant']['sign_test_p']:.2f}")
            print(f"{task_id:<10} {row['adapter_id']:<22} n={n} identical={row['identical_predictions']:.3f} "
                  f"(HF b{rule.reference_batch_size} {floor['identical_predictions']:.3f}) diff={row['abs_score_diff']:.4f} "
                  f"(floor {floor['abs_score_diff']:.4f}){split}{effect} speedup={row['speedup'] or 0:.1f}x "
                  f"{'PASS' if row['pass'] else 'FAIL: ' + '; '.join(failures)}", flush=True)
            write(rows)
    # Each adapter must change some HF prediction on at least one task: otherwise its rows could not
    # tell a working LoRA path from an ignored adapter (a small adapter may flip no label on one task).
    exercised = {}
    for row in rows:
        if row["adapter_effect"] is not None:
            exercised[row["adapter_id"]] = max(exercised.get(row["adapter_id"], 0.0), row["adapter_effect"])
    unexercised = sorted(a for a, effect in exercised.items() if effect <= 0)
    for adapter_id in unexercised:
        print(f"adapter {adapter_id} changed no HF prediction on any task: its rows cannot show the LoRA path works")
    report = write(rows, {"adapter_max_effect": exercised,
                          "pass": all(r["pass"] for r in rows) and not unexercised})
    print(f"\n{'PASS' if report['pass'] else 'FAIL'}: {sum(r['pass'] for r in rows)}/{len(rows)}; report {args.out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
