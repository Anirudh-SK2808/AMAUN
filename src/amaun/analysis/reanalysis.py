"""Workstream B (D-031): re-analyses of a finished decision study, from its own outputs only.

Written for Study 1 (``results/local_smoke/l4_full_study``) and reused unchanged for every Study 2
run.  Nothing here touches a model except :func:`utility_reanalysis` and :func:`weight_sensitivity`,
which refit / replay the small utility models on logged features (CPU, seconds).

- B1 :func:`decision_attribution`   which rule made each decision (gate / probe / utility / cap)
- B2 :func:`utility_reanalysis`     both-role holdout and nested selection on the logged pairs
- B3 :func:`learning_curve`         out-of-fold quality vs the number of training tasks
- B4 :func:`tau_sensitivity`, :func:`weight_sensitivity`
- B5 :func:`per_task_intervals`, :func:`normalised_pooled`, :func:`tost`
- B6 :func:`cost_table`             wall time and peak memory per action
- B7 :func:`counterfactual_stream`  BACKBONE held to the CREATE bar
- B8 :func:`storage_table`          bytes by storage form
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from amaun.continual import study_criteria as criteria

POLICY = "amaun"

#: Decisions the learned utility cannot change, per policy: Study 1's ``amaun_order`` decides REUSE
#: and BACKBONE at step 1; ``amaun_v2_order`` decides REUSE at step 1 and BACKBONE at step 2.
_FIXED_STEPS = {"amaun_v2": (1, 2)}


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def study_defaults(run: Path) -> dict[str, str]:
    """The policy and the B7 stream a run is analysed for: ``amaun_v2`` and its random-order stream
    for a Study 2 run (its config has a ``study2`` section), Study 1's ``amaun`` otherwise."""
    config = _load(run / "config_used.json").get("config") or {}
    if "study2" in config:
        return {"policy": "amaun_v2", "stream": "random_amaun_v2_no_cap"}
    return {"policy": POLICY, "stream": "amaun_no_cap"}


def _fixed_steps(policy: str) -> tuple[int, ...]:
    return _FIXED_STEPS.get(policy, (1,))


def _utility_family(policy: str) -> str:
    """Whose logged utilities a policy decides with (``amaun_v2`` uses the selected model's)."""
    return "amaun_v0" if policy == "amaun_v0" else "amaun"


def evaluation_payloads(run: Path) -> dict[str, dict[str, Any]]:
    root = run / "decision_study"
    return {p.stem.removeprefix("evaluation_"): _load(p) for p in sorted(root.glob("evaluation_*.json"))}


def eligible_tasks(run: Path) -> list[str]:
    comparison = run / "decision_study" / "policy_comparison.json"
    if comparison.exists():
        return list(_load(comparison)["eligible_tasks"])
    return [t for t, p in evaluation_payloads(run).items() if p["eligibility"]["status"] == "eligible"]


# --------------------------------------------------------------------------------------
# B1 -- which rule decided
# --------------------------------------------------------------------------------------


def _source(decision: Mapping[str, Any], *, v2: bool) -> str:
    option, step = decision.get("option") or "", decision.get("step")
    reason = (decision.get("reason") or "").lower()
    if step is None:
        if "repository empty" in reason:
            return "empty repository (CREATE)"
        if "reuse evidence" in reason:
            step = 1
        elif "backbone" in reason and "probe" in reason or "backbone support" in reason:
            step = 2 if v2 else 1
        elif "tau_u" in reason or "u=" in reason:
            step = (3 if v2 else 2) if option.startswith("FUSE") else (4 if v2 else 3)
    if option.startswith("REUSE") and step == 1:
        return "reuse gate (before training)"
    if option == criteria.BACKBONE:
        return ("BACKBONE rule vs the temporary adapter" if v2 else "probe rule: backbone vs best stored adapter")
    if option.startswith("FUSE"):
        return "learned utility: U >= tau_u"
    if option == criteria.CREATE:
        return "learned utility: U < tau_u (default CREATE)" if step in (3, 4) else "CREATE"
    return "other"


def decision_attribution(run: Path, policies: Sequence[str] = ("amaun", "amaun_v2")) -> dict[str, Any]:
    out: dict[str, Any] = {"phase5": {}, "streams": {}}
    for task, payload in evaluation_payloads(run).items():
        for policy in policies:
            decision = payload["decisions"].get(policy)
            if decision is None:
                continue
            row = {"chosen": decision.get("option"), "source": _source(decision, v2=policy == "amaun_v2")}
            for cap, table in payload["policy_outcomes"].items():
                executed = (table["policies"].get(policy) or {}).get("executed")
                if executed and executed != decision.get("option"):
                    row[f"executed_{cap}"] = executed
                    row[f"source_{cap}"] = ("cap-aware rule" if decision.get("at_cap_option") == executed
                                            else "cap rule: CREATE executed as BACKBONE")
            out["phase5"].setdefault(policy, {})[task] = row
    for path in sorted((run / "decision_study").glob("stream_*.json")):
        stream = _load(path)
        policy = stream.get("policy")
        if policy not in policies:
            continue
        rows = {}
        for task in stream["order"]:
            d = stream["decisions"][task]
            source = _source({"option": d["chosen"], "reason": d.get("reason")}, v2=policy == "amaun_v2")
            if d["executed"] != d["chosen"]:
                source += f" -> executed {d['executed']} (cap)"
            rows[task] = {"chosen": d["chosen"], "executed": d["executed"], "source": source}
        out["streams"][path.stem.removeprefix("stream_")] = rows
    counts: dict[str, dict[str, int]] = {}
    for policy, rows in out["phase5"].items():
        for row in rows.values():
            counts.setdefault(f"phase5:{policy}", {}).setdefault(row["source"], 0)
            counts[f"phase5:{policy}"][row["source"]] += 1
    for name, rows in out["streams"].items():
        for row in rows.values():
            counts.setdefault(f"stream:{name}", {}).setdefault(row["source"], 0)
            counts[f"stream:{name}"][row["source"]] += 1
    out["counts"] = counts
    return out


# --------------------------------------------------------------------------------------
# B5 -- intervals, pooling, equivalence
# --------------------------------------------------------------------------------------


def _bootstrap(values: Sequence[float], *, resamples: int, seed: int, alpha: float) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(alpha / 2 * resamples)], means[min(resamples - 1, int((1 - alpha / 2) * resamples))]


def per_task_intervals(run: Path, *, policy: str = POLICY, reference: str = "always_separate", cap: str = "no_cap",
                       resamples: int = 2000) -> dict[str, Any]:
    """Per eligible task: the executed option minus the reference's, on that task's own metric."""
    out = {}
    for task in eligible_tasks(run):
        payload = evaluation_payloads(run)[task]
        rows = payload["policy_outcomes"][cap]["policies"]
        mine, ref = rows.get(policy, {}).get("executed"), rows.get(reference, {}).get("executed")
        if not mine or not ref:
            continue
        a, b = payload["options"][mine]["per_example"], payload["options"][ref]["per_example"]
        diffs = [x - y for x, y in zip(a, b)]
        low, high = _bootstrap(diffs, resamples=resamples, seed=0, alpha=0.05)
        out[task] = {"policy_option": mine, "reference_option": ref, "metric": payload["options"][mine]["new_task_metric"],
                     "mean_difference": sum(diffs) / len(diffs), "ci95": [low, high], "n": len(diffs)}
    return out


def normalised_pooled(run: Path, *, policy: str = POLICY, reference: str = "always_separate", cap: str = "no_cap",
                      resamples: int = 2000, delta: float = 0.02) -> dict[str, Any]:
    """Every example's score divided by its task's CREATE mean (so 1.0 = CREATE quality on every metric),
    pooled two ways: examples resampled within the fixed tasks (the population is these tasks' test
    examples), and tasks resampled then examples within them (a task-level interval).  TOST against
    +-``delta`` (2 % of CREATE) on both."""
    per_task: dict[str, list[float]] = {}
    for task in eligible_tasks(run):
        payload = evaluation_payloads(run)[task]
        rows = payload["policy_outcomes"][cap]["policies"]
        mine, ref = rows.get(policy, {}).get("executed"), rows.get(reference, {}).get("executed")
        if not mine or not ref:
            continue
        create_mean = payload["options"]["CREATE"]["new_task_score"]
        scale = abs(create_mean) if create_mean else 1.0
        a, b = payload["options"][mine]["per_example"], payload["options"][ref]["per_example"]
        per_task[task] = [(x - y) / scale for x, y in zip(a, b)]
    pooled = [d for values in per_task.values() for d in values]
    if not pooled:
        return {"error": "no paired examples"}
    within = _bootstrap(pooled, resamples=resamples, seed=0, alpha=0.05)
    rng = random.Random(1)
    tasks = list(per_task)
    means = []
    for _ in range(resamples):
        drawn = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        sample = [v for t in drawn for v in (lambda xs: [xs[rng.randrange(len(xs))] for _ in xs])(per_task[t])]
        means.append(sum(sample) / len(sample))
    means.sort()
    task_level = (means[int(0.025 * resamples)], means[int(0.975 * resamples)])
    return {
        "scale": "difference / task's CREATE mean (1.0 = CREATE quality)",
        "n_tasks": len(per_task), "n_examples": len(pooled), "mean": sum(pooled) / len(pooled),
        "ci95_examples_within_fixed_tasks": list(within),
        "ci95_tasks_then_examples": list(task_level),
        "tost": {"delta": delta, "examples": tost(pooled, delta=delta, resamples=resamples),
                 "tasks_then_examples": {"ci90": [means[int(0.05 * resamples)], means[int(0.95 * resamples)]],
                                         "equivalent": -delta < means[int(0.05 * resamples)]
                                         and means[int(0.95 * resamples)] < delta}},
        "population_note": ("the first interval resamples test examples of these tasks only; the second "
                            "also resamples tasks, so it speaks (weakly, with this many tasks) to other tasks"),
    }


def tost(diffs: Sequence[float], *, delta: float, resamples: int = 2000, alpha: float = 0.05) -> dict[str, Any]:
    """Two one-sided tests at ``alpha``: equivalent when the (1 - 2 alpha) bootstrap CI lies in (-delta, delta)."""
    low, high = _bootstrap(diffs, resamples=resamples, seed=2, alpha=2 * alpha)
    return {"ci90": [low, high], "equivalent": -delta < low and high < delta}


# --------------------------------------------------------------------------------------
# B2 / B3 -- the utility model on the logged supervision pairs
# --------------------------------------------------------------------------------------


def _supervision(run: Path, group_of: Mapping[str, str] | None = None):
    from amaun.features.base import FeatureVector
    from amaun.manager.targets import SupervisionExample, SupervisionSet

    report = _load(run / "decision_study" / "utility_supervision.json")
    sup = SupervisionSet(fit_split="utility_train")
    for m in report["measurements"]:
        f = m["features"]
        vector = FeatureVector(names=f["names"], values=f["values"], missing=f.get("missing", []),
                               family_slices={k: tuple(v) for k, v in f["family_slices"].items()})
        sup.examples.append(SupervisionExample(candidate_id=m["old_adapter"], task_id=m["new_task"], features=vector,
                                               targets=m["targets"], proxy=False, proxy_steps=None,
                                               beneficial=m["beneficial"], host_task=m["old_task"]))
    return sup


def _groups(run: Path) -> dict[str, str]:
    cfg = _load(run / "config_used.json")["config"]
    tasks = (cfg.get("datasets") or {}).get("tasks") or {}
    return {t: (spec or {}).get("duplicate_of") or t for t, spec in tasks.items()}


def utility_reanalysis(run: Path, cfg: Any) -> dict[str, Any]:
    from amaun.manager.utility_cv import Holdout, cv_model, nested_evaluation, revised_specs, select_revised

    sup = _supervision(run)
    specs = revised_specs(cfg.section("full_study")["utility_models"])
    groups = _groups(run)
    out = {}
    for mode in ("new_task", "both_roles"):
        holdout = Holdout(mode, groups if mode == "both_roles" else None)
        reports = [cv_model(cfg, sup, spec, holdout=holdout) for spec in specs]
        chosen = select_revised(reports)
        out[mode] = {"selected": chosen["name"],
                     "models": {r["name"]: {"oof_decision_accuracy": r["oof_decision_accuracy"],
                                            "oof_mse_primary": r["per_head_oof_mse"].get("primary_score"),
                                            "final_hyper": r["final_hyper"]} for r in reports}}
    out["nested_both_roles"] = nested_evaluation(cfg, sup, specs, holdout=Holdout("both_roles", groups))
    out["note"] = ("new_task reproduces the run's folds (a held-out task can still appear as a host in "
                   "training pairs); both_roles removes it in either role, duplicates held out together")
    return out


def learning_curve(run: Path, cfg: Any, *, sizes: Sequence[int] | None = None) -> dict[str, Any]:
    """Out-of-fold decision accuracy and MSE when the model is trained on k task groups and tested on
    every other group as the incoming task (both roles excluded), over all subsets of size k."""
    import torch

    from amaun.manager.targets import SupervisionSet
    from amaun.manager.utility_cv import _decision_accuracy, _fit_revised, revised_specs, select_hyper
    from amaun.manager.utility_network import OUTCOME_HEADS

    sup = _supervision(run)
    groups = _groups(run)
    group = lambda t: groups.get(t, t)          # noqa: E731
    all_groups = sorted({group(e.task_id) for e in sup.examples})
    spec = next(s for s in revised_specs(cfg.section("full_study")["utility_models"]) if s.kind == "ridge")
    sizes = sizes or list(range(2, len(all_groups)))
    out = {}
    for k in sizes:
        rows, skipped = [], 0
        for train_groups in itertools.combinations(all_groups, k):
            train = [e for e in sup.examples if group(e.task_id) in train_groups and group(e.host_task) in train_groups]
            test = [e for e in sup.examples if group(e.task_id) not in train_groups and group(e.host_task) in train_groups]
            if len({group(e.task_id) for e in train}) < 2 or not test:
                skipped += 1
                continue
            try:
                hyper, _ = select_hyper(cfg, train, spec, fit_split=sup.fit_split)
                model, normalizer = _fit_revised(cfg, train, spec, hyper, fit_split=sup.fit_split)
            except Exception:          # e.g. every feature constant on so few pairs: nothing to fit
                skipped += 1
                continue
            features, targets = SupervisionSet(examples=test).tensors(normalizer, cfg.run_mode.value, OUTCOME_HEADS)
            with torch.no_grad():
                utility = model.utility(features).tolist()
                error = model.predict_outcomes(features) - model.standardise_targets(targets)
            oof = [{"task_id": e.task_id, "candidate_id": e.candidate_id, "utility_oof": u, "beneficial": e.beneficial,
                    "relative_new": float(e.targets["primary_score"])} for e, u in zip(test, utility)]
            rows.append({"train_groups": list(train_groups), "decision_accuracy": _decision_accuracy(oof),
                         "mse_primary": float((error[:, 0] ** 2).mean())})
        if rows:
            acc = [r["decision_accuracy"] for r in rows if r["decision_accuracy"] is not None]
            mse = [r["mse_primary"] for r in rows]
            out[str(k)] = {"n_subsets": len(rows), "n_skipped": skipped,
                           "decision_accuracy_mean": statistics.mean(acc) if acc else None,
                           "decision_accuracy_sd": statistics.pstdev(acc) if len(acc) > 1 else 0.0,
                           "mse_primary_mean": statistics.mean(mse), "mse_primary_sd": statistics.pstdev(mse)}
    return {"model": "ridge (lambda by inner CV)", "holdout": "both roles", "by_training_groups": out}


# --------------------------------------------------------------------------------------
# B4 -- sensitivity of the decisions to tau_u and to the utility weights
# --------------------------------------------------------------------------------------


def _correct(option: str, payload: Mapping[str, Any], cap: str = "no_cap") -> bool | None:
    table = payload["policy_outcomes"][cap]
    if option not in payload["options"]:
        return None                                  # not measured: undecidable
    oracle = table["oracle"]["option"]
    accept = table["acceptability"][option]["acceptable"]
    cost = lambda k: (payload["options"][k]["adapters_after"], payload["options"][k]["training_seconds"])  # noqa: E731
    return option == oracle or (accept and cost(option) <= cost(oracle))


def tau_sensitivity(run: Path, *, policy: str = POLICY, points: int = 41) -> dict[str, Any]:
    payloads = {t: p for t, p in evaluation_payloads(run).items() if t in eligible_tasks(run)}
    utilities = {t: (p["utilities"] or {}).get(_utility_family(policy)) or {} for t, p in payloads.items()}
    gate = {t: (p["decisions"][policy]["option"] if p["decisions"][policy].get("step") in _fixed_steps(policy)
                else None)
            for t, p in payloads.items()}
    values = [u for per in utilities.values() for u in per.values()]
    if not values:
        return {"error": "no logged utilities"}
    low, high = min(values) - 0.05, max(values) + 0.05
    grid = [low + (high - low) * i / (points - 1) for i in range(points)]
    rows = []
    for tau in grid:
        decisions, correct, unmeasured = {}, 0, 0
        for task, per in utilities.items():
            if gate[task]:
                option = gate[task]
            elif per:
                best = max(per, key=lambda c: (per[c], c))
                option = f"FUSE:{best}" if per[best] >= tau else criteria.CREATE
            else:
                option = criteria.CREATE
            decisions[task] = option
            verdict = _correct(option, payloads[task])
            unmeasured += verdict is None
            correct += bool(verdict)
        rows.append({"tau": tau, "decisions": decisions, "correct": correct, "unmeasured": unmeasured})
    return {"policy": policy, "n_tasks": len(payloads), "grid": rows,
            "note": "a FUSE option outside the run's measured set is counted as unmeasured, not as wrong"}


def weight_sensitivity(run: Path, cfg: Any, *, samples: int = 200, seed: int = 0,
                       policy: str = POLICY) -> dict[str, Any]:
    """Replay the selected utility model with Dirichlet-sampled non-negative head weights.  tau_u is
    re-selected for each weight vector on the model's in-sample utilities of the supervision pairs
    (an optimistic choice, stated), then the Phase 5 decisions are re-made and scored."""
    import torch

    from amaun.features.base import FeatureVector
    from amaun.features.normalizer import FeatureNormalizer
    from amaun.manager.threshold import select_thresholds
    from amaun.manager.utility_network import load_utility_model

    directory = run / "utility_network"
    model, _ = load_utility_model(directory / "utility_network.pt", expected_run_mode=cfg.run_mode.value)
    normalizer = FeatureNormalizer.load(directory / "normalizer.json", expected_run_mode=cfg.run_mode.value)
    sup = _supervision(run)
    payloads = {t: p for t, p in evaluation_payloads(run).items() if t in eligible_tasks(run)}

    def oriented(vectors: list[FeatureVector]) -> torch.Tensor:
        """``tanh`` of every oriented head: the utility read-out before the head weights."""
        rows = torch.tensor([normalizer.transform(v, run_mode=cfg.run_mode.value) for v in vectors], dtype=torch.float32)
        with torch.no_grad():
            return torch.tanh(model.predict_outcomes(rows) * model.orientation)

    sup_psi = oriented([e.features for e in sup.examples])
    flags = [e.beneficial for e in sup.examples]
    task_psi = {}
    for task, payload in payloads.items():
        feats = payload.get("features") or {}
        if not feats:
            continue
        ids = sorted(feats)
        vectors = [FeatureVector(names=list(feats[c]["values"]), values=list(feats[c]["values"].values()),
                                 missing=feats[c].get("missing", [])) for c in ids]
        task_psi[task] = (ids, oriented(vectors))
    rng = random.Random(seed)
    heads = len(model.heads)
    outcomes = []
    for _ in range(samples):
        draw = [rng.gammavariate(1.0, 1.0) for _ in range(heads)]
        w = torch.tensor([d / sum(draw) for d in draw], dtype=torch.float32)
        tau = select_thresholds(cfg.section("manager")["threshold"], observed_utilities=(sup_psi @ w).tolist(),
                                beneficial_flags=flags).tau_u
        correct, fuses = 0, 0
        for task, payload in payloads.items():
            decision = payload["decisions"][policy]
            if decision.get("step") in _fixed_steps(policy):
                option = decision["option"]
            elif task in task_psi:
                ids, psi = task_psi[task]
                u = (psi @ w).tolist()
                best = max(range(len(ids)), key=lambda i: (u[i], ids[i]))
                option = f"FUSE:{ids[best]}" if u[best] >= tau else criteria.CREATE
            else:
                option = criteria.CREATE
            fuses += option.startswith("FUSE")
            correct += bool(_correct(option, payload))
        outcomes.append({"weights": w.tolist(), "tau": tau, "correct": correct, "fuse_decisions": fuses})
    hist: dict[int, int] = {}
    for o in outcomes:
        hist[o["correct"]] = hist.get(o["correct"], 0) + 1
    return {"policy": policy, "samples": samples, "heads": list(model.heads), "correct_histogram": hist,
            "share_with_any_fuse": sum(o["fuse_decisions"] > 0 for o in outcomes) / samples,
            "outcomes": outcomes,
            "note": "tau re-selected in-sample per weight vector (optimistic); gate decisions are unaffected by w"}


# --------------------------------------------------------------------------------------
# B6 / B8 -- costs and storage
# --------------------------------------------------------------------------------------


def cost_table(run: Path) -> dict[str, Any]:
    root = run / "decision_study"
    rows: dict[str, list[float]] = {}
    peaks: dict[str, float] = {}

    def add(kind: str, seconds: float | None, peak: float | None = None) -> None:
        if seconds is not None:
            rows.setdefault(kind, []).append(float(seconds))
        if peak:
            peaks[kind] = max(peaks.get(kind, 0.0), float(peak))

    for item in _load(root / "initial_adapters.json"):
        if item.get("source") == "trained":
            add("train adapter (seed)", item.get("wall_seconds"), item.get("peak_memory_bytes"))
    for payload in evaluation_payloads(run).values():
        temp = payload["temporary_adapter"]
        add("train temporary adapter", temp.get("wall_seconds"), temp.get("peak_memory_bytes"))
        for key, option in payload["options"].items():
            fusion = option.get("fusion") or {}
            if fusion:
                add("fusion + KD (100 steps)", fusion.get("wall_seconds"), fusion.get("peak_allocated_bytes"))
    metrics = run / "metrics.jsonl"
    if metrics.exists():
        for line in metrics.read_text().splitlines():
            record = json.loads(line) if line.strip() else {}
            label, seconds = str(record.get("label", "")), record.get("wall_seconds")
            if seconds is None:
                continue
            if label.startswith("probe:"):
                add("SUPPORT probe (generation)", seconds)
            elif label.startswith("option:") and record.get("split") == "test":
                add("TEST evaluation of one option", seconds)
    events = root / "resources.jsonl"
    timeline = [json.loads(l) for l in events.read_text().splitlines() if l.strip()] if events.exists() else []
    phase_peak: dict[str, float] = {}
    for record in timeline:
        phase = str(record.get("label", "")).split(":")[0]
        value = record.get("gpu_peak_allocated_bytes")
        if value:
            phase_peak[phase] = max(phase_peak.get(phase, 0.0), float(value))
    summary = {kind: {"n": len(v), "mean_seconds": statistics.mean(v), "max_seconds": max(v),
                      "peak_gib": (peaks[kind] / 2**30) if kind in peaks else None} for kind, v in rows.items()}
    return {"per_action": summary, "peak_gib_by_label_prefix": {k: v / 2**30 for k, v in sorted(phase_peak.items())},
            "note": "BACKBONE and REUSE decided by the gate or the probe rule need no training; a decision taken "
                    "after training the temporary adapter (train_first, amaun_v2) pays its training time"}


def storage_table(run: Path) -> dict[str, Any]:
    seeds = [item for item in _load(run / "decision_study" / "initial_adapters.json")]
    adapter_bytes = None
    sizes = {}
    for payload in evaluation_payloads(run).values():
        for key, option in payload["options"].items():
            fusion = option.get("fusion") or {}
            if fusion.get("stored_bytes"):
                sizes.setdefault(fusion.get("storage"), set()).add(int(fusion["stored_bytes"]))
        create = payload["options"].get("CREATE")
        backbone = payload["options"].get("BACKBONE")
        if create and backbone:
            adapter_bytes = int(create["stored_bytes"]) - int(backbone["stored_bytes"])
    return {"rank_r_adapter_bytes": adapter_bytes, "n_seed_adapters": len(seeds),
            "fused_adapter_bytes_by_storage": {k: sorted(v) for k, v in sizes.items()},
            "note": "keep_components stores both components (rank 2r): a FUSE then stores as many bytes as CREATE"}


# --------------------------------------------------------------------------------------
# B7 -- the stream with BACKBONE held to the CREATE bar
# --------------------------------------------------------------------------------------


def counterfactual_stream(run: Path, *, name: str = "amaun_no_cap", equivalence: float = 0.98) -> dict[str, Any]:
    """Replace each BACKBONE the stream executed by CREATE unless the backbone's VALIDATION score
    reaches ``equivalence`` x the task's dedicated adapter's.  Every other decision is kept as logged
    (the repository it was taken against changes, so this is an approximation, stated)."""
    root = run / "decision_study"
    stream = _load(root / f"stream_{name}.json")
    zero = _load(root / "zero_shot.json")
    standalone = _load(root / "standalone_scores.json")
    by_task_val = {v["task_id"]: v["validation"]["primary_score"] for v in standalone.values()}
    by_task_test = {v["task_id"]: v["test"]["primary_score"] for v in standalone.values()}
    for task, payload in evaluation_payloads(run).items():
        by_task_val.setdefault(task, payload["eligibility"]["adapter_score"])
        zero.setdefault(task, {"validation": payload["eligibility"]["zero_shot_score"]})
        by_task_test.setdefault(task, payload["options"]["CREATE"]["new_task_score"])
    final = dict(stream["final_scores"])
    adapters = stream["final_repository_size"]
    changed = {}
    for task in stream["order"]:
        d = stream["decisions"][task]
        if d["executed"] != criteria.BACKBONE:
            continue
        bar = criteria.equivalence_bar(by_task_val[task], equivalence=equivalence)
        if not criteria.at_least(zero[task]["validation"], bar):
            changed[task] = {"was": "BACKBONE", "now": "CREATE", "backbone_val": zero[task]["validation"],
                             "dedicated_val": by_task_val[task], "test_before": final[task], "test_after": by_task_test[task]}
            final[task] = by_task_test[task]
            adapters += 1
    return {"stream": name, "changed": changed, "adapters_logged": stream["final_repository_size"],
            "adapters_counterfactual": adapters, "mean_final_logged": stream["mean_final_score"],
            "mean_final_counterfactual": sum(final.values()) / len(final),
            "n_tasks": len(final), "note": "later decisions kept as logged; repository effects not replayed"}


def run_all(run: Path, cfg: Any, *, policy: str | None = None, stream: str | None = None) -> dict[str, Any]:
    defaults = study_defaults(run)
    policy, stream = policy or defaults["policy"], stream or defaults["stream"]
    out: dict[str, Any] = {"run": str(run), "policy": policy, "stream": stream}
    steps = {
        "B1_decision_attribution": lambda: decision_attribution(run),
        "B2_utility_cv": lambda: utility_reanalysis(run, cfg),
        "B3_learning_curve": lambda: learning_curve(run, cfg),
        "B4_tau_sensitivity": lambda: tau_sensitivity(run, policy=policy),
        "B4_weight_sensitivity": lambda: weight_sensitivity(run, cfg, policy=policy),
        "B5_per_task_intervals": lambda: per_task_intervals(run, policy=policy),
        "B5_normalised_pooled": lambda: normalised_pooled(run, policy=policy),
        "B6_costs": lambda: cost_table(run),
        "B7_counterfactual_stream": lambda: counterfactual_stream(run, name=stream),
        "B8_storage": lambda: storage_table(run),
    }
    for name, step in steps.items():
        try:
            out[name] = step()
        except Exception as exc:          # one failing analysis never hides the others
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out
