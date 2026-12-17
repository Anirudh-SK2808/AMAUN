"""D-033: combine Study 2's runs into the reported tables (FR-SR.2-9).

Reads finished run directories only (``results/<run_mode>/<experiment>-<backbone>-s<seed>/``); never
loads a model and never re-scores anything.  The unit of replication is the run (backbone, seed):

- run-level numbers are mean +/- sample SD over seeds per backbone (``stats.aggregate_seeds``); a
  cell from one run (the adversarial stream orders) is one value, labelled, and never compared;
- paired comparisons are ``stats.compare_arms`` over (task, seed) pairs within a backbone (D-012),
  refused below 3 seeds;
- the primary comparison, one per backbone, is ``amaun_v2`` vs ``always_separate`` without a cap:
  quality by TOST at +-0.02 of CREATE, and stored bytes.  Everything else is secondary.

Phase 5 quality per (task, seed) is the executed option's TEST score divided by |CREATE's|, so a
difference of 0.01 is 1 % of CREATE on every metric.  Stream and federated scores are scaled the same
way by the reference arm that keeps one adapter per task (``always_separate``; ``none``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from amaun.analysis.reanalysis import cost_table, decision_attribution
from amaun.errors import InsufficientSeedsError
from amaun.evaluation.stats import aggregate_seeds, compare_arms

PRIMARY = "amaun_v2"
REFERENCE = "always_separate"
FEDERATED_REFERENCE = "none"
TOST_DELTA = 0.02
BOOTSTRAP = 10_000
#: Keys that legitimately differ between the runs of one design (D-033 rule 2); the overrides block
#: is inert once resolved (its effect is in the resolved keys).
DESIGN_IGNORED = ("experiment_id", "model.backbone", "run_mode_overrides")
MIN_SEEDS = 3                     # D-012 / D-033 rule 4

PHASE5_METRICS = ("decision_correct", "acceptable", "mean_quality_shortfall", "mean_cost_excess_bytes",
                  "mean_cost_excess_training_seconds", "mean_forgetting", "max_forgetting",
                  "mean_regret_vs_oracle", "n_measured")
STREAM_METRICS = ("final_repository_bytes", "final_repository_size", "mean_final_score", "mean_forgetting",
                  "max_forgetting", "training_seconds")
FEDERATED_METRICS = ("mean_final_score", "max_forgetting", "upload_bytes_total", "download_bytes_total",
                     "mean_repository_bytes")


def _load(path: Path) -> Any:
    return json.loads(path.read_text())


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _cap_label(cap: Any) -> str:
    return "no_cap" if cap is None else f"cap_{cap}"


# --------------------------------------------------------------------------------------
# Runs and their health (FR-SR.2)
# --------------------------------------------------------------------------------------


@dataclass
class Run:
    path: Path
    backbone: str
    seed: int
    run_mode: str
    config_hash: str
    config: dict[str, Any]
    summary: dict[str, Any]
    design_hash: str = ""
    excluded: list[str] = field(default_factory=list)

    @property
    def root(self) -> Path:
        return self.path / "decision_study"

    @property
    def label(self) -> str:
        return f"{self.backbone}/s{self.seed}"


def _without(config: Mapping[str, Any], dotted: Sequence[str]) -> dict[str, Any]:
    out = json.loads(json.dumps(config))
    for key in dotted:
        node, parts = out, key.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return out


def design_hash(config: Mapping[str, Any], ignored: Sequence[str] = DESIGN_IGNORED) -> str:
    """The run's design: its config without the keys that name the backbone and the run."""
    return hashlib.sha256(json.dumps(_without(config, ignored), sort_keys=True).encode()).hexdigest()


def _differing_keys(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(set(a) | set(b))
        return [k for key in keys for k in _differing_keys(a.get(key), b.get(key), f"{prefix}{key}.")]
    return [] if a == b else [prefix.rstrip(".")]


def find_runs(root: Path) -> list[Run]:
    """Every Study 2 run directly under ``root`` (a ``decision_study/summary.json`` whose config has a
    ``study2`` section), sorted by backbone then seed."""
    runs = []
    for summary_path in sorted(root.glob("*/decision_study/summary.json")):
        path = summary_path.parent.parent
        used_path = path / "config_used.json"
        if not used_path.exists():
            continue
        used = _load(used_path)
        config = used.get("config") or {}
        if "study2" not in config:
            continue
        backbone = (used.get("backbone") or {}).get("name") or (config.get("model") or {}).get("backbone") or "?"
        runs.append(Run(path=path, backbone=str(backbone), seed=int(used.get("seed") or 0),
                        run_mode=str(used.get("run_mode")), config_hash=str(used.get("config_hash")),
                        config=config, summary=_load(summary_path)))
    return sorted(runs, key=lambda r: (r.backbone, r.seed))


def check_runs(runs: Sequence[Run], *, run_mode: str, ignored: Sequence[str] = DESIGN_IGNORED) -> dict[str, Any]:
    """D-033 rule 2: mark every run that may not enter the tables, with the reason."""
    for run in runs:
        run.design_hash = design_hash(run.config, ignored)
    designs: dict[str, int] = {}
    for run in runs:
        designs[run.design_hash] = designs.get(run.design_hash, 0) + 1
    reference = max(designs, key=lambda h: (designs[h], h)) if designs else None
    reference_run = next((r for r in runs if r.design_hash == reference), None)
    for run in runs:
        if run.run_mode != run_mode:
            run.excluded.append(f"run mode {run.run_mode}, not {run_mode}")
        if run.summary.get("failures"):
            run.excluded.append(f"{len(run.summary['failures'])} failure(s) recorded")
        if run.summary.get("skipped"):
            items = ", ".join(str(s.get("item", s)) for s in run.summary["skipped"])
            run.excluded.append(f"skipped by the time budget: {items}")
        if run.design_hash != reference and reference_run is not None:
            keys = _differing_keys(_without(run.config, ignored), _without(reference_run.config, ignored))
            run.excluded.append(f"design differs from the other runs at: {', '.join(keys[:8])}")
        registered = registered_seeds(run.config).get(run.backbone)
        if registered is not None and run.seed not in registered:
            run.excluded.append(f"seed {run.seed} is not registered for {run.backbone} (D-034)")
    for key in {(r.backbone, r.seed) for r in runs}:
        healthy = [r for r in runs if (r.backbone, r.seed) == key and not r.excluded]
        for run in healthy[1:]:
            run.excluded.append(f"duplicate of {healthy[0].path.name} (same backbone and seed)")

    def cell(backbone: str, seed: int) -> str:
        found = [r for r in runs if r.backbone == backbone and r.seed == seed]
        if not found:
            return "missing"
        kept = [r for r in found if not r.excluded]
        if kept:
            return "included" + (f" (+{len(found) - 1} excluded)" if len(found) > 1 else "")
        return "excluded: " + "; ".join(found[0].excluded)

    registration = registered_seeds(reference_run.config) if reference_run is not None else {}
    backbones = sorted({r.backbone for r in runs} | set(registration))
    seeds = sorted({int(s) for r in runs for s in ((r.config.get("experiment") or {}).get("seeds") or [])}
                   | {r.seed for r in runs} | {s for v in registration.values() for s in v})

    def expected(backbone: str, seed: int) -> str:
        if backbone in registration and seed not in registration[backbone]:
            found = [r for r in runs if r.backbone == backbone and r.seed == seed]
            return "not registered" + (f" ({len(found)} run(s) excluded)" if found else "")
        return cell(backbone, seed)

    grid = {b: {str(s): expected(b, s) for s in seeds} for b in backbones}
    return {"run_mode": run_mode, "design_hash": reference, "ignored_keys": list(ignored),
            "grid": grid, "expected_seeds": seeds, "registered_seeds": registration,
            "runs": [{"path": str(r.path), "backbone": r.backbone, "seed": r.seed, "config_hash": r.config_hash,
                      "design_hash": r.design_hash, "included": not r.excluded, "excluded": r.excluded}
                     for r in runs]}


def _by_backbone(runs: Sequence[Run]) -> dict[str, list[Run]]:
    out: dict[str, list[Run]] = {}
    for run in runs:
        out.setdefault(run.backbone, []).append(run)
    return out


def registered_seeds(config: Mapping[str, Any]) -> dict[str, list[int]]:
    """D-034: the seeds registered per backbone (empty when the config registers none)."""
    return {str(b): [int(s) for s in seeds]
            for b, seeds in ((config.get("study2") or {}).get("seeds_by_backbone") or {}).items()}


def federated_seeds(config: Mapping[str, Any]) -> list[int] | None:
    seeds = ((config.get("study2") or {}).get("federated") or {}).get("seeds")
    return None if seeds is None else [int(s) for s in seeds]


def min_seeds(n_registered: int | None) -> int:
    """D-033 rule 4 asks for 3 seeds; D-034 registers a backbone with fewer, whose comparisons then
    resample tasks within its seed(s).  The threshold follows the registration, never the runs that
    happened to finish, so a missing seed still refuses a 3-seed backbone's comparison."""
    return MIN_SEEDS if n_registered is None else max(1, min(MIN_SEEDS, n_registered))


def _agg(values: Sequence[float]) -> dict[str, Any] | None:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    out = aggregate_seeds(values).as_dict()
    if out["n"] == 1:
        out["note"] = "one run: no dispersion estimate"
    return out


# --------------------------------------------------------------------------------------
# Paired comparisons (FR-SR.4, FR-SR.5)
# --------------------------------------------------------------------------------------


def paired(name_a: str, name_b: str, a: Mapping[tuple[str, int], float], b: Mapping[tuple[str, int], float], *,
           resamples: int, tost_delta: float | None = None, min_seeds: int = MIN_SEEDS) -> dict[str, Any]:
    """``compare_arms`` at 95 %, plus TOST from the same resamples at 90 % when ``tost_delta`` is set.
    Below 3 registered seeds (D-034) the pairs are the tasks of that seed, and the result says so."""
    try:
        result = compare_arms(name_a, name_b, a, b, n_bootstrap=resamples, alpha=0.05, min_seeds=min_seeds).as_dict()
        if min_seeds < MIN_SEEDS:
            result["resampling"] = f"tasks within {min_seeds} registered seed(s) (D-034); no seed variance"
        if tost_delta is not None:
            ci90 = compare_arms(name_a, name_b, a, b, n_bootstrap=resamples, alpha=0.10, min_seeds=min_seeds)
            result["tost"] = {"delta": tost_delta, "ci90": [ci90.ci_low, ci90.ci_high],
                              "equivalent": -tost_delta < ci90.ci_low and ci90.ci_high < tost_delta}
        return result
    except InsufficientSeedsError as exc:
        return {"refused": str(exc), "n_pairs": len(set(a) & set(b))}


# --------------------------------------------------------------------------------------
# Phase 5 (FR-SR.3-5, FR-SR.8)
# --------------------------------------------------------------------------------------


def _payloads(run: Run) -> dict[str, dict[str, Any]]:
    return {p.stem.removeprefix("evaluation_"): _load(p) for p in sorted(run.root.glob("evaluation_*.json"))}


def _comparison(run: Run) -> dict[str, Any] | None:
    path = run.root / "policy_comparison.json"
    return _load(path) if path.exists() else None


def phase5_values(run: Run, payloads: Mapping[str, Mapping[str, Any]], *, cap: str, policy: str) -> dict[str, dict[str, float]]:
    """Per eligible task: the executed option's quality (TEST score / |CREATE's|), stored bytes and
    forgetting, for one policy at one cap."""
    comparison = _comparison(run) or {}
    out = {}
    for task in comparison.get("eligible_tasks") or []:
        payload = payloads.get(task)
        if payload is None or cap not in payload["policy_outcomes"]:
            continue
        row = payload["policy_outcomes"][cap]["policies"].get(policy) or {}
        if not row.get("measured") or row.get("executed") not in payload["options"]:
            continue
        option = payload["options"][row["executed"]]
        create = float(payload["options"]["CREATE"]["new_task_score"])
        scale = abs(create) if create else 1.0
        out[task] = {"quality": float(option["new_task_score"]) / scale, "bytes": float(option["stored_bytes"]),
                     "forgetting": float(row.get("forgetting") or 0.0)}
    return out


def _threshold(runs: Sequence[Run], backbone: str) -> int:
    registration = registered_seeds(runs[0].config) if runs else {}
    return min_seeds(len(registration[backbone]) if backbone in registration else None)


def phase5(runs: Sequence[Run], *, resamples: int) -> dict[str, Any]:
    by_backbone = _by_backbone(runs)
    tables: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    sensitivity: dict[str, Any] = {}
    pooled_values: dict[tuple[str, str], dict[tuple[str, int], dict[str, float]]] = {}
    for backbone, group in by_backbone.items():
        per_cap: dict[str, dict[str, dict[str, list[float]]]] = {}
        values: dict[tuple[str, str], dict[tuple[str, int], dict[str, float]]] = {}
        sens: dict[str, dict[str, dict[str, list[float]]]] = {}
        for run in group:
            comparison = _comparison(run)
            if comparison is None:
                continue
            payloads = _payloads(run)
            eligible = comparison.get("eligible_tasks") or []
            for cap, table in comparison.items():
                if not isinstance(table, dict) or not cap.startswith(("no_cap", "cap_")):
                    continue
                for policy, row in table.items():
                    cell = per_cap.setdefault(cap, {}).setdefault(policy, {})
                    for metric in PHASE5_METRICS:
                        if row.get(metric) is not None:
                            cell.setdefault(metric, []).append(float(row[metric]))
                    for task, v in phase5_values(run, payloads, cap=cap, policy=policy).items():
                        values.setdefault((cap, policy), {})[(task, run.seed)] = v
                        pooled_values.setdefault((cap, policy), {})[(f"{backbone}/{task}", run.seed)] = v
            for task in eligible:
                for margin, table in (payloads.get(task, {}).get("policy_outcomes_sensitivity") or {}).items():
                    for policy, row in table["policies"].items():
                        if row.get("measured"):
                            cell = sens.setdefault(margin, {}).setdefault(policy, {})
                            cell.setdefault(run.seed, []).append(
                                (1.0 if row.get("decision_correct") else 0.0, 1.0 if row.get("acceptable") else 0.0))
        tables[backbone] = {cap: {policy: {m: _agg(v) for m, v in cell.items()} for policy, cell in pols.items()}
                            for cap, pols in per_cap.items()}
        sensitivity[backbone] = {
            margin: {policy: {"decision_correct": _agg([_mean(c for c, _ in rows) for rows in by_seed.values()]),
                              "acceptable": _agg([_mean(a for _, a in rows) for rows in by_seed.values()])}
                     for policy, by_seed in pols.items()}
            for margin, pols in sens.items()}
        comparisons[backbone] = _phase5_comparisons(values, resamples=resamples,
                                                    min_seeds=_threshold(runs, backbone))
    comparisons["pooled_over_backbones"] = _phase5_comparisons(pooled_values, resamples=resamples)
    comparisons["pooled_over_backbones"]["note"] = "secondary (D-033 rule 5): pairs keyed by backbone and task"
    return {"tables": tables, "comparisons": comparisons, "sensitivity_margins": sensitivity,
            "scale": "quality = executed option's TEST score / |CREATE's TEST score| per (task, seed)"}


def _phase5_comparisons(values: Mapping[tuple[str, str], Mapping[tuple[str, int], Mapping[str, float]]], *,
                        resamples: int, min_seeds: int = MIN_SEEDS) -> dict[str, Any]:
    out: dict[str, Any] = {"primary": None, "secondary": {}}
    caps = sorted({cap for cap, _ in values})
    for cap in caps:
        mine = values.get((cap, PRIMARY))
        if not mine:
            continue
        for (other_cap, policy), theirs in sorted(values.items()):
            if other_cap != cap or policy == PRIMARY:
                continue
            pick = lambda d, k: {key: v[k] for key, v in d.items()}      # noqa: E731
            primary = cap == "no_cap" and policy == REFERENCE
            row = {"quality": paired(PRIMARY, policy, pick(mine, "quality"), pick(theirs, "quality"),
                                     resamples=resamples, tost_delta=TOST_DELTA if primary else None,
                                     min_seeds=min_seeds),
                   "bytes": paired(PRIMARY, policy, pick(mine, "bytes"), pick(theirs, "bytes"), resamples=resamples,
                                   min_seeds=min_seeds),
                   "forgetting": paired(PRIMARY, policy, pick(mine, "forgetting"), pick(theirs, "forgetting"),
                                        resamples=resamples, min_seeds=min_seeds)}
            if primary:
                out["primary"] = {"comparison": f"{PRIMARY} vs {REFERENCE}, no cap", **row}
            out["secondary"].setdefault(cap, {})[policy] = row
    return out


def _kind(option: str | None) -> str:
    return (option or "none").split(":")[0]


def fuse_grid(runs: Sequence[Run]) -> dict[str, Any]:
    """FR-SR.8: measured FUSE options by stratum, against the no-cap acceptability of each task."""
    out: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        per_stratum: dict[str, dict[str, Any]] = {}
        for run in group:
            comparison = _comparison(run)
            if comparison is None:
                continue
            criterion = float(((run.config.get("full_study") or {}).get("criteria") or {}).get("forgetting", 0.01))
            fallback = run.config.get("study2", {}).get("fuse_fallback") or {}
            under_fallback = bool(fallback.get("enabled")) and run.seed in (fallback.get("seeds") or [])
            eligible = set(comparison.get("eligible_tasks") or [])
            per_run: dict[str, dict[str, Any]] = {}
            for task, payload in _payloads(run).items():
                stratum = str(payload.get("kind") or "unknown")
                row = per_run.setdefault(stratum, {"tasks": 0, "not_eligible": 0, "fuse": 0, "acceptable": 0,
                                                   "harmful": 0, "designed": 0, "designed_acceptable": 0,
                                                   "designed_harmful": 0, "oracle": {}, "amaun_v2": {}})
                if task not in eligible:
                    row["not_eligible"] += 1
                    continue
                row["tasks"] += 1
                table = payload["policy_outcomes"]["no_cap"]
                designed = f"FUSE:{payload['related_to']}" if payload.get("related_to") else None
                for key in payload["options"]:
                    if not key.startswith("FUSE:") or key not in table["acceptability"]:
                        continue
                    verdict = table["acceptability"][key]
                    harmful = float(verdict.get("forgetting") or 0.0) > criterion
                    row["fuse"] += 1
                    row["acceptable"] += bool(verdict.get("acceptable"))
                    row["harmful"] += harmful
                    if key == designed:
                        row["designed"] += 1
                        row["designed_acceptable"] += bool(verdict.get("acceptable"))
                        row["designed_harmful"] += harmful
                oracle = _kind((table.get("oracle") or {}).get("option"))
                row["oracle"][oracle] = row["oracle"].get(oracle, 0) + 1
                choice = _kind((table["policies"].get(PRIMARY) or {}).get("executed"))
                row["amaun_v2"][choice] = row["amaun_v2"].get(choice, 0) + 1
            for stratum, row in per_run.items():
                cell = per_stratum.setdefault(stratum, {"runs": [], "fallback_seeds": []})
                cell["runs"].append(row)
                if under_fallback:
                    cell["fallback_seeds"].append(run.seed)
        out[backbone] = {}
        for stratum, cell in sorted(per_stratum.items()):
            rows = cell["runs"]
            share = lambda num, den: _agg([r[num] / r[den] for r in rows if r[den]])   # noqa: E731
            counts = lambda key: {k: sum(r[key].get(k, 0) for r in rows)             # noqa: E731
                                  for k in sorted({k for r in rows for k in r[key]})}
            out[backbone][stratum] = {
                "eligible_task_runs": sum(r["tasks"] for r in rows),
                "not_eligible_task_runs": sum(r["not_eligible"] for r in rows),
                "fuse_options_measured": sum(r["fuse"] for r in rows),
                "share_acceptable": share("acceptable", "fuse"), "share_harmful": share("harmful", "fuse"),
                "designed_host": {"measured": sum(r["designed"] for r in rows),
                                  "share_acceptable": share("designed_acceptable", "designed"),
                                  "share_harmful": share("designed_harmful", "designed")},
                "oracle_kind": counts("oracle"), "amaun_v2_kind": counts("amaun_v2"),
                "fallback_seeds": cell["fallback_seeds"],
            }
    return {"by_backbone": out, "note": ("eligible held-out tasks; harmful = a host's forgetting above the "
                                         "criterion; shares are mean +/- SD over seeds; measured options only")}


# --------------------------------------------------------------------------------------
# Decision attribution, reuse-gate draws, utility, repeatability, costs
# --------------------------------------------------------------------------------------


def attribution(runs: Sequence[Run]) -> dict[str, Any]:
    out: dict[str, dict[str, dict[str, int]]] = {}
    for run in runs:
        counts = decision_attribution(run.path)["counts"]
        target = out.setdefault(run.backbone, {})
        for name, sources in counts.items():
            for source, n in sources.items():
                target.setdefault(name, {})[source] = target.setdefault(name, {}).get(source, 0) + n
    return {"by_backbone": out, "note": "summed over seeds (B1)"}


def reuse_gate(runs: Sequence[Run]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        shares, agreement = [], []
        for run in group:
            draws = [p["reuse_gate_draws"] for p in _payloads(run).values() if p.get("reuse_gate_draws")]
            if not draws:
                continue
            shares.append(_mean(float(d.get("acceptable_share") or 0.0) for d in draws))
            agreement.append(_mean(
                1.0 if d.get("selection_frequency") and max(d["selection_frequency"], key=lambda k: (
                    d["selection_frequency"][k], k)) == d.get("main_decision") else 0.0 for d in draws))
        out[backbone] = {"acceptable_share": _agg(shares), "modal_choice_is_main_decision": _agg(agreement)}
    return out


def utility(runs: Sequence[Run]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        p3 = [r.summary.get("P3") or {} for r in group]
        p4 = [r.summary.get("P4") or {} for r in group]
        selected: dict[str, int] = {}
        for row in p4:
            if row.get("selected"):
                selected[row["selected"]] = selected.get(row["selected"], 0) + 1
        oof = [((row.get("candidates") or {}).get(row.get("selected")) or {}).get("oof_decision_accuracy")
               for row in p4]
        out[backbone] = {
            "supervision_pairs": _agg([r.get("n_pairs") for r in p3]),
            "beneficial_fraction": _agg([r.get("beneficial_fraction") for r in p3]),
            "fused_host_pairs": _agg([r.get("n_fused_host_pairs") for r in p3]),
            "fused_host_beneficial_fraction": _agg([r.get("fused_host_beneficial_fraction") for r in p3]),
            "selected_model": selected, "selected_oof_decision_accuracy": _agg(oof),
            "repeatability": {r.label: (r.summary.get("P7") or {}).get("verdict") for r in group},
        }
    return out


def costs(runs: Sequence[Run]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        actions: dict[str, dict[str, list[float]]] = {}
        for run in group:
            try:
                table = cost_table(run.path)["per_action"]
            except FileNotFoundError:
                continue
            for action, row in table.items():
                cell = actions.setdefault(action, {"mean_seconds": [], "peak_gib": []})
                cell["mean_seconds"].append(row["mean_seconds"])
                if row.get("peak_gib") is not None:
                    cell["peak_gib"].append(row["peak_gib"])
        phases = sorted({p for r in group for p in (r.summary.get("durations_seconds") or {})})
        out[backbone] = {
            "per_action": {a: {"mean_seconds": _agg(c["mean_seconds"]),
                               "peak_gib_max": max(c["peak_gib"]) if c["peak_gib"] else None}
                           for a, c in sorted(actions.items())},
            "hours_per_phase": {p: _agg([(r.summary.get("durations_seconds") or {}).get(p, 0.0) / 3600 for r in group])
                                for p in phases},
            "total_hours": _agg([float(r.summary.get("total_wall_seconds") or 0.0) / 3600 for r in group]),
        }
    return out


# --------------------------------------------------------------------------------------
# Streams (FR-SR.6)
# --------------------------------------------------------------------------------------


def _stream_files(run: Run) -> list[tuple[str, dict[str, Any]]]:
    orders = [o["name"] for o in ((run.config.get("study2") or {}).get("stream") or {}).get("orders") or []]
    out = []
    for path in sorted(run.root.glob("stream_*.json")):
        data = _load(path)
        stem = path.stem.removeprefix("stream_")
        order = data.get("order_name") or next((o for o in sorted(orders, key=len, reverse=True)
                                                if stem.startswith(o + "_")), None)
        if order is None:
            continue
        out.append((order, data))
    return out


def stream_arm(data: Mapping[str, Any]) -> str:
    return str(data.get("method") or data.get("policy"))


def streams(runs: Sequence[Run], *, resamples: int) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        cells: dict[tuple[str, str, str], dict[str, list[float]]] = {}
        finals: dict[tuple[str, str], dict[tuple[str, int], float]] = {}     # (cap, arm) on the random order
        scoring: dict[str, set[str]] = {}
        for run in group:
            for order, data in _stream_files(run):
                arm, cap = stream_arm(data), _cap_label(data.get("cap"))
                forgetting = list((data.get("forgetting") or {}).values())
                row = {"final_repository_bytes": data.get("final_repository_bytes"),
                       "final_repository_size": data.get("final_repository_size"),
                       "mean_final_score": data.get("mean_final_score"),
                       "mean_forgetting": _mean(forgetting), "max_forgetting": max(forgetting, default=None),
                       "training_seconds": data.get("training_seconds")}
                cell = cells.setdefault((order, cap, arm), {})
                for metric, value in row.items():
                    if value is not None:
                        cell.setdefault(metric, []).append(float(value))
                scoring.setdefault(order, set()).add(str(data.get("test_scoring", "unrecorded")))
                if order == "random":
                    for task, score in (data.get("final_scores") or {}).items():
                        finals.setdefault((cap, arm), {})[(task, run.seed)] = float(score)
        table: dict[str, Any] = {}
        for (order, cap, arm), cell in sorted(cells.items()):
            table.setdefault(order, {}).setdefault(cap, {})[arm] = {m: _agg(v) for m, v in cell.items()}
        tables[backbone] = {"orders": table, "test_scoring": {o: sorted(s) for o, s in scoring.items()}}
        comparisons[backbone] = _stream_comparisons(finals, resamples=resamples,
                                                    min_seeds=_threshold(runs, backbone))
    return {"tables": tables, "comparisons": comparisons,
            "scale": (f"(final score - other arm's) / |{REFERENCE}'s final score| per (task, seed), random order; "
                      "baselines (no cap) are compared with the no-cap arms")}


def _scaled(values: Mapping[tuple[str, int], float], reference: Mapping[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    return {key: v / (abs(reference[key]) if reference.get(key) else 1.0) for key, v in values.items()}


def _stream_comparisons(finals: Mapping[tuple[str, str], Mapping[tuple[str, int], float]], *, resamples: int,
                        min_seeds: int = MIN_SEEDS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    reference = finals.get(("no_cap", REFERENCE)) or {}
    for (cap, arm), mine in sorted(finals.items()):
        if arm != PRIMARY:
            continue
        for (other_cap, other), theirs in sorted(finals.items()):
            if other == PRIMARY or other_cap != cap:
                continue
            out.setdefault(cap, {})[other] = paired(PRIMARY, other, _scaled(mine, reference), _scaled(theirs, reference),
                                                    min_seeds=min_seeds,
                                                    resamples=resamples)
    return out


# --------------------------------------------------------------------------------------
# Federated (FR-SR.7)
# --------------------------------------------------------------------------------------


def federated(runs: Sequence[Run], *, resamples: int) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    registered = federated_seeds(runs[0].config) if runs else None
    threshold = min_seeds(len(registered) if registered is not None else None)
    for backbone, group in _by_backbone(runs).items():
        cells: dict[tuple[str, str], dict[str, list[float]]] = {}
        finals: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
        for run in group:
            summary = run.root / "federated_summary.json"
            if summary.exists() and _load(summary).get("failures"):
                failures[run.label] = _load(summary)["failures"]
            for path in sorted(run.root.glob("federated_*.json")):
                if path.name == "federated_summary.json":
                    continue
                data = _load(path)
                setting = data["setting"]
                name, arm = f"clients={setting['n_clients']} alpha={setting['alpha']}", str(setting["arm"])
                repository = list((data.get("repository_bytes") or {}).values())
                row = {"mean_final_score": data.get("mean_final_score"), "max_forgetting": data.get("max_forgetting"),
                       "upload_bytes_total": data.get("upload_bytes_total"),
                       "download_bytes_total": data.get("download_bytes_total"),
                       "mean_repository_bytes": _mean(repository)}
                cell = cells.setdefault((name, arm), {})
                for metric, value in row.items():
                    if value is not None:
                        cell.setdefault(metric, []).append(float(value))
                for client, scores in (data.get("final_scores") or {}).items():
                    for task, score in scores.items():
                        finals.setdefault((name, arm), {})[(f"{client}/{task}", run.seed)] = float(score)
        if not cells:
            continue
        table: dict[str, Any] = {}
        for (name, arm), cell in sorted(cells.items()):
            table.setdefault(name, {})[arm] = {m: _agg(v) for m, v in cell.items()}
        tables[backbone] = table
        out: dict[str, Any] = {}
        for (name, arm), mine in sorted(finals.items()):
            if arm != "gated":
                continue
            reference = finals.get((name, FEDERATED_REFERENCE)) or {}
            for other in ("fedavg_lora", FEDERATED_REFERENCE):
                if (name, other) in finals:
                    out.setdefault(name, {})[other] = paired("gated", other, _scaled(mine, reference),
                                                             _scaled(finals[(name, other)], reference),
                                                             resamples=resamples, min_seeds=threshold)
        comparisons[backbone] = out
    return {"tables": tables, "comparisons": comparisons, "failures": failures,
            "scale": f"(final score - other arm's) / |{FEDERATED_REFERENCE} arm's| per (client/task, seed)"}


# --------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------


def build_report(root: Path, *, run_mode: str, resamples: int = BOOTSTRAP,
                 ignored: Sequence[str] = DESIGN_IGNORED) -> dict[str, Any]:
    runs = find_runs(root)
    health = check_runs(runs, run_mode=run_mode, ignored=ignored)
    included = [r for r in runs if not r.excluded]
    report: dict[str, Any] = {
        "protocol": "D-033", "root": str(root), "run_mode": run_mode,
        "reportable": run_mode == "actual" and bool(included),
        "label": None if run_mode == "actual" else f"{run_mode} output: smoke test, not reportable",
        "bootstrap_resamples": resamples, "tost_delta": TOST_DELTA, "primary": f"{PRIMARY} vs {REFERENCE}, no cap",
        "runs": health,
    }
    sections: dict[str, Callable[[], Any]] = {
        "phase5": lambda: phase5(included, resamples=resamples),
        "fuse_grid": lambda: fuse_grid(included),
        "attribution": lambda: attribution(included),
        "reuse_gate": lambda: reuse_gate(included),
        "utility": lambda: utility(included),
        "streams": lambda: streams(included, resamples=resamples),
        "federated": lambda: federated(included, resamples=resamples),
        "costs": lambda: costs(included),
    }
    for name, section in sections.items():
        try:
            report[name] = section()
        except Exception as exc:          # one failing section never hides the others
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


def _fmt(cell: Mapping[str, Any] | None, scale: float = 1.0, digits: int = 3) -> str:
    if not cell:
        return "—"
    mean = cell["mean"] * scale
    if cell.get("std") is None:
        return f"{mean:.{digits}f} (1 run)"
    return f"{mean:.{digits}f} ± {cell['std'] * scale:.{digits}f} (n={cell['n']})"


def _fmt_cmp(row: Mapping[str, Any] | None, scale: float = 1.0, digits: int = 3) -> str:
    if not row:
        return "—"
    if "refused" in row:
        return f"refused ({row['n_pairs']} pairs, < 3 seeds)"
    return (f"{row['mean_difference'] * scale:+.{digits}f} [{row['ci_low'] * scale:+.{digits}f}, "
            f"{row['ci_high'] * scale:+.{digits}f}], d={row['effect_size_d']:.2f}, n={row['n_pairs']}")


MB = 1 / 2**20


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Study 2 report (D-033)", ""]
    if report.get("label"):
        lines += [f"**{report['label']}**", ""]
    lines += [f"Root: `{report['root']}`; bootstrap {report['bootstrap_resamples']} resamples; "
              f"primary: {report['primary']}, TOST ±{report['tost_delta']}.", "", "## Runs", ""]
    grid = report["runs"]["grid"]
    seeds = report["runs"]["expected_seeds"]
    lines += ["| Backbone | " + " | ".join(f"s{s}" for s in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for backbone, row in grid.items():
        lines.append(f"| {backbone} | " + " | ".join(row.get(str(s), "missing") for s in seeds) + " |")
    phase = report.get("phase5") or {}
    if "comparisons" in phase:
        lines += ["", "## Primary: amaun_v2 vs always_separate, no cap", "",
                  "| Backbone | Quality Δ (share of CREATE) [95 % CI] | TOST 90 % CI | Equivalent (±0.02) | Bytes Δ (MB) [95 % CI] |",
                  "|---|---|---|---|---|"]
        for backbone, comp in phase["comparisons"].items():
            primary = comp.get("primary") or {}
            quality = primary.get("quality") or {}
            tost = quality.get("tost") or {}
            ci90 = tost.get("ci90")
            lines.append(f"| {backbone} | {_fmt_cmp(quality)} | "
                         f"{'—' if not ci90 else f'[{ci90[0]:+.3f}, {ci90[1]:+.3f}]'} | "
                         f"{tost.get('equivalent', '—')} | {_fmt_cmp(primary.get('bytes'), MB, 1)} |")
        for backbone, caps in phase.get("tables", {}).items():
            for cap, policies in caps.items():
                lines += ["", f"## Phase 5 policies — {backbone}, {cap}", "",
                          "| Policy | Decision correct | Acceptable | Regret vs oracle | Cost excess (MB) | Mean forgetting |",
                          "|---|---|---|---|---|---|"]
                for policy, cell in policies.items():
                    lines.append(f"| {policy} | {_fmt(cell.get('decision_correct'))} | {_fmt(cell.get('acceptable'))} | "
                                 f"{_fmt(cell.get('mean_regret_vs_oracle'))} | "
                                 f"{_fmt(cell.get('mean_cost_excess_bytes'), MB, 1)} | {_fmt(cell.get('mean_forgetting'))} |")
    grid_fuse = (report.get("fuse_grid") or {}).get("by_backbone") or {}
    if grid_fuse:
        lines += ["", "## FUSE grid by stratum (eligible tasks, no cap)", "",
                  "| Backbone | Stratum | FUSE measured | Acceptable | Harmful | Designed host acceptable | Designed host harmful | Oracle | amaun_v2 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for backbone, strata in grid_fuse.items():
            for stratum, row in strata.items():
                lines.append(f"| {backbone} | {stratum} | {row['fuse_options_measured']} | {_fmt(row['share_acceptable'])} | "
                             f"{_fmt(row['share_harmful'])} | {_fmt(row['designed_host']['share_acceptable'])} | "
                             f"{_fmt(row['designed_host']['share_harmful'])} | {row['oracle_kind']} | {row['amaun_v2_kind']} |")
    stream = report.get("streams") or {}
    for backbone, data in (stream.get("tables") or {}).items():
        for order, caps in data["orders"].items():
            for cap, arms in caps.items():
                comp = ((stream.get("comparisons") or {}).get(backbone) or {}).get(cap) or {}
                lines += ["", f"## Stream — {backbone}, order {order}, {cap}", "",
                          "| Arm | Final MB | Mean final score | Mean forgetting | amaun_v2 − arm (random order) |",
                          "|---|---|---|---|---|"]
                for arm, cell in arms.items():
                    lines.append(f"| {arm} | {_fmt(cell.get('final_repository_bytes'), MB, 1)} | "
                                 f"{_fmt(cell.get('mean_final_score'))} | {_fmt(cell.get('mean_forgetting'))} | "
                                 f"{_fmt_cmp(comp.get(arm)) if order == 'random' else '—'} |")
    fed = report.get("federated") or {}
    for backbone, settings in (fed.get("tables") or {}).items():
        for name, arms in settings.items():
            comp = ((fed.get("comparisons") or {}).get(backbone) or {}).get(name) or {}
            lines += ["", f"## Federated — {backbone}, {name}", "",
                      "| Arm | Mean final score | Max forgetting | Upload MB | Download MB | gated − arm |",
                      "|---|---|---|---|---|---|"]
            for arm, cell in arms.items():
                lines.append(f"| {arm} | {_fmt(cell.get('mean_final_score'))} | {_fmt(cell.get('max_forgetting'))} | "
                             f"{_fmt(cell.get('upload_bytes_total'), MB, 1)} | {_fmt(cell.get('download_bytes_total'), MB, 1)} | "
                             f"{_fmt_cmp(comp.get(arm))} |")
    errors = [f"- {name}: {value['error']}" for name, value in report.items()
              if isinstance(value, dict) and "error" in value]
    if errors:
        lines += ["", "## Sections that failed", "", *errors]
    return "\n".join(lines) + "\n"
