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
difference of 0.01 is 1 % of CREATE on every metric; for an interval-scale metric (ELI5) it is a share of
CREATE's gain over zero-shot (D-037).  Stream and federated scores are scaled the same way by the
reference arm that keeps one adapter per task (``always_separate``; ``none``).  The pooled row weights
backbones equally and needs 3 seeds on each; federated pairs are resampled by task (D-037).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from amaun.analysis.reanalysis import cost_table, decision_attribution, task_scale
from amaun.continual import study_criteria as criteria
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
        # A run that stopped before Phase 7 (aborted by the preflight or the time budget, or still
        # running) has no complete result, whatever its failure list says (review 3.2).
        if run.summary.get("aborted"):
            run.excluded.append(f"aborted: {run.summary['aborted']}")
        elif "P7" not in run.summary:
            run.excluded.append("unfinished: the summary has no Phase 7")
        if run.run_mode != run_mode:
            run.excluded.append(f"run mode {run.run_mode}, not {run_mode}")
        if run.summary.get("failures"):
            run.excluded.append(f"{len(run.summary['failures'])} failure(s) recorded")
        if run.summary.get("skipped"):
            items = ", ".join(str(s.get("item", s)) for s in run.summary["skipped"])
            run.excluded.append(f"skipped by the time budget: {items}")
        registered = registered_seeds(run.config).get(run.backbone)
        if registered is not None and run.seed not in registered:
            run.excluded.append(f"seed {run.seed} is not registered for {run.backbone} (D-034)")
    # Only otherwise-valid runs vote on the design the others must match.
    voters = [r for r in runs if not r.excluded] or list(runs)
    designs: dict[str, int] = {}
    for run in voters:
        designs[run.design_hash] = designs.get(run.design_hash, 0) + 1
    reference = max(designs, key=lambda h: (designs[h], h)) if designs else None
    reference_run = next((r for r in voters if r.design_hash == reference), None)
    for run in runs:
        if run.design_hash != reference and reference_run is not None:
            keys = _differing_keys(_without(run.config, ignored), _without(reference_run.config, ignored))
            run.excluded.append(f"design differs from the other runs at: {', '.join(keys[:8])}")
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
           resamples: int, tost_delta: float | None = None, min_seeds: int = MIN_SEEDS,
           cluster_of: Callable[[tuple[str, int]], Any] | None = None,
           stratum_of: Callable[[tuple[str, int]], Any] | None = None) -> dict[str, Any]:
    """``compare_arms`` at 95 %, plus TOST from the same resamples at 90 % when ``tost_delta`` is set.
    Below 3 registered seeds (D-034) the pairs are the tasks of that seed, and the result says so.
    ``cluster_of`` / ``stratum_of``: see :func:`compare_arms` (D-037)."""
    extra = {"cluster_of": cluster_of, "stratum_of": stratum_of}
    try:
        result = compare_arms(name_a, name_b, a, b, n_bootstrap=resamples, alpha=0.05, min_seeds=min_seeds,
                              **extra).as_dict()
        if min_seeds < MIN_SEEDS:
            result["resampling"] = f"tasks within {min_seeds} registered seed(s) (D-034); no seed variance"
        if tost_delta is not None:
            ci90 = compare_arms(name_a, name_b, a, b, n_bootstrap=resamples, alpha=0.10, min_seeds=min_seeds, **extra)
            result["tost"] = {"delta": tost_delta, "ci90": [ci90.ci_low, ci90.ci_high],
                              "equivalent": -tost_delta < ci90.ci_low and ci90.ci_high < tost_delta}
        return result
    except (InsufficientSeedsError, ValueError) as exc:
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
    """Per eligible task: the executed option's quality in units of CREATE's (TEST score / |CREATE's|;
    for an interval-scale metric, the share of CREATE's gain over zero-shot, D-027 / D-037), stored
    bytes and forgetting, for one policy at one cap."""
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
        offset, scale = task_scale(payload)
        out[task] = {"quality": (float(option["new_task_score"]) - offset) / scale,
                     "bytes": float(option["stored_bytes"]), "forgetting": float(row.get("forgetting") or 0.0)}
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
    comparisons["pooled_over_backbones"] = pooled_comparison(pooled_values, resamples=resamples)
    return {"tables": tables, "comparisons": comparisons, "sensitivity_margins": sensitivity,
            "scale": "quality = executed option's TEST score / |CREATE's TEST score| per (task, seed)"}


def pooled_comparison(values: Mapping[tuple[str, str], Mapping[tuple[str, int], Mapping[str, float]]], *,
                      resamples: int) -> dict[str, Any]:
    """The secondary pooled row (D-033 rule 5, D-037): every backbone weighted equally (a stratified
    bootstrap, so Qwen's three seeds do not carry three times the weight), and D-034's rule that the
    pooled row keeps the 3-seed threshold applied per backbone -- one backbone's three seeds no longer
    lift the gate for backbones run with one."""
    seeds: dict[str, set[int]] = {}
    for table in values.values():
        for name, seed in table:
            seeds.setdefault(name.split("/", 1)[0], set()).add(seed)
    short = {b: sorted(v) for b, v in sorted(seeds.items()) if len(v) < MIN_SEEDS}
    if short:
        return {"refused": (f"D-034: the pooled row keeps the {MIN_SEEDS}-seed rule on every backbone it pools; "
                            f"{', '.join(f'{b} has seeds {v}' for b, v in short.items())}"),
                "seeds_by_backbone": {b: sorted(v) for b, v in sorted(seeds.items())}}
    out = _phase5_comparisons(values, resamples=resamples, stratum_of=lambda key: key[0].split("/", 1)[0])
    out["note"] = "secondary (D-033 rule 5): backbones weighted equally, pairs resampled within each (D-037)"
    return out


def _phase5_comparisons(values: Mapping[tuple[str, str], Mapping[tuple[str, int], Mapping[str, float]]], *,
                        resamples: int, min_seeds: int = MIN_SEEDS,
                        stratum_of: Callable[[tuple[str, int]], Any] | None = None) -> dict[str, Any]:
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
                                     min_seeds=min_seeds, stratum_of=stratum_of),
                   "bytes": paired(PRIMARY, policy, pick(mine, "bytes"), pick(theirs, "bytes"), resamples=resamples,
                                   min_seeds=min_seeds, stratum_of=stratum_of),
                   "forgetting": paired(PRIMARY, policy, pick(mine, "forgetting"), pick(theirs, "forgetting"),
                                        resamples=resamples, min_seeds=min_seeds, stratum_of=stratum_of)}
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
                    harmful = not criteria.at_most(float(verdict.get("forgetting") or 0.0), criterion)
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
            eligible = set((_comparison(run) or {}).get("eligible_tasks") or ())
            draws = [p["reuse_gate_draws"] for t, p in _payloads(run).items()
                     if p.get("reuse_gate_draws") and (not eligible or t in eligible)]
            if not draws:
                continue
            measured_shares = [float(d["acceptable_share"]) for d in draws if d.get("acceptable_share") is not None]
            if measured_shares:
                shares.append(_mean(measured_shares))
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
        nested = [_nested(r) for r in group]
        out[backbone] = {
            "supervision_pairs": _agg([r.get("n_pairs") for r in p3]),
            "beneficial_fraction": _agg([r.get("beneficial_fraction") for r in p3]),
            "fused_host_pairs": _agg([r.get("n_fused_host_pairs") for r in p3]),
            "fused_host_beneficial_fraction": _agg([r.get("fused_host_beneficial_fraction") for r in p3]),
            "selected_model": selected, "selected_oof_decision_accuracy": _agg(oof),
            # C5 (R1-3, R3-2): the whole selection inside each outer both-roles fold -- unbiased, unlike
            # the selected model's out-of-fold accuracy above.
            "nested_thresholded_decision_accuracy": _agg([n.get("thresholded_decision_accuracy") for n in nested if n]),
            "nested_fuse_rate": _agg([n.get("fuse_rate") for n in nested if n]),
            "nested_holdout": sorted({str(n.get("holdout")) for n in nested if n}),
            "repeatability": {r.label: (r.summary.get("P7") or {}).get("verdict") for r in group},
        }
    return out


def _nested(run: Run) -> dict[str, Any] | None:
    path = run.root / "utility_supervision.json"
    if not path.exists():
        return None
    return ((_load(path).get("revised_utility_models") or {}).get("nested_evaluation")) or None


def _phase_hours(run: Run) -> dict[str, float]:
    """Hours per phase over every session of the run (review 3.3): the checkpoint's cumulative
    ``projected_vs_actual_hours``; ``durations_seconds`` (this session only, in runs written before
    D-037) only where that is missing."""
    actual = {p: (v or {}).get("actual") for p, v in (run.summary.get("projected_vs_actual_hours") or {}).items()}
    out = {p: float(h) for p, h in actual.items() if h}
    for phase, seconds in (run.summary.get("durations_seconds") or {}).items():
        out.setdefault(phase, float(seconds) / 3600)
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
        hours = {r.label: _phase_hours(r) for r in group}
        phases = sorted({p for per in hours.values() for p in per})
        out[backbone] = {
            "per_action": {a: {"mean_seconds": _agg(c["mean_seconds"]),
                               "peak_gib_max": max(c["peak_gib"]) if c["peak_gib"] else None}
                           for a, c in sorted(actions.items())},
            "hours_per_phase": {p: _agg([hours[r.label][p] for r in group if p in hours[r.label]]) for p in phases},
            "projected_hours_per_phase": {p: _agg([((r.summary.get("projected_vs_actual_hours") or {}).get(p) or {})
                                                   .get("projected") for r in group]) for p in phases},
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
        zero_shot: dict[tuple[str, int], float] = {}                           # interval-scale tasks (D-027)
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
                    for task, score in (data.get("zero_shot_scores") or {}).items():
                        zero_shot[(task, run.seed)] = float(score)
        table: dict[str, Any] = {}
        for (order, cap, arm), cell in sorted(cells.items()):
            table.setdefault(order, {}).setdefault(cap, {})[arm] = {m: _agg(v) for m, v in cell.items()}
        tables[backbone] = {"orders": table, "test_scoring": {o: sorted(s) for o, s in scoring.items()}}
        comparisons[backbone] = _stream_comparisons(finals, resamples=resamples,
                                                    min_seeds=_threshold(runs, backbone), zero_shot=zero_shot)
    return {"tables": tables, "comparisons": comparisons,
            "scale": (f"(final score - other arm's) / |{REFERENCE}'s final score| per (task, seed), random order; "
                      f"for an interval-scale metric / ({REFERENCE}'s gain over the zero-shot score) (D-037); "
                      "baselines (no cap) are compared with the no-cap arms")}


def _scaled(values: Mapping[tuple[str, int], float], reference: Mapping[tuple[str, int], float],
            zero_shot: Mapping[tuple[str, int], float] | None = None) -> dict[tuple[str, int], float]:
    """Scores in units of the reference arm's: ``v / |reference|``, or for an interval-scale task
    (``zero_shot`` given for it) ``(v - zero-shot) / (reference - zero-shot)`` -- dividing rescaled
    BERTScore by a reference near 0 magnified ELI5 10-100x in the pooled mean (review 2.3).

    An interval-scale task whose reference arm did not beat zero-shot (``reference - zero-shot
    <= 0``: Qwen's ELI5) has no gain to scale by, so it is left out of the pooled comparison
    rather than divided by ``|reference|`` (~5x on a rescaled BERTScore near 0.19; D-039)."""
    out = {}
    for key, v in values.items():
        ref, zs = reference.get(key), (zero_shot or {}).get(key)
        if zs is not None:
            if ref is not None and ref - zs > 0:
                out[key] = (v - zs) / (ref - zs)
            continue
        out[key] = v / (abs(ref) if ref else 1.0)
    return out


def _stream_comparisons(finals: Mapping[tuple[str, str], Mapping[tuple[str, int], float]], *, resamples: int,
                        min_seeds: int = MIN_SEEDS,
                        zero_shot: Mapping[tuple[str, int], float] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    reference = finals.get(("no_cap", REFERENCE)) or {}
    for (cap, arm), mine in sorted(finals.items()):
        if arm != PRIMARY:
            continue
        for (other_cap, other), theirs in sorted(finals.items()):
            if other == PRIMARY or other_cap != cap:
                continue
            out.setdefault(cap, {})[other] = paired(PRIMARY, other, _scaled(mine, reference, zero_shot),
                                                    _scaled(theirs, reference, zero_shot),
                                                    min_seeds=min_seeds, resamples=resamples)
    return out


def compression(runs: Sequence[Run]) -> dict[str, Any]:
    """R3-6 / R3-9: every compression event of every stream (a COMPRESS, or a FUSE taken at the cap),
    with the affected tasks' scores right before, right after and at the end of the stream, and their
    retention of the score before (a share of the gain over zero-shot for an interval-scale task)."""
    out: dict[str, Any] = {}
    for backbone, group in _by_backbone(runs).items():
        rows: dict[str, list[dict[str, Any]]] = {}
        for run in group:
            for order, data in _stream_files(run):
                events = data.get("compression_events") or []
                if not events:
                    continue
                zero = data.get("zero_shot_scores") or {}
                name = f"{order} / {stream_arm(data)} / {_cap_label(data.get('cap'))}"
                for event in events:
                    before = event.get("scores_before") or {}
                    after = event.get("scores_after") or {}
                    end = event.get("scores_at_end") or {}
                    tasks = [t for t in event.get("affected_tasks") or [] if before.get(t) is not None]
                    retain = lambda post, t: criteria.task_retention(post, before[t], zero.get(t))   # noqa: E731
                    rows.setdefault(name, []).append({
                        "seed": run.seed, "step": event.get("step"), "kind": event.get("kind", criteria.COMPRESS),
                        "kept": event.get("kept"), "merged": event.get("merged"),
                        "arriving_task": event.get("arriving_task"), "affected_tasks": event.get("affected_tasks"),
                        "scores_before": before, "scores_after": after, "scores_at_end": end,
                        "retention_after": _mean(retain(after[t], t) for t in tasks if t in after),
                        "retention_at_end": _mean(retain(end[t], t) for t in tasks if t in end),
                        "fusion_wall_seconds": event.get("fusion_wall_seconds")})
        out[backbone] = {name: {"n_events": len(events), "events": events,
                                "mean_retention_after": _mean(e["retention_after"] for e in events
                                                              if e["retention_after"] is not None),
                                "mean_retention_at_end": _mean(e["retention_at_end"] for e in events
                                                               if e["retention_at_end"] is not None)}
                         for name, events in sorted(rows.items())}
    return {"by_backbone": out, "note": ("retention = affected task's score / its score before the event (share of the "
                                         "gain over zero-shot for an interval-scale task), right after the event and "
                                         "at the end of the stream")}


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
                    # The clients of a setting are scored on each task's one shared TEST set: pairs of one
                    # task are resampled together, not as independent observations (D-037).
                    out.setdefault(name, {})[other] = paired("gated", other, _scaled(mine, reference),
                                                             _scaled(finals[(name, other)], reference),
                                                             resamples=resamples, min_seeds=threshold,
                                                             cluster_of=lambda key: key[0].split("/", 1)[1])
        comparisons[backbone] = out
    return {"tables": tables, "comparisons": comparisons, "failures": failures,
            "scale": f"(final score - other arm's) / |{FEDERATED_REFERENCE} arm's| per (client/task, seed); "
                     "bootstrap resamples tasks (each with all its clients and seeds)"}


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
        "compression": lambda: compression(included),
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
        pairs = f"{row['n_pairs']} pairs, " if "n_pairs" in row else ""
        return f"refused ({pairs}{row['refused']})"
    return (f"{row['mean_difference'] * scale:+.{digits}f} [{row['ci_low'] * scale:+.{digits}f}, "
            f"{row['ci_high'] * scale:+.{digits}f}], d={row['effect_size_d']:.2f}, n={row['n_pairs']}")


MB = 1 / 2**20


def _num(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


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
            if "refused" in comp:
                lines.append(f"| {backbone} | refused ({comp['refused']}) | — | — | — |")
                continue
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
                          "| Arm | Final MB | Mean final score | Mean forgetting | Training h | amaun_v2 − arm (random order) |",
                          "|---|---|---|---|---|---|"]
                for arm, cell in arms.items():
                    lines.append(f"| {arm} | {_fmt(cell.get('final_repository_bytes'), MB, 1)} | "
                                 f"{_fmt(cell.get('mean_final_score'))} | {_fmt(cell.get('mean_forgetting'))} | "
                                 f"{_fmt(cell.get('training_seconds'), 1 / 3600, 2)} | "
                                 f"{_fmt_cmp(comp.get(arm)) if order == 'random' else '—'} |")
    events = (report.get("compression") or {}).get("by_backbone") or {}
    for backbone, streams_ in events.items():
        for name, data in streams_.items():
            lines += ["", f"## Compression events — {backbone}, {name}", "",
                      f"{data['n_events']} event(s); mean retention of the affected tasks right after "
                      f"{_num(data['mean_retention_after'])}, at the end {_num(data['mean_retention_at_end'])}.", "",
                      "| Seed | Step | Kind | Kept | Merged / arriving | Affected tasks | Retention after | Retention at end |",
                      "|---|---|---|---|---|---|---|---|"]
            for e in data["events"]:
                lines.append(f"| {e['seed']} | {e['step']} | {e['kind']} | {e['kept']} | "
                             f"{e['merged']} / {e['arriving_task']} | {', '.join(e['affected_tasks'] or [])} | "
                             f"{_num(e['retention_after'])} | {_num(e['retention_at_end'])} |")
    utility_rows = report.get("utility") or {}
    if utility_rows and "error" not in utility_rows:
        lines += ["", "## Utility model", "",
                  "| Backbone | Selected | OOF decision accuracy (selected model) | Nested both-roles accuracy (unbiased) | Nested FUSE rate |",
                  "|---|---|---|---|---|"]
        for backbone, row in utility_rows.items():
            lines.append(f"| {backbone} | {row.get('selected_model')} | {_fmt(row.get('selected_oof_decision_accuracy'))} | "
                         f"{_fmt(row.get('nested_thresholded_decision_accuracy'))} | {_fmt(row.get('nested_fuse_rate'))} |")
    cost_rows = report.get("costs") or {}
    if cost_rows and "error" not in cost_rows:
        for backbone, row in cost_rows.items():
            lines += ["", f"## Wall time and memory — {backbone}", "", "| Phase | Hours | Projected hours |", "|---|---|---|"]
            for phase, cell in row.get("hours_per_phase", {}).items():
                lines.append(f"| {phase} | {_fmt(cell, digits=2)} | "
                             f"{_fmt((row.get('projected_hours_per_phase') or {}).get(phase), digits=2)} |")
            lines += ["", "| Action | Mean seconds | Peak GiB |", "|---|---|---|"]
            for action, cell in row.get("per_action", {}).items():
                peak = cell.get("peak_gib_max")
                lines.append(f"| {action} | {_fmt(cell.get('mean_seconds'), digits=1)} | "
                             f"{'—' if peak is None else f'{peak:.1f}'} |")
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
