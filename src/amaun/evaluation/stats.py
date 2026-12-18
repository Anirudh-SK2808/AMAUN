"""M12 -- statistics for comparing arms (D-012, falsification question 12).

Neither source document specifies a seed count or a significance test, yet a "gain" reported
from one seed is not evidence.  This module makes that mechanical:

- :func:`aggregate_seeds` returns mean +/- std and refuses to report a std from one seed.
- :func:`compare_arms` raises :class:`InsufficientSeedsError` below the configured minimum,
  so a single-seed difference cannot be presented as a result.
- The test is a **paired bootstrap over per-task scores**, pairing by ``(task, seed)``.
  Pairing matters: tasks differ enormously in difficulty, so an unpaired test would be
  dominated by between-task variance and would have almost no power.
- An effect size (Cohen's d on the paired differences) is always returned next to any
  p-value, because a p-value alone says nothing about magnitude.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Hashable, Mapping, Sequence

from amaun.errors import InsufficientSeedsError

# D-012 recommendation: >= 3 seeds for any reported arm.
MIN_SEEDS_FOR_COMPARISON = 3


@dataclass
class SeedAggregate:
    mean: float
    std: float | None
    n: int
    values: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {"mean": self.mean, "std": self.std, "n": self.n, "values": list(self.values)}

    def format(self) -> str:
        if self.std is None:
            return f"{self.mean:.4f} (n=1, no dispersion estimate)"
        return f"{self.mean:.4f} +/- {self.std:.4f} (n={self.n})"


def aggregate_seeds(values: Sequence[float]) -> SeedAggregate:
    if not values:
        raise InsufficientSeedsError("cannot aggregate zero values")
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return SeedAggregate(mean=mean, std=None, n=1, values=list(values))
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)   # sample std
    return SeedAggregate(mean=mean, std=math.sqrt(variance), n=n, values=list(values))


@dataclass
class ComparisonResult:
    arm_a: str
    arm_b: str
    mean_difference: float
    ci_low: float
    ci_high: float
    p_value: float
    effect_size_d: float
    n_pairs: int
    n_seeds: int
    bootstrap_samples: int
    significant: bool
    interpretation: str
    #: What one bootstrap draw resamples: ``pairs`` (D-012), ``clusters`` (pairs sharing a cluster move
    #: together) and/or ``strata`` (each stratum resampled on its own, strata weighted equally).
    bootstrap_unit: str = "pairs"
    n_clusters: int | None = None

    def as_dict(self) -> dict[str, object]:
        from dataclasses import asdict

        return asdict(self)


def _paired_values(
    a: Mapping[tuple[str, int], float], b: Mapping[tuple[str, int], float]
) -> tuple[list[float], set[int]]:
    keys = sorted(set(a) & set(b))
    return [a[key] - b[key] for key in keys], {key[1] for key in keys}


def compare_arms(
    arm_a: str,
    arm_b: str,
    scores_a: Mapping[tuple[str, int], float],
    scores_b: Mapping[tuple[str, int], float],
    *,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    min_seeds: int = MIN_SEEDS_FOR_COMPARISON,
    cluster_of: Callable[[tuple[str, int]], Hashable] | None = None,
    stratum_of: Callable[[tuple[str, int]], Hashable] | None = None,
) -> ComparisonResult:
    """Paired bootstrap comparison. Keys are ``(task_id, seed)``.

    Returns the mean difference ``a - b``, a percentile CI, a two-sided bootstrap p-value,
    and Cohen's d on the paired differences.

    ``cluster_of`` (key -> cluster): pairs of one cluster are resampled together -- e.g. the clients
    of a federated setting scored on one task's shared TEST set, which are not independent.
    ``stratum_of`` (key -> stratum): the difference is the equal-weight mean of the strata's mean
    differences, each stratum resampled on its own -- e.g. backbones, so one with three times the
    pairs does not carry three times the weight.  Neither given: D-012's pair bootstrap, unchanged.
    A non-finite difference is refused (``ValueError``): NaN compares false with everything, so it
    would have read as significant with the smallest possible p-value.
    """
    differences, seeds = _paired_values(scores_a, scores_b)
    if not differences:
        raise InsufficientSeedsError(f"no (task, seed) pairs shared by '{arm_a}' and '{arm_b}'")
    if any(not math.isfinite(d) for d in differences):
        bad = sum(1 for d in differences if not math.isfinite(d))
        raise ValueError(f"{bad} of {len(differences)} paired differences of '{arm_a}' vs '{arm_b}' are not finite")
    if len(seeds) < min_seeds:
        raise InsufficientSeedsError(
            f"refusing to compare '{arm_a}' with '{arm_b}': only {len(seeds)} seed(s) present, "
            f"minimum is {min_seeds}. A difference from fewer seeds cannot be distinguished "
            f"from run-to-run noise (docs/decision_register.md D-012)."
        )

    rng = random.Random(seed)
    n = len(differences)
    bootstrap_unit, n_clusters = "pairs", None
    if cluster_of is None and stratum_of is None:
        observed = sum(differences) / len(differences)
        resampled_means = []
        for _ in range(n_bootstrap):
            sample = [differences[rng.randrange(n)] for _ in range(n)]
            resampled_means.append(sum(sample) / n)
    else:
        keys = sorted(set(scores_a) & set(scores_b))
        strata: dict[Hashable, dict[Hashable, list[float]]] = {}
        for key in keys:
            stratum = stratum_of(key) if stratum_of is not None else None
            unit = cluster_of(key) if cluster_of is not None else key
            strata.setdefault(stratum, {}).setdefault(unit, []).append(scores_a[key] - scores_b[key])
        units = {s: list(u.values()) for s, u in sorted(strata.items(), key=lambda kv: str(kv[0]))}
        n_clusters = sum(len(u) for u in units.values())
        bootstrap_unit = "+".join(part for part, on in (("clusters", cluster_of is not None),
                                                    ("strata", stratum_of is not None)) if on)

        def stratum_mean(groups: Sequence[list[float]]) -> float:
            return sum(sum(g) for g in groups) / sum(len(g) for g in groups)

        observed = sum(stratum_mean(groups) for groups in units.values()) / len(units)
        resampled_means = []
        for _ in range(n_bootstrap):
            total = 0.0
            for groups in units.values():
                total += stratum_mean([groups[rng.randrange(len(groups))] for _ in groups])
            resampled_means.append(total / len(units))
    resampled_means.sort()

    low_index = int((alpha / 2) * n_bootstrap)
    high_index = min(n_bootstrap - 1, int((1 - alpha / 2) * n_bootstrap))
    ci_low, ci_high = resampled_means[low_index], resampled_means[high_index]

    # Two-sided p-value: proportion of centred resamples at least as extreme as observed.
    centred = [m - observed for m in resampled_means]
    extreme = sum(1 for value in centred if abs(value) >= abs(observed))
    p_value = (extreme + 1) / (n_bootstrap + 1)

    mean_difference = observed
    if n > 1:
        variance = sum((d - mean_difference) ** 2 for d in differences) / (n - 1)
        std = math.sqrt(variance)
        effect = mean_difference / std if std > 0 else 0.0
    else:
        effect = 0.0

    significant = not (ci_low <= 0.0 <= ci_high)
    if significant:
        direction = "higher" if mean_difference > 0 else "lower"
        interpretation = (
            f"'{arm_a}' scores {abs(mean_difference):.4f} {direction} than '{arm_b}' "
            f"(95% CI [{ci_low:.4f}, {ci_high:.4f}], d={effect:.3f}, {len(seeds)} seeds)"
        )
    else:
        interpretation = (
            f"no difference distinguishable from noise: CI [{ci_low:.4f}, {ci_high:.4f}] "
            f"contains zero ({len(seeds)} seeds, {n} paired observations)"
        )

    return ComparisonResult(
        arm_a=arm_a,
        arm_b=arm_b,
        mean_difference=mean_difference,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        effect_size_d=effect,
        n_pairs=n,
        n_seeds=len(seeds),
        bootstrap_samples=n_bootstrap,
        significant=significant,
        interpretation=interpretation,
        bootstrap_unit=bootstrap_unit,
        n_clusters=n_clusters,
    )
