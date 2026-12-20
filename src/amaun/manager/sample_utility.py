"""D-042 -- AMAUN's fuse step from a sample of each fused host.

The registered utility network predicts a fusion's outcome from features computed before fusing.  In
Study 2 it could not tell fragile hosts from robust ones (D-042's finding).  Here the manager fuses the
temporary adapter into each candidate host and generates a small SUPPORT sample of each task the host
serves.  A learned model -- logistic ridge on four features -- gives each host P(forgetting <= 1 %), and the
host with the highest is chosen.  The new task is then sampled on that host alone (a larger sample), and
P(retention >= 98 %) comes from that sample's paired-bootstrap uncertainty.  The fusion goes ahead when
P(forgetting ok) x P(retention ok) clears a threshold.

Chosen on Phase 3 alone (out-of-fold Brier score): the logistic model beat a correction model with one
uncertainty and one with a case-dependent uncertainty; on Phase 3's 100-150 validation examples nothing
predicted the new-task side better than the base rate, so that side is measured, with no fitted parameter.

This module is arithmetic over measured samples; the study code (``FullStudy``) generates them.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from amaun.continual.study_criteria import EQUIVALENCE, FORGETTING, at_least, at_most, task_retention
from amaun.errors import PreconditionError
from amaun.utils.atomic import atomic_write_text

#: The forgetting model's inputs, in order (measured on the old-task sample of a fused host).
SAMPLE_FEATURES = ("host.log_mean_words", "host.short_answer_share", "sample.unchanged_share", "sample.forgetting")
#: Inputs are z-scored on the training rows and clipped here, so a new kind of adapter cannot push a
#: feature to many standard deviations (D-042, finding 4).
Z_CLIP = 3.0
#: Study 1's ridge grid (``full_study.utility_models.ridge``), here the logistic model's L2 penalty.
DEFAULT_LAMBDAS = (0.1, 1.0, 10.0, 100.0)
#: An answer of at most this many words counts as short (a label, an entity, a number).
SHORT_ANSWER_WORDS = 3
#: A feature whose spread on the training rows is at or below this is left out.
CONSTANT_STD = 1e-12
SCHEMA = "amaun.sample_forgetting.v2"


def normalise_answer(text: Any) -> str:
    """Whitespace-collapsed, lower-cased answer text, for "did fusion change this answer"."""
    return " ".join(str(text).split()).lower()


def unchanged_share(before: Sequence[Any], after: Sequence[Any]) -> float:
    """Share of answers that are the same before and after fusion (same examples, same order)."""
    if len(before) != len(after):
        raise ValueError(f"answers before ({len(before)}) and after ({len(after)}) fusion must pair up")
    if not before:
        raise ValueError("no answers to compare")
    return sum(normalise_answer(a) == normalise_answer(b) for a, b in zip(before, after)) / len(before)


def host_features(answers: Sequence[Any]) -> list[float]:
    """``[log(1 + mean answer words), share of answers of at most SHORT_ANSWER_WORDS words]``."""
    if not answers:
        raise ValueError("no host answers")
    words = [len(normalise_answer(a).split()) for a in answers]
    return [math.log1p(sum(words) / len(words)), sum(w <= SHORT_ANSWER_WORDS for w in words) / len(words)]


def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _mean(values: Sequence[float], ids: Sequence[int]) -> float:
    return sum(values[i] for i in ids) / len(ids)


def retention_check(fused: Sequence[float], reference: Sequence[float], zero_shot: Sequence[float] | None = None, *,
                    resamples: int = 400, seed: str = "d042", equivalence: float = EQUIVALENCE) -> dict[str, float]:
    """D-042: the new task's sample retention of the fused adapter against its own adapter (``reference``,
    the same examples in the same order), the paired-bootstrap standard error, and P(retention >=
    ``equivalence``) = Phi((r - eq) / SE).  ``zero_shot`` (per example) switches to D-027's gain retention."""
    n = len(fused)
    if n == 0 or len(reference) != n or (zero_shot is not None and len(zero_shot) != n):
        raise ValueError("the new-task sample needs paired, non-empty per-example scores")

    def value(ids: Sequence[int]) -> float:
        zs = None if zero_shot is None else _mean(zero_shot, ids)
        return task_retention(_mean(fused, ids), _mean(reference, ids), zs)

    every = list(range(n))
    point = value(every)
    rng = random.Random(seed)
    draws = [value([rng.randrange(n) for _ in every]) for _ in range(resamples)]
    centre = sum(draws) / len(draws)
    se = max(math.sqrt(sum((d - centre) ** 2 for d in draws) / len(draws)), 1e-4)
    return {"retention": point, "se": se, "p_retention_ok": phi((point - equivalence) / se), "examples": n}


@dataclass
class SampleRow:
    """One (arrival, host) pair: the four features from the host's old-task sample, and on a training row
    the forgetting measured on the examples outside the sample.  ``task_id`` / ``host_task`` /
    ``all_host_tasks`` let the study's :class:`~amaun.manager.utility_cv.Holdout` form its folds."""

    task_id: str
    host_id: str
    host_tasks: tuple[str, ...]
    features: list[float]
    forgetting: float | None = None     # training rows: measured on the remaining examples
    retention: float | None = None      # training rows, reported only (the new-task side is measured)

    def __post_init__(self) -> None:
        if len(self.features) != len(SAMPLE_FEATURES):
            raise ValueError(f"a sample row has {len(SAMPLE_FEATURES)} features, got {len(self.features)}")
        if any(not math.isfinite(float(v)) for v in self.features):
            raise ValueError(f"non-finite sample feature for {self.task_id} -> {self.host_id}: {self.features}")
        self.host_tasks = tuple(self.host_tasks)

    @property
    def host_task(self) -> str | None:
        return self.host_tasks[0] if self.host_tasks else None

    def all_host_tasks(self) -> tuple[str, ...]:
        return self.host_tasks

    @property
    def sample_unchanged(self) -> float:
        return float(self.features[2])

    @property
    def sample_forgetting(self) -> float:
        return float(self.features[3])

    def forgetting_ok(self, *, forgetting: float = FORGETTING) -> bool | None:
        return None if self.forgetting is None else at_most(self.forgetting, forgetting)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["host_tasks"] = list(self.host_tasks)
        out["features"] = dict(zip(SAMPLE_FEATURES, self.features))
        return out


def simple_rule_host(rows: Sequence[SampleRow], *, forgetting: float = FORGETTING) -> SampleRow | None:
    """D-042 (the ``sample_rule`` policy): among hosts whose sample forgetting is at most ``forgetting``,
    the one whose answers fusion changes least (then the lowest sample forgetting, then id).  It fuses
    only if the new task's sample retention on that host is at least 100 %.  None = no safe host."""
    safe = [r for r in rows if at_most(r.sample_forgetting, forgetting)]
    if not safe:
        return None
    return max(safe, key=lambda r: (r.sample_unchanged, -r.sample_forgetting, r.host_id))


def _logistic(z: np.ndarray, y: np.ndarray, lam: float, iters: int = 50) -> tuple[np.ndarray, float]:
    """L2-penalised logistic regression (the intercept is not penalised), by Newton's method."""
    w, b = np.zeros(z.shape[1]), 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        s = p * (1.0 - p) + 1e-9
        grad = np.concatenate([z.T @ (p - y) + lam * w, [float(np.sum(p - y))]])
        hessian = np.block([[z.T @ (z * s[:, None]) + lam * np.eye(z.shape[1]), (z.T @ s)[:, None]],
                            [(z.T @ s)[None, :], np.array([[float(np.sum(s))]])]])
        step = np.linalg.solve(hessian, grad)
        w, b = w - step[:-1], b - float(step[-1])
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return w, b


@dataclass
class ForgettingModel:
    """P(forgetting <= the bar) for a fused host, from its old-task sample: logistic ridge on the four
    features, the penalty chosen by out-of-fold Brier score over the study's task holdout."""

    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS
    forgetting_bar: float = FORGETTING
    keep: list[bool] = field(default_factory=list)
    mu: list[float] = field(default_factory=list)
    sd: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    intercept: float = 0.0
    lam: float | None = None
    n_rows: int = 0
    cv: dict[str, Any] = field(default_factory=dict)
    run_mode: str | None = None

    def _labels(self, rows: Sequence[SampleRow]) -> np.ndarray:
        missing = [f"{r.task_id}->{r.host_id}" for r in rows if r.forgetting is None]
        if missing:
            raise ValueError(f"training rows without a measured forgetting: {missing[:5]}")
        return np.array([float(r.forgetting_ok(forgetting=self.forgetting_bar)) for r in rows])

    def _z(self, rows: Sequence[SampleRow]) -> np.ndarray:
        x = np.array([r.features for r in rows], dtype=float)[:, np.array(self.keep, dtype=bool)]
        return np.clip((x - np.array(self.mu)) / np.array(self.sd), -Z_CLIP, Z_CLIP)

    def fit(self, rows: Sequence[SampleRow], folds: Iterable[tuple[Any, Sequence[SampleRow], Sequence[SampleRow]]],
            *, run_mode: str) -> "ForgettingModel":
        """Fit on ``rows``; ``folds`` yields ``(held_out, train, test)`` over the same rows (the study's
        task holdout), used to choose the penalty."""
        rows = list(rows)
        if len(rows) < 4:
            raise PreconditionError(f"the forgetting model needs at least 4 training rows, got {len(rows)}")
        y = self._labels(rows)
        if y.min() == y.max():
            raise PreconditionError("every training row is on the same side of the forgetting bar")
        x = np.array([r.features for r in rows], dtype=float)
        sd = x.std(axis=0)
        self.keep = [bool(s > CONSTANT_STD) for s in sd]
        if not any(self.keep):
            raise PreconditionError("every sample feature is constant on the training rows")
        keep = np.array(self.keep)
        self.mu, self.sd = x[:, keep].mean(axis=0).tolist(), sd[keep].tolist()
        z = self._z(rows)
        index = {id(r): i for i, r in enumerate(rows)}
        oof = {lam: np.full(len(rows), np.nan) for lam in self.lambdas}
        n_folds = 0
        for _, train, test in folds:
            tr = [index[id(r)] for r in train]
            te = [index[id(r)] for r in test]
            if len(tr) < 2 or not te or y[tr].min() == y[tr].max():
                continue
            n_folds += 1
            for lam in self.lambdas:
                w, b = _logistic(z[tr], y[tr], lam)
                oof[lam][te] = 1.0 / (1.0 + np.exp(-(z[te] @ w + b)))
        covered = ~np.isnan(oof[self.lambdas[0]])
        if covered.sum() < 2:
            raise PreconditionError("the task holdout left fewer than 2 rows out of fold")
        brier = {lam: float(np.mean((oof[lam][covered] - y[covered]) ** 2)) for lam in self.lambdas}
        self.lam = min(self.lambdas, key=lambda lam: (brier[lam], -lam))     # a tie goes to the larger penalty
        w, b = _logistic(z, y, self.lam)
        self.weights, self.intercept = w.tolist(), float(b)
        self.n_rows, self.run_mode = len(rows), run_mode
        base = float(y[covered].mean())
        self.cv = {"folds": n_folds, "rows_out_of_fold": int(covered.sum()), "brier": brier,
                   "brier_base_rate": float(np.mean((base - y[covered]) ** 2)), "forgetting_ok_share": float(y.mean())}
        return self

    @property
    def fitted(self) -> bool:
        return bool(self.weights)

    def p_forgetting_ok(self, rows: Sequence[SampleRow]) -> list[float]:
        if not self.fitted:
            raise PreconditionError("the forgetting model is not fitted")
        z = self._z(rows)
        return (1.0 / (1.0 + np.exp(-(z @ np.array(self.weights) + self.intercept)))).tolist()

    def choose(self, rows: Sequence[SampleRow]) -> tuple[SampleRow, float] | None:
        """The host with the highest P(forgetting ok), and that probability.  None if no rows."""
        rows = list(rows)
        if not rows:
            return None
        p = self.p_forgetting_ok(rows)
        i = max(range(len(rows)), key=lambda j: (p[j], rows[j].host_id))
        return rows[i], float(p[i])

    # -- persistence --------------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "features": list(SAMPLE_FEATURES), **asdict(self), "lambdas": list(self.lambdas)}

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(self.as_dict(), indent=2))
        return path

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ForgettingModel":
        if payload.get("schema") != SCHEMA:
            raise PreconditionError(f"not a D-042 forgetting model (schema {payload.get('schema')!r})")
        if list(payload.get("features") or []) != list(SAMPLE_FEATURES):
            raise PreconditionError("the saved forgetting model has a different feature list")
        fields = {k: v for k, v in payload.items() if k not in ("schema", "features")}
        fields["lambdas"] = tuple(float(v) for v in fields.get("lambdas") or DEFAULT_LAMBDAS)
        return cls(**fields)

    @classmethod
    def load(cls, path: Path | str, *, expected_run_mode: str) -> "ForgettingModel":
        model = cls.from_dict(json.loads(Path(path).read_text()))
        if model.run_mode != expected_run_mode:
            raise PreconditionError(f"forgetting model fitted under run_mode {model.run_mode!r}, "
                                    f"loaded under {expected_run_mode!r}")
        return model


def p_acceptable(p_forgetting_ok: float, p_retention_ok: float) -> float:
    """D-042: the two sides are judged on different examples (old tasks, new task), so independently."""
    return float(p_forgetting_ok) * float(p_retention_ok)
