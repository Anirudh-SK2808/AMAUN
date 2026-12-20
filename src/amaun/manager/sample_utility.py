"""D-042 -- AMAUN's fuse step from a sample of each fused host.

The registered utility network predicts a fusion's outcome from features computed before fusing.  In
Study 2 it could not tell fragile hosts from robust ones (D-042's finding).  Here the manager fuses the
temporary adapter into each candidate host, generates a small SUPPORT sample with the fused adapter, and
a ridge model with two outputs predicts how far the sample's measured new-task retention and forgetting
are from the true values -- a correction, with an uncertainty -- from five features.  The host is chosen
on the forgetting side first; the fusion goes ahead when P(acceptable) clears a threshold.

This module is pure arithmetic over measured samples; the study code (``FullStudy``) generates them.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from amaun.continual.study_criteria import EQUIVALENCE, FORGETTING, at_least, at_most
from amaun.errors import PreconditionError
from amaun.utils.atomic import atomic_write_text

#: The model's inputs, in order.
SAMPLE_FEATURES = ("host.log_mean_words", "host.short_answer_share", "sample.unchanged_share",
                   "sample.forgetting", "sample.retention")
#: Retention (sample and target) is clipped here before the correction is learned: ELI5's gain retention
#: reaches 1.9, and nothing above 1.5 or below 0.5 changes a decision against the 98 % bar.
RETENTION_CLIP = (0.5, 1.5)
#: Inputs are z-scored on the training rows and clipped here, so a new kind of adapter cannot push a
#: feature to many standard deviations (D-042, finding 4).
Z_CLIP = 3.0
#: Study 1's ridge grid (``full_study.utility_models.ridge``).
DEFAULT_LAMBDAS = (0.1, 1.0, 10.0, 100.0)
#: An answer of at most this many words counts as short (a label, an entity, a number).
SHORT_ANSWER_WORDS = 3
#: A feature whose spread on the training rows is at or below this is left out.
CONSTANT_STD = 1e-12
SCHEMA = "amaun.sample_correction.v1"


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


def clip_retention(value: float) -> float:
    return min(max(float(value), RETENTION_CLIP[0]), RETENTION_CLIP[1])


@dataclass
class SampleRow:
    """One (arrival, host) pair: the five features, and on a training row the measured outcome on the
    examples outside the sample.  ``task_id`` / ``host_task`` / ``all_host_tasks`` let the study's
    :class:`~amaun.manager.utility_cv.Holdout` form its folds over these rows."""

    task_id: str
    host_id: str
    host_tasks: tuple[str, ...]
    features: list[float]
    retention: float | None = None
    forgetting: float | None = None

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

    @property
    def sample_retention(self) -> float:
        return float(self.features[4])

    def acceptable(self, *, equivalence: float = EQUIVALENCE, forgetting: float = FORGETTING) -> bool | None:
        if self.retention is None or self.forgetting is None:
            return None
        return at_least(self.retention, equivalence) and at_most(self.forgetting, forgetting)

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["host_tasks"] = list(self.host_tasks)
        out["features"] = dict(zip(SAMPLE_FEATURES, self.features))
        return out


def simple_rule(rows: Sequence[SampleRow], *, forgetting: float = FORGETTING) -> SampleRow | None:
    """D-042 2(g): among hosts whose sample forgetting is at most ``forgetting``, the one whose answers
    fusion changes least (then the lowest sample forgetting, then id); it fuses only if its sample
    retention is at least 100 %.  None = CREATE."""
    safe = [r for r in rows if at_most(r.sample_forgetting, forgetting)]
    if not safe:
        return None
    best = max(safe, key=lambda r: (r.sample_unchanged, -r.sample_forgetting, r.host_id))
    return best if at_least(best.sample_retention, 1.0) else None


@dataclass
class SampleChoice:
    """The model's host and its predicted outcome."""

    host_id: str
    p_acceptable: float
    p_forgetting_ok: float
    p_retention_ok: float
    retention: float          # predicted, on the scale of the 98 % bar
    forgetting: float         # predicted, on the scale of the 1 % bar
    sigma: tuple[float, float]
    threshold: float

    @property
    def fuse(self) -> bool:
        return self.p_acceptable >= self.threshold

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sigma": list(self.sigma), "fuse": self.fuse}


@dataclass
class SampleCorrectionModel:
    """Ridge with two outputs: the correction from a sample's (retention, forgetting) to the values on
    the remaining examples.  Fitted by :meth:`fit`; saved and loaded as JSON."""

    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS
    threshold: float = 0.5
    equivalence: float = EQUIVALENCE
    forgetting_bar: float = FORGETTING
    keep: list[bool] = field(default_factory=list)
    mu: list[float] = field(default_factory=list)
    sd: list[float] = field(default_factory=list)
    weights: list[list[float]] = field(default_factory=list)     # [active feature][output]
    intercept: list[float] = field(default_factory=list)          # [output]
    sigma: list[float] = field(default_factory=list)              # [output]
    lam: float | None = None
    n_rows: int = 0
    cv: dict[str, Any] = field(default_factory=dict)
    run_mode: str | None = None

    # -- fitting ------------------------------------------------------------------
    @staticmethod
    def _base(rows: Sequence[SampleRow]) -> np.ndarray:
        return np.array([[clip_retention(r.sample_retention), r.sample_forgetting] for r in rows], dtype=float)

    @staticmethod
    def _targets(rows: Sequence[SampleRow]) -> np.ndarray:
        missing = [f"{r.task_id}->{r.host_id}" for r in rows if r.retention is None or r.forgetting is None]
        if missing:
            raise ValueError(f"training rows without a measured outcome: {missing[:5]}")
        return np.array([[clip_retention(r.retention), float(r.forgetting)] for r in rows], dtype=float)

    def _z(self, rows: Sequence[SampleRow]) -> np.ndarray:
        x = np.array([r.features for r in rows], dtype=float)[:, np.array(self.keep, dtype=bool)]
        return np.clip((x - np.array(self.mu)) / np.array(self.sd), -Z_CLIP, Z_CLIP)

    @staticmethod
    def _ridge(z: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
        y_mean = y.mean(axis=0)
        w = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - y_mean))
        return w, y_mean

    def fit(self, rows: Sequence[SampleRow], folds: Iterable[tuple[Any, Sequence[SampleRow], Sequence[SampleRow]]],
            *, run_mode: str) -> "SampleCorrectionModel":
        """Fit on ``rows``; ``folds`` yields ``(held_out, train, test)`` over the same rows (the study's
        task holdout), used to choose lambda and to measure sigma."""
        rows = list(rows)
        if len(rows) < 2:
            raise PreconditionError(f"the sample-correction model needs at least 2 training rows, got {len(rows)}")
        x = np.array([r.features for r in rows], dtype=float)
        sd = x.std(axis=0)
        self.keep = [bool(s > CONSTANT_STD) for s in sd]
        if not any(self.keep):
            raise PreconditionError("every sample feature is constant on the training rows")
        keep = np.array(self.keep)
        self.mu, self.sd = x[:, keep].mean(axis=0).tolist(), sd[keep].tolist()
        z = self._z(rows)
        y = self._targets(rows) - self._base(rows)
        index = {id(r): i for i, r in enumerate(rows)}
        oof = {lam: np.full(y.shape, np.nan) for lam in self.lambdas}
        n_folds = 0
        for _, train, test in folds:
            tr = [index[id(r)] for r in train]
            te = [index[id(r)] for r in test]
            if len(tr) < 2 or not te:
                continue
            n_folds += 1
            for lam in self.lambdas:
                w, b = self._ridge(z[tr], y[tr], lam)
                oof[lam][te] = z[te] @ w + b
        covered = ~np.isnan(oof[self.lambdas[0]][:, 0])
        if covered.sum() < 2:
            raise PreconditionError("the task holdout left fewer than 2 rows out of fold")
        scale = y[covered].std(axis=0) + 1e-9
        score = {lam: float(np.mean(((oof[lam][covered] - y[covered]) / scale) ** 2)) for lam in self.lambdas}
        self.lam = min(self.lambdas, key=lambda lam: (score[lam], -lam))     # a tie goes to the larger lambda
        residual = (y - oof[self.lam])[covered]
        self.sigma = np.maximum(np.sqrt(np.mean(residual ** 2, axis=0)), 1e-4).tolist()
        w, b = self._ridge(z, y, self.lam)
        self.weights, self.intercept = w.tolist(), b.tolist()
        self.n_rows, self.run_mode = len(rows), run_mode
        acceptable = [r.acceptable(equivalence=self.equivalence, forgetting=self.forgetting_bar) for r in rows]
        self.cv = {"folds": n_folds, "rows_out_of_fold": int(covered.sum()), "lambda_scores": score,
                   "residual_rmse": {"retention": self.sigma[0], "forgetting": self.sigma[1]},
                   "acceptable_share": sum(bool(a) for a in acceptable) / len(acceptable)}
        return self

    # -- prediction ---------------------------------------------------------------
    @property
    def fitted(self) -> bool:
        return bool(self.weights)

    def predict(self, rows: Sequence[SampleRow]) -> np.ndarray:
        """Predicted ``[retention, forgetting]`` per row."""
        if not self.fitted:
            raise PreconditionError("the sample-correction model is not fitted")
        return self._z(rows) @ np.array(self.weights) + np.array(self.intercept) + self._base(rows)

    def choose(self, rows: Sequence[SampleRow]) -> SampleChoice | None:
        """The host with the highest P(forgetting <= bar), and that host's P(acceptable).  None if no rows."""
        rows = list(rows)
        if not rows:
            return None
        mean = self.predict(rows)
        s_ret, s_fg = self.sigma
        p_fg = [phi((self.forgetting_bar - mean[i, 1]) / s_fg) for i in range(len(rows))]
        i = max(range(len(rows)), key=lambda j: (p_fg[j], rows[j].host_id))
        p_ret = phi((mean[i, 0] - self.equivalence) / s_ret)
        return SampleChoice(host_id=rows[i].host_id, p_acceptable=p_ret * p_fg[i], p_forgetting_ok=p_fg[i],
                            p_retention_ok=p_ret, retention=float(mean[i, 0]), forgetting=float(mean[i, 1]),
                            sigma=(s_ret, s_fg), threshold=self.threshold)

    # -- persistence --------------------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "features": list(SAMPLE_FEATURES), **asdict(self),
                "lambdas": list(self.lambdas)}

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(self.as_dict(), indent=2))
        return path

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SampleCorrectionModel":
        if payload.get("schema") != SCHEMA:
            raise PreconditionError(f"not a sample-correction model (schema {payload.get('schema')!r})")
        if list(payload.get("features") or []) != list(SAMPLE_FEATURES):
            raise PreconditionError("the saved sample-correction model has a different feature list")
        fields = {k: v for k, v in payload.items() if k not in ("schema", "features")}
        fields["lambdas"] = tuple(float(v) for v in fields.get("lambdas") or DEFAULT_LAMBDAS)
        return cls(**fields)

    @classmethod
    def load(cls, path: Path | str, *, expected_run_mode: str) -> "SampleCorrectionModel":
        model = cls.from_dict(json.loads(Path(path).read_text()))
        if model.run_mode != expected_run_mode:
            raise PreconditionError(f"sample-correction model fitted under run_mode {model.run_mode!r}, "
                                    f"loaded under {expected_run_mode!r}")
        return model
