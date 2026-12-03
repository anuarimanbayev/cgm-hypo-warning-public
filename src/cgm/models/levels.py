"""Hypo-level heads: none (0) / l1 (1) / l2 (2) on the lowest reading in the window.

- :func:`combine_cumulative`: Frank & Hall. Calibrated P(l0) and P(l2), then
  P(l2) <- min(P(l2), P(l0)) and P(l1) = P(l0) - P(l2).
- :class:`MulticlassCalibrator`: one-vs-rest isotonic per class on calibration rows, each
  row divided by its sum; a row summing to 0 gets the calibration rows' class shares.
- :class:`MultinomialHGB`, :class:`OvRHGB`: (n, 3) scores (``predict_proba3``).
- :class:`OvOHGB`: three pairwise heads and a majority vote, ties to the more severe class.
  It has no probabilities, so it has no ``predict_proba``.

Class weights (:func:`class_sample_weight`): w_none = 1, w_l1 = n_none / n_l1,
w_l2 = n_none / n_l2, from the rows passed (the fold's fit rows). Specified by
tests/test_level_heads.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from cgm.config import CalibrationConfig
from cgm.models.calibration import Calibrator

NONE, L1, L2 = 0, 1, 2
CLASSES = (NONE, L1, L2)
OVO_PAIRS = ((NONE, L1), (NONE, L2), (L1, L2))


def three_class(y0: np.ndarray, y2: np.ndarray) -> np.ndarray:
    """0 / 1 / 2 from the l0 and l2 labels (float, NaN where l0 is unknown)."""
    y0 = np.asarray(y0, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    out = y0 + np.where(np.isnan(y0), 0.0, np.nan_to_num(y2))
    out[np.isnan(y0)] = np.nan
    return out


def class_sample_weight(y3: np.ndarray) -> np.ndarray:
    """Per-row weight by class: 1, n_none / n_l1, n_none / n_l2."""
    y3 = np.asarray(y3, dtype=float)
    n = {k: int((y3 == k).sum()) for k in CLASSES}
    w = {NONE: 1.0}
    for k in (L1, L2):
        w[k] = n[NONE] / n[k] if n[k] else 1.0
    return np.select([y3 == L1, y3 == L2], [w[L1], w[L2]], default=1.0)


def combine_cumulative(p0: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P(l0), P(l1), P(l2)) after clipping P(l2) to P(l0)."""
    p0 = np.asarray(p0, dtype=float)
    q2 = np.minimum(np.asarray(p2, dtype=float), p0)
    return p0, p0 - q2, q2


def ovo_vote(pairwise: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    """Majority vote over the pairs; ``pairwise[(a, b)]`` = P(b | a or b), vote b if >= 0.5.
    A three-way tie goes to the most severe class."""
    n = len(next(iter(pairwise.values())))
    votes = np.zeros((n, len(CLASSES)), dtype=int)
    for (a, b), p in pairwise.items():
        to_b = np.asarray(p, dtype=float) >= 0.5
        votes[to_b, b] += 1
        votes[~to_b, a] += 1
    # argmax over the reversed classes: ties go to the most severe class
    return (len(CLASSES) - 1 - np.argmax(votes[:, ::-1], axis=1)).astype(int)


class MulticlassCalibrator:
    def __init__(self, cfg: CalibrationConfig) -> None:
        self.cfg = cfg
        self.per_class: list[Calibrator] = []
        self.shares = np.full(len(CLASSES), 1 / len(CLASSES))

    def fit(self, scores: np.ndarray, y3: np.ndarray) -> MulticlassCalibrator:
        scores, y3 = np.asarray(scores, dtype=float), np.asarray(y3, dtype=float)
        if np.isnan(y3).any():
            raise ValueError("NaN level in calibration rows")
        self.per_class = [
            Calibrator(self.cfg).fit(scores[:, k], (y3 == k).astype(int)) for k in CLASSES
        ]
        self.shares = np.array([(y3 == k).mean() for k in CLASSES])
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        out = np.column_stack(
            [c.transform(scores[:, k]) for k, c in zip(CLASSES, self.per_class, strict=True)]
        )
        total = out.sum(axis=1)
        zero = total <= 0
        out[~zero] /= total[~zero, None]
        out[zero] = self.shares
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"cfg": self.cfg.model_dump(), "per_class": self.per_class, "shares": self.shares}, path
        )

    @classmethod
    def load(cls, path: Path) -> MulticlassCalibrator:
        state = joblib.load(path)
        obj = cls(CalibrationConfig(**state["cfg"]))
        obj.per_class, obj.shares = state["per_class"], state["shares"]
        return obj


def _hgb(params: dict[str, Any], seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        random_state=seed,
        **{
            "max_iter": 400,
            "learning_rate": 0.03,
            "max_leaf_nodes": 31,
            "early_stopping": False,  # the built-in validation split shuffles (rule 1)
            **params,
        },
    )


def _proba_of(model: HistGradientBoostingClassifier, X: pd.DataFrame, k: Any) -> np.ndarray:
    classes = list(model.classes_)
    if k not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, classes.index(k)]


class _LevelModel:
    name = "level"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params = dict(params or {})
        self.seed = seed
        self.columns: list[str] | None = None
        self.models: dict[Any, HistGradientBoostingClassifier] = {}

    def fit(
        self, X: pd.DataFrame, y3: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> _LevelModel:
        y3 = np.asarray(y3, dtype=float)
        if np.isnan(y3).any():
            raise ValueError("NaN level: rows without a known level must be dropped")
        self.columns = list(X.columns)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.models = {}
        for key, rows, target in self._tasks(y3):
            model = _hgb(self.params, self.seed)
            model.fit(X[rows], target, sample_weight=None if w is None else w[rows])
            self.models[key] = model
        return self

    def _tasks(self, y3: np.ndarray):
        raise NotImplementedError

    def _X(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.columns is None:
            raise RuntimeError("model is not fitted")
        return X[self.columns]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "params": self.params,
                "seed": self.seed,
                "columns": self.columns,
                "models": self.models,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> _LevelModel:
        state = joblib.load(path)
        obj = cls(state["params"], state["seed"])
        obj.columns, obj.models = state["columns"], state["models"]
        return obj


class MultinomialHGB(_LevelModel):
    name = "multinomial"

    def _tasks(self, y3: np.ndarray):
        yield "all", np.ones(len(y3), dtype=bool), y3.astype(int)

    def predict_proba3(self, X: pd.DataFrame) -> np.ndarray:
        X = self._X(X)
        model = self.models["all"]
        return np.column_stack([_proba_of(model, X, k) for k in CLASSES])


class OvRHGB(_LevelModel):
    name = "ovr"

    def _tasks(self, y3: np.ndarray):
        for k in CLASSES:
            yield k, np.ones(len(y3), dtype=bool), (y3 == k).astype(int)

    def predict_proba3(self, X: pd.DataFrame) -> np.ndarray:
        X = self._X(X)
        return np.column_stack([_proba_of(self.models[k], X, 1) for k in CLASSES])


class OvOHGB(_LevelModel):
    name = "ovo"

    def _tasks(self, y3: np.ndarray):
        for a, b in OVO_PAIRS:
            rows = (y3 == a) | (y3 == b)
            yield (a, b), rows, (y3[rows] == b).astype(int)

    def predict_votes(self, X: pd.DataFrame) -> np.ndarray:
        X = self._X(X)
        return ovo_vote({pair: _proba_of(m, X, 1) for pair, m in self.models.items()})
