"""Probability calibration fitted on held-out data the model never saw (rule 4 reporting).

``none``      identity
``platt``     logistic regression on logit(p)
``isotonic``  monotone piecewise-constant map, clipped to [0, 1] outside the fitted range
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from cgm.config import CalibrationConfig

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, cfg: CalibrationConfig) -> None:
        self.cfg = cfg
        self._model = None

    def fit(self, p_val: np.ndarray, y_val: np.ndarray) -> Calibrator:
        p_val, y_val = np.asarray(p_val, float), np.asarray(y_val, int)
        if self.cfg.method == "none":
            self._model = None
        elif self.cfg.method == "platt":
            self._model = LogisticRegression(C=1e6).fit(_logit(p_val)[:, None], y_val)
        elif self.cfg.method == "isotonic":
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                p_val, y_val
            )
        else:  # pragma: no cover - guarded by the config Literal
            raise ValueError(self.cfg.method)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        if self.cfg.method == "none" or self._model is None:
            return p
        if self.cfg.method == "platt":
            return self._model.predict_proba(_logit(p)[:, None])[:, 1]
        return self._model.predict(p)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"cfg": self.cfg.model_dump(), "model": self._model}, path)

    @classmethod
    def load(cls, path: Path) -> Calibrator:
        state = joblib.load(path)
        obj = cls(CalibrationConfig(**state["cfg"]))
        obj._model = state["model"]
        return obj
