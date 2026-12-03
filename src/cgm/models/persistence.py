"""Persistence baseline: glucose at t + h is predicted to equal glucose at t.

The floor every learned forecaster has to beat. A NaN reading at t raises instead of being
filled; the forecast rows already drop such rows, so a NaN here means a pipeline bug.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cgm.data import schema
from cgm.models.forecast_base import GlucoseRegressor


class PersistenceModel(GlucoseRegressor):
    name = "persistence"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> PersistenceModel:
        return self  # nothing to learn

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        glucose = X[schema.GLUCOSE].to_numpy(dtype=float)
        if np.isnan(glucose).any():
            raise ValueError("persistence needs the reading at t; got NaN (rows must be dropped)")
        return glucose.copy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"params": self.params, "seed": self.seed}, path)

    @classmethod
    def load(cls, path: Path) -> PersistenceModel:
        state = joblib.load(path)
        return cls(state["params"], state["seed"])
