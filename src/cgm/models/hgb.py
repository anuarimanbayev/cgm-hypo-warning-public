"""Gradient-boosted trees via sklearn's HistGradientBoostingClassifier.

Same feature set and interface as the LightGBM ``gbt`` model, no extra system libraries.
``hgb_reg`` is the glucose-forecast counterpart (HistGradientBoostingRegressor).
Registered so the two can be compared on identical splits (see CLAUDE.md, Pending
decisions).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from cgm.models.base import HypoModel
from cgm.models.forecast_base import GlucoseRegressor


class HGBModel(HypoModel):
    name = "hgb"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: HistGradientBoostingClassifier | None = None
        self.columns: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> HGBModel:
        self.columns = list(X.columns)
        params = {
            "max_iter": 400,
            "learning_rate": 0.03,
            "max_leaf_nodes": 31,
            "early_stopping": False,  # sklearn's built-in early stopping shuffles a random
            **self.params,  # validation fraction out of X; a fixed max_iter keeps rule 1
        }
        self.model = HistGradientBoostingClassifier(random_state=self.seed, **params)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return self.model.predict_proba(X[self.columns])[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "params": self.params,
                "seed": self.seed,
                "columns": self.columns,
                "model": self.model,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> HGBModel:
        state = joblib.load(path)
        obj = cls(state["params"], state["seed"])
        obj.columns = state["columns"]
        obj.model = state["model"]
        return obj


class HGBRegModel(GlucoseRegressor):
    """Glucose forecaster on the same features: HistGradientBoostingRegressor, squared error,
    unweighted. Early stopping stays off for the same reason as ``hgb``."""

    name = "hgb_reg"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: HistGradientBoostingRegressor | None = None
        self.columns: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> HGBRegModel:
        self.columns = list(X.columns)
        params = {
            "max_iter": 400,
            "learning_rate": 0.03,
            "max_leaf_nodes": 31,
            "early_stopping": False,  # the built-in validation split shuffles (rule 1)
            **self.params,
        }
        self.model = HistGradientBoostingRegressor(random_state=self.seed, **params)
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return self.model.predict(X[self.columns])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "params": self.params,
                "seed": self.seed,
                "columns": self.columns,
                "model": self.model,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> HGBRegModel:
        state = joblib.load(path)
        obj = cls(state["params"], state["seed"])
        obj.columns = state["columns"]
        obj.model = state["model"]
        return obj
