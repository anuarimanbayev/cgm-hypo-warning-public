"""LSTM / temporal CNN over the past-only history window (PyTorch, CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cgm.models.base import HypoModel


class LSTMModel(HypoModel):
    name = "lstm"

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> LSTMModel:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> LSTMModel:
        raise NotImplementedError
