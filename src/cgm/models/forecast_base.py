"""Common interface for glucose forecast models (the regression head next to HypoModel)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class GlucoseRegressor(ABC):
    """Regressor: features at time t -> glucose at t + h, in mg/dL."""

    name: str = "base"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        self.params = dict(params or {})
        self.seed = seed

    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> GlucoseRegressor: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return a 1-D array of predicted glucose in mg/dL. ``sample_weight`` and
        ``sample_weight_val`` exist only at fit time; prediction never sees weights."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> GlucoseRegressor: ...
