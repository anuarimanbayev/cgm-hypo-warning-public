"""One sklearn ``Pipeline`` behind the ``HypoModel`` / ``GlucoseRegressor`` interfaces.

Used by the battery families (``models/battery_registry.py``). Each wrapper builds its
pipeline in ``_make_pipeline``; ``fit`` passes ``sample_weight`` to the last step only and
never touches ``X_val``, so every preprocessing step (imputer, scaler, Nystroem map) is
fitted on the fit rows alone, unweighted. Families that cannot take NaN put
:func:`impute_and_scale` in front: median imputation with a 0/1 indicator per feature that
had NaN in the fit rows (so a 15-min sensor stays visible, as the NaN pattern does for
trees), then standardisation. Specified by tests/test_battery_models.py.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, LinearSVR

from cgm.models.base import HypoModel
from cgm.models.forecast_base import GlucoseRegressor

FINAL = "model"  # name of the last pipeline step; sample_weight goes to it only
IMPUTED_FAMILIES = {"logistic", "ridge", "nys_svc", "nys_svr", "mlp", "mlp_reg"}


def impute_and_scale() -> list[tuple[str, Any]]:
    """``SimpleImputer(median, add_indicator=True)`` then ``StandardScaler()``."""
    return [
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ]


def _imputed_width(X: pd.DataFrame) -> int:
    """Columns after the imputer: kept features plus one indicator per feature with NaN."""
    nan = X.isna()
    kept = int((~nan.all()).sum())  # SimpleImputer drops all-NaN columns
    return kept + int(nan.any().sum())


def _mlp_params(params: dict[str, Any]) -> dict[str, Any]:
    out = dict(params)
    if "hidden_layer_sizes" in out:
        out["hidden_layer_sizes"] = tuple(out["hidden_layer_sizes"])
    out.setdefault("early_stopping", False)  # a shuffled validation split breaks rule 1
    return out


def _build(name: str, params: dict[str, Any], seed: int, X: pd.DataFrame) -> Pipeline:
    """The family's pipeline (see config.yaml battery.params for the settings)."""
    p = dict(params)
    steps: list[tuple[str, Any]] = impute_and_scale() if name in IMPUTED_FAMILIES else []
    if name == "logistic":
        final: Any = LogisticRegression(random_state=seed, **p)
    elif name == "ridge":
        final = Ridge(**p)
    elif name in ("rf", "et", "rf_reg", "et_reg"):
        cls = {
            "rf": RandomForestClassifier,
            "et": ExtraTreesClassifier,
            "rf_reg": RandomForestRegressor,
            "et_reg": ExtraTreesRegressor,
        }[name]
        final = cls(random_state=seed, n_jobs=-1, **p)
    elif name == "mlp":
        final = MLPClassifier(random_state=seed, **_mlp_params(p))
    elif name == "mlp_reg":
        final = TransformedTargetRegressor(
            regressor=MLPRegressor(random_state=seed, **_mlp_params(p)),
            transformer=StandardScaler(),
        )
    elif name in ("nys_svc", "nys_svr"):
        n_components = p.pop("n_components", 500)
        gamma = 1.0 / max(_imputed_width(X), 1)  # "scale" rule on standardized inputs
        steps.append(
            (
                "nystroem",
                Nystroem(
                    kernel="rbf",
                    gamma=gamma,
                    n_components=min(n_components, len(X)),
                    random_state=seed,
                ),
            )
        )
        if name == "nys_svc":
            final = LinearSVC(random_state=seed, **p)
        else:
            final = TransformedTargetRegressor(
                regressor=LinearSVR(random_state=seed, **p), transformer=StandardScaler()
            )
    else:
        raise ValueError(f"no sklearn pipeline for family {name!r}")
    return Pipeline([*steps, (FINAL, final)])


def _fit_pipeline(pipe: Pipeline, X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None) -> int:
    """Fit; ``w`` reaches the final step only. Returns the solver's iteration count."""
    kwargs = {} if w is None else {f"{FINAL}__sample_weight": np.asarray(w, dtype=float)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # fixed budgets; n_iter_ recorded
        pipe.fit(X, y, **kwargs)
    final = pipe.named_steps[FINAL]
    inner = getattr(final, "regressor_", final)
    if hasattr(inner, "n_jobs"):
        # threaded forest predictions sum the trees in arrival order (last-bit drift);
        # fit uses every core, predict stays single-threaded and byte-reproducible
        inner.set_params(n_jobs=1)
    n_iter = getattr(inner, "n_iter_", None)
    if n_iter is None:
        return 0
    return int(np.max(n_iter))


def _save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "params": obj.params,
            "seed": obj.seed,
            "columns": obj.columns,
            "pipeline": obj.pipeline,
            "n_iter": obj.n_iter,
        },
        path,
    )


def _load(cls: type, path: Path) -> Any:
    state = joblib.load(path)
    obj = cls(state["params"], state["seed"])
    obj.columns = state["columns"]
    obj.pipeline = state["pipeline"]
    obj.n_iter = state.get("n_iter")
    return obj


class SklearnClassifier(HypoModel):
    name = "sklearn"
    raw_kind = "probability"  # "margin": predict_proba is sigmoid(decision_function)

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.pipeline: Pipeline | None = None
        self.columns: list[str] | None = None
        self.n_iter: int | None = None

    def _make_pipeline(self, X: pd.DataFrame) -> Pipeline:
        return _build(self.name, self.params, self.seed, X)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> SklearnClassifier:
        # X_val is never used: no early stopping, and preprocessing sees fit rows only
        self.columns = list(X.columns)
        self.pipeline = self._make_pipeline(X)
        self.n_iter = _fit_pipeline(self.pipeline, X, np.asarray(y), sample_weight)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        X = X[self.columns]
        if self.raw_kind == "margin":
            return 1.0 / (1.0 + np.exp(-self.pipeline.decision_function(X)))
        return self.pipeline.predict_proba(X)[:, 1]

    def save(self, path: Path) -> None:
        _save(self, path)

    @classmethod
    def load(cls, path: Path) -> SklearnClassifier:
        return _load(cls, path)


class SklearnRegressor(GlucoseRegressor):
    name = "sklearn_reg"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.pipeline: Pipeline | None = None
        self.columns: list[str] | None = None
        self.n_iter: int | None = None

    def _make_pipeline(self, X: pd.DataFrame) -> Pipeline:
        return _build(self.name, self.params, self.seed, X)

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> SklearnRegressor:
        self.columns = list(X.columns)
        self.pipeline = self._make_pipeline(X)
        self.n_iter = _fit_pipeline(self.pipeline, X, np.asarray(y, dtype=float), sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return np.asarray(self.pipeline.predict(X[self.columns]), dtype=float)

    def save(self, path: Path) -> None:
        _save(self, path)

    @classmethod
    def load(cls, path: Path) -> SklearnRegressor:
        return _load(cls, path)
