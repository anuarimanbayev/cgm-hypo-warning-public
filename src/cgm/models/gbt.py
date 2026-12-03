"""Gradient-boosted trees (LightGBM) on lag features. The baseline.

``gbt`` classifies hypo-within-horizon; ``gbt_reg`` forecasts glucose at t + h.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cgm.models.base import HypoModel
from cgm.models.forecast_base import GlucoseRegressor


def _lightgbm():
    """Import lightgbm on demand: its wheel needs the system library libgomp.so.1."""
    try:
        import lightgbm
    except OSError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "lightgbm cannot load, usually because libgomp.so.1 is missing "
            "(sudo apt-get install libgomp1). Use model.name=hgb meanwhile."
        ) from exc
    return lightgbm


def with_runtime(cls: type, params: dict[str, Any], cfg: Any) -> dict[str, Any]:
    """``params`` plus the config's ``lightgbm:`` runtime when ``cls`` fits LightGBM.

    The one place the runtime block reaches a model: the classifier (``pipeline.train``),
    the forecast regressors (``forecast.fit_forecasts``) and the battery's gbt heads
    (``battery._params``, so the keys also enter the head hash). Without the block, or for
    any other class, ``params`` come back unchanged and LightGBM keeps its own defaults."""
    runtime = getattr(cfg, "lightgbm", None)
    if runtime is None or not getattr(cls, "uses_lightgbm", False):
        return params
    return {
        **params,
        "n_jobs": runtime.num_threads,
        "deterministic": runtime.deterministic,
        "force_col_wise": runtime.force_col_wise,
    }


def _n_iter(model: Any) -> int:
    if model is None:
        raise RuntimeError("model is not fitted")
    return int(model.best_iteration_ or model.booster_.current_iteration())


def scan_fits(root: Path) -> pd.DataFrame:
    """Every saved LightGBM model under ``root``: best iteration, budget, eval set.

    Rows: the classifier (``model.joblib`` next to a ``config.yaml``; named by its
    ``model.name``), forecast regressors (``forecast/<name>_<h>min.joblib``) and battery
    heads (``<head>_<h>min/model.joblib``; named by the folder). A fit with
    ``best_iteration > budget - patience`` is one a larger budget can change."""
    import yaml

    rows = []
    for path in sorted(Path(root).rglob("*.joblib")):
        if path.name == "calibrator.joblib":
            continue
        state = joblib.load(path)
        model = state.get("model") if isinstance(state, dict) else None
        if model is None or type(model).__module__.split(".")[0] != "lightgbm":
            continue
        if path.name != "model.joblib":
            name = path.stem
        elif (path.parent / "config.yaml").exists():
            name = yaml.safe_load((path.parent / "config.yaml").read_text())["model"]["name"]
        else:
            name = path.parent.name
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "model": name,
                "best_iteration": _n_iter(model),
                "budget": int(model.get_params()["n_estimators"]),
                "eval_set": bool(getattr(model, "evals_result_", None)),
            }
        )
    return pd.DataFrame(rows, columns=["path", "model", "best_iteration", "budget", "eval_set"])


def lightgbm_available() -> bool:
    try:
        _lightgbm()
    except RuntimeError:
        return False
    return True


class GBTModel(HypoModel):
    name = "gbt"
    uses_lightgbm = True

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self.columns: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> GBTModel:
        lgb = _lightgbm()
        self.columns = list(X.columns)
        params = {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, **self.params}
        self.model = lgb.LGBMClassifier(random_state=self.seed, verbose=-1, **params)
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_weight}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_X"] = X_val[self.columns]  # eval_set is deprecated in 4.7.0
            fit_kwargs["eval_y"] = y_val
            fit_kwargs["eval_metric"] = "average_precision"
            fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False)]
        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return self.model.predict_proba(X[self.columns])[:, 1]

    @property
    def n_iter(self) -> int:
        """Trees used at predict time: the early-stopped best iteration, else every tree."""
        return _n_iter(self.model)

    @property
    def budget(self) -> int:
        """``n_estimators``: an early-stopping budget with an eval set, else the model size."""
        return int(self.model.get_params()["n_estimators"])

    @property
    def has_eval_set(self) -> bool:
        return bool(getattr(self.model, "evals_result_", None))

    def feature_importance(self) -> pd.Series:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return pd.Series(self.model.feature_importances_, index=self.columns).sort_values(
            ascending=False
        )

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
    def load(cls, path: Path) -> GBTModel:
        state = joblib.load(path)
        obj = cls(state["params"], state["seed"])
        obj.columns = state["columns"]
        obj.model = state["model"]
        return obj


class GBTRegModel(GlucoseRegressor):
    """Glucose forecaster: LightGBM LGBMRegressor, squared error, unweighted. Early stopping
    on the time-ordered calibration patient exactly as ``gbt`` does, so that patient's
    forecast scores are not clean for this model."""

    name = "gbt_reg"
    uses_lightgbm = True

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        super().__init__(params, seed)
        self.model: Any = None
        self.columns: list[str] | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        sample_weight_val: np.ndarray | None = None,
    ) -> GBTRegModel:
        lgb = _lightgbm()
        self.columns = list(X.columns)
        params = {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, **self.params}
        self.model = lgb.LGBMRegressor(random_state=self.seed, verbose=-1, **params)
        fit_kwargs: dict[str, Any] = {"sample_weight": sample_weight}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_X"] = X_val[self.columns]  # eval_set is deprecated in 4.7.0
            fit_kwargs["eval_y"] = y_val
            fit_kwargs["eval_metric"] = "l2"
            if sample_weight_val is not None:  # weighted variants stop on the weighted l2
                fit_kwargs["eval_sample_weight"] = [sample_weight_val]
            fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False)]
        self.model.fit(X, y, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return self.model.predict(X[self.columns])

    @property
    def n_iter(self) -> int:
        """Trees used at predict time: the early-stopped best iteration, else every tree."""
        return _n_iter(self.model)

    @property
    def budget(self) -> int:
        """``n_estimators``: an early-stopping budget with an eval set, else the model size."""
        return int(self.model.get_params()["n_estimators"])

    @property
    def has_eval_set(self) -> bool:
        return bool(getattr(self.model, "evals_result_", None))

    def feature_importance(self) -> pd.Series:
        if self.model is None or self.columns is None:
            raise RuntimeError("model is not fitted")
        return pd.Series(self.model.feature_importances_, index=self.columns).sort_values(
            ascending=False
        )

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
    def load(cls, path: Path) -> GBTRegModel:
        state = joblib.load(path)
        obj = cls(state["params"], state["seed"])
        obj.columns = state["columns"]
        obj.model = state["model"]
        return obj
