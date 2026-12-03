"""Battery model families behind the HypoModel / GlucoseRegressor interfaces, test-first.

Spec: docs/plans/v1.1-model-battery.md, "Families, wrappers" and test 3. Every family is
one sklearn Pipeline; imputer, scaler and Nystroem map are fitted on the fit rows only
(never on ``X_val``, never on rows passed to ``predict``), unweighted; ``sample_weight``
reaches the final estimator. The two existing registries stay exactly as they are.

Mutation that must fail here: the scaler fitted on all rows (or on fit + X_val).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import FeatureConfig, LabelConfig
from cgm.data import schema
from cgm.features.build import build_features, feature_columns
from cgm.labels import glucose_target_column, label_column, make_glucose_targets, make_labels
from cgm.models import gbt
from cgm.models.base import HypoModel
from cgm.models.battery_registry import (
    BATTERY_CLASSIFIERS,
    BATTERY_REGRESSORS,
    get_battery_classifier,
    get_battery_regressor,
)
from cgm.models.forecast_base import GlucoseRegressor
from cgm.models.forecast_registry import FORECAST_MODELS
from cgm.models.gbt import GBTModel
from cgm.models.hgb import HGBModel, HGBRegModel
from cgm.models.persistence import PersistenceModel
from cgm.models.registry import MODELS
from tests.test_forecast_weighting import dipping

# small settings so the suite stays fast; the real ones are in config.yaml battery.params
TINY: dict[str, dict] = {
    "hgb": {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5},
    "gbt": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5},
    "logistic": {"C": 1.0, "max_iter": 500},
    "rf": {"n_estimators": 10, "min_samples_leaf": 5, "max_features": "sqrt", "max_samples": 0.5},
    "et": {"n_estimators": 10, "min_samples_leaf": 5, "max_features": "sqrt"},
    "mlp": {"hidden_layer_sizes": [8], "max_iter": 5, "batch_size": 128},
    "nys_svc": {"n_components": 20},
    "persistence": {},
    "hgb_reg": {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5},
    "ridge": {"alpha": 1.0},
    "rf_reg": {"n_estimators": 10, "min_samples_leaf": 5, "max_features": 0.33, "max_samples": 0.5},
    "qhgb_reg": {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5, "quantile": 0.2},
    "et_reg": {"n_estimators": 10, "min_samples_leaf": 5, "max_features": 1.0},
    "mlp_reg": {"hidden_layer_sizes": [8], "max_iter": 5, "batch_size": 128},
    "nys_svr": {"n_components": 20, "max_iter": 200},
}
IMPUTED = {"logistic", "ridge", "nys_svc", "nys_svr", "mlp", "mlp_reg"}  # cannot take NaN
NATIVE_NAN = {"rf", "rf_reg", "et", "et_reg"}
CLASSIFIERS = sorted(BATTERY_CLASSIFIERS)
REGRESSORS = sorted(BATTERY_REGRESSORS)
H = 30
POISON = 1e6


def _skip_without_lightgbm(name: str) -> None:
    if name == "gbt" and not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load on this machine")


def data(seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """A 5-min and a 15-min patient (the latter's lag/diff 1-2 are NaN), features + labels."""
    df = pd.concat(
        [dipping(864, seed + 1, "A"), dipping(864, seed + 2, "B", sampling_min=15)],
        ignore_index=True,
    )
    df = make_labels(df, LabelConfig(horizons_min=[H]), 5)
    df = build_features(df, FeatureConfig(), 5)
    df = df.join(make_glucose_targets(df, [H]))
    df = df[df[schema.GLUCOSE].notna()].reset_index(drop=True)
    return df, feature_columns(df, FeatureConfig())


def clf_xy(df: pd.DataFrame, features: list[str]):
    rows = df[df[label_column(H)].notna()]
    return rows[features], rows[label_column(H)].to_numpy(int)


def reg_xy(df: pd.DataFrame, features: list[str]):
    rows = df[df[glucose_target_column(H)].notna()]
    return rows[features], rows[glucose_target_column(H)].to_numpy(float)


def make(name: str, kind: str):
    _skip_without_lightgbm(name)
    cls = get_battery_classifier(name) if kind == "clf" else get_battery_regressor(name)
    return cls(TINY[name], seed=0)


def output(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X) if isinstance(model, HypoModel) else model.predict(X)


def preprocessing_state(model) -> dict[str, np.ndarray]:
    """Every fitted preprocessing array of the wrapper's pipeline."""
    steps = getattr(model, "pipeline", None)
    if steps is None:
        return {}
    named = steps.named_steps
    state: dict[str, np.ndarray] = {}
    if "impute" in named:
        state["impute.statistics_"] = named["impute"].statistics_
        state["impute.indicator"] = np.asarray(named["impute"].indicator_.features_)
    if "scale" in named:
        state["scale.mean_"] = named["scale"].mean_
        state["scale.scale_"] = named["scale"].scale_
    if "nystroem" in named:
        state["nystroem.components_"] = named["nystroem"].components_
        state["nystroem.normalization_"] = named["nystroem"].normalization_
    return state


# ---------------------------------------------------------------- registries


def test_existing_registries_are_unchanged() -> None:
    assert set(MODELS) == {"gbt", "hgb", "lstm", "transformer"}
    assert set(FORECAST_MODELS) == {"persistence", "hgb_reg", "gbt_reg"}


def test_battery_registries_hold_the_references_by_identity() -> None:
    assert BATTERY_CLASSIFIERS["hgb"] is HGBModel
    assert BATTERY_CLASSIFIERS["gbt"] is GBTModel
    assert BATTERY_REGRESSORS["hgb_reg"] is HGBRegModel
    assert BATTERY_REGRESSORS["persistence"] is PersistenceModel
    assert set(BATTERY_CLASSIFIERS) == {"hgb", "gbt", "logistic", "rf", "et", "mlp", "nys_svc"}
    assert set(BATTERY_REGRESSORS) == {
        "persistence",
        "hgb_reg",
        "ridge",
        "rf_reg",
        "qhgb_reg",
        "et_reg",
        "mlp_reg",
        "nys_svr",
    }
    with pytest.raises(ValueError, match="unknown"):
        get_battery_classifier("svm")


# ------------------------------------------------------------- interface


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_classifier_interface_and_round_trip(name: str, tmp_path: Path) -> None:
    df, features = data()
    X, y = clf_xy(df, features)
    model = make(name, "clf")
    assert isinstance(model, HypoModel)
    assert model.fit(X, y) is model
    p = model.predict_proba(X)
    assert p.shape == (len(X),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    model.save(tmp_path / "m.joblib")
    loaded = type(model).load(tmp_path / "m.joblib")
    np.testing.assert_array_equal(loaded.predict_proba(X), p)


@pytest.mark.parametrize("name", REGRESSORS)
def test_regressor_interface_and_round_trip(name: str, tmp_path: Path) -> None:
    df, features = data()
    X, y = reg_xy(df, features)
    model = make(name, "reg")
    assert isinstance(model, GlucoseRegressor)
    assert model.fit(X, y) is model
    pred = model.predict(X)
    assert pred.shape == (len(X),) and np.isfinite(pred).all()
    model.save(tmp_path / "m.joblib")
    np.testing.assert_array_equal(type(model).load(tmp_path / "m.joblib").predict(X), pred)


def test_linear_svc_returns_a_sigmoid_of_its_margin() -> None:
    df, features = data()
    X, y = clf_xy(df, features)
    model = make("nys_svc", "clf").fit(X, y)
    assert model.raw_kind == "margin"
    margin = model.pipeline.decision_function(X[model.columns])
    np.testing.assert_allclose(model.predict_proba(X), 1 / (1 + np.exp(-margin)))
    assert make("logistic", "clf").raw_kind == "probability"


# --------------------------------------------------------------------- NaN


@pytest.mark.parametrize("name", sorted(IMPUTED | NATIVE_NAN))
def test_15_min_nan_columns_are_handled(name: str) -> None:
    df, features = data()
    kind = "clf" if name in BATTERY_CLASSIFIERS else "reg"
    X, y = clf_xy(df, features) if kind == "clf" else reg_xy(df, features)
    nan_cols = [i for i, c in enumerate(features) if X[c].isna().any()]
    assert nan_cols  # lag/diff 1-2 of the 15-min patient, history-start gaps
    model = make(name, kind).fit(X, y)
    named = model.pipeline.named_steps
    if name in IMPUTED:
        assert named["impute"].strategy == "median"
        np.testing.assert_array_equal(named["impute"].indicator_.features_, nan_cols)
        assert "scale" in named
    else:
        assert "impute" not in named and "scale" not in named  # native NaN, as HGB / LightGBM
    assert np.isfinite(output(model, X)).all()


# ------------------------------------------------- preprocessing: fit rows only


@pytest.mark.parametrize("name", sorted(IMPUTED))
def test_preprocessing_is_fitted_on_fit_rows_only(name: str) -> None:
    df, features = data()
    kind = "clf" if name in BATTERY_CLASSIFIERS else "reg"
    X, y = clf_xy(df, features) if kind == "clf" else reg_xy(df, features)
    X_fit, X_val = X.iloc[: len(X) // 2], X.iloc[len(X) // 2 :]
    y_fit, y_val = y[: len(X) // 2], y[len(X) // 2 :]
    poisoned = X_val.copy()
    poisoned[features] = POISON

    clean = make(name, kind).fit(X_fit, y_fit, X_val=X_val, y_val=y_val)
    dirty = make(name, kind).fit(X_fit, y_fit, X_val=poisoned, y_val=y_val)
    later = make(name, kind).fit(X_fit, y_fit, X_val=X_val, y_val=y_val)
    output(later, poisoned)  # predicting on other rows never refits anything

    ref = preprocessing_state(clean)
    assert {"impute.statistics_", "scale.mean_", "scale.scale_"} <= set(ref)
    if name.startswith("nys"):
        assert {"nystroem.components_", "nystroem.normalization_"} <= set(ref)
    for other in (dirty, later):
        state = preprocessing_state(other)
        assert state.keys() == ref.keys()
        for key, value in ref.items():
            np.testing.assert_array_equal(state[key], value, err_msg=key)
    assert np.abs(ref["scale.mean_"]).max() < 1e4  # 1e6 never reached the scaler


# ------------------------------------------------------------ sample weight


@pytest.mark.parametrize("name", CLASSIFIERS)
def test_sample_weight_reaches_the_final_estimator(name: str) -> None:
    df, features = data()
    X, y = clf_xy(df, features)
    w = np.where(y == 1, 20.0, 1.0)
    plain = make(name, "clf").fit(X, y)
    weighted = make(name, "clf").fit(X, y, sample_weight=w)
    assert not np.allclose(plain.predict_proba(X), weighted.predict_proba(X))
    a, b = preprocessing_state(plain), preprocessing_state(weighted)
    for key in a:  # preprocessing is fitted unweighted
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("name", [n for n in REGRESSORS if n != "persistence"])
def test_regressor_sample_weight_reaches_the_final_estimator(name: str) -> None:
    df, features = data()
    X, y = reg_xy(df, features)
    w = np.where(y < 70, 20.0, 1.0)
    plain = make(name, "reg").fit(X, y)
    weighted = make(name, "reg").fit(X, y, sample_weight=w)
    assert not np.allclose(plain.predict(X), weighted.predict(X))


def test_fit_is_seeded() -> None:
    df, features = data()
    X, y = clf_xy(df, features)
    for name in ("rf", "mlp", "nys_svc"):
        a = make(name, "clf").fit(X, y).predict_proba(X)
        b = make(name, "clf").fit(X, y).predict_proba(X)
        np.testing.assert_array_equal(a, b, err_msg=name)
