"""Smoke tests for the GBT baseline, calibration and imbalance reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import CalibrationConfig
from cgm.eval.imbalance import calibration_bins, imbalance_report, prevalence
from cgm.models.calibration import Calibrator
from cgm.models.gbt import GBTModel, lightgbm_available
from cgm.models.hgb import HGBModel
from cgm.models.registry import get_model_class


def _data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    logit = 2.5 * X["a"] - 1.5 * X["b"] - 3.0  # ~5 % positives
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y.to_numpy()


SMALL = {
    GBTModel: {"n_estimators": 100, "num_leaves": 7},
    HGBModel: {"max_iter": 100, "max_leaf_nodes": 7},
}


@pytest.mark.slow
@pytest.mark.parametrize("cls", [GBTModel, HGBModel])
def test_tree_models_fit_predict_and_round_trip(cls, tmp_path) -> None:
    if cls is GBTModel and not lightgbm_available():
        pytest.skip("lightgbm cannot load (libgomp.so.1 missing); install libgomp1")
    X, y = _data(3000, 0)
    X_val, y_val = _data(1000, 1)
    model = cls(SMALL[cls], seed=0).fit(
        X, y, sample_weight=np.where(y == 1, 5.0, 1.0), X_val=X_val, y_val=y_val
    )
    p = model.predict_proba(X_val)
    assert p.shape == (1000,) and (0 <= p).all() and (p <= 1).all()
    assert imbalance_report(y_val, p)["pr_auc"] > 0.4  # far above the ~5 % prevalence

    model.save(tmp_path / "m.joblib")
    again = cls.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(again.predict_proba(X_val), p)
    # column order at predict time does not matter
    np.testing.assert_allclose(again.predict_proba(X_val[["c", "b", "a"]]), p)


def test_registry_has_both_tree_models() -> None:
    assert get_model_class("gbt") is GBTModel
    assert get_model_class("hgb") is HGBModel


@pytest.mark.parametrize("method", ["none", "platt", "isotonic"])
def test_calibrator_is_monotone_bounded_and_round_trips(method: str, tmp_path) -> None:
    rng = np.random.default_rng(0)
    p = rng.random(2000) ** 3  # over-confident low scores
    y = (rng.random(2000) < np.sqrt(p)).astype(int)
    cal = Calibrator(CalibrationConfig(method=method)).fit(p, y)
    grid = np.linspace(0, 1, 101)
    out = cal.transform(grid)
    assert (np.diff(out) >= -1e-12).all()
    assert (out >= 0).all() and (out <= 1).all()
    if method == "none":
        np.testing.assert_array_equal(out, grid)
    else:  # calibration should reduce Brier on the data it saw
        assert imbalance_report(y, cal.transform(p))["brier"] <= imbalance_report(y, p)["brier"]
    cal.save(tmp_path / "c.joblib")
    np.testing.assert_allclose(Calibrator.load(tmp_path / "c.joblib").transform(grid), out)


def test_imbalance_report_fields_and_edge_cases() -> None:
    y = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 1])
    p = np.array([0.1, 0.2, 0.1, 0.9, 0.3, 0.1, 0.2, 0.1, 0.1, 0.7])
    r = imbalance_report(y, p)
    assert r["n"] == 10 and r["n_positive"] == 2 and r["prevalence"] == 0.2
    assert r["pr_auc"] == 1.0 and r["roc_auc"] == 1.0
    assert r["brier"] < r["brier_baseline"]
    assert sum(b["count"] for b in r["calibration_bins"]) == 10

    only_neg = imbalance_report(np.zeros(5, int), np.full(5, 0.1))
    assert np.isnan(only_neg["pr_auc"]) and only_neg["prevalence"] == 0.0
    assert imbalance_report(np.array([]), np.array([]))["n"] == 0
    assert prevalence(np.array([])) != prevalence(np.array([]))  # NaN
    assert calibration_bins(np.array([]), np.array([])) == []
