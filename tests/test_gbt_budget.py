"""Early-stopping budget (v1.1/lgbm-cleanup, item 6). Synthetic data only.

With patience P and budget N, a fit whose best iteration is <= N - P has already stopped
inside the budget. A larger budget builds the same first trees and stops at the same place,
so it cannot change that fit. Only a fit with best iteration > N - P can change. Every
LightGBM fit records its best iteration, budget and whether it had an eval set, so the
fits a budget change can reach can be listed from the artifacts (``gbt.scan_fits``).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from cgm import cv
from cgm.config import Config
from cgm.models import gbt
from tests.test_lopo import _e2e_cfg

pytestmark = pytest.mark.skipif(
    not gbt.lightgbm_available(), reason="lightgbm cannot load (libgomp.so.1 missing)"
)

PATIENCE = 50
DET = {"n_jobs": 2, "deterministic": True, "force_col_wise": True}


def _xy(n: int, seed: int, noise: float) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    y = 100 + 15 * np.sin(X["f0"] * 2) + 10 * X["f1"] + rng.normal(scale=noise, size=n)
    return X, y.to_numpy()


def _fit(budget: int, lr: float, noise: float) -> gbt.GBTRegModel:
    X, y = _xy(3000, 0, noise)
    Xv, yv = _xy(1000, 1, noise)
    params = {"n_estimators": budget, "learning_rate": lr, "num_leaves": 15, **DET}
    return gbt.GBTRegModel(params, seed=0).fit(X, y, X_val=Xv, y_val=yv)


def test_a_fit_that_stopped_inside_the_budget_is_unchanged_by_a_larger_one() -> None:
    small, large = _fit(400, 0.3, 30.0), _fit(2000, 0.3, 30.0)
    assert small.model.best_iteration_ <= 400 - PATIENCE  # stopped early: the precondition
    assert large.model.best_iteration_ == small.model.best_iteration_
    X, _ = _xy(500, 2, 30.0)
    np.testing.assert_array_equal(large.predict(X), small.predict(X))


def test_a_fit_capped_by_the_budget_gets_more_trees_from_a_larger_one() -> None:
    small, large = _fit(400, 0.005, 1.0), _fit(2000, 0.005, 1.0)
    assert small.model.best_iteration_ > 400 - PATIENCE  # still improving at the cap
    assert large.model.best_iteration_ > small.model.best_iteration_
    X, _ = _xy(500, 2, 1.0)
    assert not np.array_equal(large.predict(X), small.predict(X))


def test_fit_records_iterations_budget_and_eval_set() -> None:
    m = _fit(400, 0.3, 30.0)
    assert (m.n_iter, m.budget, m.has_eval_set) == (m.model.best_iteration_, 400, True)
    X, y = _xy(1000, 0, 30.0)
    bare = gbt.GBTRegModel({"n_estimators": 30, **DET}, seed=0).fit(X, y)
    assert (bare.n_iter, bare.budget, bare.has_eval_set) == (30, 30, False)


@pytest.fixture(scope="module")
def gbt_fold(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("budget")
    cfg = _e2e_cfg(
        tmp,
        models=["persistence", "hgb_reg", "gbt_reg"],
        weighted={"gbt_reg_w10": {"base": "gbt_reg", "low_weight": 10}},
    )
    raw = cfg.model_dump(mode="json")
    raw["model"] = {
        "name": "gbt",
        "horizon_min": 30,
        "params": {"gbt": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5}},
    }
    cfg = Config.model_validate(raw)
    root = cv.run_cv(cfg, folds=["p05"], summarize=False)
    return root, root / "fold_p05"


def test_train_report_records_every_lightgbm_fit(gbt_fold) -> None:
    _, fold = gbt_fold
    report = json.loads((fold / cv.TRAINED_MARKER).read_text())
    assert report["budget"] == 20 and report["eval_set"] is True
    assert 1 <= report["iterations"] <= 20
    for h in ("30", "60"):
        models = report["forecast"]["horizons"][h]["models"]
        for name in ("gbt_reg", "gbt_reg_w10"):
            assert models[name]["eval_set"] is True
            assert models[name]["budget"] > 0
            assert 1 <= models[name]["iterations"] <= models[name]["budget"]


def test_scan_fits_lists_every_lightgbm_model_and_nothing_else(gbt_fold) -> None:
    root, _ = gbt_fold
    table = gbt.scan_fits(root)
    assert {"path", "model", "best_iteration", "budget", "eval_set"} <= set(table.columns)
    names = sorted(table["model"])
    assert names == sorted(
        ["gbt", "gbt_reg_30min", "gbt_reg_60min", "gbt_reg_w10_30min", "gbt_reg_w10_60min"]
    )
    assert table["eval_set"].all()
    assert (table["best_iteration"] <= table["budget"]).all()
