"""LightGBM runtime settings (v1.1/lgbm-cleanup, item 4): one ``lightgbm:`` config block
reaches every LightGBM fit, and nothing else sets them.

``deterministic=True`` holds only at a fixed thread count, so the count is a config value,
never derived from ``--jobs`` or the machine. ``force_col_wise`` removes LightGBM's fit-time
timing test between col-wise and row-wise histograms. Synthetic data only.
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

from cgm import battery, cv
from cgm.config import Config
from cgm.models import gbt
from tests.test_battery_cli import battery_cfg
from tests.test_lopo import _e2e_cfg

pytestmark = pytest.mark.skipif(
    not gbt.lightgbm_available(), reason="lightgbm cannot load (libgomp.so.1 missing)"
)

RUNTIME = {"num_threads": 2, "deterministic": True, "force_col_wise": True}
EXPECTED = {"n_jobs": 2, "deterministic": True, "force_col_wise": True}
GBT_TINY = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5}
ALIASES = [
    "num_threads",
    "n_jobs",
    "nthread",
    "num_thread",
    "nthreads",
    "deterministic",
    "force_col_wise",
    "force_row_wise",
]


def _with(cfg: Config, **top) -> Config:
    raw = cfg.model_dump(mode="json")
    raw.update(top)
    return Config.model_validate(raw)


def _gbt_cfg(tmp_path) -> Config:
    cfg = _e2e_cfg(
        tmp_path,
        models=["persistence", "gbt_reg"],
        weighted={"gbt_reg_wauto": {"base": "gbt_reg", "low_weight": "auto"}},
    )
    raw = cfg.model_dump(mode="json")
    raw["model"] = {"name": "gbt", "horizon_min": 30, "params": {"gbt": GBT_TINY}}
    raw["lightgbm"] = RUNTIME
    return Config.model_validate(raw)


def _lgbm_params(path) -> dict:
    return joblib.load(path)["model"].get_params()


def test_runtime_block_reaches_the_classifier_and_every_forecast_regressor(tmp_path) -> None:
    cfg = _gbt_cfg(tmp_path)
    root = cv.run_cv(cfg, folds=["p05"], summarize=False)
    fold = root / "fold_p05"
    paths = [fold / "model.joblib", *sorted((fold / "forecast").glob("gbt_reg*.joblib"))]
    assert len(paths) == 1 + 4  # classifier + gbt_reg, gbt_reg_wauto at 30 and 60
    for path in paths:
        params = _lgbm_params(path)
        assert {k: params.get(k) for k in EXPECTED} == EXPECTED, path.name


def test_runtime_block_enters_the_battery_gbt_params_and_head_hash(tmp_path) -> None:
    cfg = battery_cfg(tmp_path)
    with_rt = _with(cfg, lightgbm=RUNTIME)
    assert {k: battery._params(with_rt, "gbt")[k] for k in EXPECTED} == EXPECTED
    for family in ("hgb", "hgb_reg", "logistic"):  # not LightGBM: untouched
        assert battery._params(with_rt, family) == battery._params(cfg, family)
    # the gbt head's cache key changes; an hgb head's does not
    fc_old, fc_new = cv.fold_config(cfg, "p05"), cv.fold_config(with_rt, "p05")
    specs_old = {s.name: s for s in battery.head_specs(cfg, 30)}
    specs_new = {s.name: s for s in battery.head_specs(with_rt, 30)}
    old = battery._hash(specs_old["gbt"], fc_old, "p05", [])
    new = battery._hash(specs_new["gbt"], fc_new, "p05", [])
    assert old != new
    old = battery._hash(specs_old["hgb"], fc_old, "p05", [])
    new = battery._hash(specs_new["hgb"], fc_new, "p05", [])
    assert old == new


def test_without_the_block_lightgbm_keeps_its_own_defaults(tmp_path) -> None:
    cfg = battery_cfg(tmp_path)
    assert cfg.lightgbm is None
    assert gbt.with_runtime(gbt.GBTModel, dict(GBT_TINY), cfg) == GBT_TINY
    with_rt = _with(cfg, lightgbm=RUNTIME)
    assert gbt.with_runtime(gbt.GBTRegModel, dict(GBT_TINY), with_rt) == {**GBT_TINY, **EXPECTED}


@pytest.mark.parametrize("key", ALIASES)
@pytest.mark.parametrize("where", ["model", "forecast"])
def test_runtime_keys_and_their_aliases_are_rejected_inside_params(tmp_path, key, where) -> None:
    raw = battery_cfg(tmp_path).model_dump(mode="json")
    value = 4 if "thread" in key or key == "n_jobs" else True
    if where == "model":
        raw["model"]["params"]["gbt"] = {**GBT_TINY, key: value}
    else:
        raw["forecast"]["params"]["gbt_reg"] = {**GBT_TINY, key: value}
    with pytest.raises(ValueError, match="lightgbm:"):
        Config.model_validate(raw)


def _xy(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = 100 + 20 * X["f0"] - 10 * X["f1"] * X["f2"] + rng.normal(scale=5, size=n)
    return X, y.to_numpy()


def test_two_deterministic_fits_are_bit_identical() -> None:
    X, y = _xy(4000, 0)
    Xv, yv = _xy(1000, 1)
    params = {"n_estimators": 200, **EXPECTED}
    a = gbt.GBTRegModel(params, seed=0).fit(X, y, X_val=Xv, y_val=yv)
    b = gbt.GBTRegModel(params, seed=0).fit(X, y, X_val=Xv, y_val=yv)
    assert a.model.booster_.model_to_string() == b.model.booster_.model_to_string()
    assert a.model.best_iteration_ == b.model.best_iteration_


def test_fits_raise_no_deprecation_warning() -> None:
    """Item 1: eval_X / eval_y, not the deprecated eval_set (weighted eval loss included)."""
    X, y = _xy(2000, 0)
    Xv, yv = _xy(500, 1)
    y_clf, yv_clf = (y < 90).astype(int), (yv < 90).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        gbt.GBTModel(GBT_TINY, seed=0).fit(X, y_clf, X_val=Xv, y_val=yv_clf)
        gbt.GBTRegModel(GBT_TINY, seed=0).fit(
            X,
            y,
            sample_weight=np.where(y < 90, 10.0, 1.0),
            X_val=Xv,
            y_val=yv,
            sample_weight_val=np.where(yv < 90, 10.0, 1.0),
        )
