"""Low-glucose sample weight for the forecast regressors (v1.1/forecast-weighting).

Weights are a function of the training target only (glucose at t + h): ``low_weight`` if
the target is below the threshold (strict, as for the hypo label), else 1. They are
applied in fit only, never computed from features, never enter the feature matrix, and
leave prediction unchanged. Weighted variants are config entries (``forecast.
weighted_models``: name -> base model + low_weight) scored next to their unweighted base
on identical rows. The decision rule is pre-registered in config.yaml.

``cgm.forecast`` names added on this branch are resolved lazily so a missing name fails
its own test. Every series here is hand-written; no real data.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from cgm import config as cgm_config
from cgm import labels
from cgm.data import schema
from cgm.features import build
from cgm.models import gbt
from tests.conftest import REPO_ROOT
from tests.test_forecast import FEATURES, TINY_PARAMS, series


class _LazyModule:
    """Import ``name`` on first attribute access, so a missing name fails per test."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(self._name), attr)


forecast = _LazyModule("cgm.forecast")

VARIANTS = {
    "hgb_reg_w10": ("hgb_reg", 10.0),
    "gbt_reg_w10": ("gbt_reg", 10.0),
    "hgb_reg_wauto": ("hgb_reg", "auto"),
    "gbt_reg_wauto": ("gbt_reg", "auto"),
}


# ------------------------------------------------- pre-registered config (rule first)


def test_repo_config_pre_registers_the_weighting() -> None:
    cfg = cgm_config.load_config(REPO_ROOT / "config.yaml")
    sw = cfg.forecast.sample_weight
    assert sw.scheme == "step" and sw.threshold_mgdl == 70
    got = {k: (v.base, v.low_weight) for k, v in cfg.forecast.weighted_models.items()}
    assert got == VARIANTS
    d = cfg.forecast.decision
    assert (d.resamples, d.ci_level, d.max_ab_drop_at_or_above_low_pts) == (2000, 0.95, 1.0)
    # the unweighted list is unchanged, so v1.1-clarke-forecast rows stay comparable
    assert cfg.forecast.models == ["persistence", "hgb_reg", "gbt_reg"]


def test_weighting_defaults_to_off() -> None:
    fc = cgm_config.ForecastConfig()
    assert fc.sample_weight.scheme == "none" and fc.weighted_models == {}


@pytest.mark.parametrize("scheme", ["smooth", "inverse_frequency", ""])
def test_unknown_scheme_is_rejected(scheme: str) -> None:
    with pytest.raises(ValueError):
        cgm_config.SampleWeightConfig(scheme=scheme)


@pytest.mark.parametrize("bad", [0.5, 0, -3, "balanced"])
def test_low_weight_below_one_or_unknown_is_rejected(bad) -> None:
    with pytest.raises(ValueError):
        cgm_config.WeightedVariant(base="hgb_reg", low_weight=bad)


def test_variant_base_must_be_an_unweighted_model() -> None:
    with pytest.raises(ValueError, match="base"):
        cgm_config.ForecastConfig(weighted_models={"x_w10": {"base": "xgb", "low_weight": 10}})
    with pytest.raises(ValueError, match="clashes"):
        cgm_config.ForecastConfig(
            weighted_models={"hgb_reg": {"base": "hgb_reg", "low_weight": 10}}
        )


# ------------------------------------------------------------- synthetic fixtures


def available_variants() -> dict[str, tuple[str, float | str]]:
    if gbt.lightgbm_available():
        return VARIANTS
    return {k: v for k, v in VARIANTS.items() if v[0] != "gbt_reg"}


def make_cfg(scheme: str = "step", variants: dict | None = None) -> cgm_config.Config:
    variants = available_variants() if variants is None else variants
    bases = ["persistence", *sorted({b for b, _ in variants.values()}, reverse=True)]
    return cgm_config.Config.model_validate(
        {
            "run": {"name": "test_weighting"},
            "split": {
                "val_patients": ["B"],
                "test_patients": ["C"],
                "time_holdout_frac": 0.2,
                "purge_gap_minutes": 420,
            },
            "features": FEATURES,
            "forecast": {
                "horizons_min": [30, 60],
                "models": bases,
                "params": TINY_PARAMS,
                "sample_weight": {"scheme": scheme, "threshold_mgdl": 70},
                "weighted_models": {
                    k: {"base": b, "low_weight": w} for k, (b, w) in variants.items()
                },
            },
        }
    )


def dipping(n: int, seed: int, patient: str, sampling_min: int = 5) -> pd.DataFrame:
    """A 5-min grid series that dips below 70 regularly; 15-min sensors read every 3rd slot."""
    rng = np.random.default_rng(seed)
    g = 125 + 60 * np.sin(np.linspace(0, 18 * np.pi, n)) + rng.normal(0, 6, n)
    g = np.clip(g, 40, 400)
    g[rng.random(n) < 0.05] = np.nan
    if sampling_min == 15:
        g[np.arange(n) % 3 != 0] = np.nan
    df = series(np.arange(n) * 5, g, patient=patient, sampling_min=sampling_min)
    df[schema.INSULIN] = np.where(rng.random(n) < 0.03, rng.uniform(0.5, 5, n), np.nan)
    df[schema.CARBS] = np.where(rng.random(n) < 0.03, rng.uniform(10, 60, n), np.nan)
    return df


def frame_with_lows(days: int = 3) -> pd.DataFrame:
    """A, D (train; D is a 15-min sensor), B (val), C (test)."""
    n = days * 288
    return pd.concat(
        [
            dipping(n, 1, "A"),
            dipping(n, 4, "D", sampling_min=15),
            dipping(n, 2, "B"),
            dipping(n, 3, "C", sampling_min=15),
        ],
        ignore_index=True,
    )


def rows_for(cfg: cgm_config.Config, h: int = 30, df: pd.DataFrame | None = None):
    frame, _ = forecast.prepare(frame_with_lows() if df is None else df, cfg)
    return frame, forecast.forecast_rows(frame, cfg, h)


# ------------------------------------------------------------ (a) weight function


def test_step_weights_on_a_hand_written_target() -> None:
    y = np.array([39.6, 55.0, 69.9, 70.0, 70.1, 180.0, 400.0])
    w = forecast.step_weights(y, threshold_mgdl=70, low_weight=10)
    np.testing.assert_array_equal(w, [10, 10, 10, 1, 1, 1, 1])  # exactly 70 is not low


def test_step_weights_refuse_nan_targets_instead_of_filling() -> None:
    with pytest.raises(ValueError, match="NaN"):
        forecast.step_weights(np.array([60.0, np.nan, 120.0]), threshold_mgdl=70, low_weight=10)


def test_fit_rows_never_carry_nan_targets() -> None:
    _, rows = rows_for(make_cfg())
    assert rows.fit[rows.target].notna().all()


def test_auto_weight_is_the_ratio_of_targets_at_or_above_to_below() -> None:
    y = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0])  # 2 below, 6 at/above
    assert forecast.resolve_low_weight(y, threshold_mgdl=70, low_weight="auto") == 3.0
    assert forecast.resolve_low_weight(y, threshold_mgdl=70, low_weight=10) == 10.0
    with pytest.raises(ValueError, match="below"):
        forecast.resolve_low_weight(np.array([80.0, 90.0]), threshold_mgdl=70, low_weight="auto")


def test_auto_weight_without_low_fit_targets_skips_the_variant_not_the_run() -> None:
    """A fit set with no target below the threshold (e.g. a simulated cohort with rare
    hypos): the auto-weighted variant is skipped and recorded; unweighted models still fit.
    No weight, label or threshold is substituted."""
    import dataclasses

    cfg = make_cfg(variants={"hgb_reg_wauto": ("hgb_reg", "auto")})
    _, rows = rows_for(cfg)
    no_low = rows.fit[rows.fit[rows.target] >= 70]
    rows = dataclasses.replace(rows, fit=no_low)
    skipped: dict[str, str] = {}
    fitted = forecast.fit_forecasts(rows, cfg, skipped=skipped)
    assert list(fitted) == list(cfg.forecast.models)
    assert set(skipped) == {"hgb_reg_wauto"}
    assert "below" in skipped["hgb_reg_wauto"]


# ------------------------------------------- (b) no weighting = the unweighted model


@pytest.mark.parametrize("base", ["hgb_reg", "gbt_reg"])
@pytest.mark.parametrize("how", ["scheme_none", "low_weight_one"])
def test_unit_weights_reproduce_the_unweighted_model(base: str, how: str) -> None:
    if base == "gbt_reg" and not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load (libgomp.so.1 missing)")
    if how == "scheme_none":
        cfg = make_cfg(scheme="none", variants={f"{base}_w10": (base, 10.0)})
    else:
        cfg = make_cfg(variants={f"{base}_w1": (base, 1.0)})
    _, rows = rows_for(cfg)
    fitted = forecast.fit_forecasts(rows, cfg)
    scored = forecast.predict_held_out(rows, fitted)
    variant = next(iter(cfg.forecast.weighted_models))
    np.testing.assert_array_equal(
        scored[forecast.pred_column(variant)].to_numpy(),
        scored[forecast.pred_column(base)].to_numpy(),
    )


def test_a_real_weight_changes_the_fit() -> None:
    cfg = make_cfg(variants={"hgb_reg_w10": ("hgb_reg", 10.0)})
    _, rows = rows_for(cfg)
    scored = forecast.predict_held_out(rows, forecast.fit_forecasts(rows, cfg))
    a = scored[forecast.pred_column("hgb_reg_w10")].to_numpy()
    b = scored[forecast.pred_column("hgb_reg")].to_numpy()
    assert not np.array_equal(a, b)
    assert (a < 70).mean() >= (b < 70).mean()  # weighting lows predicts low at least as often


# --------------------------------------- (c) weights depend on fit targets only


def test_fit_weights_ignore_held_out_and_validation_targets() -> None:
    cfg = make_cfg()
    frame, rows = rows_for(cfg)
    w_fit, w_val, k = forecast.fit_weights(rows, cfg, "auto")

    rng = np.random.default_rng(7)
    perturbed = frame.copy()
    not_fit = ~frame.index.isin(rows.fit.index)
    for h in cfg.forecast.horizons_min:
        col = labels.glucose_target_column(h)
        observed = not_fit & perturbed[col].notna()
        perturbed.loc[observed, col] = rng.uniform(40, 400, observed.sum())
    rows_p = forecast.forecast_rows(perturbed, cfg, 30)
    w_fit_p, w_val_p, k_p = forecast.fit_weights(rows_p, cfg, "auto")
    assert k_p == k
    np.testing.assert_array_equal(w_fit_p, w_fit)
    assert w_val is not None and not np.array_equal(w_val_p, w_val)  # val weights: val targets

    # later-period and unseen targets do not reach the validation weights either
    held_only = frame.index.isin(rows.held.index) & ~frame.index.isin(rows.calib.index)
    perturbed = frame.copy()
    col = labels.glucose_target_column(30)
    observed = held_only & perturbed[col].notna()
    perturbed.loc[observed, col] = rng.uniform(40, 400, observed.sum())
    rows_q = forecast.forecast_rows(perturbed, cfg, 30)
    _, w_val_q, k_q = forecast.fit_weights(rows_q, cfg, "auto")
    assert k_q == k
    np.testing.assert_array_equal(w_val_q, w_val)


def test_fit_weights_follow_the_step_rule_on_fit_targets() -> None:
    cfg = make_cfg()
    _, rows = rows_for(cfg)
    w_fit, w_val, k = forecast.fit_weights(rows, cfg, 10)
    y = rows.fit[rows.target].to_numpy()
    assert k == 10
    np.testing.assert_array_equal(w_fit, np.where(y < 70, 10.0, 1.0))
    y_val = rows.calib[rows.target].to_numpy()
    np.testing.assert_array_equal(w_val, np.where(y_val < 70, 10.0, 1.0))


# ------------------------------------------------ (d) never a feature, never stored


def test_weights_never_enter_the_frame_or_the_features() -> None:
    cfg = make_cfg()
    df = frame_with_lows()
    frame, rows = rows_for(cfg, df=df)
    before = list(frame.columns)
    forecast.fit_forecasts(rows, cfg)
    assert list(frame.columns) == before
    assert not [c for c in frame.columns if "weight" in c]
    v1 = build.feature_columns(build.build_features(df, cgm_config.FeatureConfig(**FEATURES), 5))
    assert rows.features == v1


# ----------------------------------------------------- (e) smoke per new variant


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_weighted_variant_smoke(name: str, tmp_path) -> None:
    base, k = VARIANTS[name]
    if base == "gbt_reg" and not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load (libgomp.so.1 missing)")
    cfg = make_cfg(variants={name: (base, k)})
    _, rows = rows_for(cfg)
    resolved: dict[str, float] = {}
    fitted = forecast.fit_forecasts(rows, cfg, resolved_weights=resolved)
    assert list(fitted) == [*cfg.forecast.models, name]
    assert resolved[name] >= 1
    pred = fitted[name].predict(rows.held[rows.features])
    assert pred.shape == (len(rows.held),)
    assert np.isfinite(pred).all() and (pred > 20).all() and (pred < 600).all()

    cls = forecast.model_class(name, cfg)
    fitted[name].save(tmp_path / "m.joblib")
    np.testing.assert_allclose(
        cls.load(tmp_path / "m.joblib").predict(rows.held[rows.features]), pred
    )


def test_unknown_variant_or_model_name_is_clear() -> None:
    with pytest.raises(ValueError, match="unknown"):
        forecast.model_class("xgboost", make_cfg())


# ------------------------------------- fit-set low-weight share per patient


def test_low_weight_shares_come_from_fit_rows_only_and_sum_to_100() -> None:
    cfg = make_cfg()
    _, rows = rows_for(cfg)
    table = forecast.low_weight_shares(rows, cfg)
    assert set(table[schema.PATIENT_ID]) == set(rows.fit[schema.PATIENT_ID]) == {"A", "D"}
    y = rows.fit[rows.target]
    for _, r in table.iterrows():
        part = rows.fit[rows.fit[schema.PATIENT_ID] == r[schema.PATIENT_ID]]
        assert r["fit_rows"] == len(part)
        assert r["n_target_below_low"] == int((part[rows.target] < 70).sum())
        assert r["sampling_min"] == int(part[schema.SAMPLING_MIN].iloc[0])
    assert table["pct_of_low_targets"].sum() == pytest.approx(100)
    k_auto = (y >= 70).sum() / (y < 70).sum()
    for k, col in ((10.0, "pct_of_fit_weight_k10"), (k_auto, "pct_of_fit_weight_kauto")):
        assert table[col].sum() == pytest.approx(100)
        a = table.set_index(schema.PATIENT_ID).loc["A"]
        total = k * (y < 70).sum() + (y >= 70).sum()
        expected = 100 * (k * a["n_target_below_low"] + a["fit_rows"] - a["n_target_below_low"])
        assert a[col] == pytest.approx(expected / total)


# ------------------------------------------------------- evaluate-side reporting


def _scored(ref, preds: dict, patients, days, eval_set="unseen_patients", sampling=5):
    n = len(ref)
    out = pd.DataFrame(
        {
            schema.PATIENT_ID: patients,
            schema.TIMESTAMP: pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
            + pd.to_timedelta(np.arange(n) * 5, unit="min"),
            schema.DAY_INDEX: days,
            schema.SAMPLING_MIN: sampling,
            "eval_set": eval_set,
            labels.glucose_target_column(30): np.asarray(ref, float),
        }
    )
    for name, p in preds.items():
        out[forecast.pred_column(name)] = np.asarray(p, float)
    return out


def test_block_reports_both_sides_of_70_and_prediction_stats() -> None:
    ref = np.array([55.0, 65.0, 70.0, 100.0, 150.0, 250.0])
    pred = np.array([60.0, 120.0, 72.0, 65.0, 150.0, 250.0])
    scored = _scored(ref, {"m": pred}, "p05", 0)
    b = forecast.clarke_blocks(scored, labels.glucose_target_column(30), ["m"])["m"]
    r = b["per_patient"][0]
    assert r["n_ref_below_low"] == 2 and r["n_ref_at_or_above_low"] == 4  # 70.0 is not low
    assert r["clarke_below_low"]["n"] == 2 and r["clarke_at_or_above_low"]["n"] == 4
    assert r["clarke_below_low"]["counts"]["D"] == 1  # (65, 120): missed low
    assert r["pct_pred_below_low"] == pytest.approx(100 * 2 / 6)
    assert r["pct_ref_below_low"] == pytest.approx(100 * 2 / 6)
    assert r["min_pred"] == 60.0
    assert list(r)[-2:] == ["rmse", "rmse_below_low"]  # RMSE last


def test_sensor_pools_come_from_sampling_min_and_exclude_the_calibration_patient() -> None:
    n = 3 * 288
    df = pd.concat(
        [
            dipping(n, 1, "A"),
            dipping(n, 4, "D", sampling_min=15),
            dipping(n, 2, "B", sampling_min=15),  # val patient on a 15-min sensor
            dipping(n, 3, "C", sampling_min=15),
        ],
        ignore_index=True,
    )
    cfg = make_cfg(variants={"hgb_reg_w10": ("hgb_reg", 10.0)})
    _, rows = rows_for(cfg, df=df)
    scored = forecast.predict_held_out(rows, forecast.fit_forecasts(rows, cfg))
    pooled = forecast.clarke_blocks(scored, rows.target, forecast.model_names(cfg))["hgb_reg"][
        "pooled"
    ]
    held = rows.held[rows.held["eval_set"] != "calibration_val"]
    want_15 = held[held[schema.SAMPLING_MIN] == 15]
    want_5 = held[held[schema.SAMPLING_MIN] == 5]
    assert set(want_15[schema.PATIENT_ID]) == {"C", "D"}  # B (calibration) is not in it
    assert pooled["sensor_15min"]["n"] == len(want_15)
    assert pooled["sensor_5min"]["n"] == len(want_5)
    assert pooled["sensor_15min"]["n"] + pooled["sensor_5min"]["n"] == pooled["all_held_out"]["n"]


def _two_patient_scored(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 2 * 10 * 288  # two patients, ten days each
    ref = np.clip(130 + 50 * np.sin(np.linspace(0, 60 * np.pi, n)) + rng.normal(0, 8, n), 40, 400)
    good = ref + rng.normal(0, 5, n)  # tracks lows well
    flat = np.maximum(ref, 95) + rng.normal(0, 5, n)  # never predicts low: misses every low
    patients = np.repeat(["p05", "p11"], n // 2)
    days = np.tile(np.repeat(np.arange(10), 288), 2)
    return _scored(ref, {"good": good, "flat": flat, "same": flat.copy()}, patients, days)


def _boot(scored, pairs, seed=42):
    return forecast.bootstrap_low_ab(
        scored,
        labels.glucose_target_column(30),
        ["good", "flat", "same"],
        pairs,
        low_mgdl=70,
        resamples=500,
        ci_level=0.95,
        seed=seed,
    )


def test_bootstrap_resamples_patient_days_and_is_deterministic() -> None:
    scored = _two_patient_scored()
    a = _boot(scored, {"good": "flat"})
    b = _boot(scored, {"good": "flat"})
    assert a == b
    pool = a["all_held_out"]
    assert pool["n_blocks"] == 20  # 2 patients x 10 days
    for m in ("good", "flat"):
        lo, hi = pool["models"][m]["ci"]
        assert lo <= pool["models"][m]["ab_below_low"] <= hi
    clarke = forecast.clarke_blocks(scored, labels.glucose_target_column(30), ["good"])
    assert pool["models"]["good"]["ab_below_low"] == pytest.approx(
        clarke["good"]["pooled"]["all_held_out"]["clarke_below_low"]["percent_AB"]
    )


def test_paired_interval_is_zero_for_identical_models_and_positive_for_a_real_gain() -> None:
    scored = _two_patient_scored()
    res = _boot(scored, {"same": "flat", "good": "flat"})["all_held_out"]["paired"]
    assert res["same"]["diff"] == 0 and res["same"]["ci"] == [0.0, 0.0]
    assert res["good"]["diff"] > 0 and res["good"]["ci"][0] > 0


def _decision_input(gain_ci_low: float, high_base: float, high_variant: float) -> dict:
    def clarke(ab_high: float) -> dict:
        return {"pooled": {"all_held_out": {"clarke_at_or_above_low": {"percent_AB": ab_high}}}}

    return {
        "clarke": {"v": clarke(high_variant), "b": clarke(high_base)},
        "bootstrap": {"all_held_out": {"paired": {"v": {"diff": 5.0, "ci": [gain_ci_low, 9.0]}}}},
    }


@pytest.mark.parametrize(
    ("ci_30", "ci_60", "drop_30", "drop_60", "passes"),
    [
        (0.1, 0.1, 0.0, 1.0, True),  # drop of exactly 1.0 point is allowed
        (0.0, 0.1, 0.0, 0.0, False),  # interval touching 0 is not above 0
        (0.1, -2.0, 0.0, 0.0, False),  # must pass at both horizons
        (0.1, 0.1, 0.0, 1.01, False),  # cost above 70 too high
    ],
)
def test_decision_rule(ci_30, ci_60, drop_30, drop_60, passes) -> None:
    by_h = {
        "30": _decision_input(ci_30, 99.0, 99.0 - drop_30),
        "60": _decision_input(ci_60, 97.0, 97.0 - drop_60),
    }
    out = forecast.weighting_decision(by_h, {"v": "b"}, max_drop_pts=1.0)
    assert out["variants"]["v"]["pass_all"] is passes
    assert out["recommended"] == (["v"] if passes else [])
