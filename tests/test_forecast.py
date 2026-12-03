"""Glucose forecast head: target, rows, registry and Clarke scoring (rule 6, pass 1 of 2).

The forecast target is glucose_at(t + h), looked up by exact timestamp inside the same
(patient, segment). It is a label, not a feature: it never enters the feature matrix, and
rows whose target or current reading is missing are dropped, never filled.

Spec for (pass 2):

    cgm.labels.glucose_target_column(h)            -> "glucose_target_{h}min"
    cgm.labels.make_glucose_targets(df, horizons)  -> frame, same index as df, target columns only
    cgm.forecast.prepare(df, cfg)                  -> (frame with split/period/features/targets,
                                                       feature list frozen before targets join)
    cgm.forecast.forecast_rows(frame, cfg, h)      -> ForecastRows(fit, calib, held, features,
                                                       target); held has an ``eval_set`` column
    cgm.forecast.fit_forecasts(rows, cfg)          -> {model name: fitted regressor}
    cgm.forecast.predict_held_out(rows, fitted)    -> held rows + one pred_column(name) per model
    cgm.forecast.clarke_blocks(scored, target, models, low_mgdl=70)
    cgm.models.forecast_registry.FORECAST_MODELS / get_forecast_model_class(name)

Modules are imported, not names, so a missing name fails its own tests instead of the
whole file. ``cgm.forecast`` and ``cgm.models.forecast_registry`` do not exist before pass 2,
so they are resolved lazily on first attribute access: each test that needs them fails with
ModuleNotFoundError on its own, and collection never aborts. Every series here is
hand-written; no real data.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from cgm import config as cgm_config
from cgm import labels
from cgm.data import schema, splits
from cgm.features import build
from cgm.models import gbt, registry
from tests.conftest import REPO_ROOT


class _LazyModule:
    """Import ``name`` on first attribute access, so a missing module fails per test."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(self._name), attr)


forecast = _LazyModule("cgm.forecast")
forecast_registry = _LazyModule("cgm.models.forecast_registry")

EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
HORIZONS = [30, 60]
FEATURES = {
    "lag_steps": [1, 2, 3, 6, 12],
    "rolling_windows_min": [15, 30, 60],
    "insulin_action_hours": 4.0,
    "carb_absorption_hours": 2.0,
    "time_of_day": True,
}
TINY_PARAMS = {
    "hgb_reg": {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5},
    "gbt_reg": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5},
}
ALL_FORECAST_MODELS = ["persistence", "hgb_reg", "gbt_reg"]


def available_models() -> list[str]:
    if gbt.lightgbm_available():
        return ALL_FORECAST_MODELS
    return [m for m in ALL_FORECAST_MODELS if m != "gbt_reg"]


def make_cfg(split: dict | None = None, models: list[str] | None = None) -> cgm_config.Config:
    split = split or {
        "val_patients": ["B"],
        "test_patients": ["C"],
        "time_holdout_frac": 0.2,
        "purge_gap_minutes": 420,
    }
    return cgm_config.Config.model_validate(
        {
            "run": {"name": "test_forecast"},
            "split": split,
            "features": FEATURES,
            "forecast": {
                "horizons_min": HORIZONS,
                "models": models or available_models(),
                "params": TINY_PARAMS,
            },
        }
    )


def series(
    minutes,
    glucose,
    patient: str = "A",
    segment=None,
    sampling_min: int = 5,
) -> pd.DataFrame:
    """Canonical frame from explicit minute offsets (after 06:00 on the synthetic epoch)."""
    minutes = np.asarray(minutes, dtype=int)
    n = len(minutes)
    offsets = 6 * 60 + minutes
    seg = np.zeros(n, dtype=int) if segment is None else np.asarray(segment, dtype=int)
    df = pd.DataFrame(
        {
            schema.PATIENT_ID: patient,
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(offsets, unit="min"),
            schema.DAY_INDEX: offsets // 1440,
            schema.SEGMENT_ID: seg,
            schema.TIME_OF_DAY_MIN: offsets % 1440,
            schema.SAMPLING_MIN: sampling_min,
            schema.GLUCOSE: np.asarray(glucose, dtype=float),
            schema.INSULIN: np.nan,
            schema.CARBS: np.nan,
            schema.HEART_RATE: np.nan,
            schema.STEPS: np.nan,
            schema.CALORIES: np.nan,
            schema.ACTIVITY: None,
        }
    )
    return df[schema.CANONICAL_COLUMNS]


def noisy(n: int, seed: int, patient: str, nan_frac: float = 0.1, breaks=()) -> pd.DataFrame:
    """A 5-min series with random dropouts, insulin/carb entries and optional segment breaks."""
    rng = np.random.default_rng(seed)
    g = 140 + 50 * np.sin(np.linspace(0, 12 * np.pi, n)) + rng.normal(0, 8, n)
    g = np.clip(g, 40, 400)
    g[rng.random(n) < nan_frac] = np.nan
    segment = np.zeros(n, dtype=int)
    for b in breaks:
        segment[b:] += 1
    df = series(np.arange(n) * 5, g, patient=patient, segment=segment)
    df[schema.INSULIN] = np.where(rng.random(n) < 0.03, rng.uniform(0.5, 5, n), np.nan)
    df[schema.CARBS] = np.where(rng.random(n) < 0.03, rng.uniform(10, 60, n), np.nan)
    return df


def three_patients(days: int = 3) -> pd.DataFrame:
    """A (train), B (val), C (test): long enough for a 20 % holdout behind a 7 h purge."""
    n = days * 288
    return pd.concat(
        [noisy(n, 1, "A", breaks=[400]), noisy(n, 2, "B"), noisy(n, 3, "C", breaks=[300])],
        ignore_index=True,
    )


def observed_lookup(df: pd.DataFrame) -> dict:
    """(patient, segment, ts) -> observed glucose; the brute-force reference for targets."""
    obs = df[df[schema.GLUCOSE].notna()]
    keys = zip(obs[schema.PATIENT_ID], obs[schema.SEGMENT_ID], obs[schema.TIMESTAMP], strict=True)
    return dict(zip(keys, obs[schema.GLUCOSE], strict=True))


def expected_target(lookup: dict, row: pd.Series, h: int) -> float:
    key = (row[schema.PATIENT_ID], row[schema.SEGMENT_ID], row[schema.TIMESTAMP])
    return lookup.get((key[0], key[1], key[2] + pd.Timedelta(minutes=h)), np.nan)


def keys(frame: pd.DataFrame) -> set:
    return set(zip(frame[schema.PATIENT_ID], frame[schema.TIMESTAMP], strict=True))


# ----------------------------------------------------------- (a) target definition


def test_target_column_name() -> None:
    assert labels.glucose_target_column(30) == "glucose_target_30min"
    assert labels.glucose_target_column(60) == "glucose_target_60min"
    assert not labels.glucose_target_column(60).startswith("hypo_")


def test_target_equals_reading_exactly_h_later_5min() -> None:
    g = 100 + np.arange(30, dtype=float)  # distinct values: a wrong offset cannot match
    a = series(np.arange(30) * 5, g, patient="A")
    b = series(np.arange(30) * 5, g + 500, patient="B")  # same timestamps, other patient
    df = pd.concat([a, b], ignore_index=True)
    out = labels.make_glucose_targets(df, HORIZONS)

    assert list(out.columns) == [labels.glucose_target_column(h) for h in HORIZONS]
    assert out.index.equals(df.index)
    for h in HORIZONS:
        k = h // 5
        col = out[labels.glucose_target_column(h)].to_numpy()
        for offset, base in ((0, g), (30, g + 500)):
            np.testing.assert_array_equal(col[offset : offset + 30 - k], base[k:])
            assert np.isnan(col[offset + 30 - k : offset + 30]).all()


def test_target_is_by_timestamp_not_row_position() -> None:
    g = 100 + np.arange(30, dtype=float)
    df = series(np.arange(30) * 5, g)
    shuffled = df.sample(frac=1.0, random_state=0)
    out = labels.make_glucose_targets(shuffled, HORIZONS)
    assert out.index.equals(shuffled.index)
    in_order = out.loc[df.index, labels.glucose_target_column(30)].to_numpy()
    np.testing.assert_array_equal(in_order[:24], g[6:])


def test_target_equals_reading_exactly_h_later_15min() -> None:
    g15 = 100 + 3 * np.arange(20, dtype=float)
    sparse = series(np.arange(20) * 15, g15, sampling_min=15)
    out = labels.make_glucose_targets(sparse, HORIZONS)
    np.testing.assert_array_equal(out[labels.glucose_target_column(30)].to_numpy()[:18], g15[2:])
    np.testing.assert_array_equal(out[labels.glucose_target_column(60)].to_numpy()[:16], g15[4:])

    # the same sensor on the stitched 5-min grid: NaN between readings, same targets
    grid = np.full(58, np.nan)
    grid[::3] = g15
    padded = series(np.arange(58) * 5, grid, sampling_min=15)
    out_grid = labels.make_glucose_targets(padded, HORIZONS)
    reading_slots = np.arange(0, 58, 3)
    for h in HORIZONS:
        col = labels.glucose_target_column(h)
        np.testing.assert_array_equal(out_grid[col].to_numpy()[reading_slots], out[col].to_numpy())


def test_target_uses_exact_timestamp_not_nearest() -> None:
    # readings at t+55 and t+65 but no row at t+60: no nearest-neighbour, no tolerance
    df = series([0, 25, 30, 35, 55, 65], [100, 110, 120, 130, 140, 150])
    out = labels.make_glucose_targets(df, HORIZONS)
    assert out.loc[0, labels.glucose_target_column(30)] == 120
    assert np.isnan(out.loc[0, labels.glucose_target_column(60)])
    assert out.loc[1, labels.glucose_target_column(30)] == 140  # 25 + 30 = 55
    assert np.isnan(out.loc[2, labels.glucose_target_column(30)])  # 30 + 30 = 60: no row


# ---------------------------------------------- (b) missing targets are dropped


def test_target_nan_when_future_missing_or_nan() -> None:
    g = 100 + np.arange(20, dtype=float)
    g[10] = np.nan  # reading at slot 10 is NaN
    df = series(np.arange(20) * 5, g)
    out = labels.make_glucose_targets(df, HORIZONS)
    t30 = out[labels.glucose_target_column(30)].to_numpy()
    assert np.isnan(t30[4])  # 4 + 6 = 10, the NaN reading: not filled from 9 or 11
    assert t30[3] == g[9] and t30[5] == g[11]
    assert np.isnan(t30[14:]).all()  # past the end of the data


def test_target_nan_across_gap() -> None:
    # rows stop at 55 min and resume at 100 min, same segment id: t + h has no row
    minutes = [*range(0, 60, 5), *range(100, 160, 5)]
    df = series(minutes, 100 + np.arange(len(minutes), dtype=float))
    out = labels.make_glucose_targets(df, HORIZONS)
    by_min = dict(zip(minutes, out[labels.glucose_target_column(60)], strict=True))
    assert np.isnan(by_min[0])  # 60 is in the gap
    assert np.isnan(by_min[35])  # 95 is in the gap
    assert by_min[40] == df.loc[minutes.index(100), schema.GLUCOSE]  # 100 exists
    by_min30 = dict(zip(minutes, out[labels.glucose_target_column(30)], strict=True))
    assert by_min30[25] == df.loc[minutes.index(55), schema.GLUCOSE]
    assert np.isnan(by_min30[30])  # 60 is in the gap


def test_target_nan_when_t_plus_h_is_next_segment() -> None:
    # contiguous timestamps, segment break at slot 10: t + h exists but in segment 1
    g = 100 + np.arange(24, dtype=float)
    seg = np.r_[np.zeros(10, int), np.ones(14, int)]
    df = series(np.arange(24) * 5, g, segment=seg)
    out = labels.make_glucose_targets(df, HORIZONS)
    t30 = out[labels.glucose_target_column(30)].to_numpy()
    np.testing.assert_array_equal(t30[:4], g[6:10])  # stays inside segment 0
    assert np.isnan(t30[4:10]).all()  # numerically present at slots 10..15, other segment
    np.testing.assert_array_equal(t30[10:18], g[16:24])  # segment 1 on its own


def test_forecast_rows_drop_never_interpolate() -> None:
    df = three_patients()
    cfg = make_cfg()
    frame, _ = forecast.prepare(df, cfg)
    lookup = observed_lookup(df)
    stamped = splits.assign_splits(df, cfg.split, cfg.run.seed)

    for h in HORIZONS:
        rows = forecast.forecast_rows(frame, cfg, h)
        target = labels.glucose_target_column(h)
        assert rows.target == target

        exp = stamped.assign(_y=[expected_target(lookup, r, h) for _, r in stamped.iterrows()])
        ok = exp[schema.GLUCOSE].notna() & exp["_y"].notna()
        split, period = exp[schema.SPLIT], exp[schema.PERIOD]
        want = {
            "fit": exp[ok & (split == splits.TRAIN) & (period == splits.FIT)],
            "later_period": exp[ok & (split == splits.TRAIN) & (period == splits.HOLDOUT)],
            "unseen_patients": exp[ok & (split == splits.TEST)],
            "calibration_val": exp[ok & (split == splits.VAL)],
        }
        assert keys(rows.fit) == keys(want["fit"])
        assert keys(rows.calib) == keys(want["calibration_val"])
        for name in ("later_period", "unseen_patients", "calibration_val"):
            got = rows.held[rows.held["eval_set"] == name]
            assert keys(got) == keys(want[name]), name
            assert len(got) == len(want[name])

        for part in (rows.fit, rows.calib, rows.held):
            assert part[target].notna().all() and part[schema.GLUCOSE].notna().all()
            # every target is an observed reading at exactly t + h, never a blend
            expected = [expected_target(lookup, r, h) for _, r in part.iterrows()]
            np.testing.assert_array_equal(part[target].to_numpy(), np.asarray(expected))


# ---------------------------------------------------------------- (c) leakage


def test_target_not_in_feature_columns() -> None:
    df = three_patients(days=2)
    frame, features = forecast.prepare(df, make_cfg(split={"time_holdout_frac": 0.2}))
    targets = [labels.glucose_target_column(h) for h in HORIZONS]
    assert set(targets) <= set(frame.columns)
    assert not set(targets) & set(features)
    assert not set(targets) & set(build.feature_columns(frame))
    # the classifier's v1.0 feature list is unchanged by the forecast head
    v1 = build.feature_columns(build.build_features(df, cgm_config.FeatureConfig(**FEATURES), 5))
    assert features == v1
    for h in HORIZONS:
        rows = forecast.forecast_rows(frame, make_cfg(split={"time_holdout_frac": 0.2}), h)
        assert rows.target not in rows.features
        assert rows.features == features


@pytest.mark.parametrize("t", [0, 13, 100, 250])
def test_perturbing_future_leaves_features_at_t_unchanged_with_targets_joined(t: int) -> None:
    # regression-side twin of tests/test_features_no_leakage.py (that file is untouched)
    cfg = make_cfg(split={"val_patient_frac": 0, "test_patient_frac": 0})
    df = noisy(300, 0, "A", nan_frac=0.0, breaks=[120])
    base, features = forecast.prepare(df, cfg)

    rng = np.random.default_rng(99)
    future = df.copy()
    fut = future.index > t
    for col in (schema.GLUCOSE, schema.INSULIN, schema.CARBS):
        future.loc[fut, col] = rng.uniform(0, 500, fut.sum())
    future.loc[fut & (future.index % 3 == 0), schema.GLUCOSE] = np.nan

    got, got_features = forecast.prepare(future, cfg)
    assert got_features == features
    pd.testing.assert_frame_equal(got.loc[:t, features], base.loc[:t, features])
    # sanity: the perturbation reaches the targets at or before t, so they are not features
    target = labels.glucose_target_column(30)
    assert not got.loc[:t, target].equals(base.loc[:t, target])


# ------------------------------------------------------------ (d) split boundary


@pytest.mark.parametrize("h", HORIZONS)
def test_no_fit_row_targets_at_or_after_holdout_start(h: int) -> None:
    df = three_patients()
    cfg = make_cfg()
    frame, _ = forecast.prepare(df, cfg)
    rows = forecast.forecast_rows(frame, cfg, h)
    holdout = frame[frame[schema.PERIOD] == splits.HOLDOUT]
    start = holdout.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].min()

    assert len(rows.fit) and set(rows.fit[schema.PATIENT_ID]) == {"A"}
    target_ts = rows.fit[schema.TIMESTAMP] + pd.Timedelta(minutes=h)
    assert (target_ts < rows.fit[schema.PATIENT_ID].map(start)).all()


@pytest.mark.parametrize("h", HORIZONS)
def test_without_the_purge_fit_targets_would_cross_the_cut(h: int) -> None:
    # negative control: it is the purge gap, not luck, that keeps fit targets before the cut
    df = three_patients()
    cfg = make_cfg(
        split={
            "val_patients": ["B"],
            "test_patients": ["C"],
            "time_holdout_frac": 0.2,
            "purge_gap_minutes": 0,
        }
    )
    stamped = splits.assign_splits(df, cfg.split, cfg.run.seed)
    target = labels.make_glucose_targets(stamped, [h])[labels.glucose_target_column(h)]
    fit = stamped[
        (stamped[schema.SPLIT] == splits.TRAIN)
        & (stamped[schema.PERIOD] == splits.FIT)
        & target.notna()
    ]
    start = (
        stamped[stamped[schema.PERIOD] == splits.HOLDOUT]
        .groupby(schema.PATIENT_ID)[schema.TIMESTAMP]
        .min()
    )
    crosses = fit[schema.TIMESTAMP] + pd.Timedelta(minutes=h) >= fit[schema.PATIENT_ID].map(start)
    assert crosses.any()


# --------------------------------------------------------------- (e) persistence


def test_persistence_predicts_glucose_at_t_exactly() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {schema.GLUCOSE: rng.uniform(40, 400, 50).round(1), "other": rng.normal(size=50)}
    )
    model = forecast_registry.get_forecast_model_class("persistence")({}, seed=0)
    model.fit(X, rng.uniform(40, 400, 50))
    np.testing.assert_array_equal(model.predict(X), X[schema.GLUCOSE].to_numpy())


def test_nan_glucose_at_t_row_dropped_not_filled() -> None:
    df = three_patients()
    cfg = make_cfg()
    nan_at_t = df[df[schema.GLUCOSE].isna()]
    assert len(nan_at_t)  # the fixture has dropouts
    frame, _ = forecast.prepare(df, cfg)
    for h in HORIZONS:
        rows = forecast.forecast_rows(frame, cfg, h)
        for part in (rows.fit, rows.calib, rows.held):
            assert not keys(part) & keys(nan_at_t)

    model = forecast_registry.get_forecast_model_class("persistence")({}, seed=0)
    X = pd.DataFrame({schema.GLUCOSE: [120.0, np.nan, 90.0]})
    model.fit(X.dropna(), np.array([110.0, 95.0]))
    with pytest.raises(ValueError):
        model.predict(X)


# ------------------------------------------------------------- (f) comparability


@pytest.mark.parametrize("h", HORIZONS)
def test_all_models_scored_on_identical_rows(h: int) -> None:
    df = three_patients()
    cfg = make_cfg()
    frame, _ = forecast.prepare(df, cfg)
    rows = forecast.forecast_rows(frame, cfg, h)
    fitted = forecast.fit_forecasts(rows, cfg)
    assert list(fitted) == cfg.forecast.models

    scored = forecast.predict_held_out(rows, fitted)
    assert scored.index.equals(rows.held.index)
    for name in fitted:
        pred = scored[forecast.pred_column(name)]
        assert len(pred) == len(rows.held) and np.isfinite(pred).all()
    # persistence is handed the reading at t itself, whatever the feature list holds
    np.testing.assert_array_equal(
        scored[forecast.pred_column("persistence")].to_numpy(),
        rows.held[schema.GLUCOSE].to_numpy(),
    )

    blocks = forecast.clarke_blocks(scored, rows.target, list(fitted))
    sizes = {
        name: (
            [(r["patient"], r["eval_set"], r["n"], r["n_ref_below_low"]) for r in b["per_patient"]],
            {k: v["n"] for k, v in b["pooled"].items()},
        )
        for name, b in blocks.items()
    }
    first = next(iter(sizes.values()))
    assert all(s == first for s in sizes.values())


def test_pooled_held_out_excludes_the_calibration_patient() -> None:
    df = three_patients()
    cfg = make_cfg()
    frame, _ = forecast.prepare(df, cfg)
    rows = forecast.forecast_rows(frame, cfg, 30)
    scored = forecast.predict_held_out(rows, forecast.fit_forecasts(rows, cfg))
    pooled = forecast.clarke_blocks(scored, rows.target, cfg.forecast.models)["persistence"][
        "pooled"
    ]
    later = int((rows.held["eval_set"] == "later_period").sum())
    unseen = int((rows.held["eval_set"] == "unseen_patients").sum())
    assert pooled["later_period"]["n"] == later
    assert pooled["unseen_patients"]["n"] == unseen
    assert pooled["all_held_out"]["n"] == later + unseen
    assert "calibration_val" not in pooled
    # p06-style rows are still reported per patient, just never pooled
    per_patient = forecast.clarke_blocks(scored, rows.target, cfg.forecast.models)["persistence"][
        "per_patient"
    ]
    assert any(r["eval_set"] == "calibration_val" for r in per_patient)


# ----------------------------------------------------------- (g) registry smoke


def test_registry_has_forecast_models() -> None:
    assert set(forecast_registry.FORECAST_MODELS) == set(ALL_FORECAST_MODELS)
    assert set(forecast_registry.FORECAST_MODELS).isdisjoint(registry.MODELS)
    with pytest.raises(ValueError, match="unknown"):
        forecast_registry.get_forecast_model_class("xgboost")


def _regression_data(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            schema.GLUCOSE: rng.uniform(60, 250, n),
            "glucose_diff_1": rng.normal(0, 5, n),
            "insulin_on_board": rng.uniform(0, 4, n),
        }
    )
    y = X[schema.GLUCOSE] + 6 * X["glucose_diff_1"] - 8 * X["insulin_on_board"]
    return X, (y + rng.normal(0, 5, n)).to_numpy()


@pytest.mark.parametrize("name", ALL_FORECAST_MODELS)
def test_forecast_model_smoke(name: str, tmp_path) -> None:
    if name == "gbt_reg" and not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load (libgomp.so.1 missing); install libgomp1")
    X, y = _regression_data(300, 0)
    X_val, y_val = _regression_data(100, 1)
    cls = forecast_registry.get_forecast_model_class(name)
    model = cls(TINY_PARAMS.get(name, {}), seed=0).fit(X, y, X_val=X_val, y_val=y_val)

    pred = model.predict(X_val)
    assert pred.shape == (100,)
    assert np.isfinite(pred).all()
    assert (pred > 20).all() and (pred < 600).all()  # mg/dL, not mmol/L

    model.save(tmp_path / "m.joblib")
    again = cls.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(again.predict(X_val), pred)
    np.testing.assert_allclose(again.predict(X_val[list(reversed(X_val.columns))]), pred)


# --------------------------------------------------- (h) units guard in the pipeline


def _scored_frame(ref: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """Real-shaped scored held-out frame: patient, eval_set, reference, one model column."""
    n = len(ref)
    return pd.DataFrame(
        {
            schema.PATIENT_ID: np.where(np.arange(n) < n // 2, "p05", "p11"),
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(np.arange(n) * 5, unit="min"),
            "eval_set": "unseen_patients",
            labels.glucose_target_column(30): ref,
            forecast.pred_column("persistence"): pred,
        }
    )


def test_evaluate_raises_on_mmol_reference() -> None:
    rng = np.random.default_rng(0)
    mmol = rng.uniform(3.5, 12.0, 200).round(1)
    scored = _scored_frame(mmol, mmol + 0.2)
    with pytest.raises(ValueError, match="mmol"):
        forecast.clarke_blocks(scored, labels.glucose_target_column(30), ["persistence"])


def test_evaluate_accepts_mgdl_and_reports_low_reference_n() -> None:
    rng = np.random.default_rng(0)
    ref = rng.uniform(80, 250, 200)
    ref[:5] = [55.0, 60.0, 62.0, 65.0, 69.0]  # five low references, all for p05
    ref[150] = 70.0  # p11: exactly 70 is not low (strict < 70, as for the hypo label)
    scored = _scored_frame(ref, ref + 5)
    blocks = forecast.clarke_blocks(scored, labels.glucose_target_column(30), ["persistence"])
    per = {r["patient"]: r for r in blocks["persistence"]["per_patient"]}
    assert per["p05"]["n"] == 100 and per["p05"]["n_ref_below_low"] == 5
    assert per["p11"]["n_ref_below_low"] == 0
    assert per["p05"]["clarke"]["n"] == 100
    assert per["p05"]["clarke_below_low"]["n"] == 5
    assert per["p11"]["clarke_below_low"] is None  # no low readings: reported, not scored
    pooled = blocks["persistence"]["pooled"]["all_held_out"]
    assert pooled["n"] == 200
    assert pooled["n_ref_below_low"] == 5
    assert pooled["clarke_below_low"]["n"] == 5


# ------------------------------------------------------------------- (i) config


def test_repo_config_has_forecast_section() -> None:
    cfg = cgm_config.load_config(REPO_ROOT / "config.yaml")
    assert cfg.forecast.horizons_min == [30, 60]
    assert cfg.forecast.models == ALL_FORECAST_MODELS


@pytest.mark.parametrize("bad", [[20], [30, 50], [0], []])
def test_forecast_horizons_must_be_positive_multiples_of_15(bad: list[int]) -> None:
    with pytest.raises(ValueError):
        cgm_config.ForecastConfig(horizons_min=bad, models=["persistence"])
