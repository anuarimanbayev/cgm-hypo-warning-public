"""Rule 2: features use only information available at prediction time.

The decisive test perturbs everything after time t and asserts that no feature at or
before t changes. The others pin exact values for the individual feature families.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import FeatureConfig
from cgm.data import schema
from cgm.features.build import build_features, feature_columns

EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
CFG = FeatureConfig(
    lag_steps=[1, 2, 3, 6, 12],
    rolling_windows_min=[15, 30, 60],
    insulin_action_hours=4.0,
    carb_absorption_hours=2.0,
    time_of_day=True,
)


def canonical(n: int, seed: int = 0, patient: str = "A", breaks: list[int] | None = None):
    rng = np.random.default_rng(seed)
    offsets = 6 * 60 + np.arange(n) * 5
    segment = np.zeros(n, dtype=int)
    for b in breaks or []:
        segment[b:] += 1
    insulin = np.where(rng.random(n) < 0.05, rng.uniform(0.5, 5, n), np.nan)
    carbs = np.where(rng.random(n) < 0.05, rng.uniform(10, 60, n), np.nan)
    df = pd.DataFrame(
        {
            schema.PATIENT_ID: patient,
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(offsets, unit="min"),
            schema.DAY_INDEX: offsets // 1440,
            schema.SEGMENT_ID: segment,
            schema.TIME_OF_DAY_MIN: offsets % 1440,
            schema.SAMPLING_MIN: 5,
            schema.GLUCOSE: rng.uniform(60, 250, n),
            schema.INSULIN: insulin,
            schema.CARBS: carbs,
            schema.HEART_RATE: rng.uniform(50, 120, n),
            schema.STEPS: rng.integers(0, 200, n).astype(float),
            schema.CALORIES: rng.uniform(0, 10, n),
            schema.ACTIVITY: None,
        }
    )
    return df[schema.CANONICAL_COLUMNS]


# ------------------------------------------------------------------ no leakage


@pytest.mark.parametrize("t", [0, 1, 13, 100, 250, 298])
def test_perturbing_the_future_changes_no_feature_at_or_before_t(t: int) -> None:
    df = canonical(300, breaks=[120])
    base = build_features(df, CFG, 5)
    cols = feature_columns(base)

    rng = np.random.default_rng(99)
    future = df.copy()
    fut = future.index > t
    for col in (schema.GLUCOSE, schema.INSULIN, schema.CARBS, schema.HEART_RATE, schema.STEPS):
        future.loc[fut, col] = rng.uniform(0, 500, fut.sum())
    future.loc[fut & (future.index % 3 == 0), schema.GLUCOSE] = np.nan  # and some dropouts

    got = build_features(future, CFG, 5)
    pd.testing.assert_frame_equal(got.loc[:t, cols], base.loc[:t, cols])
    # sanity: the perturbation did reach the features after t
    assert not got.loc[t + 1 :, cols].equals(base.loc[t + 1 :, cols])


def test_features_never_cross_a_segment_boundary() -> None:
    df = canonical(200, breaks=[80])
    joined = build_features(df, CFG, 5)
    alone = build_features(df[df[schema.SEGMENT_ID] == 1].reset_index(drop=True), CFG, 5)
    cols = feature_columns(joined)
    pd.testing.assert_frame_equal(
        joined.loc[joined[schema.SEGMENT_ID] == 1, cols].reset_index(drop=True), alone[cols]
    )
    first = joined.loc[joined[schema.SEGMENT_ID] == 1].iloc[0]
    assert np.isnan(first["glucose_lag_1"])  # nothing from segment 0 leaks in
    assert first["insulin_on_board"] == (
        0.0 if np.isnan(first[schema.INSULIN]) else first[schema.INSULIN]
    )


def test_config_rejects_lag_zero() -> None:
    with pytest.raises(ValueError, match="past-only"):
        FeatureConfig(lag_steps=[0, 1])


# ------------------------------------------------------------- exact values


def test_lags_diffs_and_trailing_windows_are_exact() -> None:
    df = canonical(50)
    out = build_features(df, CFG, 5)
    g = df[schema.GLUCOSE].to_numpy()
    assert out.loc[10, "glucose_lag_3"] == g[7]
    assert out.loc[10, "glucose_diff_3"] == pytest.approx(g[10] - g[7])
    assert np.isnan(out.loc[2, "glucose_lag_3"])
    assert out.loc[10, "glucose_roll_mean_30"] == pytest.approx(g[5:11].mean())  # 6 slots incl. t
    assert out.loc[10, "glucose_roll_min_60"] == pytest.approx(g[0:11].min())  # truncated at start
    assert out.loc[2, "glucose_roll_mean_15"] == pytest.approx(g[0:3].mean())


def test_on_board_is_a_decayed_sum_of_past_entries() -> None:
    df = canonical(60)
    df[schema.INSULIN] = np.nan
    df[schema.CARBS] = np.nan
    df.loc[10, schema.INSULIN] = 4.0
    df.loc[22, schema.INSULIN] = 2.0
    df.loc[5, schema.CARBS] = 30.0
    out = build_features(df, CFG, 5)
    d_ins = np.exp(-(5 / 60) / 4.0)
    d_carb = np.exp(-(5 / 60) / 2.0)
    assert out.loc[9, "insulin_on_board"] == 0.0
    assert out.loc[10, "insulin_on_board"] == pytest.approx(4.0)
    assert out.loc[15, "insulin_on_board"] == pytest.approx(4.0 * d_ins**5)
    assert out.loc[30, "insulin_on_board"] == pytest.approx(4.0 * d_ins**20 + 2.0 * d_ins**8)
    assert out.loc[17, "carbs_on_board"] == pytest.approx(30.0 * d_carb**12)


def test_time_of_day_is_real_clock_time() -> None:
    out = build_features(canonical(12), CFG, 5)  # starts at 06:00
    assert out.loc[0, "tod_sin"] == pytest.approx(np.sin(2 * np.pi * 6 / 24))
    assert out.loc[0, "tod_cos"] == pytest.approx(np.cos(2 * np.pi * 6 / 24))


def test_feature_columns_exclude_ids_labels_and_raw_signals() -> None:
    out = build_features(canonical(20), CFG, 5)
    out["hypo_60min"] = 0.0
    cols = feature_columns(out)
    assert cols[:2] == [schema.GLUCOSE, schema.SAMPLING_MIN]
    assert not (set(cols) - {schema.GLUCOSE, schema.SAMPLING_MIN}) & set(schema.CANONICAL_COLUMNS)
    assert "hypo_60min" not in cols
    assert {"glucose_lag_1", "insulin_on_board", "carbs_on_board", "tod_sin"} <= set(cols)
