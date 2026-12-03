"""Assemble the feature matrix. The only public entry point for feature computation.

tests/test_features_no_leakage.py perturbs every value after time t and asserts that no
feature at or before t changes. Any new feature must pass it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm.config import FeatureConfig
from cgm.data import schema
from cgm.features.insulin_carbs import on_board_features
from cgm.features.lags import glucose_lag_features
from cgm.labels import TARGET_PREFIX

ORDER = [schema.PATIENT_ID, schema.SEGMENT_ID, schema.TIMESTAMP]
NON_FEATURE_COLUMNS = set(schema.CANONICAL_COLUMNS) | {schema.SPLIT, schema.PERIOD}
LABEL_PREFIXES = ("hypo_", TARGET_PREFIX)  # hypo labels and glucose forecast targets
GRID_MINUTES = schema.RAW_SLOT_MIN  # the stitched grid every lag step is counted on


def build_features(df: pd.DataFrame, cfg: FeatureConfig, sampling_minutes: int) -> pd.DataFrame:
    """Return ``df`` sorted by patient, segment, time with all feature columns appended."""
    out = df.sort_values(ORDER, kind="stable").reset_index(drop=True)
    out = glucose_lag_features(out, cfg, sampling_minutes)
    out = on_board_features(out, cfg, sampling_minutes)
    if cfg.time_of_day:
        angle = 2 * np.pi * out[schema.TIME_OF_DAY_MIN] / (24 * 60)
        out = out.assign(tod_sin=np.sin(angle), tod_cos=np.cos(angle))
    return out


def feature_columns(df: pd.DataFrame, cfg: FeatureConfig | None = None) -> list[str]:
    """Model inputs: the current reading, the sensor rate (so a 15-min patient's mostly-NaN
    5-min lags can be interpreted), and every column build_features added.

    ``cfg.include_sampling_min = False`` drops the sensor rate; ``cfg.sensor_blind`` drops
    the lag/diff columns whose offset is not a multiple of 15 min (always NaN on a 15-min
    sensor). ``None`` or the defaults give the full list."""
    generated = [
        c for c in df.columns if c not in NON_FEATURE_COLUMNS and not c.startswith(LABEL_PREFIXES)
    ]
    columns = [schema.GLUCOSE, schema.SAMPLING_MIN, *generated]
    if cfg is None:
        return columns
    drop = set() if cfg.include_sampling_min else {schema.SAMPLING_MIN}
    if cfg.sensor_blind:
        # lags are counted in grid slots (5 min); off the 15-min grid they are NaN on a
        # 15-min sensor, so their missingness names the sensor
        for k in cfg.lag_steps:
            if (k * GRID_MINUTES) % 15:
                drop |= {f"glucose_lag_{k}", f"glucose_diff_{k}"}
    return [c for c in columns if c not in drop]
