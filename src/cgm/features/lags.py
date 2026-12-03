"""Lag, difference and trailing-window glucose features, past-only (rule 2).

Every feature at slot t is a function of slots <= t inside the same (patient, segment).
Windows are closed on the right at t and never centered.
"""

from __future__ import annotations

import pandas as pd

from cgm.config import FeatureConfig
from cgm.data import schema

GROUP = [schema.PATIENT_ID, schema.SEGMENT_ID]


def glucose_lag_features(
    df: pd.DataFrame, cfg: FeatureConfig, sampling_minutes: int
) -> pd.DataFrame:
    """Add ``glucose_lag_{k}``, ``glucose_diff_{k}``, ``glucose_roll_{mean,min}_{w}``.

    ``df`` must be sorted by patient, segment, timestamp on a contiguous grid.
    """
    g = df.groupby(GROUP, sort=False)[schema.GLUCOSE]
    out = {}
    for k in cfg.lag_steps:
        lag = g.shift(k)
        out[f"glucose_lag_{k}"] = lag
        out[f"glucose_diff_{k}"] = df[schema.GLUCOSE] - lag
    for w in cfg.rolling_windows_min:
        slots = max(1, w // sampling_minutes)
        rolled = g.rolling(slots, min_periods=1)
        out[f"glucose_roll_mean_{w}"] = rolled.mean().reset_index(level=GROUP, drop=True)
        out[f"glucose_roll_min_{w}"] = rolled.min().reset_index(level=GROUP, drop=True)
    return df.assign(**out)
