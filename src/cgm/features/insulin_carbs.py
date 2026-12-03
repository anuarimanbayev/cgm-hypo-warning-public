"""Insulin-on-board and carbs-on-board: exponentially decayed sums of past entries.

    on_board[t] = on_board[t-1] * decay + entry[t],   decay = exp(-dt / tau)

with ``tau`` the configured action time. Restarts at every (patient, segment) boundary,
so nothing crosses a gap, and missing entries count as zero in the recursion.

``features.missing_pump``: ``zero`` (default) returns the sums as they are. ``missing`` is for
a pump series that reports every slot (0 when no dose, as in BrisT1D-Open), where a slot
without an insulin value is unobserved. ``insulin_on_board`` is then NaN unless the pump was
observed at every slot of the last full insulin action window (``insulin_action_hours``) within
the same (patient, segment), so a segment start counts as unobserved history;
``carbs_on_board`` likewise over ``carb_absorption_hours``. ``pump_observed`` is 1 exactly when
the whole insulin window is observed. The windows end at the current slot (rule 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm.config import FeatureConfig
from cgm.data import schema

GROUP = [schema.PATIENT_ID, schema.SEGMENT_ID]


def decayed_sum(values: pd.Series, groups: pd.DataFrame, decay: float) -> pd.Series:
    """Per-group recursion ``s[t] = s[t-1] * decay + x[t]`` with NaN treated as 0."""
    x = values.fillna(0.0)
    # ewm(adjust=False): y[t] = (1 - a) y[t-1] + a x[t]; with (1 - a) = decay, s = y / a
    alpha = 1.0 - decay
    return (
        x.groupby([groups[c] for c in GROUP], sort=False)
        .transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean())
        .div(alpha)
    )


def window_observed(df: pd.DataFrame, slots: int) -> pd.Series:
    """True where insulin is non-NaN at the current slot and the ``slots - 1`` before it, all
    in the same (patient, segment). Trailing window only."""
    obs = df[schema.INSULIN].notna().astype(float)
    return (
        obs.groupby([df[c] for c in GROUP], sort=False)
        .transform(lambda s: s.rolling(slots, min_periods=slots).sum())
        .eq(slots)
    )


def on_board_features(df: pd.DataFrame, cfg: FeatureConfig, sampling_minutes: int) -> pd.DataFrame:
    """Add ``insulin_on_board`` and ``carbs_on_board``."""
    dt_h = sampling_minutes / 60
    iob_decay = float(np.exp(-dt_h / cfg.insulin_action_hours))
    cob_decay = float(np.exp(-dt_h / cfg.carb_absorption_hours))
    iob = decayed_sum(df[schema.INSULIN], df, iob_decay)
    cob = decayed_sum(df[schema.CARBS], df, cob_decay)
    if cfg.missing_pump == "zero":
        return df.assign(insulin_on_board=iob, carbs_on_board=cob)
    ins_ok = window_observed(df, max(1, round(cfg.insulin_action_hours * 60 / sampling_minutes)))
    carb_ok = window_observed(df, max(1, round(cfg.carb_absorption_hours * 60 / sampling_minutes)))
    return df.assign(
        insulin_on_board=iob.where(ins_ok),
        carbs_on_board=cob.where(carb_ok),
        pump_observed=ins_ok.astype(float),
    )
