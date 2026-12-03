"""Hypoglycemia-within-horizon labels.

For a row at grid slot t and horizon h (k = h / 5 slots), the label is:

    1    some observed reading in slots (t, t + k] is below the threshold
         (``event_rule="consecutive"``: at least ``min_consecutive`` such readings in a
         row, all inside the window)
    0    the window has at least one observed reading and none qualifies
    NaN  the label is unknown: the window runs past the patient's data, crosses a
         segment boundary, or contains no observed reading at all

Labels look forward on purpose; features never do (rule 2). A missing reading inside an
otherwise-observed window can hide a short dip, so labels on sparse stretches are
conservative in the direction of 0, and that limitation is reported, not hidden.

Glucose forecast targets (the regression head's label) are a second, separate output:

    glucose_target_{h}min[t] = the observed reading at exactly t + h in the same
                               (patient, segment), else NaN

Looked up by timestamp, not by slot offset, so the 15-min sensors need no special case and
a missing, NaN or other-segment reading is never filled from a neighbour. Specified by
tests/test_forecast.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm.config import LabelConfig
from cgm.data import schema

TARGET_PREFIX = "glucose_target_"


def label_column(horizon_min: int) -> str:
    return f"hypo_{horizon_min}min"


def glucose_target_column(horizon_min: int) -> str:
    return f"{TARGET_PREFIX}{horizon_min}min"


def _window_any(flag: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """For each t, whether ``flag`` is True anywhere in slots [t + lo, t + hi]; NaN if the
    window would run past the end of the array."""
    n = len(flag)
    c = np.concatenate([[0], np.cumsum(flag.astype(int))])
    out = np.full(n, np.nan)
    t = np.arange(n)
    ok = t + hi < n
    tt = t[ok]
    out[ok] = (c[tt + hi + 1] - c[tt + lo]) > 0
    return out


def _label_one_segment(glucose: np.ndarray, cfg: LabelConfig, k: int) -> np.ndarray:
    observed = ~np.isnan(glucose)
    below = observed & (glucose < cfg.hypo_threshold_mgdl)
    m = cfg.min_consecutive if cfg.event_rule == "consecutive" else 1
    if m > 1:
        run = np.zeros(len(glucose), dtype=int)
        for i in range(len(glucose)):
            run[i] = run[i - 1] + 1 if (i > 0 and below[i]) else int(below[i])
        event = run >= m  # a qualifying run ends at this slot
        lo = m  # the run must start after t: start = j - m + 1 >= t + 1
    else:
        event = below
        lo = 1
    if k < lo:
        return np.full(len(glucose), np.nan)
    any_event = _window_any(event, lo, k)
    any_observed = _window_any(observed, 1, k)
    label = np.where(any_event == 1, 1.0, 0.0)
    label[np.isnan(any_event) | (any_observed != 1)] = np.nan
    return label


def make_labels(df: pd.DataFrame, cfg: LabelConfig, sampling_minutes: int) -> pd.DataFrame:
    """Return ``df`` with one ``hypo_{h}min`` column per horizon in ``cfg.horizons_min``.

    Computed per (patient, segment) in time order; windows never cross a segment. The frame
    must be on a contiguous ``sampling_minutes`` grid within each segment.
    """
    out = df.copy()
    for h in cfg.horizons_min:
        if h % sampling_minutes:
            raise ValueError(f"horizon {h} min is not a multiple of {sampling_minutes} min")
        k = h // sampling_minutes
        col = label_column(h)
        out[col] = np.nan
        for _, idx in out.groupby([schema.PATIENT_ID, schema.SEGMENT_ID]).indices.items():
            idx = idx[np.argsort(out[schema.TIMESTAMP].to_numpy()[idx], kind="stable")]
            glucose = out[schema.GLUCOSE].to_numpy(dtype=float)[idx]
            out.iloc[idx, out.columns.get_loc(col)] = _label_one_segment(glucose, cfg, k)
    return out


def level_label_column(horizon_min: int, level: str) -> str:
    """``hypo_l1_{h}min`` / ``hypo_l2_{h}min`` (the ``hypo_`` prefix keeps them out of
    the feature list)."""
    if level not in ("l1", "l2"):
        raise ValueError(f"level must be l1 or l2, got {level!r}")
    return f"hypo_{level}_{horizon_min}min"


def make_level_labels(df: pd.DataFrame, cfg: LabelConfig, sampling_minutes: int) -> pd.DataFrame:
    """Return a NEW frame on ``df``'s index with ``hypo_l1_{h}min`` and ``hypo_l2_{h}min``.

    ``df`` must already carry :func:`make_labels`' l0 columns. l2 = lowest reading in the
    window below ``cfg.level2_mgdl`` (``make_labels`` on a copy at that threshold, same
    window / segment / NaN rules); l1 = l0 and not l2, NaN wherever l0 is NaN. ``df`` and
    its l0 columns are not modified."""
    missing = [label_column(h) for h in cfg.horizons_min if label_column(h) not in df]
    if missing:
        raise ValueError(f"make_level_labels needs make_labels' l0 columns first: {missing}")
    at_l2 = cfg.model_copy(update={"hypo_threshold_mgdl": cfg.level2_mgdl})
    l2 = make_labels(
        df.drop(columns=[label_column(h) for h in cfg.horizons_min]), at_l2, sampling_minutes
    )
    out = pd.DataFrame(index=df.index)
    for h in cfg.horizons_min:
        l0 = df[label_column(h)].to_numpy(dtype=float)
        two = l2[label_column(h)].to_numpy(dtype=float)
        two = np.where(np.isnan(l0), np.nan, two)
        out[level_label_column(h, "l1")] = l0 - two
        out[level_label_column(h, "l2")] = two
    return out


def make_glucose_targets(df: pd.DataFrame, horizons_min: list[int]) -> pd.DataFrame:
    """Return a NEW frame on ``df``'s index with one ``glucose_target_{h}min`` column per
    horizon; ``df`` is not modified. Exact (patient, segment, timestamp + h) match only."""
    observed = df[df[schema.GLUCOSE].notna()]
    known = pd.MultiIndex.from_arrays(
        [observed[schema.PATIENT_ID], observed[schema.SEGMENT_ID], observed[schema.TIMESTAMP]]
    )
    if not known.is_unique:
        raise ValueError("duplicate (patient, segment, timestamp) rows; cannot look up targets")
    values = observed[schema.GLUCOSE].to_numpy(dtype=float)
    out = pd.DataFrame(index=df.index)
    for h in horizons_min:
        wanted = pd.MultiIndex.from_arrays(
            [
                df[schema.PATIENT_ID],
                df[schema.SEGMENT_ID],
                df[schema.TIMESTAMP] + pd.Timedelta(minutes=h),
            ]
        )
        pos = known.get_indexer(wanted)  # -1 where t + h has no observed reading
        target = np.full(len(df), np.nan)
        target[pos >= 0] = values[pos[pos >= 0]]
        out[glucose_target_column(h)] = target
    return out
