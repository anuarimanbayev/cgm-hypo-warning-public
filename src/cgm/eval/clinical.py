"""Time-in-range and the hypo alarm graded the way a CGM user meets it.

Specified by tests/test_alarm_metrics.py and docs/plans/v1.1-alarm-metrics.md. Frames hold
one row per observed reading (patient_id, segment_id, ts_utc, day_index, sampling_min,
glucose, and eval_set when present); a missing reading is an absent row. Everything is
computed per block = (patient, eval_set, segment) and nothing spans two blocks.

    event      first reading < hypo after > event_separation_min since the previous low,
               with a reading >= hypo between; ends at its last low. Censored if its onset
               is the block's first reading.
    alarm      rising edge of "on" over consecutive rows, snoozed for refractory_min
    status     in_event > true (onset in (t, t + H]) > indeterminate > false
    detected   on at a row in [onset - H, onset) outside every event span

The scorer reads future glucose on purpose (it grades); it lives in eval/ and nothing it
returns is ever joined back onto a feature frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cgm.config import AlarmConfig, EvalConfig
from cgm.data import schema

TRUE, FALSE, IN_EVENT, INDETERMINATE = "true", "false", "in_event", "indeterminate"
EVAL_SET = "eval_set"
_EPOCH = pd.Timestamp(0, tz="UTC")
_MINUTE = pd.Timedelta(minutes=1)


@dataclass(frozen=True)
class AlarmScore:
    events: pd.DataFrame  # one row per event: block keys, onset, end, censored, detected, lead
    alarms: pd.DataFrame  # one row per counted alarm: block keys, ts_utc, day_index, status
    monitored_days: float  # observed readings x sampling_min / 1440
    days_by_block: pd.Series  # monitored days per (patient_id, day_index), for the bootstrap
    horizon_min: int


def time_in_range(glucose_mgdl: np.ndarray, cfg: EvalConfig) -> float:
    """Fraction of observed readings inside ``cfg.tir_range_mgdl`` (inclusive)."""
    g = np.asarray(glucose_mgdl, dtype=float)
    g = g[~np.isnan(g)]
    if not len(g):
        return float("nan")
    lo, hi = cfg.tir_range_mgdl
    return float(((g >= lo) & (g <= hi)).mean())


# ------------------------------------------------------------------------------ blocks


def _block_keys(df: pd.DataFrame) -> list[str]:
    keys = [schema.PATIENT_ID, schema.SEGMENT_ID]
    return [schema.PATIENT_ID, EVAL_SET, schema.SEGMENT_ID] if EVAL_SET in df else keys


def _sorted(df: pd.DataFrame, on: np.ndarray | None = None) -> pd.DataFrame:
    """A sorted copy (block keys, then time); ``df`` itself is never modified."""
    if df[schema.GLUCOSE].isna().any():
        raise ValueError("frames must hold observed readings only (drop NaN glucose rows)")
    work = df.copy()
    if on is not None:
        on = np.asarray(on, dtype=bool)
        if len(on) != len(df):
            raise ValueError(f"on has {len(on)} values for {len(df)} rows")
        work["_on"] = on
    return work.sort_values([*_block_keys(df), schema.TIMESTAMP], kind="stable")


def _minutes(ts: pd.Series) -> np.ndarray:
    return ((ts - _EPOCH) // _MINUTE).to_numpy(dtype=np.int64)


def _events_in_block(t: np.ndarray, g: np.ndarray, hypo: float, sep: int) -> list[list[int]]:
    """[onset row, end row, n_low] per event. A low extends the current event unless it is
    more than ``sep`` minutes after the event's last low with a reading >= hypo between
    (every row between two consecutive lows is such a reading)."""
    events: list[list[int]] = []
    for j in np.flatnonzero(g < hypo):
        if events:
            end = events[-1][1]
            if not (t[j] - t[end] > sep and j > end + 1):
                events[-1][1] = j
                events[-1][2] += 1
                continue
        events.append([int(j), int(j), 1])
    return events


def _event_rows(key: tuple, keys: list[str], part: pd.DataFrame, events: list[list[int]]):
    ts = part[schema.TIMESTAMP].to_numpy()
    day = part[schema.DAY_INDEX].to_numpy()
    sampling = int(part[schema.SAMPLING_MIN].iloc[0])
    t = _minutes(part[schema.TIMESTAMP])
    for onset, end, n_low in events:
        yield {
            **dict(zip(keys, key, strict=True)),
            "onset": ts[onset],
            "end": ts[end],
            schema.DAY_INDEX: int(day[onset]),
            "n_low": n_low,
            "duration_min": int(t[end] - t[onset] + sampling),
            "censored": onset == 0,
        }


_EVENT_COLUMNS = ["onset", "end", schema.DAY_INDEX, "n_low", "duration_min", "censored"]


def find_events(df: pd.DataFrame, hypo_mgdl: float, separation_min: int) -> pd.DataFrame:
    """Hypo events per block: onset, end, n_low, duration_min, censored, day_index."""
    keys = _block_keys(df)
    rows = []
    for key, part in _sorted(df).groupby(keys, sort=True):
        t = _minutes(part[schema.TIMESTAMP])
        g = part[schema.GLUCOSE].to_numpy(dtype=float)
        rows.extend(_event_rows(key, keys, part, _events_in_block(t, g, hypo_mgdl, separation_min)))
    return pd.DataFrame(rows, columns=[*keys, *_EVENT_COLUMNS])


# ------------------------------------------------------------------------------ scoring


def _alarm_rows(t: np.ndarray, on: np.ndarray, refractory: int) -> list[int]:
    """Rows of counted alarms: rising edges over consecutive rows, each at least
    ``refractory`` minutes after the previous counted alarm."""
    edges = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    counted: list[int] = []
    for k in edges:
        if not counted or t[k] - t[counted[-1]] >= refractory:
            counted.append(int(k))
    return counted


def _status(k: int, t: np.ndarray, in_span: np.ndarray, onsets: np.ndarray, h: int) -> str:
    if in_span[k]:
        return IN_EVENT
    if ((onsets > t[k]) & (onsets <= t[k] + h)).any():
        return TRUE
    if t[k] + h > t[-1] or k + 1 >= len(t) or t[k + 1] > t[k] + h:
        return INDETERMINATE
    return FALSE


def score_alarms(
    df: pd.DataFrame,
    on: np.ndarray,
    horizon_min: int,
    cfg: AlarmConfig,
    hypo_mgdl: float = 70,
) -> AlarmScore:
    """Events, counted alarms with their status, and monitored days for one on/off series."""
    keys = _block_keys(df)
    h = int(horizon_min)
    work = _sorted(df, on)
    event_rows: list[dict[str, Any]] = []
    alarm_rows: list[dict[str, Any]] = []
    for key, part in work.groupby(keys, sort=True):
        t = _minutes(part[schema.TIMESTAMP])
        g = part[schema.GLUCOSE].to_numpy(dtype=float)
        o = part["_on"].to_numpy(dtype=bool)
        events = _events_in_block(t, g, hypo_mgdl, cfg.event_separation_min)
        in_span = np.zeros(len(t), dtype=bool)
        for onset, end, _ in events:
            in_span[onset : end + 1] = True
        onsets = np.array([t[e[0]] for e in events], dtype=np.int64)
        usable = o & ~in_span  # on rows that may detect an event

        for row, (onset, _, _) in zip(_event_rows(key, keys, part, events), events, strict=True):
            lo = np.searchsorted(t, t[onset] - h, side="left")
            cand = lo + np.flatnonzero(usable[lo:onset])
            detected = bool(len(cand)) and not row["censored"]
            first = int(cand[0]) if detected else None
            early = False
            if first is not None:
                start = first
                while start > 0 and o[start - 1]:
                    start -= 1
                early = bool(t[onset] - t[start] > h)
            row |= {
                "short_history": bool(not row["censored"] and t[onset] - t[0] < h),
                "detected": detected,
                "lead_min": float(t[onset] - t[first]) if first is not None else np.nan,
                "detected_by_early_alarm": early,
            }
            event_rows.append(row)

        ts = part[schema.TIMESTAMP].to_numpy()
        day = part[schema.DAY_INDEX].to_numpy()
        for k in _alarm_rows(t, o, cfg.refractory_min):
            alarm_rows.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    schema.TIMESTAMP: ts[k],
                    schema.DAY_INDEX: int(day[k]),
                    "status": _status(k, t, in_span, onsets, h),
                }
            )

    event_cols = [*keys, *_EVENT_COLUMNS, "short_history", "detected", "lead_min"]
    events_df = pd.DataFrame(event_rows, columns=[*event_cols, "detected_by_early_alarm"])
    alarms_df = pd.DataFrame(
        alarm_rows, columns=[*keys, schema.TIMESTAMP, schema.DAY_INDEX, "status"]
    )
    for frame, col in ((events_df, "onset"), (events_df, "end"), (alarms_df, schema.TIMESTAMP)):
        frame[col] = pd.to_datetime(frame[col], utc=True)
    days = work[schema.SAMPLING_MIN].astype(float) / 1440
    by_block = days.groupby([work[schema.PATIENT_ID], work[schema.DAY_INDEX]]).sum()
    return AlarmScore(
        events=events_df,
        alarms=alarms_df,
        monitored_days=float(days.sum()),
        days_by_block=by_block,
        horizon_min=h,
    )


# ---------------------------------------------------------------------------- summaries


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def summarize_alarms(
    score: AlarmScore, cfg: AlarmConfig, event_min_duration_min: float = 0
) -> dict:
    """Event-side (sensitivity, lead time) and alarm-side (per day, PPV) aggregates.

    ``event_min_duration_min`` restricts the event side only (the consensus row)."""
    ev = score.events
    if event_min_duration_min:
        ev = ev[ev["duration_min"] >= event_min_duration_min]
    known = ev[~ev["censored"].astype(bool)]
    leads = known.loc[known["detected"].astype(bool), "lead_min"].to_numpy(dtype=float)
    n_known, n_det = len(known), len(leads)
    q25, med, q75 = np.percentile(leads, [25, 50, 75]) if n_det else (np.nan,) * 3
    out: dict[str, Any] = {
        "events": int(len(ev)),
        "events_censored": int(len(ev) - n_known),
        "events_known": int(n_known),
        "events_short_history": int(known["short_history"].astype(bool).sum()),
        "detected": int(n_det),
        "sensitivity": _ratio(n_det, n_known),
        "detections_from_early_alarm": int(known["detected_by_early_alarm"].astype(bool).sum()),
        "lead_median_min": float(med),
        "lead_q25_min": float(q25),
        "lead_q75_min": float(q75),
    }
    for b in cfg.lead_bins_min:
        out[f"share_detected_lead_ge_{b}"] = _ratio((leads >= b).sum(), n_det)
        out[f"share_events_lead_ge_{b}"] = _ratio((leads >= b).sum(), n_known)
    status = score.alarms["status"]
    n = {s: int((status == s).sum()) for s in (TRUE, FALSE, IN_EVENT, INDETERMINATE)}
    days = score.monitored_days
    out |= {
        "alarms": int(len(status)),
        "true_alarms": n[TRUE],
        "false_alarms": n[FALSE],
        "in_event_alarms": n[IN_EVENT],
        "indeterminate_alarms": n[INDETERMINATE],
        "monitored_days": float(days),
        "alarms_per_day": _ratio(len(status), days),
        "false_alarms_per_day": _ratio(n[FALSE], days),
        "ppv": _ratio(n[TRUE], n[TRUE] + n[FALSE]),
    }
    return out


def _grid(cfg: AlarmConfig) -> np.ndarray:
    start, stop, step = cfg.threshold_rule.grid
    return np.round(np.arange(start, stop + step / 2, step), 10)


def operating_curve(
    df: pd.DataFrame,
    p: np.ndarray,
    horizon_min: int,
    cfg: AlarmConfig,
    hypo_mgdl: float = 70,
) -> pd.DataFrame:
    """Sensitivity, alarms/day, false alarms/day and PPV over ``cfg.threshold_rule.grid``."""
    p = np.asarray(p, dtype=float)
    rows = []
    for thr in _grid(cfg):
        s = summarize_alarms(score_alarms(df, p >= thr, horizon_min, cfg, hypo_mgdl), cfg)
        rows.append(
            {
                "threshold": float(thr),
                "events_known": s["events_known"],
                "detected": s["detected"],
                "sensitivity": s["sensitivity"],
                "alarms_per_day": s["alarms_per_day"],
                "false_alarms_per_day": s["false_alarms_per_day"],
                "ppv": s["ppv"],
                "monitored_days": s["monitored_days"],
            }
        )
    return pd.DataFrame(rows)


def resolve_threshold(
    df: pd.DataFrame,
    p: np.ndarray,
    horizon_min: int,
    cfg: AlarmConfig,
    fallback: float,
    hypo_mgdl: float = 70,
) -> dict:
    """Pre-registered rule on calibration rows: the lowest grid threshold whose false alarms
    per monitored day stay <= the ceiling there and at every higher grid point."""
    rule = cfg.threshold_rule
    events = find_events(df, hypo_mgdl, cfg.event_separation_min)
    n_known = int((~events["censored"].astype(bool)).sum())
    days = float((df[schema.SAMPLING_MIN].astype(float) / 1440).sum())
    if n_known < rule.min_calib_events or days < rule.min_calib_days:
        value, source = float(fallback), "config_fallback"
    else:
        curve = operating_curve(df, p, horizon_min, cfg, hypo_mgdl)
        ok = (curve["false_alarms_per_day"] <= rule.max_false_alarms_per_day).to_numpy()
        # ok from index i to the end: the last False sits just before the answer
        bad = np.flatnonzero(~ok)
        if len(bad) and bad[-1] == len(ok) - 1:
            value, source = float(curve["threshold"].iloc[-1]), "ceiling_not_met"
        else:
            first = bad[-1] + 1 if len(bad) else 0
            value, source = float(curve["threshold"].iloc[first]), "calibration_rule"
    s = summarize_alarms(
        score_alarms(df, np.asarray(p, dtype=float) >= value, horizon_min, cfg, hypo_mgdl), cfg
    )
    return {
        "value": value,
        "source": source,
        "rule": rule.model_dump(mode="json"),
        "fallback": float(fallback),
        "calib": {
            "false_alarms_per_day": s["false_alarms_per_day"],
            "alarms_per_day": s["alarms_per_day"],
            "sensitivity": s["sensitivity"],
            "events_known": n_known,
            "monitored_days": days,
        },
    }


def false_low_block(
    ref: np.ndarray,
    pred: np.ndarray,
    monitored_days: float,
    low_mgdl: float = 70,
    near_miss_mgdl: float = 80,
) -> dict:
    """How often a forecast below ``low_mgdl`` meets a reference at or above it (and at or
    above ``near_miss_mgdl``), with n and per monitored day."""
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)
    low = pred < low_mgdl
    n_low = int(low.sum())
    n_false = int((low & (ref >= low_mgdl)).sum())
    n_near = int((low & (ref >= near_miss_mgdl)).sum())
    return {
        "n": int(len(ref)),
        "n_pred_below_low": n_low,
        "n_false_low": n_false,
        "false_low_share": _ratio(n_false, n_low),
        "n_false_low_near_miss": n_near,
        "false_low_share_near_miss": _ratio(n_near, n_low),
        "monitored_days": float(monitored_days),
        "false_low_per_day": _ratio(n_false, monitored_days),
    }


def bootstrap_alarms(score: AlarmScore, resamples: int, ci_level: float, seed: int) -> dict:
    """Patient-day block bootstrap of sensitivity, false alarms/day and PPV.

    Events count on the day of their onset (known onsets only), alarms on the day they
    rose, monitored time on its own day; every monitored day is a block."""
    index = score.days_by_block.index
    n_blocks = len(index)

    def counts(frame: pd.DataFrame) -> np.ndarray:
        pos = index.get_indexer(
            pd.MultiIndex.from_frame(frame[[schema.PATIENT_ID, schema.DAY_INDEX]])
        )
        return np.bincount(pos, minlength=n_blocks).astype(float)

    ev = score.events[~score.events["censored"].astype(bool)]
    known = counts(ev)
    detected = counts(ev[ev["detected"].astype(bool)])
    status = score.alarms["status"]
    false = counts(score.alarms[status == FALSE])
    true = counts(score.alarms[status == TRUE])
    days = score.days_by_block.to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(resamples, n_blocks))
    offsets = draws + n_blocks * np.arange(resamples)[:, None]
    mult = np.bincount(offsets.ravel(), minlength=resamples * n_blocks).reshape(resamples, n_blocks)
    lo_q, hi_q = 100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = {
            "sensitivity": (mult @ detected / (mult @ known), detected.sum(), known.sum()),
            "false_alarms_per_day": (mult @ false / (mult @ days), false.sum(), days.sum()),
            "ppv": (mult @ true / (mult @ (true + false)), true.sum(), (true + false).sum()),
        }
    out: dict[str, Any] = {"n_blocks": n_blocks, "resamples": resamples, "ci_level": ci_level}
    for name, (values, num, den) in boot.items():
        ci = [float(np.nanpercentile(values, lo_q)), float(np.nanpercentile(values, hi_q))]
        out[name] = {"value": _ratio(num, den), "ci": ci if den else [float("nan")] * 2}
    return out
