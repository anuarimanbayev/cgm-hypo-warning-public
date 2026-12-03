"""Leave-one-patient-out aggregation and the pre-registered LOPO rules.

Specified by tests/test_lopo.py and docs/plans/v1.1-lopo-cv.md. Inputs are fold-level
aggregates (one value or one set of counts per test patient), never per-reading values,
except :func:`hypo_level_counts` and :func:`l2_share_of_positive_rows`, which describe the
stitched readings without any model.

    spread              mean, median, min, max over the patient-level values
    pooled ratio        sum of numerators / sum of denominators over folds
    patient bootstrap   the test patients are resampled with replacement
    default K           cv.default_k (config.yaml quotes the rule)
    threshold verdict   cv.threshold_verdict, question (a)
    ablation verdict    cv.ablation, read on the 15-min folds only
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from cgm.config import AblationRule, DefaultKRule, LabelConfig, ThresholdVerdict
from cgm.data import schema
from cgm.eval.clinical import find_events
from cgm.eval.wording import only_because_key
from cgm.labels import label_column, make_labels


def spread(values) -> dict[str, Any]:
    """n, mean, median, min and max of the non-missing values."""
    v = np.asarray(list(values), dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return {"n": 0, "mean": np.nan, "median": np.nan, "min": np.nan, "max": np.nan}
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def _multiplicity(n: int, resamples: int, seed: int) -> np.ndarray:
    """resamples x n counts of how often each patient is drawn (with replacement)."""
    draws = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    offsets = draws + n * np.arange(resamples)[:, None]
    return np.bincount(offsets.ravel(), minlength=resamples * n).reshape(resamples, n)


def _interval(values: np.ndarray, ci_level: float) -> list[float]:
    lo, hi = 100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2
    if np.isnan(values).all():
        return [float("nan")] * 2
    return [float(np.nanpercentile(values, lo)), float(np.nanpercentile(values, hi))]


def bootstrap_ratio(
    num: np.ndarray, den: np.ndarray, resamples: int, ci_level: float, seed: int
) -> dict[str, Any]:
    """sum(num) / sum(den) with a percentile interval over resampled patients."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    total = den.sum()
    mult = _multiplicity(len(num), resamples, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (mult @ num) / (mult @ den)
    return {
        "value": float(num.sum() / total) if total else float("nan"),
        "ci": _interval(boot, ci_level),
        "n_patients": int(len(num)),
    }


def bootstrap_mean(values: np.ndarray, resamples: int, ci_level: float, seed: int) -> dict:
    """Mean of patient values with a percentile interval over resampled patients."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return {"value": float("nan"), "ci": [float("nan")] * 2, "n_patients": 0}
    boot = (_multiplicity(len(v), resamples, seed) @ v) / len(v)
    return {"value": float(v.mean()), "ci": _interval(boot, ci_level), "n_patients": int(len(v))}


def _at(by_horizon: dict, h: int) -> float:
    """``by_horizon[h]`` whether the keys are ints or (after JSON) strings; NaN if absent."""
    value = by_horizon.get(h, by_horizon.get(str(h)))
    return float("nan") if value is None else float(value)


def default_k(
    pooled: dict[str, dict[str, Any]],
    rule: DefaultKRule,
    candidates: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Apply the default-K rule to pooled-over-folds numbers per K label.

    ``pooled[k]`` holds ``false_low_per_day`` and ``false_low_share`` ({horizon: value})
    and ``sensitivity`` ({horizon: value}); labels are tried in ``rule.candidates`` order
    (or ``candidates``, e.g. ``rule.gbt_candidates``). A label missing from ``pooled`` (not
    run) or with a missing value is not eligible; NaN never passes a cap."""
    candidates = candidates or rule.candidates
    eligible = []
    for label in candidates:
        p = pooled.get(label)
        if p is None:
            continue
        caps = all(
            _at(p["false_low_per_day"], h) <= rule.max_false_low_per_day
            and _at(p["false_low_share"], h) <= rule.max_false_low_share
            for h in rule.cap_horizons_min
        )
        if caps:
            eligible.append(label)
    if not eligible:
        first = next(iter(candidates))
        return {
            "k": first,
            "model": candidates[first],
            "source": "caps_not_met",
            "eligible": [],
        }
    best, best_sens = eligible[0], -np.inf
    for label in eligible:  # strict > keeps the smaller K on an exact tie
        sens = _at(pooled[label]["sensitivity"], rule.sensitivity_horizon_min)
        sens = -np.inf if np.isnan(sens) else sens
        if sens > best_sens:
            best, best_sens = label, sens
    return {"k": best, "model": candidates[best], "source": "rule", "eligible": eligible}


def threshold_verdict(
    folds: list[dict[str, Any]],
    fixed_ratio: float | None,
    rule: ThresholdVerdict,
    calibration: Sequence[str] = ("p06",),
) -> dict[str, Any]:
    """Question (a) from per-fold records: ``r`` (test / calibration false alarms per day),
    ``source`` (of the fold's threshold) and ``calib_false_alarms_per_day``.

    Excluded and counted by reason, in this order: ``config_fallback`` source,
    ``zero_calibration_false_alarms``, ``no_ratio`` (r missing). Fewer than
    ``rule.min_usable_folds`` usable folds reads ``insufficient``. The fixed-split flag is
    keyed by the dataset's fixed calibration patients: ``only_because_of_p06`` for BrisT1D
    (the default, for callers that predate the dataset option)."""
    usable: list[float] = []
    excluded: Counter[str] = Counter()
    for f in folds:
        r = f.get("r")
        calib = f.get("calib_false_alarms_per_day")
        if f.get("source") == "config_fallback":
            excluded["config_fallback"] += 1
        elif calib is not None and calib == 0:
            excluded["zero_calibration_false_alarms"] += 1
        elif r is None or not np.isfinite(r):
            excluded["no_ratio"] += 1
        else:
            usable.append(float(r))
    median = float(np.median(usable)) if usable else float("nan")
    cut = rule.ratio_cut
    if len(usable) < rule.min_usable_folds:
        reading, only_fixed = "insufficient", None
    else:
        reading = "conservative" if median < cut else "optimistic" if median > cut else "neutral"
        known = fixed_ratio is not None and np.isfinite(fixed_ratio)
        only_fixed = bool(fixed_ratio < cut and median >= cut) if known else None
    return {
        "n": len(usable),
        "median_r": median,
        "n_excluded": int(sum(excluded.values())),
        "excluded_by_reason": dict(excluded),
        "reading": reading,
        "fixed_ratio": fixed_ratio,
        only_because_key(calibration): only_fixed,
        "ratio_cut": cut,
        "min_usable_folds": rule.min_usable_folds,
    }


def ablation_verdict(deltas: pd.DataFrame, rule: AblationRule) -> dict[str, Any]:
    """Shortcut / needed / no effect on the 15-min folds; 5-min cost and adoption apart.

    ``deltas`` has one row per (patient, sampling_min, horizon_min, metric) with ``delta``
    = arm - baseline; a metric is named by its margin key, optionally ``key/model``.

    The qualifying metric must be the same at both horizons: shortcut needs one metric
    whose delta is >= its margin in >= ``rule.min_folds`` 15-min folds at 30 and at 60
    (PR-AUC at 30 plus A+B at 60 does not qualify); needed is the same with <= -margin.
    Both at once (through different metrics) is no effect, flagged ``mixed``."""
    d = deltas.copy()
    d["key"] = d["metric"].str.split("/").str[0]
    d["margin"] = d["key"].map(rule.margins)
    if d["margin"].isna().any():
        unknown = sorted(d.loc[d["margin"].isna(), "key"].unique())
        raise ValueError(f"no margin for ablation metric(s) {unknown}")
    horizons = sorted(int(h) for h in d["horizon_min"].unique())
    fifteen, five = d[d["sampling_min"] == 15], d[d["sampling_min"] == 5]

    counts: dict[str, dict[int, dict[str, int]]] = {}
    for metric, part in fifteen.groupby("metric", sort=True):
        counts[metric] = {}
        for h in horizons:
            sub = part[part["horizon_min"] == h]
            counts[metric][h] = {
                "helped": int((sub["delta"] >= sub["margin"]).sum()),
                "hurt": int((sub["delta"] <= -sub["margin"]).sum()),
            }

    def qualifying(side: str) -> list[str]:
        return [
            m
            for m, by_h in counts.items()
            if all(by_h.get(h, {}).get(side, 0) >= rule.min_folds for h in horizons)
        ]

    helped, hurt = qualifying("helped"), qualifying("hurt")
    mixed = bool(helped and hurt)
    verdict = "no_effect" if mixed or not (helped or hurt) else "shortcut" if helped else "needed"

    cost = {
        h: {
            key: float(part["delta"].mean())
            for key, part in five[five["horizon_min"] == h].groupby("key", sort=True)
        }
        for h in horizons
    }
    affordable = all(
        cost[h].get(key, 0.0) >= -limit for h in horizons for key, limit in rule.max_cost.items()
    )
    return {
        "verdict": verdict,
        "mixed": mixed,
        "qualifying_helped": helped,
        "qualifying_hurt": hurt,
        "horizons": horizons,
        "fifteen_min_counts": counts,
        "cost_5min": cost,
        "adopt_in_battery": bool(verdict == "shortcut" and affordable),
    }


def hypo_level_counts(
    readings: pd.DataFrame, hypo_mgdl: float, level2_mgdl: float, separation_min: int
) -> dict[str, int]:
    """l0 / l1 / l2 event counts on observed readings, with the alarm scorer's event rule.

    l0: events below ``hypo_mgdl``; l1: l0 events whose nadir is >= ``level2_mgdl``;
    l2: events counted directly below ``level2_mgdl`` with the same separation rule."""
    obs = readings[readings[schema.GLUCOSE].notna()]
    l0 = find_events(obs, hypo_mgdl, separation_min)
    l2 = find_events(obs, level2_mgdl, separation_min)
    keys = list(l0.columns[: l0.columns.get_loc("onset")])  # find_events' block keys
    nadir_below = 0
    for key, part in obs.sort_values(schema.TIMESTAMP).groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        mine = l0
        for col, value in zip(keys, key, strict=True):
            mine = mine[mine[col] == value]
        if mine.empty:
            continue
        ts = part[schema.TIMESTAMP].to_numpy()
        g = part[schema.GLUCOSE].to_numpy(dtype=float)
        lo = np.searchsorted(ts, mine["onset"].to_numpy(), side="left")
        hi = np.searchsorted(ts, mine["end"].to_numpy(), side="right")
        nadir_below += sum(g[a:b].min() < level2_mgdl for a, b in zip(lo, hi, strict=True))
    return {
        "l0_events": int(len(l0)),
        "l0_known": int((~l0["censored"].astype(bool)).sum()),
        "l1_events": int(len(l0) - nadir_below),
        "l0_nadir_below_l2": int(nadir_below),
        "l2_events": int(len(l2)),
        "l2_known": int((~l2["censored"].astype(bool)).sum()),
    }


def l2_share_of_positive_rows(
    grid: pd.DataFrame, labels: LabelConfig, level2_mgdl: float, sampling_minutes: int
) -> dict[int, float]:
    """Per horizon: share of l0 label-positive rows (observed reading at t) whose window
    also reaches < ``level2_mgdl``. Labels at the 54 cut live on a scratch copy only."""
    l0 = make_labels(grid, labels, sampling_minutes)
    l2 = make_labels(
        grid, labels.model_copy(update={"hypo_threshold_mgdl": level2_mgdl}), sampling_minutes
    )
    observed = grid[schema.GLUCOSE].notna().to_numpy()
    out = {}
    for h in labels.horizons_min:
        col = label_column(h)
        positive = observed & (l0[col].to_numpy() == 1)
        out[h] = float((l2[col].to_numpy()[positive] == 1).mean()) if positive.any() else np.nan
    return out
