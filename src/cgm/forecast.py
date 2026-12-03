"""Glucose forecast head: rows, fitting, held-out predictions and Clarke scoring.

Same splits and feature builder as the hypo classifier (v1.0); only the label differs.
The target ``glucose_target_{h}min`` is joined after the feature list is frozen, so it can
never become a feature. A row is used only if both the reading at t and the target at
t + h are observed; the row set is fixed before any model sees it, so every forecast model
is scored on the identical held-out rows. Specified by tests/test_forecast.py.

Held-out rows, as for the classifier:

    later_period     train patients' holdout period (seen patients, later time)
    unseen_patients  test patients' whole timelines
    calibration_val  val patients; gbt_reg early-stops on them, so they are reported per
                     patient but never pooled

Clarke is computed on mg/dL references (the scorer's median check guards the units), then
the same table restricted to references below the hypo threshold, with n. RMSE comes last.

Weighted variants (``forecast.weighted_models``) refit an unweighted base model with a step
sample weight taken from the training target only: ``low_weight`` where glucose at t + h is
below the threshold, else 1 (``auto`` = the at-or-above / below ratio on the fit rows).
The weight exists only inside ``fit``; it is never stored on a frame or used as a feature.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cgm.config import Config
from cgm.data import schema
from cgm.data.splits import FIT, HOLDOUT, TEST, TRAIN, VAL, assign_splits
from cgm.eval.clarke import clarke_summary, clarke_zone
from cgm.features.build import build_features, feature_columns
from cgm.labels import glucose_target_column, make_glucose_targets
from cgm.models.forecast_base import GlucoseRegressor
from cgm.models.forecast_registry import get_forecast_model_class
from cgm.models.gbt import with_runtime

LATER, UNSEEN, CALIB = "later_period", "unseen_patients", "calibration_val"
ALL_HELD_OUT = "all_held_out"
EVAL_SET = "eval_set"


@dataclass(frozen=True)
class ForecastRows:
    fit: pd.DataFrame  # train patients, fit period
    calib: pd.DataFrame  # val patients (early stopping for gbt_reg)
    held: pd.DataFrame  # later / unseen / calibration rows, with an ``eval_set`` column
    features: list[str]
    target: str


def pred_column(name: str) -> str:
    return f"pred_{name}"


def prepare(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[str]]:
    """Stitched frame -> (frame with split/period, features and targets; feature list).

    The feature list is taken before the targets are joined (rule 2)."""
    out = assign_splits(df, cfg.split, cfg.run.seed)
    out = build_features(out, cfg.features, cfg.data.sampling_minutes)
    features = feature_columns(out, cfg.features)
    out = out.join(make_glucose_targets(out, cfg.forecast.horizons_min))
    return out, features


def forecast_rows(frame: pd.DataFrame, cfg: Config, horizon_min: int) -> ForecastRows:
    """Slice ``prepare``'s frame into fit / calib / held rows for one horizon."""
    if horizon_min > cfg.split.purge_gap_minutes:
        # fit rows end a purge gap before the cut, so their t + h stays before it only if
        raise ValueError(
            f"horizon {horizon_min} min exceeds split.purge_gap_minutes="
            f"{cfg.split.purge_gap_minutes}: fit targets could reach the held-out period"
        )
    target = glucose_target_column(horizon_min)
    features = feature_columns(frame, cfg.features)
    ok = frame[schema.GLUCOSE].notna() & frame[target].notna()
    split, period = frame[schema.SPLIT], frame[schema.PERIOD]
    train = split == TRAIN
    held = pd.concat(
        [
            frame[ok & train & (period == HOLDOUT)].assign(**{EVAL_SET: LATER}),
            frame[ok & (split == TEST)].assign(**{EVAL_SET: UNSEEN}),
            frame[ok & (split == VAL)].assign(**{EVAL_SET: CALIB}),
        ]
    )
    return ForecastRows(
        fit=frame[ok & train & (period == FIT)],
        calib=frame[ok & (split == VAL)],
        held=held,
        features=features,
        target=target,
    )


def model_names(cfg: Config) -> list[str]:
    """Unweighted models, then weighted variants, in config order."""
    return [*cfg.forecast.models, *cfg.forecast.weighted_models]


def base_name(name: str, cfg: Config) -> str:
    variant = cfg.forecast.weighted_models.get(name)
    return variant.base if variant else name


def model_class(name: str, cfg: Config) -> type[GlucoseRegressor]:
    """Class for an unweighted model or a weighted variant (its base's class)."""
    try:
        return get_forecast_model_class(base_name(name, cfg))
    except ValueError:
        raise ValueError(f"unknown forecast model or weighted variant {name!r}") from None


def step_weights(y: np.ndarray, threshold_mgdl: float, low_weight: float) -> np.ndarray:
    """``low_weight`` where the target is below ``threshold_mgdl`` (strict), else 1."""
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        raise ValueError("NaN target: rows without a target must be dropped, not weighted")
    return np.where(y < threshold_mgdl, float(low_weight), 1.0)


class LowWeightUnavailable(ValueError):
    """``auto`` low_weight with no fit target below the threshold: the weight is undefined.
    The variant is skipped (and recorded); no other weight is substituted."""


def resolve_low_weight(y_fit: np.ndarray, threshold_mgdl: float, low_weight: Any) -> float:
    """A number as is; ``auto`` = (# fit targets >= threshold) / (# below)."""
    if low_weight != "auto":
        return float(low_weight)
    y_fit = np.asarray(y_fit, dtype=float)
    n_low = int((y_fit < threshold_mgdl).sum())
    if n_low == 0:
        raise LowWeightUnavailable(
            "auto low_weight needs fit targets below the threshold; found none"
        )
    return float((len(y_fit) - n_low) / n_low)


def fit_weights(
    rows: ForecastRows, cfg: Config, low_weight: Any
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """(fit weights, validation weights, resolved K) for one variant.

    K comes from the fit targets only; validation weights (val patients, used only by
    gbt_reg's early-stopping loss) apply that K to the val targets. Unit weights
    (``scheme: none`` or K = 1) return None, so the fit is exactly the unweighted one."""
    sw = cfg.forecast.sample_weight
    y_fit = rows.fit[rows.target].to_numpy(float)
    if sw.scheme == "none":
        return None, None, 1.0
    k = resolve_low_weight(y_fit, sw.threshold_mgdl, low_weight)
    if k == 1.0:
        return None, None, 1.0
    w_fit = step_weights(y_fit, sw.threshold_mgdl, k)
    w_val = (
        step_weights(rows.calib[rows.target].to_numpy(float), sw.threshold_mgdl, k)
        if len(rows.calib)
        else None
    )
    return w_fit, w_val, k


def fit_forecasts(
    rows: ForecastRows,
    cfg: Config,
    timings: dict[str, float] | None = None,
    resolved_weights: dict[str, float] | None = None,
    skipped: dict[str, str] | None = None,
) -> dict[str, GlucoseRegressor]:
    """Fit every unweighted model, then every weighted variant, on the fit rows.

    A variant whose ``auto`` weight is undefined (no fit target below the threshold) is not
    fitted; its reason goes to ``skipped`` (it raises if ``skipped`` is None).

    Validation rows (val patients) are passed to every model; only gbt_reg and its variants
    use them, for early stopping (weighted variants with a weighted loss). Params come from
    ``cfg.forecast.params`` (a variant uses its base's) and are never tuned here."""
    if rows.fit.empty:
        raise RuntimeError("no fit rows for the forecast head; check splits and patients")
    X_val = rows.calib[rows.features] if len(rows.calib) else None
    y_val = rows.calib[rows.target].to_numpy(float) if len(rows.calib) else None
    fitted: dict[str, GlucoseRegressor] = {}
    for name in model_names(cfg):
        cls = model_class(name, cfg)
        params = with_runtime(cls, cfg.forecast.params.get(base_name(name, cfg), {}), cfg)
        model = cls(params, seed=cfg.run.seed)
        w_fit = w_val = None
        variant = cfg.forecast.weighted_models.get(name)
        if variant is not None:
            try:
                w_fit, w_val, k = fit_weights(rows, cfg, variant.low_weight)
            except LowWeightUnavailable as err:
                if skipped is None:
                    raise
                skipped[name] = str(err)
                continue
            if resolved_weights is not None:
                resolved_weights[name] = k
        t0 = time.perf_counter()
        model.fit(
            rows.fit[rows.features],
            rows.fit[rows.target].to_numpy(float),
            sample_weight=w_fit,
            X_val=X_val,
            y_val=y_val,
            sample_weight_val=w_val,
        )
        if timings is not None:
            timings[name] = time.perf_counter() - t0
        fitted[name] = model
    return fitted


def low_weight_shares(rows: ForecastRows, cfg: Config) -> pd.DataFrame:
    """Per fit patient: rows, low targets, share of all low targets, and share of the total
    training weight under each configured K. Aggregates of the fit set only."""
    thr = cfg.forecast.sample_weight.threshold_mgdl
    y = rows.fit[rows.target].to_numpy(float)
    ks = {}
    for variant in cfg.forecast.weighted_models.values():
        label = "kauto" if variant.low_weight == "auto" else f"k{variant.low_weight:g}"
        ks[label] = resolve_low_weight(y, thr, variant.low_weight)
    n_low_all = int((y < thr).sum())
    out = []
    for patient, part in rows.fit.groupby(schema.PATIENT_ID, sort=True):
        yp = part[rows.target].to_numpy(float)
        n_low = int((yp < thr).sum())
        row: dict[str, Any] = {
            schema.PATIENT_ID: patient,
            "sampling_min": int(part[schema.SAMPLING_MIN].iloc[0]),
            "fit_rows": int(len(part)),
            "n_target_below_low": n_low,
            "pct_of_low_targets": 100 * n_low / n_low_all if n_low_all else float("nan"),
        }
        for label, k in ks.items():
            total = k * n_low_all + (len(y) - n_low_all)
            row[f"pct_of_fit_weight_{label}"] = 100 * (k * n_low + len(yp) - n_low) / total
        out.append(row)
    return pd.DataFrame(out)


def predict_held_out(rows: ForecastRows, fitted: dict[str, GlucoseRegressor]) -> pd.DataFrame:
    """Held-out rows (same index) with one ``pred_<model>`` column per fitted model."""
    keep = [
        schema.PATIENT_ID,
        schema.TIMESTAMP,
        schema.DAY_INDEX,  # patient-day blocks for the bootstrap
        schema.SAMPLING_MIN,
        EVAL_SET,
        rows.target,
    ]
    out = rows.held[keep].copy()
    X = rows.held[rows.features]
    for name, model in fitted.items():
        out[pred_column(name)] = model.predict(X)
    return out


def _block(ref: np.ndarray, pred: np.ndarray, low_mgdl: float) -> dict[str, Any]:
    """Clarke overall, on ref < low (missed lows land in D) and on ref >= low (false lows
    land in C/E), each None if empty; then how often the model predicts low; RMSE last."""
    low = ref < low_mgdl  # strict, as for the hypo label
    high = ~low
    err = pred - ref
    return {
        "n": int(len(ref)),
        "n_ref_below_low": int(low.sum()),
        "clarke": clarke_summary(ref, pred),
        "clarke_below_low": clarke_summary(ref[low], pred[low]) if low.any() else None,
        "n_ref_at_or_above_low": int(high.sum()),
        "clarke_at_or_above_low": clarke_summary(ref[high], pred[high]) if high.any() else None,
        "pct_pred_below_low": float(100 * (pred < low_mgdl).mean()),
        "pct_ref_below_low": float(100 * low.mean()),
        "min_pred": float(pred.min()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "rmse_below_low": float(np.sqrt(np.mean(err[low] ** 2))) if low.any() else None,
    }


def sensor_pool(sampling_min: int) -> str:
    return f"sensor_{sampling_min}min"


def pools(scored: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Pooled held-out rows: later period, unseen patients, both, and both split by sensor
    interval (read from ``sampling_min``). The calibration patient is in none of them."""
    held = scored[scored[EVAL_SET].isin([LATER, UNSEEN])]
    out = {
        LATER: scored[scored[EVAL_SET] == LATER],
        UNSEEN: scored[scored[EVAL_SET] == UNSEEN],
        ALL_HELD_OUT: held,
    }
    if schema.SAMPLING_MIN in scored:
        for sampling, part in held.groupby(schema.SAMPLING_MIN, sort=True):
            out[sensor_pool(int(sampling))] = part
    return {k: v for k, v in out.items() if len(v)}


def clarke_blocks(
    scored: pd.DataFrame, target: str, models: list[str], low_mgdl: float = 70
) -> dict[str, dict[str, Any]]:
    """Per model: ``per_patient`` blocks (every eval set) and ``pooled`` blocks (see
    :func:`pools`); calibration_val is never pooled."""
    if scored.empty:
        raise ValueError("no scored rows")
    out: dict[str, dict[str, Any]] = {}
    groups = scored.groupby([EVAL_SET, schema.PATIENT_ID], sort=False)
    pooled_rows = pools(scored)
    for name in models:
        col = pred_column(name)

        def score(sub: pd.DataFrame, col: str = col) -> dict[str, Any]:
            return _block(sub[target].to_numpy(float), sub[col].to_numpy(float), low_mgdl)

        per_patient = []
        for (eval_set, patient), part in groups:
            row: dict[str, Any] = {"patient": patient, "eval_set": eval_set}
            if schema.SAMPLING_MIN in part:
                row["sampling_min"] = int(part[schema.SAMPLING_MIN].iloc[0])
            per_patient.append({**row, **score(part)})
        pooled = {key: score(sub) for key, sub in pooled_rows.items()}
        out[name] = {"per_patient": per_patient, "pooled": pooled}
    return out


def bootstrap_low_ab(
    scored: pd.DataFrame,
    target: str,
    models: list[str],
    pairs: dict[str, str],
    low_mgdl: float,
    resamples: int,
    ci_level: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Patient-day block bootstrap of Clarke A+B % for ref < low, per pool.

    Blocks are (patient, day_index) over every row of the pool, days without a low
    included. One set of resampled blocks per pool is shared by all models, so ``pairs``
    (variant -> base) give a paired interval of the difference variant - base."""
    lo_q, hi_q = 100 * (1 - ci_level) / 2, 100 * (1 + ci_level) / 2
    out: dict[str, dict[str, Any]] = {}
    for pool_name, part in pools(scored).items():
        block = part.groupby([schema.PATIENT_ID, schema.DAY_INDEX], sort=True).ngroup().to_numpy()
        n_blocks = int(block.max()) + 1
        low = part[target].to_numpy(float) < low_mgdl
        n_low = np.bincount(block[low], minlength=n_blocks).astype(float)
        ab: dict[str, np.ndarray] = {}
        for name in models:
            zones = clarke_zone(part[target].to_numpy(float), part[pred_column(name)].to_numpy())
            hit = low & np.isin(zones, ["A", "B"])
            ab[name] = np.bincount(block[hit], minlength=n_blocks).astype(float)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_blocks, size=(resamples, n_blocks))
        offsets = draws + n_blocks * np.arange(resamples)[:, None]
        mult = np.bincount(offsets.ravel(), minlength=resamples * n_blocks).reshape(
            resamples, n_blocks
        )
        denom = mult @ n_low
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = {name: 100 * (mult @ v) / denom for name, v in ab.items()}
        total = n_low.sum()

        def interval(values: np.ndarray) -> list[float]:
            return [float(np.nanpercentile(values, lo_q)), float(np.nanpercentile(values, hi_q))]

        per_model = {
            name: {
                "ab_below_low": float(100 * ab[name].sum() / total) if total else float("nan"),
                "ci": interval(boot[name]) if total else [float("nan")] * 2,
            }
            for name in models
        }
        paired = {
            variant: {
                "base": base,
                "diff": per_model[variant]["ab_below_low"] - per_model[base]["ab_below_low"],
                "ci": interval(boot[variant] - boot[base]) if total else [float("nan")] * 2,
            }
            for variant, base in pairs.items()
        }
        out[pool_name] = {
            "n_blocks": n_blocks,
            "n_ref_below_low": int(total),
            "models": per_model,
            "paired": paired,
        }
    return out


def weighting_decision(
    by_horizon: dict[str, dict[str, Any]], pairs: dict[str, str], max_drop_pts: float
) -> dict[str, Any]:
    """Apply the pre-registered rule on pooled held-out rows (see config.yaml).

    ``by_horizon[h]`` holds ``clarke`` (from :func:`clarke_blocks`) and ``bootstrap`` (from
    :func:`bootstrap_low_ab`). A variant passes at a horizon if the paired interval of its
    A+B (ref < low) gain over its base lies above 0 and its A+B (ref >= low) drops by at
    most ``max_drop_pts``; it is recommended only if it passes at every horizon."""
    result: dict[str, Any] = {"variants": {}, "recommended": []}
    for variant, base in pairs.items():
        per_h = {}
        for h, res in by_horizon.items():
            paired = res["bootstrap"][ALL_HELD_OUT]["paired"][variant]
            above = {
                m: res["clarke"][m]["pooled"][ALL_HELD_OUT]["clarke_at_or_above_low"]
                for m in (variant, base)
            }
            # no reference >= low among the held-out rows (e.g. one all-low test patient):
            # the cost is unknown, so the variant cannot pass
            drop = (
                above[base]["percent_AB"] - above[variant]["percent_AB"]
                if all(above.values())
                else float("nan")
            )
            gain_ok = paired["ci"][0] > 0
            cost_ok = drop <= max_drop_pts
            per_h[h] = {
                "ab_below_low_gain": paired["diff"],
                "gain_ci": paired["ci"],
                "ab_at_or_above_low_drop": drop,
                "gain_ok": bool(gain_ok),
                "cost_ok": bool(cost_ok),
                "pass": bool(gain_ok and cost_ok),
            }
        passed = all(v["pass"] for v in per_h.values())
        result["variants"][variant] = {"base": base, "horizons": per_h, "pass_all": passed}
        if passed:
            result["recommended"].append(variant)
    return result
