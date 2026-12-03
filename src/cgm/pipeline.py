"""The end-to-end path behind the CLI: prepare-data, train, evaluate.

Every run writes to ``artifacts/<run.name>/``:

    config.yaml           snapshot of the config the run used
    model.joblib          fitted model (``models/registry.py`` name in the snapshot)
    calibrator.joblib     probability calibrator fitted on data the model never saw
    train_report.json     prevalence and counts per period, calibration source, fit time
    metrics.json          clinical-first evaluation on the held-out rows (evaluate)
    predictions.parquet   one row per held-out grid slot with observed glucose (evaluate)
    forecast/             glucose regressors <model>_<h>min.joblib (train); aggregate
                          clarke_table.csv and clarke_zones.png, plus clarke_<model>_<h>min.png
                          scatters of real readings (evaluate; never committed)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cgm import forecast
from cgm.config import Config
from cgm.data import schema
from cgm.data.load import load_raw
from cgm.data.load_open import load_open
from cgm.data.provenance import check_ids, check_record, write_record
from cgm.data.splits import HOLDOUT, Splits, assign_splits, split_by_patient_and_time
from cgm.eval import wording
from cgm.eval.clinical import (
    bootstrap_alarms,
    false_low_block,
    operating_curve,
    resolve_threshold,
    score_alarms,
    summarize_alarms,
    time_in_range,
)
from cgm.eval.imbalance import imbalance_report
from cgm.eval.plots import plot_clarke, plot_operating_curve, plot_zone_bars
from cgm.eval.report import (
    alarm_table,
    bootstrap_table,
    clarke_table,
    false_low_table,
    format_alarm_table,
    format_clarke_table,
    format_false_low_table,
    format_table,
    holdout_table,
    write_metrics,
)
from cgm.features.build import build_features, feature_columns
from cgm.forecast import CALIB, LATER, UNSEEN
from cgm.labels import label_column, make_labels
from cgm.models.calibration import Calibrator
from cgm.models.gbt import with_runtime
from cgm.models.registry import get_model_class

log = logging.getLogger(__name__)

P_RAW, P_CAL, LABEL = "p_raw", "p_cal", "label"


# ------------------------------------------------------------------- prepare-data


def prepare_data(cfg: Config) -> Path:
    """Stitch the raw BrisT1D rows (optionally a subset of patients); write the canonical
    frame and its ``dataset.json`` record. A simulated dataset is prepared by
    the simulator package (``cgm prepare-data`` dispatches there)."""
    if cfg.dataset.simulated:  # the pipeline never imports the simulator
        raise ValueError(
            f"{cfg.dataset.name!r} is simulated: prepare it with `cgm prepare-data` "
            "(the CLI dispatches to the simulator package)"
        )
    if cfg.dataset.kind == "bristol_open":  # BrisT1D-Open: per-participant long CSVs
        df = load_open(
            cfg.data.raw_dir, cfg.data.max_gap_minutes, cfg.data.patients, cfg.dataset.spans
        )
        stats_key, stats_name = "load_stats", "load_stats.json"
    else:
        df = load_raw(cfg.data.raw_dir, cfg.data.max_gap_minutes, cfg.data.patients)
        stats_key, stats_name = "stitch_stats", "stitch_stats.json"
    path = cfg.data.stitched_path
    path.parent.mkdir(parents=True, exist_ok=True)
    stats = df.attrs.pop(stats_key, [])  # dataclasses cannot ride along as parquet metadata
    df.to_parquet(path, index=False)
    (path.parent / stats_name).write_text(json.dumps([asdict(s) for s in stats], indent=2))
    log.info(
        "wrote %s: %d rows, %d patients, %d segments",
        path,
        len(df),
        df[schema.PATIENT_ID].nunique(),
        sum(s.segments for s in stats),
    )
    check_ids(df, cfg.dataset)
    write_record(path, cfg.dataset, {"source": str(cfg.data.raw_dir)})
    return path


# -------------------------------------------------------------------------- shared


def load_stitched(cfg: Config) -> pd.DataFrame:
    path = cfg.data.stitched_path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `cgm prepare-data` first")
    df = pd.read_parquet(path)
    check_ids(df, cfg.dataset)
    check_record(path, cfg.dataset)
    return df


def labelled_features(cfg: Config) -> tuple[pd.DataFrame, list[str], str]:
    """Stitched frame with split/period labels, hypo labels and features; plus column names.

    Labels look forward and features look back, both per (patient, segment); the purge gap
    in the split keeps the two apart across the fit / holdout cut.
    """
    df = load_stitched(cfg)
    df = assign_splits(df, cfg.split, cfg.run.seed)
    df = make_labels(df, cfg.labels, cfg.data.sampling_minutes)
    df = build_features(df, cfg.features, cfg.data.sampling_minutes)
    return df, feature_columns(df, cfg.features), label_column(cfg.model.horizon_min)


def usable(df: pd.DataFrame, label: str, need_label: bool = True) -> pd.DataFrame:
    """Rows a model can be fitted on or scored at: an observed reading (and a known label)."""
    m = df[schema.GLUCOSE].notna()
    if need_label:
        m &= df[label].notna()
    return df[m]


def positive_weight(y: np.ndarray, cfg: Config) -> float | None:
    if cfg.imbalance.strategy == "none":
        return None
    if cfg.imbalance.positive_weight == "auto":
        n_pos = int(y.sum())
        return float((len(y) - n_pos) / max(n_pos, 1))
    return float(cfg.imbalance.positive_weight)


def calibration_rows(splits: Splits, cfg: Config, label: str) -> tuple[pd.DataFrame, str]:
    """Val patients when there are any; otherwise the later part of the fit period, cut with
    the same time rule and purge gap so the calibration data is still never fitted on."""
    if len(splits.val):
        lopo_later = cfg.split.lopo_test_patient and cfg.split.lopo_calibration == "later_period"
        return usable(splits.val, label), (
            "later_period_of_train_patients" if lopo_later else "val_patients"
        )
    nested = assign_splits(
        splits.fit.drop(columns=[schema.SPLIT, schema.PERIOD]), cfg.split, cfg.run.seed
    )
    return usable(nested[nested[schema.PERIOD] == HOLDOUT], label), "fit_period_tail"


# --------------------------------------------------------------------------- train


def train(cfg: Config) -> Path:
    run_dir = cfg.run.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(json.loads(cfg.model_dump_json())))

    df, features, label = labelled_features(cfg)
    splits = split_by_patient_and_time(df, cfg.split, cfg.run.seed)
    calib, calib_source = calibration_rows(splits, cfg, label)
    fit = usable(splits.fit, label)
    if calib_source == "fit_period_tail":
        # the nested tail and its purge gap must not also be fitted on
        purge = pd.Timedelta(minutes=cfg.split.purge_gap_minutes)
        fit = fit[fit[schema.TIMESTAMP] < calib[schema.TIMESTAMP].min() - purge]
    if fit.empty or calib.empty:
        raise RuntimeError("empty fit or calibration set; check split fractions and patients")

    y_fit = fit[label].to_numpy(int)
    y_cal = calib[label].to_numpy(int)
    w_pos = positive_weight(y_fit, cfg)
    weight = None if w_pos is None else np.where(y_fit == 1, w_pos, 1.0)

    model_cls = get_model_class(cfg.model.name)
    model = model_cls(with_runtime(model_cls, cfg.model.active_params, cfg), seed=cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(fit[features], y_fit, sample_weight=weight, X_val=calib[features], y_val=y_cal)
    fit_seconds = time.perf_counter() - t0

    p_cal_raw = model.predict_proba(calib[features])
    calibrator = Calibrator(cfg.calibration).fit(p_cal_raw, y_cal)

    model.save(run_dir / "model.joblib")
    calibrator.save(run_dir / "calibrator.joblib")
    report: dict[str, Any] = {}
    if (block := wording.dataset_block(cfg)) is not None:
        report["dataset"] = block  # simulated runs only: BrisT1D reports keep their bytes
    report |= {
        "model": cfg.model.name,
        "horizon_min": cfg.model.horizon_min,
        "features": features,
        "fit_seconds": round(fit_seconds, 2),
        # trees / iterations used, the budget and whether early stopping had an eval set
        "iterations": _iterations(getattr(model, "model", None)),
        "budget": getattr(model, "budget", None),
        "eval_set": getattr(model, "has_eval_set", None),
        "positive_weight": w_pos,
        "calibration": {"method": cfg.calibration.method, "source": calib_source},
        "fit": _period_summary(fit, label),
        "calibration_rows": _period_summary(calib, label),
        "calibration_raw": imbalance_report(y_cal, p_cal_raw),
        "calibration_calibrated": imbalance_report(y_cal, calibrator.transform(p_cal_raw)),
    }
    if hasattr(model, "feature_importance"):
        report["feature_importance"] = model.feature_importance().to_dict()
    report["forecast"] = train_forecasts(cfg, run_dir)
    (run_dir / "train_report.json").write_text(json.dumps(report, indent=2))
    log.info(
        "%s fitted in %.1fs on %d rows (prevalence %.3f), calibrated on %d %s rows",
        cfg.model.name,
        fit_seconds,
        len(fit),
        y_fit.mean(),
        len(calib),
        calib_source,
    )
    return run_dir


def forecast_model_path(run_dir: Path, name: str, horizon_min: int) -> Path:
    return run_dir / "forecast" / f"{name}_{horizon_min}min.joblib"


def train_forecasts(cfg: Config, run_dir: Path) -> dict[str, Any]:
    """Fit every forecast model for every horizon on the classifier's splits and features."""
    frame, _ = forecast.prepare(load_stitched(cfg), cfg)
    report: dict[str, Any] = {
        "models": forecast.model_names(cfg),
        "sample_weight": cfg.forecast.sample_weight.model_dump(),
        "horizons": {},
    }
    for h in cfg.forecast.horizons_min:
        rows = forecast.forecast_rows(frame, cfg, h)
        timings: dict[str, float] = {}
        resolved: dict[str, float] = {}
        skipped: dict[str, str] = {}
        fitted = forecast.fit_forecasts(rows, cfg, timings, resolved, skipped)
        for name, reason in skipped.items():
            log.warning("forecast %d min: %s skipped: %s", h, name, reason)
        per_model = {}
        for name, model in fitted.items():
            model.save(forecast_model_path(run_dir, name, h))
            inner = getattr(model, "model", None)
            per_model[name] = {
                "base": forecast.base_name(name, cfg),
                "low_weight": resolved.get(name),
                "fit_seconds": round(timings[name], 2),
                "iterations": _iterations(inner),
                "budget": getattr(model, "budget", None),
                "eval_set": getattr(model, "has_eval_set", None),
            }
        report["horizons"][str(h)] = {
            "rows_fit": int(len(rows.fit)),
            "rows_calib": int(len(rows.calib)),
            "models": per_model,
            "skipped": skipped,
        }
        log.info("forecast %d min: fitted %s on %d rows", h, ", ".join(fitted), len(rows.fit))
        if cfg.forecast.weighted_models and not skipped:
            shares = forecast.low_weight_shares(rows, cfg)
            report["horizons"][str(h)]["low_weight_shares"] = shares.to_dict(orient="records")
            log.info(
                "forecast %d min: fit-set low-target weight by patient (resolved K: %s)\n%s",
                h,
                {k: round(v, 1) for k, v in resolved.items()},
                shares.round(1).to_string(index=False),
            )
    return report


def _iterations(inner: Any) -> int | None:
    """Trees actually used: LightGBM's early-stopped best iteration, sklearn's n_iter_."""
    for attr in ("best_iteration_", "n_iter_"):
        value = getattr(inner, attr, None)
        if value:
            return int(value)
    return None


def _period_summary(df: pd.DataFrame, label: str) -> dict[str, Any]:
    y = df[label].to_numpy(int)
    return {
        "rows": int(len(df)),
        "patients": sorted(df[schema.PATIENT_ID].unique().tolist()),
        "n_positive": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "start": str(df[schema.TIMESTAMP].min()),
        "end": str(df[schema.TIMESTAMP].max()),
    }


# ------------------------------------------------------------------------ evaluate


def evaluate(cfg: Config, run_dir: Path | None = None) -> Path:
    """Score every held-out slot with an observed reading and write metrics + predictions.

    Held-out rows are train patients' holdout period (seen patients, later time) and test
    patients' whole timelines (unseen patients). Metrics are reported separately for each.
    """
    run_dir = run_dir or cfg.run.run_dir
    snapshot = Config.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text()))
    model = get_model_class(snapshot.model.name).load(run_dir / "model.joblib")
    calibrator = Calibrator.load(run_dir / "calibrator.joblib")

    df, features, label = labelled_features(snapshot)
    splits = split_by_patient_and_time(df, snapshot.split, snapshot.run.seed)
    later = usable(splits.test_later, label, need_label=False).assign(eval_set=LATER)
    unseen = usable(splits.test_unseen, label, need_label=False).assign(eval_set=UNSEEN)
    # val patients are scored too (the app can show them) but they calibrated the model,
    # so they are reported apart and never pooled with the test sets
    val = usable(splits.val, label, need_label=False).assign(eval_set=CALIB)
    held = pd.concat([later, unseen, val], ignore_index=True)
    if later.empty and unseen.empty:
        raise RuntimeError("nothing to evaluate: no holdout rows")

    held[P_RAW] = model.predict_proba(held[features])
    held[P_CAL] = calibrator.transform(held[P_RAW])
    held[LABEL] = held[label]

    tir = time_in_range_block(held, snapshot)
    alarm = evaluate_alarms(snapshot, run_dir, held, features)
    metrics: dict[str, Any] = {}
    if (block := wording.dataset_block(snapshot)) is not None:
        metrics["dataset"] = block  # simulated runs only: BrisT1D metrics keep their bytes
    metrics |= {
        "model": snapshot.model.name,
        "horizon_min": snapshot.model.horizon_min,
        "hypo_threshold_mgdl": snapshot.labels.hypo_threshold_mgdl,
        "clinical": {
            "time_in_range": tir,
            "alarm": alarm,
            "forecast_clarke": evaluate_forecasts(snapshot, run_dir),
        },
        "imbalance": {},
        "per_patient": [],
        "pooled": {},
    }
    for name, part in held.groupby("eval_set", sort=False):
        metrics["imbalance"][name] = _scored_block(part)
    for (name, patient), part in held.groupby(["eval_set", schema.PATIENT_ID], sort=False):
        block = _scored_block(part)
        metrics["per_patient"].append(
            {
                "patient": patient,
                "eval_set": name,
                "sampling_min": int(part[schema.SAMPLING_MIN].iloc[0]),
                **_flat(block),
            }
        )
    pools = {
        LATER: held[held["eval_set"] == LATER],
        UNSEEN: held[held["eval_set"] == UNSEEN],
        "all_held_out": held[held["eval_set"] != CALIB],
    }
    for name, sub in pools.items():
        if len(sub):
            metrics["pooled"][name] = _flat(_scored_block(sub))
    write_metrics(run_dir, metrics)

    keep = [
        schema.PATIENT_ID,
        schema.TIMESTAMP,
        schema.DAY_INDEX,
        schema.SEGMENT_ID,
        schema.TIME_OF_DAY_MIN,
        schema.SAMPLING_MIN,
        schema.GLUCOSE,
        schema.INSULIN,
        schema.CARBS,
        schema.SPLIT,
        schema.PERIOD,
        "eval_set",
        LABEL,
        P_RAW,
        P_CAL,
    ]
    held[keep].sort_values([schema.PATIENT_ID, schema.TIMESTAMP]).to_parquet(
        run_dir / "predictions.parquet", index=False
    )
    table = holdout_table(metrics)
    if (banner := wording.simulated_banner(snapshot)) is not None:
        log.info(banner)
    log.info(
        "holdout table (%s, %d-min horizon):\n%s",
        snapshot.model.name,
        snapshot.model.horizon_min,
        format_table(table),
    )
    return run_dir


def evaluate_forecasts(cfg: Config, run_dir: Path) -> dict[str, Any]:
    """Clarke zones (all rows, then ref < hypo threshold) and RMSE for every forecast model
    and horizon on held-out rows. Writes the aggregate table; never per-reading values."""
    out_dir = run_dir / "forecast"
    if not out_dir.exists():
        return {"status": "not trained in this run (re-run train)"}
    frame, _ = forecast.prepare(load_stitched(cfg), cfg)
    result: dict[str, Any] = {
        "reference": "CGM reading at t + h, mg/dL (not lab blood glucose as in Clarke 1987)",
        "low_mgdl": cfg.labels.hypo_threshold_mgdl,
        "pooled_excludes": [CALIB],
        "early_stopping_on_calibration_val": [
            m for m in forecast.model_names(cfg) if forecast.base_name(m, cfg) == "gbt_reg"
        ],
        "calibration_val_note": wording.calibration_val_note(cfg),
        "horizons": {},
        "bootstrap": {},
    }
    # a variant skipped in train (undefined auto weight) has no file: it is reported and
    # left out of every table and of the weighting decision
    missing = sorted(
        {
            name
            for h in cfg.forecast.horizons_min
            for name in forecast.model_names(cfg)
            if not forecast_model_path(run_dir, name, h).exists()
        }
    )
    if missing:
        result["skipped"] = {name: "not fitted in train (see train_report)" for name in missing}
    pairs = {
        name: v.base for name, v in cfg.forecast.weighted_models.items() if name not in missing
    }
    decision_input: dict[str, dict[str, Any]] = {}
    for h in cfg.forecast.horizons_min:
        rows = forecast.forecast_rows(frame, cfg, h)
        fitted = {
            name: forecast.model_class(name, cfg).load(forecast_model_path(run_dir, name, h))
            for name in forecast.model_names(cfg)
            if name not in missing
        }
        scored = forecast.predict_held_out(rows, fitted)
        blocks = forecast.clarke_blocks(
            scored, rows.target, list(fitted), cfg.labels.hypo_threshold_mgdl
        )
        boot = forecast.bootstrap_low_ab(
            scored,
            rows.target,
            list(fitted),
            pairs,
            cfg.labels.hypo_threshold_mgdl,
            cfg.forecast.decision.resamples,
            cfg.forecast.decision.ci_level,
            cfg.run.seed,
        )
        result["horizons"][str(h)] = blocks
        result["bootstrap"][str(h)] = boot
        decision_input[str(h)] = {"clarke": blocks, "bootstrap": boot}
        # real readings: written under artifacts/ only, never committed
        pooled = scored[scored[forecast.EVAL_SET] != CALIB]
        for name in fitted:
            plot_clarke(
                pooled[rows.target],
                pooled[forecast.pred_column(name)],
                out_dir / f"clarke_{name}_{h}min.png",
                _titled(cfg, f"{name}, {h}-minute forecast, pooled held-out"),
            )
    if pairs:
        result["weighting_decision"] = forecast.weighting_decision(
            decision_input, pairs, cfg.forecast.decision.max_ab_drop_at_or_above_low_pts
        )
    plot_zone_bars(  # aggregate only
        result, out_dir / "clarke_zones.png", dataset_label=wording.simulated_banner(cfg)
    )
    table = clarke_table(result)
    table.to_csv(out_dir / "clarke_table.csv", index=False)
    log.info("forecast Clarke table (reference = CGM at t + h):\n%s", format_clarke_table(table))
    boot_table = bootstrap_table(result)
    boot_table.to_csv(out_dir / "bootstrap_table.csv", index=False)
    log.info(
        "A+B %% for ref < low, patient-day block bootstrap (%d resamples):\n%s",
        cfg.forecast.decision.resamples,
        boot_table.round(1).to_string(index=False),
    )
    if pairs:
        log.info("weighting decision:\n%s", json.dumps(result["weighting_decision"], indent=1))
    return result


def _pools_and_patients(held: pd.DataFrame):
    """(eval set, patient, rows) per held-out patient, then forecast.pools' pooled rows
    (later, unseen, all held-out, per sensor); the calibration patient is never pooled."""
    per_patient = [
        (eval_set, patient, part)
        for (eval_set, patient), part in held.groupby(["eval_set", schema.PATIENT_ID], sort=False)
    ]
    return per_patient, forecast.pools(held)


def time_in_range_block(held: pd.DataFrame, cfg: Config) -> dict[str, Any]:
    """Share of observed held-out readings below, inside (inclusive) and above the range."""
    lo, hi = cfg.eval.tir_range_mgdl

    def block(part: pd.DataFrame) -> dict[str, Any]:
        g = part[schema.GLUCOSE].to_numpy(float)
        return {
            "n": int(len(g)),
            "time_in_range": time_in_range(g, cfg.eval),
            "time_below_range": float((g < lo).mean()),
            "time_above_range": float((g > hi).mean()),
        }

    per_patient, pooled = _pools_and_patients(held)
    return {
        "range_mgdl": [lo, hi],
        "per_patient": [
            {
                "patient": patient,
                "eval_set": eval_set,
                "sampling_min": int(part[schema.SAMPLING_MIN].iloc[0]),
                **block(part),
            }
            for eval_set, patient, part in per_patient
        ],
        "pooled": {name: block(part) for name, part in pooled.items()},
    }


_ALARM_COLUMNS = [
    schema.PATIENT_ID,
    "eval_set",
    schema.SEGMENT_ID,
    schema.TIMESTAMP,
    schema.DAY_INDEX,
    schema.SAMPLING_MIN,
    schema.GLUCOSE,
]

_EVENT_SIDE = (
    "events",
    "events_censored",
    "events_known",
    "events_short_history",
    "detected",
    "sensitivity",
    "lead_median_min",
    "lead_q25_min",
    "lead_q75_min",
)


def alarm_blocks(
    held: pd.DataFrame,
    on: np.ndarray,
    horizon_min: int,
    cfg: Config,
    calib_flag: str,
) -> dict[str, Any]:
    """Alarm summaries per held-out patient, for the calibration patient (apart, flagged)
    and per pool, each with the consensus-event row; pools also get the bootstrap."""
    rules, hypo = cfg.eval.alarm, cfg.labels.hypo_threshold_mgdl
    on = pd.Series(np.asarray(on, dtype=bool), index=held.index)

    def summary(part: pd.DataFrame) -> tuple[dict[str, Any], Any]:
        score = score_alarms(part, on.loc[part.index].to_numpy(), horizon_min, rules, hypo)
        s = summarize_alarms(score, rules)
        consensus = summarize_alarms(score, rules, rules.consensus_min_duration_min)
        bins = [k for k in consensus if k.startswith("share_")]
        s["consensus_events"] = {k: consensus[k] for k in (*_EVENT_SIDE, *bins)}
        return s, score

    per_patient, pooled = _pools_and_patients(held)
    out: dict[str, Any] = {"per_patient": [], "calibration_val": [], "pooled": {}, "bootstrap": {}}
    for eval_set, patient, part in per_patient:
        entry = {
            "patient": patient,
            "eval_set": eval_set,
            "sampling_min": int(part[schema.SAMPLING_MIN].iloc[0]),
            **summary(part)[0],
        }
        if eval_set == CALIB:
            out["calibration_val"].append({**entry, calib_flag: True})
        else:
            out["per_patient"].append(entry)
    boot = rules.bootstrap
    for name, part in pooled.items():
        s, score = summary(part)
        out["pooled"][name] = s
        out["bootstrap"][name] = bootstrap_alarms(
            score, boot.resamples, boot.ci_level, cfg.run.seed
        )
    return out


def evaluate_alarms(
    cfg: Config, run_dir: Path, held: pd.DataFrame, features: list[str]
) -> dict[str, Any]:
    """Grade the classifier as an alarm at the threshold the pre-registered rule picks on
    the calibration patient, then every forecast regressor as an alarm (pred < low) on the
    same rows, and the regressors' false-low rate on the Clarke rows. Writes aggregate
    CSVs and the operating-curve figure; never per-reading values."""
    rules, hypo = cfg.eval.alarm, cfg.labels.hypo_threshold_mgdl
    horizon = cfg.eval.lead_time_max_min or cfg.model.horizon_min
    out_dir = run_dir / "forecast"
    slim = held[[*_ALARM_COLUMNS, P_CAL]]  # the scorer copies its input; no feature columns
    calib = slim[slim["eval_set"] == CALIB]
    if len(calib):
        threshold = resolve_threshold(
            calib, calib[P_CAL].to_numpy(), horizon, rules, cfg.eval.alarm_threshold, hypo
        )
    else:
        threshold = {"value": cfg.eval.alarm_threshold, "source": "config_fallback"}
    threshold["selected_on"] = sorted(calib[schema.PATIENT_ID].unique().tolist())
    threshold["note"] = (
        "chosen on the calibration patient only, whose p_cal is in-sample for the isotonic "
        "calibrator (false alarms/day there are optimistic); held-out rows never choose it"
    )
    p_cal = slim[P_CAL].to_numpy()
    classifier = {
        "model": cfg.model.name,
        "horizon_min": horizon,
        "threshold": threshold,
        **alarm_blocks(slim, p_cal >= threshold["value"], horizon, cfg, "threshold_selection"),
    }
    curve = []
    for name, part in forecast.pools(slim).items():
        if name in (LATER, UNSEEN):
            continue  # all held-out + sensor pools
        c = operating_curve(part, part[P_CAL].to_numpy(), horizon, rules, hypo)
        curve += c.assign(pool=name).to_dict(orient="records")
    classifier["operating_curve"] = curve
    result: dict[str, Any] = {
        "rules": {**rules.model_dump(mode="json"), "hypo_mgdl": hypo, "horizon_min": horizon},
        "classifier": classifier,
    }
    if out_dir.exists():
        result |= regressor_alarms(cfg, run_dir, held, slim, features)

    out_dir.mkdir(parents=True, exist_ok=True)
    table = alarm_table(result)
    table.to_csv(out_dir / "alarm_table.csv", index=False)
    pd.DataFrame(curve).to_csv(out_dir / "alarm_operating_curve.csv", index=False)
    plot_operating_curve(
        curve,
        threshold["value"],
        out_dir / "alarm_operating_curve.png",
        _titled(cfg, f"{cfg.model.name}, {horizon}-minute hypo alarm, held-out rows"),
    )
    log.info(
        "alarm table (threshold %.2f, %s; events: < %g mg/dL, %d-min separation):\n%s",
        threshold["value"],
        threshold["source"],
        hypo,
        rules.event_separation_min,
        format_alarm_table(table),
    )
    if "false_low" in result:
        fl = false_low_table(result)
        fl.to_csv(out_dir / "false_low_table.csv", index=False)
        log.info("regressor false lows (Clarke rows):\n%s", format_false_low_table(fl))
    return result


def regressor_alarms(
    cfg: Config, run_dir: Path, held: pd.DataFrame, slim: pd.DataFrame, features: list[str]
) -> dict[str, Any]:
    """Each saved regressor as an alarm (pred < low) on the classifier's held-out rows, and
    its false-low rate on the Clarke rows (reading at t and at exactly t + h). Read-only use
    of the forecast helpers: the Clarke path in :func:`evaluate_forecasts` is not touched."""
    rules, hypo = cfg.eval.alarm, cfg.labels.hypo_threshold_mgdl
    frame, fc_features = forecast.prepare(load_stitched(cfg), cfg)
    if fc_features != features:
        raise RuntimeError("forecast and classifier feature lists differ; cannot reuse rows")
    alarms: dict[str, Any] = {}
    false_low: dict[str, Any] = {}
    for h in cfg.forecast.horizons_min:
        fitted = {  # a variant skipped in train has no file and no alarm
            name: forecast.model_class(name, cfg).load(forecast_model_path(run_dir, name, h))
            for name in forecast.model_names(cfg)
            if forecast_model_path(run_dir, name, h).exists()
        }
        rows = forecast.forecast_rows(frame, cfg, h)
        scored = forecast.predict_held_out(rows, fitted)
        per_patient, pooled = _pools_and_patients(scored)
        alarms[str(h)], false_low[str(h)] = {}, {}
        for name, model in fitted.items():
            pred = model.predict(held[features])
            alarms[str(h)][name] = alarm_blocks(slim, pred < hypo, h, cfg, "calibration_patient")
            col = forecast.pred_column(name)

            def block(part: pd.DataFrame, col: str = col, target: str = rows.target) -> dict:
                days = float((part[schema.SAMPLING_MIN] / 1440).sum())
                return false_low_block(
                    part[target].to_numpy(float),
                    part[col].to_numpy(float),
                    days,
                    hypo,
                    rules.near_miss_mgdl,
                )

            false_low[str(h)][name] = {
                "per_patient": [
                    {
                        "patient": patient,
                        "eval_set": eval_set,
                        "sampling_min": int(part[schema.SAMPLING_MIN].iloc[0]),
                        **block(part),
                    }
                    for eval_set, patient, part in per_patient
                ],
                "pooled": {k: block(part) for k, part in pooled.items()},
            }
    return {
        "regressors_note": (
            "alarm when pred < low at horizon h, scored on every held-out row with a reading "
            "at t; each regressor sits at its own operating point, not the classifier's"
        ),
        "regressors_early_stopped_on_calibration_val": [
            m for m in forecast.model_names(cfg) if forecast.base_name(m, cfg) == "gbt_reg"
        ],
        "regressors": alarms,
        "false_low": false_low,
    }


def _scored_block(part: pd.DataFrame) -> dict[str, Any]:
    scored = part[part[LABEL].notna()]
    y = scored[LABEL].to_numpy(int)
    return {
        "patients": sorted(part[schema.PATIENT_ID].unique().tolist()),
        "rows_scored": int(len(part)),
        "rows_labelled": int(len(scored)),
        "raw": imbalance_report(y, scored[P_RAW].to_numpy()),
        "calibrated": imbalance_report(y, scored[P_CAL].to_numpy()),
    }


def _flat(block: dict[str, Any]) -> dict[str, Any]:
    cal, raw = block["calibrated"], block["raw"]
    return {
        "rows_scored": block["rows_scored"],
        "rows_labelled": block["rows_labelled"],
        "n_positive": cal["n_positive"],
        "prevalence": cal["prevalence"],
        "pr_auc": cal["pr_auc"],
        "pr_auc_raw": raw["pr_auc"],
        "roc_auc": cal["roc_auc"],
        "brier": cal["brier"],
        "brier_raw": raw["brier"],
        "brier_baseline": cal["brier_baseline"],
    }


# rows in the fit period are what the model saw; exported for the app's "seen" boundary
def _titled(cfg: Config, title: str) -> str:
    """A plot title, prefixed with the simulated-data label (unchanged for real data)."""
    return title if not cfg.dataset.simulated else f"[{cfg.dataset.display}] {title}"


def fit_period_end(run_dir: Path) -> str | None:
    report_path = run_dir / "train_report.json"
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text())["fit"]["end"]


__all__ = ["prepare_data", "train", "evaluate", "fit_period_end", "P_RAW", "P_CAL", "LABEL"]
