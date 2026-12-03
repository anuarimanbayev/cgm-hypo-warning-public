"""``cgm battery``: classical model families on the LOPO folds, one clinical scorecard.

See docs/plans/v1.1-model-battery.md. Specified by tests/test_battery_cli.py.

Prepare once per run: features (``build_features`` + ``feature_columns``), the l0 labels
(``make_labels``, unchanged), the l1 / l2 labels (``make_level_labels``) and the forecast
targets. None of them depends on the split columns. Per fold, before anything is fitted,
``split`` / ``period`` are restamped (``split_by_patient_and_time``, which dispatches to
``assign_lopo_fold``) and ``assert_lopo_fold`` runs; rows are selected with
``pipeline.usable`` and ``forecast.forecast_rows``, exactly as ``cgm cv`` does.

Per head and horizon: fit on fit rows; isotonic ``Calibrator`` and ``resolve_threshold`` on
the calibration rows (the eight training patients' later periods); ``score_alarms`` /
``summarize_alarms`` on the test patient's rows; regressors also get Clarke and false lows.

    artifacts/<battery.name>/lopo/
      fold_<pid>/<head>_<h>min/  model.joblib, calibrator.joblib, scores.parquet,
                                 events.parquet, head.json (written last; holds the hash
                                 of the head's resolved config and every per-fold number)
      timings.csv                per head and fold: fitted or cached, seconds
      gate.json                  the consistency gate against the LOPO roots
      battery_summary.{json,csv}, verdicts.csv, confusion.csv, battery_verdicts.png
                                 (the json's ``per_fold`` block: l0 classifier PR-AUC,
                                 sensitivity and false alarms/day per fold, from head.json;
                                 ``l2_curves``: the pooled l2 curves ovo_dominated reads)

A head is refit only if ``head.json`` is missing or its hash differs. Per-row and per-event
files stay under ``artifacts/`` (git-ignored); the summary files hold aggregates only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cgm import cv, forecast, pipeline
from cgm.config import Config
from cgm.data import schema
from cgm.data.provenance import check_run_dataset
from cgm.data.splits import Splits, assert_lopo_fold, lopo_folds, split_by_patient_and_time
from cgm.eval import battery as stats
from cgm.eval import lopo, wording
from cgm.eval.clinical import (
    false_low_block,
    operating_curve,
    resolve_threshold,
    score_alarms,
    summarize_alarms,
)
from cgm.eval.imbalance import imbalance_report
from cgm.eval.plots import plot_battery_verdicts
from cgm.features.build import build_features, feature_columns
from cgm.forecast import CALIB, EVAL_SET, UNSEEN
from cgm.labels import (
    label_column,
    level_label_column,
    make_glucose_targets,
    make_labels,
    make_level_labels,
)
from cgm.models.battery_registry import get_battery_classifier, get_battery_regressor
from cgm.models.calibration import Calibrator
from cgm.models.gbt import with_runtime
from cgm.models.levels import (
    MulticlassCalibrator,
    MultinomialHGB,
    OvOHGB,
    OvRHGB,
    class_sample_weight,
    combine_cumulative,
    three_class,
)
from cgm.models.quantile import quantile_cdf_at

log = logging.getLogger(__name__)

ROOT_FOLDER = "lopo"
HEAD_MARKER = "head.json"
FAMILY_SETS = ("core", "extended", "all")
HEAD_VERSION = 1  # bump when a head's computation changes; invalidates every cache
# regressor scoring version: 2 = predictions clipped at 0 before scoring (clip_forecast).
# Only regressor rows (reg, qrow) carry it in their hash, so only they are rescored.
REGRESSOR_SCORING = 2
REGRESSOR_ROWS = ("reg", "qrow")

LEVEL_NAMES = {
    "l1_band": "hgb_l1band",
    "ovr": "hgb_ovr",
    "multinomial": "hgb_multi",
    "ovo": "hgb_ovo",
}
LEVEL_MODELS = {"ovr": OvRHGB, "multinomial": MultinomialHGB, "ovo": OvOHGB}
CLASSIFIER_GATE_COLUMNS = [
    "threshold",
    "threshold_source",
    "events_known",
    "detected",
    "sensitivity",
    "lead_median_min",
    "true_alarms",
    "false_alarms",
    "monitored_days",
    "false_alarms_per_day",
    "ppv",
    "pr_auc",
    "brier",
    "prevalence",
    "n_positive",
    "rows_labelled",
]
REGRESSOR_GATE_COLUMNS = [
    "n",
    "n_ab",
    "ab_all",
    "n_ref_below_low",
    "n_ab_below_low",
    "ab_low",
    "rmse",
    "alarm_events_known",
    "alarm_detected",
    "alarm_sensitivity",
    "alarm_false_alarms_per_day",
    "n_pred_below_low",
    "n_false_low",
    "false_low_days",
    "false_low_per_day",
    "false_low_share",
]


@dataclass(frozen=True)
class Prepared:
    frame: pd.DataFrame  # features, l0 / l1 / l2 labels, forecast targets; no split columns
    features: list[str]


@dataclass(frozen=True)
class HeadSpec:
    name: str  # row name, e.g. "logistic", "hgb_none", "hgb_l2", "qhgb_q20"
    kind: str
    horizon_min: int
    family: str  # registry class or level model
    params: dict[str, Any] = field(default_factory=dict)
    deps: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def folder(self) -> str:
        return f"{self.name}_{self.horizon_min}min"


def _battery(cfg: Config):
    if cfg.battery is None:
        raise ValueError("config has no battery: block")
    return cfg.battery


def battery_root(cfg: Config) -> Path:
    return cfg.run.artifacts_dir / _battery(cfg).name / ROOT_FOLDER


# --------------------------------------------------------------------- prepare


def prepare_once(cfg: Config, stitched: pd.DataFrame | None = None) -> Prepared:
    """Labels (l0, l1, l2), features and forecast targets, once; split-free."""
    b = _battery(cfg)
    bad = sorted(set(b.horizons_min) - set(cfg.labels.horizons_min))
    if bad:
        raise ValueError(f"battery.horizons_min {bad} are not in labels.horizons_min")
    sm = cfg.data.sampling_minutes
    df = pipeline.load_stitched(cfg) if stitched is None else stitched
    df = make_labels(df, cfg.labels, sm)
    df = df.join(make_level_labels(df, cfg.labels, sm))
    df = build_features(df, cfg.features, sm)  # sorted by patient, segment, time
    features = feature_columns(df, cfg.features)
    horizons = sorted(set(b.horizons_min) | set(cfg.forecast.horizons_min))
    df = df.join(make_glucose_targets(df, horizons))  # after the feature list is frozen
    return Prepared(frame=df, features=features)


def fold_splits(prepared: Prepared, cfg: Config, patient: str) -> tuple[Config, Splits]:
    """The fold's config and frames, guarded by ``assert_lopo_fold``."""
    fc = cv.fold_config(cfg, patient)
    splits = split_by_patient_and_time(prepared.frame, fc.split, fc.run.seed)
    assert_lopo_fold(splits, fc.split)  # before anything is fitted
    return fc, splits


# ----------------------------------------------------------------------- heads


def _params(cfg: Config, family: str) -> dict[str, Any]:
    if family in ("hgb", "gbt"):
        params = dict(cfg.model.params.get(family, {}))
        return with_runtime(get_battery_classifier(family), params, cfg)
    if family == "hgb_reg":
        return dict(cfg.forecast.params.get("hgb_reg", {}))
    return dict(_battery(cfg).params.get(family, {}))


def _tau_name(tau: float) -> str:
    return f"q{round(tau * 100):02d}"


def head_specs(cfg: Config, horizon_min: int, families: str = "core") -> list[HeadSpec]:
    if families not in FAMILY_SETS:
        raise ValueError(f"families must be one of {FAMILY_SETS}")
    b, h = _battery(cfg), horizon_min
    specs: list[HeadSpec] = []
    if families in ("core", "all"):
        for f in b.classifiers.core:
            specs.append(HeadSpec(f, "clf", h, f, _params(cfg, f)))
        for f in b.raw_diagnostic:
            specs.append(
                HeadSpec(f"{f}_none", "clf", h, f, _params(cfg, f), options={"strategy": "none"})
            )
        for f in b.level2_cumulative:
            specs.append(HeadSpec(f"{f}_l2", "clf_l2", h, f, _params(cfg, f)))
        for f in b.level2_cumulative:
            specs.append(HeadSpec(f"{f}_cum", "cum", h, f, deps=(f, f"{f}_l2")))
        for d in b.level_decompositions:
            specs.append(HeadSpec(LEVEL_NAMES[d], d, h, "hgb", _params(cfg, "hgb")))
        q = b.quantile
        for r in b.regressors.core:
            if r != "qhgb_reg":
                specs.append(HeadSpec(r, "reg", h, r, _params(cfg, r)))
                continue
            for tau in q.levels:
                specs.append(
                    HeadSpec(
                        f"qhgb_reg_{_tau_name(tau)}",
                        "reg_member",
                        h,
                        "qhgb_reg",
                        {**_params(cfg, "hgb_reg"), "quantile": tau},
                    )
                )
            members = tuple(f"qhgb_reg_{_tau_name(t)}" for t in q.levels)
            for tau in (q.point, q.low_guard):
                specs.append(
                    HeadSpec(
                        f"qhgb_{_tau_name(tau)}",
                        "qrow",
                        h,
                        "qhgb_reg",
                        deps=(f"qhgb_reg_{_tau_name(tau)}",),
                    )
                )
            specs.append(
                HeadSpec(
                    "qhgb_p",
                    "qprob",
                    h,
                    "qhgb_reg",
                    deps=members,
                    options={"levels": list(q.levels), "min_gap": q.min_gap_mgdl},
                )
            )
    if families in ("extended", "all"):
        for f in b.classifiers.extended:
            specs.append(HeadSpec(f, "clf", h, f, _params(cfg, f)))
        for r in b.regressors.extended:
            specs.append(HeadSpec(r, "reg", h, r, _params(cfg, r)))
    return specs


def _hash(spec: HeadSpec, fc: Config, patient: str, dep_hashes: list[str]) -> str:
    """Everything a head's numbers depend on (never the artifacts path)."""
    b = _battery(fc)
    payload = {
        "version": HEAD_VERSION,
        "spec": {
            "name": spec.name,
            "kind": spec.kind,
            "horizon_min": spec.horizon_min,
            "family": spec.family,
            "params": spec.params,
            "options": spec.options,
            "deps": list(spec.deps),
        },
        "deps": dep_hashes,
        "patient": patient,
        "seed": fc.run.seed,
        "data": {
            "patients": fc.data.patients,
            "sampling_minutes": fc.data.sampling_minutes,
            "max_gap_minutes": fc.data.max_gap_minutes,
        },
        "split": fc.split.model_dump(mode="json"),
        "labels": fc.labels.model_dump(mode="json"),
        "features": fc.features.model_dump(mode="json"),
        "imbalance": fc.imbalance.model_dump(mode="json"),
        "calibration": fc.calibration.model_dump(mode="json"),
        "alarm": fc.eval.alarm.model_dump(mode="json"),
        "alarm_threshold": fc.eval.alarm_threshold,
        "near_miss_l2_mgdl": b.near_miss_l2_mgdl,
    }
    if spec.kind in REGRESSOR_ROWS:
        payload["regressor_scoring"] = REGRESSOR_SCORING
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def clip_forecast(pred: np.ndarray) -> tuple[np.ndarray, int, float]:
    """(prediction clipped at 0 mg/dL, number of rows clipped, minimum raw prediction).

    The one place a regressor's output is made scoreable: Clarke refuses negative glucose,
    so every regressor row is clipped here before Clarke, false-low, alarm and RMSE
    scoring. A no-op (same values, count 0) on non-negative predictions."""
    pred = np.asarray(pred, dtype=float)
    neg = pred < 0
    min_raw = float(pred.min()) if len(pred) else float("nan")
    return np.where(neg, 0.0, pred), int(neg.sum()), min_raw


# ------------------------------------------------------------------- fold context


@dataclass
class _Ctx:
    cfg: Config  # the fold's config
    patient: str
    h: int
    features: list[str]
    splits: Splits
    fold_dir: Path
    y0: str
    y1: str
    y2: str
    fit: pd.DataFrame = field(init=False)
    calib: pd.DataFrame = field(init=False)  # labelled calibration rows
    calib_all: pd.DataFrame = field(init=False)  # calibration rows with a reading
    test: pd.DataFrame = field(init=False)  # the test patient's rows with a reading
    rows: forecast.ForecastRows = field(init=False)

    def __post_init__(self) -> None:
        s = self.splits
        self.fit = pipeline.usable(s.fit, self.y0)
        self.calib = pipeline.usable(s.val, self.y0)
        self.calib_all = pipeline.usable(s.val, self.y0, need_label=False).assign(
            **{EVAL_SET: CALIB}
        )
        self.test = pipeline.usable(s.test_unseen, self.y0, need_label=False).assign(
            **{EVAL_SET: UNSEEN}
        )
        self.rows = forecast.forecast_rows(s.labelled, self.cfg, self.h)
        if self.fit.empty or self.calib.empty:
            raise RuntimeError(f"fold {self.patient}: empty fit or calibration rows")

    @property
    def hypo(self) -> float:
        return self.cfg.labels.hypo_threshold_mgdl

    @property
    def level2(self) -> float:
        return self.cfg.labels.level2_mgdl

    def slim(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[pipeline._ALARM_COLUMNS]

    def head_dir(self, name: str) -> Path:
        return self.fold_dir / f"{name}_{self.h}min"


def _fit_rows_labels(ctx: _Ctx, col: str, frame: pd.DataFrame) -> np.ndarray:
    return frame[col].to_numpy(int)


def _auto_weight(y: np.ndarray, cfg: Config) -> np.ndarray | None:
    w_pos = pipeline.positive_weight(y, cfg)
    return None if w_pos is None else np.where(y == 1, w_pos, 1.0)


def _alarm_summary(ctx: _Ctx, on: np.ndarray, hypo: float) -> tuple[dict[str, Any], pd.DataFrame]:
    rules = ctx.cfg.eval.alarm
    score = score_alarms(ctx.slim(ctx.test), on, ctx.h, rules, hypo)
    return summarize_alarms(score, rules), score.events


def _threshold(ctx: _Ctx, p_calib_all: np.ndarray, hypo: float) -> dict[str, Any]:
    return resolve_threshold(
        ctx.slim(ctx.calib_all),
        p_calib_all,
        ctx.h,
        ctx.cfg.eval.alarm,
        ctx.cfg.eval.alarm_threshold,
        hypo,
    )


def _prob_level(
    ctx: _Ctx, p_calib_all: np.ndarray, p_test: np.ndarray, label: str, hypo: float
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Threshold rule on the calibration rows, the test patient's alarm and the ranking
    numbers on its labelled rows: the per-fold row of ``cgm cv`` (``cv._classifier_row``)."""
    thr = _threshold(ctx, p_calib_all, hypo)
    s, events = _alarm_summary(ctx, p_test >= thr["value"], hypo)
    lab = ctx.test[label].notna().to_numpy()
    rep = imbalance_report(ctx.test[label].to_numpy()[lab].astype(int), p_test[lab])
    row = {
        "threshold": thr["value"],
        "threshold_source": thr["source"],
        "calib_events": thr["calib"]["events_known"],
        "calib_days": thr["calib"]["monitored_days"],
        "calib_false_alarms_per_day": thr["calib"]["false_alarms_per_day"],
        **{
            k: s[k]
            for k in (
                "events_known",
                "detected",
                "sensitivity",
                "lead_median_min",
                "true_alarms",
                "false_alarms",
                "monitored_days",
                "false_alarms_per_day",
                "ppv",
            )
        },
        "share_events_lead_ge_15": s.get("share_events_lead_ge_15"),
        "pr_auc": rep["pr_auc"],
        "brier": rep["brier"],
        "prevalence": rep["prevalence"],
        "n_positive": rep["n_positive"],
        "rows_labelled": int(lab.sum()),
    }
    return row, events


def _on_level(ctx: _Ctx, on: np.ndarray, label: str, hypo: float) -> tuple[dict, pd.DataFrame]:
    """A fixed operating point (OvO votes, regressor pred < x): alarm numbers only."""
    s, events = _alarm_summary(ctx, on, hypo)
    row = {
        k: s[k]
        for k in (
            "events_known",
            "detected",
            "sensitivity",
            "lead_median_min",
            "true_alarms",
            "false_alarms",
            "monitored_days",
            "false_alarms_per_day",
            "ppv",
        )
    }
    lab = ctx.test[label].notna().to_numpy()
    row["rows_labelled"] = int(lab.sum())
    row["prevalence"] = float(ctx.test[label].to_numpy()[lab].mean()) if lab.any() else np.nan
    return row, events


def _curve(ctx: _Ctx, p_test: np.ndarray, hypo: float) -> list[dict[str, Any]]:
    """Test operating curve as counts per grid threshold (poolable over folds)."""
    c = operating_curve(ctx.slim(ctx.test), p_test, ctx.h, ctx.cfg.eval.alarm, hypo)
    out = []
    for r in c.to_dict(orient="records"):
        out.append(
            {
                "threshold": r["threshold"],
                "events_known": int(r["events_known"]),
                "detected": int(r["detected"]),
                "false_alarms": float(r["false_alarms_per_day"] * r["monitored_days"]),
                "monitored_days": float(r["monitored_days"]),
            }
        )
    return out


def _events(events: pd.DataFrame, level: str) -> pd.DataFrame:
    keep = ["patient_id", "segment_id", "onset", "censored", "detected", "lead_min"]
    return events[keep].assign(level=level)


def _scores(ctx: _Ctx, **cols: np.ndarray) -> pd.DataFrame:
    t = ctx.test
    out = pd.DataFrame(
        {
            "patient_id": t[schema.PATIENT_ID].to_numpy(),
            "y0": t[ctx.y0].to_numpy(float),
            "y1": t[ctx.y1].to_numpy(float),
            "y2": t[ctx.y2].to_numpy(float),
        }
    )
    for k, v in cols.items():
        out[k] = np.asarray(v, dtype=float)
    return out


def _save_outputs(folder: Path, scores: pd.DataFrame | None, events: list[pd.DataFrame]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if scores is not None:
        scores.to_parquet(folder / "scores.parquet", index=False)
    if events:
        pd.concat(events, ignore_index=True).to_parquet(folder / "events.parquet", index=False)


def _confusion(ctx: _Ctx, pred3: np.ndarray) -> list[list[int]]:
    y3 = three_class(ctx.test[ctx.y0].to_numpy(float), ctx.test[ctx.y2].to_numpy(float))
    return stats.confusion3(y3, pred3).tolist()


def _load_prob(ctx: _Ctx, name: str):
    folder = ctx.head_dir(name)
    head = json.loads((folder / HEAD_MARKER).read_text())
    model = get_battery_classifier(head["family"]).load(folder / "model.joblib")
    return model, Calibrator.load(folder / "calibrator.joblib"), head


# ---- one head ----


def _fit_head(spec: HeadSpec, ctx: Any) -> Any:
    """Fit (or derive) one head on one fold and horizon, save its files; returns the
    head.json content without the hash (the runner adds it and writes the marker last)."""
    folder = ctx.head_dir(spec.name)
    folder.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "head": spec.name,
        "kind": spec.kind,
        "family": spec.family,
        "fold": ctx.patient,
        "horizon_min": spec.horizon_min,
        "params": spec.params,
        "options": spec.options,
        "deps": list(spec.deps),
        "counts": {
            "fit_rows": int(len(ctx.fit)),
            "calib_rows": int(len(ctx.calib)),
            "test_rows": int(len(ctx.test)),
        },
    }
    fn = {
        "clf": _head_clf,
        "clf_l2": _head_clf_l2,
        "cum": _head_cum,
        "l1_band": _head_l1band,
        "ovr": _head_multiclass,
        "multinomial": _head_multiclass,
        "ovo": _head_ovo,
        "reg": _head_reg,
        "reg_member": _head_reg,
        "qrow": _head_qrow,
        "qprob": _head_qprob,
    }[spec.kind]
    return fn(spec, ctx, folder, out)


def _head_clf(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """An l0 classifier (or its ``_none`` raw-calibration copy), exactly as ``cgm cv``."""
    f = ctx.features
    y_fit = ctx.fit[ctx.y0].to_numpy(int)
    y_cal = ctx.calib[ctx.y0].to_numpy(int)
    none = spec.options.get("strategy") == "none"
    weight = None if none else _auto_weight(y_fit, ctx.cfg)
    model = get_battery_classifier(spec.family)(spec.params, seed=ctx.cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(ctx.fit[f], y_fit, sample_weight=weight, X_val=ctx.calib[f], y_val=y_cal)
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    calibrator = Calibrator(ctx.cfg.calibration).fit(model.predict_proba(ctx.calib[f]), y_cal)
    model.save(folder / "model.joblib")
    calibrator.save(folder / "calibrator.joblib")
    raw_test = model.predict_proba(ctx.test[f])
    p_test = calibrator.transform(raw_test)
    p_all = calibrator.transform(model.predict_proba(ctx.calib_all[f]))
    out["l0"], events = _prob_level(ctx, p_all, p_test, ctx.y0, ctx.hypo)
    out["positive_weight"] = None if weight is None else float(weight.max())
    out["n_iter"] = getattr(model, "n_iter", None)
    out["budget"] = getattr(model, "budget", None)  # LightGBM only: n_estimators
    out["eval_set"] = getattr(model, "has_eval_set", None)
    out["raw_kind"] = getattr(model, "raw_kind", "probability")
    _save_outputs(folder, _scores(ctx, p_raw=raw_test, p_cal=p_test), [_events(events, "l0")])
    return out


def _head_clf_l2(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """Binary P(l2) head: auto weight on its own l2 fit labels, isotonic on l2 calibration
    labels, the l2 alarm at ``labels.level2_mgdl``."""
    f = ctx.features
    y_fit = ctx.fit[ctx.y2].to_numpy(int)
    y_cal = ctx.calib[ctx.y2].to_numpy(int)
    weight = _auto_weight(y_fit, ctx.cfg)
    model = get_battery_classifier(spec.family)(spec.params, seed=ctx.cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(ctx.fit[f], y_fit, sample_weight=weight, X_val=ctx.calib[f], y_val=y_cal)
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    calibrator = Calibrator(ctx.cfg.calibration).fit(model.predict_proba(ctx.calib[f]), y_cal)
    model.save(folder / "model.joblib")
    calibrator.save(folder / "calibrator.joblib")
    raw_test = model.predict_proba(ctx.test[f])
    p_test = calibrator.transform(raw_test)
    p_all = calibrator.transform(model.predict_proba(ctx.calib_all[f]))
    out["l2"], events = _prob_level(ctx, p_all, p_test, ctx.y2, ctx.level2)
    out["positive_weight"] = None if weight is None else float(weight.max())
    out["n_iter"] = getattr(model, "n_iter", None)
    out["budget"] = getattr(model, "budget", None)  # LightGBM only: n_estimators
    out["eval_set"] = getattr(model, "has_eval_set", None)
    _save_outputs(folder, _scores(ctx, p_raw=raw_test, p2=p_test), [_events(events, "l2")])
    return out


def _head_cum(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """Cumulative binary (Frank & Hall) from the l0 head and the l2 head."""
    f = ctx.features
    m0, c0, h0 = _load_prob(ctx, spec.deps[0])
    m2, c2, _ = _load_prob(ctx, spec.deps[1])
    t0 = time.perf_counter()
    q0, q1, q2 = combine_cumulative(
        c0.transform(m0.predict_proba(ctx.test[f])), c2.transform(m2.predict_proba(ctx.test[f]))
    )
    a0, _, a2 = combine_cumulative(
        c0.transform(m0.predict_proba(ctx.calib_all[f])),
        c2.transform(m2.predict_proba(ctx.calib_all[f])),
    )
    out["fit_seconds"] = 0.0
    out["l0"] = h0["l0"]  # P(l0) is the l0 head's, unchanged
    out["l2"], events2 = _prob_level(ctx, a2, q2, ctx.y2, ctx.level2)
    out["l2"]["curve"] = _curve(ctx, q2, ctx.level2)
    pred3 = stats.predicted_level(q0, q2, out["l0"]["threshold"], out["l2"]["threshold"])
    out["confusion"] = _confusion(ctx, pred3)
    out["derive_seconds"] = round(time.perf_counter() - t0, 3)
    events0 = pd.read_parquet(ctx.head_dir(spec.deps[0]) / "events.parquet")
    _save_outputs(folder, _scores(ctx, p_cal=q0, p1=q1, p2=q2), [events0, _events(events2, "l2")])
    return out


def _head_l1band(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """Direct binary head on the l1 band (54 <= min < 70); ranking only, no alarm."""
    f = ctx.features
    y_fit = ctx.fit[ctx.y1].to_numpy(int)
    y_cal = ctx.calib[ctx.y1].to_numpy(int)
    weight = _auto_weight(y_fit, ctx.cfg)
    model = get_battery_classifier("hgb")(spec.params, seed=ctx.cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(ctx.fit[f], y_fit, sample_weight=weight)
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    calibrator = Calibrator(ctx.cfg.calibration).fit(model.predict_proba(ctx.calib[f]), y_cal)
    model.save(folder / "model.joblib")
    calibrator.save(folder / "calibrator.joblib")
    p1 = calibrator.transform(model.predict_proba(ctx.test[f]))
    _save_outputs(folder, _scores(ctx, p1=p1), [])
    return out


def _head_multiclass(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """OvR or native multinomial HGB: one-vs-rest isotonic then renormalised."""
    f = ctx.features
    y3_fit = three_class(ctx.fit[ctx.y0].to_numpy(float), ctx.fit[ctx.y2].to_numpy(float))
    y3_cal = three_class(ctx.calib[ctx.y0].to_numpy(float), ctx.calib[ctx.y2].to_numpy(float))
    model = LEVEL_MODELS[spec.kind](spec.params, seed=ctx.cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(ctx.fit[f], y3_fit, sample_weight=class_sample_weight(y3_fit))
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    cal = MulticlassCalibrator(ctx.cfg.calibration).fit(model.predict_proba3(ctx.calib[f]), y3_cal)
    model.save(folder / "model.joblib")
    cal.save(folder / "calibrator.joblib")
    pt = cal.transform(model.predict_proba3(ctx.test[f]))
    pa = cal.transform(model.predict_proba3(ctx.calib_all[f]))
    # P(l0) = P(l1) + P(l2), clipped: the renormalised sum can exceed 1 by one ulp
    p0_t, p0_a = np.minimum(pt[:, 1] + pt[:, 2], 1.0), np.minimum(pa[:, 1] + pa[:, 2], 1.0)
    out["l0"], ev0 = _prob_level(ctx, p0_a, p0_t, ctx.y0, ctx.hypo)
    out["l2"], ev2 = _prob_level(ctx, pa[:, 2], pt[:, 2], ctx.y2, ctx.level2)
    out["l2"]["curve"] = _curve(ctx, pt[:, 2], ctx.level2)
    pred3 = stats.predicted_level(p0_t, pt[:, 2], out["l0"]["threshold"], out["l2"]["threshold"])
    out["confusion"] = _confusion(ctx, pred3)
    _save_outputs(
        folder,
        _scores(ctx, p_cal=p0_t, p1=pt[:, 1], p2=pt[:, 2]),
        [_events(ev0, "l0"), _events(ev2, "l2")],
    )
    return out


def _head_ovo(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """OvO HGB: majority vote, fixed operating points; no probabilities."""
    f = ctx.features
    y3_fit = three_class(ctx.fit[ctx.y0].to_numpy(float), ctx.fit[ctx.y2].to_numpy(float))
    model = OvOHGB(spec.params, seed=ctx.cfg.run.seed)
    t0 = time.perf_counter()
    model.fit(ctx.fit[f], y3_fit, sample_weight=class_sample_weight(y3_fit))
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    model.save(folder / "model.joblib")
    votes = model.predict_votes(ctx.test[f])
    out["l0"], ev0 = _on_level(ctx, votes >= 1, ctx.y0, ctx.hypo)
    out["l2"], ev2 = _on_level(ctx, votes == 2, ctx.y2, ctx.level2)
    out["confusion"] = _confusion(ctx, votes)
    _save_outputs(folder, _scores(ctx, vote=votes), [_events(ev0, "l0"), _events(ev2, "l2")])
    return out


def _regressor_numbers(
    ctx: _Ctx, model: Any
) -> tuple[dict[str, Any], list[pd.DataFrame], pd.DataFrame]:
    """Clarke / RMSE / false lows on the test patient's forecast rows and the alarm
    (pred < 70) on its classifier rows: the per-fold row of ``cgm cv``
    (``cv._regressor_rows``), plus the l2 analogues."""
    cfg, rules = ctx.cfg, ctx.cfg.eval.alarm
    rows = ctx.rows
    held = rows.held[rows.held[EVAL_SET] == UNSEEN]
    ref = held[rows.target].to_numpy(float)
    pred, n_clipped, min_raw = clip_forecast(model.predict(held[ctx.features]))
    days = float((held[schema.SAMPLING_MIN] / 1440).sum())
    c = forecast._block(ref, pred, ctx.hypo)
    low = c["clarke_below_low"]
    counts = c["clarke"]["counts"]
    fl = false_low_block(ref, pred, days, ctx.hypo, rules.near_miss_mgdl)
    alarm_pred, n_clipped_alarm, min_raw_alarm = clip_forecast(
        model.predict(ctx.test[ctx.features])
    )
    a, ev0 = _on_level(ctx, alarm_pred < ctx.hypo, ctx.y0, ctx.hypo)
    out = {
        "n_pred_clipped": n_clipped,  # forecast rows (Clarke, RMSE, false lows)
        "n_pred_clipped_alarm": n_clipped_alarm,  # classifier rows (the alarm)
        "min_raw_pred": min(min_raw, min_raw_alarm),
        "n": c["n"],
        "n_ab": counts["A"] + counts["B"],
        "ab_all": c["clarke"]["percent_AB"],
        "n_ref_below_low": c["n_ref_below_low"],
        "n_ab_below_low": (low["counts"]["A"] + low["counts"]["B"]) if low else 0,
        "ab_low": low["percent_AB"] if low else float("nan"),
        "rmse": c["rmse"],
        "sse": float(np.sum((pred - ref) ** 2)),
        "bias_below_low": float(np.mean(pred[ref < ctx.hypo] - ref[ref < ctx.hypo]))
        if (ref < ctx.hypo).any()
        else float("nan"),
        "alarm_events_known": a["events_known"],
        "alarm_detected": a["detected"],
        "alarm_sensitivity": a["sensitivity"],
        "alarm_false_alarms_per_day": a["false_alarms_per_day"],
        "alarm_false_alarms": a["false_alarms"],
        "alarm_monitored_days": a["monitored_days"],
        "alarm_lead_median_min": a["lead_median_min"],
        "n_pred_below_low": fl["n_pred_below_low"],
        "n_false_low": fl["n_false_low"],
        "false_low_days": fl["monitored_days"],
        "false_low_per_day": fl["false_low_per_day"],
        "false_low_share": fl["false_low_share"],
    }
    # l2 analogues, description: Clarke A+B for ref < 54, false lows below 54 (near 64)
    c2 = forecast._block(ref, pred, ctx.level2)
    low2 = c2["clarke_below_low"]
    fl2 = false_low_block(ref, pred, days, ctx.level2, _battery(cfg).near_miss_l2_mgdl)
    a2, ev2 = _on_level(ctx, alarm_pred < ctx.level2, ctx.y2, ctx.level2)
    out["l2"] = {
        "n_ref_below_l2": c2["n_ref_below_low"],
        "n_ab_below_l2": (low2["counts"]["A"] + low2["counts"]["B"]) if low2 else 0,
        "n_false_low": fl2["n_false_low"],
        "n_false_low_near_miss": fl2["n_false_low_near_miss"],
        "n_pred_below_low": fl2["n_pred_below_low"],
        "false_low_days": fl2["monitored_days"],
        **{f"alarm_{k}": v for k, v in a2.items()},
    }
    scores = pd.DataFrame(
        {"patient_id": held[schema.PATIENT_ID].to_numpy(), "ref": ref, "forecast": pred}
    )
    return out, [_events(ev0, "l0"), _events(ev2, "l2")], scores


def _head_reg(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """A regressor fitted as ``forecast.fit_forecasts`` does (unweighted; validation rows
    passed, used by none of the battery's regressors). Quantile members are only fitted:
    their rows are ``qhgb_q*`` and ``qhgb_p``."""
    rows, f = ctx.rows, ctx.features
    model = get_battery_regressor(spec.family)(spec.params, seed=ctx.cfg.run.seed)
    X_val = rows.calib[f] if len(rows.calib) else None
    y_val = rows.calib[rows.target].to_numpy(float) if len(rows.calib) else None
    t0 = time.perf_counter()
    model.fit(rows.fit[f], rows.fit[rows.target].to_numpy(float), X_val=X_val, y_val=y_val)
    out["fit_seconds"] = round(time.perf_counter() - t0, 3)
    out["n_iter"] = getattr(model, "n_iter", None)
    out["budget"] = getattr(model, "budget", None)  # LightGBM only: n_estimators
    out["eval_set"] = getattr(model, "has_eval_set", None)
    model.save(folder / "model.joblib")
    if spec.kind == "reg_member":
        return out
    out["regressor"], events, scores = _regressor_numbers(ctx, model)
    _save_outputs(folder, scores, events)
    return out


def _head_qrow(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """``qhgb_q50`` / ``qhgb_q20``: one quantile member scored as a regressor row."""
    model = get_battery_regressor("qhgb_reg").load(ctx.head_dir(spec.deps[0]) / "model.joblib")
    out["fit_seconds"] = 0.0
    out["regressor"], events, scores = _regressor_numbers(ctx, model)
    _save_outputs(folder, scores, events)
    return out


def _head_qprob(spec: HeadSpec, ctx: _Ctx, folder: Path, out: dict) -> dict:
    """P(glucose(t + h) < 70) off the sorted quantile grid, isotonic on the calibration
    rows' l0 labels, then an ordinary classifier row."""
    f = ctx.features
    levels, gap = spec.options["levels"], spec.options["min_gap"]
    members = [
        get_battery_regressor("qhgb_reg").load(ctx.head_dir(d) / "model.joblib") for d in spec.deps
    ]

    def cdf(frame: pd.DataFrame) -> np.ndarray:
        grid = np.column_stack([m.predict(frame[f]) for m in members])
        return quantile_cdf_at(grid, levels, ctx.hypo, min_gap=gap)

    out["fit_seconds"] = 0.0
    raw_cal = cdf(ctx.calib)
    calibrator = Calibrator(ctx.cfg.calibration).fit(raw_cal, ctx.calib[ctx.y0].to_numpy(int))
    calibrator.save(folder / "calibrator.joblib")
    raw_test = cdf(ctx.test)
    p_test = calibrator.transform(raw_test)
    p_all = calibrator.transform(cdf(ctx.calib_all))
    out["l0"], events = _prob_level(ctx, p_all, p_test, ctx.y0, ctx.hypo)
    out["raw_kind"] = "quantile_cdf"
    _save_outputs(folder, _scores(ctx, p_raw=raw_test, p_cal=p_test), [_events(events, "l0")])
    return out


# ------------------------------------------------------------------------ runner


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=cv._jsonable))


def _fold_levels(ctx: _Ctx) -> dict[str, Any]:
    sep = ctx.cfg.eval.alarm.event_separation_min
    return {
        "patient": ctx.patient,
        "sampling_min": int(ctx.test[schema.SAMPLING_MIN].iloc[0]),
        "test": lopo.hypo_level_counts(ctx.test, ctx.hypo, ctx.level2, sep),
        "calibration": lopo.hypo_level_counts(ctx.calib_all, ctx.hypo, ctx.level2, sep),
        "calibration_patients": sorted(ctx.calib_all[schema.PATIENT_ID].unique().tolist()),
    }


def run_battery(
    cfg: Config,
    folds: list[str] | None = None,
    families: str = "core",
    retrain: bool = False,
    summarize: bool = True,
    gate: bool = True,
) -> Path:
    """Prepare once, then per fold (guard first) and horizon fit every head not cached;
    then the consistency gate (if roots are configured) and the summary."""
    b = _battery(cfg)
    if cfg.split.lopo_test_patient is not None:
        raise ValueError("cgm battery takes the base config; folds set split.lopo_test_patient")
    root = battery_root(cfg)
    prepared = prepare_once(cfg)
    every = lopo_folds(prepared.frame[schema.PATIENT_ID].unique().tolist())
    unknown = sorted(set(folds or []) - set(every))
    if unknown:
        raise ValueError(f"unknown fold patient(s): {unknown}")
    chosen = [p for p in every if not folds or p in folds]
    timings: list[dict[str, Any]] = []
    for patient in chosen:
        fc, splits = fold_splits(prepared, cfg, patient)
        fold_dir = root / f"fold_{patient}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for h in b.horizons_min:
            ctx = _Ctx(
                cfg=fc,
                patient=patient,
                h=h,
                features=prepared.features,
                splits=splits,
                fold_dir=fold_dir,
                y0=label_column(h),
                y1=level_label_column(h, "l1"),
                y2=level_label_column(h, "l2"),
            )
            if h == b.horizons_min[0]:
                _write_json(fold_dir / "fold.json", _fold_levels(ctx))
            hashes: dict[str, str] = {}
            for spec in head_specs(cfg, h, families):
                digest = _hash(spec, fc, patient, [hashes[d] for d in spec.deps])
                hashes[spec.name] = digest
                folder = ctx.head_dir(spec.name)
                marker = folder / HEAD_MARKER
                cached = marker.exists() and json.loads(marker.read_text()).get("hash") == digest
                if cached and not retrain:
                    head = json.loads(marker.read_text())
                    timings.append(_timing(spec, patient, head, fitted=False))
                    continue
                marker.unlink(missing_ok=True)  # an interrupted head never looks cached
                t0 = time.perf_counter()
                head = _fit_head(spec, ctx)
                head |= {"hash": digest, "seconds": round(time.perf_counter() - t0, 3)}
                _write_json(marker, head)  # last: marks the head complete
                timings.append(_timing(spec, patient, head, fitted=True))
                log.info("fold %s %s: %.1fs", patient, spec.folder, head["seconds"])
    root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(timings).to_csv(root / "timings.csv", index=False)
    if gate and (b.gate.classifier_roots or b.gate.regressor_root):
        result = consistency_gate(cfg, root, chosen)
        if not result["pass"]:
            raise RuntimeError(f"consistency gate failed; see {root / 'gate.json'}")
    if summarize:
        _summarize(cfg, root)
    return root


def _timing(spec: HeadSpec, patient: str, head: dict, fitted: bool) -> dict[str, Any]:
    return {
        "head": spec.name,
        "family": spec.family,
        "kind": spec.kind,
        "fold": patient,
        "horizon_min": spec.horizon_min,
        "fitted": fitted,
        "seconds": head.get("seconds"),
        "fit_seconds": head.get("fit_seconds"),
    }


# -------------------------------------------------------------------------- gate


def _same(a: Any, b: Any, rel_tol: float | None) -> bool:
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    if rel_tol is None:
        return a == b
    return abs(a - b) <= rel_tol * max(abs(a), abs(b))


def _gate_folds(cfg: Config, lroot: Path) -> dict[str, dict]:
    """A LOPO root's folds by patient; refuses a root recorded for another dataset."""
    folds = cv._read_folds(lroot)
    for f in folds:
        check_run_dataset(cfg.dataset, f["cfg"].dataset, f"gate root {lroot} (fold {f['patient']})")
    return {f["patient"]: f for f in folds}


def consistency_gate(cfg: Config, root: Path, folds: list[str] | None = None) -> dict[str, Any]:
    """The battery's reference rows against the LOPO roots, column by column: exact for
    ``gate.exact``, relative ``gate.rel_tol`` otherwise. Writes ``gate.json``."""
    b = _battery(cfg)
    g = b.gate
    folds = folds or [g.fold]
    rows: list[dict[str, Any]] = []

    def tol(head: str) -> float | None:
        return None if head in g.exact else g.rel_tol.get(head)

    def compare(head, h, patient, mine, theirs, columns):
        for col in columns:
            a, ref = mine.get(col), theirs.get(col)
            rows.append(
                {
                    "head": head,
                    "fold": patient,
                    "horizon_min": int(h),
                    "column": col,
                    "battery": a,
                    "lopo": ref,
                    "rel_tol": tol(head),
                    "ok": _same(a, ref, tol(head)),
                }
            )

    def head_json(patient: str, name: str, h: int) -> dict | None:
        path = root / f"fold_{patient}" / f"{name}_{h}min" / HEAD_MARKER
        return json.loads(path.read_text()) if path.exists() else None

    for head, by_h in g.classifier_roots.items():
        for h, lroot in by_h.items():
            if int(h) not in b.horizons_min:
                continue
            ref_folds = _gate_folds(cfg, Path(lroot))
            for p in folds:
                mine = head_json(p, head, int(h))
                if mine is None or p not in ref_folds:
                    rows.append(
                        {
                            "head": head,
                            "fold": p,
                            "horizon_min": int(h),
                            "column": "*",
                            "battery": mine is not None,
                            "lopo": p in ref_folds,
                            "rel_tol": tol(head),
                            "ok": False,
                        }
                    )
                    continue
                compare(
                    head,
                    h,
                    p,
                    mine["l0"],
                    cv._classifier_row(ref_folds[p]),
                    CLASSIFIER_GATE_COLUMNS,
                )
    if g.regressor_root is not None:
        ref_folds = _gate_folds(cfg, Path(g.regressor_root))
        names = [n for n in [*g.exact, *g.rel_tol] if n in BATTERY_REGRESSOR_NAMES]
        for p in folds:
            ref_rows = cv._regressor_rows(ref_folds[p]) if p in ref_folds else []
            for name in names:
                for h in b.horizons_min:
                    mine = head_json(p, name, h)
                    theirs = [r for r in ref_rows if r["model"] == name and r["horizon_min"] == h]
                    if mine is None or not theirs:
                        rows.append(
                            {
                                "head": name,
                                "fold": p,
                                "horizon_min": int(h),
                                "column": "*",
                                "battery": mine is not None,
                                "lopo": bool(theirs),
                                "rel_tol": tol(name),
                                "ok": False,
                            }
                        )
                        continue
                    compare(name, h, p, mine["regressor"], theirs[0], REGRESSOR_GATE_COLUMNS)
    result = {"pass": bool(rows) and all(r["ok"] for r in rows), "folds": folds, "rows": rows}
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "gate.json", result)
    bad = [r for r in rows if not r["ok"]]
    log.info("consistency gate: %s (%d columns, %d differ)", result["pass"], len(rows), len(bad))
    return result


BATTERY_REGRESSOR_NAMES = {
    "persistence",
    "hgb_reg",
    "ridge",
    "rf_reg",
    "et_reg",
    "mlp_reg",
    "nys_svr",
}


# ----------------------------------------------------------------------- summary

LEVEL_SCORE = {"l0": ("y0", "p_cal"), "l1": ("y1", "p1"), "l2": ("y2", "p2")}
NOT_RUN = "not_run"


class _Pool:
    """Per-head, per-fold numbers and pooled rows for one battery root."""

    def __init__(self, cfg: Config, root: Path) -> None:
        self.cfg, self.root = cfg, root
        b = _battery(cfg)
        self.folds = sorted(
            p.name.removeprefix("fold_") for p in root.glob("fold_*") if (p / "fold.json").exists()
        )
        if not self.folds:
            raise RuntimeError(f"no battery folds under {root}")
        self.index = {p: i for i, p in enumerate(self.folds)}
        self.levels = {
            p: json.loads((root / f"fold_{p}" / "fold.json").read_text()) for p in self.folds
        }
        self.boot = stats.PatientBootstrap(len(self.folds), b.verdict.resamples, cfg.run.seed)
        self.rule = b.verdict
        self.specs: dict[tuple[str, int], HeadSpec] = {}
        self.heads: dict[tuple[str, int], dict[str, dict]] = {}
        for h in b.horizons_min:
            for spec in head_specs(cfg, h, "all"):
                found = {}
                for p in self.folds:
                    path = root / f"fold_{p}" / spec.folder / HEAD_MARKER
                    if path.exists():
                        found[p] = json.loads(path.read_text())
                if found:
                    self.specs[(spec.name, h)] = spec
                    self.heads[(spec.name, h)] = found
        self._scores: dict[tuple[str, int], pd.DataFrame | None] = {}
        self._events: dict[tuple[str, int], pd.DataFrame | None] = {}

    def has(self, name: str, h: int) -> bool:
        return (name, h) in self.heads

    def fold_values(self, name: str, h: int, getter) -> np.ndarray:
        heads = self.heads.get((name, h), {})
        return np.array(
            [getter(heads[p]) if p in heads else np.nan for p in self.folds], dtype=float
        )

    def _read(self, name: str, h: int, file: str) -> pd.DataFrame | None:
        frames = []
        for p in self.heads.get((name, h), {}):
            path = self.root / f"fold_{p}" / f"{name}_{h}min" / file
            if path.exists():
                frames.append(pd.read_parquet(path))
        return pd.concat(frames, ignore_index=True) if frames else None

    def scores(self, name: str, h: int) -> pd.DataFrame | None:
        key = (name, h)
        if key not in self._scores:
            self._scores[key] = self._read(name, h, "scores.parquet")
        return self._scores[key]

    def events(self, name: str, h: int, level: str = "l0") -> pd.DataFrame | None:
        key = (name, h)
        if key not in self._events:
            self._events[key] = self._read(name, h, "events.parquet")
        ev = self._events[key]
        return None if ev is None else ev[ev["level"] == level]

    def group(self, patients: pd.Series) -> np.ndarray:
        return patients.map(self.index).to_numpy()

    # ---- metric engine: (point, per-fold values, bootstrap values)

    def ratio(self, num: np.ndarray, den: np.ndarray, scale: float = 1.0):
        ok = ~(np.isnan(num) | np.isnan(den))
        n, d = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
        point = scale * n.sum() / d.sum() if d.sum() else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            per = scale * num / den
        return float(point), per, scale * self.boot.ratio(n, d)

    def ranked(self, name: str, h: int, level: str, score_col: str | None = None):
        s = self.scores(name, h)
        y_col, col = LEVEL_SCORE[level]
        col = score_col or col
        if s is None or col not in s:
            if level != "l0" and s is not None and "p_cal" in s:
                col = "p_cal"  # P(l0) as the l1 / l2 score (the plain classifiers)
            else:
                nan = np.full(len(self.folds), np.nan)
                return np.nan, nan, np.full(self.boot.resamples, np.nan)
        s = s[s[y_col].notna()]
        y, p, g = s[y_col].to_numpy(int), s[col].to_numpy(float), self.group(s["patient_id"])
        point = stats.weighted_average_precision(y, p)
        per = np.array(
            [
                stats.weighted_average_precision(y[g == i], p[g == i]) if (g == i).any() else np.nan
                for i in range(len(self.folds))
            ]
        )
        return point, per, self.boot.average_precision(y, p, g)

    def brier(self, name: str, h: int, level: str = "l0"):
        s = self.scores(name, h)
        y_col, col = LEVEL_SCORE[level]
        if s is None or col not in s:
            nan = np.full(len(self.folds), np.nan)
            return np.nan, nan, np.full(self.boot.resamples, np.nan)
        s = s[s[y_col].notna()]
        g = self.group(s["patient_id"])
        sq = (s[col].to_numpy(float) - s[y_col].to_numpy(float)) ** 2
        num = np.bincount(g, weights=sq, minlength=len(self.folds)).astype(float)
        den = np.bincount(g, minlength=len(self.folds)).astype(float)
        return self.ratio(np.where(den > 0, num, np.nan), np.where(den > 0, den, np.nan))

    def ece(self, name: str, h: int, which: str):
        s = self.scores(name, h)
        col = "p_raw" if which == "raw" else "p_cal"
        kind = next(iter(self.heads.get((name, h), {}).values()), {}).get("raw_kind")
        if s is None or col not in s or (which == "raw" and kind == "margin"):
            nan = np.full(len(self.folds), np.nan)
            return np.nan, nan, np.full(self.boot.resamples, np.nan)
        s = s[s["y0"].notna()]
        y, p, g = s["y0"].to_numpy(float), s[col].to_numpy(float), self.group(s["patient_id"])
        edges = stats.ece_edges(p, self.rule.ece_bins)
        count, sp, sy = stats.ece_bin_sums(y, p, edges, g, len(self.folds))
        point = stats.ece_from_sums(count.sum(0), sp.sum(0), sy.sum(0))
        per = np.array([stats.ece_from_sums(count[i], sp[i], sy[i]) for i in range(len(count))])
        return point, per, self.boot.ece(count, sp, sy)

    def alarm(self, name: str, h: int, metric: str, level: str = "l0"):
        kind = self.specs[(name, h)].kind
        if kind in ("reg", "qrow"):
            blk = (
                (lambda hd: hd["regressor"])
                if level == "l0"
                else (
                    lambda hd: {
                        k.removeprefix("alarm_"): v for k, v in hd["regressor"]["l2"].items()
                    }
                )
            )
            if level == "l0":
                det, known = "alarm_detected", "alarm_events_known"
                false, days = "alarm_false_alarms", "alarm_monitored_days"
            else:
                det, known, false, days = (
                    "detected",
                    "events_known",
                    "false_alarms",
                    "monitored_days",
                )
        else:
            blk = lambda hd: hd[level]  # noqa: E731
            det, known, false, days = "detected", "events_known", "false_alarms", "monitored_days"
        if metric == "sensitivity":
            return self.ratio(
                self.fold_values(name, h, lambda hd: blk(hd)[det]),
                self.fold_values(name, h, lambda hd: blk(hd)[known]),
            )
        return self.ratio(
            self.fold_values(name, h, lambda hd: blk(hd)[false]),
            self.fold_values(name, h, lambda hd: blk(hd)[days]),
        )

    def reg(self, name: str, h: int, metric: str):
        r = lambda key: self.fold_values(name, h, lambda hd: hd["regressor"][key])  # noqa: E731
        if metric == "rmse":
            point, per, boot = self.ratio(r("sse"), r("n"))
            return float(np.sqrt(point)), np.sqrt(per), np.sqrt(boot)
        if metric == "ab_low":
            return self.ratio(r("n_ab_below_low"), r("n_ref_below_low"), 100.0)
        if metric == "ab_all":
            return self.ratio(r("n_ab"), r("n"), 100.0)
        if metric == "false_low_per_day":
            return self.ratio(r("n_false_low"), r("false_low_days"))
        raise ValueError(metric)

    def metric(self, name: str, h: int, metric: str):
        if not self.has(name, h):
            return None
        if metric in ("pr_auc", "l1_pr_auc", "l2_pr_auc"):
            level = {"pr_auc": "l0", "l1_pr_auc": "l1", "l2_pr_auc": "l2"}[metric]
            return self.ranked(name, h, level)
        if metric == "brier":
            return self.brier(name, h)
        if metric in ("raw_ece", "cal_ece"):
            return self.ece(name, h, metric.removesuffix("_ece"))
        if metric in ("sensitivity", "false_alarms_per_day"):
            return self.alarm(name, h, metric)
        if metric in ("rmse", "ab_low", "false_low_per_day"):
            return self.reg(name, h, metric)
        raise ValueError(f"unknown metric {metric!r}")

    def clip_info(self, name: str, h: int) -> dict[str, Any]:
        """Regressor rows: predictions clipped at 0 (summed over folds) and the minimum raw
        prediction (over folds); empty for other heads."""
        if not self.has(name, h) or self.specs[(name, h)].kind not in REGRESSOR_ROWS:
            return {}
        reg = [hd["regressor"] for hd in self.heads[(name, h)].values()]
        return {
            "n_pred_clipped": int(sum(r.get("n_pred_clipped", 0) for r in reg)),
            "n_pred_clipped_alarm": int(sum(r.get("n_pred_clipped_alarm", 0) for r in reg)),
            "min_raw_pred": float(min(r.get("min_raw_pred", np.nan) for r in reg)),
        }

    def level_events(self, level: str) -> np.ndarray:
        key = {"l1": "l1_events", "l2": "l2_known"}[level]
        return np.array([self.levels[p]["test"][key] for p in self.folds], dtype=float)

    def lead_median(self, name: str, h: int, level: str = "l0") -> float:
        ev = self.events(name, h, level)
        if ev is None:
            return float("nan")
        known = ev[~ev["censored"].astype(bool) & ev["detected"].astype(bool)]
        return float(np.median(known["lead_min"])) if len(known) else float("nan")


def _cell(pool: _Pool, cell) -> dict[str, Any]:
    """One pre-registered cell, flagged when a regressor in it had predictions clipped."""
    out = _cell_outcome(pool, cell)
    flags = []
    for name in (cell.family, cell.vs):
        info = pool.clip_info(name, cell.h)
        n = info.get("n_pred_clipped", 0) + info.get("n_pred_clipped_alarm", 0)
        if n:
            flags.append(
                f"{name}: {n} predictions clipped at 0 (min raw {info['min_raw_pred']:.1f})"
            )
    out["clip_flag"] = "; ".join(flags)
    return out


def _cell_outcome(pool: _Pool, cell) -> dict[str, Any]:
    """One pre-registered cell: observed outcome, match and the numbers behind it."""
    rule = pool.rule
    row: dict[str, Any] = {
        "id": cell.id,
        "family": cell.family,
        "vs": cell.vs,
        "metric": cell.metric,
        "h": cell.h,
        "predict": cell.predict,
    }
    missing = [n for n in (cell.family, cell.vs) if not pool.has(n, cell.h)]
    if cell.metric == "rmse_gap_growth":
        missing += [n for n in (cell.family, cell.vs) for hh in (30,) if not pool.has(n, hh)]
    if missing:
        return {**row, "observed": NOT_RUN, "match": stats.OPEN, "note": f"not run: {missing}"}

    if cell.metric == "l2_claim":
        f_point, _, f_boot = pool.ranked(cell.family, cell.h, "l2")
        c_point, _, c_boot = pool.ranked(cell.vs, cell.h, "l2", score_col="p_cal")
        s = pool.scores(cell.family, cell.h)
        y2 = s.loc[s["y2"].notna(), "y2"]
        prevalence = float(y2.mean())
        ap_ci = stats.interval(f_boot, rule.ci_level)
        diff_ci = stats.interval(f_boot - c_boot, rule.ci_level)
        met = stats.l2_claim(ap_ci, prevalence, diff_ci)
        observed = stats.CLAIM_MET if met else stats.CLAIM_NOT_MET
        return {
            **row,
            "observed": observed,
            "match": stats.cell_match(cell.predict, observed),
            "point_f": f_point,
            "point_c": c_point,
            "diff": f_point - c_point,
            "ci_lo": diff_ci[0],
            "ci_hi": diff_ci[1],
            "f_ci_lo": ap_ci[0],
            "f_ci_hi": ap_ci[1],
            "prevalence": prevalence,
            "l2_events": float(pool.level_events("l2").sum()),
            "note": ""
            if met
            else (
                "no evidence that l2 is separable from l0 at this sample size "
                f"(pooled l2 events {int(pool.level_events('l2').sum())}, "
                f"l2 PR-AUC interval width {ap_ci[1] - ap_ci[0]:.3f})"
            ),
        }

    if cell.metric == "ovo_dominated":
        heads = pool.heads[(cell.family, cell.h)]
        tot = {
            k: sum(hd["l2"][k] for hd in heads.values())
            for k in ("detected", "events_known", "false_alarms", "monitored_days")
        }
        sens = tot["detected"] / tot["events_known"] if tot["events_known"] else np.nan
        fa = tot["false_alarms"] / tot["monitored_days"] if tot["monitored_days"] else np.nan
        dom = stats.ovo_dominated(sens, fa, pooled_l2_curve(pool, cell.vs, cell.h))
        observed = stats.DOMINATED if dom else stats.NOT_DOMINATED
        return {
            **row,
            "observed": observed,
            "match": stats.cell_match(cell.predict, observed),
            "point_f": sens,
            "point_c": fa,
            "note": f"OvO l2 point: sensitivity {sens:.3f}, false alarms/day {fa:.3f} "
            "(point estimate, no bootstrap)",
        }

    higher = stats.HIGHER_IS_BETTER[cell.metric]
    eligible = None
    if cell.metric == "lead_paired":
        ev_f = pool.events(cell.family, cell.h)
        ev_c = pool.events(cell.vs, cell.h)
        lead = stats.paired_lead(ev_f, ev_c, rule.paired_lead_min_common_events)
        diffs = lead["diffs"]
        point = lead["median"]
        boot = pool.boot.median(diffs["diff"].to_numpy(float), pool.group(diffs["patient_id"]))
        fold = np.array([lead["per_fold"].get(p, np.nan) for p in pool.folds])
        extra = {
            k: lead[k]
            for k in (
                "n_common",
                "unpaired_median_f",
                "unpaired_median_c",
                "share_only_f",
                "share_only_c",
            )
        }
        point_f, point_c = lead["unpaired_median_f"], lead["unpaired_median_c"]
    elif cell.metric == "rmse_gap_growth":
        parts = {}
        for hh in (30, cell.h):
            pf, ff, bf = pool.reg(cell.family, hh, "rmse")
            pc, fc_, bc = pool.reg(cell.vs, hh, "rmse")
            parts[hh] = (pf - pc, ff - fc_, bf - bc)
        point = parts[cell.h][0] - parts[30][0]
        fold = parts[cell.h][1] - parts[30][1]
        boot = parts[cell.h][2] - parts[30][2]
        point_f, point_c = parts[cell.h][0], parts[30][0]
        extra = {"gap_60": parts[cell.h][0], "gap_30": parts[30][0]}
    else:
        mf, mc = (
            pool.metric(cell.family, cell.h, cell.metric),
            pool.metric(cell.vs, cell.h, cell.metric),
        )
        point_f, point_c = mf[0], mc[0]
        point, fold, boot = mf[0] - mc[0], mf[1] - mc[1], mf[2] - mc[2]
        extra = {}
        if cell.metric in ("l1_pr_auc", "l2_pr_auc"):
            level = cell.metric[:2]
            eligible = pool.level_events(level) >= rule.level_min_test_events
    res = stats.cell_outcome(point, boot, fold, higher, rule, eligible)
    return {
        **row,
        "observed": res["outcome"],
        "match": stats.cell_match(cell.predict, res["outcome"]),
        "point_f": point_f,
        "point_c": point_c,
        "diff": res["point"],
        "ci_lo": res["ci"][0],
        "ci_hi": res["ci"][1],
        "folds_better": res["folds_better"],
        "folds_worse": res["folds_worse"],
        "folds_needed": res["folds_needed"],
        "pooled_only": res["pooled_only"],
        **extra,
        "note": "",
    }


def _summary_rows(pool: _Pool) -> list[dict[str, Any]]:
    rows = []
    for (name, h), heads in pool.heads.items():
        spec = pool.specs[(name, h)]
        if spec.kind == "reg_member":
            continue
        base = {
            "head": name,
            "family": spec.family,
            "kind": spec.kind,
            "horizon_min": h,
            "n_folds": len(heads),
            "complete": len(heads) == len(pool.folds),
            "fit_seconds": float(sum(hd.get("fit_seconds") or 0 for hd in heads.values())),
            "seconds": float(sum(hd.get("seconds") or 0 for hd in heads.values())),
        }
        if spec.kind in ("reg", "qrow"):
            r = {**base, "level": "l0"}
            for m in ("rmse", "ab_all", "ab_low", "false_low_per_day"):
                r[m] = pool.reg(name, h, m)[0]
            for m in ("sensitivity", "false_alarms_per_day"):
                r[m] = pool.alarm(name, h, m)[0]
            r["events_known"] = float(
                np.nansum(
                    pool.fold_values(name, h, lambda hd: hd["regressor"]["alarm_events_known"])
                )
            )
            r["lead_median_min"] = pool.lead_median(name, h)
            r.update(pool.clip_info(name, h))
            r["bias_below_low_mean_of_patients"] = float(
                np.nanmean(pool.fold_values(name, h, lambda hd: hd["regressor"]["bias_below_low"]))
            )
            rows.append(r)
            l2 = {**base, "level": "l2"}
            g = lambda k: pool.fold_values(name, h, lambda hd: hd["regressor"]["l2"][k])  # noqa: E731,B023
            l2["ab_low"] = pool.ratio(g("n_ab_below_l2"), g("n_ref_below_l2"), 100.0)[0]
            l2["false_low_per_day"] = pool.ratio(g("n_false_low"), g("false_low_days"))[0]
            for m in ("sensitivity", "false_alarms_per_day"):
                l2[m] = pool.alarm(name, h, m, "l2")[0]
            l2["events_known"] = float(np.nansum(g("alarm_events_known")))
            l2["lead_median_min"] = pool.lead_median(name, h, "l2")
            rows.append(l2)
            continue
        first = next(iter(heads.values()))
        for level in ("l0", "l1", "l2"):
            if level == "l0" and "l0" not in first:
                continue
            if level == "l1" and spec.kind not in (
                "clf",
                "cum",
                "ovr",
                "multinomial",
                "l1_band",
                "ovo",
            ):
                continue
            if level == "l2" and "l2" not in first and spec.kind not in ("clf",):
                continue
            if spec.kind == "l1_band" and level != "l1":
                continue
            r = {**base, "level": level}
            r["pr_auc"] = pool.ranked(name, h, level)[0]
            r["brier"] = pool.brier(name, h, level)[0]
            if level == "l0":
                r["raw_ece"] = pool.ece(name, h, "raw")[0]
                r["cal_ece"] = pool.ece(name, h, "cal")[0]
                s = pool.scores(name, h)
                if s is not None and "p_cal" in s:
                    lab = s[s["y0"].notna()]
                    if "p_raw" in lab and first.get("raw_kind") != "margin":
                        fit = stats.calibration_slope(lab["y0"], lab["p_raw"])
                        r["slope_raw"], r["intercept_raw"] = fit["slope"], fit["intercept"]
                    fit = stats.calibration_slope(lab["y0"], lab["p_cal"])
                    r["slope_cal"], r["intercept_cal"] = fit["slope"], fit["intercept"]
                    r["pr_auc_mean_of_patients"] = float(np.nanmean(pool.ranked(name, h, "l0")[1]))
                    r["brier_mean_of_patients"] = float(np.nanmean(pool.brier(name, h)[1]))
                    r["prevalence"] = float(lab["y0"].mean())
            else:
                r["raw_ece"] = r["cal_ece"] = np.nan
            if level in first:
                for k in (
                    "events_known",
                    "detected",
                    "false_alarms",
                    "monitored_days",
                    "true_alarms",
                ):
                    r[k] = float(
                        np.nansum(pool.fold_values(name, h, lambda hd, k=k, lv=level: hd[lv][k]))
                    )
                r["sensitivity"] = pool.alarm(name, h, "sensitivity", level)[0]
                r["false_alarms_per_day"] = pool.alarm(name, h, "false_alarms_per_day", level)[0]
                tf = r["true_alarms"] + r["false_alarms"]
                r["ppv"] = r["true_alarms"] / tf if tf else np.nan
                r["lead_median_min"] = pool.lead_median(name, h, level)
                if "threshold" in first[level]:
                    r["threshold_median"] = float(
                        np.nanmedian(
                            pool.fold_values(name, h, lambda hd, lv=level: hd[lv]["threshold"])
                        )
                    )
            elif level != "l0":
                r["events_known"] = float(pool.level_events(level).sum())
            rows.append(r)
    return rows


PER_FOLD_METRICS = ("pr_auc", "sensitivity", "false_alarms_per_day")


def pooled_l2_curve(pool: _Pool, name: str, h: int) -> pd.DataFrame:
    """The comparator's l2 operating curve that ``ovo_dominated`` reads: each fold's
    ``head.json`` l2 grid counts summed per threshold, then sensitivity and false
    alarms/day. One helper for the cell and for the summary's ``l2_curves`` block."""
    curves = (
        pd.concat([pd.DataFrame(hd["l2"]["curve"]) for hd in pool.heads[(name, h)].values()])
        .groupby("threshold", as_index=False)
        .sum()
    )
    curves["sensitivity"] = curves["detected"] / curves["events_known"]
    curves["false_alarms_per_day"] = curves["false_alarms"] / curves["monitored_days"]
    return curves


def l2_curve_rows(pool: _Pool, cells: list) -> list[dict[str, Any]]:
    """Every comparator curve an ``ovo_dominated`` cell evaluates, one row per threshold
    (aggregate counts only). Strict: the comparator must have every fold."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for cell in cells:
        key = (cell.vs, cell.h)
        if cell.metric != "ovo_dominated" or key in seen:
            continue
        seen.add(key)
        heads = pool.heads.get(key, {})
        missing = [p for p in pool.folds if p not in heads]
        if missing:
            raise RuntimeError(
                f"l2_curves: head {cell.vs} at {cell.h} min has no head.json for {missing}"
            )
        for rec in pooled_l2_curve(pool, *key).to_dict("records"):
            rows.append({"head": cell.vs, "horizon_min": cell.h, **rec})
    return rows


def per_fold_rows(pool: _Pool) -> list[dict[str, Any]]:
    """One row per l0 classifier head, horizon and fold: the test patient's numbers copied
    verbatim from that head's ``head.json`` (aggregates only, nothing recomputed).

    Strict: every l0 classifier head must have every fold, an ``l0`` block and every metric
    key, or this raises; a gap never becomes a silent None or a short table."""
    rows = []
    for (name, h), heads in pool.heads.items():
        spec = pool.specs[(name, h)]
        if spec.kind != "clf":
            continue
        missing = [p for p in pool.folds if p not in heads]
        if missing:
            raise RuntimeError(f"per_fold: head {name} at {h} min has no head.json for {missing}")
        for p in pool.folds:
            try:
                l0 = heads[p]["l0"]
                values = {m: l0[m] for m in PER_FOLD_METRICS}
            except KeyError as err:
                raise RuntimeError(
                    f"per_fold: head {name} at {h} min, fold {p}: head.json lacks {err}"
                ) from err
            rows.append(
                {"head": name, "family": spec.family, "horizon_min": h, "fold": p, **values}
            )
    return rows


def summarize(cfg: Config, root: Path) -> dict[str, Any]:
    """Pooled rows per head, horizon and level; the pre-registered cells and hypothesis
    verdicts; confusion matrices. Aggregates only (no per-row values)."""
    b = _battery(cfg)
    pool = _Pool(cfg, root)
    rows = _summary_rows(pool)
    cells = [_cell(pool, c) for c in b.cells]
    by_id = {c["id"]: c for c in cells}
    hypotheses = {
        name: {
            "cells": ids,
            "matches": [by_id[i]["match"] for i in ids],
            "verdict": stats.hypothesis_verdict([by_id[i]["match"] for i in ids]),
        }
        for name, ids in b.hypotheses.items()
    }
    confusion = []
    for (name, h), heads in pool.heads.items():
        mats = [np.array(hd["confusion"]) for hd in heads.values() if "confusion" in hd]
        if not mats:
            continue
        total = sum(mats)
        for true_level, counts in zip(("none", "l1", "l2"), total, strict=True):
            confusion.append(
                {
                    "head": name,
                    "horizon_min": h,
                    "true_level": true_level,
                    "pred_none": int(counts[0]),
                    "pred_l1": int(counts[1]),
                    "pred_l2": int(counts[2]),
                }
            )
    summary = {
        "folds": pool.folds,
        "resamples": b.verdict.resamples,
        "notes": [
            "pooled over the test patients (one per fold); paired patient bootstrap, the same "
            "draws for every family and pair",
            "extended families (et, mlp, nys) are untuned and get no verdict",
            f"{len(b.cells)} pre-registered cells; under the null ~5 % of cells pass the "
            "interval alone, so a few spurious winner/loser cells are expected",
        ],
        "levels": pool.levels,
        "rows": rows,
        "cells": cells,
        "hypotheses": hypotheses,
        "confusion": confusion,
        "per_fold": per_fold_rows(pool),  # added last (v1.1/findings-cards): additive only
        "l2_curves": l2_curve_rows(pool, b.cells),  # additive (v1.1/findings-cards)
    }
    if (block := wording.dataset_block(cfg)) is not None:
        summary = {"dataset": block, **summary}  # simulated runs only: BrisT1D keeps its bytes
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "battery_summary.json", summary)
    pd.DataFrame(rows).to_csv(root / "battery_summary.csv", index=False)
    verdicts = pd.DataFrame(cells)
    verdicts.to_csv(root / "verdicts.csv", index=False)
    pd.DataFrame(
        confusion,
        columns=["head", "horizon_min", "true_level", "pred_none", "pred_l1", "pred_l2"],
    ).to_csv(root / "confusion.csv", index=False)
    plot_battery_verdicts(
        verdicts, root / "battery_verdicts.png", dataset_label=wording.simulated_banner(cfg)
    )
    log.info("battery summary: %s", root / "battery_summary.json")
    return summary


_summarize = summarize  # run_battery's ``summarize`` flag shadows the function name there
