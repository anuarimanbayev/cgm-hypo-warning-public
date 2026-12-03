"""``cgm cv``: leave-one-patient-out folds through the fixed-split code path.

Each fold is an ordinary run folder, ``artifacts/<run>/lopo/fold_<pid>/`` (rotated arm:
``lopo_rotated/``), trained and evaluated by ``pipeline.train`` / ``pipeline.evaluate``
from a fold config whose snapshot names the fold. :func:`run_cv` checks every fold with
``splits.assert_lopo_fold`` before fitting it, then writes the aggregate summary.
See docs/plans/v1.1-lopo-cv.md; specified by tests/test_lopo.py.

Summary (``summary.json`` plus CSVs, aggregates only), clinical first:

    per_fold     the test patient's classifier alarm and PR-AUC / Brier / prevalence
    aggregate    mean, median, min-max of the patient values (all, per sensor pool)
    pooled       alarm counts summed over folds, ratios from the sums
    bootstrap    the test patients resampled (n = 9: wide intervals)
    thresholds   the threshold rule per fold, calibration vs test false alarms/day
    regressors   per fold Clarke A+B (all, ref < low), RMSE, regressor alarm, false lows
    default_k    the pre-registered rule on pooled regressor numbers (when run)
    hypo_levels  l0 / l1 / l2 event counts per patient and per fold (no model)
    ablation     per-fold deltas against ``--baseline`` runs and, with the other
                 horizon's ablation summary (``--ablation-pair``), the verdict
    lopo_per_patient.png   one dot per fold, fixed-split p05 / p11 markers
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cgm import pipeline
from cgm.config import Config
from cgm.data import schema
from cgm.data.provenance import RECORD_NAME, check_run_dataset
from cgm.data.splits import (
    HOLDOUT,
    PURGE,
    TRAIN,
    Splits,
    assert_lopo_fold,
    assign_lopo_fold,
    lopo_folds,
    split_by_patient_and_time,
)
from cgm.eval import lopo, wording
from cgm.eval.plots import plot_lopo_per_patient
from cgm.forecast import CALIB, UNSEEN

log = logging.getLogger(__name__)

ARM_FOLDER = {"later_period": "lopo", "rotated": "lopo_rotated"}
PLOT_NAME = "lopo_per_patient.png"  # aggregate dots; the one LOPO figure safe to commit
LEVEL2_MGDL = 54  # ADA level 2 / ICD-10-CM E16.A2; description only, no label or model


def lopo_root(cfg: Config) -> Path:
    """``artifacts/<run>/lopo`` or ``.../lopo_rotated`` for the configured arm."""
    return cfg.run.artifacts_dir / cfg.run.name / ARM_FOLDER[cfg.split.lopo_calibration]


def fold_config(cfg: Config, patient: str) -> Config:
    """``cfg`` for the fold that tests ``patient``; the fold is stored in the snapshot."""
    raw = cfg.model_dump(mode="json")
    raw["split"].update(lopo_test_patient=patient, val_patients=None, test_patients=None)
    raw["run"]["name"] = f"{cfg.run.name}/{ARM_FOLDER[cfg.split.lopo_calibration]}/fold_{patient}"
    return Config.model_validate(raw)


def fold_manifest(splits: Splits) -> dict[str, dict[str, int]]:
    """Per patient: observed-reading rows in fit, purge, val, test and (rotated arm only)
    the training patients' later period, for one fold."""
    lab = splits.labelled
    purge = lab[(lab[schema.SPLIT] == TRAIN) & (lab[schema.PERIOD] == PURGE)]
    frames = {
        "fit": splits.fit,
        "purge": purge,
        "val": splits.val,
        "test": splits.test_unseen,
        "later": splits.test_later,
    }
    out: dict[str, dict[str, int]] = {}
    for patient in lopo_folds(lab[schema.PATIENT_ID].unique().tolist()):
        out[patient] = {}
        for name, frame in frames.items():
            mine = frame[frame[schema.PATIENT_ID] == patient]
            out[patient][name] = int(mine[schema.GLUCOSE].notna().sum())
    return out


# ------------------------------------------------------------------------- folds


def _calibration_patients(splits: Splits) -> list[str]:
    return sorted(splits.val[schema.PATIENT_ID].unique().tolist())


# pipeline.train writes train_report.json last, after every model is saved; _run_fold
# deletes it before each train, so its presence means the last train completed
TRAINED_MARKER = "train_report.json"


def _same_config(run_dir: Path, cfg: Config) -> bool:
    """A completed train (marker present) whose saved config equals ``cfg``.

    The ``battery:`` block is left out of the comparison: ``pipeline.train`` and
    ``pipeline.evaluate`` never read it (the battery keys its own heads), so adding or
    editing it must not refit a fold."""
    snapshot = run_dir / "config.yaml"
    if not (snapshot.exists() and (run_dir / TRAINED_MARKER).exists()):
        return False
    saved = Config.model_validate(yaml.safe_load(snapshot.read_text()))
    return saved.model_copy(update={"battery": None}) == cfg.model_copy(update={"battery": None})


def _run_fold(
    cfg: Config, stitched: pd.DataFrame, patient: str, retrain: bool, evaluate_only: bool
) -> dict[str, Any]:
    """Guard, then train (unless cached) and evaluate one fold; returns its fold.json."""
    fc = fold_config(cfg, patient)
    splits = split_by_patient_and_time(stitched, fc.split, fc.run.seed)
    assert_lopo_fold(splits, fc.split)  # before anything is fitted
    run_dir = fc.run.run_dir
    record: dict[str, Any] = {
        "patient": patient,
        "arm": fc.split.lopo_calibration,
        "calibration_patients": _calibration_patients(splits),
        "manifest": fold_manifest(splits),
        "trained": False,
        "train_seconds": None,
    }
    if evaluate_only:
        if not (run_dir / TRAINED_MARKER).exists():
            raise FileNotFoundError(f"{run_dir}: no completed train to evaluate")
    elif retrain or not _same_config(run_dir, fc):
        (run_dir / TRAINED_MARKER).unlink(missing_ok=True)  # an interrupted train leaves none
        t0 = time.perf_counter()
        pipeline.train(fc)
        record |= {"trained": True, "train_seconds": round(time.perf_counter() - t0, 1)}
    t0 = time.perf_counter()
    pipeline.evaluate(fc)
    record["evaluate_seconds"] = round(time.perf_counter() - t0, 1)
    (run_dir / "fold.json").write_text(json.dumps(record, indent=2))
    log.info(
        "fold %s (%s): train %ss, evaluate %ss",
        patient,
        record["arm"],
        record["train_seconds"],
        record["evaluate_seconds"],
    )
    return record


def _worker(
    raw: dict[str, Any], patient: str, retrain: bool, evaluate_only: bool, threads: int
) -> dict:
    """Process-pool entry point: rebuild the config and data in the worker, with every
    OpenMP / BLAS pool in it (sklearn's HGB, numpy) capped at ``threads``. LightGBM takes
    its own count from ``lightgbm.num_threads``."""
    from threadpoolctl import threadpool_limits

    cfg = Config.model_validate(raw)
    with threadpool_limits(limits=threads):
        stitched = pipeline.load_stitched(cfg)
        return _run_fold(cfg, stitched, patient, retrain, evaluate_only)


def worker_threads(cfg: Config, jobs: int) -> int:
    """Threads per fold. ``lightgbm.num_threads`` when set: it is fixed in config because
    LightGBM is only reproducible at a fixed count. ``jobs > 1`` with
    ``jobs x num_threads > cpu_count`` is refused, since oversubscribed folds ran ~15x
    slower. ``jobs = 1`` always runs: a laptop with fewer CPUs than ``num_threads`` gets a
    warning (same trees, only slower). Without the block: ``cpu_count // jobs``, as before."""
    cpus = os.cpu_count() or 1
    if cfg.lightgbm is None:
        return max(1, cpus // jobs)
    threads = cfg.lightgbm.num_threads
    if jobs > 1 and jobs * threads > cpus:
        raise ValueError(
            f"--jobs {jobs} x lightgbm.num_threads {threads} = {jobs * threads} threads > "
            f"{cpus} CPUs; lower --jobs (num_threads is fixed for reproducibility)"
        )
    if threads > cpus:
        log.warning(
            "lightgbm.num_threads %d > %d CPUs: running anyway (same results, slower)",
            threads,
            cpus,
        )
    return threads


def run_cv(
    cfg: Config,
    folds: list[str] | None = None,
    jobs: int = 1,
    retrain: bool = False,
    evaluate_only: bool = False,
    summarize_only: bool = False,
    baseline: list[Path] | Path | None = None,
    summarize: bool = True,
    ablation_pair: Path | None = None,
) -> Path:
    """Guard, train and evaluate every fold (or ``folds``), then summarize; returns the root.

    ``jobs > 1`` runs folds in worker processes, each with OpenMP / BLAS threads capped at
    :func:`worker_threads` (``lightgbm.num_threads``; refused if the folds would need more
    threads than CPUs). A fold whose saved config equals its resolved config is not
    refitted unless ``retrain``; ``evaluate_only`` never fits."""
    if cfg.split.lopo_test_patient is not None:
        raise ValueError("cgm cv takes the base config; folds set split.lopo_test_patient")
    root = lopo_root(cfg)
    if not summarize_only:
        threads = str(worker_threads(cfg, jobs))  # before any data is read or fold spawned
        stitched = pipeline.load_stitched(cfg)
        every = lopo_folds(stitched[schema.PATIENT_ID].unique().tolist())
        unknown = sorted(set(folds or []) - set(every))
        if unknown:
            raise ValueError(f"unknown fold patient(s): {unknown}")
        chosen = [p for p in every if not folds or p in folds]
        root.mkdir(parents=True, exist_ok=True)
        if jobs > 1:
            saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
            os.environ.update(OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
            try:
                raw = cfg.model_dump(mode="json")
                with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
                    futures = [
                        pool.submit(_worker, raw, p, retrain, evaluate_only, int(threads))
                        for p in chosen
                    ]
                    for f in futures:
                        f.result()
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        else:
            for p in chosen:
                _run_fold(cfg, stitched, p, retrain, evaluate_only)
    if summarize or summarize_only:
        baselines = [baseline] if isinstance(baseline, Path) else list(baseline or [])
        _summarize(cfg, root, baselines, ablation_pair)
    return root


# ---------------------------------------------------------------------- reading


def _read_folds(root: Path) -> list[dict[str, Any]]:
    """Every evaluated fold under ``root``, in fold order."""
    out = []
    for run_dir in sorted(root.glob("fold_*")):
        if not (run_dir / "metrics.json").exists():
            continue
        out.append(
            {
                "patient": run_dir.name.removeprefix("fold_"),
                "dir": run_dir,
                "cfg": Config.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text())),
                "metrics": json.loads((run_dir / "metrics.json").read_text()),
                "train": json.loads((run_dir / "train_report.json").read_text()),
                "fold": (
                    json.loads((run_dir / "fold.json").read_text())
                    if (run_dir / "fold.json").exists()
                    else {}
                ),
            }
        )
    return out


def _unseen(rows: list[dict[str, Any]]) -> dict[str, Any]:
    (row,) = [r for r in rows if r["eval_set"] == UNSEEN]
    return row


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def _classifier_row(f: dict[str, Any]) -> dict[str, Any]:
    m = f["metrics"]
    clf = m["clinical"]["alarm"]["classifier"]
    alarm, scored = _unseen(clf["per_patient"]), _unseen(m["per_patient"])
    thr = clf["threshold"]
    calib = m["imbalance"].get(CALIB, {}).get("calibrated", {})
    return {
        "patient": f["patient"],
        "sampling_min": alarm["sampling_min"],
        "calibration_patients": thr.get("selected_on", []),
        "threshold": thr["value"],
        "threshold_source": thr["source"],
        "events_known": alarm["events_known"],
        "detected": alarm["detected"],
        "sensitivity": alarm["sensitivity"],
        "lead_median_min": alarm["lead_median_min"],
        "share_events_lead_ge_15": alarm.get("share_events_lead_ge_15"),
        "true_alarms": alarm["true_alarms"],
        "false_alarms": alarm["false_alarms"],
        "monitored_days": alarm["monitored_days"],
        "false_alarms_per_day": alarm["false_alarms_per_day"],
        "ppv": alarm["ppv"],
        "pr_auc": scored["pr_auc"],
        "brier": scored["brier"],
        "prevalence": scored["prevalence"],
        "n_positive": scored["n_positive"],
        "rows_labelled": scored["rows_labelled"],
        "calibration_rows_pr_auc": calib.get("pr_auc"),
        "calibration_rows_brier": calib.get("brier"),
    }


def _threshold_row(f: dict[str, Any], row: dict[str, Any], budget: float) -> dict[str, Any]:
    thr = f["metrics"]["clinical"]["alarm"]["classifier"]["threshold"]
    calib = thr.get("calib", {})
    calib_fa = calib.get("false_alarms_per_day")
    test_fa = row["false_alarms_per_day"]
    return {
        "patient": f["patient"],
        "sampling_min": row["sampling_min"],
        "calibration_patients": row["calibration_patients"],
        "threshold": thr["value"],
        "source": thr["source"],
        "calib_events": calib.get("events_known"),
        "calib_days": calib.get("monitored_days"),
        "calib_false_alarms_per_day": calib_fa,
        "test_false_alarms_per_day": test_fa,
        "r": _ratio(test_fa, calib_fa) if calib_fa is not None else float("nan"),
        "test_sensitivity": row["sensitivity"],
        "over_budget": bool(test_fa > budget),
    }


def _regressor_rows(f: dict[str, Any]) -> list[dict[str, Any]]:
    """Per (model, horizon): the test patient's Clarke, RMSE, alarm and false-low numbers."""
    clin = f["metrics"]["clinical"]
    clarke = clin.get("forecast_clarke", {}).get("horizons", {})
    alarms = clin["alarm"].get("regressors", {})
    false_low = clin["alarm"].get("false_low", {})
    resolved = f["train"].get("forecast", {}).get("horizons", {})
    out = []
    for h, by_model in clarke.items():
        for model, block in by_model.items():
            c = _unseen(block["per_patient"])
            low = c["clarke_below_low"]
            a = _unseen(alarms[h][model]["per_patient"]) if model in alarms.get(h, {}) else {}
            fl = (
                _unseen(false_low[h][model]["per_patient"]) if model in false_low.get(h, {}) else {}
            )
            counts = c["clarke"]["counts"]
            out.append(
                {
                    "patient": f["patient"],
                    "sampling_min": c["sampling_min"],
                    "model": model,
                    "horizon_min": int(h),
                    "low_weight": resolved.get(h, {})
                    .get("models", {})
                    .get(model, {})
                    .get("low_weight"),
                    "n": c["n"],
                    "n_ab": counts["A"] + counts["B"],
                    "ab_all": c["clarke"]["percent_AB"],
                    "n_ref_below_low": c["n_ref_below_low"],
                    "n_ab_below_low": (low["counts"]["A"] + low["counts"]["B"]) if low else 0,
                    "ab_low": low["percent_AB"] if low else float("nan"),
                    "rmse": c["rmse"],
                    "alarm_events_known": a.get("events_known"),
                    "alarm_detected": a.get("detected"),
                    "alarm_sensitivity": a.get("sensitivity"),
                    "alarm_false_alarms_per_day": a.get("false_alarms_per_day"),
                    "n_pred_below_low": fl.get("n_pred_below_low"),
                    "n_false_low": fl.get("n_false_low"),
                    "false_low_days": fl.get("monitored_days"),
                    "false_low_per_day": fl.get("false_low_per_day"),
                    "false_low_share": fl.get("false_low_share"),
                }
            )
    return out


def _fixed_split(cfg: Config, n_patients: int) -> dict[str, Any] | None:
    """The fixed-split run in ``artifacts/<run>/`` when it is the same model and horizon:
    its unseen-patient rows (p05, p11) and its threshold ratio r (pooled unseen / p06)."""
    path = cfg.run.run_dir / "metrics.json"
    if not path.exists():
        return None
    snap = cfg.run.run_dir / "config.yaml"
    if snap.exists():
        saved = Config.model_validate(yaml.safe_load(snap.read_text()))
        check_run_dataset(cfg.dataset, saved.dataset, f"fixed-split run {cfg.run.run_dir}")
    m = json.loads(path.read_text())
    if m.get("model") != cfg.model.name or m.get("horizon_min") != cfg.model.horizon_min:
        return None
    clf = m["clinical"]["alarm"]["classifier"]
    rows = []
    for alarm in clf["per_patient"]:
        if alarm["eval_set"] != UNSEEN:
            continue
        (scored,) = [
            r
            for r in m["per_patient"]
            if r["eval_set"] == UNSEEN and r["patient"] == alarm["patient"]
        ]
        rows.append(
            {
                "patient": alarm["patient"],
                "sampling_min": alarm["sampling_min"],
                "sensitivity": alarm["sensitivity"],
                "lead_median_min": alarm["lead_median_min"],
                "false_alarms_per_day": alarm["false_alarms_per_day"],
                "ppv": alarm["ppv"],
                "pr_auc": scored["pr_auc"],
                "brier": scored["brier"],
                "prevalence": scored["prevalence"],
            }
        )
    unseen_fa = clf["pooled"].get(UNSEEN, {}).get("false_alarms_per_day")
    calib = clf["calibration_val"][0] if clf["calibration_val"] else {}
    calib_fa = calib.get("false_alarms_per_day")
    return {
        "per_patient": rows,
        "threshold": clf["threshold"]["value"],
        "calibration_patients": clf["threshold"].get("selected_on", []),
        "unseen_false_alarms_per_day": unseen_fa,
        "calib_false_alarms_per_day": calib_fa,
        "r": _ratio(unseen_fa, calib_fa) if unseen_fa is not None and calib_fa else None,
        "note": wording.fixed_split_note(cfg, n_patients),
    }


# ----------------------------------------------------------------- aggregation

_PATIENT_METRICS = [
    "sensitivity",
    "lead_median_min",
    "false_alarms_per_day",
    "ppv",
    "pr_auc",
    "brier",
    "prevalence",
]


def _pools(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"all": frame}
    for sampling, part in frame.groupby("sampling_min", sort=True):
        out[f"sensor_{int(sampling)}min"] = part
    return out


def _alarm_pooled(part: pd.DataFrame) -> dict[str, Any]:
    s = part[["events_known", "detected", "true_alarms", "false_alarms", "monitored_days"]].sum()
    return {
        "patients": int(len(part)),
        **{k: float(v) for k, v in s.items()},
        "sensitivity": _ratio(s["detected"], s["events_known"]),
        "false_alarms_per_day": _ratio(s["false_alarms"], s["monitored_days"]),
        "ppv": _ratio(s["true_alarms"], s["true_alarms"] + s["false_alarms"]),
    }


def _regressor_pooled(reg: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Per model and horizon, pooled over folds: Clarke from summed zone counts, alarm
    sensitivity from summed events, false lows from summed counts and days."""
    out: dict[str, dict[str, Any]] = {}
    for (model, h), part in reg.groupby(["model", "horizon_min"], sort=True):
        s = part.fillna({"alarm_detected": 0, "alarm_events_known": 0}).sum(numeric_only=True)
        out.setdefault(model, {})[int(h)] = {
            "ab_all": 100 * _ratio(s["n_ab"], s["n"]),
            "ab_low": 100 * _ratio(s["n_ab_below_low"], s["n_ref_below_low"]),
            "n_ref_below_low": int(s["n_ref_below_low"]),
            "alarm_sensitivity": _ratio(s["alarm_detected"], s["alarm_events_known"]),
            "false_low_per_day": _ratio(s["n_false_low"], s["false_low_days"]),
            "false_low_share": _ratio(s["n_false_low"], s["n_pred_below_low"]),
            "rmse_mean_of_patients": float(part["rmse"].mean()),
        }
    return out


def _default_k_block(cfg: Config, reg: pd.DataFrame, pooled: dict) -> dict[str, Any]:
    """The pre-registered rule for hgb (decides) and gbt (read), with per-fold K = auto and
    per-fold eligibility (description only; the decision uses pooled counts)."""
    rule = cfg.cv.default_k
    out: dict[str, Any] = {}
    for family, candidates in (("hgb", rule.candidates), ("gbt", rule.gbt_candidates)):
        if not any(m in pooled for m in candidates.values()):
            out[family] = {"source": "not_run"}
            continue
        numbers = {}
        for label, model in candidates.items():
            if model not in pooled:
                continue
            p = pooled[model]
            numbers[label] = {
                "false_low_per_day": {h: v["false_low_per_day"] for h, v in p.items()},
                "false_low_share": {h: v["false_low_share"] for h, v in p.items()},
                "sensitivity": {h: v["alarm_sensitivity"] for h, v in p.items()},
            }
        per_fold = []
        for patient, part in reg.groupby("patient", sort=True):
            row: dict[str, Any] = {
                "patient": patient,
                "sampling_min": int(part["sampling_min"].iloc[0]),
            }
            for label, model in candidates.items():
                mine = part[part["model"] == model]
                if mine.empty:
                    continue
                by_h = {int(r["horizon_min"]): r for _, r in mine.iterrows()}
                row[f"eligible_k{label}"] = all(
                    h in by_h
                    and by_h[h]["false_low_per_day"] <= rule.max_false_low_per_day
                    and by_h[h]["false_low_share"] <= rule.max_false_low_share
                    for h in rule.cap_horizons_min
                )
                if label == "auto":
                    row["k_auto"] = {h: r["low_weight"] for h, r in by_h.items()}
            per_fold.append(row)
        out[family] = {
            **lopo.default_k(numbers, rule, candidates),
            "pooled": numbers,
            "per_fold": per_fold,
        }
    return out


def _hypo_levels(cfg: Config, stitched: pd.DataFrame, folds: list[dict]) -> dict[str, Any]:
    """l0 / l1 / l2 events per patient (whole timeline, later period) and per fold (test
    patient, calibration set); l2 share of label-positive rows per patient."""
    rules = cfg.eval.alarm
    sep, hypo = rules.event_separation_min, cfg.labels.hypo_threshold_mgdl
    any_patient = lopo_folds(stitched[schema.PATIENT_ID].unique().tolist())[0]
    period = assign_lopo_fold(stitched, any_patient, cfg.split)[schema.PERIOD]  # time rule
    per_patient: dict[str, dict[str, Any]] = {}
    for patient, grid in stitched.groupby(schema.PATIENT_ID, sort=True):
        later = grid[period.loc[grid.index] == HOLDOUT]
        per_patient[patient] = {
            "sampling_min": int(grid[schema.SAMPLING_MIN].iloc[0]),
            "whole": lopo.hypo_level_counts(grid, hypo, LEVEL2_MGDL, sep),
            "later_period": lopo.hypo_level_counts(later, hypo, LEVEL2_MGDL, sep),
            "l2_share_of_positive_rows": lopo.l2_share_of_positive_rows(
                grid, cfg.labels, LEVEL2_MGDL, cfg.data.sampling_minutes
            ),
        }
    per_fold = []
    for f in folds:
        calib = f["fold"].get("calibration_patients") or []
        part = "later_period" if f["cfg"].split.lopo_calibration == "later_period" else "whole"
        sums: dict[str, int] = {}
        for p in calib:
            for k, v in per_patient[p][part].items():
                sums[k] = sums.get(k, 0) + v
        per_fold.append(
            {
                "patient": f["patient"],
                "test_patient": per_patient[f["patient"]]["whole"],
                "calibration_set": sums,
                "calibration_l2_below_min_events": sums.get("l2_known", 0)
                < rules.threshold_rule.min_calib_events,
            }
        )
    return {"level2_mgdl": LEVEL2_MGDL, "per_patient": per_patient, "per_fold": per_fold}


def _ablation_deltas(
    cfg: Config, folds: list[dict], baselines: list[Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(verdict deltas, descriptive deltas), arm - baseline per fold at this run's horizon.

    The classifier baseline is the first ``--baseline`` root with the same model and
    horizon; each regressor's baseline is the first root that fitted it."""
    h = cfg.model.horizon_min
    base_folds = {root: {f["patient"]: f for f in _read_folds(root)} for root in baselines}
    rows, extra = [], []
    for f in folds:
        p = f["patient"]
        mine = _classifier_row(f)
        clf_base = next(
            (
                fb[p]
                for fb in base_folds.values()
                if p in fb
                and fb[p]["cfg"].model.name == cfg.model.name
                and fb[p]["cfg"].model.horizon_min == h
            ),
            None,
        )
        key = {"patient": p, "sampling_min": mine["sampling_min"], "horizon_min": h}
        if clf_base is not None:
            base = _classifier_row(clf_base)
            for metric in ("pr_auc", "sensitivity"):
                rows.append({**key, "metric": metric, "delta": mine[metric] - base[metric]})
            for metric in ("brier", "false_alarms_per_day", "threshold"):
                extra.append({**key, "metric": metric, "delta": mine[metric] - base[metric]})
        for r in _regressor_rows(f):
            if r["model"] == "persistence" or r["horizon_min"] != h:
                continue
            for fb in base_folds.values():
                if p not in fb:
                    continue
                match = [
                    b
                    for b in _regressor_rows(fb[p])
                    if b["model"] == r["model"] and b["horizon_min"] == h
                ]
                if match:
                    rows.append(
                        {
                            **key,
                            "metric": f"ab_low/{r['model']}",
                            "delta": r["ab_low"] - match[0]["ab_low"],
                        }
                    )
                    break
    return pd.DataFrame(rows), pd.DataFrame(extra)


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def _cohort_size(cfg: Config, n_folds: int) -> int:
    """Patients in the cohort (the training counts in the notes): the data's dataset.json
    record, else the stitched parquet's patient column, else the fold count (a full run tests
    every patient, so all three agree)."""
    path = cfg.data.stitched_path
    rec = path.parent / RECORD_NAME
    if rec.exists():
        return len(json.loads(rec.read_text()).get("patients") or []) or n_folds
    if path.exists():
        return int(pd.read_parquet(path, columns=[schema.PATIENT_ID])[schema.PATIENT_ID].nunique())
    return n_folds


def summarize(
    cfg: Config,
    root: Path,
    baselines: list[Path] | None = None,
    ablation_pair: Path | None = None,
) -> dict[str, Any]:
    """Aggregate the fold metrics under ``root`` and write summary.json and the CSVs."""
    folds = _read_folds(root)
    if not folds:
        raise RuntimeError(f"no evaluated folds under {root}")
    boot = cfg.cv.bootstrap
    budget = cfg.eval.alarm.threshold_rule.max_false_alarms_per_day
    per_fold = pd.DataFrame([_classifier_row(f) for f in folds])
    thresholds = [
        _threshold_row(f, row, budget)
        for f, row in zip(folds, per_fold.to_dict(orient="records"), strict=True)
    ]
    n_cohort = _cohort_size(cfg, len(folds))
    fixed = _fixed_split(cfg, n_cohort)
    verdict = lopo.threshold_verdict(
        thresholds,
        fixed["r"] if fixed else None,
        cfg.cv.threshold_verdict,
        calibration=cfg.dataset.fixed_val_patients,
    )
    verdict["arm"] = cfg.split.lopo_calibration
    verdict["decides"] = cfg.split.lopo_calibration == cfg.cv.threshold_verdict.arm

    summary: dict[str, Any] = {}
    if (block := wording.dataset_block(cfg)) is not None:
        summary["dataset"] = block  # simulated runs only: BrisT1D summaries keep their bytes
    summary |= {
        "run": cfg.run.name,
        "arm": cfg.split.lopo_calibration,
        "model": cfg.model.name,
        "horizon_min": cfg.model.horizon_min,
        "folds": [f["patient"] for f in folds],
        "notes": wording.lopo_notes(cfg, len(folds), n_cohort),
        "per_fold": per_fold.to_dict(orient="records"),
        "fixed_split": fixed,
        "aggregate": {
            pool: {m: lopo.spread(part[m]) for m in _PATIENT_METRICS}
            for pool, part in _pools(per_fold).items()
        },
        "pooled": {pool: _alarm_pooled(part) for pool, part in _pools(per_fold).items()},
        "bootstrap": {
            "unit": "patient",
            "resamples": boot.resamples,
            "ci_level": boot.ci_level,
            "sensitivity": lopo.bootstrap_ratio(
                per_fold["detected"],
                per_fold["events_known"],
                boot.resamples,
                boot.ci_level,
                cfg.run.seed,
            ),
            "false_alarms_per_day": lopo.bootstrap_ratio(
                per_fold["false_alarms"],
                per_fold["monitored_days"],
                boot.resamples,
                boot.ci_level,
                cfg.run.seed,
            ),
            "ppv": lopo.bootstrap_ratio(
                per_fold["true_alarms"],
                per_fold["true_alarms"] + per_fold["false_alarms"],
                boot.resamples,
                boot.ci_level,
                cfg.run.seed,
            ),
            "pr_auc": lopo.bootstrap_mean(
                per_fold["pr_auc"], boot.resamples, boot.ci_level, cfg.run.seed
            ),
            "brier": lopo.bootstrap_mean(
                per_fold["brier"], boot.resamples, boot.ci_level, cfg.run.seed
            ),
        },
        "thresholds": thresholds,
        "threshold_summary": lopo.spread([t["threshold"] for t in thresholds]),
        "threshold_verdict": verdict,
    }

    reg = pd.DataFrame([r for f in folds for r in _regressor_rows(f)])
    if len(reg) and (reg["model"] != "persistence").any():
        pooled = _regressor_pooled(reg)
        summary["regressors"] = {
            "per_fold": reg.to_dict(orient="records"),
            "pooled": pooled,
        }
        for model, by_h in pooled.items():
            for h, block in by_h.items():
                part = reg[(reg["model"] == model) & (reg["horizon_min"] == h)]
                n_low = part["n_ref_below_low"].to_numpy(float)
                block["ab_low_bootstrap"] = lopo.bootstrap_ratio(
                    part["n_ab_below_low"].to_numpy(float) * 100,
                    n_low,
                    boot.resamples,
                    boot.ci_level,
                    cfg.run.seed,
                )
        summary["default_k"] = _default_k_block(cfg, reg, pooled)

    if cfg.split.lopo_calibration == "rotated":
        sibling = root.parent / ARM_FOLDER["later_period"] / "summary.json"
        if sibling.exists():
            later = {t["patient"]: t for t in json.loads(sibling.read_text())["thresholds"]}
            both = []
            for t in thresholds:
                lp = later.get(t["patient"])
                if lp is None:
                    continue
                both.append(
                    {
                        "patient": t["patient"],
                        "sampling_min": t["sampling_min"],
                        "later_threshold": lp["threshold"],
                        "later_test_false_alarms_per_day": lp["test_false_alarms_per_day"],
                        "rotated_calibration_patient": t["calibration_patients"],
                        "rotated_threshold": t["threshold"],
                        "rotated_test_false_alarms_per_day": t["test_false_alarms_per_day"],
                        "threshold_diff": lp["threshold"] - t["threshold"],
                        "test_fa_diff": lp["test_false_alarms_per_day"]
                        - t["test_false_alarms_per_day"],
                    }
                )
            summary["both_arms"] = {
                "per_fold": both,
                "seen_patient_optimism": {
                    "threshold_diff": lopo.spread([b["threshold_diff"] for b in both]),
                    "test_fa_diff": lopo.spread([b["test_fa_diff"] for b in both]),
                },
            }
            pd.DataFrame(both).to_csv(root / "thresholds_both_arms.csv", index=False)

    stitched = pipeline.load_stitched(cfg)
    summary["hypo_levels"] = _hypo_levels(cfg, stitched, folds)

    if baselines:
        deltas, extra = _ablation_deltas(cfg, folds, baselines)
        ablation: dict[str, Any] = {
            "baselines": [str(b) for b in baselines],
            "deltas": deltas.to_dict(orient="records"),
            "descriptive": extra.to_dict(orient="records"),
            "by_sensor_pool": (
                pd.concat([deltas, extra])
                .groupby(["sampling_min", "horizon_min", "metric"])["delta"]
                .mean()
                .reset_index()
                .to_dict(orient="records")
                if len(deltas) or len(extra)
                else []
            ),
        }
        combined = deltas
        if ablation_pair is not None:
            other = json.loads((ablation_pair / "summary.json").read_text())
            combined = pd.concat([deltas, pd.DataFrame(other["ablation"]["deltas"])])
        horizons = set(combined["horizon_min"]) if len(combined) else set()
        if set(cfg.cv.default_k.cap_horizons_min) <= horizons:
            ablation["verdict"] = lopo.ablation_verdict(combined, cfg.cv.ablation)
        else:
            ablation["verdict"] = {
                "verdict": "pending_other_horizon",
                "horizons": sorted(int(h) for h in horizons),
            }
        summary["ablation"] = ablation
        pd.concat([deltas, extra]).to_csv(root / "ablation.csv", index=False)

    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable))
    plot_lopo_per_patient(json.loads((root / "summary.json").read_text()), root / PLOT_NAME)
    per_fold.to_csv(root / "per_fold.csv", index=False)
    pd.DataFrame(thresholds).to_csv(root / "thresholds.csv", index=False)
    pd.DataFrame(
        [
            {"pool": pool, "metric": m, **s}
            for pool, by_m in summary["aggregate"].items()
            for m, s in by_m.items()
        ]
    ).to_csv(root / "aggregate.csv", index=False)
    if "regressors" in summary:
        reg.to_csv(root / "regressors.csv", index=False)
        dk = summary["default_k"]
        pd.DataFrame(
            [
                {"family": fam, "k": label, "horizon_min": h, "metric": metric, "value": v}
                for fam, block in dk.items()
                for label, nums in block.get("pooled", {}).items()
                for metric, by_h in nums.items()
                for h, v in by_h.items()
            ]
        ).to_csv(root / "default_k.csv", index=False)
    pd.DataFrame(
        [
            {"patient": p, "part": part, **counts}
            for p, block in summary["hypo_levels"]["per_patient"].items()
            for part, counts in block.items()
            if part in ("whole", "later_period")
        ]
    ).to_csv(root / "hypo_levels.csv", index=False)
    log.info("LOPO summary: %s", root / "summary.json")
    return summary


_summarize = summarize  # run_cv's ``summarize`` flag shadows the function name there

__all__ = ["lopo_root", "fold_config", "fold_manifest", "run_cv", "summarize"]
