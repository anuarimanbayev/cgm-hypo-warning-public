"""Write artifacts/<run>/metrics.json and plots. Clinical metrics come first in the file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from cgm.eval import wording


def write_metrics(run_dir: Path, metrics: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2, sort_keys=False))
    return out


def holdout_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Per-patient rows then pooled rows, from the ``per_patient`` / ``pooled`` blocks."""
    rows = []
    for r in metrics.get("per_patient", []):
        rows.append(
            {
                "patient": r["patient"],
                "eval set": r["eval_set"],
                "sensor": f"{r['sampling_min']} min",
                "rows": r["rows_labelled"],
                "prevalence": r["prevalence"],
                "PR-AUC": r["pr_auc"],
                "PR-AUC raw": r["pr_auc_raw"],
                "Brier": r["brier"],
                "Brier base": r["brier_baseline"],
            }
        )
    for name, r in metrics.get("pooled", {}).items():
        rows.append(
            {
                "patient": "pooled",
                "eval set": name,
                "sensor": "",
                "rows": r["rows_labelled"],
                "prevalence": r["prevalence"],
                "PR-AUC": r["pr_auc"],
                "PR-AUC raw": r["pr_auc_raw"],
                "Brier": r["brier"],
                "Brier base": r["brier_baseline"],
            }
        )
    return pd.DataFrame(rows)


def format_table(table: pd.DataFrame) -> str:
    fmt = table.copy()
    for col in ("prevalence", "PR-AUC", "PR-AUC raw"):
        fmt[col] = fmt[col].map(lambda v: f"{v:.3f}")
    for col in ("Brier", "Brier base"):
        fmt[col] = fmt[col].map(lambda v: f"{v:.4f}")
    return fmt.to_string(index=False)


def clarke_table(forecast: dict[str, Any]) -> pd.DataFrame:
    """One row per (horizon, model, patient or pool) from the ``forecast_clarke`` block.

    Clarke zones first, then ref < low (missed lows = D) and ref >= low (false lows = C+E),
    each with n, then how often the model predicts low; RMSE last.
    """
    rows = []
    stopped_on_calib = set(forecast.get("early_stopping_on_calibration_val", []))
    for horizon, by_model in forecast.get("horizons", {}).items():
        for model, blocks in by_model.items():
            entries = [
                (r["patient"], r["eval_set"], r.get("sampling_min"), r)
                for r in blocks["per_patient"]
            ]
            entries += [("pooled", name, None, r) for name, r in blocks["pooled"].items()]
            for patient, eval_set, sampling, r in entries:
                low = r["clarke_below_low"]
                high = r.get("clarke_at_or_above_low")
                nan = float("nan")
                rows.append(
                    {
                        "horizon": f"{horizon} min",
                        "model": model,
                        "patient": patient,
                        "eval set": eval_set,
                        "sensor": f"{sampling} min" if sampling else "",
                        "n": r["n"],
                        **{z: r["clarke"]["percent"][z] for z in "ABCDE"},
                        "A+B": r["clarke"]["percent_AB"],
                        "n ref<low": r["n_ref_below_low"],
                        "A+B ref<low": low["percent_AB"] if low else nan,
                        "D ref<low": low["percent"]["D"] if low else nan,
                        "n ref>=low": r.get("n_ref_at_or_above_low", nan),
                        "A+B ref>=low": high["percent_AB"] if high else nan,
                        "C+E ref>=low": high["percent"]["C"] + high["percent"]["E"]
                        if high
                        else nan,
                        "pred<low %": r.get("pct_pred_below_low", nan),
                        "ref<low %": r.get("pct_ref_below_low", nan),
                        "min pred": r.get("min_pred", nan),
                        "RMSE": r["rmse"],
                        "note": "early-stopping set"
                        if eval_set == "calibration_val" and model in stopped_on_calib
                        else "",
                    }
                )
    return pd.DataFrame(rows)


def format_clarke_table(table: pd.DataFrame) -> str:
    fmt = table.copy()
    pct_cols = ("A", "B", "C", "D", "E", "A+B", "A+B ref<low", "D ref<low", "A+B ref>=low")
    for col in (*pct_cols, "C+E ref>=low", "pred<low %", "ref<low %", "min pred"):
        if col in fmt:
            fmt[col] = fmt[col].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}")
    fmt["RMSE"] = fmt["RMSE"].map(lambda v: f"{v:.1f}")
    return fmt.to_string(index=False)


def bootstrap_table(forecast: dict[str, Any]) -> pd.DataFrame:
    """A+B % for ref < low with its patient-day bootstrap interval per (horizon, pool,
    model), and for weighted variants the paired difference to their base."""
    rows = []
    for horizon, by_pool in forecast.get("bootstrap", {}).items():
        for pool, res in by_pool.items():
            for model, m in res["models"].items():
                paired = res["paired"].get(model)
                rows.append(
                    {
                        "horizon": f"{horizon} min",
                        "pool": pool,
                        "patient-days": res["n_blocks"],
                        "n ref<low": res["n_ref_below_low"],
                        "model": model,
                        "A+B ref<low": m["ab_below_low"],
                        "lo": m["ci"][0],
                        "hi": m["ci"][1],
                        "vs": paired["base"] if paired else "",
                        "diff": paired["diff"] if paired else float("nan"),
                        "diff lo": paired["ci"][0] if paired else float("nan"),
                        "diff hi": paired["ci"][1] if paired else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def _alarm_entries(blocks: dict[str, Any]) -> list[tuple[str, str, Any, dict[str, Any]]]:
    """(patient, eval set, sensor, summary): per patient, calibration patient, pools."""
    entries = [(r["patient"], r["eval_set"], r["sampling_min"], r) for r in blocks["per_patient"]]
    entries += [
        (r["patient"], r["eval_set"], r["sampling_min"], r) for r in blocks["calibration_val"]
    ]
    entries += [("pooled", name, None, r) for name, r in blocks["pooled"].items()]
    return entries


def _alarm_row(horizon: Any, model: str, entry: tuple, note: str = "") -> dict[str, Any]:
    patient, eval_set, sampling, r = entry
    return {
        "horizon": f"{horizon} min",
        "model": model,
        "patient": patient,
        "eval set": eval_set,
        "sensor": f"{sampling} min" if sampling else "",
        "events": r["events_known"],
        "censored": r["events_censored"],
        "detected": r["detected"],
        "sensitivity": r["sensitivity"],
        "lead med": r["lead_median_min"],
        "lead q25": r["lead_q25_min"],
        "lead q75": r["lead_q75_min"],
        "lead>=15": r["share_detected_lead_ge_15"],
        "lead>=30": r["share_detected_lead_ge_30"],
        "alarms/day": r["alarms_per_day"],
        "false/day": r["false_alarms_per_day"],
        "PPV": r["ppv"],
        "in-event": r["in_event_alarms"],
        "indeterminate": r["indeterminate_alarms"],
        "days": r["monitored_days"],
        "note": note,
    }


def alarm_table(alarm: dict[str, Any]) -> pd.DataFrame:
    """Classifier rows (at its resolved threshold), then each regressor used as an alarm
    (pred < low), per patient, calibration patient and pool, from ``clinical.alarm``."""
    rows = []
    clf = alarm["classifier"]
    model = f"{clf['model']} p>={clf['threshold']['value']:.2f}"
    for entry in _alarm_entries(clf):
        note = "threshold set here" if entry[1] == "calibration_val" else ""
        rows.append(_alarm_row(clf["horizon_min"], model, entry, note))
    stopped = set(alarm.get("regressors_early_stopped_on_calibration_val", []))
    for horizon, by_model in alarm.get("regressors", {}).items():
        for name, blocks in by_model.items():
            for entry in _alarm_entries(blocks):
                calib = entry[1] == "calibration_val"
                note = "early-stopping set" if calib and name in stopped else ""
                rows.append(_alarm_row(horizon, name, entry, note))
    return pd.DataFrame(rows)


def false_low_table(alarm: dict[str, Any]) -> pd.DataFrame:
    """Regressor predictions below low whose reference is at or above low (and at or above
    the near-miss band), per (horizon, model, patient or pool), on the Clarke rows."""
    rows = []
    for horizon, by_model in alarm.get("false_low", {}).items():
        for name, blocks in by_model.items():
            entries = [
                (r["patient"], r["eval_set"], r["sampling_min"], r) for r in blocks["per_patient"]
            ]
            entries += [("pooled", k, None, r) for k, r in blocks["pooled"].items()]
            for patient, eval_set, sampling, r in entries:
                rows.append(
                    {
                        "horizon": f"{horizon} min",
                        "model": name,
                        "patient": patient,
                        "eval set": eval_set,
                        "sensor": f"{sampling} min" if sampling else "",
                        "n": r["n"],
                        "pred<low": r["n_pred_below_low"],
                        "false low %": 100 * r["false_low_share"],
                        "ref>=near %": 100 * r["false_low_share_near_miss"],
                        "false low/day": r["false_low_per_day"],
                        "days": r["monitored_days"],
                    }
                )
    return pd.DataFrame(rows)


def format_alarm_table(table: pd.DataFrame) -> str:
    fmt = table.copy()
    for col in ("sensitivity", "lead>=15", "lead>=30", "PPV"):
        fmt[col] = fmt[col].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    for col in ("alarms/day", "false/day"):
        fmt[col] = fmt[col].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    for col in ("lead med", "lead q25", "lead q75", "days"):
        fmt[col] = fmt[col].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}")
    return fmt.to_string(index=False)


def format_false_low_table(table: pd.DataFrame) -> str:
    fmt = table.copy()
    for col in ("false low %", "ref>=near %", "false low/day", "days"):
        fmt[col] = fmt[col].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}")
    return fmt.to_string(index=False)


# ------------------------------------------------------------------- LOPO (cgm cv)


def _num(v: Any, digits: int) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    return f"{v:.{digits}f}"


def _spread_text(s: dict[str, Any], digits: int) -> str:
    """mean, median [min-max] of a ``lopo.spread`` block."""
    if not s or not s.get("n"):
        return "-"
    return (
        f"{_num(s['mean'], digits)}, {_num(s['median'], digits)} "
        f"[{_num(s['min'], digits)}-{_num(s['max'], digits)}]"
    )


def _ci_text(b: dict[str, Any], digits: int, scale: float = 1.0) -> str:
    lo, hi = b["ci"]
    return (
        f"{_num(b['value'] * scale, digits)} "
        f"[{_num(lo * scale, digits)}, {_num(hi * scale, digits)}]"
    )


def _reference_regressor(summary: dict[str, Any]) -> tuple[str, int] | None:
    """(model, horizon) whose Clarke columns sit in the per-fold table: hgb_reg at the
    classifier's horizon when it was fitted, else the first fitted non-persistence one."""
    rows = summary.get("regressors", {}).get("per_fold", [])
    fitted = {(r["model"], int(r["horizon_min"])) for r in rows if r["model"] != "persistence"}
    if not fitted:
        return None
    preferred = ("hgb_reg", int(summary["horizon_min"]))
    return preferred if preferred in fitted else sorted(fitted)[0]


def lopo_fold_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Per fold (test patient), clinical first: classifier alarm, the reference regressor's
    Clarke A+B, then PR-AUC / Brier / prevalence on the test patient and on the calibration
    rows, then RMSE; the fixed-split unseen rows (p05, p11) after the folds."""
    ref = _reference_regressor(summary)
    clarke = {}
    if ref:
        clarke = {
            r["patient"]: r
            for r in summary["regressors"]["per_fold"]
            if (r["model"], int(r["horizon_min"])) == ref
        }
    rows = []
    for r in summary["per_fold"]:
        c = clarke.get(r["patient"], {})
        rows.append(
            {
                "fold": r["patient"],
                "sensor": f"{r['sampling_min']} min",
                "events": r["events_known"],
                "sensitivity": r["sensitivity"],
                "lead med": r["lead_median_min"],
                "false/day": r["false_alarms_per_day"],
                "PPV": r["ppv"],
                "A+B %": c.get("ab_all"),
                "A+B<70 %": c.get("ab_low"),
                "PR-AUC": r["pr_auc"],
                "Brier": r["brier"],
                "prevalence": r["prevalence"],
                "cal PR-AUC": r.get("calibration_rows_pr_auc"),
                "cal Brier": r.get("calibration_rows_brier"),
                "RMSE": c.get("rmse"),
            }
        )
    for r in (summary.get("fixed_split") or {}).get("per_patient", []):
        rows.append(
            {
                "fold": f"fixed {r['patient']}",
                "sensor": f"{r['sampling_min']} min",
                "sensitivity": r["sensitivity"],
                "lead med": r["lead_median_min"],
                "false/day": r["false_alarms_per_day"],
                "PPV": r["ppv"],
                "PR-AUC": r["pr_auc"],
                "Brier": r["brier"],
                "prevalence": r["prevalence"],
            }
        )
    return pd.DataFrame(rows)


def format_lopo_fold_table(table: pd.DataFrame) -> str:
    digits = {
        "events": 0,
        "sensitivity": 2,
        "lead med": 0,
        "false/day": 2,
        "PPV": 2,
        "A+B %": 1,
        "A+B<70 %": 1,
        "PR-AUC": 3,
        "Brier": 4,
        "prevalence": 3,
        "cal PR-AUC": 3,
        "cal Brier": 4,
        "RMSE": 1,
    }
    fmt = table.copy()
    for col, d in digits.items():
        if col in fmt:
            fmt[col] = fmt[col].map(lambda v, d=d: _num(None if pd.isna(v) else v, d))
    return fmt.to_string(index=False)


_AGG_METRICS = [
    ("sensitivity", 2),
    ("lead_median_min", 0),
    ("false_alarms_per_day", 2),
    ("ppv", 2),
    ("pr_auc", 3),
    ("brier", 4),
    ("prevalence", 3),
]


def lopo_aggregate_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Per pool (all, per sensor): mean, median [min-max] of the patient values, the
    pooled ratios from summed counts and, for all nine, the patient-bootstrap intervals."""
    rows = []
    for pool, by_metric in summary["aggregate"].items():
        rows.append(
            {
                "pool": pool,
                "statistic": "mean, median [min-max]",
                **{m: _spread_text(by_metric[m], d) for m, d in _AGG_METRICS},
            }
        )
        p = summary["pooled"][pool]
        rows.append(
            {
                "pool": pool,
                "statistic": f"pooled over {p['patients']} folds",
                "sensitivity": _num(p["sensitivity"], 2),
                "false_alarms_per_day": _num(p["false_alarms_per_day"], 2),
                "ppv": _num(p["ppv"], 2),
            }
        )
    boot = summary["bootstrap"]
    rows.append(
        {
            "pool": "all",
            "statistic": f"patient bootstrap {boot['ci_level']:.0%} ({boot['resamples']})",
            "sensitivity": _ci_text(boot["sensitivity"], 2),
            "false_alarms_per_day": _ci_text(boot["false_alarms_per_day"], 2),
            "ppv": _ci_text(boot["ppv"], 2),
            "pr_auc": _ci_text(boot["pr_auc"], 3),
            "brier": _ci_text(boot["brier"], 4),
        }
    )
    return (
        pd.DataFrame(rows)
        .fillna("")
        .rename(
            columns={
                "lead_median_min": "lead med",
                "false_alarms_per_day": "false/day",
                "ppv": "PPV",
                "pr_auc": "PR-AUC",
                "brier": "Brier",
            }
        )
    )


def lopo_regressor_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Per regressor and horizon, pooled over folds: Clarke A+B (all, ref < 70, with the
    patient bootstrap), alarm sensitivity, false lows; RMSE (mean of patients) last."""
    rows = []
    for model, by_h in summary.get("regressors", {}).get("pooled", {}).items():
        for h, b in sorted(by_h.items(), key=lambda kv: int(kv[0])):
            boot = b.get("ab_low_bootstrap")
            rows.append(
                {
                    "horizon": f"{h} min",
                    "model": model,
                    "A+B %": _num(b["ab_all"], 1),
                    "A+B<70 %": _num(b["ab_low"], 1),
                    "A+B<70 bootstrap": _ci_text(boot, 1) if boot else "-",
                    "ref<70": b["n_ref_below_low"],
                    "alarm sens": _num(b["alarm_sensitivity"], 2),
                    "false low/day": _num(b["false_low_per_day"], 2),
                    "false low %": _num(100 * b["false_low_share"], 1),
                    "RMSE": _num(b["rmse_mean_of_patients"], 1),
                }
            )
    return pd.DataFrame(rows)


def lopo_threshold_table(summary: dict[str, Any]) -> pd.DataFrame:
    """The threshold rule per fold: calibration vs test false alarms/day and r."""
    rows = []
    for t in summary["thresholds"]:
        calib = t["calibration_patients"]
        rows.append(
            {
                "fold": t["patient"],
                "sensor": f"{t['sampling_min']} min",
                "calibrated on": calib[0] if len(calib) == 1 else f"{len(calib)} later periods",
                "threshold": _num(t["threshold"], 2),
                "source": t["source"],
                "cal events": t["calib_events"] if t["calib_events"] is not None else "-",
                "cal days": _num(t["calib_days"], 1),
                "cal false/day": _num(t["calib_false_alarms_per_day"], 2),
                "test false/day": _num(t["test_false_alarms_per_day"], 2),
                "r": _num(t["r"], 2),
                "test sens": _num(t["test_sensitivity"], 2),
                "over budget": "yes" if t["over_budget"] else "",
            }
        )
    return pd.DataFrame(rows)


def lopo_both_arms_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Later-period arm vs rotated arm per fold; the difference is the measured
    seen-patient optimism."""
    rows = []
    for b in summary.get("both_arms", {}).get("per_fold", []):
        rows.append(
            {
                "fold": b["patient"],
                "sensor": f"{b['sampling_min']} min",
                "later thr": _num(b["later_threshold"], 2),
                "later test false/day": _num(b["later_test_false_alarms_per_day"], 2),
                "rotated cal": ",".join(b["rotated_calibration_patient"]),
                "rotated thr": _num(b["rotated_threshold"], 2),
                "rotated test false/day": _num(b["rotated_test_false_alarms_per_day"], 2),
                "thr diff": _num(b["threshold_diff"], 2),
                "false/day diff": _num(b["test_fa_diff"], 2),
            }
        )
    return pd.DataFrame(rows)


def _threshold_lines(summary: dict[str, Any]) -> list[str]:
    v = summary["threshold_verdict"]
    spread = _spread_text(summary["threshold_summary"], 2)
    lines = [f"thresholds: mean, median [min-max] = {spread}"]
    fixed = summary.get("fixed_split")
    if fixed:
        lines.append(
            f"fixed split: threshold {_num(fixed['threshold'], 2)} on "
            f"{','.join(fixed['calibration_patients'])}, r (pooled unseen / calibration) = "
            f"{_num(fixed['r'], 2)}"
        )
    excluded = ", ".join(f"{k} {n}" for k, n in v["excluded_by_reason"].items()) or "none"
    only_ids, only_value = wording.only_because(v)
    lines.append(
        f"question (a), {v['arm']} arm ({'decides' if v['decides'] else 'context only'}): "
        f"{v['reading']}; median r {_num(v['median_r'], 2)} over {v['n']} usable folds "
        f"(min {v['min_usable_folds']}); excluded {v['n_excluded']} ({excluded}); "
        f"conservative only because of {only_ids}: {only_value}"
    )
    opt = summary.get("both_arms", {}).get("seen_patient_optimism")
    if opt:
        lines.append(
            "seen-patient optimism (later-period minus rotated), mean, median [min-max]: "
            f"threshold {_spread_text(opt['threshold_diff'], 2)}; "
            f"test false/day {_spread_text(opt['test_fa_diff'], 2)}"
        )
    return lines


def lopo_default_k_tables(summary: dict[str, Any]) -> list[tuple[str, pd.DataFrame, str]]:
    """Per family (hgb decides, gbt reported): per-fold K = auto and eligibility, the
    pooled numbers that decide, and the chosen K."""
    out = []
    for family, block in summary.get("default_k", {}).items():
        if block.get("source") == "not_run":
            continue
        folds = []
        for r in block["per_fold"]:
            k_auto = r.get("k_auto") or {}
            folds.append(
                {
                    "fold": r["patient"],
                    "sensor": f"{r['sampling_min']} min",
                    **{
                        f"K auto {h}": _num(v, 1)
                        for h, v in sorted(k_auto.items(), key=lambda kv: int(kv[0]))
                    },
                    **{
                        f"eligible K={k.removeprefix('eligible_k')}": "yes" if v else "no"
                        for k, v in r.items()
                        if k.startswith("eligible_k")
                    },
                }
            )
        pooled = []
        for label, nums in block["pooled"].items():
            row: dict[str, Any] = {"K": label}
            for metric, name, d in (
                ("false_low_per_day", "false low/day", 2),
                ("false_low_share", "false low share", 2),
                ("sensitivity", "alarm sens", 2),
            ):
                for h, v in sorted(nums[metric].items(), key=lambda kv: int(kv[0])):
                    row[f"{name} {h}"] = _num(v, d)
            pooled.append(row)
        verdict = (
            f"{family}: chosen K = {block['k']} ({block['model']}), source {block['source']}, "
            f"eligible {block['eligible'] or 'none'}"
        )
        out.append((family, pd.DataFrame(folds), verdict))
        out.append((f"{family} pooled", pd.DataFrame(pooled), ""))
    return out


def lopo_ablation_table(summary: dict[str, Any]) -> pd.DataFrame:
    """Arm minus baseline per fold; one column per (metric, horizon)."""
    ab = summary.get("ablation", {})
    rows = ab.get("deltas", []) + ab.get("descriptive", [])
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    d["column"] = d["metric"] + " @" + d["horizon_min"].astype(str)
    wide = d.pivot_table(
        index=["patient", "sampling_min"], columns="column", values="delta", aggfunc="first"
    )
    return wide.reset_index().rename(columns={"patient": "fold", "sampling_min": "sensor"})


def _ablation_lines(summary: dict[str, Any]) -> list[str]:
    v = summary.get("ablation", {}).get("verdict")
    if not v:
        return []
    if v["verdict"] == "pending_other_horizon":
        return [f"ablation verdict pending: only horizons {v['horizons']} (pass --ablation-pair)"]
    cost = "; ".join(
        f"{h} min: " + ", ".join(f"{k} {_num(x, 3)}" for k, x in by.items())
        for h, by in v["cost_5min"].items()
    )
    return [
        f"ablation verdict (15-min folds, horizons {v['horizons']}): {v['verdict']}"
        f"{' (mixed)' if v['mixed'] else ''}; qualifying helped {v['qualifying_helped']}, "
        f"hurt {v['qualifying_hurt']}",
        f"5-min cost (mean delta, not in the verdict): {cost}; "
        f"adopt_in_battery {v['adopt_in_battery']}",
    ]


def lopo_hypo_tables(summary: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per patient, per fold): l0 / l1 / l2 counts and the l2 < min-events flags."""
    hl = summary["hypo_levels"]
    patients = []
    for p, b in hl["per_patient"].items():
        share = b["l2_share_of_positive_rows"]
        patients.append(
            {
                "patient": p,
                "sensor": f"{b['sampling_min']} min",
                "l0": b["whole"]["l0_events"],
                "l1": b["whole"]["l1_events"],
                "l0 nadir<54": b["whole"]["l0_nadir_below_l2"],
                "l2": b["whole"]["l2_events"],
                "l2 known": b["whole"]["l2_known"],
                "later l0": b["later_period"]["l0_events"],
                "later l2 known": b["later_period"]["l2_known"],
                **{f"l2 share {h}": _num(v, 2) for h, v in share.items()},
            }
        )
    folds = []
    for f in hl["per_fold"]:
        t, c = f["test_patient"], f["calibration_set"]
        folds.append(
            {
                "fold": f["patient"],
                "test l0": t["l0_events"],
                "test l2": t["l2_events"],
                "cal l0 known": c.get("l0_known", 0),
                "cal l2 known": c.get("l2_known", 0),
                "cal l2 < min events": "FLAG" if f["calibration_l2_below_min_events"] else "",
            }
        )
    return pd.DataFrame(patients), pd.DataFrame(folds)


def format_lopo_report(summary: dict[str, Any]) -> str:
    """The ``cgm cv`` printout, clinical first: (1) per fold and aggregate, (2) thresholds,
    (3) default K, (4) ablation, (5) hypo levels."""
    head = (
        f"LOPO {summary['run']} ({summary['arm']} arm): {summary['model']}, "
        f"{summary['horizon_min']} min, {len(summary['folds'])} folds"
    )
    parts = [head, *(f"  note: {n}" for n in summary["notes"])]
    if summary.get("dataset"):  # simulated runs only
        parts = [summary["dataset"]["banner"], *parts]
    parts += ["", "(1) per fold, clinical first", format_lopo_fold_table(lopo_fold_table(summary))]
    parts += ["", lopo_aggregate_table(summary).to_string(index=False)]
    reg = lopo_regressor_table(summary)
    if len(reg):
        parts += ["", "regressors, pooled over folds", reg.to_string(index=False)]
    thresholds = lopo_threshold_table(summary).to_string(index=False)
    parts += ["", "(2) threshold rule per fold", thresholds]
    both = lopo_both_arms_table(summary)
    if len(both):
        parts += ["", "both arms", both.to_string(index=False)]
    parts += _threshold_lines(summary)
    k_tables = lopo_default_k_tables(summary)
    if k_tables:
        parts += ["", "(3) default K"]
        for name, table, verdict in k_tables:
            parts += [name, table.to_string(index=False)]
            if verdict:
                parts.append(verdict)
    ablation = lopo_ablation_table(summary)
    if len(ablation):
        parts += ["", "(4) ablation: arm minus baseline", ablation.to_string(index=False)]
        parts += _ablation_lines(summary)
    patients, folds = lopo_hypo_tables(summary)
    parts += ["", f"(5) hypo levels (l2 < {summary['hypo_levels']['level2_mgdl']} mg/dL)"]
    parts += [patients.to_string(index=False), "", folds.to_string(index=False)]
    return "\n".join(parts)
