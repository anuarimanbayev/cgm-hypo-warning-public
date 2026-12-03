"""Event-coverage gate and the simulated fixed-split rule (v2.0/dataset-option).

Both are pre-registered before any simulator change or simulated model run; see
docs/plans/v2.0-dataset-option.md (sections 6 and 7) and the results doc.

The gate reads the emitted cohort's CGM frame only: events by the alarm scorer's rule
(``eval.lopo.hypo_level_counts``), labels by ``labels.make_labels``, periods by the split's
time rule. No model is involved. Every LOPO fold's fit period is the other patients' fit
periods (later_period arm), so fold sums are built from per-patient fit-period counts.

The fixed-split rule reads cohort composition only (drugs and sensor rate from the
metadata), never an event count or a model output.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from cgm.config import REGIMENS, CoverageGate, LabelConfig, SplitConfig
from cgm.data import schema
from cgm.data.splits import FIT, TRAIN, _time_periods, assign_patients
from cgm.eval.clinical import find_events
from cgm.eval.lopo import hypo_level_counts
from cgm.labels import label_column, make_labels
from cgm.sim.dynamics import SLOT_MIN
from cgm.sim.sensor import quantize_mgdl

HYPO_CAPABLE_DRUGS = ("sulfonylurea", "glargine", "rapid_analog")


# ------------------------------------------------------------------ fixed split


def sim_fixed_split(patients: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Validation and test patients from cohort metadata (``sim_metadata.json`` patients).

    Eligible: drugs include a sulfonylurea or an insulin (hypo-capable on their own).
    val: the lowest-id eligible 15-min patient (one unseen 15-min calibration patient, as
    p06 in BrisT1D). test: the next eligible 15-min patient, plus the lowest-id eligible
    5-min patient whose regimen differs from both (one per sensor rate, as p05 + p11).
    Everyone else trains. Raises if the cohort cannot fill a role."""
    rows = sorted(patients, key=lambda p: p["patient_id"])
    eligible = [p for p in rows if set(p["drugs"]) & set(HYPO_CAPABLE_DRUGS)]
    coarse = [p for p in eligible if int(p["sampling_min"]) == 15]
    if len(coarse) < 2:
        raise ValueError("sim_fixed_split needs two hypo-capable 15-min patients")
    val, test15 = coarse[0], coarse[1]
    used = {val["regimen"], test15["regimen"]}
    fine = [p for p in eligible if int(p["sampling_min"]) == 5 and p["regimen"] not in used]
    if not fine:
        raise ValueError("sim_fixed_split needs a hypo-capable 5-min patient of another regimen")
    test5 = fine[0]
    return {
        "val_patients": [val["patient_id"]],
        "test_patients": sorted([test15["patient_id"], test5["patient_id"]]),
    }


# ------------------------------------------------------------------ coverage gate


def _usable_positive(part: pd.DataFrame, col: str) -> int:
    y = part.loc[part[schema.GLUCOSE].notna() & part[col].notna(), col]
    return int(y.astype(bool).sum())


def patient_counts(
    df: pd.DataFrame,
    labels: LabelConfig,
    split: SplitConfig,
    gate: CoverageGate,
    sampling_minutes: int,
    separation_min: int,
) -> pd.DataFrame:
    """Per patient: l0 / l1 / l2 events on the whole timeline and in the fit period, and
    l0-positive usable rows at ``gate.horizon_min`` in the fit period."""
    lab = labels.model_copy(update={"horizons_min": [gate.horizon_min]})
    col = label_column(gate.horizon_min)
    work = make_labels(df, lab, sampling_minutes)
    work["_period"] = _time_periods(work, split)
    hypo, l2 = labels.hypo_threshold_mgdl, labels.level2_mgdl
    rows = []
    for pid, part in work.groupby(schema.PATIENT_ID, sort=True):
        whole = hypo_level_counts(part, hypo, l2, separation_min)
        fit = part[part["_period"] == FIT]
        fitc = hypo_level_counts(fit, hypo, l2, separation_min)
        rows.append(
            {
                "patient": pid,
                "l0": whole["l0_events"],
                "l1": whole["l1_events"],
                "l2": whole["l2_events"],
                "fit_l0": fitc["l0_events"],
                "fit_l1": fitc["l1_events"],
                "fit_l2": fitc["l2_events"],
                "fit_l0_positive_rows": _usable_positive(fit, col),
            }
        )
    return pd.DataFrame(rows)


def _fit_block(counts: pd.DataFrame, patients: list[str]) -> dict[str, int]:
    part = counts[counts["patient"].isin(patients)]
    return {
        "l0_events": int(part["fit_l0"].sum()),
        "l1_events": int(part["fit_l1"].sum()),
        "l2_events": int(part["fit_l2"].sum()),
        "l0_positive_rows": int(part["fit_l0_positive_rows"].sum()),
    }


def coverage_gate(
    df: pd.DataFrame,
    labels: LabelConfig,
    split: SplitConfig,
    gate: CoverageGate,
    sampling_minutes: int,
    separation_min: int,
    seed: int,
) -> dict[str, Any]:
    """G1-G3 on a cohort frame (see :class:`cgm.config.CoverageGate`). ``split`` gives the
    time rule and the fixed split's lists. Aggregates only."""
    counts = patient_counts(df, labels, split, gate, sampling_minutes, separation_min)
    ids = counts["patient"].tolist()
    total = int(counts["l0"].sum())
    eventful = counts.loc[counts["l0"] >= gate.min_events_per_patient, "patient"].tolist()
    top = counts.loc[counts["l0"].idxmax()] if total else None
    share = float(top["l0"] / total) if total else None

    def fit_ok(block: dict[str, int]) -> bool:
        return (
            block["l0_events"] >= gate.min_fit_events
            and block["l0_positive_rows"] >= gate.min_fit_positive_rows
        )

    folds = []
    for pid in ids:
        block = _fit_block(counts, [p for p in ids if p != pid])
        folds.append({"test_patient": pid, **block, "pass": fit_ok(block)})
    groups = assign_patients(ids, split, seed)
    train = sorted(p for p, g in groups.items() if g == TRAIN)
    fixed = {"train_patients": train, **_fit_block(counts, train)}
    fixed["pass"] = fit_ok(fixed)

    g1 = len(eventful) >= gate.min_patients
    g2 = share is not None and share <= gate.max_patient_share
    g3 = all(f["pass"] for f in folds) and fixed["pass"]
    return {
        "rules": gate.model_dump(),
        "per_patient": counts.to_dict(orient="records"),
        "l0_events_total": total,
        "G1": {"eventful_patients": eventful, "n": len(eventful), "pass": g1},
        "G2": {
            "largest_patient": None if top is None else str(top["patient"]),
            "largest_share": share,
            "pass": g2,
        },
        "G3": {"folds": folds, "fixed_split_train_fit": fixed, "pass": g3},
        "pass": bool(g1 and g2 and g3),
    }


# ------------------------------------------------------------------ plasma amendment


def plasma_gate(
    cgm_gate: dict[str, Any],
    events: list[dict[str, Any]],
    rule: CoverageGate,
    hypo_mgdl: float = 70.0,
) -> dict[str, Any]:
    """G1 / G2 on plasma-confirmed events (results doc section 7, pre-registered amendment).

    ``events`` are :func:`cgm.sim.fidelity.event_rows` (one per CGM l0 event, with its
    plasma nadir). A CGM event is plasma-confirmed when its plasma nadir is < ``hypo_mgdl``;
    the rest are sensor false lows. Returns the plasma G1 / G2, the false-low shares (all and
    metformin-only) and ``eligible``: CGM G1-G3 and plasma G1 / G2 all pass."""
    ids = [str(r["patient"]) for r in cgm_gate["per_patient"]]
    confirmed = {pid: 0 for pid in ids}
    for e in events:
        confirmed[e["patient_id"]] += int(e["plasma_nadir"] < hypo_mgdl)
    total = sum(confirmed.values())
    n1 = sum(v >= rule.min_events_per_patient for v in confirmed.values())
    top = max(confirmed, key=lambda k: confirmed[k]) if total else None
    share = confirmed[top] / total if top is not None else None
    met = [e for e in events if e["regimen"] == "met"]

    def false_low(rows: list[dict[str, Any]]) -> float | None:
        return sum(e["plasma_nadir"] >= hypo_mgdl for e in rows) / len(rows) if rows else None

    g1 = n1 >= rule.min_patients
    g2 = share is not None and share <= rule.max_patient_share
    return {
        "confirmed_per_patient": confirmed,
        "l0_events_total": total,
        "G1": {"n": n1, "pass": g1},
        "G2": {"largest_patient": top, "largest_share": share, "pass": g2},
        "false_low_share": {"all": false_low(events), "met_only": false_low(met)},
        "met_only_events": len(met),
        "eligible": bool(cgm_gate["pass"] and g1 and g2),
    }


# ------------------------------------------------------------------ leave-group-out

N_GROUPS = 9


def patient_groups(patients: list[dict[str, Any]], n_groups: int = N_GROUPS) -> dict[str, str]:
    """Leave-group-out rule for a simulated cohort with n > 9 (approved 2026-11-26, results
    doc section 8). Not used by any model run in this item: the cohort stays 9 x 90.

    Order patients by (regimen in REGIMENS order, sensor rate, id) and deal them round-robin
    into groups g1..g<n_groups>: position i goes to group (i mod n_groups) + 1. Reads cohort
    composition only. At n = n_groups every group is one patient, i.e. LOPO."""
    order = sorted(
        patients,
        key=lambda p: (REGIMENS.index(p["regimen"]), int(p["sampling_min"]), p["patient_id"]),
    )
    return {p["patient_id"]: f"g{i % n_groups + 1}" for i, p in enumerate(order)}


# ------------------------------------------------------------------ step 0 (hypo fidelity)
# v2.0/simulator-hypo-fidelity, results doc section 2 (pre-registered): sensor or physiology.
# Report-only counts next to the registered ones; none of them enters a gate's eligibility.


def _slot_glucose_frame(part: pd.DataFrame, values: np.ndarray, keep: np.ndarray) -> pd.DataFrame:
    cols = [schema.PATIENT_ID, schema.TIMESTAMP, schema.DAY_INDEX, schema.SEGMENT_ID]
    cols.append(schema.SAMPLING_MIN)
    out = part.loc[keep, cols].copy()
    out[schema.GLUCOSE] = values[keep]
    return out


def plasma_truth_frame(part: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One patient's plasma G at every 5-min slot as an events-ready frame: no dropouts,
    warm-up gaps or 15-min thinning (those belong to the sensor), one segment."""
    part = part.sort_values(schema.TIMESTAMP).reset_index(drop=True)
    g = truth["G"].to_numpy()[np.arange(len(part)) * SLOT_MIN]
    out = _slot_glucose_frame(part, g, np.ones(len(part), dtype=bool))
    out[schema.SEGMENT_ID] = 0
    out[schema.SAMPLING_MIN] = SLOT_MIN  # every slot: plasma truth is a 5-min trace
    return out


def ideal_sensor_frame(part: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One patient's counterfactual CGM: quantize(Gi) at the slots its sensor reports (own
    missingness, warm-up and sampling rate and segments), no noise, gain, offset or drift."""
    part = part.sort_values(schema.TIMESTAMP).reset_index(drop=True)
    gi = truth["Gi"].to_numpy()[np.arange(len(part)) * SLOT_MIN]
    return _slot_glucose_frame(part, quantize_mgdl(gi), part[schema.GLUCOSE].notna().to_numpy())


def _confirmed(events: pd.DataFrame, t0: pd.Timestamp, g_plasma: np.ndarray, hypo: float) -> int:
    """Events whose plasma nadir over onset..end (minutes, as fidelity.event_rows) is < hypo."""
    n = 0
    for on, end in zip(events["onset"], events["end"], strict=True):
        a = int((on - t0).total_seconds() // 60)
        b = int((end - t0).total_seconds() // 60)
        n += bool(g_plasma[a : max(a, b) + 1].min() < hypo)
    return n


def plasma_truth_counts(
    frame: pd.DataFrame,
    truth: dict[str, pd.DataFrame],
    hypo_mgdl: float,
    level2_mgdl: float,
    separation_min: int,
) -> dict[str, dict[str, int]]:
    """Per patient, with the alarm scorer's event rule (``hypo_level_counts``):
    ``plasma_l0/l1/l2`` on plasma truth (:func:`plasma_truth_frame`), ``ideal_l0/l1/l2`` on
    the ideal sensor (:func:`ideal_sensor_frame`) and ``ideal_l0_plasma_confirmed`` (ideal
    l0 events whose plasma nadir is < ``hypo_mgdl``). Aggregates only."""
    out = {}
    for pid, part in frame.groupby(schema.PATIENT_ID, sort=True):
        pid = str(pid)
        part = part.sort_values(schema.TIMESTAMP).reset_index(drop=True)
        tr = truth[pid]
        plasma = hypo_level_counts(
            plasma_truth_frame(part, tr), hypo_mgdl, level2_mgdl, separation_min
        )
        ideal_frame = ideal_sensor_frame(part, tr)
        ideal = hypo_level_counts(ideal_frame, hypo_mgdl, level2_mgdl, separation_min)
        ideal_events = find_events(ideal_frame, hypo_mgdl, separation_min)
        t0 = part[schema.TIMESTAMP].iloc[0]
        out[pid] = {
            "plasma_l0": plasma["l0_events"],
            "plasma_l1": plasma["l1_events"],
            "plasma_l2": plasma["l2_events"],
            "ideal_l0": ideal["l0_events"],
            "ideal_l1": ideal["l1_events"],
            "ideal_l2": ideal["l2_events"],
            "ideal_l0_plasma_confirmed": _confirmed(
                ideal_events, t0, tr["G"].to_numpy(), hypo_mgdl
            ),
        }
    return out


def count_gate(counts: dict[str, int], rule: CoverageGate) -> dict[str, Any]:
    """G1 / G2 of the registered gate applied to any per-patient l0 count (report only)."""
    total = int(sum(counts.values()))
    n1 = sum(v >= rule.min_events_per_patient for v in counts.values())
    top = max(sorted(counts), key=lambda k: counts[k]) if total else None
    share = counts[top] / total if top is not None else None
    return {
        "l0_events_total": total,
        "G1": {"n": int(n1), "pass": bool(n1 >= rule.min_patients)},
        "G2": {
            "largest_patient": top,
            "largest_share": share,
            "pass": bool(share is not None and share <= rule.max_patient_share),
        },
    }


def step0_rule(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """The pre-registered step-0 rule (results doc section 2). ``cells``: one entry per (n,
    days, replicate) with ``plasma_gate`` = :func:`count_gate` on plasma-truth l0. Sensor
    first iff some (n, days) passes plasma-truth G1 and G2 in every replicate."""
    by_cell: dict[tuple[int, int], list[bool]] = {}
    for c in cells:
        g = c["plasma_gate"]
        by_cell.setdefault((c["n_patients"], c["days"]), []).append(
            bool(g["G1"]["pass"] and g["G2"]["pass"])
        )
    passing = sorted(k for k, v in by_cell.items() if len(v) >= 2 and all(v))
    return {
        "cells_passing_both_replicates": [list(k) for k in passing],
        "verdict": "sensor first" if passing else "physiology first",
    }


def basal_cap_report(
    patients: list[dict[str, Any]], plasma_l0: dict[str, int], days: int
) -> dict[str, Any]:
    """Per insulin regimen: capped / uncapped patients and their plasma-truth l0 per
    patient-week (median, min, max). ``patients`` = cohort metadata rows (review change 3)."""
    weeks = days / 7
    out: dict[str, Any] = {}
    for reg in ("basal", "basal_bolus"):
        rows = [p for p in patients if p["regimen"] == reg]
        block: dict[str, Any] = {"patients": len(rows)}
        for name, want in (("capped", True), ("uncapped", False)):
            rates = [
                plasma_l0[p["patient_id"]] / weeks for p in rows if bool(p["basal_capped"]) is want
            ]
            block[name] = {
                "n": len(rates),
                "plasma_l0_per_week": None
                if not rates
                else {
                    "median": float(np.median(rates)),
                    "min": float(min(rates)),
                    "max": float(max(rates)),
                },
            }
        out[reg] = block
    return out


# ------------------------------------------------- Part B (results doc section 4): report only

PLASMA_RANGES = (("lt70", 0.0, 70.0), ("70_180", 70.0, 180.0), ("gt180", 180.0, math.inf))


def sensor_error_by_range(frame: pd.DataFrame, truth: dict[str, pd.DataFrame]) -> dict:
    """CGM vs plasma G at the reading's minute, by plasma range (< 70, 70-180, > 180; lower
    edge inclusive): readings n, MARD (%) and MAD (mg/dL). Pooled over the cohort."""
    cgm_all, plasma_all = [], []
    for pid, part in frame.groupby(schema.PATIENT_ID, sort=True):
        g = part[schema.GLUCOSE].to_numpy(dtype=float)
        plasma = truth[str(pid)]["G"].to_numpy()[np.arange(len(part)) * SLOT_MIN]
        ok = ~np.isnan(g)
        cgm_all.append(g[ok])
        plasma_all.append(plasma[ok])
    cgm, plasma = np.concatenate(cgm_all), np.concatenate(plasma_all)
    out = {}
    for name, lo, hi in PLASMA_RANGES:
        m = (plasma >= lo) & (plasma < hi)
        err = np.abs(cgm[m] - plasma[m])
        out[name] = {
            "readings": int(m.sum()),
            "mard_pct": float(100 * (err / plasma[m]).mean()) if m.any() else None,
            "mad_mgdl": float(err.mean()) if m.any() else None,
        }
    return out


def false_lows(events: list[dict], regimens: dict[str, str], days: int) -> dict:
    """False-low share (plasma nadir >= 70) of CGM l0 events and false lows per patient-week,
    overall and by regimen. ``events`` = :func:`cgm.sim.fidelity.event_rows` rows."""
    groups = {"all": set(regimens)} | {
        r: {p for p, q in regimens.items() if q == r} for r in sorted(set(regimens.values()))
    }
    out = {}
    for name, pids in groups.items():
        ev = [e for e in events if e["patient_id"] in pids]
        false = sum(e["plasma_nadir"] >= 70 for e in ev)
        weeks = len(pids) * days / 7
        out[name] = {
            "patients": len(pids),
            "cgm_l0_events": len(ev),
            "false_lows": int(false),
            "false_low_share": false / len(ev) if ev else None,
            "false_lows_per_patient_week": false / weeks if weeks else None,
        }
    return out
