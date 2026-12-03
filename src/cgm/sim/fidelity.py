"""Fidelity-card aggregates, BrisT1D contrast, AGP figure, insulin-on-board by hour
(plan section 6). Aggregates only; latent truth is read in memory, never written.

Every value here is computed on the emitted frame (CGM readings after sensor and
quantization) unless it says "plasma" (truth, in memory). Pass rules are the card's
(docs/plans/v2.0-t2dm-simulator-results.md, section 1): a group's value is the median over
its patients unless the rule says otherwise.

The rate-of-change and coverage checks compare with a real T1D reference: since v2.1,
constants from BrisT1D-Open (data.bris, CC BY 4.0) under the written rule in their comment
below. The optional BrisT1D contrast in
``fidelity_report`` is computed locally from the user's own prepared frame and never committed.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cgm.config import Config, SimConfig
from cgm.data import schema
from cgm.eval.clinical import find_events
from cgm.eval.lopo import hypo_level_counts
from cgm.features.insulin_carbs import on_board_features
from cgm.sim.cohort import SimResult
from cgm.sim.dynamics import (
    SLOT_MIN,
    SLOTS_PER_DAY,
    Inputs,
    _exogenous,
    integrate,
    steady_state_glucose,
)
from cgm.sim.params import EMIT, PatientParams, draw_params

GROUPS = {"insulin": ("basal", "basal_bolus"), "non_insulin": ("met", "met_su")}
# T1D reference (v2.1): BrisT1D-Open (data.bris, CC BY 4.0), the 18-patient bristol_open cohort,
# computed with patient_summaries below. P13: per sensor rate, the median over patients of the
# share of |dG| > 2 and > 3 mg/dL/min, 3 decimals. P14: per sensor rate, min-max over patients of
# readings/day and segments/90 d, rounded outward to integers. One patient can set a P14 bound.
P13_T1D_OPEN = {5: (0.128, 0.039), 15: (0.075, 0.018)}
P14_T1D_OPEN_RANGES = {5: ((178, 284), (8, 37)), 15: ((88, 94), (15, 40))}
CAUSE_WINDOW_MIN = 240
AGP_PATH_NAME = "agp.png"


# ---------------------------------------------------------------------- per patient


def _rate_shares(part: pd.DataFrame, sampling: int) -> tuple[float, float]:
    """Share of |dG| / dt > 2 and > 3 mg/dL/min between consecutive readings exactly one
    sensor interval apart."""
    obs = part[part[schema.GLUCOSE].notna()]
    t = (obs[schema.TIMESTAMP] - obs[schema.TIMESTAMP].iloc[0]).dt.total_seconds().to_numpy()
    t = t / 60.0
    g = obs[schema.GLUCOSE].to_numpy(dtype=float)
    dt = np.diff(t)
    keep = np.isclose(dt, sampling)
    rate = np.abs(np.diff(g))[keep] / sampling
    if rate.size == 0:
        return math.nan, math.nan
    return float((rate > 2).mean()), float((rate > 3).mean())


def patient_summaries(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per patient: glycemic summaries, events per patient-week, coverage."""
    hypo, l2 = cfg.labels.hypo_threshold_mgdl, cfg.labels.level2_mgdl
    sep = cfg.eval.alarm.event_separation_min
    rows = []
    for pid, part in frame.groupby(schema.PATIENT_ID, sort=True):
        part = part.sort_values(schema.TIMESTAMP)
        sampling = int(part[schema.SAMPLING_MIN].iloc[0])
        g = part[schema.GLUCOSE].dropna().to_numpy(dtype=float)
        days = part[schema.DAY_INDEX].nunique()
        counts = hypo_level_counts(part, hypo, l2, sep)
        weeks = days / 7.0
        dg2, dg3 = _rate_shares(part, sampling)
        rows.append(
            {
                "patient_id": str(pid),
                "sampling_min": sampling,
                "days": int(days),
                "readings_per_day": len(g) / days,
                "segments_per_90d": part[schema.SEGMENT_ID].nunique() * 90.0 / days,
                "mean_mgdl": float(g.mean()),
                "cv_pct": float(100 * g.std() / g.mean()),
                "tir_pct": float(100 * ((g >= 70) & (g <= 180)).mean()),
                "tbr70_pct": float(100 * (g < 70).mean()),
                "tbr54_pct": float(100 * (g < 54).mean()),
                "carb_entries_per_day": float(part[schema.CARBS].notna().sum() / days),
                "dg_gt2_share": dg2,
                "dg_gt3_share": dg3,
                "l0_events": counts["l0_events"],
                "l1_events": counts["l1_events"],
                "l2_events": counts["l2_events"],
                "l0_per_week": counts["l0_events"] / weeks,
                "l1_per_week": counts["l1_events"] / weeks,
                "l2_per_week": counts["l2_events"] / weeks,
            }
        )
    return pd.DataFrame(rows)


def _within(value: float, lo: float, hi: float) -> bool:
    return bool(lo <= value <= hi)


def _row(rule: str, value, passed: bool, n: int, **extra) -> dict:
    return {"rule": rule, "value": value, "pass": bool(passed), "n": int(n), **extra}


# ---------------------------------------------------------------------- the card


def population_card(
    per: pd.DataFrame,
    mard: float,
    ref_p13: dict[int, tuple[float, float]] | None = None,
    ref_p14: dict[int, tuple[tuple[int, int], tuple[int, int]]] | None = None,
) -> dict:
    """P1-P16 on the per-patient table (``per`` has a ``regimen`` column). ``ref_p13`` / ``ref_p14``
    are the T1D reference constants, by default :data:`P13_T1D_OPEN` /
    :data:`P14_T1D_OPEN_RANGES`; another reference can be passed to score the same cohort."""
    p13_ref = P13_T1D_OPEN if ref_p13 is None else ref_p13
    p14_ref = P14_T1D_OPEN_RANGES if ref_p14 is None else ref_p14
    ins = per[per["regimen"].isin(GROUPS["insulin"])]
    non = per[per["regimen"].isin(GROUPS["non_insulin"])]
    met = per[per["regimen"] == "met"]
    met_su = per[per["regimen"] == "met_su"]
    med = lambda d, c: float(d[c].median())  # noqa: E731
    card: dict[str, dict] = {}
    card["P1"] = _row(
        "insulin mean in 150-210",
        med(ins, "mean_mgdl"),
        _within(med(ins, "mean_mgdl"), 150, 210),
        len(ins),
    )
    card["P2"] = _row(
        "non-insulin mean in 120-170",
        med(non, "mean_mgdl"),
        _within(med(non, "mean_mgdl"), 120, 170),
        len(non),
    )
    card["P3"] = _row(
        "non-insulin CV in 15-27", med(non, "cv_pct"), _within(med(non, "cv_pct"), 15, 27), len(non)
    )
    share36 = float((ins["cv_pct"] > 36).mean())
    card["P4"] = _row(
        "insulin CV median 20-33 and share > 36 <= 25 %",
        med(ins, "cv_pct"),
        _within(med(ins, "cv_pct"), 20, 33) and share36 <= 0.25,
        len(ins),
        share_cv_gt36=share36,
    )
    su36 = float((met_su["cv_pct"] > 36).mean())
    card["P5"] = _row("met_su share CV > 36 <= 20 %", su36, su36 <= 0.20, len(met_su))
    card["P6"] = _row(
        "insulin TIR in 40-75", med(ins, "tir_pct"), _within(med(ins, "tir_pct"), 40, 75), len(ins)
    )
    card["P7"] = _row(
        "non-insulin TIR >= 70", med(non, "tir_pct"), med(non, "tir_pct") >= 70, len(non)
    )
    p75 = float(ins["tbr70_pct"].quantile(0.75))
    card["P8"] = _row(
        "insulin TBR<70 median <= 1.0 and p75 <= 2.0",
        med(ins, "tbr70_pct"),
        med(ins, "tbr70_pct") <= 1.0 and p75 <= 2.0,
        len(ins),
        p75=p75,
    )
    card["P9"] = _row(
        "non-insulin TBR<70 <= 0.5", med(non, "tbr70_pct"), med(non, "tbr70_pct") <= 0.5, len(non)
    )
    card["P10"] = _row(
        "all TBR<54 <= 0.2", med(per, "tbr54_pct"), med(per, "tbr54_pct") <= 0.2, len(per)
    )
    card["P11"] = _row(
        "insulin l0 / patient-week in 0.1-1.0",
        med(ins, "l0_per_week"),
        _within(med(ins, "l0_per_week"), 0.1, 1.0),
        len(ins),
    )
    card["P12"] = _row(
        "met: every l0 <= 0.05 / week, l2 = 0",
        float(met["l0_per_week"].max()) if len(met) else math.nan,
        bool(len(met))
        and bool((met["l0_per_week"] <= 0.05).all())
        and int(met["l2_events"].sum()) == 0,
        len(met),
        l2_events=int(met["l2_events"].sum()),
    )
    rows13, rows14 = {}, {}
    for rate, (b2, b3) in p13_ref.items():
        sub = per[per["sampling_min"] == rate]
        if sub.empty:
            continue
        s2, s3 = med(sub, "dg_gt2_share"), med(sub, "dg_gt3_share")
        rows13[rate] = _row(
            f"{rate}-min: share > 2 <= {b2}, > 3 <= {b3}", [s2, s3], s2 <= b2 and s3 <= b3, len(sub)
        )
        (r_lo, r_hi), (s_lo, s_hi) = p14_ref[rate]
        rd, sg = med(sub, "readings_per_day"), med(sub, "segments_per_90d")
        rows14[rate] = _row(
            f"{rate}-min: readings/day {r_lo}-{r_hi}, segments/90 d {s_lo}-{s_hi}",
            [rd, sg],
            _within(rd, r_lo, r_hi) and _within(sg, s_lo, s_hi),
            len(sub),
        )
    card["P13"] = {"by_rate": rows13, "pass": all(v["pass"] for v in rows13.values())}
    card["P14"] = {"by_rate": rows14, "pass": all(v["pass"] for v in rows14.values())}
    card["P15"] = _row(
        "logged carb entries/day in 2-6",
        med(per, "carb_entries_per_day"),
        _within(med(per, "carb_entries_per_day"), 2, 6),
        len(per),
    )
    card["P16"] = _row("cohort MARD vs plasma in 7-12 %", mard, _within(mard, 7, 12), len(per))
    return card


# ---------------------------------------------------------------------- truth-based


def _mard(frame: pd.DataFrame, truth: dict[str, pd.DataFrame]) -> float:
    """Pooled MARD (%) of CGM readings against plasma G at the reading's minute."""
    num, den = [], []
    for pid, part in frame.groupby(schema.PATIENT_ID, sort=True):
        g_cgm = part[schema.GLUCOSE].to_numpy(dtype=float)
        minute = np.arange(len(part)) * SLOT_MIN
        plasma = truth[str(pid)]["G"].to_numpy()[minute]
        ok = ~np.isnan(g_cgm)
        num.append(np.abs(g_cgm[ok] - plasma[ok]) / plasma[ok])
        den.append(ok.sum())
    return float(100 * np.concatenate(num).mean())


NEAR_BAND = (70.0, 80.0)  # plasma band just above the l0 threshold (time share)
ERROR_BAND = (60.0, 90.0)  # plasma band for the CGM error distribution around the threshold
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def near_threshold(result: SimResult, regimens: dict[str, str]) -> dict:
    """Report-only diagnostic (v2.0/dataset-option, Part B outcome): can the next item tell a
    sensor problem from a physiology problem near 70 mg/dL?

    Per regimen and for all patients:
    - ``plasma_70_80_share``: share of minutes with plasma G in [70, 80);
    - for CGM readings whose plasma G (at the reading's minute) is in [60, 90]: quantiles of
      CGM - plasma, split into the sensor part CGM - Gi (interstitial) and the physiological
      lag part Gi - plasma, and the share of those readings below 70 while plasma >= 70.
    Aggregates only; nothing here feeds a gate or a knob."""
    lo, hi = NEAR_BAND
    elo, ehi = ERROR_BAND
    minutes: dict[str, list[np.ndarray]] = {}
    err: dict[str, list[np.ndarray]] = {}
    for pid, part in result.frame.groupby(schema.PATIENT_ID, sort=True):
        reg = regimens[str(pid)]
        truth = result.truth[str(pid)]
        g = truth["G"].to_numpy()
        gi = truth["Gi"].to_numpy()
        cgm = part[schema.GLUCOSE].to_numpy(dtype=float)
        minute = np.arange(len(part)) * SLOT_MIN
        ok = ~np.isnan(cgm)
        gp, gip, c = g[minute][ok], gi[minute][ok], cgm[ok]
        band = (gp >= elo) & (gp <= ehi)
        block = np.stack(
            [
                c[band] - gp[band],
                c[band] - gip[band],
                gip[band] - gp[band],
                ((c[band] < lo) & (gp[band] >= lo)).astype(float),
            ]
        )
        for key in (reg, "all"):
            minutes.setdefault(key, []).append(((g >= lo) & (g < hi)).astype(float))
            err.setdefault(key, []).append(block)

    def q(values: np.ndarray) -> dict:
        if not len(values):
            return {"n": 0}
        return {
            "n": int(len(values)),
            "mean": float(values.mean()),
            **{f"p{int(x * 100):02d}": float(np.quantile(values, x)) for x in QUANTILES},
        }

    out = {}
    for key in sorted(minutes, key=lambda k: (k == "all", k)):
        e = np.concatenate(err[key], axis=1)
        out[key] = {
            "patients": int(len(minutes[key])),
            "plasma_70_80_share": float(np.concatenate(minutes[key]).mean()),
            "cgm_minus_plasma": q(e[0]),
            "sensor_cgm_minus_interstitial": q(e[1]),
            "lag_interstitial_minus_plasma": q(e[2]),
            "false_low_reading_share": float(e[3].mean()) if e.shape[1] else None,
        }
    return out


def event_causes(result: SimResult, params: dict[str, PatientParams], cfg: Config) -> dict:
    """Aggregates of :func:`event_rows`."""
    return _cause_summary(event_rows(result, params, cfg))


def event_rows(result: SimResult, params: dict[str, PatientParams], cfg: Config) -> list[dict]:
    """Per l0 CGM event: a logged rapid-insulin (bolus) entry or logged carbs in the 240 min
    before onset (frame-visible; basal never counts, whatever its log convention), truth
    cause tags, the CGM and plasma nadirs, and whether the plasma nadir stayed >= 70."""
    hypo, sep = cfg.labels.hypo_threshold_mgdl, cfg.eval.alarm.event_separation_min
    entries = {p["patient_id"]: p["insulin_entries"] for p in result.metadata["patients"]}
    rows = []
    for pid, part in result.frame.groupby(schema.PATIENT_ID, sort=True):
        pid = str(pid)
        part = part.sort_values(schema.TIMESTAMP).reset_index(drop=True)
        obs = part[part[schema.GLUCOSE].notna()]
        events = find_events(obs, hypo, sep)
        if events.empty:
            continue
        t0 = part[schema.TIMESTAMP].iloc[0]
        truth = result.truth[pid]
        g_plasma = truth["G"].to_numpy()
        p = params[pid]
        tags = result.tags.get(pid, {"meals": [], "exercise": []})
        short_slots = np.array([m["slot"] for m in tags["meals"] if m.get("short")], dtype=int)
        skip_slots = np.array([m["slot"] for m in tags["meals"] if m.get("skipped")], dtype=int)
        unlogged = np.array(
            [m["slot"] for m in tags["meals"] if not m.get("skipped") and not m.get("logged")],
            dtype=int,
        )
        ex = [(e["slot"], e["slot"] + e["slots"]) for e in tags["exercise"]]
        # logged rapid (bolus) entries from the metadata: a spread basal log is in every
        # slot, so the insulin column cannot tell a cause apart (basal is never a cause here)
        bolus = np.array(
            [e["slot"] for e in entries.get(pid, []) if e["logged"] and e["kind"] != "basal"],
            dtype=int,
        )
        carbs = part[schema.CARBS].to_numpy(dtype=float)
        for _, ev in events.iterrows():
            on_min = int((ev["onset"] - t0).total_seconds() // 60)
            end_min = int((ev["end"] - t0).total_seconds() // 60)
            on_slot = on_min // SLOT_MIN
            lo_slot = max(0, on_slot - CAUSE_WINDOW_MIN // SLOT_MIN)
            window = slice(lo_slot, on_slot + 1)

            def near(slots: np.ndarray, lo: int = lo_slot, hi: int = on_slot) -> bool:
                return bool(((slots >= lo) & (slots <= hi)).any())

            logged = near(bolus) or bool((~np.isnan(carbs[window])).any())

            causes = []
            if near(short_slots):
                causes.append("short_intake")
            if near(skip_slots):
                causes.append("skipped_meal")
            if near(unlogged):
                causes.append("unlogged_meal")
            if any(a <= on_slot and b >= lo_slot for a, b in ex):
                causes.append("exercise")
            if p.sulfonylurea:
                causes.append("sulfonylurea")
            if p.regimen in GROUPS["insulin"]:
                causes.append("insulin_regimen")
            nadir = float(g_plasma[on_min : max(end_min, on_min) + 1].min())
            in_event = (obs[schema.TIMESTAMP] >= ev["onset"]) & (obs[schema.TIMESTAMP] <= ev["end"])
            rows.append(
                {
                    "patient_id": pid,
                    "regimen": p.regimen,
                    "onset_min": on_min,
                    "logged_cause_240": logged,
                    "causes": causes,
                    "cgm_nadir": float(obs.loc[in_event, schema.GLUCOSE].min()),
                    "plasma_nadir": nadir,
                    "sensor_false_low": nadir >= hypo,
                }
            )
    return rows


def _cause_summary(rows: list[dict]) -> dict:
    n = len(rows)
    tag_counts: dict[str, int] = {}
    for r in rows:
        for c in r["causes"] or ["none"]:
            tag_counts[c] = tag_counts.get(c, 0) + 1
    return {
        "n_l0_events": n,
        "logged_cause_share": float(np.mean([r["logged_cause_240"] for r in rows])) if n else None,
        "sensor_false_low_share": float(np.mean([r["sensor_false_low"] for r in rows]))
        if n
        else None,
        "cause_tag_counts": tag_counts,
        "by_regimen": {
            reg: int(sum(r["regimen"] == reg for r in rows))
            for reg in ("met", "met_su", "basal", "basal_bolus")
        },
    }


# ---------------------------------------------------------------------- M-checks


def _scripted(days: int, basal_units: float = 0.0, rapid_icr: float = 0.0) -> Inputs:
    inputs = Inputs.empty(days)
    for d in range(days):
        for hour in (8, 13, 19):
            slot = d * SLOTS_PER_DAY + hour * 12
            inputs.carbs_eaten_g[slot] = 50.0
            if rapid_icr:
                inputs.rapid_units[slot] = round(2 * 50.0 / rapid_icr) / 2
        if basal_units:
            inputs.basal_units[d * SLOTS_PER_DAY + 22 * 12] = basal_units
    return inputs


def mechanistic_checks(params: list[PatientParams], sim: SimConfig, guard_hits: dict) -> dict:
    """M1-M8 per emitted patient (dawn bump off where the card says so)."""
    nod = [dataclasses.replace(p, a_dawn=0.0) for p in params]
    out: dict[str, dict] = {}
    # M1: fasting steady state, no inputs; titrated G* in 90-200
    m1 = {}
    for p in nod:
        g_free = steady_state_glucose(p, sim, basal_units_per_day=0.0)
        tr = integrate(p, Inputs.empty(2), sim, g0=g_free + 40.0)["G"].to_numpy()
        g_star = steady_state_glucose(p, sim)  # at the titrated basal
        m1[p.patient_id] = {"g_star": g_star, "conv": float(abs(tr[-1] - g_free))}
    out["M1"] = {
        "per_patient": m1,
        "pass": all(v["conv"] < 1 and 90 <= v["g_star"] <= 200 for v in m1.values()),
    }
    # M2 (fitted): 60 g meal at steady state, met patients
    m2 = {}
    for p in nod:
        if p.regimen != "met":
            continue
        g_star = steady_state_glucose(p, sim, basal_units_per_day=0.0)
        inputs = Inputs.empty(1)
        inputs.carbs_eaten_g[96] = 60.0
        g = integrate(p, inputs, sim, g0=g_star)["G"].to_numpy()
        w = g[480:780]
        m2[p.patient_id] = {
            "rise": float(w.max() - g_star),
            "peak_min": int(np.argmax(w)),
            "at_5h": float(abs(g[780] - g_star)),
        }
    out["M2"] = {
        "per_patient": m2,
        "fitted": True,
        "pass": all(
            40 <= v["rise"] <= 120 and 45 <= v["peak_min"] <= 120 and v["at_5h"] <= 20
            for v in m2.values()
        ),
    }
    # M3: mean G falls over basal x {0.5, 1, 1.5}; dose range 0.1-0.8 U/kg (fitted clause)
    m3 = {}
    for p in nod:
        if p.regimen not in GROUPS["insulin"]:
            continue
        means = []
        for f in (0.5, 1.0, 1.5):
            inputs = _scripted(5, basal_units=f * p.basal_units_per_day)
            means.append(float(integrate(p, inputs, sim)["G"].iloc[1440:].mean()))
        m3[p.patient_id] = {
            "means": means,
            "u_per_kg": p.basal_units_per_day / p.bw_kg,
            "capped": p.basal_capped,
        }
    out["M3"] = {
        "per_patient": m3,
        "monotonic_pass": all(v["means"][0] > v["means"][1] > v["means"][2] for v in m3.values()),
        "dose_pass_fitted": all(0.1 <= v["u_per_kg"] <= 0.8 for v in m3.values()),
    }
    # M4 (amended): metformin off at the titrated basal; median rise 15-60, each 0 < r <= 120
    rises = {
        p.patient_id: steady_state_glucose(dataclasses.replace(p, metformin=False), sim)
        - steady_state_glucose(p, sim)
        for p in nod
        if p.metformin
    }
    r = list(rises.values())
    out["M4"] = {
        "per_patient": rises,
        "median": float(np.median(r)) if r else None,
        "pass": bool(r) and 15 <= float(np.median(r)) <= 60 and all(0 < x <= 120 for x in r),
    }
    # M5: SU at 07:30 daily, no meals, 5 days: FPG (07:00 day 5) falls 15-70; and SU with
    # breakfast skipped goes lower than without it (07:30-12:00 day 1)
    m5 = {}
    for p in nod:
        if not p.sulfonylurea:
            continue
        g0 = steady_state_glucose(p, sim, basal_units_per_day=0.0)
        base = Inputs.empty(5)
        su = base.copy()
        for d in range(5):
            su.su_dose[d * SLOTS_PER_DAY + 90] = 1.0
        g_no = integrate(p, base, sim, g0=g0)["G"].to_numpy()
        g_su = integrate(p, su, sim, g0=g0)["G"].to_numpy()
        fpg = 4 * 1440 + 420
        m5[p.patient_id] = {
            "fpg_fall": float(g_no[fpg] - g_su[fpg]),
            "skipped_breakfast_lower": bool(g_su[450:720].min() < g_no[450:720].min()),
        }
    out["M5"] = {
        "per_patient": m5,
        "pass": all(
            15 <= v["fpg_fall"] <= 70 and v["skipped_breakfast_lower"] for v in m5.values()
        ),
    }
    # M6: default step (substepped where needed) vs dt = 0.1, 3 days, max |dG| <= 1
    m6 = {}
    for p in params:
        inputs = _scripted(3, p.basal_units_per_day, p.icr_g_per_u if p.icr_g_per_u else 0.0)
        a = integrate(p, inputs, sim)["G"].to_numpy()
        b = integrate(p, inputs, sim, dt=0.1)["G"].to_numpy()
        m6[p.patient_id] = float(np.max(np.abs(a - b)))
    out["M6"] = {"per_patient": m6, "pass": all(v <= 1.0 for v in m6.values())}
    # M7: glargine steady-state absorption peak / trough <= 1.6 (day 5 of daily basal)
    m7 = {}
    for p in params:
        if p.regimen not in GROUPS["insulin"]:
            continue
        inputs = _scripted(6, basal_units=p.basal_units_per_day)
        inputs.carbs_eaten_g[:] = 0.0
        ra = _exogenous(p, inputs, sim)["ra_ins"][5 * 1440 : 6 * 1440]
        m7[p.patient_id] = float(ra.max() / ra.min())
    out["M7"] = {"per_patient": m7, "pass": all(v <= 1.6 for v in m7.values())}
    out["M8"] = {"per_patient": guard_hits, "pass": all(v == 0 for v in guard_hits.values())}
    return out


def m6_with_si_multiplier(p: PatientParams, sim: SimConfig, si_mult: np.ndarray) -> float:
    """M6's rule (max |dG| over 3 days of the scripted inputs, default step vs dt = 0.1) with
    A1's per-minute SI multiplier applied (the first 3 days of ``si_mult``), at the step the
    emitted patient uses. Report-only diagnostic (v2.0/simulator-hypo-fidelity A1 probe); the
    registered M6 above is unchanged."""
    from cgm.sim.cohort import patient_substeps
    from cgm.sim.dynamics import _simulate

    inputs = _scripted(3, p.basal_units_per_day, p.icr_g_per_u if p.icr_g_per_u else 0.0)
    mult = np.asarray(si_mult[: 3 * 1440], dtype=float)
    step = sim.dt_min / patient_substeps(p, sim)
    a, _ = _simulate(p, inputs, sim, step, None, None, si_mult=mult)
    b, _ = _simulate(p, inputs, sim, 0.1, None, None, si_mult=mult)
    return float(np.max(np.abs(a["G"] - b["G"])))


# ---------------------------------------------------------------------- IOB, AGP


def _quantiles(values: pd.Series, by: pd.Series, qs: list[float]) -> pd.DataFrame:
    grouped = values.groupby(by)
    return pd.DataFrame({q: grouped.quantile(q) for q in qs})


def iob_by_hour(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Median and IQR of the existing insulin_on_board feature by hour of day."""
    feats = on_board_features(frame.copy(), cfg.features, cfg.data.sampling_minutes)
    hour = feats[schema.TIME_OF_DAY_MIN] // 60
    q = _quantiles(feats["insulin_on_board"], hour, [0.25, 0.5, 0.75])
    q.columns = ["p25", "median", "p75"]
    q.index.name = "hour"
    return q


def agp_figure(frame: pd.DataFrame, regimens: dict[str, str], path: Path, preset: str) -> None:
    """AGP (5/25/50/75/95th percentiles by time of day, 30-min bins) of the simulated
    cohort, one panel per regimen group. Simulated data only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    band_outer, band_inner, line = "#cce3fd", "#84b9f3", "#1757ac"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, dpi=150)
    for ax, (group, regs) in zip(axes, GROUPS.items(), strict=True):
        ids = [pid for pid, r in regimens.items() if r in regs]
        sub = frame[frame[schema.PATIENT_ID].isin(ids) & frame[schema.GLUCOSE].notna()]
        b = sub[schema.TIME_OF_DAY_MIN] // 30
        q = _quantiles(sub[schema.GLUCOSE], b, [0.05, 0.25, 0.5, 0.75, 0.95])
        x = (q.index.to_numpy() * 30 + 15) / 60
        ax.fill_between(x, q[0.05], q[0.95], color=band_outer, linewidth=0, label="5–95th")
        ax.fill_between(x, q[0.25], q[0.75], color=band_inner, linewidth=0, label="25–75th")
        ax.plot(x, q[0.5], color=line, linewidth=2, label="median")
        for y in (70, 180):
            ax.axhline(y, color=axis, linewidth=1, linestyle="--", zorder=0)
        ax.set_title(
            f"{group.replace('_', '-')} (n = {len(ids)})", color=ink, fontsize=10, loc="left"
        )
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlabel("time of day (h)", color=ink2, fontsize=9)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(axis)
        ax.tick_params(colors=ink2, labelsize=8)
    axes[0].set_ylabel("CGM glucose (mg/dL)", color=ink2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=3, labelcolor=ink2
    )
    fig.suptitle(
        f"Simulated T2DM cohort ({preset} preset, 90 days): AGP. Simulated data, not patients.",
        color=ink,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------- report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def cohort_params(sim: SimConfig, md: dict) -> dict[str, PatientParams]:
    """Each patient's drawn params from the cohort metadata, under the cohort's own seed
    purpose (EMIT for metadata written before the purpose was recorded)."""
    purpose = md.get("purpose", EMIT)
    return {
        p["patient_id"]: draw_params(sim, p["k"], md["seed"], regimen=p["regimen"], purpose=purpose)
        for p in md["patients"]
    }


def fidelity_report(
    cfg: Config, result: SimResult, out_dir: Path, bristol: pd.DataFrame | None = None
) -> dict:
    """Write ``out_dir/fidelity.json`` (+ AGP and IOB figures) and return the aggregates."""
    sim = cfg.sim
    assert sim is not None
    md = result.metadata
    params = cohort_params(sim, md)
    regimens = {pid: p.regimen for pid, p in params.items()}
    per = patient_summaries(result.frame, cfg)
    per["regimen"] = per["patient_id"].map(regimens)
    mard = _mard(result.frame, result.truth)
    report = {
        "preset": md["preset"],
        "note": "simulated data; validates the pipeline, not clinical skill",
        "regimen_counts": md["regimen_counts"],
        "knobs": md["knobs"],
        "calibration": md.get("calibration"),
        "basal_capped": md.get("basal_capped"),
        "euler_substeps": {p["patient_id"]: p.get("euler_substeps", 1) for p in md["patients"]},
        "per_patient": per.to_dict(orient="records"),
        "card": population_card(per, mard),
        "mechanistic": mechanistic_checks(
            list(params.values()), sim, {p["patient_id"]: p["guard_hits"] for p in md["patients"]}
        ),
        "events": event_causes(result, params, cfg),
        "near_threshold": near_threshold(result, regimens),
    }
    iob_sim = iob_by_hour(result.frame, cfg)
    ins_ids = [pid for pid, r in regimens.items() if r in GROUPS["insulin"]]
    iob_ins = iob_by_hour(result.frame[result.frame[schema.PATIENT_ID].isin(ins_ids)], cfg)
    report["iob_by_hour"] = {
        "sim_all": iob_sim.reset_index().to_dict(orient="records"),
        "sim_insulin": iob_ins.reset_index().to_dict(orient="records"),
    }
    if bristol is not None:
        bper = patient_summaries(bristol, cfg)
        report["bristol"] = {
            "per_rate_median": {
                int(rate): sub.drop(columns=["patient_id"]).median(numeric_only=True).to_dict()
                for rate, sub in bper.groupby("sampling_min")
            },
            "all_median": bper.drop(columns=["patient_id"]).median(numeric_only=True).to_dict(),
            "n_patients": len(bper),
        }
        report["iob_by_hour"]["bristol"] = (
            iob_by_hour(bristol, cfg).reset_index().to_dict(orient="records")
        )
    sim_rate = {
        int(rate): sub.drop(columns=["patient_id", "regimen"]).median(numeric_only=True).to_dict()
        for rate, sub in per.groupby("sampling_min")
    }
    report["sim_per_rate_median"] = sim_rate
    out_dir.mkdir(parents=True, exist_ok=True)
    agp_figure(result.frame, regimens, out_dir / AGP_PATH_NAME, md["preset"])
    report = _jsonable(report)
    (out_dir / "fidelity.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


# ---------------------------------------------------------------------- pipeline smoke


def split_level_summary(cfg: Config) -> list[dict]:
    """Per split block (fit, later period, val, unseen test): rows, label prevalence per
    horizon for l0 / l1 / l2 and CGM event counts, on the config's processed data with the
    pipeline's own split and labels. l2 rows use the same label rule at ``level2_mgdl``
    (a scratch copy; the configured labels are not changed); l1 = l0 and not l2. A head
    whose block has fewer than ``level_min_test_events`` events is flagged ``too_few``."""
    from cgm.data.splits import FIT, HOLDOUT, TEST, TRAIN, VAL, assign_splits
    from cgm.labels import label_column, make_labels
    from cgm.pipeline import load_stitched

    min_events = cfg.battery.verdict.level_min_test_events if cfg.battery else 10
    df = assign_splits(load_stitched(cfg), cfg.split, cfg.run.seed)
    l0 = make_labels(df, cfg.labels, cfg.data.sampling_minutes)
    lab2 = cfg.labels.model_copy(update={"hypo_threshold_mgdl": cfg.labels.level2_mgdl})
    l2 = make_labels(df, lab2, cfg.data.sampling_minutes)
    blocks = {
        "fit": (df[schema.SPLIT] == TRAIN) & (df[schema.PERIOD] == FIT),
        "later_period": (df[schema.SPLIT] == TRAIN) & (df[schema.PERIOD] == HOLDOUT),
        "val": df[schema.SPLIT] == VAL,
        "unseen_test": df[schema.SPLIT] == TEST,
    }
    sep = cfg.eval.alarm.event_separation_min
    out = []
    for name, mask in blocks.items():
        part = df[mask]
        row: dict = {
            "block": name,
            "patients": sorted(part[schema.PATIENT_ID].unique().tolist()),
            "rows": int(len(part)),
        }
        if part.empty:
            out.append(row)
            continue
        counts = hypo_level_counts(
            part, cfg.labels.hypo_threshold_mgdl, cfg.labels.level2_mgdl, sep
        )
        row["events"] = {
            "l0": counts["l0_events"],
            "l1": counts["l1_events"],
            "l2": counts["l2_events"],
        }
        row["too_few_events"] = {k: v < min_events for k, v in row["events"].items()}
        for h in cfg.labels.horizons_min:
            col = label_column(h)
            a = l0.loc[mask, col]
            b = l2.loc[mask, col]
            known = a.notna() & b.notna()
            y0, y2 = a[known].astype(bool), b[known].astype(bool)
            n = int(known.sum())
            row[f"{h}min"] = {
                "labelled": n,
                "l0_positive": int(y0.sum()),
                "l1_positive": int((y0 & ~y2).sum()),
                "l2_positive": int(y2.sum()),
                "l0_prevalence": float(y0.mean()) if n else None,
                "l1_prevalence": float((y0 & ~y2).mean()) if n else None,
                "l2_prevalence": float(y2.mean()) if n else None,
            }
        out.append(row)
    return out
