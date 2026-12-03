"""Cohort assembly: patients -> canonical frame + metadata; truth kept in memory."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cgm.config import SimConfig, SimKnobs
from cgm.data import schema
from cgm.data.load import gap_break_slots
from cgm.sim.behaviour import plan_inputs, rescue_policy
from cgm.sim.dynamics import MIN_PER_DAY, SLOT_MIN, SLOTS_PER_DAY, Inputs, _simulate, substeps
from cgm.sim.params import (
    BURN_IN_DAY_KEY,
    EMIT,
    PatientParams,
    draw_params,
    patient_ids,
    patient_seed,
)
from cgm.sim.sensor import SensorPlan, plan_sensor, read_sensor
from cgm.sim.variability import daily_multipliers, minute_multipliers, scale_bound

PARQUET_NAME = "stitched.parquet"
METADATA_NAME = "sim_metadata.json"
EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
NOTE = (
    "Simulated T2DM data (cgm simulate). It validates the pipeline, not clinical skill; "
    "nothing derived from it is evidence about real patients."
)


@dataclass(frozen=True)
class SimResult:
    frame: pd.DataFrame  # CANONICAL_COLUMNS only
    metadata: dict  # preset, seed, knobs, calibration, regimen_counts, patients[...]
    # id -> per-minute states + inputs (run_patient); never written
    truth: dict[str, pd.DataFrame]
    tags: dict = dataclasses.field(default_factory=dict)  # id -> meal / exercise truth tags


@dataclass(frozen=True)
class PatientSetup:
    params: PatientParams
    inputs: Inputs
    sensor: SensorPlan
    insulin_entries: list[dict]
    tags: dict
    rescue_seq: object  # SeedSequence for the rescue delays
    burn_inputs: Inputs | None = None


def build_patient(
    sim: SimConfig,
    k: int,
    knobs: SimKnobs,
    *,
    days: int,
    seed: int,
    regimen: str | None = None,
    purpose: int = EMIT,
) -> PatientSetup:
    """Everything patient k needs before integration: params, inputs, sensor plan."""
    params = draw_params(sim, k, seed, regimen=regimen, purpose=purpose)
    seq = patient_seed(seed, k, purpose)
    burn = sim.burn_in_days
    burn_inputs = None
    if burn:
        keys = [BURN_IN_DAY_KEY + b for b in range(burn)]
        burn_inputs = plan_inputs(params, sim, knobs, keys, seq)[0]
    inputs, entries, tags = plan_inputs(params, sim, knobs, list(range(days)), seq)
    sensor = plan_sensor(params, sim, days, seq, burn_in_days=burn)
    return PatientSetup(
        params=params,
        inputs=inputs,
        sensor=sensor,
        insulin_entries=entries,
        tags=tags,
        rescue_seq=seq,
        burn_inputs=burn_inputs,
    )


def episode_start_days(rescue_g: np.ndarray, repeat_min: int) -> np.ndarray:
    """Day index of each rescue episode's first rescue. Inside one low episode rescues
    repeat exactly ``repeat_min`` apart; a longer gap means glucose recovered in between."""
    minutes = np.flatnonzero(rescue_g > 0)
    if minutes.size == 0:
        return minutes
    first = np.concatenate([[True], np.diff(minutes) > repeat_min])
    return minutes[first] // MIN_PER_DAY


def _trigger_day(days: np.ndarray, start: int, rule) -> int | None:  # noqa: ANN001
    """First day D >= start on which >= rule.min_episodes episodes fall in
    [max(start, D - window + 1), D]; None if the rule never fires."""
    days = np.sort(days[days >= start])
    for i in range(rule.min_episodes - 1, len(days)):
        d = int(days[i])
        lo = max(start, d - rule.window_days + 1)
        if int(((days >= lo) & (days <= d)).sum()) >= rule.min_episodes:
            return d
    return None


def si_multiplier(setup: PatientSetup, sim: SimConfig) -> np.ndarray | None:
    """A1: per-minute SI multiplier over burn-in + emitted horizon; None when off."""
    cfg = sim.physiology.si_daily
    if not cfg.enabled:
        return None
    burn = 0 if setup.burn_inputs is None else setup.burn_inputs.n_slots // SLOTS_PER_DAY
    days = setup.inputs.n_slots // SLOTS_PER_DAY
    daily = daily_multipliers(cfg, setup.rescue_seq, burn, days)
    return minute_multipliers(cfg, daily, (burn + days) * MIN_PER_DAY)


def patient_substeps(p: PatientParams, sim: SimConfig) -> int:
    """Euler substeps of an emitted patient: sized for the A1 multiplier bound when on."""
    cfg = sim.physiology.si_daily
    return substeps(p, sim, scale_bound(cfg) if cfg.enabled else 1.0)


def _deescalate(p, full, sim, step, rescue, states, hits, burn_days, si_mult=None):  # noqa: ANN001, ANN202
    """Lever 1: re-simulate after each trigger with the SU dose lowered from the next day.

    Doses are planned open-loop (c_su is superposed before integration), so the rule is
    applied by re-running the whole horizon with the changed doses; every minute before the
    changed day is identical (the dynamics are causal and rescue delays are drawn per
    episode in order). At most ``len(steps)`` extra runs."""
    rule = sim.behaviour.su_deescalation
    su = full.su_dose.copy()
    start, record = 0, []
    for dose in rule.steps:
        day = _trigger_day(
            episode_start_days(states["rescue_g"], sim.behaviour.rescue_repeat_min), start, rule
        )
        if day is None:
            break
        first_slot = (day + 1) * SLOTS_PER_DAY
        taken = np.flatnonzero(su[first_slot:] > 0) + first_slot
        su[taken] = dose
        record.append({"day": day + 1 - burn_days, "dose": dose})
        start = day + 1
        changed = dataclasses.replace(full, su_dose=su.copy())
        states, hits = _simulate(p, changed, sim, step, rescue, None, si_mult=si_mult)
    return states, hits, record


def _mode_gap(slots: np.ndarray) -> int:
    """The loader's sampling rule: the most common gap between reading slots (default 1)."""
    if len(slots) < 2:
        return 1
    gaps, counts = np.unique(np.diff(slots), return_counts=True)
    return int(gaps[np.argmax(counts)])


def run_patient(
    setup: PatientSetup, sim: SimConfig, knobs: SimKnobs, *, max_gap_minutes: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(canonical rows for this patient, per-minute truth over the emitted horizon).

    Truth columns: the integrate() states (``t_min, G, Gi, I, X, Id, Q2, C_su, E,
    rescue_g``) plus the inputs at the minute of their slot (5 * slot), 0 / NaN at other
    minutes: ``meal_g`` (meal carbs eaten), ``meal_logged`` (bool), ``rescue_logged_g`` and
    ``carbs_logged_g`` (everything written to the carb log: logged meals with their count
    error plus logged rescue carbs; NaN = no entry)."""
    p = setup.params
    inputs = setup.inputs
    burn_days = 0 if setup.burn_inputs is None else setup.burn_inputs.n_slots // SLOTS_PER_DAY
    full = inputs if setup.burn_inputs is None else Inputs.concat(setup.burn_inputs, inputs)
    days = inputs.n_slots // SLOTS_PER_DAY
    rescue = rescue_policy(sim, knobs, setup.rescue_seq, burn_days + days)
    si_mult = si_multiplier(setup, sim)
    step = sim.dt_min / patient_substeps(p, sim)
    states, hits = _simulate(p, full, sim, step, rescue, None, si_mult=si_mult)
    su_steps: list[dict] = []
    if p.sulfonylurea and sim.behaviour.su_deescalation.enabled:
        states, hits, su_steps = _deescalate(
            p, full, sim, step, rescue, states, hits, burn_days, si_mult
        )
    off = burn_days * MIN_PER_DAY
    n_min = days * MIN_PER_DAY
    truth = pd.DataFrame({name: values[off : off + n_min] for name, values in states.items()})
    truth["t_min"] = np.arange(n_min)

    at_slot = np.arange(inputs.n_slots) * SLOT_MIN
    meal_g = np.zeros(n_min)
    meal_g[at_slot] = inputs.carbs_eaten_g
    meal_logged = np.zeros(n_min, dtype=bool)
    meal_logged[at_slot] = inputs.meal_logged
    rescue_logged = truth["rescue_logged_g"].to_numpy()
    logged_meal = inputs.carbs_logged_g
    logged_rescue = rescue_logged[at_slot]
    carbs = np.where(
        np.isnan(logged_meal) & (logged_rescue == 0),
        np.nan,
        np.nan_to_num(logged_meal) + logged_rescue,
    )
    carbs_logged = np.full(n_min, np.nan)
    carbs_logged[at_slot] = carbs
    truth["meal_g"] = meal_g
    truth["meal_logged"] = meal_logged
    truth["carbs_logged_g"] = carbs_logged
    truth.attrs["guard_hits"] = hits
    truth.attrs["su_steps"] = su_steps

    glucose = read_sensor(truth["Gi"].to_numpy()[at_slot], setup.sensor, sim)
    slots = np.arange(inputs.n_slots)
    missing = np.isnan(glucose)
    breaks = gap_break_slots(slots, missing, max_gap_minutes // SLOT_MIN)
    segment = np.searchsorted(np.array(breaks, dtype=int), slots, side="right")
    sampling = _mode_gap(np.flatnonzero(~missing)) * SLOT_MIN
    n = inputs.n_slots
    frame = pd.DataFrame(
        {
            schema.PATIENT_ID: pd.array([p.patient_id] * n, dtype="str"),
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(slots * SLOT_MIN, unit="min"),
            schema.DAY_INDEX: (slots // SLOTS_PER_DAY).astype(np.int64),
            schema.SEGMENT_ID: segment.astype(np.int64),
            schema.TIME_OF_DAY_MIN: ((slots * SLOT_MIN) % MIN_PER_DAY).astype(np.int64),
            schema.SAMPLING_MIN: np.full(n, sampling, dtype=np.int64),
            schema.GLUCOSE: glucose,
            schema.INSULIN: inputs.insulin_logged_u.astype(float),
            schema.CARBS: carbs,
            schema.HEART_RATE: np.full(n, np.nan),
            schema.STEPS: np.full(n, np.nan),
            schema.CALORIES: np.full(n, np.nan),
            schema.ACTIVITY: pd.array([None] * n, dtype="str"),
        }
    )
    return frame[schema.CANONICAL_COLUMNS], truth


def _drugs(p: PatientParams) -> list[str]:
    drugs = ["metformin"] if p.metformin else []
    if p.sulfonylurea:
        drugs.append("sulfonylurea")
    if p.regimen in ("basal", "basal_bolus"):
        drugs.append("glargine")
    if p.regimen == "basal_bolus":
        drugs.append("rapid_analog")
    return drugs


def _plain(value):  # noqa: ANN001, ANN202 - JSON-safe python scalars
    if isinstance(value, np.generic):
        return value.item()
    return value


def simulate_cohort(
    sim: SimConfig,
    *,
    max_gap_minutes: int = 30,
    n_patients: int | None = None,
    days: int | None = None,
    seed: int | None = None,
    regimen: str | None = None,
    knobs: SimKnobs | None = None,
    forced_dropouts: dict[str, list[tuple[int, int]]] | None = None,
    purpose: int = EMIT,
) -> SimResult:
    """Simulate a cohort. ``knobs`` None = ``sim.knobs``; any null knob is calibrated
    first (seeds disjoint from the emitted cohort). ``regimen`` forces one regimen for every
    patient (tests). ``forced_dropouts`` maps patient id -> (start_slot, n_slots) gaps."""
    n = sim.n_patients if n_patients is None else n_patients
    days = sim.days if days is None else days
    seed = sim.seed if seed is None else seed
    knobs = sim.knobs if knobs is None else knobs
    calibration = None
    if knobs.intake_shortfall_p is None or knobs.rescue_delay_median_min is None:
        from cgm.sim.calibrate import calibrate_knobs

        calibration = calibrate_knobs(sim, seed=seed)
        knobs = SimKnobs(
            intake_shortfall_p=(
                calibration["knobs"]["intake_shortfall_p"]
                if knobs.intake_shortfall_p is None
                else knobs.intake_shortfall_p
            ),
            rescue_delay_median_min=(
                calibration["knobs"]["rescue_delay_median_min"]
                if knobs.rescue_delay_median_min is None
                else knobs.rescue_delay_median_min
            ),
        )
    frames, truth, tags, patients = [], {}, {}, []
    for k, pid in enumerate(patient_ids(n)):
        setup = build_patient(sim, k, knobs, days=days, seed=seed, regimen=regimen, purpose=purpose)
        if forced_dropouts and pid in forced_dropouts:
            setup.sensor.forced_dropouts = list(forced_dropouts[pid])
        frame, tr = run_patient(setup, sim, knobs, max_gap_minutes=max_gap_minutes)
        frames.append(frame)
        truth[pid] = tr
        tags[pid] = setup.tags
        p = setup.params
        patients.append(
            {
                "patient_id": pid,
                "k": k,
                "regimen": p.regimen,
                "drugs": _drugs(p),
                "sampling_min": int(frame[schema.SAMPLING_MIN].iloc[0]),
                "basal_units_per_day": p.basal_units_per_day,
                "basal_capped": p.basal_capped,
                "icr_g_per_u": p.icr_g_per_u,
                "severity_redraws": p.severity_redraws,
                "guard_hits": int(tr.attrs["guard_hits"]),
                "euler_substeps": patient_substeps(p, sim),
                "rescues": int((tr["rescue_g"] > 0).sum()),
                "su_steps": tr.attrs["su_steps"],
                "insulin_entries": setup.insulin_entries,
                "params": {
                    key: _plain(v)
                    for key, v in dataclasses.asdict(p).items()
                    if key not in ("patient_id", "k", "regimen")
                },
            }
        )
    regimens = [p["regimen"] for p in patients]
    metadata = {
        "note": NOTE,
        "preset": sim.preset,
        "seed": seed,
        "purpose": purpose,
        "n_patients": n,
        "days": days,
        "burn_in_days": sim.burn_in_days,
        "dt_min": sim.dt_min,
        "max_gap_minutes": max_gap_minutes,
        "knobs": knobs.model_dump(),
        "calibration": calibration,
        "regimen_counts": {r: regimens.count(r) for r in sorted(set(regimens))},
        "severity_redraws": sum(p["severity_redraws"] for p in patients),
        "basal_capped": sum(bool(p["basal_capped"]) for p in patients),
        "su_deescalated": sum(bool(p["su_steps"]) for p in patients),
        "patients": patients,
    }
    frame = pd.concat(frames, ignore_index=True)
    return SimResult(frame=frame, metadata=metadata, truth=truth, tags=tags)


def write_cohort(result: SimResult, out_dir: Path) -> Path:
    """Write ``out_dir/stitched.parquet`` and ``out_dir/sim_metadata.json`` (nothing else);
    return the parquet path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / PARQUET_NAME
    result.frame.to_parquet(path, index=False)
    (out_dir / METADATA_NAME).write_text(json.dumps(result.metadata, indent=2, sort_keys=True))
    return path
