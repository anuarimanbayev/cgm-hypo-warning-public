"""Meal plans, dosing, logging, exercise and rescue delays -> an explicit :class:`Inputs`.

Every random behaviour is drawn day by day from its own child stream, so a longer horizon
never changes an earlier day and an input changed at T changes no draw before T. Each day
draws a fixed number of values whatever happens that day (common random numbers: the
shortfall uniform and fraction exist for every meal, so K1 only decides which apply).
"""

from __future__ import annotations

import math

import numpy as np

from cgm.config import SimConfig, SimKnobs
from cgm.sim.dynamics import SLOT_MIN, SLOTS_PER_DAY, Inputs, RescuePolicy
from cgm.sim.params import STREAM_BEHAVIOUR, STREAM_RESCUE, PatientParams, rng

MEALS = ("breakfast", "lunch", "snack", "dinner")
RAPID_DRUG, BASAL_DRUG = "rapid_analog", "glargine"
MAX_RESCUE_EPISODES_PER_DAY = 48


def _lognormal(median: float, cv: float, z: float) -> float:
    return median * math.exp(math.sqrt(math.log1p(cv * cv)) * z) if cv else median


def _slot(minute: float) -> int:
    return int(round(minute / SLOT_MIN))


def plan_inputs(
    params: PatientParams,
    sim: SimConfig,
    knobs: SimKnobs,
    day_keys: list[int],
    seq: np.random.SeedSequence,
) -> tuple[Inputs, list[dict], dict]:
    """Inputs for ``len(day_keys)`` days (day i drawn from stream key ``day_keys[i]``);
    insulin entries (slot, units, kind, drug, logged); truth tags (meals, exercise)."""
    beh, phys = sim.behaviour, sim.physiology
    k1 = knobs.intake_shortfall_p or 0.0
    days = len(day_keys)
    inputs = Inputs.empty(days)
    entries: list[dict] = []
    tags: dict = {"meals": [], "exercise": []}

    # per-patient habits
    habit = rng(seq, STREAM_BEHAVIOUR)
    shift = dict(zip(MEALS, habit.standard_normal(len(MEALS)) * beh.meal_shift_sd_min, strict=True))
    mean_carbs = {
        m: _lognormal(beh.meal_carbs_g[m], beh.carbs_cv_between, z)
        for m, z in zip(MEALS, habit.standard_normal(len(MEALS)), strict=True)
    }
    basal_time = beh.basal_time_min + habit.standard_normal() * beh.basal_shift_sd_min
    lo_f, hi_f = beh.shortfall_fraction
    lo_pre, hi_pre = beh.prebolus_min
    is_bb = params.regimen == "basal_bolus"
    has_basal = params.regimen in ("basal", "basal_bolus")
    basal_dose = float(round(params.basal_units_per_day))
    n_slots = inputs.n_slots

    def add_insulin(slot: int, units: float, kind: str, u_omit: float, u_unlog: float) -> None:
        if units <= 0 or u_omit < beh.dose_omitted_p:
            return
        logged = not u_unlog < beh.dose_unlogged_p
        if kind == "basal":
            inputs.basal_units[slot] += units
        else:
            inputs.rapid_units[slot] += units
        if logged:
            if kind == "basal" and beh.basal_log == "spread_24h":
                # pump-like log (v2.0/dataset-option, Part C): the dose is written as equal
                # 5-min amounts over the 24 h from the injection; absorption is unchanged
                stop = min(slot + SLOTS_PER_DAY, n_slots)
                inputs.insulin_logged_u[slot:stop] += units / SLOTS_PER_DAY
            else:
                inputs.insulin_logged_u[slot] += units
        entries.append(
            {
                "slot": int(slot),
                "units": float(units),
                "kind": kind,
                "drug": BASAL_DRUG if kind == "basal" else RAPID_DRUG,
                "logged": logged,
            }
        )

    for i, key in enumerate(day_keys):
        day = rng(seq, STREAM_BEHAVIOUR, key)
        z = day.standard_normal((len(MEALS), 4))  # jitter, carbs, carb-count error, gut tau
        # snack, skip, short, fraction, unlogged, unlogged-meal bolus, omit, unlog, prebolus
        u = day.random((len(MEALS), 9))
        z_basal = day.standard_normal()
        u_basal = day.random(2)
        u_ex = day.random(4)  # session?, start, duration, intensity
        base = i * SLOTS_PER_DAY
        used: set[int] = set()
        breakfast_slot = None
        for j, meal in enumerate(MEALS):
            minute = beh.meal_times_min[meal] + shift[meal] + z[j, 0] * beh.meal_jitter_sd_min
            s = min(max(_slot(minute), 0), SLOTS_PER_DAY - 1)
            while base + s in used and s < SLOTS_PER_DAY - 1:  # never two meals in one slot
                s += 1
            if meal == "breakfast":
                breakfast_slot = base + s
            if meal == "snack" and u[j, 0] >= beh.snack_p:
                continue
            if u[j, 1] < beh.meal_skip_p[meal]:
                tags["meals"].append({"slot": base + s, "meal": meal, "skipped": True})
                continue
            slot = base + s
            used.add(slot)
            planned = _lognormal(mean_carbs[meal], beh.carbs_cv_day, z[j, 1])
            short = bool(u[j, 2] < k1)
            eaten = planned * (lo_f + (hi_f - lo_f) * u[j, 3]) if short else planned
            estimate = planned * math.exp(beh.carb_error_log_mean + beh.carb_error_log_sd * z[j, 2])
            logged = not u[j, 4] < beh.meal_unlogged_p
            tau = _lognormal(phys.tau_g_min.median, phys.tau_g_min.cv, z[j, 3])
            if phys.tau_g_min.lo is not None:
                tau = max(phys.tau_g_min.lo, tau)
            if phys.tau_g_min.hi is not None:
                tau = min(phys.tau_g_min.hi, tau)
            inputs.carbs_eaten_g[slot] += eaten
            inputs.meal_tau_min[slot] = tau
            if logged:
                inputs.carbs_logged_g[slot] = float(max(1, round(estimate)))
                inputs.meal_logged[slot] = True
            if is_bb and (logged or u[j, 5] < beh.unlogged_meal_bolus_p):
                dose = round(2 * estimate / params.icr_g_per_u) / 2  # pens dial 0.5 U
                pre = lo_pre + (hi_pre - lo_pre) * u[j, 8]
                add_insulin(max(slot - _slot(pre), 0), dose, "prandial", u[j, 6], u[j, 7])
            tags["meals"].append(
                {
                    "slot": slot,
                    "meal": meal,
                    "skipped": False,
                    "planned_g": planned,
                    "eaten_g": eaten,
                    "short": short,
                    "logged": logged,
                }
            )
        if params.sulfonylurea and breakfast_slot is not None:
            inputs.su_dose[breakfast_slot] += 1.0  # taken even when breakfast is skipped
        if has_basal:
            minute = basal_time + z_basal * beh.basal_jitter_sd_min
            s = base + min(max(_slot(minute), 0), SLOTS_PER_DAY - 1)
            add_insulin(s, basal_dose, "basal", u_basal[0], u_basal[1])
        if u_ex[0] < beh.exercise_per_week / 7:
            lo_d, hi_d = beh.exercise_duration_min
            lo_i, hi_i = beh.exercise_intensity
            start = base + _slot(9 * 60 + u_ex[1] * 10 * 60)
            length = max(1, _slot(lo_d + (hi_d - lo_d) * u_ex[2]))
            intensity = lo_i + (hi_i - lo_i) * u_ex[3]
            stop = min(start + length, n_slots)
            inputs.exercise[start:stop] = intensity
            tags["exercise"].append({"slot": start, "slots": stop - start, "intensity": intensity})
    return inputs, entries, tags


def rescue_policy(
    sim: SimConfig, knobs: SimKnobs, seq: np.random.SeedSequence, days: int
) -> RescuePolicy:
    """Rescue policy with per-episode delays pre-drawn around ``knobs.rescue_delay_median_min``.
    The standard-normal and uniform draws are sequential, so a longer horizon only appends."""
    beh = sim.behaviour
    n = MAX_RESCUE_EPISODES_PER_DAY * max(days, 1)
    z = rng(seq, STREAM_RESCUE, 0).standard_normal(n)
    u = rng(seq, STREAM_RESCUE, 1).random(n)
    median = knobs.rescue_delay_median_min or 20.0
    sigma = math.sqrt(math.log1p(beh.rescue_delay_cv**2))
    return RescuePolicy(
        threshold_mgdl=beh.rescue_threshold_mgdl,
        asleep_threshold_mgdl=beh.rescue_asleep_threshold_mgdl,
        sleep_window_min=beh.sleep_window_min,
        carbs_g=beh.rescue_carbs_g,
        repeat_min=beh.rescue_repeat_min,
        delays_min=median * np.exp(sigma * z),
        logged=u < beh.rescue_logged_p,
    )
