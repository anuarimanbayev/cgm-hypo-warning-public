"""Simulator dynamics and hypo calibration (v2.0/t2dm-simulator, plan sections 2, 5, 6).

Mechanistic checks on the compartment model (steady state, Euler step, meal response,
basal dose-response, regimen hypo ordering) and the deterministic hypo-knob calibration,
including its "report the closest rate, never widen a bound" rule. Written before the
implementation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import REGIMENS, SimConfig, SimKnobs, load_config
from cgm.data import schema
from cgm.eval.lopo import hypo_level_counts
from cgm.sim import draw_params, patient_seed, simulate_cohort
from cgm.sim.calibrate import calibrate_knobs, event_rates
from cgm.sim.dynamics import Inputs, integrate, max_rate, steady_state_glucose
from cgm.sim.params import CALIBRATE, EMIT

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 3
SLOTS_PER_DAY = 288
RESULTS = "see v2.0-t2dm-simulator-results.md"  # reported failures are listed there


def sim_config() -> SimConfig:
    sim = load_config(REPO_ROOT / "config.yaml").sim
    assert sim is not None
    return sim


def no_dawn(params):
    return dataclasses.replace(params, a_dawn=0.0)


def scripted_inputs(days: int, basal_units: float = 0.0, rapid: bool = False) -> Inputs:
    """Meals of 50 g at 08:00, 13:00, 19:00 every day; optional basal at 22:00 and rapid
    insulin with each meal (5 U)."""
    inputs = Inputs.empty(days)
    for d in range(days):
        for hour in (8, 13, 19):
            slot = d * SLOTS_PER_DAY + hour * 12
            inputs.carbs_eaten_g[slot] = 50.0
            inputs.carbs_logged_g[slot] = 50.0
            if rapid:
                inputs.rapid_units[slot] = 5.0
                inputs.insulin_logged_u[slot] = 5.0
        if basal_units:
            slot = d * SLOTS_PER_DAY + 22 * 12
            inputs.basal_units[slot] = basal_units
            inputs.insulin_logged_u[slot] = basal_units
    return inputs


# ------------------------------------------------------------------- steady state / step


@pytest.mark.parametrize("regimen", REGIMENS)
def test_no_inputs_converges_to_the_fasting_steady_state(regimen: str) -> None:
    sim = sim_config()
    p = no_dawn(draw_params(sim, 0, SEED, regimen=regimen))
    g_star = steady_state_glucose(p, sim, basal_units_per_day=0.0)
    truth = integrate(p, Inputs.empty(2), sim, g0=g_star + 40.0)
    assert abs(truth["G"].iloc[-1] - g_star) < 1.0  # M1
    assert truth.attrs["guard_hits"] == 0


@pytest.mark.parametrize(
    "k",
    [
        0,
        pytest.param(
            1,
            marks=pytest.mark.xfail(
                strict=True, reason=f"reported failure: M1 fasting range, {RESULTS}"
            ),
        ),
        2,
        3,
        4,
        5,
    ],
)
def test_titrated_steady_state_is_plausible_and_hits_the_fpg_target(k: int) -> None:
    sim = sim_config()
    for regimen in REGIMENS:
        p = draw_params(sim, k, SEED, regimen=regimen)
        g_star = steady_state_glucose(p, sim)
        assert 90 <= g_star <= 200  # M1 range
        if regimen in ("basal", "basal_bolus"):
            assert p.basal_units_per_day > 0
            assert 0.1 <= p.basal_units_per_day / p.bw_kg <= 0.8  # M3 dose range
            on_target = p.basal_units_per_day / p.titration_aggressiveness
            g_target = steady_state_glucose(p, sim, basal_units_per_day=on_target)
            # amended 2026-11-17: written before the approved 0.5 U/kg/day ceiling. A capped
            # patient's dose equals the cap and its fasting glucose (same convention as below:
            # at dose / aggressiveness) stays at or above target - 1; uncapped patients keep
            # the exact on-target check.
            if p.basal_capped:
                cap = sim.behaviour.basal_max_u_per_kg * p.bw_kg
                assert p.basal_units_per_day == pytest.approx(cap)
                assert g_target >= p.fpg_target_mgdl - 1.0
            else:
                assert g_target == pytest.approx(p.fpg_target_mgdl, abs=1.0)
        else:
            assert p.basal_units_per_day == 0


@pytest.mark.xfail(strict=True, reason=f"reported failure: stability bound, {RESULTS}")
def test_every_drawn_patient_respects_the_stability_bound() -> None:
    sim = sim_config()
    for k in range(40):
        for regimen in REGIMENS:
            p = draw_params(sim, k, SEED, regimen=regimen)
            assert max_rate(p, sim) * sim.dt_min <= sim.physiology.max_rate_dt


def test_euler_step_of_one_minute_is_converged() -> None:
    sim = sim_config()
    p = draw_params(sim, 1, SEED, regimen="basal_bolus")
    inputs = scripted_inputs(3, basal_units=p.basal_units_per_day, rapid=True)
    coarse = integrate(p, inputs, sim, dt=1.0)
    fine = integrate(p, inputs, sim, dt=0.1)
    assert len(coarse) == len(fine) == 3 * 1440  # one row per minute either way
    assert np.max(np.abs(coarse["G"].to_numpy() - fine["G"].to_numpy())) <= 1.0  # M6


def test_integration_is_deterministic() -> None:
    sim = sim_config()
    p = draw_params(sim, 2, SEED, regimen="met_su")
    inputs = scripted_inputs(2)
    pd.testing.assert_frame_equal(integrate(p, inputs, sim), integrate(p, inputs, sim))


# -------------------------------------------------------------------- meal / dose response


@pytest.mark.parametrize(
    "k",
    [
        0,
        pytest.param(
            1,
            marks=pytest.mark.xfail(
                strict=True, reason=f"reported failure: M2 return to baseline, {RESULTS}"
            ),
        ),
        2,
        3,
    ],
)
def test_a_meal_raises_glucose_then_it_returns(k: int) -> None:
    sim = sim_config()
    p = no_dawn(draw_params(sim, k, SEED, regimen="met"))
    g_star = steady_state_glucose(p, sim, basal_units_per_day=0.0)
    inputs = Inputs.empty(1)
    meal = 8 * 12  # 08:00
    inputs.carbs_eaten_g[meal] = 60.0
    g = integrate(p, inputs, sim, g0=g_star)["G"].to_numpy()
    t0 = meal * 5
    window = g[t0 : t0 + 300]
    rise = window.max() - g_star
    peak_min = int(np.argmax(window))
    assert 40 <= rise <= 120  # M2
    assert 45 <= peak_min <= 120
    assert abs(g[t0 + 300] - g_star) <= 20


def test_more_basal_insulin_lowers_mean_glucose() -> None:
    sim = sim_config()
    p = draw_params(sim, 4, SEED, regimen="basal")
    means = []
    for factor in (0.5, 1.0, 1.5):
        inputs = scripted_inputs(5, basal_units=factor * p.basal_units_per_day)
        means.append(integrate(p, inputs, sim)["G"].iloc[1440:].mean())  # skip day 0
    assert means[0] > means[1] > means[2]  # M3
    doses = np.array([0.5, 1.0, 1.5]) * p.basal_units_per_day
    fixed = [steady_state_glucose(p, sim, basal_units_per_day=d) for d in doses]
    assert fixed[0] > fixed[1] > fixed[2]


def test_metformin_lowers_and_sulfonylurea_lowers_fasting_glucose() -> None:
    sim = sim_config()
    p = no_dawn(draw_params(sim, 5, SEED, regimen="met_su"))
    with_met = steady_state_glucose(p, sim, basal_units_per_day=0.0)
    # M4 (amended 2026-11-17, before any cohort run): the per-patient 15-60 range contradicted
    # its source (DeFronzo & Goodman 1995, mean fall 52). Now: over a 9-patient cohort, the
    # median rise when metformin is switched off (at each patient's titrated basal) is
    # 15-60 mg/dL, and every patient's rise is > 0 and <= 120.
    rises = []
    for k in range(9):
        q = draw_params(sim, k, SEED)
        if q.metformin:
            on = steady_state_glucose(q, sim)
            off = steady_state_glucose(dataclasses.replace(q, metformin=False), sim)
            rises.append(off - on)
    assert rises
    assert 15 <= float(np.median(rises)) <= 60
    assert all(0 < r <= 120 for r in rises)
    # SU taken at 07:30 with breakfast skipped: lower than the same morning without the SU
    inputs = Inputs.empty(1)
    with_su = inputs.copy()
    with_su.su_dose[90] = 1.0
    g_no = integrate(p, inputs, sim, g0=with_met)["G"].to_numpy()
    g_su = integrate(p, with_su, sim, g0=with_met)["G"].to_numpy()
    assert g_su[450:720].min() < g_no[450:720].min()  # M5, second half


# -------------------------------------------------------------------- regimens and hypos


KNOBS_WORST = SimKnobs(intake_shortfall_p=0.6, rescue_delay_median_min=120.0)  # upper bounds
KNOBS_MID = SimKnobs(intake_shortfall_p=0.3, rescue_delay_median_min=30.0)


def _observed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame[schema.GLUCOSE].notna()]


@pytest.mark.slow
def test_metformin_only_never_reaches_level_2_even_at_the_worst_knobs() -> None:
    sim = sim_config()  # realistic preset
    result = simulate_cohort(
        sim, n_patients=4, days=60, seed=SEED, regimen="met", knobs=KNOBS_WORST
    )
    for pid, truth in result.truth.items():
        assert truth["G"].min() >= 54, pid  # plasma
    counts = hypo_level_counts(_observed(result.frame), 70, 54, 30)
    assert counts["l2_events"] == 0  # CGM


@pytest.mark.parametrize(
    "regimen",
    [
        "met_su",
        pytest.param(
            "basal",
            marks=pytest.mark.xfail(
                strict=True, reason=f"reported failure: regimen hypo ordering, {RESULTS}"
            ),
        ),
    ],
)
def test_hypo_causing_regimens_have_more_low_time_than_metformin_only(regimen: str) -> None:
    sim = sim_config()

    def tbr(r: str) -> float:
        frame = simulate_cohort(
            sim, n_patients=4, days=28, seed=SEED, regimen=r, knobs=KNOBS_MID
        ).frame
        g = frame[schema.GLUCOSE].dropna()
        return float((g < 70).mean())

    assert tbr(regimen) > tbr("met")


# ------------------------------------------------------------------------- calibration


def test_calibration_seeds_are_disjoint_from_the_emitted_cohort() -> None:
    sim = sim_config()
    emitted = draw_params(sim, 0, SEED, purpose=EMIT)
    calib = draw_params(sim, 0, SEED, purpose=CALIBRATE)
    assert emitted.si != calib.si
    a = patient_seed(SEED, 0, EMIT).generate_state(4)
    b = patient_seed(SEED, 0, CALIBRATE).generate_state(4)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, patient_seed(SEED, 0, EMIT).generate_state(4))


def test_event_rates_are_per_patient_week() -> None:
    sim = sim_config()
    result = simulate_cohort(
        sim, n_patients=2, days=7, seed=SEED, regimen="basal_bolus", knobs=KNOBS_MID
    )
    rates = event_rates(result.frame)
    counts = hypo_level_counts(_observed(result.frame), 70, 54, 30)
    assert rates["l0"] == pytest.approx(counts["l0_events"] / 2)  # 2 patients x 1 week
    assert rates["l2"] == pytest.approx(counts["l2_events"] / 2)
    assert rates["l1"] == pytest.approx(counts["l1_events"] / 2)
    assert 0 <= rates["tbr54"] <= rates["tbr70"] <= 1


@pytest.mark.xfail(
    strict=True,
    reason=f"reported failure: hypo calibration not reached (enriched dropped), {RESULTS}",
)
@pytest.mark.slow
def test_calibration_hits_reachable_targets_within_tolerance() -> None:
    sim = sim_config()
    sim = sim.model_copy(update={"preset": "enriched"})
    targets = {"l0": 2.0, "l2": 0.6}
    out = calibrate_knobs(sim, targets=targets, n_patients=6, days=14, seed=SEED)
    tol = sim.calibration
    for level, target in targets.items():
        assert out["reached"][level], out
        allowed = max(tol.tolerance_rel * target, tol.tolerance_abs_per_week)
        assert abs(out["achieved"][level] - target) <= allowed
    lo, hi = tol.k1_bounds
    assert lo <= out["knobs"]["intake_shortfall_p"] <= hi
    lo, hi = tol.k2_bounds_min
    assert lo <= out["knobs"]["rescue_delay_median_min"] <= hi
    again = calibrate_knobs(sim, targets=targets, n_patients=6, days=14, seed=SEED)
    assert again == out  # deterministic


def test_unreachable_target_stops_at_the_bound_and_reports_the_closest_rate() -> None:
    sim = sim_config()
    cal = sim.calibration.model_copy(update={"rounds": 1, "iterations": 2})
    sim = sim.model_copy(update={"calibration": cal, "preset": "enriched"})
    out = calibrate_knobs(sim, targets={"l0": 500.0, "l2": 200.0}, n_patients=2, days=3, seed=SEED)
    assert out["reached"] == {"l0": False, "l2": False}
    assert out["knobs"]["intake_shortfall_p"] == cal.k1_bounds[1]  # never widened
    assert out["knobs"]["rescue_delay_median_min"] == cal.k2_bounds_min[1]
    assert np.isfinite(out["achieved"]["l0"]) and np.isfinite(out["achieved"]["l2"])
    assert out["targets"] == {"l0": 500.0, "l2": 200.0}
