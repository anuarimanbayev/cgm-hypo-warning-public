"""A1, day-to-day insulin-sensitivity variability (v2.0/simulator-hypo-fidelity, results doc
section 3.1): a per-day multiplier on SI in the insulin-action equation, ln m_d an AR(1)
with CV 0.20 and phi 0.5, days starting at 04:00, drawn from its own stream (4). Off in the
top-level sim: block; off means the baseline code path, byte for byte."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import SiDaily, SimKnobs, load_config
from cgm.sim import simulate_cohort
from cgm.sim.cohort import build_patient, patient_substeps, si_multiplier
from cgm.sim.dynamics import Inputs, _simulate, substeps
from cgm.sim.fidelity import _scripted, cohort_params, m6_with_si_multiplier
from cgm.sim.identify import evaluate
from cgm.sim.params import (
    PROBE,
    STREAM_BEHAVIOUR,
    STREAM_PARAMS,
    STREAM_RESCUE,
    STREAM_SENSOR,
    STREAM_VARIABILITY,
    draw_params,
    patient_seed,
)
from cgm.sim.variability import (
    SI_FIRST_DAY_KEY,
    daily_multipliers,
    day_keys,
    minute_multipliers,
    scale_bound,
    tail_days,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = load_config(REPO_ROOT / "config.yaml").sim
KNOBS = SimKnobs(intake_shortfall_p=0.0, rescue_delay_median_min=5.0)
A1 = SiDaily(enabled=True)


def _on(sim=BASE):  # noqa: ANN001, ANN202
    phys = sim.physiology.model_copy(update={"si_daily": A1})
    return sim.model_copy(update={"physiology": phys})


def _cohort(sim, days: int = 4, n: int = 4):  # noqa: ANN001, ANN202
    return simulate_cohort(sim, n_patients=n, days=days, seed=7, knobs=KNOBS)


# ----------------------------------------------------------------------------- config


def test_top_level_block_keeps_the_baseline() -> None:
    cfg = BASE.physiology.si_daily
    assert not cfg.enabled
    assert (cfg.cv, cfg.phi, cfg.day_start_min) == (0.20, 0.5, 240)  # pre-registered
    with pytest.raises(ValueError):
        SiDaily(phi=1.0)
    with pytest.raises(ValueError):
        SiDaily(day_start_min=1440)


def test_the_simulated_dataset_turns_a1_on() -> None:
    sim = load_config(REPO_ROOT / "config.yaml", ["dataset=sim_t2dm"]).sim
    assert sim.physiology.si_daily == A1
    # every other physiology value is the top-level baseline's
    assert sim.physiology.model_copy(update={"si_daily": SiDaily()}) == BASE.physiology


def test_the_variability_stream_is_new() -> None:
    assert STREAM_VARIABILITY not in (STREAM_PARAMS, STREAM_BEHAVIOUR, STREAM_RESCUE, STREAM_SENSOR)
    keys = day_keys(3, 5)
    assert keys[0] == SI_FIRST_DAY_KEY and len(set(keys)) == len(keys) == 9


# ------------------------------------------------------------------------ multipliers


def test_multipliers_have_the_preregistered_moments() -> None:
    seq = patient_seed(11, 0, PROBE)
    m = daily_multipliers(A1, seq, 0, 20_000)
    ln = np.log(m)
    assert m.mean() == pytest.approx(1.0, abs=0.01)
    assert m.std() / m.mean() == pytest.approx(0.20, abs=0.01)
    lag1 = np.corrcoef(ln[:-1], ln[1:])[0, 1]
    assert lag1 == pytest.approx(0.5, abs=0.03)


def test_multipliers_are_seeded_and_append_only() -> None:
    seq = patient_seed(11, 2, PROBE)
    short = daily_multipliers(A1, seq, 3, 10)
    long = daily_multipliers(A1, seq, 3, 40)
    np.testing.assert_array_equal(short, daily_multipliers(A1, patient_seed(11, 2, PROBE), 3, 10))
    np.testing.assert_array_equal(long[: len(short)], short)
    other = daily_multipliers(A1, patient_seed(11, 3, PROBE), 3, 10)
    assert not np.array_equal(other, short)


def test_the_day_starts_at_04_00() -> None:
    daily = np.array([0.5, 1.0, 2.0, 4.0])  # days -1, 0, 1, 2
    m = minute_multipliers(A1, daily, 3 * 1440)
    assert m[0] == m[239] == 0.5
    assert m[240] == m[240 + 1439] == 1.0
    assert m[240 + 1440] == 2.0 and m[-1] == 4.0


def test_substeps_are_sized_for_the_bound_and_unchanged_when_off() -> None:
    sigma = math.sqrt(math.log(1 + 0.2**2))
    assert scale_bound(A1) == pytest.approx(math.exp(-(sigma**2) / 2 + 4 * sigma))
    for k in range(6):
        p = draw_params(BASE, k, 7)
        assert patient_substeps(p, BASE) == substeps(p, BASE)
        assert patient_substeps(p, _on()) == substeps(p, BASE, scale_bound(A1))
        assert patient_substeps(p, _on()) >= substeps(p, BASE)


# ------------------------------------------------------------------------- integration


def test_a_unit_multiplier_is_the_baseline_path_byte_for_byte() -> None:
    p = draw_params(BASE, 3, 7, regimen="basal")
    inputs = Inputs.empty(2)
    inputs.basal_units[22 * 12 :: 288] = p.basal_units_per_day
    base, hits = _simulate(p, inputs, BASE, 1.0, None, None)
    ones, hits1 = _simulate(p, inputs, BASE, 1.0, None, None, si_mult=np.ones(2 * 1440))
    assert hits == hits1
    for name in base:
        np.testing.assert_array_equal(base[name], ones[name])


def test_a_larger_multiplier_lowers_glucose_through_insulin_action() -> None:
    p = draw_params(BASE, 3, 7, regimen="basal")
    inputs = Inputs.empty(2)
    inputs.basal_units[22 * 12 :: 288] = p.basal_units_per_day
    base, _ = _simulate(p, inputs, BASE, 1.0, None, None)
    up, _ = _simulate(p, inputs, BASE, 1.0, None, None, si_mult=np.full(2 * 1440, 1.3))
    assert up["X"][-1] > base["X"][-1]
    assert up["G"][-1] < base["G"][-1]
    with pytest.raises(ValueError, match="minutes"):
        _simulate(p, inputs, BASE, 1.0, None, None, si_mult=np.ones(10))


def test_off_is_the_baseline_cohort() -> None:
    off = BASE.physiology.model_copy(update={"si_daily": SiDaily(enabled=False, cv=0.5)})
    a = _cohort(BASE)
    b = _cohort(BASE.model_copy(update={"physiology": off}))
    pd.testing.assert_frame_equal(a.frame, b.frame)
    for pid in a.truth:
        pd.testing.assert_frame_equal(a.truth[pid], b.truth[pid])


def test_on_changes_only_the_physiology_trajectory() -> None:
    """Common random numbers: params, planned inputs and the sensor plan are the baseline's;
    only states downstream of insulin action differ."""
    for k in range(4):
        a = build_patient(BASE, k, KNOBS, days=4, seed=7)
        b = build_patient(_on(), k, KNOBS, days=4, seed=7)
        assert a.params == b.params
        for f in Inputs.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(a.inputs, f), getattr(b.inputs, f))
        assert a.insulin_entries == b.insulin_entries
        assert si_multiplier(a, BASE) is None
        m = si_multiplier(b, _on())
        assert m is not None and len(m) == (BASE.burn_in_days + 4) * 1440
    off, on = _cohort(BASE), _cohort(_on())
    for pid in off.truth:
        np.testing.assert_array_equal(off.truth[pid]["meal_g"], on.truth[pid]["meal_g"])
    assert any(not np.array_equal(off.truth[p]["G"], on.truth[p]["G"]) for p in off.truth)


def test_on_trajectories_are_append_only_over_days() -> None:
    """A longer horizon appends days: the first days' plasma glucose is unchanged (the
    short-circuit of results doc section 10 relies on counts growing with D)."""
    short, long = _cohort(_on(), days=3), _cohort(_on(), days=5)
    for pid in short.truth:
        n = len(short.truth[pid])
        np.testing.assert_array_equal(short.truth[pid]["G"], long.truth[pid]["G"].to_numpy()[:n])


def test_identification_targets_are_unchanged_by_a1() -> None:
    """E1-E3 are scripted experiments on integrate(), which A1 never reaches: B1-B7, R1 and
    C1 score the same with the switch on."""
    sim = BASE.model_copy(
        update={"identification": BASE.identification.model_copy(update={"n_per_regimen": 1})}
    )
    theta = {k: b.start for k, b in sim.identification.theta.items()}
    off, on = evaluate(sim, theta), evaluate(_on(sim), theta)
    assert off.residuals == on.residuals and off.metrics == on.metrics


# ------------------------------------------------------------------ probe diagnostics


def test_tail_days_counts_draws_beyond_4_sd() -> None:
    sigma = math.sqrt(math.log(1 + 0.2**2))
    mu = -(sigma**2) / 2
    daily = np.exp(mu + sigma * np.array([0.0, 4.5, -4.2, 3.9, 1.0]))
    t = tail_days(A1, daily)
    assert (t["days"], t["above"], t["below"]) == (5, 1, 1)
    assert t["max_z"] == pytest.approx(4.5) and t["max_m"] == pytest.approx(daily[1])


def test_m6_with_a_unit_multiplier_is_the_registered_m6() -> None:
    from cgm.sim.dynamics import integrate

    p = draw_params(BASE, 4, 7, regimen="basal_bolus")
    inputs = _scripted(3, p.basal_units_per_day, p.icr_g_per_u)
    a = integrate(p, inputs, BASE)["G"].to_numpy()
    b = integrate(p, inputs, BASE, dt=0.1)["G"].to_numpy()
    assert m6_with_si_multiplier(p, BASE, np.ones(5 * 1440)) == float(np.max(np.abs(a - b)))


def test_fidelity_draws_params_under_the_cohort_purpose() -> None:
    r = simulate_cohort(BASE, n_patients=3, days=2, seed=7, knobs=KNOBS, purpose=PROBE)
    params = cohort_params(BASE, r.metadata)
    for q in r.metadata["patients"]:
        assert params[q["patient_id"]] == draw_params(
            BASE, q["k"], 7, regimen=q["regimen"], purpose=PROBE
        )
        assert params[q["patient_id"]].basal_units_per_day == q["basal_units_per_day"]
