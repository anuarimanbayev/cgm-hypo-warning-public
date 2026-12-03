"""Per-patient Euler substepping (v2.0/t2dm-simulator, after the identification refit).

A patient whose max_rate x dt exceeds ``physiology.max_rate_dt`` is integrated with n
substeps, n the smallest power of 2 with max_rate x dt / n <= the bound; output stays on
the 5-minute grid. Every patient under the bound keeps n = 1 and byte-identical output.
Written before the implementation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import REGIMENS, SimConfig, load_config
from cgm.sim import draw_params
from cgm.sim.dynamics import Inputs, integrate, max_rate, substeps
from cgm.sim.params import CALIBRATE, EMIT

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 3
SLOTS_PER_DAY = 288


def sim_config(preset: str = "realistic") -> SimConfig:
    sim = load_config(REPO_ROOT / "config.yaml").sim
    assert sim is not None
    return sim.model_copy(update={"preset": preset})


def scripted_inputs(days: int, basal_units: float = 0.0, rapid: bool = False) -> Inputs:
    """As in test_sim_dynamics (M6): 50 g at 08:00, 13:00, 19:00; basal at 22:00; 5 U rapid
    with each meal if ``rapid``."""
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


def expected_n(rate_dt: float, bound: float) -> int:
    n = 1
    while rate_dt / n > bound:
        n *= 2
    return n


# the draws that broke the dt = 1 bound after the refit (results doc)
BREAKING = [
    ("s02 seed 3 basal_bolus", "realistic", 1, SEED, "basal_bolus", EMIT),
    ("s10 calibration realistic", "realistic", 9, None, None, CALIBRATE),
    ("s10 calibration enriched", "enriched", 9, None, None, CALIBRATE),
]


def draw(preset: str, k: int, seed: int | None, regimen: str | None, purpose: int):
    sim = sim_config(preset)
    return sim, draw_params(sim, k, sim.seed if seed is None else seed, regimen, purpose)


@pytest.mark.parametrize("case", BREAKING, ids=[c[0] for c in BREAKING])
def test_breaking_draws_are_drawn_and_substepped(case) -> None:
    _, preset, k, seed, regimen, purpose = case
    sim, p = draw(preset, k, seed, regimen, purpose)  # no longer raises
    rate_dt = max_rate(p, sim) * sim.dt_min
    assert rate_dt > sim.physiology.max_rate_dt
    n = substeps(p, sim)
    assert n == expected_n(rate_dt, sim.physiology.max_rate_dt)
    assert n > 1 and rate_dt / n <= sim.physiology.max_rate_dt


@pytest.mark.parametrize("case", BREAKING, ids=[c[0] for c in BREAKING])
def test_substepped_run_matches_a_fine_step_within_m6(case) -> None:
    """M6's rule (max |dG| <= 1 mg/dL over 3 days) for the substepped default run."""
    _, preset, k, seed, regimen, purpose = case
    sim, p = draw(preset, k, seed, regimen, purpose)
    inputs = scripted_inputs(3, basal_units=p.basal_units_per_day, rapid=p.regimen == "basal_bolus")
    default = integrate(p, inputs, sim)  # substepped
    fine = integrate(p, inputs, sim, dt=0.1)
    assert len(default) == len(fine) == 3 * 1440  # still one row per minute
    assert np.max(np.abs(default["G"].to_numpy() - fine["G"].to_numpy())) <= 1.0


def non_breaking_draws():
    out = []
    for k in range(40):
        for regimen in REGIMENS:
            out.append(("realistic", k, SEED, regimen, EMIT))
    for preset in ("realistic", "enriched"):
        for k in range(9):
            out.append((preset, k, None, None, EMIT))
        for k in range(18):
            out.append((preset, k, None, None, CALIBRATE))
    return out


def test_every_draw_under_the_bound_keeps_one_step() -> None:
    checked = 0
    for preset, k, seed, regimen, purpose in non_breaking_draws():
        sim, p = draw(preset, k, seed, regimen, purpose)
        rate_dt = max_rate(p, sim) * sim.dt_min
        n = substeps(p, sim)
        if rate_dt <= sim.physiology.max_rate_dt:
            assert n == 1, p.patient_id
            checked += 1
        else:
            assert n == expected_n(rate_dt, sim.physiology.max_rate_dt)
    assert checked > 200


def test_a_patient_under_the_bound_integrates_byte_identically() -> None:
    sim, p = draw("realistic", 2, SEED, "met_su", EMIT)
    assert substeps(p, sim) == 1
    inputs = scripted_inputs(2)
    pd.testing.assert_frame_equal(
        integrate(p, inputs, sim), integrate(p, inputs, sim, dt=sim.dt_min), check_exact=True
    )
