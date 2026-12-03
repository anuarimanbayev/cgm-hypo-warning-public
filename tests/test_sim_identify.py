"""Identification pass (docs/plans/v2.0-t2dm-simulator-identification.md).

Pre-registration tests, written against stubs before the implementation: the config holds
the pre-registered target table exactly; the fitting cohort's seeds are disjoint from the
emitted and calibration cohorts; the loss covers the train targets only (C1 is held out);
E1 applies its fasting-glucose window and counts the excluded; E3 reports frozen and free
secretion side by side; a broken stability bound gives loss +inf; the fit is deterministic.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from cgm.config import SimConfig, load_config
from cgm.sim import draw_params, patient_seed
from cgm.sim.dynamics import Inputs, integrate, steady_state_glucose, untreated_state
from cgm.sim.identify import (
    E1_KEYS,
    E2_KEYS,
    E3_KEYS,
    TARGET_METRIC,
    evaluate,
    fit,
    identification_cohort,
    loss,
    residual,
    run_e1,
    run_e2,
    run_e3,
)
from cgm.sim.params import CALIBRATE, EMIT, IDENTIFY

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 3

# The pre-registered table (identification plan, section 1, with review change 1:
# C1 is holdout). (value, sigma, scale, role, experiment)
PREREGISTERED = {
    "B1": (162, 0.10, "log", "train", "E1"),
    "B2": (84, 0.10, "log", "train", "E1"),
    "B3": (6.5, 0.20, "log", "train", "E1"),
    "B4": (156, 16, "linear", "train", "E1"),
    "B5": (0.27, 0.05, "linear", "train", "E1"),
    "B6": (45.9, 4.6, "linear", "train", "E1"),
    "B7": (9.8, 0.25, "log", "train", "E1"),
    "R1": (0.0059, 0.15, "log", "train", "E2"),
    "C1": (1800, 0.35, "log", "holdout", "E3"),
}
THETA_BOUNDS = {
    "s_si": (1.0, 0.5, 4.0),
    "i_max": (100, 50, 300),
    "k_beta": (150, 100, 400),
    "tau_y": (15, 5, 120),
    "vg": (1.6, 1.2, 4.0),
}
TRAIN = {"B1", "B2", "B3", "B4", "B5", "B6", "B7", "R1"}


def sim_config(n_per_regimen: int | None = None) -> SimConfig:
    sim = load_config(REPO_ROOT / "config.yaml").sim
    assert sim is not None and sim.identification is not None
    if n_per_regimen is not None:
        ident = sim.identification.model_copy(update={"n_per_regimen": n_per_regimen})
        sim = sim.model_copy(update={"identification": ident})
    return sim


def start_theta(sim: SimConfig) -> dict[str, float]:
    return {k: b.start for k, b in sim.identification.theta.items()}


# -------------------------------------------------------------------- pre-registration


def test_config_targets_equal_the_preregistered_table() -> None:
    ident = sim_config().identification
    assert set(ident.targets) == set(PREREGISTERED)
    for name, (value, sigma, scale, role, experiment) in PREREGISTERED.items():
        t = ident.targets[name]
        assert (t.value, t.sigma, t.scale, t.role, t.experiment) == (
            value,
            sigma,
            scale,
            role,
            experiment,
        ), name
    assert {k: (b.start, b.lo, b.hi) for k, b in ident.theta.items()} == THETA_BOUNDS
    assert ident.n_per_regimen == 12
    assert set(TARGET_METRIC) == set(PREREGISTERED)


def test_c1_is_held_out_and_the_loss_targets_are_b1_to_b7_and_r1() -> None:
    ident = sim_config().identification
    assert {k for k, t in ident.targets.items() if t.role == "train"} == TRAIN
    assert ident.targets["C1"].role == "holdout"


def test_e1_window_is_basu_mean_plus_minus_one_sd_derived_from_the_sem() -> None:
    window = sim_config().identification.e1_fpg_window
    sd = 0.7 * math.sqrt(14) * 18.0182  # Basu 2009: 9.1 +- 0.7 mmol/L, SEM, n = 14
    assert window.mean_mgdl == pytest.approx(9.1 * 18.0182, abs=0.05)
    assert window.sd_mgdl == pytest.approx(sd, abs=0.05)
    assert "derived from SEM" in window.label
    assert sim_config().identification.vg_structural_above == 2.5


def test_identify_seeds_are_disjoint_from_emitted_and_calibration() -> None:
    assert len({EMIT, CALIBRATE, IDENTIFY}) == 3
    states = [patient_seed(SEED, 0, p).generate_state(4) for p in (EMIT, CALIBRATE, IDENTIFY)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not np.array_equal(states[i], states[j])
    sim = sim_config()
    emitted = draw_params(sim, 0, SEED, regimen="met", purpose=EMIT)
    ident = draw_params(sim, 0, SEED, regimen="met", purpose=IDENTIFY)
    assert emitted.si != ident.si


# --------------------------------------------------------------------- residuals, loss


def test_residuals_are_log_or_linear_over_sigma() -> None:
    targets = sim_config().identification.targets
    assert residual(162 * math.e, targets["B1"]) == pytest.approx(1 / 0.10)
    assert residual(156 + 32, targets["B4"]) == pytest.approx(2.0)
    assert residual(1800, targets["C1"]) == pytest.approx(0.0)


def test_loss_is_the_sum_of_squares_over_train_targets_only() -> None:
    targets = sim_config().identification.targets
    res = {name: 0.5 * (i + 1) for i, name in enumerate(PREREGISTERED)}
    expected = sum(r * r for name, r in res.items() if name in TRAIN)
    assert loss(res, targets) == pytest.approx(expected)
    moved = dict(res, C1=-35.0)
    assert loss(moved, targets) == loss(res, targets)


# -------------------------------------------------------------------------- experiments


def test_e1_returns_finite_metrics_on_a_two_patient_cohort() -> None:
    sim = sim_config(n_per_regimen=1)
    cohort = identification_cohort(sim, "E1")
    assert len(cohort) == 2
    assert {p.regimen for p in cohort} == {"met", "met_su"}
    assert not any(p.metformin or p.sulfonylurea or p.a_dawn for p in cohort)
    window = sim.identification.e1_fpg_window
    inside = [
        dataclasses.replace(p, g_untreated=window.mean_mgdl) for p in cohort
    ]  # both included whatever was drawn
    inside = [dataclasses.replace(p, **untreated_state(p, sim)) for p in inside]
    out = run_e1(inside, sim)
    assert set(out) == set(E1_KEYS)
    assert all(math.isfinite(v) for v in out.values())
    assert out["n_included"] == 2 and out["n_excluded"] == 0
    assert out["mean_fasting_glucose_mgdl"] == pytest.approx(window.mean_mgdl, abs=1.0)


def test_e1_excludes_patients_outside_the_fasting_window_and_counts_them() -> None:
    sim = sim_config(n_per_regimen=1)
    window = sim.identification.e1_fpg_window
    kept, dropped = identification_cohort(sim, "E1")
    kept = dataclasses.replace(kept, g_untreated=window.mean_mgdl)
    dropped = dataclasses.replace(dropped, g_untreated=window.hi + 10)
    cohort = [dataclasses.replace(p, **untreated_state(p, sim)) for p in (kept, dropped)]
    out = run_e1(cohort, sim)
    assert out["n_included"] == 1
    assert out["n_excluded"] == 1
    assert out["mean_fasting_glucose_mgdl"] == pytest.approx(window.mean_mgdl, abs=1.0)


def test_e2_returns_finite_metrics_on_a_two_patient_cohort() -> None:
    sim = sim_config(n_per_regimen=1)
    cohort = identification_cohort(sim, "E2")
    assert {p.regimen for p in cohort} == {"basal", "basal_bolus"}
    out = run_e2(cohort, sim)
    assert set(out) == set(E2_KEYS)
    assert out["n_included"] + out["n_excluded"] == 2
    if out["n_included"]:
        assert math.isfinite(out["dose_per_mgdl"]) and out["dose_per_mgdl"] > 0


def test_e3_reports_free_and_frozen_secretion_side_by_side() -> None:
    sim = sim_config(n_per_regimen=2)
    cohort = identification_cohort(sim, "E3")
    assert len(cohort) == 2 and {p.regimen for p in cohort} == {"basal_bolus"}
    out = run_e3(cohort, sim)
    assert set(out) == set(E3_KEYS)
    assert out["n"] == 2
    for key in ("drop_x_tdd_free", "drop_x_tdd_frozen"):
        assert math.isfinite(out[key]) and out[key] > 0


def test_frozen_secretion_holds_plasma_insulin_after_the_freeze() -> None:
    """With no exogenous insulin, frozen secretion at the steady state holds I constant
    through a meal; free secretion lets it rise."""
    sim = sim_config()
    p = dataclasses.replace(draw_params(sim, 0, SEED, regimen="met", purpose=IDENTIFY), a_dawn=0.0)
    g_star = steady_state_glucose(p, sim, basal_units_per_day=0.0)
    inputs = Inputs.empty(1)
    inputs.carbs_eaten_g[8 * 12] = 60.0
    freeze = 8 * 60
    free = integrate(p, inputs, sim, g0=g_star)["I"].to_numpy()
    frozen = integrate(p, inputs, sim, g0=g_star, freeze_secretion_at_min=freeze)["I"].to_numpy()
    assert np.allclose(frozen[freeze:], frozen[freeze], rtol=1e-9)
    assert free[freeze : freeze + 240].max() > 1.5 * frozen[freeze]
    default = integrate(p, inputs, sim, g0=g_star, freeze_secretion_at_min=None)["I"]
    assert np.array_equal(default.to_numpy(), free)


# ------------------------------------------------------------------------ loss and fit


def test_loss_is_infinite_when_the_stability_bound_is_broken() -> None:
    sim = sim_config(n_per_regimen=1)
    theta = dict(start_theta(sim), tau_y=0.5)  # 1 / tau_y x dt = 2 > max_rate_dt
    assert evaluate(sim, theta).loss == math.inf


def test_evaluation_scores_holdout_c1_but_leaves_it_out_of_the_loss() -> None:
    sim = sim_config(n_per_regimen=1)
    ev = evaluate(sim, start_theta(sim))
    assert set(ev.residuals) == set(PREREGISTERED)
    assert ev.loss == pytest.approx(sum(ev.residuals[k] ** 2 for k in TRAIN))
    assert "drop_x_tdd_frozen" in ev.metrics


def test_a_three_evaluation_fit_is_deterministic() -> None:
    sim = sim_config(n_per_regimen=1)
    a = fit(sim, maxfev=3)
    b = fit(sim, maxfev=3)
    assert a.theta == b.theta
    assert a.loss == b.loss
    assert a.start.loss == evaluate(sim, start_theta(sim)).loss
