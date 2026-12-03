"""Identification pass: fit 5 global physiology parameters once, on a dedicated cohort.

Pre-registered in docs/plans/v2.0-t2dm-simulator-identification.md and
``sim.identification`` in config.yaml. Training targets (Basu 2009 meal, B1-B7; Riddle 2003
treat-to-target ratio, R1) enter the loss; C1 (1800 rule) is held out and scored after the
fit. The fidelity card and the M-checks are never seen by the fit.

Experiments, each on the fitting cohort (seed purpose IDENTIFY, common random numbers at
every theta):

- E1: met / met_su draws with all drugs removed and the dawn bump off, kept only if their
  untreated fasting glucose lies in ``e1_fpg_window``; 1.2 g/kg glucose at gut tau 25 min,
  6 h. Metrics are per patient, then the cohort mean.
- E2: basal / basal_bolus draws on their oral agents, baseline fasting G* >= 140; the
  constant-absorption dose bringing G* to 117, per kg per mg/dL lowered (geometric mean).
- E3: basal_bolus draws at their titrated basal; twin runs with and without 1 U rapid at
  day-1 03:00; drop x TDD (geometric mean). Also run with endogenous secretion frozen at
  its pre-dose value (report-only diagnostic).

"""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from cgm.config import IDENT_THETA, IdentTarget, SimConfig
from cgm.sim.dynamics import (
    SLOT_MIN,
    Inputs,
    egp_rate,
    integrate,
    max_rate,
    steady_state_glucose,
    titrate_basal,
)
from cgm.sim.params import IDENTIFY, PatientParams, draw_params

__all__ = [
    "IDENTIFY",
    "TARGET_METRIC",
    "E1_KEYS",
    "E2_KEYS",
    "E3_KEYS",
    "Evaluation",
    "FitResult",
    "apply_theta",
    "identification_cohort",
    "run_e1",
    "run_e2",
    "run_e3",
    "residual",
    "loss",
    "evaluate",
    "fit",
    "write_fit",
]

# which experiment metric each target is scored on
TARGET_METRIC = {
    "B1": "peak_rise_mgdl",
    "B2": "mean_increment_mgdl",
    "B3": "insulin_peak_ratio",
    "B4": "insulin_peak_min",
    "B5": "insulin_first2h_share",
    "B6": "egp_suppression_pct",
    "B7": "fasting_insulin_uu_ml",
    "R1": "dose_per_mgdl",
    "C1": "drop_x_tdd_free",
}
E1_KEYS = (
    "peak_rise_mgdl",
    "mean_increment_mgdl",
    "insulin_peak_ratio",
    "insulin_peak_min",
    "insulin_first2h_share",
    "egp_suppression_pct",
    "fasting_insulin_uu_ml",
    "mean_fasting_glucose_mgdl",
    "n_included",
    "n_excluded",
)
E2_KEYS = ("dose_per_mgdl", "mean_baseline_fpg_mgdl", "n_included", "n_excluded")
E3_KEYS = ("drop_x_tdd_free", "drop_x_tdd_frozen", "n")


@dataclass(frozen=True)
class Evaluation:
    """One loss evaluation: loss over the train targets (inf if any fitting patient breaks
    the stability bound), residuals of every target (train and holdout), raw metrics."""

    loss: float
    residuals: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FitResult:
    theta: dict[str, float]
    loss: float
    start: Evaluation
    end: Evaluation
    n_evals: int
    at_bound: dict[str, bool]
    seconds: float


EXPERIMENT_REGIMENS = {
    "E1": ("met", "met_su"),
    "E2": ("basal", "basal_bolus"),
    "E3": ("basal_bolus",),
}


def apply_theta(sim: SimConfig, theta: dict[str, float]) -> SimConfig:
    """A copy of ``sim`` with the 5 identification parameters set (absolute: s_si scales
    ``identification.si_base_by_regimen``, not the current physiology medians)."""
    ident = sim.identification
    assert ident is not None
    ph = sim.physiology
    si = {
        r: d.model_copy(update={"median": ident.si_base_by_regimen[r] * theta["s_si"]})
        for r, d in ph.si_by_regimen.items()
    }
    phys = ph.model_copy(
        update={
            "si_by_regimen": si,
            "i_max_uu_ml": float(theta["i_max"]),
            "k_beta_mgdl": float(theta["k_beta"]),
            "tau_y_min": float(theta["tau_y"]),
            "vg_dl_per_kg": ph.vg_dl_per_kg.model_copy(update={"median": float(theta["vg"])}),
        }
    )
    return sim.model_copy(update={"physiology": phys})


def _strip_drugs(p: PatientParams) -> PatientParams:
    return replace(p, metformin=False, sulfonylurea=False, a_dawn=0.0)


def identification_cohort(sim: SimConfig, experiment: str) -> list[PatientParams]:
    """The fitting cohort of one experiment (purpose IDENTIFY, k = 0..n_per_regimen-1, the
    same draws at every theta). E1 draws lose all drugs; every experiment has the dawn bump
    off. Draws over the stability bound are returned; evaluate() gives them loss +inf."""
    ident = sim.identification
    assert ident is not None
    out = []
    for regimen in EXPERIMENT_REGIMENS[experiment]:
        for k in range(ident.n_per_regimen):
            p = draw_params(sim, k, sim.seed, regimen=regimen, purpose=IDENTIFY)
            out.append(_strip_drugs(p) if experiment == "E1" else replace(p, a_dawn=0.0))
    return out


def _trapz(y: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1])))  # 1-minute grid


def _e1_patient(p: PatientParams, sim: SimConfig) -> dict[str, float]:
    ident = sim.identification
    horizon = ident.e1_hours * 60
    days = math.ceil((horizon + 1) / 1440)
    inputs = Inputs.empty(days)
    inputs.carbs_eaten_g[0] = ident.e1_glucose_g_per_kg * p.bw_kg
    inputs.meal_tau_min[0] = ident.e1_gut_tau_min
    g0 = steady_state_glucose(p, sim, 0.0)
    states = integrate(p, inputs, sim, g0=g0).iloc[: horizon + 1]
    g = states["G"].to_numpy()
    ins = states["I"].to_numpy()
    egp = egp_rate(p, sim, g, states["Id"].to_numpy())
    di = ins - ins[0]
    total = _trapz(di)
    return {
        "peak_rise_mgdl": float(g.max() - g[0]),
        "mean_increment_mgdl": _trapz(g - g[0]) / horizon,
        "insulin_peak_ratio": float(ins.max() / ins[0]),
        "insulin_peak_min": float(np.argmax(ins)),
        "insulin_first2h_share": _trapz(di[:121]) / total if total > 0 else math.nan,
        "egp_suppression_pct": float(100.0 * (1.0 - egp[:181].mean() / egp[0])),
        "fasting_insulin_uu_ml": float(ins[0]),
    }


def run_e1(cohort: list[PatientParams], sim: SimConfig) -> dict[str, float]:
    """Basu protocol on the drug-free draws inside the fasting window; cohort mean of the
    per-patient metrics (Basu reports mean +- SEM of individual values)."""
    window = sim.identification.e1_fpg_window
    kept = [p for p in cohort if window.lo <= p.g_untreated <= window.hi]
    rows = [_e1_patient(p, sim) for p in kept]
    out = {key: float(np.mean([r[key] for r in rows])) if rows else math.nan for key in E1_KEYS[:7]}
    out["mean_fasting_glucose_mgdl"] = (
        float(np.mean([p.g_untreated for p in kept])) if kept else math.nan
    )
    out["n_included"] = float(len(kept))
    out["n_excluded"] = float(len(cohort) - len(kept))
    return out


def run_e2(cohort: list[PatientParams], sim: SimConfig) -> dict[str, float]:
    """Riddle ratio: constant-absorption basal dose bringing G* from baseline (>= 140, no
    basal, drawn oral agents) to 117, per kg per mg/dL lowered; geometric mean."""
    ident = sim.identification
    target = ident.e2_target_fpg_mgdl
    ratios, baselines = [], []
    for p in cohort:
        base = steady_state_glucose(p, sim, 0.0)
        if base < ident.e2_inclusion_fpg_mgdl:
            continue
        dose = titrate_basal(replace(p, fpg_target_mgdl=target), sim)
        ratios.append(dose / p.bw_kg / (base - target))
        baselines.append(base)
    n = len(ratios)
    return {
        "dose_per_mgdl": float(np.exp(np.mean(np.log(ratios)))) if n else math.nan,
        "mean_baseline_fpg_mgdl": float(np.mean(baselines)) if n else math.nan,
        "n_included": float(n),
        "n_excluded": float(len(cohort) - n),
    }


def _e3_drop(p: PatientParams, sim: SimConfig, freeze: int | None) -> float:
    ident = sim.identification
    dose_min = ident.e3_dose_minute
    window = ident.e3_window_h * 60
    days = math.ceil((dose_min + window + 1) / 1440)
    inputs = Inputs.empty(days)
    for d in range(days):
        slot = (d * 1440 + ident.e3_basal_time_min) // SLOT_MIN
        inputs.basal_units[slot] = p.basal_units_per_day
    with_dose = inputs.copy()
    with_dose.rapid_units[dose_min // SLOT_MIN] = ident.e3_dose_u
    g_without = integrate(p, inputs, sim, freeze_secretion_at_min=freeze)["G"].to_numpy()
    g_with = integrate(p, with_dose, sim, freeze_secretion_at_min=freeze)["G"].to_numpy()
    span = slice(dose_min, dose_min + window + 1)
    return float((g_without[span] - g_with[span]).max())


def run_e3(cohort: list[PatientParams], sim: SimConfig) -> dict[str, float]:
    """Correction factor x TDD: twins with / without the rapid dose at their titrated basal,
    free secretion (C1) and secretion frozen at its pre-dose value (diagnostic)."""
    ident = sim.identification
    free, frozen = [], []
    for p in cohort:
        if p.basal_units_per_day <= 0:
            continue
        tdd = p.basal_units_per_day / sim.behaviour.basal_share_of_tdd
        free.append(_e3_drop(p, sim, None) / ident.e3_dose_u * tdd)
        frozen.append(_e3_drop(p, sim, ident.e3_dose_minute) / ident.e3_dose_u * tdd)

    def gmean(v: list[float]) -> float:
        v = [x for x in v if x > 0]
        return float(np.exp(np.mean(np.log(v)))) if v else math.nan

    return {
        "drop_x_tdd_free": gmean(free),
        "drop_x_tdd_frozen": gmean(frozen),
        "n": float(len(free)),
    }


def residual(sim_value: float, target: IdentTarget) -> float:
    """ln(sim / value) / sigma (log scale) or (sim - value) / sigma (linear); inf if the
    simulated value is missing or not positive on a log scale."""
    if not math.isfinite(sim_value):
        return math.inf
    if target.scale == "log":
        if sim_value <= 0:
            return math.inf
        return math.log(sim_value / target.value) / target.sigma
    return (sim_value - target.value) / target.sigma


def loss(residuals: dict[str, float], targets: dict[str, IdentTarget]) -> float:
    """Sum of r^2 over the role-train targets only."""
    total = 0.0
    for name, t in targets.items():
        if t.role != "train":
            continue
        r = residuals[name]
        if not math.isfinite(r):
            return math.inf
        total += r * r
    return total


def _prefixed(experiment: str, metrics: dict[str, float]) -> dict[str, float]:
    counts = {"n_included", "n_excluded", "n"}
    return {(f"{experiment.lower()}_{k}" if k in counts else k): v for k, v in metrics.items()}


def evaluate(sim: SimConfig, theta: dict[str, float]) -> Evaluation:
    """Loss, residuals and metrics at ``theta`` on the fitting cohort; loss +inf if any
    fitting patient breaks the stability bound (so the fit never needs a smaller dt)."""
    ident = sim.identification
    assert ident is not None
    fitted = apply_theta(sim, theta)
    e1 = identification_cohort(fitted, "E1")
    e2 = identification_cohort(fitted, "E2")
    bound = fitted.physiology.max_rate_dt
    if any(max_rate(p, fitted) * fitted.dt_min > bound for p in e1 + e2):
        return Evaluation(math.inf)  # pre-registered: the fit never relies on substeps
    e3 = [p for p in e2 if p.regimen == "basal_bolus"]
    metrics: dict[str, float] = {}
    metrics.update(_prefixed("E1", run_e1(e1, fitted)))
    metrics.update(_prefixed("E2", run_e2(e2, fitted)))
    metrics.update(_prefixed("E3", run_e3(e3, fitted)))
    residuals = {
        name: residual(metrics[TARGET_METRIC[name]], t) for name, t in ident.targets.items()
    }
    return Evaluation(loss(residuals, ident.targets), residuals, metrics)


def fit(sim: SimConfig, maxfev: int | None = None) -> FitResult:
    """Nelder-Mead on log theta inside the pre-registered bounds, from a fixed initial
    simplex (start, then start x (1 + simplex_step) per coordinate). No randomness: the same
    config gives the same theta and loss."""
    ident = sim.identification
    assert ident is not None
    names = list(IDENT_THETA)
    x0 = np.log([ident.theta[n].start for n in names])
    lo = np.log([ident.theta[n].lo for n in names])
    hi = np.log([ident.theta[n].hi for n in names])
    step = math.log1p(ident.simplex_step)
    simplex = np.vstack([x0] + [x0 + step * np.eye(len(names))[i] for i in range(len(names))])
    simplex = np.clip(simplex, lo, hi)
    cache: dict[tuple[float, ...], Evaluation] = {}

    def theta_of(x: np.ndarray) -> dict[str, float]:
        return {n: float(math.exp(v)) for n, v in zip(names, x, strict=True)}

    def evaluated(x: np.ndarray) -> Evaluation:
        key = tuple(float(v) for v in x)
        if key not in cache:
            cache[key] = evaluate(sim, theta_of(x))
        return cache[key]

    def objective(x: np.ndarray) -> float:
        value = evaluated(x).loss
        return value if math.isfinite(value) else 1e12

    t0 = time.perf_counter()
    # the start values themselves (exp(log(start)) can differ in the last bit)
    start = evaluate(sim, {n: ident.theta[n].start for n in names})
    cache[tuple(float(v) for v in x0)] = start
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        bounds=list(zip(lo, hi, strict=True)),
        options={
            "initial_simplex": simplex,
            "xatol": ident.xatol,
            "fatol": ident.fatol,
            "maxfev": ident.maxfev if maxfev is None else maxfev,
        },
    )
    end = evaluated(res.x)
    theta = theta_of(res.x)
    at_bound = {
        n: bool(abs(v - lo[i]) < 1e-6 or abs(v - hi[i]) < 1e-6)
        for i, (n, v) in enumerate(zip(names, res.x, strict=True))
    }
    return FitResult(
        theta=theta,
        loss=end.loss,
        start=start,
        end=end,
        n_evals=len(cache),
        at_bound=at_bound,
        seconds=time.perf_counter() - t0,
    )


VG_STRUCTURAL = "structural stand-in for the missing tissue compartment, not physiological"


def vg_reading(sim: SimConfig, vg: float) -> str:
    """The pre-registered reading of a fitted VG (review change 4)."""
    if vg > sim.identification.vg_structural_above:
        return VG_STRUCTURAL
    return "within the pre-registered bound for a physiological reading"


def write_fit(result: FitResult, sim: SimConfig, out: Path, config_path: Path) -> Path:
    """``out/fit.json`` (deterministic: theta, losses, residuals, metrics, at-bound flags,
    VG reading), ``out/runtime.json`` (seconds) and the config snapshot."""
    out.mkdir(parents=True, exist_ok=True)
    ident = sim.identification
    payload = {
        "theta": result.theta,
        "at_bound": result.at_bound,
        "loss_start": result.start.loss,
        "loss": result.loss,
        "n_evals": result.n_evals,
        "train_targets": sorted(k for k, t in ident.targets.items() if t.role == "train"),
        "holdout_targets": sorted(k for k, t in ident.targets.items() if t.role == "holdout"),
        "start": asdict(result.start),
        "end": asdict(result.end),
        "vg_reading": vg_reading(sim, result.theta["vg"]),
    }
    path = out / "fit.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (out / "runtime.json").write_text(json.dumps({"seconds": result.seconds}, indent=2) + "\n")
    shutil.copyfile(config_path, out / "config.yaml")
    return path
