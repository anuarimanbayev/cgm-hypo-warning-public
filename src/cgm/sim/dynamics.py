"""Compartment model and fixed-step forward-Euler integration (plan section 2).

Inputs act only at 5-minute slot boundaries: the reading at slot k is taken from the state
before any input at minute 5k is applied. Integration is forward only.

The linear input compartments of the plan (two-compartment gut per meal, rapid-insulin
depot S1-S2, basal chain B1-B3, sulfonylurea A_su-C_su) are driven only by the planned
inputs, so their outputs are computed exactly by superposing each input's impulse response
(gamma kernels, Bateman function), which start at the input time and are zero there. The
nonlinear core (G, X, I, Y, E, Gi and the rescue-carb gut, whose input depends on G) is
integrated with forward Euler at ``dt``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cgm.config import SimConfig
from cgm.sim.params import PatientParams

SLOT_MIN = 5
SLOTS_PER_DAY = 288
MIN_PER_DAY = 1440
RESCUE_TAU_MIN = 20.0  # fast-carb gut time constant (assumption)
KERNEL_TAUS = 15  # an impulse response is evaluated over 15 time constants


@dataclass(frozen=True)
class Inputs:
    """Exogenous inputs on the 5-minute slot grid of the emitted horizon (one value per slot).

    carbs_eaten_g      true carbs eaten at the slot (0 = none)
    carbs_logged_g     carbs written to the log (NaN = no entry)
    rapid_units        rapid insulin taken (U)
    basal_units        basal insulin taken (U)
    insulin_logged_u   insulin written to the log (0.0 = no entry)
    su_dose            sulfonylurea doses taken (count)
    exercise           exercise intensity in [0, 1] (never logged)
    meal_tau_min       gut time constant of the meal at the slot (0 = physiology median)
    meal_logged        whether the meal at the slot was logged (truth only)
    """

    carbs_eaten_g: np.ndarray
    carbs_logged_g: np.ndarray
    rapid_units: np.ndarray
    basal_units: np.ndarray
    insulin_logged_u: np.ndarray
    su_dose: np.ndarray
    exercise: np.ndarray
    meal_tau_min: np.ndarray = field(default=None)  # type: ignore[assignment]
    meal_logged: np.ndarray = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        n = len(self.carbs_eaten_g)
        if self.meal_tau_min is None:
            object.__setattr__(self, "meal_tau_min", np.zeros(n))
        if self.meal_logged is None:
            object.__setattr__(self, "meal_logged", np.zeros(n, dtype=bool))

    @classmethod
    def empty(cls, days: int) -> Inputs:
        """No meals, no doses, no exercise for ``days`` days."""
        n = days * SLOTS_PER_DAY
        return cls(
            carbs_eaten_g=np.zeros(n),
            carbs_logged_g=np.full(n, np.nan),
            rapid_units=np.zeros(n),
            basal_units=np.zeros(n),
            insulin_logged_u=np.zeros(n),
            su_dose=np.zeros(n),
            exercise=np.zeros(n),
            meal_tau_min=np.zeros(n),
            meal_logged=np.zeros(n, dtype=bool),
        )

    def copy(self) -> Inputs:
        return Inputs(**{f: getattr(self, f).copy() for f in self.__dataclass_fields__})

    @property
    def n_slots(self) -> int:
        return len(self.carbs_eaten_g)

    @staticmethod
    def concat(first: Inputs, second: Inputs) -> Inputs:
        return Inputs(
            **{
                f: np.concatenate([getattr(first, f), getattr(second, f)])
                for f in Inputs.__dataclass_fields__
            }
        )


@dataclass(frozen=True)
class RescuePolicy:
    """Rescue carbs: below ``threshold`` (``asleep_threshold`` in the sleep window) for the
    episode's pre-drawn delay, take ``carbs_g``; repeat every ``repeat_min`` while low."""

    threshold_mgdl: float
    asleep_threshold_mgdl: float
    sleep_window_min: tuple[int, int]
    carbs_g: float
    repeat_min: int
    delays_min: np.ndarray  # pre-drawn per episode, consumed in order
    logged: np.ndarray = field(default=None)  # type: ignore[assignment]  # per episode


# ------------------------------------------------------------------------ model pieces


def _hill(g: float, k: float, h: int) -> float:
    gh = g**h
    return gh / (gh + k**h)


def _ke_su(params: PatientParams) -> float:
    return math.log(2) / (params.su_half_life_h * 60.0)


def insulin_ceiling(params: PatientParams, sim: SimConfig) -> float:
    """Upper bound on plasma insulin (uU/mL) for this patient: full secretion with the
    sulfonylurea at an accumulated effect of 1.5, plus the steady plasma insulin of the peak
    absorption rate of the largest basal dose and the largest prandial bolus."""
    ph, beh = sim.physiology, sim.behaviour
    secretion = ph.i_max_uu_ml * params.beta * (1 + ph.f_su * 1.5 * params.sulfonylurea)
    basal_peak = params.basal_units_per_day * 1000.0 * 0.271 / (ph.tau_b_h * 60.0)  # 4e^-2/2
    bolus = max(beh.meal_carbs_g.values()) * 3 / params.icr_g_per_u if params.icr_g_per_u else 0
    bolus_peak = bolus * 1000.0 * 0.368 / ph.tau_i_min  # e^-1
    exo = (basal_peak + bolus_peak) / (params.n * params.vi_l_per_kg * params.bw_kg)
    return secretion + exo


def max_rate(params: PatientParams, sim: SimConfig, si_scale: float = 1.0) -> float:
    """Largest rate constant (1/min) of the linearised Euler core, for the stability bound.
    ``si_scale``: the largest SI multiplier of the run (A1; 1 = none)."""
    ph = sim.physiology
    dawn_max = 1 + ph.a_dawn.hi if ph.a_dawn.hi is not None else 2.0
    cr_max = 1 + ph.c_cr
    insulin_action = params.si * (1 + ph.s_ex) * insulin_ceiling(params, sim)
    if si_scale != 1.0:
        insulin_action *= si_scale
    if params.km0:  # Padova form: d/dG of Vmx X G / (Km0 + G) <= X Vmx / Km0
        insulin_action *= params.vmx / params.km0
    tissue = params.vm0 / params.km0 if params.km0 else 0.0
    egp_slope = params.kp2 * dawn_max * cr_max + params.kp1 * dawn_max * ph.c_cr / ph.g_cr_mgdl
    return max(
        insulin_action + tissue + egp_slope + ph.k_r_per_min,
        ph.ki_per_min,
        params.p2,
        params.n,
        1.0 / ph.tau_y_min,
        1.0 / ph.tau_ex_min,
        1.0 / params.tau_s_min,
        1.0 / RESCUE_TAU_MIN,
    )


def substeps(params: PatientParams, sim: SimConfig, si_scale: float = 1.0) -> int:
    """Euler substeps per ``sim.dt_min`` for this patient: the smallest power of 2, n, with
    max_rate x dt / n <= ``physiology.max_rate_dt`` (1 for every patient under the bound).
    A numerical change only: no parameter, prior or draw depends on it. ``si_scale`` as in
    :func:`max_rate`."""
    rate_dt = max_rate(params, sim, si_scale) * sim.dt_min
    bound = sim.physiology.max_rate_dt
    n = 1
    while rate_dt / n > bound:
        n *= 2
    return n


def _met_factor(params: PatientParams) -> float:
    return 1 - params.m_met if params.metformin else 1.0


def egp_rate(params: PatientParams, sim: SimConfig, g: np.ndarray, id_: np.ndarray) -> np.ndarray:
    """Endogenous glucose production, mg/dL/min, from plasma glucose and delayed insulin
    (the integrator's formula, dawn bump off): max(0, kp1 - kp2 G - kp3 Id) x metformin x
    counterregulation."""
    ph = sim.physiology
    g = np.asarray(g, dtype=float)
    base = np.maximum(0.0, params.kp1 - params.kp2 * g - ph.kp3 * np.asarray(id_, dtype=float))
    cr = 1.0 + ph.c_cr * np.maximum(0.0, ph.g_cr_mgdl - g) / ph.g_cr_mgdl
    return base * _met_factor(params) * cr


def _secreted(g: float, params: PatientParams, sim: SimConfig) -> float:
    """Steady plasma insulin from endogenous secretion (no SU), uU/mL."""
    ph = sim.physiology
    return ph.i_max_uu_ml * params.beta * _hill(g, ph.k_beta_mgdl, ph.hill)


def untreated_state(params: PatientParams, sim: SimConfig) -> dict[str, float]:
    """Fluxes of the drawn untreated fasting state (no drugs, no meals, no dawn bump), as
    UVA/Padova derives them from the basal state:

    - basal insulin I_b = secretion at G_u; insulin action X is relative to I_b (X = 0 here);
    - egp0 = Uii + SI * I_b * G_u + renal (candidate B's balance, unchanged);
    - the tissue term carries the insulin-dependent part at that state:
      Vm0 * G_u / (Km0 + G_u) = SI * I_b * G_u, so Vm0 = SI * I_b * (Km0 + G_u);
    - insulin action in the UVA/Padova form (Vm0 + Vmx X) G / (Km0 + G), with
      Vmx = Km0 + G_u so that at G_u the slope in X equals the former X * G (SI keeps its
      meaning; no new parameter);
    - kp1 from EGP = kp1 - kp2 G - kp3 Id with Id = I_b.
    """
    ph = sim.physiology
    g_u = params.g_untreated
    i_b = _secreted(g_u, params, sim)
    renal = ph.k_r_per_min * max(0.0, g_u - ph.g_r_mgdl)
    egp_dl = params.uii / params.vg_dl_per_kg + params.si * i_b * g_u + renal
    km0 = ph.km0_mgdl  # fixed in mg/dL; not scaled by the fitted VG stand-in
    return {
        "egp0": egp_dl * params.vg_dl_per_kg,
        "kp1": egp_dl + params.kp2 * g_u + ph.kp3 * i_b,
        "vm0": params.si * i_b * (km0 + g_u),
        "km0": km0,
        "vmx": km0 + g_u,
        "i_basal": i_b,
    }


def _basal_plasma(params: PatientParams, units_per_day: float) -> float:
    """Plasma insulin (uU/mL) from basal absorbed at a constant rate."""
    ra = units_per_day * 1000.0 / MIN_PER_DAY  # mU/min
    return ra / (params.n * params.vi_l_per_kg * params.bw_kg)


def _net_flux(g: float, params: PatientParams, sim: SimConfig, exo_i: float) -> float:
    ph = sim.physiology
    insulin = _secreted(g, params, sim) + exo_i
    base = max(0.0, params.kp1 - params.kp2 * g - ph.kp3 * insulin)  # Id = I at steady state
    cr = 1 + ph.c_cr * max(0.0, ph.g_cr_mgdl - g) / ph.g_cr_mgdl
    egp = base * _met_factor(params) * cr
    renal = ph.k_r_per_min * max(0.0, g - ph.g_r_mgdl)
    x = params.si * (insulin - params.i_basal)
    tissue = (params.vm0 + params.vmx * x) * g / (params.km0 + g)
    return egp - params.uii / params.vg_dl_per_kg - max(0.0, tissue) - renal


def steady_state_glucose(
    params: PatientParams, sim: SimConfig, basal_units_per_day: float | None = None
) -> float:
    """Fasting fixed point with no meals, no exercise, no SU, no dawn bump, and basal insulin
    absorbed at a constant ``basal_units_per_day`` (None = the patient's titrated dose)."""
    units = params.basal_units_per_day if basal_units_per_day is None else basal_units_per_day
    exo = _basal_plasma(params, units)
    lo, hi = 1.0, 2000.0  # the net flux falls monotonically in G
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _net_flux(mid, params, sim, exo) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


def titrate_basal(params: PatientParams, sim: SimConfig) -> float:
    """Daily basal dose (U) whose fasting steady state equals the FPG target; 0 if the
    patient is already at or below target without basal insulin."""
    target = params.fpg_target_mgdl
    if steady_state_glucose(params, sim, 0.0) <= target:
        return 0.0
    lo, hi = 0.0, 1.0
    while steady_state_glucose(params, sim, hi) > target:
        hi *= 2
        if hi > 1e4:
            raise ValueError(f"{params.patient_id}: no basal dose reaches the FPG target")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if steady_state_glucose(params, sim, mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------- exogenous superposition


def _gamma_kernel(t: np.ndarray, tau: float, shape: int) -> np.ndarray:
    """Impulse response of a chain of ``shape`` equal compartments (unit mass)."""
    x = t / tau
    return x ** (shape - 1) * np.exp(-x) / (tau * math.factorial(shape - 1))


def _superpose(n_min: int, events: list[tuple[int, float, float]], shape: int) -> np.ndarray:
    """Sum of amount * gamma kernel starting at each (minute, amount, tau)."""
    out = np.zeros(n_min)
    for minute, amount, tau in events:
        length = min(n_min - minute, int(KERNEL_TAUS * tau * shape))
        if length <= 0 or amount == 0:
            continue
        out[minute : minute + length] += amount * _gamma_kernel(np.arange(length), tau, shape)
    return out


def _basal_survival(n_min: int, rate_mu_min: float, tau: float) -> np.ndarray:
    """Absorption from a 3-compartment basal depot at steady state for a constant input
    ``rate`` that stops at t = 0: rate * P(Gamma(3, tau) > t)."""
    if rate_mu_min == 0:
        return np.zeros(n_min)
    x = np.arange(n_min) / tau
    return rate_mu_min * np.exp(-x) * (1 + x + x * x / 2)


def _exogenous(params: PatientParams, inputs: Inputs, sim: SimConfig) -> dict[str, np.ndarray]:
    """Per-minute meal glucose appearance (mg/min), meal gut content Q2 (mg), insulin
    absorption (mU/min), SU effect and exercise intensity."""
    ph = sim.physiology
    n_min = inputs.n_slots * SLOT_MIN
    meals = []
    for slot in np.flatnonzero(inputs.carbs_eaten_g > 0):
        tau = inputs.meal_tau_min[slot] or ph.tau_g_min.median
        meals.append((int(slot) * SLOT_MIN, inputs.carbs_eaten_g[slot] * 1000.0 * ph.a_g, tau))
    ra_meal = _superpose(n_min, meals, 2)
    q2 = _superpose(n_min, [(m, a * tau, tau) for m, a, tau in meals], 2)  # Q2 = tau * Ra
    rapid = [
        (int(s) * SLOT_MIN, inputs.rapid_units[s] * 1000.0, ph.tau_i_min)
        for s in np.flatnonzero(inputs.rapid_units > 0)
    ]
    tau_b = ph.tau_b_h * 60.0
    basal = [
        (int(s) * SLOT_MIN, inputs.basal_units[s] * 1000.0, tau_b)
        for s in np.flatnonzero(inputs.basal_units > 0)
    ]
    days = inputs.n_slots / SLOTS_PER_DAY
    initial_rate = inputs.basal_units.sum() / days * 1000.0 / MIN_PER_DAY if days else 0.0
    ra_ins = (
        _superpose(n_min, rapid, 2)
        + _superpose(n_min, basal, 3)
        + _basal_survival(n_min, initial_rate, tau_b)
    )
    ka, ke = 1.0 / ph.su_ka_tau_min, _ke_su(params)
    c_su = np.zeros(n_min)
    for s in np.flatnonzero(inputs.su_dose > 0):
        m = int(s) * SLOT_MIN
        t = np.arange(n_min - m)
        c_su[m:] += inputs.su_dose[s] * ka / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))
    exercise = np.repeat(inputs.exercise, SLOT_MIN)
    return {
        "ra_meal": ra_meal,
        "q2": q2,
        "ra_ins": ra_ins,
        "c_su": c_su,
        "exercise": exercise,
        "initial_basal_u_day": initial_rate * MIN_PER_DAY / 1000.0,
    }


def _dawn_table(params: PatientParams, sim: SimConfig) -> list[float]:
    ph = sim.physiology
    tod = np.arange(MIN_PER_DAY)
    d = np.abs(tod - ph.dawn_center_min)
    d = np.minimum(d, MIN_PER_DAY - d)
    return (params.a_dawn * np.exp(-0.5 * (d / ph.dawn_sd_min) ** 2)).tolist()


# ------------------------------------------------------------------------- integration


def _simulate(
    params: PatientParams,
    inputs: Inputs,
    sim: SimConfig,
    dt: float,
    rescue: RescuePolicy | None,
    g0: float | None,
    start_minute_of_day: int = 0,
    freeze_secretion_at_min: int | None = None,
    si_mult: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """``si_mult``: per-minute multiplier on SI in the insulin-action equation (A1,
    :mod:`cgm.sim.variability`); None = nominal SI, the baseline code path. The initial
    state is the nominal-SI fixed point either way."""
    ph = sim.physiology
    exo = _exogenous(params, inputs, sim)
    n_min = inputs.n_slots * SLOT_MIN
    nsub = round(1.0 / dt)
    h = 1.0 / nsub

    # initial state: fixed point at the inputs' mean daily basal, then G (and Gi) = g0
    basal0 = exo["initial_basal_u_day"]
    g_star = steady_state_glucose(params, sim, basal0)
    exo_i0 = _basal_plasma(params, basal0)
    y = params.n * ph.i_max_uu_ml * params.beta * _hill(g_star, ph.k_beta_mgdl, ph.hill)
    ins = y / params.n + exo_i0
    x = params.si * (ins - params.i_basal)
    idl = ins
    g = g_star if g0 is None else float(g0)
    gi = g
    e = 0.0
    r1 = r2 = 0.0

    kp1, kp2, kp3, ki = params.kp1, params.kp2, ph.kp3, ph.ki_per_min
    met_f = _met_factor(params)
    uii = params.uii / params.vg_dl_per_kg
    vg_bw = params.vg_dl_per_kg * params.bw_kg
    vi_bw = params.vi_l_per_kg * params.bw_kg
    si, p2, n = params.si, params.p2, params.n
    vm0, vmx, km0, ib = params.vm0, params.vmx, params.km0, params.i_basal
    imax_beta = ph.i_max_uu_ml * params.beta
    kb_h = ph.k_beta_mgdl**ph.hill
    hill = ph.hill
    f_su, tau_y, tau_ex, tau_s = ph.f_su, ph.tau_y_min, ph.tau_ex_min, params.tau_s_min
    c_cr, g_cr, k_r, g_r = ph.c_cr, ph.g_cr_mgdl, ph.k_r_per_min, ph.g_r_mgdl
    e_ex, s_ex, floor = ph.e_ex, ph.s_ex, ph.g_floor_mgdl
    dawn = _dawn_table(params, sim)
    ra_meal = exo["ra_meal"].tolist()
    ra_ins = exo["ra_ins"].tolist()
    c_su = exo["c_su"].tolist()
    ex = exo["exercise"].tolist()
    si_by_min = None if si_mult is None else (si * np.asarray(si_mult, dtype=float)).tolist()
    if si_by_min is not None and len(si_by_min) != n_min:
        raise ValueError(f"si_mult has {len(si_by_min)} minutes, the inputs {n_min}")

    out_g = np.empty(n_min)
    out_gi = np.empty(n_min)
    out_i = np.empty(n_min)
    out_x = np.empty(n_min)
    out_id = np.empty(n_min)
    out_e = np.empty(n_min)
    out_rescue = np.zeros(n_min)
    out_rescue_logged = np.zeros(n_min)

    guard_hits = 0
    episode = -1
    low_since = None
    last_rescue = None
    sleep_start, sleep_end = rescue.sleep_window_min if rescue else (0, 0)

    freeze_at = n_min if freeze_secretion_at_min is None else freeze_secretion_at_min
    for m in range(n_min):
        secreting = m < freeze_at  # diagnostic only: Y held at its value from freeze_at on
        out_g[m], out_gi[m], out_i[m], out_x[m], out_e[m] = g, gi, ins, x, e
        out_id[m] = idl
        if rescue is not None and m % SLOT_MIN == 0:
            tod = (start_minute_of_day + m) % MIN_PER_DAY
            asleep = tod >= sleep_start or tod < sleep_end
            thr = rescue.asleep_threshold_mgdl if asleep else rescue.threshold_mgdl
            if g < thr:
                if low_since is None:
                    episode += 1
                    low_since = m
                    last_rescue = None
                delay = rescue.delays_min[min(episode, len(rescue.delays_min) - 1)]
                due = last_rescue is None and m - low_since >= delay
                again = last_rescue is not None and m - last_rescue >= rescue.repeat_min
                if due or again:
                    grams = rescue.carbs_g
                    r1 += grams * 1000.0 * ph.a_g
                    out_rescue[m] = grams
                    logged = rescue.logged is not None and bool(
                        rescue.logged[min(episode, len(rescue.logged) - 1)]
                    )
                    if logged:
                        out_rescue_logged[m] = grams
                    last_rescue = m
            elif g >= rescue.threshold_mgdl:
                low_since = None
                last_rescue = None
        tod = (start_minute_of_day + m) % MIN_PER_DAY
        dawn_f = 1.0 + dawn[tod]
        ra_g, ra_i, csu, exm = ra_meal[m], ra_ins[m], c_su[m], ex[m]
        si_m = si if si_by_min is None else si_by_min[m]
        for _ in range(nsub):
            cr = 1.0 + c_cr * (g_cr - g) / g_cr if g < g_cr else 1.0
            ren = k_r * (g - g_r) if g > g_r else 0.0
            gh = g**hill
            hg = gh / (gh + kb_h)
            base = kp1 - kp2 * g - kp3 * idl
            tissue = (vm0 + vmx * x) * g / (km0 + g)
            egp = base * met_f * dawn_f * cr if base > 0 else 0.0
            dg = (
                egp
                - uii * (1.0 + e_ex * e)
                - (tissue if tissue > 0.0 else 0.0)
                + (ra_g + r2 / RESCUE_TAU_MIN) / vg_bw
                - ren
            )
            dx = p2 * (si_m * ((1.0 + s_ex * e) * ins - ib) - x)
            did = ki * (ins - idl)
            di = -n * ins + y + ra_i / vi_bw
            dy = (n * imax_beta * (hg + f_su * csu) - y) / tau_y
            de = (exm - e) / tau_ex
            dgi = (g - gi) / tau_s
            dr1 = -r1 / RESCUE_TAU_MIN
            dr2 = (r1 - r2) / RESCUE_TAU_MIN
            g += h * dg
            x += h * dx
            idl += h * did
            ins += h * di
            if secreting:
                y += h * dy
            e += h * de
            gi += h * dgi
            r1 += h * dr1
            r2 += h * dr2
            if g < floor:
                g = floor
                guard_hits += 1
            if ins < 0 or y < 0:  # X may be negative: insulin below its basal level
                ins, y = max(ins, 0.0), max(y, 0.0)
                guard_hits += 1

    return {
        "t_min": np.arange(n_min),
        "G": out_g,
        "Gi": out_gi,
        "I": out_i,
        "X": out_x,
        "Id": out_id,
        "Q2": exo["q2"],
        "C_su": exo["c_su"],
        "E": out_e,
        "rescue_g": out_rescue,
        "rescue_logged_g": out_rescue_logged,
    }, guard_hits


def integrate(
    params: PatientParams,
    inputs: Inputs,
    sim: SimConfig,
    *,
    dt: float | None = None,
    rescue: RescuePolicy | None = None,
    g0: float | None = None,
    freeze_secretion_at_min: int | None = None,
) -> pd.DataFrame:
    """Integrate forward over ``inputs.n_slots`` slots. Returns one row per minute:
    ``t_min, G, Gi, I, X, Id, Q2, C_su, E, rescue_g`` (+ ``attrs['guard_hits']``).
    ``g0`` = initial plasma glucose (other states at their steady state); None = steady
    state. ``dt`` None = ``sim.dt_min`` / :func:`substeps` (1 under the stability bound).
    ``freeze_secretion_at_min`` (diagnostic, identification E3 only): endogenous secretion Y
    is held at its value from that minute on; None = free."""
    step = sim.dt_min / substeps(params, sim) if dt is None else dt
    if abs(1.0 / step - round(1.0 / step)) > 1e-9:
        raise ValueError("dt must divide one minute")
    states, hits = _simulate(
        params, inputs, sim, step, rescue, g0, freeze_secretion_at_min=freeze_secretion_at_min
    )
    states.pop("rescue_logged_g")
    frame = pd.DataFrame(states)
    frame.attrs["guard_hits"] = hits
    return frame
