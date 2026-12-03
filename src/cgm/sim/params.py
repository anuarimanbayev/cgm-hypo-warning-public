"""Patient ids, seeds, regimen / sensor-rate assignment and physiological draws."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cgm.config import Dist, SimConfig

# SeedSequence spawn_key purposes: emitted, calibration and identification (fitting) cohorts
EMIT, CALIBRATE, IDENTIFY = 0, 1, 2
PROBE = 3  # v2.0/dataset-option lever probes: disjoint from every other purpose

# child streams of one patient: spawn_key = (purpose, k, stream[, day or index])
STREAM_PARAMS, STREAM_BEHAVIOUR, STREAM_RESCUE, STREAM_SENSOR = 0, 1, 2, 3
STREAM_VARIABILITY = 4  # A1 day-to-day SI multiplier (v2.0/simulator-hypo-fidelity)
BURN_IN_DAY_KEY = 1_000_000  # burn-in day b uses day key BURN_IN_DAY_KEY + b

INSULIN_REGIMENS = ("basal", "basal_bolus")


@dataclass(frozen=True)
class PatientParams:
    """One simulated patient: regimen, drugs, physiology, titrated doses, sensor rate.

    Rates are per minute, glucose in mg/dL, insulin in uU/mL (plasma) or U (doses)."""

    patient_id: str
    k: int
    regimen: str
    metformin: bool
    sulfonylurea: bool
    sampling_min: int
    bw_kg: float
    vg_dl_per_kg: float
    uii: float  # insulin-independent uptake, mg/kg/min (constant)
    si: float
    p2: float
    n: float
    vi_l_per_kg: float
    egp0: float  # untreated basal EGP, mg/kg/min (derived from the fasting balance)
    beta: float
    kp2: float  # EGP fall per mg/dL of glucose, 1/min
    kp1: float  # EGP ceiling, mg/dL/min, so that the untreated fasting state has EGP = egp0
    vm0: float  # tissue uptake ceiling, mg/dL/min, derived from the untreated fasting state
    km0: float  # tissue uptake half-saturation, mg/dL
    vmx: float  # insulin-action scale of tissue uptake, mg/dL (Km0 + G_u), UVA/Padova form
    i_basal: float  # untreated basal plasma insulin, uU/mL (insulin action is relative to it)
    g_untreated: float  # fasting fixed point with no drugs at all, mg/dL
    severity_redraws: int  # redraws of the joint severity block (target 0)
    m_met: float
    su_half_life_h: float
    a_dawn: float
    tau_s_min: float
    fpg_target_mgdl: float
    titration_aggressiveness: float  # titrated dose = dose hitting the FPG target x this
    basal_units_per_day: float  # titrated; 0 for oral regimens
    icr_g_per_u: float  # 0 unless basal_bolus
    basal_capped: bool = False  # titration stopped at behaviour.basal_max_u_per_kg


def patient_ids(n: int) -> list[str]:
    """``s01`` .. ``sNN``; raises for n < 1 or n > 99 (ids must never collide with BrisT1D)."""
    if not 1 <= n <= 99:
        raise ValueError(f"n_patients must be in 1..99, got {n}")
    return [f"s{i:02d}" for i in range(1, n + 1)]


def patient_seed(seed: int, k: int, purpose: int = EMIT) -> np.random.SeedSequence:
    """Patient k's SeedSequence: child k of ``SeedSequence(seed, spawn_key=(purpose,))``.
    Independent of how many patients are simulated."""
    return np.random.SeedSequence(seed, spawn_key=(purpose, k))


def child(seq: np.random.SeedSequence, *keys: int) -> np.random.SeedSequence:
    """A named child stream of ``seq`` (same entropy, extended spawn key)."""
    return np.random.SeedSequence(seq.entropy, spawn_key=(*seq.spawn_key, *keys))


def rng(seq: np.random.SeedSequence, *keys: int) -> np.random.Generator:
    return np.random.default_rng(child(seq, *keys))


def regimen_cycle(mix: dict[str, float]) -> list[str]:
    """The 10-slot regimen cycle: slot j (1-based) takes the regimen with the largest
    ``share * j - count so far``, ties in the mix's listed order. Patient k gets slot k % 10."""
    names = list(mix)
    counts = dict.fromkeys(names, 0)
    cycle = []
    for j in range(1, 11):
        best = max(names, key=lambda r: (mix[r] * j - counts[r], -names.index(r)))
        counts[best] += 1
        cycle.append(best)
    return cycle


def sampling_for(k: int, every: int) -> int:
    """15 if ``every`` and ``k % every == every - 1``, else 5."""
    return 15 if every and k % every == every - 1 else 5


def draw(dist: Dist, z: float) -> float:
    """Value of ``dist`` at standard-normal draw ``z`` (a fixed z keeps the quantile)."""
    if dist.kind == "normal":
        value = dist.median + dist.sd * z
    elif dist.cv == 0:
        value = dist.median
    else:
        value = dist.median * math.exp(math.sqrt(math.log1p(dist.cv**2)) * z)
    if dist.lo is not None:
        value = max(dist.lo, value)
    if dist.hi is not None:
        value = min(dist.hi, value)
    return float(value)


def draw_params(
    sim: SimConfig, k: int, seed: int, regimen: str | None = None, purpose: int = EMIT
) -> PatientParams:
    """Draw patient k's parameters and titrate its doses. ``regimen`` overrides the cycle
    (tests compare regimens on the same patient). A patient whose max_rate x dt exceeds
    ``sim.physiology.max_rate_dt`` is integrated with Euler substeps
    (:func:`cgm.sim.dynamics.substeps`); the draw itself does not depend on it."""
    from cgm.sim.dynamics import (  # import cycle: dynamics needs us
        titrate_basal,
        untreated_state,
    )

    phys, beh = sim.physiology, sim.behaviour
    seq = patient_seed(seed, k, purpose)
    gen = rng(seq, STREAM_PARAMS)
    # one draw per quantity, in a fixed order, whatever the regimen
    z = gen.standard_normal(15)
    u = gen.random(2)
    if regimen is None:
        regimen = regimen_cycle(sim.active_preset.regimen_mix)[k % 10]
    if regimen == "met":
        metformin = True
    elif regimen == "met_su":
        metformin = True
    elif regimen == "basal":
        metformin = bool(u[0] < beh.metformin_with_basal_p)
    else:
        metformin = bool(u[0] < beh.metformin_with_basal_bolus_p)
    params = PatientParams(
        patient_id=patient_ids(k + 1)[k],
        k=k,
        regimen=regimen,
        metformin=metformin,
        sulfonylurea=regimen == "met_su",
        sampling_min=sampling_for(k, sim.sensor.fifteen_min_every),
        bw_kg=draw(phys.bw_kg, z[0]),
        vg_dl_per_kg=draw(phys.vg_dl_per_kg, z[1]),
        uii=draw(phys.uii_mg_per_kg_min, z[2]),
        si=0.0,
        p2=draw(phys.p2_per_min, z[4]),
        n=draw(phys.n_per_min, z[5]),
        vi_l_per_kg=draw(phys.vi_l_per_kg, z[6]),
        egp0=0.0,
        beta=0.0,
        kp2=draw(phys.kp2_per_min, z[3]),
        kp1=0.0,
        vm0=0.0,
        km0=0.0,
        vmx=0.0,
        i_basal=0.0,
        g_untreated=0.0,
        severity_redraws=0,
        m_met=draw(phys.m_met, z[9]),
        su_half_life_h=draw(phys.su_half_life_h, z[10]),
        a_dawn=draw(phys.a_dawn, z[11]),
        tau_s_min=draw(sim.sensor.tau_s_min, z[12]),
        fpg_target_mgdl=draw(beh.fpg_target_mgdl, z[13]),
        titration_aggressiveness=draw(beh.titration_aggressiveness, z[14]),
        basal_units_per_day=0.0,
        icr_g_per_u=0.0,
    )
    # joint severity draw (z[7], z[8] are reserved): one latent z_s per patient; the untreated
    # fasting glucose rises, beta and SI fall with it; egp0 and kp1 follow from the fasting
    # balance. An insulin-regimen patient whose untreated fasting glucose is below its
    # target + margin is redrawn (severity block only) from the same stream.
    rho = phys.severity_corr
    w = math.sqrt(1 - rho * rho)
    severity = gen.standard_normal(4)
    redraws = 0
    while True:
        zs, zb, zi, zg = severity
        params = _replace(
            params,
            beta=draw(phys.beta_by_regimen[regimen], -rho * zs + w * zb),
            si=draw(phys.si_by_regimen[regimen], -rho * zs + w * zi),
            g_untreated=draw(phys.g_untreated_by_regimen[regimen], rho * zs + w * zg),
            severity_redraws=redraws,
        )
        need = params.fpg_target_mgdl + phys.severity_redraw_margin_mgdl
        if regimen not in INSULIN_REGIMENS or params.g_untreated >= need:
            break
        redraws += 1
        if redraws > phys.max_severity_redraws:
            raise ValueError(f"{params.patient_id}: no severity draw above the target margin")
        severity = gen.standard_normal(4)
    params = _replace(params, **untreated_state(params, sim))
    if regimen in INSULIN_REGIMENS:
        on_target = titrate_basal(params, sim)
        ceiling = beh.basal_max_u_per_kg * params.bw_kg
        basal = min(on_target * params.titration_aggressiveness, ceiling)
        params = _replace(params, basal_capped=basal >= ceiling)
        icr = 0.0
        if regimen == "basal_bolus":
            tdd = basal / beh.basal_share_of_tdd
            lo, hi = beh.icr_bounds_g_per_u
            icr = min(hi, max(lo, beh.icr_rule / tdd)) if tdd > 0 else hi
        params = _replace(params, basal_units_per_day=basal, icr_g_per_u=icr)
    return params


def _replace(params: PatientParams, **changes) -> PatientParams:
    from dataclasses import replace

    return replace(params, **changes)
