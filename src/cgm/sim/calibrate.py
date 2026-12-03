"""Deterministic hypo-knob calibration (plan section 5).

K1 (``intake_shortfall_p``) is bisected towards the l0 target, K2
(``rescue_delay_median_min``) towards the l2 target, alternating for ``rounds`` rounds on a
calibration cohort whose seeds are disjoint from the emitted cohort. Common random numbers:
the same draws are used at every knob value. Each bisection first evaluates both bounds;
a target outside the rates there sets the knob to the closer bound and is reported with
``reached = False`` and the closest achieved rate. Bounds are never widened.
"""

from __future__ import annotations

import pandas as pd

from cgm.config import SimConfig, SimKnobs
from cgm.data import schema
from cgm.eval.lopo import hypo_level_counts


def event_rates(
    frame: pd.DataFrame, hypo_mgdl: float = 70, level2_mgdl: float = 54, separation_min: int = 30
) -> dict[str, float]:
    """Cohort-mean CGM hypo events per patient-week: ``l0``, ``l1``, ``l2``
    (``cgm.eval.lopo.hypo_level_counts``), plus ``tbr70`` / ``tbr54`` (share of readings)."""
    weeks = len(frame) / (288 * 7)  # nominal simulated time, all patients
    observed = frame[frame[schema.GLUCOSE].notna()]
    counts = hypo_level_counts(observed, hypo_mgdl, level2_mgdl, separation_min)
    g = observed[schema.GLUCOSE]
    return {
        "l0": counts["l0_events"] / weeks,
        "l1": counts["l1_events"] / weeks,
        "l2": counts["l2_events"] / weeks,
        "tbr70": float((g < hypo_mgdl).mean()) if len(g) else 0.0,
        "tbr54": float((g < level2_mgdl).mean()) if len(g) else 0.0,
    }


def calibrate_knobs(
    sim: SimConfig,
    *,
    targets: dict[str, float] | None = None,
    n_patients: int | None = None,
    days: int | None = None,
    seed: int | None = None,
) -> dict:
    """Returns ``{"knobs": {...}, "targets": {...}, "achieved": {...}, "reached": {"l0": bool,
    "l2": bool}, "evaluations": int}``. ``targets`` None = the active preset's."""
    from cgm.sim.cohort import simulate_cohort
    from cgm.sim.params import CALIBRATE

    cal = sim.calibration
    targets = dict(targets or sim.active_preset.targets_per_week)
    n = cal.n_patients if n_patients is None else n_patients
    days = cal.days if days is None else days
    seed = sim.seed if seed is None else seed
    cache: dict[tuple[float, float], dict[str, float]] = {}

    def rates(k1: float, k2: float) -> dict[str, float]:
        key = (float(k1), float(k2))
        if key not in cache:
            knobs = SimKnobs(intake_shortfall_p=key[0], rescue_delay_median_min=key[1])
            frame = simulate_cohort(
                sim, n_patients=n, days=days, seed=seed, knobs=knobs, purpose=CALIBRATE
            ).frame
            cache[key] = event_rates(frame)
        return cache[key]

    def tolerance(target: float) -> float:
        return max(cal.tolerance_rel * target, cal.tolerance_abs_per_week)

    def bisect(f, lo: float, hi: float, target: float) -> float:  # noqa: ANN001
        """Knob value in [lo, hi] whose rate is closest to target (rate rises with the knob)."""
        f_lo, f_hi = f(lo), f(hi)
        if target <= f_lo:
            return lo
        if target >= f_hi:
            return hi
        best, best_err = (lo, abs(f_lo - target))
        if abs(f_hi - target) < best_err:
            best, best_err = hi, abs(f_hi - target)
        a, b = lo, hi
        for _ in range(cal.iterations):
            mid = 0.5 * (a + b)
            value = f(mid)
            if abs(value - target) < best_err:
                best, best_err = mid, abs(value - target)
            if value < target:
                a = mid
            else:
                b = mid
        return best

    k1_lo, k1_hi = cal.k1_bounds
    k2_lo, k2_hi = cal.k2_bounds_min
    k1, k2 = k1_lo, 0.5 * (k2_lo + k2_hi)
    for _ in range(cal.rounds):
        k1 = bisect(lambda v, k2=k2: rates(v, k2)["l0"], k1_lo, k1_hi, targets["l0"])
        k2 = bisect(lambda v, k1=k1: rates(k1, v)["l2"], k2_lo, k2_hi, targets["l2"])
    achieved = rates(k1, k2)
    return {
        "knobs": {"intake_shortfall_p": k1, "rescue_delay_median_min": k2},
        "targets": targets,
        "achieved": achieved,
        "reached": {
            level: abs(achieved[level] - targets[level]) <= tolerance(targets[level])
            for level in ("l0", "l2")
        },
        "evaluations": len(cache),
        "cohort": {"n_patients": n, "days": days, "seed": seed, "purpose": "calibration"},
    }
