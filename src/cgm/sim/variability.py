"""A1: day-to-day variability of insulin sensitivity (v2.0/simulator-hypo-fidelity, results
doc section 3.1; ``sim.physiology.si_daily``).

Day j of the multiplier runs from minute ``day_start_min + 1440 j`` of the simulated horizon
(burn-in included) to the next; day -1 covers the minutes before the first boundary. Each day
draws one standard normal from its own child of the patient's ``STREAM_VARIABILITY`` stream,
keyed like the behaviour streams (burn-in calendar day b -> ``BURN_IN_DAY_KEY + b``, emitted
day d -> d; day -1 -> ``SI_FIRST_DAY_KEY``), so a longer horizon only appends days and no
existing draw moves.
"""

from __future__ import annotations

import math

import numpy as np

from cgm.config import SiDaily
from cgm.sim.params import BURN_IN_DAY_KEY, STREAM_VARIABILITY, rng

MIN_PER_DAY = 1440
SI_FIRST_DAY_KEY = 2_000_000  # day -1: the hours before the first 04:00 boundary
SCALE_BOUND_SD = 4.0  # Euler substeps are sized for m up to exp(mu + 4 sigma) (numerical only)


def _sigma_mu(cfg: SiDaily) -> tuple[float, float]:
    sigma2 = math.log(1.0 + cfg.cv**2)
    return math.sqrt(sigma2), -sigma2 / 2.0


def day_keys(burn_in_days: int, days: int) -> list[int]:
    """Stream keys of multiplier days -1 .. burn_in_days + days - 1 (calendar order)."""
    cal = [BURN_IN_DAY_KEY + b for b in range(burn_in_days)] + list(range(days))
    return [SI_FIRST_DAY_KEY, *cal]


def daily_multipliers(
    cfg: SiDaily, seq: np.random.SeedSequence, burn_in_days: int, days: int
) -> np.ndarray:
    """m_d for multiplier days -1 .. burn_in_days + days - 1: day -1 from the stationary
    distribution, then the AR(1) of the class docstring."""
    sigma, mu = _sigma_mu(cfg)
    innov = math.sqrt(1.0 - cfg.phi**2) * sigma
    u = np.empty(burn_in_days + days + 1)
    for i, key in enumerate(day_keys(burn_in_days, days)):
        z = float(rng(seq, STREAM_VARIABILITY, key).standard_normal())
        u[i] = sigma * z if i == 0 else cfg.phi * u[i - 1] + innov * z
    return np.exp(mu + u)


def minute_multipliers(cfg: SiDaily, daily: np.ndarray, n_min: int) -> np.ndarray:
    """Per-minute multiplier over ``n_min`` minutes from ``daily`` (days -1, 0, 1, ...)."""
    day = (np.arange(n_min) - cfg.day_start_min) // MIN_PER_DAY  # -1 before the first boundary
    return daily[day + 1]


def scale_bound(cfg: SiDaily) -> float:
    """The multiplier the Euler substeps are sized for: exp(mu + 4 sigma). Fixed per config,
    so a patient's step never depends on the horizon (trajectories stay append-only)."""
    sigma, mu = _sigma_mu(cfg)
    return math.exp(mu + SCALE_BOUND_SD * sigma)


def tail_days(cfg: SiDaily, daily: np.ndarray, sd: float = SCALE_BOUND_SD) -> dict:
    """Days whose ln m_d lies more than ``sd`` stationary SDs above / below mu, and the
    largest and smallest multiplier (A1 probe report)."""
    sigma, mu = _sigma_mu(cfg)
    z = (np.log(daily) - mu) / sigma
    return {
        "days": int(len(daily)),
        "above": int((z > sd).sum()),
        "below": int((z < -sd).sum()),
        "max_m": float(daily.max()),
        "min_m": float(daily.min()),
        "max_z": float(z.max()),
    }
