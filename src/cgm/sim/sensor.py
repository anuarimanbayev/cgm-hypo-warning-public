"""CGM sensor model: lag, AR(1) noise, per-session gain / offset / drift, wear and warm-up,
dropouts, one clip range (2.2-22.2 mmol/L) and 0.1 mmol/L quantization (plan section 7).

The first-order lag (interstitial glucose Gi) is integrated with the model in
:mod:`cgm.sim.dynamics`; this module turns Gi at the slot times into readings. Sessions
start with the burn-in, so the first sensor change in the emitted horizon is at day
``wear - burn_in``. Every draw is per day or per session, so a longer horizon only appends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cgm.config import SIM_CLIP_MMOL, SimConfig
from cgm.data import schema
from cgm.sim.dynamics import SLOT_MIN, SLOTS_PER_DAY
from cgm.sim.params import STREAM_SENSOR, PatientParams, rng


@dataclass
class SensorPlan:
    """Pre-drawn sensor randomness for one patient. ``forced_dropouts`` holds
    (start_slot, n_slots) ranges with no reading, on top of the random ones (test hook)."""

    sampling_min: int
    phase: int
    noise_z: np.ndarray
    sessions: list[dict]
    missing: np.ndarray
    forced_dropouts: list[tuple[int, int]] = field(default_factory=list)
    wear_slots: int = 0
    warmup_slots: int = 0
    burn_in_slots: int = 0


def quantize_mgdl(mgdl: np.ndarray) -> np.ndarray:
    """Clip to 2.2-22.2 mmol/L and quantize to 0.1 mmol/L, returning mg/dL with exactly
    the doubles the loader produces from a parsed BrisT1D value."""
    lo, hi = SIM_CLIP_MMOL
    mmol = np.clip(np.asarray(mgdl, dtype=float) / schema.MMOL_TO_MGDL, lo, hi)
    tenths = np.rint(mmol * 10)
    return schema.mmol_to_mgdl(tenths / 10)


def plan_sensor(
    params: PatientParams,
    sim: SimConfig,
    days: int,
    seq: np.random.SeedSequence,
    burn_in_days: int = 0,
) -> SensorPlan:
    sen = sim.sensor
    rate = params.sampling_min
    phase = int(rng(seq, STREAM_SENSOR, 0).integers(0, 3)) if rate == 15 else 0
    wear = sen.wear_days[rate] * SLOTS_PER_DAY
    burn = burn_in_days * SLOTS_PER_DAY
    n = days * SLOTS_PER_DAY
    sessions = []
    j = 0
    while j * wear - burn < n:
        g = rng(seq, STREAM_SENSOR, 1, j)
        gain, offset, drift = g.standard_normal(3)
        sessions.append(
            {
                "start": j * wear - burn,
                "gain": 1.0 + sen.gain_sd * gain,
                "offset": sen.offset_sd_mgdl * offset,
                "drift": sen.drift_sd * drift,
            }
        )
        j += 1
    noise = np.concatenate(
        [rng(seq, STREAM_SENSOR, 2, d).standard_normal(SLOTS_PER_DAY) for d in range(days)]
    )
    missing = np.zeros(n, dtype=bool)
    sigma = sen.dropout_log_sd
    for d in range(days):
        g = rng(seq, STREAM_SENSOR, 3, d)
        count = int(g.poisson(sen.dropout_rate_per_day))
        starts = g.integers(0, SLOTS_PER_DAY, count)
        lengths = sen.dropout_median_min * np.exp(sigma * g.standard_normal(count))
        for s, minutes in zip(starts, lengths, strict=True):
            a = d * SLOTS_PER_DAY + int(s)
            missing[a : min(n, a + max(1, math.ceil(minutes / SLOT_MIN)))] = True
        single = rng(seq, STREAM_SENSOR, 4, d).random(SLOTS_PER_DAY) < sen.single_missing_p
        missing[d * SLOTS_PER_DAY : (d + 1) * SLOTS_PER_DAY] |= single
    return SensorPlan(
        sampling_min=rate,
        phase=phase,
        noise_z=noise,
        sessions=sessions,
        missing=missing,
        wear_slots=wear,
        warmup_slots=sen.warmup_min[rate] // SLOT_MIN,
        burn_in_slots=burn,
    )


def read_sensor(gi_at_slots: np.ndarray, plan: SensorPlan, sim: SimConfig) -> np.ndarray:
    """CGM readings in mg/dL per slot (NaN = no reading) from interstitial glucose."""
    sen = sim.sensor
    gi = np.asarray(gi_at_slots, dtype=float)
    n = len(gi)
    slots = np.arange(n)
    since_first = slots + plan.burn_in_slots
    j = since_first // plan.wear_slots
    t_in = since_first % plan.wear_slots
    gain = np.array([plan.sessions[i]["gain"] for i in j])
    offset = np.array([plan.sessions[i]["offset"] for i in j])
    drift = np.array([plan.sessions[i]["drift"] for i in j])
    z = plan.noise_z[:n]
    e = np.empty(n)
    phi = sen.noise_phi
    w = math.sqrt(1 - phi * phi)
    prev = 0.0
    for k in range(n):
        prev = z[k] if k == 0 else phi * prev + w * z[k]
        e[k] = prev
    sd = np.sqrt(sen.noise_abs_mgdl**2 + (sen.noise_rel * gi) ** 2)
    value = (gain + drift * t_in / plan.wear_slots) * gi + offset + sd * e
    reading = quantize_mgdl(value)
    absent = plan.missing[:n].copy() | (t_in < plan.warmup_slots)
    if plan.sampling_min == 15:
        absent |= slots % 3 != plan.phase
    for start, length in plan.forced_dropouts:
        absent[max(0, start) : max(0, start + length)] = True
    reading[absent] = np.nan
    return reading
