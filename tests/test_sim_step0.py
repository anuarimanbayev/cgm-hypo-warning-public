"""Step-0 counts (v2.0/simulator-hypo-fidelity, results doc section 2): plasma-truth and
ideal-sensor events, the count gate, the step-0 rule and the basal-cap report. Synthetic
frames only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import CoverageGate
from cgm.data import schema
from cgm.sim.coverage import (
    basal_cap_report,
    count_gate,
    false_lows,
    ideal_sensor_frame,
    plasma_truth_counts,
    plasma_truth_frame,
    sensor_error_by_range,
    step0_rule,
)
from cgm.sim.sensor import quantize_mgdl

SLOTS = 2 * 288  # two days of 5-min slots
EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
SEP = 30


def _dip(g: np.ndarray, start_min: int, minutes: int, value: float) -> None:
    g[start_min : start_min + minutes] = value


def _patient(pid: str, plasma: np.ndarray, gi: np.ndarray, cgm: np.ndarray):
    """Canonical-ish frame (the columns the event rule reads) and per-minute truth."""
    frame = pd.DataFrame(
        {
            schema.PATIENT_ID: pid,
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(np.arange(SLOTS) * 5, unit="min"),
            schema.DAY_INDEX: np.arange(SLOTS) // 288,
            schema.SAMPLING_MIN: 5,
            schema.SEGMENT_ID: np.zeros(SLOTS, dtype=np.int64),
            schema.GLUCOSE: cgm,
        }
    )
    truth = pd.DataFrame({"t_min": np.arange(SLOTS * 5), "G": plasma, "Gi": gi})
    return frame, truth


def _base() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plasma = np.full(SLOTS * 5, 120.0)
    gi = plasma.copy()
    cgm = quantize_mgdl(np.full(SLOTS, 120.0))
    return plasma, gi, cgm


def test_plasma_truth_counts_a_low_the_sensor_did_not_report() -> None:
    plasma, gi, cgm = _base()
    _dip(plasma, 600, 40, 60.0)  # plasma low at minutes 600-639 (slots 120-127)
    _dip(gi, 600, 40, 60.0)
    cgm[118:130] = np.nan  # dropout over the whole low
    frame, truth = _patient("s01", plasma, gi, cgm)
    out = plasma_truth_counts(frame, {"s01": truth}, 70, 54, SEP)["s01"]
    assert out["plasma_l0"] == 1 and out["plasma_l1"] == 1 and out["plasma_l2"] == 0
    assert out["ideal_l0"] == 0  # the ideal sensor keeps the patient's missingness


def test_ideal_sensor_drops_noise_false_lows_and_confirms_on_plasma() -> None:
    plasma, gi, cgm = _base()
    cgm[300:304] = 65.0  # CGM-only false low: plasma and Gi stay at 120
    _dip(gi, 2000, 30, 66.0)  # Gi low while plasma is 72: lag, ideal event not confirmed
    _dip(plasma, 2000, 30, 72.0)
    _dip(gi, 2400, 30, 50.0)  # a real l2 low on both
    _dip(plasma, 2400, 30, 48.0)
    frame, truth = _patient("s02", plasma, gi, cgm)
    out = plasma_truth_counts(frame, {"s02": truth}, 70, 54, SEP)["s02"]
    assert out["ideal_l0"] == 2 and out["ideal_l2"] == 1 and out["ideal_l1"] == 1
    assert out["ideal_l0_plasma_confirmed"] == 1
    assert out["plasma_l0"] == 1 and out["plasma_l2"] == 1


def test_ideal_frame_is_quantized_interstitial_at_reported_slots() -> None:
    plasma, gi, cgm = _base()
    gi[:] = 101.3
    cgm[::3] = np.nan
    frame, truth = _patient("s03", plasma, gi, cgm)
    ideal = ideal_sensor_frame(frame, truth)
    assert len(ideal) == int(np.isfinite(cgm).sum())
    assert np.allclose(ideal[schema.GLUCOSE], quantize_mgdl(np.array([101.3]))[0])
    full = plasma_truth_frame(frame, truth)
    assert len(full) == SLOTS and (full[schema.SEGMENT_ID] == 0).all()


def test_count_gate_and_step0_rule() -> None:
    rule = CoverageGate()
    spread = {f"s{i:02d}": 10 for i in range(1, 6)} | {"s06": 0}
    one = {"s01": 40, "s02": 12, "s03": 0}
    g = count_gate(spread, rule)
    assert g["G1"] == {"n": 5, "pass": True} and g["G2"]["largest_share"] == pytest.approx(0.2)
    assert g["G2"]["pass"]
    h = count_gate(one, rule)
    assert not h["G1"]["pass"] and h["G2"]["largest_patient"] == "s01" and not h["G2"]["pass"]
    assert count_gate({"s01": 0}, rule)["G2"] == {
        "largest_patient": None,
        "largest_share": None,
        "pass": False,
    }

    def cell(n: int, d: int, counts: dict) -> dict:
        return {"n_patients": n, "days": d, "plasma_gate": count_gate(counts, rule)}

    # one replicate passing is not enough; both replicates at one cell is
    assert step0_rule([cell(18, 90, spread), cell(18, 90, one)])["verdict"] == "physiology first"
    out = step0_rule([cell(18, 90, spread), cell(18, 90, one), cell(27, 270, spread)] * 1)
    assert out["verdict"] == "physiology first"  # 27 x 270 has a single replicate here
    both = step0_rule([cell(27, 270, spread), cell(27, 270, spread), cell(18, 90, one)])
    assert both == {"cells_passing_both_replicates": [[27, 270]], "verdict": "sensor first"}


def test_basal_cap_report_splits_capped_and_uncapped() -> None:
    patients = [
        {"patient_id": "s01", "regimen": "met", "basal_capped": False},
        {"patient_id": "s02", "regimen": "basal", "basal_capped": True},
        {"patient_id": "s03", "regimen": "basal", "basal_capped": False},
        {"patient_id": "s04", "regimen": "basal_bolus", "basal_capped": True},
        {"patient_id": "s05", "regimen": "basal_bolus", "basal_capped": True},
    ]
    l0 = {"s01": 0, "s02": 0, "s03": 14, "s04": 7, "s05": 21}
    out = basal_cap_report(patients, l0, days=70)  # 10 weeks
    assert out["basal"]["capped"] == {
        "n": 1,
        "plasma_l0_per_week": {"median": 0.0, "min": 0.0, "max": 0.0},
    }
    assert out["basal"]["uncapped"]["plasma_l0_per_week"]["median"] == pytest.approx(1.4)
    assert out["basal_bolus"]["capped"]["n"] == 2
    assert out["basal_bolus"]["capped"]["plasma_l0_per_week"]["median"] == pytest.approx(1.4)
    assert out["basal_bolus"]["uncapped"] == {"n": 0, "plasma_l0_per_week": None}


def test_part_b_sensor_error_by_plasma_range() -> None:
    plasma, gi, cgm = _base()
    plasma[: 100 * 5] = 60.0  # slots 0-99: plasma 60
    plasma[100 * 5 : 200 * 5] = 200.0  # slots 100-199: plasma 200
    cgm[:100] = 66.0  # +6 mg/dL, 10 %
    cgm[100:200] = 180.0  # -20 mg/dL, 10 %
    cgm[200:210] = np.nan  # not read
    frame, truth = _patient("s01", plasma, gi, cgm)
    out = sensor_error_by_range(frame, {"s01": truth})
    assert out["lt70"] == {"readings": 100, "mard_pct": pytest.approx(10.0), "mad_mgdl": 6.0}
    assert out["gt180"]["readings"] == 100 and out["gt180"]["mad_mgdl"] == pytest.approx(20.0)
    q120 = abs(quantize_mgdl(np.array([120.0]))[0] - 120.0)  # the base CGM is quantized
    assert out["70_180"]["readings"] == SLOTS - 210
    assert out["70_180"]["mad_mgdl"] == pytest.approx(q120)


def test_part_b_false_lows_by_regimen() -> None:
    regimens = {"s01": "met", "s02": "met", "s03": "basal"}
    events = [
        {"patient_id": "s01", "plasma_nadir": 75.0},
        {"patient_id": "s01", "plasma_nadir": 65.0},
        {"patient_id": "s03", "plasma_nadir": 90.0},
    ]
    out = false_lows(events, regimens, days=14)  # 2 weeks
    assert out["all"]["false_lows"] == 2 and out["all"]["false_low_share"] == pytest.approx(2 / 3)
    assert out["met"]["false_lows_per_patient_week"] == pytest.approx(1 / 4)
    assert out["basal"] == {
        "patients": 1,
        "cgm_l0_events": 1,
        "false_lows": 1,
        "false_low_share": 1.0,
        "false_lows_per_patient_week": 0.5,
    }
