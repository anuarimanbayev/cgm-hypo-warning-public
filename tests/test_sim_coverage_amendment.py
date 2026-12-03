"""Plasma-confirmed gate (results doc section 7), the 9-group rule (section 8) and the
gate-status label (Part B outcome). Synthetic inputs only."""

from __future__ import annotations

import pytest

from cgm.config import GATE_FAILED_STATUS, CoverageGate, DatasetInfo, load_config
from cgm.sim.coverage import patient_groups, plasma_gate
from cgm.sim.prepare import CoverageStatusError, check_status

RULE = CoverageGate()  # G1: 5 patients with >= 10; G2: largest share <= 40 %


def _gate(ids: list[str], cgm_pass: bool = True) -> dict:
    return {"per_patient": [{"patient": p} for p in ids], "pass": cgm_pass}


def _events(pid: str, regimen: str, confirmed: int, false_low: int) -> list[dict]:
    return [{"patient_id": pid, "regimen": regimen, "plasma_nadir": 60.0}] * confirmed + [
        {"patient_id": pid, "regimen": regimen, "plasma_nadir": 75.0}
    ] * false_low


def test_plasma_gate_counts_only_confirmed_events() -> None:
    ids = [f"s{i:02d}" for i in range(1, 7)]
    ev = []
    for pid in ids[:5]:
        ev += _events(pid, "basal", 10, 30)  # 10 confirmed each: G1 = 5, largest 20 %
    ev += _events("s06", "met", 0, 40)
    out = plasma_gate(_gate(ids), ev, RULE)
    assert out["G1"] == {"n": 5, "pass": True}
    assert out["G2"]["largest_share"] == pytest.approx(0.2) and out["G2"]["pass"]
    assert out["false_low_share"]["all"] == pytest.approx(190 / 240)
    assert out["false_low_share"]["met_only"] == 1.0 and out["met_only_events"] == 40
    assert out["eligible"]
    assert not plasma_gate(_gate(ids, cgm_pass=False), ev, RULE)["eligible"]


def test_plasma_gate_fails_when_confirmed_events_concentrate() -> None:
    ids = ["s01", "s02", "s03"]
    ev = _events("s01", "basal_bolus", 36, 52) + _events("s02", "met", 10, 22)
    out = plasma_gate(_gate(ids), ev, RULE)
    assert out["G1"] == {"n": 2, "pass": False}
    assert out["G2"]["largest_patient"] == "s01" and not out["G2"]["pass"]
    assert out["confirmed_per_patient"] == {"s01": 36, "s02": 10, "s03": 0}
    assert not out["eligible"]


def test_plasma_gate_without_events() -> None:
    out = plasma_gate(_gate(["s01"]), [], RULE)
    assert out["G2"] == {"largest_patient": None, "largest_share": None, "pass": False}
    assert out["false_low_share"] == {"all": None, "met_only": None}


def _cohort(n: int) -> list[dict]:
    regs = ["met", "met_su", "basal", "basal_bolus"]
    return [
        {"patient_id": f"s{k:02d}", "regimen": regs[(k - 1) % 4], "sampling_min": (5, 15)[k % 2]}
        for k in range(1, n + 1)
    ]


def test_groups_reduce_to_lopo_at_nine() -> None:
    groups = patient_groups(_cohort(9))
    assert sorted(groups.values(), key=lambda g: int(g[1:])) == [f"g{i}" for i in range(1, 10)]


def test_groups_deal_round_robin_by_regimen_rate_id() -> None:
    cohort = _cohort(18)
    groups = patient_groups(cohort)
    order = sorted(
        cohort,
        key=lambda p: (
            ["met", "met_su", "basal", "basal_bolus"].index(p["regimen"]),
            p["sampling_min"],
            p["patient_id"],
        ),
    )
    for i, p in enumerate(order):
        assert groups[p["patient_id"]] == f"g{i % 9 + 1}"
    sizes = {g: list(groups.values()).count(g) for g in set(groups.values())}
    assert set(sizes.values()) == {2}
    assert patient_groups(list(reversed(cohort))) == groups  # input order does not matter


def test_display_carries_the_status() -> None:
    info = DatasetInfo(
        kind="simulator",
        label="Simulated T2DM",
        preset="realistic",
        id_prefix="s",
        status=GATE_FAILED_STATUS,
    )
    assert info.display == "Simulated T2DM (realistic, coverage gate failed)"
    assert DatasetInfo().display == "BrisT1D (T1D)" and DatasetInfo().status is None


def test_status_must_match_the_gate() -> None:
    cfg = load_config("config.yaml", ["dataset=sim_t2dm"])
    check_status(cfg, passed=False)  # labelled failed, fails: fine
    with pytest.raises(CoverageStatusError, match="passes the coverage gate"):
        check_status(cfg, passed=True)
    bare = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"status": None})})
    check_status(bare, passed=True)
    with pytest.raises(CoverageStatusError, match="fails the coverage gate"):
        check_status(bare, passed=False)


def test_near_threshold_splits_sensor_error_from_lag() -> None:
    import numpy as np
    import pandas as pd

    from cgm.data import schema
    from cgm.sim.cohort import SimResult
    from cgm.sim.fidelity import near_threshold

    n_slots = 4
    minutes = n_slots * 5
    g = np.full(minutes, 100.0)
    g[0], g[5], g[10] = 72.0, 75.0, 85.0  # plasma at the readings: 72, 75, 85, 100
    gi = g - 2.0  # interstitial 2 below plasma
    frame = pd.DataFrame(
        {
            schema.PATIENT_ID: "s01",
            schema.TIMESTAMP: pd.date_range("2000-01-01", periods=n_slots, freq="5min", tz="UTC"),
            schema.GLUCOSE: [62.0, 73.0, np.nan, 99.0],  # 3rd slot: no reading
        }
    )
    truth = {"s01": pd.DataFrame({"G": g, "Gi": gi})}
    out = near_threshold(SimResult(frame=frame, metadata={}, truth=truth), {"s01": "met"})
    met = out["met"]
    assert met == out["all"] and met["patients"] == 1
    assert met["plasma_70_80_share"] == pytest.approx(2 / minutes)  # minutes 0 and 5
    assert met["cgm_minus_plasma"]["n"] == 2  # readings at plasma 72 and 75 (85 unread)
    assert met["cgm_minus_plasma"]["p50"] == pytest.approx((-10 + -2) / 2)
    assert met["lag_interstitial_minus_plasma"]["p50"] == pytest.approx(-2.0)
    assert met["sensor_cgm_minus_interstitial"]["p50"] == pytest.approx((-8 + 0) / 2)
    assert met["false_low_reading_share"] == pytest.approx(0.5)  # 62 while plasma 72
