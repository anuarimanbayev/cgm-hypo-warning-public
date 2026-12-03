"""Event-coverage gate and the simulated fixed-split rule (v2.0/dataset-option, pre-registered).

Synthetic frames only: flat 150 mg/dL with 30-min dips to 60 mg/dL at chosen days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import CoverageGate, LabelConfig, SplitConfig
from cgm.data import schema
from cgm.sim.coverage import coverage_gate, patient_counts, sim_fixed_split

DAYS = 10
SLOTS = DAYS * 288
SPLIT = SplitConfig(val_patients=None, test_patients=None, val_patient_frac=0, test_patient_frac=0)
LABELS = LabelConfig()


def _patient(pid: str, dip_days: list[float], depth: float = 60.0) -> pd.DataFrame:
    g = np.full(SLOTS, 150.0)
    for d in dip_days:
        s = int(d * 288)
        g[s : s + 6] = depth
    return pd.DataFrame(
        {
            schema.PATIENT_ID: pid,
            schema.TIMESTAMP: pd.date_range("2000-01-01", periods=SLOTS, freq="5min", tz="UTC"),
            schema.SEGMENT_ID: 0,
            schema.DAY_INDEX: np.arange(SLOTS) // 288,
            schema.SAMPLING_MIN: 5,
            schema.GLUCOSE: g,
        }
    )


def _cohort(events: dict[str, int]) -> pd.DataFrame:
    """Patient -> number of dips, spread over the first 7 days (all in the fit period)."""
    parts = [
        _patient(pid, list(np.linspace(0.2, 7.0, n)) if n else []) for pid, n in events.items()
    ]
    return pd.concat(parts, ignore_index=True)


def _gate(df: pd.DataFrame, split: SplitConfig = SPLIT, **kw) -> dict:
    return coverage_gate(df, LABELS, split, CoverageGate(**kw), 5, 30, seed=0)


def test_counts_events_and_fit_rows() -> None:
    df = _cohort({"s01": 12, "s02": 0})
    c = patient_counts(df, LABELS, SPLIT, CoverageGate(), 5, 30).set_index("patient")
    assert c.loc["s01", "l0"] == 12 and c.loc["s01", "fit_l0"] == 12
    assert c.loc["s01", "l2"] == 0 and c.loc["s01", "l1"] == 12
    assert c.loc["s02", "l0"] == 0 and c.loc["s02", "fit_l0_positive_rows"] == 0
    # one 30-min dip: rows t whose 60-min window (t, t + 60] reaches it -> 12 + 5 = 17 rows
    assert c.loc["s01", "fit_l0_positive_rows"] == 12 * 17


def test_holdout_events_are_not_fit_events() -> None:
    df = _patient("s01", [1.0, 9.5])  # day 9.5 is in the last 20 % (holdout)
    c = patient_counts(df, LABELS, SPLIT, CoverageGate(), 5, 30).set_index("patient")
    assert c.loc["s01", "l0"] == 2 and c.loc["s01", "fit_l0"] == 1


def test_level2_counted() -> None:
    df = _patient("s01", [1.0, 2.0], depth=50.0)
    c = patient_counts(df, LABELS, SPLIT, CoverageGate(), 5, 30).set_index("patient")
    assert c.loc["s01", "l2"] == 2 and c.loc["s01", "l1"] == 0


def test_gate_passes_on_spread_events() -> None:
    df = _cohort({f"s0{i}": 12 for i in range(1, 7)})
    r = _gate(df)
    assert r["G1"]["n"] == 6 and r["G2"]["largest_share"] == pytest.approx(1 / 6)
    assert r["pass"]


def test_g1_fails_with_too_few_eventful_patients() -> None:
    df = _cohort({"s01": 12, "s02": 12, "s03": 12, "s04": 12, "s05": 9, "s06": 9})
    r = _gate(df)
    assert r["G1"]["n"] == 4 and not r["G1"]["pass"] and not r["pass"]


def test_g2_fails_when_one_patient_dominates() -> None:
    df = _cohort({"s01": 60, "s02": 12, "s03": 12, "s04": 12, "s05": 12})
    r = _gate(df)
    assert r["G2"]["largest_patient"] == "s01"
    assert r["G2"]["largest_share"] == pytest.approx(60 / 108)
    assert not r["G2"]["pass"] and not r["pass"]


def test_g2_fails_with_no_events() -> None:
    r = _gate(_cohort({"s01": 0, "s02": 0}))
    assert r["G2"]["largest_share"] is None and not r["G2"]["pass"]


def test_g3_needs_events_not_only_rows() -> None:
    # 6 patients x 4 events: a fold's fit holds 20 events and 20 x 17 = 340 rows -> pass;
    # at 3 events each: 15 events, 255 rows -> fails on events although rows clear 100
    ok = _gate(
        _cohort({f"s0{i}": 4 for i in range(1, 7)}),
        min_patients=0,
        min_events_per_patient=1,
        max_patient_share=1,
    )
    assert ok["G3"]["pass"]
    few = _gate(
        _cohort({f"s0{i}": 3 for i in range(1, 7)}),
        min_patients=0,
        min_events_per_patient=1,
        max_patient_share=1,
    )
    fold = few["G3"]["folds"][0]
    assert fold["l0_events"] == 15 and fold["l0_positive_rows"] == 255
    assert not fold["pass"] and not few["G3"]["pass"]


def test_g3_needs_rows_too() -> None:
    r = _gate(
        _cohort({f"s0{i}": 4 for i in range(1, 7)}),
        min_patients=0,
        min_events_per_patient=1,
        max_patient_share=1,
        min_fit_positive_rows=400,
    )
    assert not r["G3"]["pass"]


def test_g3_fold_leaves_its_test_patient_out() -> None:
    df = _cohort({"s01": 30, "s02": 0, "s03": 0})
    r = _gate(df, min_patients=0, min_events_per_patient=1, max_patient_share=1)
    by = {f["test_patient"]: f for f in r["G3"]["folds"]}
    assert by["s01"]["l0_events"] == 0 and not by["s01"]["pass"]
    assert by["s02"]["l0_events"] == 30 and by["s02"]["pass"]


def test_g3_checks_the_fixed_split_train_fit() -> None:
    df = _cohort({"s01": 30, "s02": 30, "s03": 0})
    split = SPLIT.model_copy(update={"val_patients": ["s01"], "test_patients": ["s02"]})
    r = _gate(df, split, min_patients=0, min_events_per_patient=1, max_patient_share=1)
    fixed = r["G3"]["fixed_split_train_fit"]
    assert fixed["train_patients"] == ["s03"] and fixed["l0_events"] == 0
    assert not fixed["pass"] and not r["G3"]["pass"]


# ------------------------------------------------------------------ fixed-split rule

REGIMEN_DRUGS = {
    "met": ["metformin"],
    "met_su": ["metformin", "sulfonylurea"],
    "basal": ["metformin", "glargine"],
    "basal_bolus": ["glargine", "rapid_analog"],
}
CYCLE = ["met", "basal", "met_su", "basal_bolus", "met", "basal", "met_su", "basal_bolus", "met"]


def _meta(cycle: list[str] = CYCLE) -> list[dict]:
    return [
        {
            "patient_id": f"s{k + 1:02d}",
            "regimen": r,
            "drugs": REGIMEN_DRUGS[r],
            "sampling_min": 15 if k % 3 == 2 else 5,
        }
        for k, r in enumerate(cycle)
    ]


def test_fixed_split_rule_on_the_realistic_cycle() -> None:
    assert sim_fixed_split(_meta()) == {"val_patients": ["s03"], "test_patients": ["s04", "s06"]}


def test_fixed_split_rule_ignores_input_order() -> None:
    assert sim_fixed_split(list(reversed(_meta()))) == sim_fixed_split(_meta())


def test_fixed_split_rule_matches_the_simulator_cycle(config) -> None:
    from cgm.sim.params import regimen_cycle, sampling_for

    sim = config.sim
    cycle = regimen_cycle(sim.presets["realistic"].regimen_mix)
    regimens = [cycle[k % 10] for k in range(9)]
    assert regimens == CYCLE
    assert [sampling_for(k, sim.sensor.fifteen_min_every) for k in range(9)] == [
        15 if k % 3 == 2 else 5 for k in range(9)
    ]


def test_fixed_split_rule_raises_without_two_coarse_eligible() -> None:
    with pytest.raises(ValueError, match="15-min"):
        sim_fixed_split(_meta(["met"] * 9))
