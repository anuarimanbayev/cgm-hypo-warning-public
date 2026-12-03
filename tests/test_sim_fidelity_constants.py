"""The fidelity card's T1D reference constants (v2.1/brist1d-open-public, step 2), test-first.

P13 (share of fast glucose changes per sensor rate) and P14 (readings per day and segments per
90 days per sensor rate) are contrast targets taken from a real T1D cohort. Since v2.1 they come
from BrisT1D-Open (CC BY 4.0, 18 patients), under a written rule:

- P13: the median over the cohort's patients at that sensor rate, 3 decimals;
- P14: min-max over the cohort's patients at that rate, rounded outward to integers.

``population_card`` takes the constants as optional arguments so a card can be scored against
another reference (the step 2 rescore scores the same simulated cohort against both). The
values themselves are checked against the data by a private test, since the data is not here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cgm.sim import fidelity

MARD = 9.0  # cohort MARD (%) passed to the card; the reference checks do not read it


def _per() -> pd.DataFrame:
    """A small synthetic per-patient table with every column the card reads."""
    rows = []
    regimens = ["basal", "basal_bolus", "met", "met_su"]
    for i in range(8):
        rate = 15 if i % 3 == 0 else 5
        rows.append(
            {
                "patient_id": f"s{i + 1:02d}",
                "regimen": regimens[i % 4],
                "sampling_min": rate,
                "mean_mgdl": 160.0,
                "cv_pct": 25.0,
                "tir_pct": 70.0,
                "tbr70_pct": 0.5,
                "tbr54_pct": 0.1,
                "carb_entries_per_day": 3.0,
                "dg_gt2_share": 0.05,
                "dg_gt3_share": 0.01,
                "readings_per_day": 280.0 if rate == 5 else 92.0,
                "segments_per_90d": 12.0 if rate == 5 else 30.0,
                "l0_events": 1,
                "l1_events": 0,
                "l2_events": 0,
                "l0_per_week": 0.3,
                "l1_per_week": 0.0,
                "l2_per_week": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_constants_are_named_for_the_open_reference() -> None:
    assert hasattr(fidelity, "P13_T1D_OPEN") and hasattr(fidelity, "P14_T1D_OPEN_RANGES")
    assert not hasattr(fidelity, "P13_BRIST1D") and not hasattr(fidelity, "P14_RANGES")


def test_constants_follow_the_written_rule_shape() -> None:
    p13, p14 = fidelity.P13_T1D_OPEN, fidelity.P14_T1D_OPEN_RANGES
    assert set(p13) == set(p14) == {5, 15}
    for rate, (s2, s3) in p13.items():
        assert 0 < s3 < s2 < 1, rate
        assert round(s2, 3) == s2 and round(s3, 3) == s3, rate  # medians to 3 decimals
    for rate, ranges in p14.items():
        for lo, hi in ranges:
            assert isinstance(lo, int) and isinstance(hi, int) and lo < hi, rate  # outward ints


def test_card_defaults_to_the_module_constants() -> None:
    per = _per()
    assert fidelity.population_card(per, MARD) == fidelity.population_card(
        per, MARD, ref_p13=fidelity.P13_T1D_OPEN, ref_p14=fidelity.P14_T1D_OPEN_RANGES
    )


def test_card_scores_against_the_constants_it_is_given() -> None:
    per = _per()
    tight = {5: (0.01, 0.002), 15: (0.01, 0.002)}
    loose = {5: (0.5, 0.5), 15: (0.5, 0.5)}
    wide = {5: ((0, 1000), (0, 1000)), 15: ((0, 1000), (0, 1000))}
    narrow = {5: ((1, 2), (1, 2)), 15: ((1, 2), (1, 2))}
    assert not fidelity.population_card(per, MARD, ref_p13=tight, ref_p14=wide)["P13"]["pass"]
    assert fidelity.population_card(per, MARD, ref_p13=loose, ref_p14=wide)["P13"]["pass"]
    assert fidelity.population_card(per, MARD, ref_p13=loose, ref_p14=wide)["P14"]["pass"]
    assert not fidelity.population_card(per, MARD, ref_p13=loose, ref_p14=narrow)["P14"]["pass"]
    rule = fidelity.population_card(per, MARD, ref_p13=loose, ref_p14=wide)["P13"]["by_rate"][5][
        "rule"
    ]
    assert "0.5" in rule  # the rule text names the constants actually used


def test_other_checks_do_not_depend_on_the_reference() -> None:
    per = _per()
    a = fidelity.population_card(per, MARD, ref_p13={5: (0.5, 0.5), 15: (0.5, 0.5)})
    b = fidelity.population_card(per, MARD, ref_p13={5: (0.01, 0.002), 15: (0.01, 0.002)})
    for k in a:
        if k not in ("P13",):
            assert a[k] == b[k] or (
                isinstance(a[k].get("value"), float) and np.isnan(a[k]["value"])
            ), k
