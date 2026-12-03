"""Basal logging convention (v2.0/dataset-option, Part C): a logged glargine dose is written
as dose / 288 per 5-min slot over the 24 h after injection ("spread_24h"), or as one entry at
injection ("pen", the v2.0/t2dm-simulator convention). Only the log changes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import SimKnobs, load_config
from cgm.data import schema
from cgm.sim import simulate_cohort
from cgm.sim.fidelity import iob_by_hour

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(REPO_ROOT / "config.yaml")
KNOBS = SimKnobs(intake_shortfall_p=0.1, rescue_delay_median_min=20)
DAYS = 6


def _cohort(log: str, regimen: str = "basal"):
    beh = CFG.sim.behaviour.model_copy(update={"basal_log": log})
    sim = CFG.sim.model_copy(update={"behaviour": beh})
    return simulate_cohort(sim, n_patients=2, days=DAYS, seed=5, regimen=regimen, knobs=KNOBS)


@pytest.fixture(scope="module")
def pair():
    return _cohort("pen"), _cohort("spread_24h")


def test_the_simulated_dataset_uses_the_spread_log() -> None:
    assert CFG.sim.behaviour.basal_log == "pen"  # the cgm simulate baseline
    sim = load_config(REPO_ROOT / "config.yaml", ["dataset=sim_t2dm"]).sim
    assert sim.behaviour.basal_log == "spread_24h"


def test_only_the_insulin_log_changes(pair) -> None:
    pen, spread = pair
    cols = [c for c in schema.CANONICAL_COLUMNS if c != schema.INSULIN]
    pd.testing.assert_frame_equal(pen.frame[cols], spread.frame[cols])
    for pid in pen.truth:
        pd.testing.assert_frame_equal(pen.truth[pid], spread.truth[pid])
    assert [p["insulin_entries"] for p in pen.metadata["patients"]] == [
        p["insulin_entries"] for p in spread.metadata["patients"]
    ]


def test_each_logged_dose_is_spread_over_24_h(pair) -> None:
    _, spread = pair
    for p in spread.metadata["patients"]:
        log = spread.frame.loc[
            spread.frame[schema.PATIENT_ID] == p["patient_id"], schema.INSULIN
        ].to_numpy()
        expected = np.zeros(len(log))
        for e in p["insulin_entries"]:
            if e["kind"] == "basal" and e["logged"]:
                expected[e["slot"] : e["slot"] + 288] += e["units"] / 288
        np.testing.assert_allclose(log, expected, rtol=0, atol=1e-12)


def test_pen_log_is_one_entry_per_dose(pair) -> None:
    pen, _ = pair
    for p in pen.metadata["patients"]:
        log = pen.frame.loc[pen.frame[schema.PATIENT_ID] == p["patient_id"], schema.INSULIN]
        logged = [e for e in p["insulin_entries"] if e["logged"]]
        assert int((log.to_numpy() > 0).sum()) == len(logged)
        assert log.sum() == pytest.approx(sum(e["units"] for e in logged))


def test_spread_iob_is_flat_over_the_day(pair) -> None:
    pen, spread = pair
    days = spread.frame[schema.DAY_INDEX]
    mid = (days >= 2) & (days < DAYS - 1)  # whole days with yesterday's dose still logging
    spread_iob = iob_by_hour(spread.frame[mid], CFG)["median"]
    pen_iob = iob_by_hour(pen.frame[mid], CFG)["median"]
    assert spread_iob.max() / spread_iob.min() < 1.5
    assert pen_iob.max() / max(pen_iob.min(), 1e-9) > 5


def test_rapid_insulin_is_still_one_entry(pair) -> None:
    spread = _cohort("spread_24h", regimen="basal_bolus")
    for p in spread.metadata["patients"]:
        log = spread.frame.loc[
            spread.frame[schema.PATIENT_ID] == p["patient_id"], schema.INSULIN
        ].to_numpy()
        basal = np.zeros(len(log))
        for e in p["insulin_entries"]:
            if e["kind"] == "basal" and e["logged"]:
                basal[e["slot"] : e["slot"] + 288] += e["units"] / 288
        rapid = log - basal
        logged = [e for e in p["insulin_entries"] if e["logged"] and e["kind"] != "basal"]
        assert int((rapid > 1e-9).sum()) == len({e["slot"] for e in logged})
