"""The demo patient rule (v2.0/public-demo plan, "Demo patient rule"), on synthetic dicts.

Rule: the patient with the most plasma-confirmed l0 events in the cohort's
``coverage_gate.json`` (``plasma.confirmed_per_patient``); ties go to the lowest id; no patient
with >= 1 confirmed event stops the build. It reads that one aggregate field and nothing else.
"""

from __future__ import annotations

import pytest

from cgm.demo.patient import NoEligiblePatient, select_demo_patient


def _gate(counts: dict[str, int]) -> dict:
    # other gate fields present, as in the real report, to show the rule ignores them
    return {
        "cgm": {"G1": {"eventful_patients": ["s09"], "n": 1, "pass": False}},
        "plasma": {"confirmed_per_patient": counts, "eligible": False},
        "pass": False,
    }


def test_most_plasma_confirmed_events_wins() -> None:
    assert select_demo_patient(_gate({"s01": 2, "s02": 7, "s03": 0, "s04": 5})) == "s02"


def test_ties_go_to_the_lowest_id() -> None:
    assert select_demo_patient(_gate({"s07": 4, "s03": 4, "s05": 1})) == "s03"


def test_reads_only_the_plasma_confirmed_counts() -> None:
    gate = _gate({"s01": 1, "s02": 3})
    gate["cgm"]["G1"]["eventful_patients"] = ["s01"]  # CGM events disagree: ignored
    assert select_demo_patient(gate) == "s02"


@pytest.mark.parametrize("counts", [{}, {"s01": 0, "s02": 0}])
def test_no_confirmed_event_stops(counts: dict[str, int]) -> None:
    with pytest.raises(NoEligiblePatient, match="stop and ask"):
        select_demo_patient(_gate(counts))


def test_missing_plasma_block_stops() -> None:
    with pytest.raises(NoEligiblePatient):
        select_demo_patient({"cgm": {}, "pass": False})
