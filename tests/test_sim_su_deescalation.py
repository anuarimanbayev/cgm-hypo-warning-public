"""Lever 1, sulfonylurea de-escalation (v2.0/dataset-option; parameters pre-registered in the
results doc, section 3): 2 rescue episodes within 7 days lower the breakfast SU dose
1.0 -> 0.5 -> 0 from the next day; the count restarts after a step; no re-escalation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cgm.config import SimKnobs, SuDeescalation, load_config
from cgm.sim import simulate_cohort
from cgm.sim.cohort import MIN_PER_DAY, _trigger_day, episode_start_days

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = load_config(REPO_ROOT / "config.yaml").sim
DATASET = load_config(REPO_ROOT / "config.yaml", ["dataset=sim_t2dm"]).sim
KNOBS = SimKnobs(intake_shortfall_p=0.0, rescue_delay_median_min=5.0)  # the emitted knobs
RULE = SuDeescalation(enabled=True)


def _rescues(minutes: list[int], n_days: int = 30) -> np.ndarray:
    r = np.zeros(n_days * MIN_PER_DAY)
    r[minutes] = 15.0
    return r


def test_configs() -> None:
    assert not BASE.behaviour.su_deescalation.enabled
    rule = DATASET.behaviour.su_deescalation
    assert rule.enabled and (rule.min_episodes, rule.window_days, rule.steps) == (2, 7, [0.5, 0.0])
    with pytest.raises(ValueError, match="fall"):
        SuDeescalation(steps=[0.5, 0.7])
    with pytest.raises(ValueError, match="fall"):
        SuDeescalation(steps=[1.0])


def test_repeat_rescues_are_one_episode() -> None:
    day = MIN_PER_DAY
    r = _rescues([100, 115, 130, 400, 2 * day + 10, 2 * day + 25])
    assert episode_start_days(r, 15).tolist() == [0, 0, 2]  # 100-130 one episode; 400 new


def test_trigger_needs_two_episodes_inside_the_window() -> None:
    assert _trigger_day(np.array([0, 7]), 0, RULE) is None  # 8 days apart
    assert _trigger_day(np.array([0, 6]), 0, RULE) == 6
    assert _trigger_day(np.array([3, 3]), 0, RULE) == 3
    assert _trigger_day(np.array([3, 4, 5]), 4, RULE) == 5  # count restarts at day 4
    assert _trigger_day(np.array([]), 0, RULE) is None


@pytest.fixture(scope="module")
def runs():
    """s01..s07 (s03 and s07 take a sulfonylurea; s07 is the hypo-prone draw), 30 days, no
    burn-in so that the first step falls inside the emitted horizon."""
    on = DATASET.model_copy(update={"days": 30, "burn_in_days": 0})
    off_beh = DATASET.behaviour.model_copy(update={"su_deescalation": SuDeescalation()})
    off = on.model_copy(update={"behaviour": off_beh})
    kw = {"n_patients": 7, "days": 30, "knobs": KNOBS}
    return simulate_cohort(off, **kw), simulate_cohort(on, **kw)


def _meta(result, pid: str) -> dict:
    return next(p for p in result.metadata["patients"] if p["patient_id"] == pid)


def test_hypo_prone_su_patient_steps_down(runs) -> None:
    off, on = runs
    steps = _meta(on, "s07")["su_steps"]
    assert [s["dose"] for s in steps] == [0.5, 0.0][: len(steps)] and steps
    assert _meta(off, "s07")["su_steps"] == []
    assert on.metadata["su_deescalated"] >= 1
    rescues_off = int((off.truth["s07"]["rescue_g"] > 0).sum())
    rescues_on = int((on.truth["s07"]["rescue_g"] > 0).sum())
    assert rescues_on < rescues_off


def test_minutes_before_the_first_step_are_identical(runs) -> None:
    off, on = runs
    first = _meta(on, "s07")["su_steps"][0]["day"]  # emitted day index of the lower dose
    assert first >= 1
    end = first * MIN_PER_DAY
    for col in ("G", "C_su", "rescue_g"):
        np.testing.assert_array_equal(
            off.truth["s07"][col].to_numpy()[:end], on.truth["s07"][col].to_numpy()[:end]
        )
    assert not np.array_equal(
        off.truth["s07"]["C_su"].to_numpy(), on.truth["s07"]["C_su"].to_numpy()
    )


def test_patients_without_a_sulfonylurea_are_untouched(runs) -> None:
    off, on = runs
    for p in on.metadata["patients"]:
        if "sulfonylurea" in p["drugs"]:
            continue
        assert p["su_steps"] == []
        np.testing.assert_array_equal(
            off.truth[p["patient_id"]]["G"].to_numpy(), on.truth[p["patient_id"]]["G"].to_numpy()
        )
