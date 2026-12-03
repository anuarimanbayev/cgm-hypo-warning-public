"""Hypo-level heads (none / l1 / l2), test-first.

Spec: docs/plans/v1.1-model-battery.md, "Hypo levels" and test 4. Cumulative: calibrated
P(l0) and P(l2), P(l2) <- min(P(l2), P(l0)), P(l1) = P(l0) - P(l2). Multiclass: one-vs-rest
isotonic, then each row divided by its sum (a 0-sum row gets the calibration rows' class
shares). OvO: majority vote, ties to the more severe class, no probabilities.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import CalibrationConfig
from cgm.models.calibration import Calibrator
from cgm.models.levels import (
    L1,
    L2,
    NONE,
    OVO_PAIRS,
    MulticlassCalibrator,
    MultinomialHGB,
    OvOHGB,
    OvRHGB,
    class_sample_weight,
    combine_cumulative,
    ovo_vote,
    three_class,
)

ISO = CalibrationConfig(method="isotonic")
TINY = {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5}


def level_data(n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = rng.uniform(40, 200, n)
    X = pd.DataFrame({"glucose_mgdl": g, "noise": rng.normal(size=n)})
    nadir = g - rng.uniform(0, 30, n)
    y3 = np.where(nadir < 54, L2, np.where(nadir < 70, L1, NONE)).astype(float)
    return X, y3


# --------------------------------------------------------------- labels, weights


def test_three_class_from_l0_and_l2() -> None:
    y0 = np.array([0, 1, 1, np.nan])
    y2 = np.array([0, 0, 1, np.nan])
    out = three_class(y0, y2)
    np.testing.assert_array_equal(out[:3], [NONE, L1, L2])
    assert np.isnan(out[3])


def test_class_weights_from_the_rows_passed() -> None:
    y3 = np.array([0, 0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(class_sample_weight(y3), [1, 1, 1, 1, 2, 2, 4])


# ------------------------------------------------------------------ cumulative


def test_cumulative_clips_l2_to_l0_on_adversarial_inputs() -> None:
    p0 = np.array([0.2, 0.5, 0.0, 1.0])
    p2 = np.array([0.6, 0.1, 0.3, 1.0])  # an l2 calibrator above the l0 one
    q0, q1, q2 = combine_cumulative(p0, p2)
    np.testing.assert_array_equal(q0, p0)
    np.testing.assert_array_equal(q2, [0.2, 0.1, 0.0, 1.0])
    np.testing.assert_allclose(q1, [0.0, 0.4, 0.0, 0.0])
    assert (q2 <= q0).all() and (q1 >= 0).all()
    np.testing.assert_allclose(q1 + q2, q0)


def test_cumulative_after_two_calibrators() -> None:
    rng = np.random.default_rng(1)
    raw = rng.uniform(size=400)
    y0 = (raw > 0.5).astype(int)
    y2 = (raw > 0.3).astype(int)  # deliberately inconsistent: "l2" more common than l0
    p0 = Calibrator(ISO).fit(raw, y0).transform(raw)
    p2 = Calibrator(ISO).fit(raw, y2).transform(raw)
    assert (p2 > p0).any()
    q0, q1, q2 = combine_cumulative(p0, p2)
    assert (q2 <= q0).all() and (q1 >= 0).all()


# ------------------------------------------------------------------ multiclass


def test_multiclass_calibrator_rows_sum_to_one(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    y3 = rng.integers(0, 3, 600).astype(float)
    scores = np.clip(np.eye(3)[y3.astype(int)] * 0.6 + rng.uniform(0, 0.4, (600, 3)), 0, 1)
    cal = MulticlassCalibrator(ISO).fit(scores, y3)
    out = cal.transform(scores)
    assert out.shape == (600, 3)
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert ((out >= 0) & (out <= 1)).all()
    cal.save(tmp_path / "c.joblib")
    np.testing.assert_array_equal(
        MulticlassCalibrator.load(tmp_path / "c.joblib").transform(scores), out
    )


def test_a_zero_sum_row_gets_the_calibration_class_shares() -> None:
    # each class is positive only where its own score is high, so low scores map to 0
    y3 = np.array([0] * 6 + [1] * 3 + [2] * 1, dtype=float)
    scores = np.zeros((10, 3))
    scores[np.arange(10), y3.astype(int)] = 0.9
    scores[scores == 0] = 0.5
    cal = MulticlassCalibrator(ISO).fit(scores, y3)
    out = cal.transform(np.array([[0.1, 0.1, 0.1]]))
    np.testing.assert_allclose(out[0], [0.6, 0.3, 0.1])


def test_multinomial_and_ovr_give_three_scores(tmp_path: Path) -> None:
    X, y3 = level_data()
    w = class_sample_weight(y3)
    for cls in (MultinomialHGB, OvRHGB):
        model = cls(TINY, seed=0).fit(X, y3, sample_weight=w)
        p = model.predict_proba3(X)
        assert p.shape == (len(X), 3) and ((p >= 0) & (p <= 1)).all()
        if cls is MultinomialHGB:
            np.testing.assert_allclose(p.sum(axis=1), 1.0)
        assert (p.argmax(axis=1) == y3).mean() > 0.5
        model.save(tmp_path / f"{cls.name}.joblib")
        np.testing.assert_array_equal(
            cls.load(tmp_path / f"{cls.name}.joblib").predict_proba3(X), p
        )


# ------------------------------------------------------------------------- OvO


def test_ovo_has_no_probabilities() -> None:
    assert not hasattr(OvOHGB, "predict_proba")
    assert not hasattr(OvOHGB, "predict_proba3")


def test_ovo_three_way_tie_goes_to_the_most_severe_class() -> None:
    one = np.array([1.0])
    zero = np.array([0.0])
    # (0, 1) votes 1, (0, 2) votes 0, (1, 2) votes 2: one vote each
    assert ovo_vote({(0, 1): one, (0, 2): zero, (1, 2): one})[0] == L2
    # (0, 1) votes 0, (0, 2) votes 0: none wins with two votes
    assert ovo_vote({(0, 1): zero, (0, 2): zero, (1, 2): one})[0] == NONE
    # (0, 1) votes 1, (0, 2) votes 0, (1, 2) votes 1: l1 wins with two votes
    assert ovo_vote({(0, 1): one, (0, 2): zero, (1, 2): zero})[0] == L1
    # 0.5 votes for the higher class of the pair
    half = np.array([0.5])
    assert ovo_vote({(0, 1): half, (0, 2): half, (1, 2): half})[0] == L2


def test_ovo_votes_and_round_trip(tmp_path: Path) -> None:
    X, y3 = level_data()
    model = OvOHGB(TINY, seed=0).fit(X, y3, sample_weight=class_sample_weight(y3))
    votes = model.predict_votes(X)
    assert set(np.unique(votes)) <= {NONE, L1, L2}
    assert (votes == y3).mean() > 0.5
    assert len(OVO_PAIRS) == 3
    model.save(tmp_path / "ovo.joblib")
    np.testing.assert_array_equal(OvOHGB.load(tmp_path / "ovo.joblib").predict_votes(X), votes)


@pytest.mark.parametrize("cls", [MultinomialHGB, OvRHGB, OvOHGB])
def test_level_models_reject_rows_without_a_level(cls) -> None:
    X, y3 = level_data()
    y3 = y3.copy()
    y3[:10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cls(TINY, seed=0).fit(X, y3)
