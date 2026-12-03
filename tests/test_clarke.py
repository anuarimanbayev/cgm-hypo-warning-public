"""Spec for cgm.eval.clarke, written before the implementation (rule 6).

Convention: Clarke et al. 1987, conventional implementation. x = reference (measured CGM
glucose), y = prediction, both mg/dL. Zones are checked in the order A, E, C, D, else B;
the order decides points that satisfy more than one rule. Boundaries are in exact integer
form so floating point cannot move a point across a line:

    A: (x <= 70 and y <= 70) or (4x <= 5y <= 6x)
    E: (x <= 70 and y >= 180) or (x >= 180 and y <= 70)
    C: (70 <= x <= 290 and y >= x + 110) or (130 <= x <= 180 and 5y <= 7x - 910)
    D: (x >= 240 and 70 <= y <= 180) or (3x <= 175 and 70 <= y <= 180)
       or (3x >= 175 and x <= 70 and 5y >= 6x)

API pinned here:
    clarke_zone(ref, pred) -> 1-D ndarray of "A".."E"; scalars give a length-1 array.
    clarke_summary(ref, pred) -> {"n", "counts", "percent", "percent_AB"}, all five zones
    always present (zero if empty), percent on a 0-100 scale.

Validation (ValueError, checked in this order so each case raises for its own reason):
non-1-D input, length mismatch (no broadcasting, a scalar against a longer array is a
mismatch), empty input, NaN or inf, negative values, median of ref below 30 mg/dL.
0 mg/dL is allowed and there is no upper cap.

The units check runs on ref only: a real CGM cannot have a median below 30 mg/dL, while a
single low prediction such as (150, 25) is a legitimate zone C point. Mixed units are
caught at the pipeline level, not here. Consequence: a ref of 0 is valid only inside a
batch whose ref median is >= 30, so per-pair calls below use ref >= 30 and lower refs
appear only inside array calls.

The module is imported, not its names, so each test fails on its own until pass 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from cgm.eval import clarke

ZONES = ["A", "B", "C", "D", "E"]

KNOWN_POINTS = [
    # Interior
    pytest.param(100, 100, "A", id="A_identity"),
    pytest.param(100, 121, "B", id="B_above_plus20"),
    pytest.param(100, 79, "B", id="B_below_minus20"),
    pytest.param(60, 65, "A", id="A_both_in_hypo_box"),
    pytest.param(200, 150, "B", id="B_high_under_read_benign"),
    pytest.param(50, 200, "E", id="E_hypo_read_as_hyper"),
    pytest.param(250, 60, "E", id="E_hyper_read_as_hypo"),
    pytest.param(100, 215, "C", id="C_over_read_above_upper_line"),
    pytest.param(150, 25, "C", id="C_under_read_below_lower_line"),
    pytest.param(300, 100, "D", id="D_hyper_missed"),
    pytest.param(50, 100, "D", id="D_hypo_missed"),
    pytest.param(65, 90, "D", id="D_hypo_missed_wedge_above_6x_5"),
    # On boundaries
    pytest.param(100, 120, "A", id="A_plus20_inclusive"),
    pytest.param(100, 80, "A", id="A_minus20_inclusive"),
    pytest.param(70, 70, "A", id="A_hypo_box_corner_inclusive"),
    pytest.param(50, 71, "D", id="D_just_above_hypo_box"),
    pytest.param(100, 210, "C", id="C_upper_line_inclusive"),
    pytest.param(290, 400, "C", id="C_upper_line_right_end_inclusive"),
    pytest.param(240, 180, "D", id="D_right_band_corner_inclusive"),
    # Order decides: in more than one rule, first wins
    pytest.param(50, 70, "A", id="A_wins_over_D"),
    pytest.param(60, 180, "E", id="E_wins_over_D"),
    pytest.param(180, 70, "E", id="E_wins_over_C"),
    pytest.param(70, 180, "E", id="E_wins_over_C_D"),
    # Exactly on 5y = 7x - 910; 1.4 * 170 - 182 is not exactly 56 in floating point
    pytest.param(170, 56, "C", id="C_lower_line_exact_not_float"),
    # Just outside a line: catches a zone drawn too wide
    pytest.param(100, 209, "B", id="B_just_below_C_upper_line"),
    pytest.param(291, 401, "B", id="B_just_right_of_C_upper_end"),
    pytest.param(170, 57, "B", id="B_just_above_C_lower_line"),
    pytest.param(185, 72, "B", id="B_right_of_C_lower_band"),
    pytest.param(239, 180, "B", id="B_just_left_of_D_right_band"),
    pytest.param(250, 181, "B", id="B_just_above_D_right_band"),
    pytest.param(70, 179, "D", id="D_just_below_E_left"),
    # Edges of the input range
    pytest.param(130, 0, "C", id="C_zero_pred_on_lower_line"),
    pytest.param(500, 100, "D", id="D_above_400_no_cap"),
]


def _known_arrays() -> tuple[list[int], list[int], list[str]]:
    refs, preds, zones = zip(*(p.values for p in KNOWN_POINTS), strict=True)
    return list(refs), list(preds), list(zones)


def _grid(ref_min: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    ref, pred = np.meshgrid(np.arange(ref_min, 501, step), np.arange(0, 501, step))
    return ref.ravel().astype(float), pred.ravel().astype(float)


# --- known points -------------------------------------------------------------------


@pytest.mark.parametrize(("ref", "pred", "zone"), KNOWN_POINTS)
def test_known_point(ref, pred, zone):
    out = clarke.clarke_zone(ref, pred)
    assert out.shape == (1,)
    assert out.tolist() == [zone]


def test_known_points_as_one_array():
    refs, preds, zones = _known_arrays()
    assert clarke.clarke_zone(refs, preds).tolist() == zones
    assert clarke.clarke_zone(np.array(refs), np.array(preds)).tolist() == zones


def test_known_points_summary():
    refs, preds, _ = _known_arrays()
    s = clarke.clarke_summary(refs, preds)
    assert s["n"] == 33
    assert s["counts"] == {"A": 6, "B": 9, "C": 6, "D": 7, "E": 5}
    assert s["percent_AB"] == pytest.approx(1500 / 33)


# --- properties ---------------------------------------------------------------------


def test_every_pair_gets_exactly_one_zone():
    ref, pred = _grid(0, 5)
    out = clarke.clarke_zone(ref, pred)
    assert out.ndim == 1
    assert len(out) == len(ref)
    assert set(out.tolist()) <= set(ZONES)


def test_array_equals_per_pair():
    rng = np.random.default_rng(0)
    grid_ref, grid_pred = _grid(30, 10)
    ref = np.concatenate([grid_ref, rng.uniform(30, 600, 200)])
    pred = np.concatenate([grid_pred, rng.uniform(0, 600, 200)])
    per_pair = [clarke.clarke_zone(r, p)[0] for r, p in zip(ref, pred, strict=True)]
    assert clarke.clarke_zone(ref, pred).tolist() == per_pair


def test_identity_is_always_A():
    rng = np.random.default_rng(1)
    x = np.concatenate([np.arange(0, 1001, dtype=float), rng.uniform(0, 1000, 500)])
    assert set(clarke.clarke_zone(x, x).tolist()) == {"A"}


def test_scalar_returns_length_one_array():
    for x in (100, 100.0, np.float64(100), np.int64(100)):
        out = clarke.clarke_zone(x, x)
        assert isinstance(out, np.ndarray), type(x)
        assert out.shape == (1,), type(x)


def test_summary_counts_sum_to_n_and_percent_to_100():
    ref, pred = _grid(0, 5)
    s = clarke.clarke_summary(ref, pred)
    assert s["n"] == len(ref)
    assert sum(s["counts"].values()) == s["n"]
    assert sum(s["percent"].values()) == pytest.approx(100, abs=1e-9)
    assert s["percent_AB"] == pytest.approx(s["percent"]["A"] + s["percent"]["B"])


def test_summary_always_has_all_five_zones():
    s = clarke.clarke_summary([100, 150, 200], [100, 150, 200])
    assert set(s) == {"n", "counts", "percent", "percent_AB"}
    assert isinstance(s["n"], int)
    assert list(s["counts"]) == ZONES
    assert list(s["percent"]) == ZONES
    assert all(isinstance(c, int) for c in s["counts"].values())
    assert s["counts"] == {"A": 3, "B": 0, "C": 0, "D": 0, "E": 0}
    assert s["percent"] == pytest.approx({"A": 100.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0})
    assert s["percent_AB"] == pytest.approx(100.0)


# --- validation ---------------------------------------------------------------------

NAN, INF = float("nan"), float("inf")

INVALID = [
    pytest.param([100, NAN, 120], [100, 110, 120], "nan|finite", id="nan_in_ref"),
    pytest.param([100, 110, 120], [100, NAN, 120], "nan|finite", id="nan_in_pred"),
    pytest.param([100, INF, 120], [100, 110, 120], "nan|finite", id="inf_in_ref"),
    pytest.param([100, 110, 120], [100, -INF, 120], "nan|finite", id="neg_inf_in_pred"),
    pytest.param([100, -1, 120], [100, 110, 120], "negative", id="negative_ref"),
    pytest.param([100, 110, 120], [100, -1, 120], "negative", id="negative_pred"),
    pytest.param([100, 110, 120], [100, 110], "length", id="length_mismatch"),
    pytest.param(100, [100, 110, 120], "length", id="scalar_vs_array_no_broadcast"),
    pytest.param([], [], "empty", id="empty_input"),
    pytest.param([5.2, 6.1, 7.4], [5.2, 6.1, 7.4], "mmol", id="ref_median_below_30_mmol"),
    pytest.param([[100, 110], [120, 130]], [[100, 110], [120, 130]], "1-D", id="ndim_gt_1"),
]

SCORERS = [
    pytest.param("clarke_zone", id="zone"),
    pytest.param("clarke_summary", id="summary"),
]


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize(("ref", "pred", "match"), INVALID)
def test_invalid_input_raises(scorer, ref, pred, match):
    with pytest.raises(ValueError, match=match):
        getattr(clarke, scorer)(ref, pred)


def test_single_low_prediction_does_not_raise():
    assert clarke.clarke_zone(150, 25).tolist() == ["C"]
    assert clarke.clarke_summary(150, 25)["counts"]["C"] == 1


def test_ref_median_exactly_30_does_not_raise():
    assert clarke.clarke_zone([30, 30, 30], [30, 30, 30]).tolist() == ["A", "A", "A"]
