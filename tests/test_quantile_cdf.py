"""P(glucose(t + h) < x) read off a quantile grid, test-first.

Spec: docs/plans/v1.1-model-battery.md, "Quantile design" and test 2.

Mutation that must fail here: quantiles not sorted (the crossed-input cases).
"""

from __future__ import annotations

import numpy as np
import pytest

from cgm.models.quantile import QuantileHGBRegModel, quantile_cdf_at, rearrange

LEVELS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
ROW = np.array([[60.0, 65.0, 70.0, 80.0, 100.0, 120.0, 140.0]])


def F(preds, x, gap: float = 1.0) -> np.ndarray:
    return quantile_cdf_at(np.asarray(preds, dtype=float), LEVELS, x, min_gap=gap)


def random_rows(n: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centre = rng.uniform(50, 250, n)[:, None]
    spread = rng.uniform(2, 40, n)[:, None]
    return centre + spread * np.array([-1.6, -1.3, -0.8, -0.5, 0.0, 0.5, 1.3])


# ------------------------------------------------------------------ exact values


def test_exact_values_on_a_hand_computed_row() -> None:
    assert F(ROW, 70.0)[0] == pytest.approx(0.2)  # a knot
    assert F(ROW, 75.0)[0] == pytest.approx(0.25)  # halfway between 70 (0.2) and 80 (0.3)
    s_lo = 0.05 / (65 - 60)
    assert F(ROW, 50.0)[0] == pytest.approx(0.05 * np.exp(-s_lo * (60 - 50) / 0.05))
    s_hi = 0.2 / (140 - 120)
    assert F(ROW, 150.0)[0] == pytest.approx(1 - 0.1 * np.exp(-s_hi * (150 - 140) / 0.1))


def test_crossed_input_by_hand() -> None:
    crossed = np.array([[60.0, 80.0, 75.0, 85.0, 100.0, 120.0, 140.0]])  # q0.1 > q0.2
    # sorted: 75 is now q0.1, 80 is q0.2, so x = 77 sits 2/5 of the way from 0.1 to 0.2
    assert F(crossed, 77.0)[0] == pytest.approx(0.1 + 0.4 * 0.1)


def test_crossed_input_equals_its_sorted_copy() -> None:
    rows = random_rows()
    rng = np.random.default_rng(1)
    shuffled = np.array([r[rng.permutation(len(r))] for r in rows])
    for x in (55.0, 70.0, 140.0):
        np.testing.assert_array_equal(F(shuffled, x), F(np.sort(shuffled, axis=1), x))


def test_rearrange_sorts_and_enforces_the_gap() -> None:
    np.testing.assert_array_equal(rearrange(np.array([[5.0, 3.0, 3.0]]), 1.0), [[3.0, 4.0, 5.0]])
    np.testing.assert_array_equal(rearrange(np.array([[1.0, 9.0]]), 1.0), [[1.0, 9.0]])


# -------------------------------------------------------------------- shape


def test_output_is_a_probability() -> None:
    rows = random_rows()
    for x in (0.0, 40.0, 70.0, 180.0, 500.0):
        f = F(rows, x)
        assert f.shape == (len(rows),)
        # F > 0 always; far into the upper tail 1 - 0.1 * exp(...) rounds to exactly 1.0 in
        # float64, so the upper bound is inclusive (test correction, see the results note)
        assert ((f > 0) & (f <= 1)).all()


def test_monotone_in_x() -> None:
    rows = random_rows(100)
    xs = np.linspace(20, 320, 301)
    curves = np.stack([F(rows, x) for x in xs], axis=1)
    steps = np.diff(curves, axis=1)
    assert (steps >= 0).all()  # never decreasing
    # strictly increasing wherever F is resolvable below 1 in float64: the lower tail and
    # the interior; only upper-tail values within 1e-12 of 1 may tie (test correction)
    resolvable = curves[:, 1:] < 1 - 1e-12
    assert (steps[resolvable] > 0).all()


def test_shifting_quantiles_up_never_raises_f() -> None:
    rows = random_rows()
    for shift in (0.5, 5.0, 50.0):
        assert (F(rows + shift, 70.0) <= F(rows, 70.0)).all()


def test_per_row_x_matches_scalar_x() -> None:
    rows = random_rows(50)
    xs = np.linspace(40, 200, 50)
    np.testing.assert_allclose(
        F(rows, xs), [F(r[None], x)[0] for r, x in zip(rows, xs, strict=True)]
    )


# -------------------------------------------------------------------- tails


@pytest.mark.parametrize("knot", [0, -1])
def test_tails_are_continuous_with_the_interior_slope_at_the_knots(knot: int) -> None:
    q = ROW[0, knot]
    eps = 1e-6
    left, mid, right = F(ROW, q - eps)[0], F(ROW, q)[0], F(ROW, q + eps)[0]
    assert mid == pytest.approx(LEVELS[knot])
    assert left == pytest.approx(mid, abs=1e-5) and right == pytest.approx(mid, abs=1e-5)
    slope_left = (mid - F(ROW, q - 1e-3)[0]) / 1e-3
    slope_right = (F(ROW, q + 1e-3)[0] - mid) / 1e-3
    assert slope_left == pytest.approx(slope_right, rel=1e-2)


def test_rows_deep_in_the_lower_tail_stay_strictly_ordered() -> None:
    base = ROW[0] - ROW[0, 0]
    rows = np.stack([base + start for start in (150.0, 200.0, 250.0, 300.0)])
    f = F(rows, 70.0)
    assert (f > 0).all()
    assert (np.diff(f) < 0).all()  # a higher forecast is a lower risk, never a tie


def test_tied_quantiles_go_through_the_min_gap() -> None:
    tied = np.full((1, len(LEVELS)), 100.0)
    xs = np.linspace(90, 115, 26)
    f = np.array([F(tied, x)[0] for x in xs])
    assert np.isfinite(f).all() and ((f > 0) & (f < 1)).all()
    assert (np.diff(f) > 0).all()
    assert F(tied, 100.0)[0] == pytest.approx(0.05)  # gap: 100, 101, 102, ...
    assert F(tied, 101.0)[0] == pytest.approx(0.1)


def test_quantile_regressor_uses_the_pinball_loss() -> None:
    rng = np.random.default_rng(0)
    import pandas as pd

    X = pd.DataFrame({"glucose_mgdl": rng.uniform(60, 200, 400)})
    y = X["glucose_mgdl"].to_numpy() + rng.normal(0, 20, 400)
    lo = QuantileHGBRegModel({"quantile": 0.1, "max_iter": 30}, seed=0).fit(X, y)
    hi = QuantileHGBRegModel({"quantile": 0.9, "max_iter": 30}, seed=0).fit(X, y)
    assert lo.model.loss == "quantile" and lo.model.quantile == 0.1
    assert (hi.predict(X) > lo.predict(X)).mean() > 0.95
    assert 0.03 < (y < lo.predict(X)).mean() < 0.2
