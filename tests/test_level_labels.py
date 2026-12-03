"""Hypo levels l0 / l1 / l2 on the lowest reading in (t, t + H], test-first.

Spec: docs/plans/v1.1-model-battery.md, "Hypo levels" and test 1. l0 is the existing
``hypo_{h}min`` (unchanged, byte-identical); l2 = lowest reading < 54; l1 = l0 and not l2.
70.0 is not hypo, 54.0 is l1, 53.9 is l2. Same window, segment and NaN rules as
``make_labels``.

Mutation that must fail here: l2 using ``<= 54`` (the 54.0 boundary case).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import FeatureConfig, LabelConfig, load_config
from cgm.data import schema
from cgm.features.build import build_features, feature_columns
from cgm.labels import label_column, level_label_column, make_labels, make_level_labels
from tests.conftest import REPO_ROOT
from tests.test_forecast import series
from tests.test_forecast_weighting import dipping

LABELS = LabelConfig(horizons_min=[30, 60])
H = 30
K = H // 5  # window slots


def levels_at(df: pd.DataFrame, row: int = 0, h: int = H) -> tuple:
    l0 = make_labels(df, LABELS, 5)
    lv = make_level_labels(l0, LABELS, 5)
    return (
        l0[label_column(h)].iloc[row],
        lv[level_label_column(h, "l1")].iloc[row],
        lv[level_label_column(h, "l2")].iloc[row],
    )


def one_low(value: float, n: int = 20, at: int = 3) -> pd.DataFrame:
    g = np.full(n, 120.0)
    g[at] = value  # inside row 0's window (slots 1..6)
    return series(np.arange(n) * 5, g)


def test_column_names_carry_the_hypo_prefix() -> None:
    assert level_label_column(30, "l1") == "hypo_l1_30min"
    assert level_label_column(60, "l2") == "hypo_l2_60min"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(70.0, (0, 0, 0)), (54.0, (1, 1, 0)), (53.9, (1, 0, 1)), (40.0, (1, 0, 1))],
)
def test_boundaries(value: float, expected: tuple) -> None:
    assert levels_at(one_low(value)) == expected


def test_the_lowest_reading_decides() -> None:
    g = np.full(20, 120.0)
    g[[2, 4]] = [65.0, 50.0]  # an l1 reading and an l2 reading in the same window
    assert levels_at(series(np.arange(20) * 5, g)) == (1, 0, 1)


def test_window_past_the_data_end_is_unknown() -> None:
    df = one_low(60.0)
    n = len(df)
    for row in range(n - K, n):
        l0, l1, l2 = levels_at(df, row)
        assert np.isnan(l0) and np.isnan(l1) and np.isnan(l2)


def test_window_crossing_a_segment_is_unknown() -> None:
    n = 20
    g = np.full(n, 120.0)
    g[12] = 50.0
    seg = (np.arange(n) >= 10).astype(int)
    df = series(np.arange(n) * 5, g, segment=seg)
    for row in range(10 - K, 10):  # windows reaching into segment 1
        assert all(np.isnan(v) for v in levels_at(df, row))
    assert levels_at(df, 10) == (1, 0, 1)  # segment 1's own window sees the low


def test_window_without_an_observed_reading_is_unknown() -> None:
    g = np.full(20, 120.0)
    g[1 : 1 + K] = np.nan
    assert all(np.isnan(v) for v in levels_at(series(np.arange(20) * 5, g)))


def test_l0_is_byte_identical_and_the_input_is_not_modified() -> None:
    df = dipping(864, 3, "A")
    labelled = make_labels(df, LABELS, 5)
    frozen = labelled.copy()
    out = make_level_labels(labelled, LABELS, 5)
    pd.testing.assert_frame_equal(labelled, frozen)  # input untouched
    other = make_labels(df, LABELS.model_copy(update={"level2_mgdl": 40.0}), 5)
    pd.testing.assert_frame_equal(other, labelled)  # level2_mgdl never reaches l0
    assert list(out.columns) == [
        level_label_column(h, lv) for h in LABELS.horizons_min for lv in ("l1", "l2")
    ]
    assert out.index.equals(labelled.index)
    assert not set(out.columns) & set(labelled.columns)


def test_level_labels_need_the_l0_columns() -> None:
    with pytest.raises(ValueError, match="make_labels"):
        make_level_labels(dipping(100, 1, "A"), LABELS, 5)


@pytest.mark.parametrize("sampling_min", [5, 15])
def test_l2_inside_l0_and_l1_is_the_difference(sampling_min: int) -> None:
    df = dipping(864, 5, "A", sampling_min=sampling_min)
    df[schema.GLUCOSE] = np.where(
        df[schema.GLUCOSE] < 80, df[schema.GLUCOSE] - 20, df[schema.GLUCOSE]
    )
    labelled = make_labels(df, LABELS, 5)
    out = make_level_labels(labelled, LABELS, 5)
    for h in LABELS.horizons_min:
        l0 = labelled[label_column(h)].to_numpy()
        l1 = out[level_label_column(h, "l1")].to_numpy()
        l2 = out[level_label_column(h, "l2")].to_numpy()
        known = ~np.isnan(l0)
        assert np.array_equal(np.isnan(l1), ~known) and np.array_equal(np.isnan(l2), ~known)
        assert (l2[known] <= l0[known]).all()
        assert np.array_equal(l1[known], l0[known] - l2[known])
        assert l2[known].sum() > 0 and l1[known].sum() > 0  # both levels occur


def test_level_columns_are_not_features_and_the_list_is_unchanged() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    df = dipping(864, 2, "A")
    labelled = make_labels(df, cfg.labels, 5)
    with_levels = labelled.join(make_level_labels(labelled, cfg.labels, 5))
    plain = feature_columns(build_features(labelled, cfg.features, 5), cfg.features)
    cols = feature_columns(build_features(with_levels, cfg.features, 5), cfg.features)
    assert cols == plain
    assert not any(c.startswith("hypo_") for c in cols)
    assert len(cols) == 22  # the LOPO train_report list
    assert feature_columns(build_features(with_levels, FeatureConfig(), 5)) == feature_columns(
        build_features(labelled, FeatureConfig(), 5)
    )
