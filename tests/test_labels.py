"""Exact labels on hand-built traces."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import LabelConfig
from cgm.data import schema
from cgm.labels import label_column, make_labels

EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)


def frame(glucose: list[float], segment: list[int] | None = None, patient: str = "A"):
    n = len(glucose)
    return pd.DataFrame(
        {
            schema.PATIENT_ID: patient,
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(np.arange(n) * 5, unit="min"),
            schema.SEGMENT_ID: segment if segment is not None else [0] * n,
            schema.GLUCOSE: glucose,
        }
    )


def labels(df: pd.DataFrame, horizon: int = 30, **cfg) -> np.ndarray:
    c = LabelConfig(horizons_min=[horizon], **cfg)
    return make_labels(df, c, sampling_minutes=5)[label_column(horizon)].to_numpy()


def test_any_reading_below_threshold_in_the_next_window_is_positive() -> None:
    # slots:      0    1    2    3    4    5    6    7    8    9   10   11
    g = [120, 110, 100, 90, 80, 65, 100, 120, 130, 140, 150, 160]
    lab = labels(frame(g), horizon=30)  # k = 6 slots; label for t looks at t+1 .. t+6
    # t=0: window 1..6 contains slot 5 (65) -> 1
    # t=4: window 5..10 contains slot 5 -> 1
    # t=5: window 6..11, all >= 70 -> 0 (the current reading itself does not count)
    # t=6..: no more data than 6 ahead for t>5 -> NaN
    expected = [1, 1, 1, 1, 1, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    np.testing.assert_array_equal(lab, expected)


def test_exactly_seventy_is_not_hypo() -> None:
    g = [120] * 6 + [70.0] + [120] * 6
    lab = labels(frame(g), horizon=30)
    assert lab[0] == 0 and lab[5] == 0


def test_label_is_unknown_when_window_crosses_a_segment_boundary() -> None:
    g = [120] * 10 + [60] * 10
    seg = [0] * 10 + [1] * 10
    lab = labels(frame(g, seg), horizon=30)
    assert (lab[:4] == 0).all()  # windows 1..6 to 4..9 stay inside segment 0
    assert np.isnan(lab[4:10]).all()  # from t=4 the window would reach into segment 1
    assert lab[10] == 1  # inside segment 1 the dip is visible
    assert np.isnan(lab[14:]).all()  # too close to the end of segment 1


def test_label_is_unknown_when_the_window_has_no_observed_reading() -> None:
    g = [120, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 120, 120, 120, 120, 120, 120]
    lab = labels(frame(g), horizon=30)
    assert np.isnan(lab[0])  # slots 1..6 are all NaN
    assert lab[1] == 0  # slots 2..7: slot 7 observed and >= 70


def test_missing_readings_do_not_count_as_hypo() -> None:
    g = [120, np.nan, 65, np.nan, 120, 120, 120, 120, 120, 120]
    lab = labels(frame(g), horizon=30)
    assert lab[0] == 1
    assert lab[2] == 0  # slots 3..8: NaN then all high


def test_consecutive_rule_requires_the_run_inside_the_window() -> None:
    # slots:  0    1    2   3   4    5    6    7    8    9    10   11   12
    g = [120, 120, 65, 120, 65, 65, 120, 120, 120, 120, 120, 120, 120]
    lab = labels(frame(g), horizon=30, event_rule="consecutive", min_consecutive=2)
    assert lab[0] == 1  # slots 1..6 contain the run 4,5
    assert lab[1] == 1  # the lone 65 at slot 2 does not qualify, the run at 4,5 does
    assert lab[3] == 1  # window 4..9 contains the whole run
    assert lab[4] == 0  # window 5..10: only one of the two run slots is inside


def test_multiple_horizons_and_patients_are_independent() -> None:
    a = frame([120] * 8 + [60] + [120] * 20, patient="A")
    b = frame([120] * 29, patient="B")
    df = pd.concat([b, a], ignore_index=True)  # order deliberately mixed
    out = make_labels(df, LabelConfig(horizons_min=[30, 60]), sampling_minutes=5)
    a_out = out[out[schema.PATIENT_ID] == "A"].sort_values(schema.TIMESTAMP)
    b_out = out[out[schema.PATIENT_ID] == "B"]
    assert a_out[label_column(30)].iloc[2] == 1  # slots 3..8 include the dip at 8
    assert a_out[label_column(30)].iloc[1] == 0  # slots 2..7 do not
    assert a_out[label_column(60)].iloc[1] == 1  # 12-slot window reaches slot 8
    assert (b_out[label_column(30)].dropna() == 0).all()
    assert len(out) == len(df) and list(out[schema.PATIENT_ID]) == list(df[schema.PATIENT_ID])


def test_horizon_must_align_with_the_grid() -> None:
    with pytest.raises(ValueError, match="multiple"):
        labels(frame([120] * 10), horizon=32)
