"""Spec for cgm.data.load.stitch_windows, written before the implementation.

Synthetic wide rows are built from a known 5-minute series, so every expectation below is
exact. Column names come from cgm.data.schema; nothing here depends on the real files.

Coverage rule used throughout: a window with bg-0:00 at slot ``e`` covers slots
``e-71 .. e``; its ``bg+1:00`` target covers slot ``e+12``. Slots nothing covers are NaN
on the grid (this is what the last hour of every real segment looks like).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.data import schema
from cgm.data.load import stitch_windows

SLOT = schema.RAW_SLOT_MIN
H = schema.RAW_HISTORY_SLOTS  # 72
TARGET_SLOTS = 12  # bg+1:00 is 60 min = 12 slots after bg-0:00
DAY_SLOTS = 24 * 60 // SLOT
START = 6 * 60  # default clock time of grid slot 0


def _col(prefix: str, slots_back: int) -> str:
    minutes = slots_back * SLOT
    return f"{prefix}-{minutes // 60}:{minutes % 60:02d}"


def make_wide(
    patient: str,
    series: dict[str, np.ndarray],
    row_ends: list[int],
    start_tod_min: int = START,
    with_target: bool = True,
) -> pd.DataFrame:
    """Wide rows whose bg-0:00 sits at grid slot ``end`` of ``series``, one per ``row_ends``.

    ``series`` maps a raw prefix ('bg' in mmol/L, 'insulin', ...) to a 1-D array indexed by
    grid slot. Clock time of slot i is ``start_tod_min + i * 5`` wrapped at 24 h.
    """
    n = len(series["bg"])
    rows = []
    for k, end in enumerate(row_ends):
        tod = (start_tod_min + end * SLOT) % 1440
        row: dict[str, object] = {
            schema.RAW_ID: f"{patient}_{k}",
            schema.RAW_PATIENT: patient,
            schema.RAW_TIME_OF_DAY: f"{tod // 60:02d}:{tod % 60:02d}:00",
        }
        for prefix in schema.RAW_SERIES_TO_CANONICAL:
            values = series.get(prefix)
            for back in range(H):
                slot = end - back
                inside = values is not None and 0 <= slot < len(values)
                row[_col(prefix, back)] = values[slot] if inside else np.nan
        if with_target:
            t = end + TARGET_SLOTS
            row[schema.RAW_TARGET] = series["bg"][t] if t < n else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def covered(series: np.ndarray, row_ends: list[int], with_target: bool = True) -> np.ndarray:
    """``series`` truncated to the last covered slot, NaN wherever no window/target reaches."""
    n = len(series)
    mask = np.zeros(n, dtype=bool)
    for e in row_ends:
        mask[max(0, e - H + 1) : e + 1] = True
        if with_target and e + TARGET_SLOTS < n:
            mask[e + TARGET_SLOTS] = True
    last = np.flatnonzero(mask).max()
    out = series[: last + 1].astype(float)
    out[~mask[: last + 1]] = np.nan
    return out


def _mmol_series(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round(rng.uniform(3.0, 15.0, n), 1)


def _grid_mmol(out: pd.DataFrame, patient: str) -> np.ndarray:
    g = out[out[schema.PATIENT_ID] == patient].sort_values(schema.TIMESTAMP)
    return np.round(g[schema.GLUCOSE].to_numpy() / schema.MMOL_TO_MGDL, 1)


def _regular_ends(n: int, stride: int = 3) -> list[int]:
    return list(range(H - 1, n - TARGET_SLOTS, stride))


# ----------------------------------------------------------------------------- basics


def test_regular_stride_reconstructs_series_exactly_in_mgdl() -> None:
    bg = _mmol_series(200)
    ins = np.zeros(200)
    ins[[80, 150]] = [3.5, 1.0]
    ends = _regular_ends(200)
    out = stitch_windows(make_wide("p01", {"bg": bg, "insulin": ins}, ends))

    expected = covered(bg, ends)
    np.testing.assert_array_equal(_grid_mmol(out, "p01"), expected)  # NaN == NaN here
    # unit conversion happens exactly once, with the schema factor, unrounded
    np.testing.assert_allclose(
        out.sort_values(schema.TIMESTAMP)[schema.GLUCOSE].to_numpy(),
        expected * schema.MMOL_TO_MGDL,
    )
    got_ins = out.sort_values(schema.TIMESTAMP)[schema.INSULIN].to_numpy()
    assert got_ins[80] == 3.5 and got_ins[150] == 1.0


def test_output_has_canonical_columns_only_and_no_duplicate_slots() -> None:
    out = stitch_windows(make_wide("p02", {"bg": _mmol_series(120)}, [71, 74, 77, 80]))
    assert list(out.columns) == schema.CANONICAL_COLUMNS
    assert not out.duplicated([schema.PATIENT_ID, schema.TIMESTAMP]).any()
    assert out[schema.GLUCOSE].dtype.kind == "f"


def test_timestamps_are_utc_on_synthetic_epoch_and_five_minutes_apart() -> None:
    out = stitch_windows(make_wide("p02", {"bg": _mmol_series(120)}, [71, 74, 77]))
    out = out.sort_values(schema.TIMESTAMP)
    ts = out[schema.TIMESTAMP]
    assert str(ts.dt.tz) == "UTC"
    assert ts.iloc[0] == pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC) + pd.Timedelta(minutes=START)
    assert (ts.diff().dropna() == pd.Timedelta(minutes=SLOT)).all()
    assert (out[schema.DAY_INDEX] == 0).all()
    np.testing.assert_array_equal(
        out[schema.TIME_OF_DAY_MIN].to_numpy(), START + np.arange(len(out)) * SLOT
    )


def test_time_of_day_wrap_increments_day_and_keeps_timeline_monotonic() -> None:
    n = DAY_SLOTS - 60  # 19 h from 22:00: crosses midnight exactly once
    bg = _mmol_series(n)
    ends = _regular_ends(n)
    out = stitch_windows(make_wide("p03", {"bg": bg}, ends, start_tod_min=22 * 60))
    out = out.sort_values(schema.TIMESTAMP)
    assert out[schema.TIMESTAMP].is_monotonic_increasing
    assert set(out[schema.DAY_INDEX].unique()) == {0, 1}
    first_day1 = out[out[schema.DAY_INDEX] == 1].iloc[0]
    assert first_day1[schema.TIME_OF_DAY_MIN] == 0  # day 1 begins at midnight
    assert (out[schema.SEGMENT_ID] == 0).all()  # a day change alone is not a break
    np.testing.assert_array_equal(_grid_mmol(out, "p03"), covered(bg, ends))


# ------------------------------------------------------------------------------- gaps


def test_gap_covered_by_next_history_is_not_a_break_and_loses_nothing() -> None:
    bg = _mmol_series(300)
    # stride 3, then one jump of 40 slots (200 min) that the 72-slot history fully covers
    ends = [71, 74, 77, 117, 120, 123]
    out = stitch_windows(make_wide("p04", {"bg": bg}, ends))
    assert (out[schema.SEGMENT_ID] == 0).all()
    expected = covered(bg, ends)
    assert not np.isnan(expected[78:117]).any()  # the jump really is covered
    np.testing.assert_array_equal(_grid_mmol(out, "p04"), expected)


def test_gap_longer_than_history_leaves_nan_and_starts_new_segment() -> None:
    bg = _mmol_series(400)
    # jump of 100 slots; history covers 72 of them. Enough rows after the jump that the
    # trailing hour only has 2-slot holes between targets (an 8-slot hole would be a gap).
    ends = [71, 74, 77, 177, 180, 183, 186]
    out = stitch_windows(make_wide("p05", {"bg": bg}, ends), max_gap_minutes=30)
    out = out.sort_values(schema.TIMESTAMP)
    expected = covered(bg, ends)
    np.testing.assert_array_equal(_grid_mmol(out, "p05"), expected)

    last_before = 77 + TARGET_SLOTS  # slot 89, from row 77's target
    first_after = 177 - H + 1  # slot 106, start of row 177's history
    assert np.isnan(expected[last_before + 1 : first_after]).all()  # 16 slots = 80 min
    seg = out[schema.SEGMENT_ID].to_numpy()
    assert seg[last_before] == 0
    assert seg[first_after] == 1
    assert seg.max() == 1


def test_missing_run_inside_history_longer_than_max_gap_splits_segment() -> None:
    ends = _regular_ends(200)
    bg = _mmol_series(200)
    bg[100:108] = np.nan  # 8 slots = 40 min of sensor dropout inside the windows
    out = stitch_windows(make_wide("p06", {"bg": bg}, ends), max_gap_minutes=30)
    seg = out.sort_values(schema.TIMESTAMP)[schema.SEGMENT_ID].to_numpy()
    assert seg[99] == 0 and seg[108] == 1 and seg.max() == 1

    bg2 = _mmol_series(200)
    bg2[100:106] = np.nan  # 30 min, equal to the limit: no split
    out2 = stitch_windows(make_wide("p06", {"bg": bg2}, ends), max_gap_minutes=30)
    assert (out2[schema.SEGMENT_ID] == 0).all()


# ------------------------------------------------------------------ contradictions


def test_contradicting_overlap_is_a_hidden_day_jump() -> None:
    """Clock time says 15 min later, values say otherwise: a jump of at least one day."""
    a = _mmol_series(120, seed=1)
    b = _mmol_series(120, seed=2)
    ends_a, ends_b = [71, 74, 77], [80, 83, 86]
    wide_a = make_wide("p10", {"bg": a}, ends_a, start_tod_min=8 * 60)
    wide_b = make_wide("p10", {"bg": b}, ends_b, start_tod_min=8 * 60)  # clock continues
    wide_b[schema.RAW_ID] = ["p10_3", "p10_4", "p10_5"]
    wide = pd.concat([wide_a, wide_b], ignore_index=True)

    out = stitch_windows(wide).sort_values(schema.TIMESTAMP)
    assert out[schema.SEGMENT_ID].max() == 1
    a_part = out[out[schema.SEGMENT_ID] == 0]
    b_part = out[out[schema.SEGMENT_ID] == 1]

    # nothing from a was overwritten by b
    np.testing.assert_array_equal(
        np.round(a_part[schema.GLUCOSE].to_numpy() / schema.MMOL_TO_MGDL, 1),
        covered(a, ends_a),
    )
    # b keeps its own values, starts later in the timeline and on a later day
    np.testing.assert_array_equal(
        np.round(b_part[schema.GLUCOSE].to_numpy() / schema.MMOL_TO_MGDL, 1),
        covered(b, ends_b)[ends_b[0] - H + 1 :],
    )
    assert b_part[schema.TIMESTAMP].iloc[0] > a_part[schema.TIMESTAMP].iloc[-1]
    assert b_part[schema.DAY_INDEX].iloc[0] > a_part[schema.DAY_INDEX].iloc[-1]
    assert not out.duplicated([schema.PATIENT_ID, schema.TIMESTAMP]).any()


def test_unverifiable_overlap_is_treated_as_a_break() -> None:
    bg = _mmol_series(200)
    bg[:80] = np.nan  # first window and its whole overlap with the second are NaN
    out = stitch_windows(make_wide("p11", {"bg": bg}, [71, 74, 77, 80, 83]))
    out = out.sort_values(schema.TIMESTAMP)
    assert out[schema.SEGMENT_ID].max() >= 1


# ------------------------------------------------------------- sampling and patients


def test_coarse_patient_keeps_five_minute_grid_and_reports_sampling_15() -> None:
    bg = _mmol_series(300)
    bg[np.arange(300) % 3 != 0] = np.nan  # readings only every 15 min
    ends = _regular_ends(300)  # rows every 15 min, like p01 / p05 / p06
    out = stitch_windows(make_wide("p01", {"bg": bg}, ends), max_gap_minutes=30)
    out = out.sort_values(schema.TIMESTAMP)
    assert (out[schema.SAMPLING_MIN] == 15).all()
    assert (out[schema.TIMESTAMP].diff().dropna() == pd.Timedelta(minutes=SLOT)).all()
    assert (out[schema.SEGMENT_ID] == 0).all()  # 10-min holes are the sensor rate, not gaps
    np.testing.assert_array_equal(_grid_mmol(out, "p01"), covered(bg, ends))


def test_fine_patient_reports_sampling_5() -> None:
    out = stitch_windows(make_wide("p02", {"bg": _mmol_series(120)}, [71, 72, 73, 74]))
    assert (out[schema.SAMPLING_MIN] == 5).all()


def test_patients_do_not_interact() -> None:
    a = _mmol_series(120, seed=3)
    b = _mmol_series(120, seed=4)
    ends = [71, 74, 77]  # three rows so the trailing hour has no 40-min hole
    wide = pd.concat(
        [make_wide("p02", {"bg": a}, ends), make_wide("p03", {"bg": b}, ends)],
        ignore_index=True,
    )
    out = stitch_windows(wide)
    assert out[schema.PATIENT_ID].tolist() == sorted(out[schema.PATIENT_ID].tolist())
    np.testing.assert_array_equal(_grid_mmol(out, "p02"), covered(a, ends))
    np.testing.assert_array_equal(_grid_mmol(out, "p03"), covered(b, ends))
    assert (out[schema.SEGMENT_ID] == 0).all()


def test_rows_without_target_column_still_stitch() -> None:
    bg = _mmol_series(120)
    out = stitch_windows(make_wide("p02", {"bg": bg}, [71, 74, 77], with_target=False))
    np.testing.assert_array_equal(_grid_mmol(out, "p02"), covered(bg, [71, 74, 77], False))


def test_activity_labels_are_carried_as_strings() -> None:
    act = np.array([None] * 120, dtype=object)
    act[75] = "Run"
    out = stitch_windows(make_wide("p02", {"bg": _mmol_series(120), "activity": act}, [71, 74, 77]))
    out = out.sort_values(schema.TIMESTAMP)
    assert out[schema.ACTIVITY].iloc[75] == "Run"
    assert pd.isna(out[schema.ACTIVITY].iloc[74])


@pytest.mark.parametrize("bad", [0, -5])
def test_max_gap_must_be_positive(bad: int) -> None:
    wide = make_wide("p02", {"bg": _mmol_series(120)}, [71, 74])
    with pytest.raises(ValueError):
        stitch_windows(wide, max_gap_minutes=bad)
