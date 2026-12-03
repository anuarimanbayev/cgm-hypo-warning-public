"""Specification of the BrisT1D-Open loader (v2.1/brist1d-open, plan step 2 and amendments
A2, A3, A5). Written and committed before ``cgm.data.load_open``.

Every frame here is synthetic (year 2001, ids P90+); nothing comes from the real files. The
input contract is the real layout found in step 0: one CSV per participant, one row per device
per naive Europe/London wall-clock time, bg and carbs at their own times, the other signals on
right-labelled 5-min marks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.data import schema
from cgm.data.load_open import load_open

CGM5, CGM5B, CGM15, PUMP, WATCH = (
    "Dexcom G6",
    "Guardian 4",
    "FreeStyle Libre 2",
    "Pump X",
    "Watch Y",
)
WINTER = "2001-01-15"  # GMT: local == UTC
SUMMER = "2001-07-16"  # BST: UTC = local - 1 h
AUTUMN = "2001-10-28"  # last Sunday of October 2001
SPRING = "2001-03-25"  # last Sunday of March 2001
FIVE = pd.Timedelta(minutes=5)
SENTINEL = 22.2  # above every generated bg value (5.0 .. 9.9)


# ----------------------------------------------------------------------------- builders


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def cgm(start: str, end: str, every: int = 5, device: str = CGM5, value=None) -> list[dict]:
    """bg readings from ``start`` to ``end`` inclusive every ``every`` minutes."""
    out = []
    for i, t in enumerate(pd.date_range(start, end, freq=f"{every}min")):
        v = value(i, t) if value else round(5.0 + (i % 50) / 10, 1)
        out.append({"timestamp": t, "bg": v, "device": device})
    return out


def pump(start: str, end: str, insulin: float = 0.1) -> list[dict]:
    return [
        {"timestamp": t, "insulin": insulin, "device": PUMP}
        for t in pd.date_range(start, end, freq="5min")
    ]


def write(root: Path, pid: str, recs: list[dict]) -> Path:
    df = pd.DataFrame(recs, columns=schema.OPEN_COLUMNS)
    df = df.sort_values("timestamp", kind="stable")
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    d = root / "doi" / "device_data" / "processed_state"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{pid}.csv"
    df.to_csv(path, index=False)
    return path


def load(root: Path, **kw) -> pd.DataFrame:
    return load_open(root, **kw)


def at(out: pd.DataFrame, utc: str) -> pd.Series:
    row = out[out[schema.TIMESTAMP] == pd.Timestamp(utc, tz="UTC")]
    assert len(row) == 1, f"no single row at {utc}"
    return row.iloc[0]


def stats(out: pd.DataFrame, patient: str):
    (s,) = [s for s in out.attrs["load_stats"] if s.patient == patient]
    return s


@pytest.fixture
def basic(tmp_path: Path) -> pd.DataFrame:
    write(
        tmp_path,
        "P90",
        cgm(f"{WINTER} 08:03", f"{WINTER} 12:03") + pump(f"{WINTER} 08:00", f"{WINTER} 12:00"),
    )
    return load(tmp_path)


# ------------------------------------------------------------------- frame and identity


def test_canonical_frame(basic: pd.DataFrame) -> None:
    assert list(basic.columns) == schema.CANONICAL_COLUMNS
    assert str(basic[schema.TIMESTAMP].dt.tz) == "UTC"
    assert not basic.duplicated([schema.PATIENT_ID, schema.TIMESTAMP]).any()
    for _, g in basic.groupby(schema.PATIENT_ID):
        assert g[schema.TIMESTAMP].is_monotonic_increasing
        assert (g[schema.TIMESTAMP].diff().dropna() == FIVE).all()  # contiguous here
    assert "dist" not in basic.columns and "device" not in basic.columns


def test_ids_normalised_without_mapping(tmp_path: Path) -> None:
    write(tmp_path, "P90", cgm(f"{WINTER} 08:03", f"{WINTER} 09:03"))
    write(tmp_path, "P92", cgm(f"{WINTER} 08:03", f"{WINTER} 09:03"))
    out = load(tmp_path)
    assert sorted(out[schema.PATIENT_ID].unique()) == ["b90", "b92"]
    assert sorted(load(tmp_path, patients=["b92"])[schema.PATIENT_ID].unique()) == ["b92"]
    with pytest.raises(ValueError, match="b55"):
        load(tmp_path, patients=["b55"])


def test_bad_file_name_raises(tmp_path: Path) -> None:
    write(tmp_path, "P9", cgm(f"{WINTER} 08:03", f"{WINTER} 09:03"))
    with pytest.raises(ValueError, match="P9"):
        load(tmp_path)


def test_no_files_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load(tmp_path)


def test_missing_column_raises(tmp_path: Path) -> None:
    path = write(tmp_path, "P90", cgm(f"{WINTER} 08:03", f"{WINTER} 09:03"))
    pd.read_csv(path).drop(columns=["hr"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="hr"):
        load(tmp_path)


# ---------------------------------------------------------------------- binning (rule 2)


def test_reading_at_03_lands_at_05_never_00(tmp_path: Path) -> None:
    recs = [
        {"timestamp": ts(f"{WINTER} 10:03"), "bg": 6.0, "device": CGM5},
        {"timestamp": ts(f"{WINTER} 10:10"), "bg": 7.0, "device": CGM5},  # on a mark: stays
        {"timestamp": ts(f"{WINTER} 10:15:30"), "bg": 8.0, "device": CGM5},  # seconds count
    ]
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    assert at(out, f"{WINTER} 10:05")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(6.0))
    assert out[schema.TIMESTAMP].min() == pd.Timestamp(f"{WINTER} 10:05", tz="UTC")  # not 10:00
    assert at(out, f"{WINTER} 10:10")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(7.0))
    assert np.isnan(at(out, f"{WINTER} 10:15")[schema.GLUCOSE])
    assert at(out, f"{WINTER} 10:20")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(8.0))


def test_seconds_land_by_exact_time(tmp_path: Path) -> None:
    # 10:05:30 is after 10:05, so its right-closed bin is (10:05, 10:10]
    recs = [
        {"timestamp": ts(f"{WINTER} 10:01"), "bg": 5.0, "device": CGM5},
        {"timestamp": ts(f"{WINTER} 10:05:30"), "bg": 6.0, "device": CGM5},
        {"timestamp": ts(f"{WINTER} 10:11"), "bg": 7.0, "device": CGM5},
    ]
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    assert at(out, f"{WINTER} 10:05")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(5.0))
    assert at(out, f"{WINTER} 10:10")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(6.0))


def test_bst_reading_is_converted_to_utc(tmp_path: Path) -> None:
    write(tmp_path, "P90", cgm(f"{SUMMER} 10:03", f"{SUMMER} 11:03"))
    out = load(tmp_path)
    first = at(out, f"{SUMMER} 09:05")  # 10:05 BST
    assert first[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(5.0))
    assert first[schema.TIME_OF_DAY_MIN] == 10 * 60 + 5  # local clock time


def test_two_readings_in_a_bin_keep_the_later(tmp_path: Path) -> None:
    recs = [
        {"timestamp": ts(f"{WINTER} 10:01"), "bg": 5.0, "device": CGM5},
        {"timestamp": ts(f"{WINTER} 10:04"), "bg": 6.0, "device": CGM5},
    ]
    write(tmp_path, "P90", recs + cgm(f"{WINTER} 10:09", f"{WINTER} 10:39"))
    assert at(load(tmp_path), f"{WINTER} 10:05")[schema.GLUCOSE] == pytest.approx(
        schema.mmol_to_mgdl(6.0)
    )


def test_carbs_sum_in_their_bin(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 10:02", f"{WINTER} 11:02") + [
        {"timestamp": ts(f"{WINTER} 10:01"), "carbs": 20.0, "device": PUMP},
        {"timestamp": ts(f"{WINTER} 10:04"), "carbs": 15.0, "device": PUMP},
        {"timestamp": ts(f"{WINTER} 10:30"), "carbs": 5.0, "device": PUMP},
    ]
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    assert at(out, f"{WINTER} 10:05")[schema.CARBS] == 35.0
    assert at(out, f"{WINTER} 10:30")[schema.CARBS] == 5.0
    assert np.isnan(at(out, f"{WINTER} 10:35")[schema.CARBS])  # no entry is not 0 g


def test_gridded_signals_taken_as_is(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 10:02", f"{WINTER} 11:02") + [
        {"timestamp": ts(f"{WINTER} 10:05"), "insulin": 1.5, "device": PUMP},
        {
            "timestamp": ts(f"{WINTER} 10:05"),
            "hr": 70.0,
            "steps": 12.0,
            "cals": 4.5,
            "activity": "Walk",
            "dist": 9.0,
            "device": WATCH,
        },
    ]
    write(tmp_path, "P90", recs)
    row = at(load(tmp_path), f"{WINTER} 10:05")
    assert row[schema.INSULIN] == 1.5 and row[schema.HEART_RATE] == 70.0
    assert row[schema.STEPS] == 12.0 and row[schema.CALORIES] == 4.5
    assert row[schema.ACTIVITY] == "Walk"


def test_gridded_signal_off_a_mark_raises(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 10:02", f"{WINTER} 11:02") + [
        {"timestamp": ts(f"{WINTER} 10:07"), "insulin": 1.5, "device": PUMP}
    ]
    write(tmp_path, "P90", recs)
    with pytest.raises(ValueError, match="insulin"):
        load(tmp_path)


def test_missing_insulin_stays_missing(tmp_path: Path) -> None:
    write(
        tmp_path,
        "P90",
        cgm(f"{WINTER} 10:02", f"{WINTER} 12:02") + pump(f"{WINTER} 10:00", f"{WINTER} 10:55"),
    )
    out = load(tmp_path)
    assert at(out, f"{WINTER} 10:30")[schema.INSULIN] == 0.1
    assert np.isnan(at(out, f"{WINTER} 11:30")[schema.INSULIN])  # no pump row is not 0 units
    assert stats(out, "b90").insulin_coverage == pytest.approx(
        out[schema.INSULIN][out[schema.GLUCOSE].notna()].notna().mean()
    )


def test_no_value_moves_earlier_in_time(tmp_path: Path) -> None:
    """Rule 2: every value lands at a grid time at or after its own time, less than 5 min later.
    One reading per 5 min at a random second within it (sensor jitter, marks included)."""
    rng = np.random.default_rng(0)
    offsets = np.arange(400) * 300 + rng.integers(0, 300, size=400)
    times = pd.Timestamp(f"{WINTER} 06:00") + pd.to_timedelta(offsets, unit="s")
    # each reading's value encodes its own index, so it can be traced to the output
    recs = [{"timestamp": t, "bg": 2.0 + i / 10, "device": CGM5} for i, t in enumerate(times)]
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    got = out.dropna(subset=[schema.GLUCOSE])
    for _, r in got.iterrows():
        i = int(round((r[schema.GLUCOSE] / schema.MMOL_TO_MGDL - 2.0) * 10))
        src = times[i].tz_localize("UTC")  # winter: local == UTC
        assert src <= r[schema.TIMESTAMP] < src + FIVE


# ------------------------------------------------------------- sensor rate and devices


def test_sampling_min_inferred_per_patient(tmp_path: Path) -> None:
    write(tmp_path, "P90", cgm(f"{WINTER} 08:03", f"{WINTER} 14:03", every=5))
    write(tmp_path, "P91", cgm(f"{WINTER} 08:03", f"{WINTER} 14:03", every=15, device=CGM15))
    out = load(tmp_path)
    rates = out.groupby(schema.PATIENT_ID)[schema.SAMPLING_MIN].unique()
    assert list(rates["b90"]) == [5] and list(rates["b91"]) == [15]


def test_switch_to_another_rate_drops_the_rest_from_the_switch_day(tmp_path: Path) -> None:
    """A2: a 15-min sensor until day 3 noon, then a 5-min sensor; everything from
    the switch day's local midnight on is dropped and the patient stays a 15-min patient."""
    before = cgm("2001-01-10 00:01", "2001-01-13 11:46", every=15, device=CGM15)
    after = cgm("2001-01-13 12:02", "2001-01-15 23:57", every=5, device=CGM5)
    write(tmp_path, "P90", before + after + pump("2001-01-10 00:00", "2001-01-15 23:55"))
    out = load(tmp_path)
    assert (out[schema.SAMPLING_MIN] == 15).all()
    assert out[schema.TIMESTAMP].max() < pd.Timestamp("2001-01-13 00:00", tz="UTC")
    s = stats(out, "b90")
    dropped = sum(t["timestamp"] >= ts("2001-01-13") for t in before) + len(after)
    assert s.switch_bg_dropped == dropped
    assert s.switch_bg_dropped_share == pytest.approx(dropped / (len(before) + len(after)))


def test_switch_at_the_same_rate_only_breaks_the_segment(tmp_path: Path) -> None:
    """Two 5-min sensors in a row; nothing is dropped, a new segment starts at the switch."""
    write(
        tmp_path,
        "P90",
        cgm(f"{WINTER} 08:02", f"{WINTER} 10:02")
        + cgm(f"{WINTER} 10:07", f"{WINTER} 12:02", device=CGM5B),
    )
    out = load(tmp_path)
    seg_before = at(out, f"{WINTER} 10:05")[schema.SEGMENT_ID]
    seg_after = at(out, f"{WINTER} 10:10")[schema.SEGMENT_ID]
    assert seg_after == seg_before + 1
    assert out[schema.GLUCOSE].notna().sum() == 25 + 24
    assert stats(out, "b90").switch_bg_dropped == 0


def test_device_names_are_normalised_and_counted(tmp_path: Path) -> None:
    """A5: surrounding whitespace is stripped; a row without a device keeps its values and
    is ignored for switch detection. Both are counted."""
    recs = cgm(f"{WINTER} 08:02", f"{WINTER} 09:02", device=f" {CGM5}") + cgm(
        f"{WINTER} 09:07", f"{WINTER} 10:02"
    )
    recs.append({"timestamp": ts(f"{WINTER} 10:06"), "bg": 9.9, "device": None})
    recs += cgm(f"{WINTER} 10:12", f"{WINTER} 11:02")
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    s = stats(out, "b90")
    assert s.device_renamed_rows == 13
    assert s.device_missing_rows == 1
    seg = out[schema.SEGMENT_ID]
    assert (seg == seg.iloc[0]).all()  # whitespace and a missing device are no switch
    assert at(out, f"{WINTER} 10:10")[schema.GLUCOSE] == pytest.approx(schema.mmol_to_mgdl(9.9))


# ------------------------------------------------------------------------ duplicates


def test_identical_duplicate_rows_count_once(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 08:02", f"{WINTER} 09:02")
    recs.append(dict(recs[3]))
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    assert stats(out, "b90").duplicate_identical_rows == 1
    assert out[schema.GLUCOSE].notna().sum() == 13


def test_conflicting_duplicates_drop_the_bin_for_that_signal(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 08:02", f"{WINTER} 09:02") + pump(f"{WINTER} 08:00", f"{WINTER} 09:00")
    recs.append({"timestamp": ts(f"{WINTER} 08:17"), "bg": 12.3, "device": CGM5})  # vs 08:17
    recs.append({"timestamp": ts(f"{WINTER} 08:30"), "insulin": 2.0, "device": PUMP})  # vs 0.1
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    row = at(out, f"{WINTER} 08:20")
    assert np.isnan(row[schema.GLUCOSE])
    assert np.isnan(at(out, f"{WINTER} 08:30")[schema.INSULIN])
    assert at(out, f"{WINTER} 08:30")[schema.GLUCOSE] > 0  # other signals of the bin stay
    assert stats(out, "b90").duplicate_conflict_bins == {"bg": 1, "insulin": 1}


# ------------------------------------------------------------------------- DST (A3)


def _dst_frame(day: str) -> list[dict]:
    prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    recs = cgm(f"{prev} 22:02", f"{day} 06:02") + pump(f"{prev} 22:00", f"{day} 06:00")
    if day == AUTUMN:  # the repeated hour, interleaved as in the real files
        recs += cgm(f"{day} 01:04", f"{day} 01:59", value=lambda i, t: SENTINEL)
    else:  # a device would not write the nonexistent hour; this one did
        recs = [r for r in recs if not (ts(f"{day} 01:00") <= r["timestamp"] < ts(f"{day} 02:00"))]
        recs.append({"timestamp": ts(f"{day} 01:30"), "bg": SENTINEL, "device": CGM5})
    return recs


@pytest.mark.parametrize(
    ("day", "last_before", "first_after", "excluded"),
    [
        # autumn: 00:55 BST = 23:55 UTC the day before; 03:05 GMT = 03:05 UTC
        (AUTUMN, "2001-10-27 23:55", "2001-10-28 03:05", 37),
        # spring: 00:55 GMT = 00:55 UTC; 03:05 BST = 02:05 UTC
        (SPRING, "2001-03-25 00:55", "2001-03-25 02:05", 13),
    ],
)
def test_dst_window_is_dropped_with_a_break(
    tmp_path: Path, day: str, last_before: str, first_after: str, excluded: int
) -> None:
    write(tmp_path, "P90", _dst_frame(day))
    out = load(tmp_path)
    t = out[schema.TIMESTAMP]
    assert t.is_monotonic_increasing and not t.duplicated().any()
    before, after = at(out, last_before), at(out, first_after)
    assert after[schema.SEGMENT_ID] == before[schema.SEGMENT_ID] + 1
    gap = after[schema.TIMESTAMP] - before[schema.TIMESTAMP]
    assert gap == FIVE * (excluded + 1)  # the window's UTC slots are not emitted
    seg = out[out[schema.SEGMENT_ID] == before[schema.SEGMENT_ID]]
    assert (seg[schema.TIMESTAMP].diff().dropna() == FIVE).all()
    local = t.dt.tz_convert(schema.OPEN_TIMEZONE).dt.tz_localize(None)
    on_day = local.dt.strftime("%Y-%m-%d") == day
    mins = local.dt.hour * 60 + local.dt.minute
    assert not (on_day & mins.between(60, 180)).any()
    assert not np.isclose(out[schema.GLUCOSE], schema.mmol_to_mgdl(SENTINEL)).any()
    s = stats(out, "b90")
    assert s.dst_days == 1 and s.dst_rows_dropped > 0


# ------------------------------------------------------------------- segments and gaps


def test_long_glucose_gap_starts_a_segment(tmp_path: Path) -> None:
    recs = cgm(f"{WINTER} 08:02", f"{WINTER} 09:02") + cgm(f"{WINTER} 10:02", f"{WINTER} 11:02")
    write(tmp_path, "P90", recs + pump(f"{WINTER} 08:00", f"{WINTER} 11:00"))
    out = load(tmp_path, max_gap_minutes=30)
    assert (
        at(out, f"{WINTER} 10:05")[schema.SEGMENT_ID]
        == at(out, f"{WINTER} 09:05")[schema.SEGMENT_ID] + 1
    )
    assert np.isnan(at(out, f"{WINTER} 09:30")[schema.GLUCOSE])  # emitted, no reading


def test_gap_over_24h_is_not_emitted(tmp_path: Path) -> None:
    recs = cgm("2001-01-10 08:02", "2001-01-10 12:02") + cgm("2001-01-14 08:02", "2001-01-14 12:02")
    write(tmp_path, "P90", recs)
    out = load(tmp_path)
    assert len(out) == 2 * 49
    assert out[schema.SEGMENT_ID].nunique() == 2
    assert list(out[schema.DAY_INDEX].unique()) == [0, 4]  # local calendar days


def test_spans_restrict_by_day_offset(tmp_path: Path) -> None:
    """The bridge span (amendment A1): [start, end) in days from the file's first local midnight,
    with no slot emitted between two spans and a new segment at each."""
    recs = cgm("2001-01-10 00:02", "2001-01-13 23:57")
    write(tmp_path, "P90", recs)
    spans = {"b90": [[0.5, 1.0], [2.0, 2.25]]}  # day 0 12:00-24:00, day 2 00:00-06:00
    out = load(tmp_path, spans=spans)
    t = out[schema.TIMESTAMP]
    # spans are in bin labels: [12:00, 24:00) holds the 11:57 reading's bin, labelled 12:00
    assert t.min() == pd.Timestamp("2001-01-10 12:00", tz="UTC")
    assert t.max() == pd.Timestamp("2001-01-12 05:55", tz="UTC")
    day1 = (t >= pd.Timestamp("2001-01-11", tz="UTC")) & (t < pd.Timestamp("2001-01-12", tz="UTC"))
    assert not day1.any()
    assert out[schema.SEGMENT_ID].nunique() == 2
    assert stats(out, "b90").span_rows_dropped == len(recs) - out[schema.GLUCOSE].notna().sum()


def test_day_index_and_time_of_day_are_local(basic: pd.DataFrame) -> None:
    first = basic.iloc[0]  # the pump's 08:00 mark
    assert first[schema.DAY_INDEX] == 0
    assert first[schema.TIME_OF_DAY_MIN] == 8 * 60
    assert (basic[schema.PATIENT_ID] == "b90").all()


def test_glucose_converted_to_mgdl(basic: pd.DataFrame) -> None:
    g = basic[schema.GLUCOSE].dropna() / schema.MMOL_TO_MGDL
    assert np.allclose(g * 10, np.round(g * 10))
    assert 5.0 * schema.MMOL_TO_MGDL <= basic[schema.GLUCOSE].min()


def test_load_stats_attached(basic: pd.DataFrame) -> None:
    s = stats(basic, "b90")
    assert s.source_id == "P90"
    assert s.sampling_min == 5 and s.bg_readings == 49 and s.segments == 1
    assert s.slots == len(basic)
