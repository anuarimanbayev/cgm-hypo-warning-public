"""Rule 3: all timestamps are stored and compared in UTC."""

from __future__ import annotations

import pandas as pd
import pytest

from cgm.data import schema
from cgm.data.load import ensure_utc


def test_naive_without_assumed_tz_is_rejected() -> None:
    naive = pd.Series(pd.to_datetime(["2024-01-01 08:00"]))
    with pytest.raises(ValueError, match="naive"):
        ensure_utc(naive)


def test_naive_with_assumed_tz_converts_to_utc() -> None:
    naive = pd.Series(pd.to_datetime(["2024-01-01 08:00"]))
    out = ensure_utc(naive, assume_tz="Europe/London")
    assert str(out.dt.tz) == "UTC"
    assert out.iloc[0] == pd.Timestamp("2024-01-01 08:00", tz="UTC")


def test_aware_non_utc_is_converted() -> None:
    aware = pd.Series(pd.to_datetime(["2024-07-01 09:00"])).dt.tz_localize("Europe/London")
    out = ensure_utc(aware)
    assert str(out.dt.tz) == "UTC"
    assert out.iloc[0] == pd.Timestamp("2024-07-01 08:00", tz="UTC")  # BST is UTC+1


def test_synthetic_fixture_is_utc(synthetic_cgm: pd.DataFrame) -> None:
    assert str(synthetic_cgm[schema.TIMESTAMP].dt.tz) == "UTC"


def test_open_loader_stores_utc_across_an_autumn_transition(tmp_path) -> None:
    """BrisT1D-Open stores naive Europe/London wall time; the loader returns tz-aware UTC,
    strictly increasing, 5-min spaced within every segment, across the 25 h day (rule 3)."""
    from cgm.data.load_open import load_open

    d = tmp_path / "doi" / "device_data" / "processed_state"
    d.mkdir(parents=True)
    t = pd.date_range("2001-10-27 20:02", "2001-10-28 08:02", freq="5min")
    df = pd.DataFrame({c: None for c in schema.OPEN_COLUMNS}, index=range(len(t)))
    df["timestamp"] = t.strftime("%Y-%m-%d %H:%M:%S")
    df["bg"], df["device"] = 6.0, "CGM"
    df.to_csv(d / "P90.csv", index=False)
    out = load_open(tmp_path)
    ts = out[schema.TIMESTAMP]
    assert str(ts.dt.tz) == "UTC"
    assert ts.is_monotonic_increasing and not ts.duplicated().any()
    for _, seg in out.groupby(schema.SEGMENT_ID):
        assert (seg[schema.TIMESTAMP].diff().dropna() == pd.Timedelta(minutes=5)).all()
    # 20:05 BST on the 27th is 19:05 UTC; 08:05 GMT on the 28th is 08:05 UTC
    assert ts.min() == pd.Timestamp("2001-10-27 19:05", tz="UTC")
    assert ts.max() == pd.Timestamp("2001-10-28 08:05", tz="UTC")
