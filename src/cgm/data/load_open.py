"""Read BrisT1D-Open per-participant CSVs into the canonical long frame (v2.1/brist1d-open).

Specified by tests/test_load_open.py (written first). The raw layout is in
:mod:`cgm.data.schema` (``OPEN_*``). In order, per participant file:

1. Device names are stripped of surrounding whitespace; rows without a device keep their
   values and are ignored for switch detection. Fully identical duplicate rows count once.
2. Sensor switches: each CGM device's rate is the nearest of 5 / 15 min to the median interval
   between its readings. A switch to a device of another rate drops every row from the switch
   day's local midnight on (the patient keeps its first rate); a switch at the same rate starts
   a new segment at the new device's first bin.
3. DST: on each spring and autumn transition day, every local bin labelled 01:00 .. 03:00 is
   dropped (the repeated autumn hour is interleaved in the files and cannot be resolved).
4. Optional bridge spans keep only bins whose local label falls in ``[start, end)`` days from
   the file's first local midnight.
5. Binning on right-closed 5-min bins ``(t-5, t]`` by exact time: bg keeps the last reading,
   carbs sum, gridded signals are taken as is (off a mark raises). A conflicting duplicate
   (same time and device, different values; or two values for one gridded bin) drops that bin
   for that signal. No value is placed before its own time (rule 2).
6. Local bin labels become tz-aware UTC (rule 3) on a contiguous 5-min UTC grid, minus the DST
   bins, bins outside the spans and runs of more than 24 h without any signal. Every hole in
   the emitted grid, every same-rate switch and every glucose gap longer than
   ``max_gap_minutes`` starts a new ``segment_id``.

Glucose is converted from mmol/L to mg/dL here. Missing insulin and carbs stay NaN.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cgm.data import schema
from cgm.data.load import gap_break_slots

log = logging.getLogger(__name__)

SLOT = pd.Timedelta(minutes=5)
DAY_SLOTS = 24 * 60 // 5
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
SIGNALS = [schema.OPEN_BG, schema.OPEN_CARBS, *schema.OPEN_GRIDDED]


@dataclass
class OpenLoadStats:
    """What happened while loading one participant. Attached as ``attrs["load_stats"]``.
    Counts, shares and day offsets only: never a date or a reading."""

    patient: str
    source_id: str
    rows: int
    sampling_min: int = 5
    device_renamed_rows: int = 0
    device_missing_rows: int = 0
    duplicate_identical_rows: int = 0
    duplicate_conflict_bins: dict[str, int] = field(default_factory=dict)
    dst_days: int = 0
    dst_rows_dropped: int = 0
    rate_switch_day_offset: int | None = None
    switch_rows_dropped: int = 0
    switch_bg_dropped: int = 0
    switch_bg_dropped_share: float = 0.0
    same_rate_switches: int = 0
    span_rows_dropped: int = 0
    holes: int = 0
    gap_breaks: int = 0
    bg_readings: int = 0
    slots: int = 0
    segments: int = 0
    insulin_coverage: float = 0.0


# ----------------------------------------------------------------------------- helpers


def _last_sunday(year: int, month: int) -> pd.Timestamp:
    end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return end - pd.Timedelta(days=(end.weekday() + 1) % 7)


def transition_days(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """Europe/London DST transition days (last Sunday of March and October) in range."""
    days = []
    for year in range(first.year, last.year + 1):
        for month in (3, 10):
            d = _last_sunday(year, month)
            if first.normalize() <= d <= last.normalize():
                days.append(d)
    return days


def _in_dst_window(labels: pd.Series, days: list[pd.Timestamp]) -> np.ndarray:
    """Local bin labels on a transition day from 01:00 to 03:00 inclusive."""
    if not days:
        return np.zeros(len(labels), dtype=bool)
    mins = (labels - labels.dt.normalize()) / pd.Timedelta(minutes=1)
    window = (mins >= schema.OPEN_DST_DROP_FIRST_LABEL_MIN) & (
        mins <= schema.OPEN_DST_DROP_LAST_LABEL_MIN
    )
    return (labels.dt.normalize().isin(days) & window).to_numpy()


def _sensor_rate(times: pd.Series) -> int | None:
    d = times.sort_values().diff().dt.total_seconds().div(60).to_numpy()[1:]
    d = d[(d > 0) & (d <= 60)]
    if len(d) == 0:
        return None
    med = float(np.median(d))
    return min(schema.OPEN_SENSOR_RATES, key=lambda r: abs(r - med))


def _to_utc(day0: pd.Timestamp, slot: int) -> pd.Timestamp:
    """The UTC time of a local bin label (outside the DST window, never ambiguous)."""
    local = (day0 + slot * SLOT).tz_localize(
        schema.OPEN_TIMEZONE, ambiguous="raise", nonexistent="raise"
    )
    return local.tz_convert("UTC")


def _patient_id(path: Path) -> str:
    m = schema.OPEN_ID_RE.match(path.stem)
    if m is None:
        raise ValueError(f"{path.name}: not a BrisT1D-Open participant file (PNN.csv)")
    return f"{schema.OPEN_ID_PREFIX}{m['num']}"


def open_files(raw_dir: Path) -> dict[str, Path]:
    """Canonical patient id -> CSV path for every participant file under ``raw_dir``."""
    files = sorted(Path(raw_dir).glob(schema.OPEN_FILE_GLOB))
    if not files:
        raise FileNotFoundError(f"no {schema.OPEN_FILE_GLOB} under {raw_dir}")
    out: dict[str, Path] = {}
    for f in files:
        pid = _patient_id(f)
        if pid in out:
            raise ValueError(f"{pid}: two files ({out[pid]}, {f})")
        out[pid] = f
    return out


# ------------------------------------------------------------------------- one patient


def _read(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False, dtype={"activity": object, "device": object})
    missing = [c for c in schema.OPEN_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    return raw[schema.OPEN_COLUMNS].copy()


def load_open_patient(
    path: Path,
    max_gap_minutes: int = 30,
    spans: list[list[float]] | None = None,
) -> tuple[pd.DataFrame, OpenLoadStats]:
    pid = _patient_id(path)
    df = _read(path)
    st = OpenLoadStats(patient=pid, source_id=path.stem, rows=len(df))

    naive = pd.to_datetime(df[schema.OPEN_TIMESTAMP], format=TIME_FORMAT)
    df[schema.OPEN_TIMESTAMP] = naive
    day0 = naive.min().normalize()

    # 1. devices and identical duplicates
    dev = df[schema.OPEN_DEVICE]
    stripped = dev.str.strip()
    st.device_renamed_rows = int((dev.notna() & (stripped != dev)).sum())
    stripped = stripped.where(stripped != "", None)
    st.device_missing_rows = int(stripped.isna().sum())
    df[schema.OPEN_DEVICE] = stripped
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    st.duplicate_identical_rows = before - len(df)

    # local right-closed bin label of every row, as a slot index from day0
    rel = (df[schema.OPEN_TIMESTAMP] - day0) / SLOT
    df["_slot"] = np.ceil(rel.to_numpy()).astype(np.int64)
    for col in schema.OPEN_GRIDDED:
        off = df[col].notna() & (rel != np.floor(rel))
        if off.any():
            raise ValueError(f"{pid}: {int(off.sum())} {col} values off a 5-min mark")

    # 2. sensor switches
    bg_rows = df[df[schema.OPEN_BG].notna()]
    if bg_rows.empty:
        raise ValueError(f"{pid}: no bg readings")
    with_dev = bg_rows[bg_rows[schema.OPEN_DEVICE].notna()].sort_values(schema.OPEN_TIMESTAMP)
    rates = {
        d: _sensor_rate(g[schema.OPEN_TIMESTAMP]) for d, g in with_dev.groupby(schema.OPEN_DEVICE)
    }
    devs = with_dev[schema.OPEN_DEVICE].to_numpy()
    starts = np.flatnonzero(np.r_[True, devs[1:] != devs[:-1]]) if len(devs) else []
    first_rate = rates[devs[0]] if len(devs) else None
    switch_breaks: list[int] = []
    for i in starts[1:]:
        d, t = devs[i], with_dev[schema.OPEN_TIMESTAMP].iloc[i]
        r = rates[d]
        if first_rate is not None and r is not None and r != first_rate:
            cut = t.normalize()
            drop = df[schema.OPEN_TIMESTAMP] >= cut
            st.rate_switch_day_offset = int((cut - day0).days)
            st.switch_rows_dropped = int(drop.sum())
            st.switch_bg_dropped = int((drop & df[schema.OPEN_BG].notna()).sum())
            st.switch_bg_dropped_share = st.switch_bg_dropped / len(bg_rows)
            df = df[~drop]
            break
        st.same_rate_switches += 1
        switch_breaks.append(int(with_dev["_slot"].iloc[i]))
    st.sampling_min = int(first_rate or schema.OPEN_SENSOR_RATES[0])

    # 3. DST window
    labels = day0 + df["_slot"] * SLOT
    days = transition_days(naive.min(), naive.max())
    st.dst_days = len(days)
    in_dst = _in_dst_window(labels, days)
    st.dst_rows_dropped = int(in_dst.sum())
    df = df[~in_dst]

    # 4. bridge spans
    allowed = None
    if spans:
        allowed = [(round(a * DAY_SLOTS), round(b * DAY_SLOTS)) for a, b in spans]
        keep = np.zeros(len(df), dtype=bool)
        for lo, hi in allowed:
            keep |= (df["_slot"] >= lo).to_numpy() & (df["_slot"] < hi).to_numpy()
        st.span_rows_dropped = int((~keep).sum())
        df = df[keep]
    if df.empty:
        raise ValueError(f"{pid}: no rows left after switch, DST and span filters")

    # 5. conflicts and binning (per local slot)
    conflicts: dict[str, set[int]] = {s: set() for s in SIGNALS}
    by_time = df.groupby([schema.OPEN_TIMESTAMP, schema.OPEN_DEVICE], dropna=False)
    for sig in (schema.OPEN_BG, schema.OPEN_CARBS):
        n = by_time[sig].transform("nunique")
        conflicts[sig] |= set(df.loc[n > 1, "_slot"].tolist())
    for sig in schema.OPEN_GRIDDED:
        n = df.groupby("_slot")[sig].transform("nunique")
        conflicts[sig] |= set(df.loc[n > 1, "_slot"].tolist())
    st.duplicate_conflict_bins = {s: len(v) for s, v in conflicts.items() if v}

    srt = df.sort_values(schema.OPEN_TIMESTAMP, kind="stable")
    binned: dict[str, pd.Series] = {}
    bg = srt[srt[schema.OPEN_BG].notna()].groupby("_slot")[schema.OPEN_BG].last()
    binned[schema.OPEN_BG] = bg
    carbs = srt[srt[schema.OPEN_CARBS].notna()].groupby("_slot")[schema.OPEN_CARBS].sum()
    binned[schema.OPEN_CARBS] = carbs
    for sig in schema.OPEN_GRIDDED:
        binned[sig] = srt[srt[sig].notna()].groupby("_slot")[sig].first()
    for sig, bad in conflicts.items():
        if bad:
            binned[sig] = binned[sig].drop(index=list(bad), errors="ignore")

    # 6. UTC grid
    lo_slot, hi_slot = int(df["_slot"].min()), int(df["_slot"].max())
    grid = pd.date_range(_to_utc(day0, lo_slot), _to_utc(day0, hi_slot), freq=SLOT)
    local = pd.Series(grid.tz_convert(schema.OPEN_TIMEZONE).tz_localize(None))
    lslot = ((local - day0) / SLOT).round().astype(np.int64).to_numpy()

    emit = ~_in_dst_window(local, days)
    if allowed is not None:
        inside = np.zeros(len(grid), dtype=bool)
        for lo, hi in allowed:
            inside |= (lslot >= lo) & (lslot < hi)
        emit &= inside
    values = {
        sig: pd.Series(lslot).map(s).to_numpy() if len(s) else np.full(len(grid), np.nan)
        for sig, s in binned.items()
    }
    any_signal = np.zeros(len(grid), dtype=bool)
    for v in values.values():
        any_signal |= ~pd.isna(v)
    # runs of more than 24 h without any signal are not emitted
    hole_slots = schema.OPEN_HOLE_MINUTES // 5
    empty = ~any_signal
    edges = np.flatnonzero(np.diff(np.r_[0, empty.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a > hole_slots:
            emit[a:b] = False
            st.holes += 1

    idx = np.flatnonzero(emit)  # UTC slot numbers from the grid start
    grid_idx = pd.Series(np.arange(len(grid)), index=lslot)
    breaks = set(np.flatnonzero(np.diff(idx) > 1) + 1)  # positions in idx after a hole
    breaks = {int(idx[p]) for p in breaks}
    for s in switch_breaks:
        if s in grid_idx.index:
            breaks.add(int(np.atleast_1d(grid_idx.loc[s])[0]))
    missing = pd.isna(values[schema.OPEN_BG])
    gaps = gap_break_slots(idx, missing, max_gap_minutes // 5)
    st.gap_breaks = len(gaps)
    breaks |= set(gaps)
    br = np.array(sorted(breaks), dtype=np.int64)
    segment = np.searchsorted(br, idx, side="right")

    loc = local.to_numpy()[idx]
    loc = pd.Series(loc)
    out = pd.DataFrame(
        {
            schema.PATIENT_ID: pid,
            schema.TIMESTAMP: grid[idx],
            schema.DAY_INDEX: (loc.dt.normalize() - day0).dt.days.to_numpy(),
            schema.SEGMENT_ID: segment,
            schema.TIME_OF_DAY_MIN: (loc.dt.hour * 60 + loc.dt.minute).to_numpy(),
            schema.SAMPLING_MIN: st.sampling_min,
            schema.GLUCOSE: schema.mmol_to_mgdl(values[schema.OPEN_BG][idx].astype(float)),
        }
    )
    for sig, canonical in schema.OPEN_SERIES_TO_CANONICAL.items():
        if sig == schema.OPEN_BG:
            continue
        v = values[sig][idx]
        out[canonical] = v if sig == "activity" else v.astype(float)

    has_bg = out[schema.GLUCOSE].notna()
    st.bg_readings = int(has_bg.sum())
    st.slots = len(out)
    st.segments = int(out[schema.SEGMENT_ID].nunique())
    st.insulin_coverage = (
        float(out.loc[has_bg, schema.INSULIN].notna().mean()) if has_bg.any() else 0.0
    )
    return out[schema.CANONICAL_COLUMNS], st


def load_open(
    raw_dir: Path,
    max_gap_minutes: int = 30,
    patients: list[str] | None = None,
    spans: dict[str, list[list[float]]] | None = None,
) -> pd.DataFrame:
    """Every (or the listed) BrisT1D-Open participant under ``raw_dir`` as one canonical frame,
    sorted by patient then time; per-patient :class:`OpenLoadStats` in ``attrs["load_stats"]``.

    ``spans`` maps a patient id to ``[[start, end), ...]`` in days from the file's first local
    midnight (the bridge overlay); patients without an entry are loaded whole."""
    if max_gap_minutes <= 0:
        raise ValueError("max_gap_minutes must be positive")
    files = open_files(raw_dir)
    if patients is not None:
        unknown = sorted(set(patients) - set(files))
        if unknown:
            raise ValueError(f"patients not in {raw_dir}: {unknown}")
        files = {p: files[p] for p in sorted(patients)}
    frames, stats = [], []
    for pid, path in files.items():
        frame, st = load_open_patient(path, max_gap_minutes, (spans or {}).get(pid))
        frames.append(frame)
        stats.append(st)
        log.info(
            "%s: %d rows -> %d slots, %d readings, %d segments, sensor %d min, "
            "insulin coverage %.2f, DST rows dropped %d, switch bg dropped %d",
            pid,
            st.rows,
            st.slots,
            st.bg_readings,
            st.segments,
            st.sampling_min,
            st.insulin_coverage,
            st.dst_rows_dropped,
            st.switch_bg_dropped,
        )
    out = pd.concat(frames, ignore_index=True)
    out.attrs["load_stats"] = stats
    return out
