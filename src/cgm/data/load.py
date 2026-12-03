"""Read raw BrisT1D files into one tidy long frame with UTC timestamps.

:func:`ensure_utc` enforces rule 3 for any real datetime column. :func:`stitch_windows`
turns the wide, date-less raw rows into one series per patient; :func:`load_raw` wraps it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cgm.data import schema

log = logging.getLogger(__name__)

SLOT_MIN = schema.RAW_SLOT_MIN
HISTORY = schema.RAW_HISTORY_SLOTS
DAY_SLOTS = 24 * 60 // SLOT_MIN
TARGET_OFFSET_SLOTS = 60 // SLOT_MIN  # bg+1:00


def ensure_utc(series: pd.Series, assume_tz: str | None = None) -> pd.Series:
    """Return ``series`` as tz-aware UTC datetimes.

    - tz-aware input is converted to UTC.
    - naive input is localized to ``assume_tz`` first, then converted; if ``assume_tz`` is
      None, naive input is rejected so a wrong assumption can never slip through silently.
    """
    dt = pd.to_datetime(series)
    if dt.dt.tz is None:
        if assume_tz is None:
            raise ValueError("naive timestamps: pass assume_tz to state their timezone")
        dt = dt.dt.tz_localize(assume_tz)
    return dt.dt.tz_convert("UTC")


@dataclass
class StitchStats:
    """What happened while stitching one patient. Attached to the output as ``attrs``."""

    patient: str
    rows: int
    stride_min: int
    sampling_min: int
    hidden_jumps: int = 0
    uncheckable: int = 0
    gap_breaks: int = 0
    target_history_mismatches: int = 0
    segments: int = 0
    slots: int = 0
    readings: int = 0
    breaks: list[int] = field(default_factory=list, repr=False)


class _Grid:
    """Growable per-patient 5-minute grid, one array per raw series."""

    def __init__(self, prefixes: list[str], size: int) -> None:
        self.size = 0
        self.arrays: dict[str, np.ndarray] = {}
        self.from_target = np.zeros(0, dtype=bool)
        self.prefixes = prefixes
        self._grow(size)

    def _grow(self, size: int) -> None:
        if size <= self.size:
            return
        size = max(size, int(self.size * 1.5))
        extra = size - self.size
        for prefix in self.prefixes:
            if prefix in self.arrays:
                old = self.arrays[prefix]
            else:
                old = np.empty(0, dtype=object if prefix == "activity" else float)
            pad = (
                np.full(extra, None, dtype=object)
                if old.dtype == object
                else np.full(extra, np.nan)
            )
            self.arrays[prefix] = np.concatenate([old, pad])
        self.from_target = np.concatenate([self.from_target, np.zeros(extra, dtype=bool)])
        self.size = size

    def ensure(self, size: int) -> None:
        self._grow(size)


def _mode(values: np.ndarray, default: int) -> int:
    if len(values) == 0:
        return default
    uniq, counts = np.unique(values, return_counts=True)
    return int(uniq[np.argmax(counts)])


def _isna_obj(values: np.ndarray) -> np.ndarray:
    return pd.isna(values)


def gap_break_slots(slots: np.ndarray, missing: np.ndarray, max_gap_slots: int) -> list[int]:
    """Slots where a new segment starts because a run of missing glucose longer than
    ``max_gap_slots`` ended there. ``slots`` are the emitted grid slots in order (holes
    allowed); ``missing`` is indexed by slot number. Shared by the loader and the simulator."""
    breaks: list[int] = []
    run = 0
    for slot in slots:
        if missing[slot]:
            run += 1
        else:
            if run > max_gap_slots:
                breaks.append(int(slot))
            run = 0
    return breaks


def _stitch_patient(
    patient: str,
    g: pd.DataFrame,
    hist_cols: dict[str, list[str]],
    has_target: bool,
    max_gap_slots: int,
) -> tuple[pd.DataFrame, StitchStats]:
    n = len(g)
    tod_min = pd.to_timedelta(g[schema.RAW_TIME_OF_DAY]).dt.total_seconds().to_numpy() / 60
    if not np.all(tod_min % SLOT_MIN == 0):
        raise ValueError(f"{patient}: clock times are not aligned to {SLOT_MIN}-minute slots")
    tod_slot = (tod_min // SLOT_MIN).astype(int)
    d = np.diff(tod_min) % (24 * 60)
    stride = _mode(d, default=SLOT_MIN)
    day = np.concatenate([[0], np.cumsum(np.diff(tod_min) < 0)])
    row_end = day * DAY_SLOTS + tod_slot  # provisional absolute end slot of each window
    if row_end[0] - HISTORY + 1 < 0:
        row_end = row_end + DAY_SLOTS  # first window began the day before its clock time

    hist = {p: g[cols].to_numpy() for p, cols in hist_cols.items()}
    for p in hist:
        if p != "activity":
            hist[p] = hist[p].astype(float)
    bg_hist = hist["bg"]
    target = g[schema.RAW_TARGET].to_numpy(dtype=float) if has_target else None

    grid = _Grid(list(hist_cols), int(row_end[-1]) + TARGET_OFFSET_SLOTS + 1)
    stats = StitchStats(patient=patient, rows=n, stride_min=stride, sampling_min=SLOT_MIN)
    bump = 0
    holes: list[tuple[int, int]] = []  # inclusive slot ranges never emitted (hidden jumps)
    breaks: list[int] = []  # slots where a new segment starts
    last_covered = -1
    first_slot = int(row_end[0]) - HISTORY + 1

    for i in range(n):
        e = int(row_end[i]) + bump
        s = e - HISTORY + 1

        if i > 0 and s <= last_covered:
            hi = min(e, last_covered)
            new = bg_hist[i, : hi - s + 1]
            old = grid.arrays["bg"][s : hi + 1]
            both = ~np.isnan(new) & ~np.isnan(old) & ~grid.from_target[s : hi + 1]
            if both.any() and not np.allclose(new[both], old[both]):
                # the row contradicts the series: a hidden jump of at least one day
                stats.hidden_jumps += 1
                bump += DAY_SLOTS
                e += DAY_SLOTS
                s += DAY_SLOTS
                holes.append((last_covered + 1, s - 1))
                breaks.append(s)
            elif not both.any() and d[i - 1] == stride:
                stats.uncheckable += 1
                breaks.append(s)

        grid.ensure(e + TARGET_OFFSET_SLOTS + 1)

        # history: written wherever the grid is empty or only holds a target value
        for prefix, values in hist.items():
            vals = values[i]
            arr = grid.arrays[prefix]
            if arr.dtype == object:
                m = ~_isna_obj(vals) & _isna_obj(arr[s : e + 1])
            else:
                m = ~np.isnan(vals) & (np.isnan(arr[s : e + 1]) | grid.from_target[s : e + 1])
                if prefix == "bg":
                    replaced = m & grid.from_target[s : e + 1]
                    if replaced.any():
                        stats.target_history_mismatches += int(
                            (~np.isclose(vals[replaced], arr[s : e + 1][replaced])).sum()
                        )
            if m.any():
                arr[s : e + 1][m] = vals[m]
        grid.from_target[s : e + 1] = False

        # target: only fills an empty slot, never contradicts history
        t = e + TARGET_OFFSET_SLOTS
        if target is not None:
            if not np.isnan(target[i]) and np.isnan(grid.arrays["bg"][t]):
                grid.arrays["bg"][t] = target[i]
                grid.from_target[t] = True
            last_covered = max(last_covered, t)
        else:
            last_covered = max(last_covered, e)

    # emitted slots: contiguous from the first window to the last covered slot, minus holes
    keep = np.zeros(last_covered + 1, dtype=bool)
    keep[first_slot:] = True
    for lo, hi in holes:
        keep[lo : hi + 1] = False
    slots = np.flatnonzero(keep)

    bg = grid.arrays["bg"][: last_covered + 1]

    # gaps: a run of missing glucose longer than max_gap starts a new segment
    missing = np.isnan(bg) & keep
    gap_breaks = gap_break_slots(slots, missing, max_gap_slots)
    breaks.extend(gap_breaks)
    stats.gap_breaks += len(gap_breaks)

    breaks_arr = np.unique(np.array(breaks, dtype=int)) if breaks else np.array([], dtype=int)
    segment = np.searchsorted(breaks_arr, slots, side="right")

    reading_slots = slots[~np.isnan(bg[slots])]
    sampling = _mode(np.diff(reading_slots), default=1) * SLOT_MIN if len(reading_slots) > 1 else 5
    stats.sampling_min = int(sampling)
    stats.segments = int(segment.max()) + 1 if len(segment) else 0
    stats.slots = int(len(slots))
    stats.readings = int(len(reading_slots))
    stats.breaks = [int(b) for b in breaks_arr]

    epoch = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
    day0 = first_slot // DAY_SLOTS  # day_index and the synthetic clock start at the first day
    rel = slots - day0 * DAY_SLOTS
    out = pd.DataFrame(
        {
            schema.PATIENT_ID: patient,
            schema.TIMESTAMP: epoch + pd.to_timedelta(rel * SLOT_MIN, unit="min"),
            schema.DAY_INDEX: rel // DAY_SLOTS,
            schema.SEGMENT_ID: segment,
            schema.TIME_OF_DAY_MIN: (slots % DAY_SLOTS) * SLOT_MIN,
            schema.SAMPLING_MIN: int(sampling),
            schema.GLUCOSE: schema.mmol_to_mgdl(bg[slots]),
        }
    )
    for prefix, canonical in schema.RAW_SERIES_TO_CANONICAL.items():
        if prefix == "bg":
            continue
        if prefix in grid.arrays:
            out[canonical] = grid.arrays[prefix][: last_covered + 1][slots]
        else:
            out[canonical] = np.nan
    return out[schema.CANONICAL_COLUMNS], stats


def stitch_windows(raw: pd.DataFrame, max_gap_minutes: int = 30) -> pd.DataFrame:
    """Stitch wide BrisT1D rows (one 6 h window each) into the canonical long frame.

    Output columns: :data:`cgm.data.schema.CANONICAL_COLUMNS`, one row per patient per
    5-minute grid slot from the first to the last slot any window or target covers,
    sorted by patient then timestamp, no duplicate (patient, timestamp) pairs.
    Glucose is converted from mmol/L to mg/dL here and nowhere else. Per-patient
    :class:`StitchStats` are attached as ``out.attrs["stitch_stats"]``.

    Stitching contract (verified on the real files by scripts/verify_overlap.py, specified
    by tests/test_stitch.py):

    - Rows are processed per patient in the order given (``id`` order). A drop in clock time
      between consecutive rows means a new day: ``day_index`` increments and the synthetic
      timestamp keeps increasing.
    - Every value a window claims for a slot is written to the grid. If a slot already holds
      a different history value, the new row contradicts the series: this is a hidden jump
      of at least a day, so ``day_index`` increments by one extra day, the unknown stretch
      in between is not emitted, and a new ``segment_id`` starts at that row. Nothing is
      overwritten.
    - The ``bg+1:00`` target only fills empty slots; later history takes precedence over it.
    - A regular-stride row whose whole overlap region is NaN on both sides cannot be
      verified and is treated as a break as well.
    - A gap between consecutive windows that the later window's history covers is not a
      break and loses no readings.
    - Within the grid, a run of missing glucose longer than ``max_gap_minutes`` starts a new
      ``segment_id`` at the next reading.
    - ``sampling_min`` is the patient's sensor rate (5 or 15), inferred from where readings
      actually land; the grid itself always stays at 5 minutes.
    """
    if max_gap_minutes <= 0:
        raise ValueError("max_gap_minutes must be positive")
    columns = list(raw.columns)
    hist_cols = {
        prefix: schema.history_columns(columns, prefix)
        for prefix in schema.RAW_SERIES_TO_CANONICAL
        if any(c.startswith(f"{prefix}-") for c in columns)
    }
    if "bg" not in hist_cols:
        raise ValueError("raw frame has no bg-H:MM history columns")
    has_target = schema.RAW_TARGET in columns
    max_gap_slots = max_gap_minutes // SLOT_MIN

    frames, stats = [], []
    for patient, g in raw.groupby(schema.RAW_PATIENT, sort=True):
        frame, st = _stitch_patient(str(patient), g, hist_cols, has_target, max_gap_slots)
        frames.append(frame)
        stats.append(st)
        log.info(
            "%s: %d rows -> %d slots, %d readings, %d segments, %d hidden jumps, "
            "%d uncheckable, %d gap breaks, %d target/history mismatches",
            st.patient,
            st.rows,
            st.slots,
            st.readings,
            st.segments,
            st.hidden_jumps,
            st.uncheckable,
            st.gap_breaks,
            st.target_history_mismatches,
        )
    out = pd.concat(frames, ignore_index=True)
    out.attrs["stitch_stats"] = stats
    return out


def load_raw(
    raw_dir: Path, max_gap_minutes: int = 30, patients: list[str] | None = None
) -> pd.DataFrame:
    """Read ``train.csv`` under ``raw_dir`` and return :func:`stitch_windows` of it.

    ``patients`` restricts the rows to those ``p_num`` values before stitching.
    """
    # activity-* columns are mostly empty with occasional strings; low_memory=False avoids
    # chunked dtype guessing and the mixed-type warning
    raw = pd.read_csv(raw_dir / "train.csv", low_memory=False)
    if patients is not None:
        unknown = set(patients) - set(raw[schema.RAW_PATIENT].unique())
        if unknown:
            raise ValueError(f"patients not in train.csv: {sorted(unknown)}")
        raw = raw[raw[schema.RAW_PATIENT].isin(patients)]
    return stitch_windows(raw, max_gap_minutes=max_gap_minutes)
