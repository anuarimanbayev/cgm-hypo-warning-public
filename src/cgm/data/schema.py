"""Canonical column names and the raw BrisT1D layout they are built from.

Nothing outside this module should hard-code a column name.

Raw layout (train.csv, 177,024 rows x 508 columns; test.csv has no target column)
---------------------------------------------------------------------------------
One row = one sample. ``id`` is ``<p_num>_<running index>`` and rows are in time order
within a patient. ``time`` is clock time of day only (HH:MM:SS); there is NO date.
Each row carries a 6 h history at 5-minute slots for seven signals, named
``<prefix>-H:MM`` for H:MM in 5:55 ... 0:00 (72 columns each, oldest first when sorted
by minutes back), plus in train.csv a single target ``bg+1:00`` = glucose 60 min later.

Verified on the raw files (scripts/verify_overlap.py, scripts/check_data.py):

* 9 patients in train.csv, ~91 days each. Row stride is 5 min for six of them and
  15 min for p01, p05, p06, whose sensors also only report every 15 min (the 5-min
  slots in between are >90% NaN). Sampling rate is therefore per patient.
* Consecutive rows are sliding views of one series: every shared slot agrees, with
  zero contradictions and zero hidden 24 h jumps. Stitching is safe.
* Glucose is mmol/L with 0.1 resolution (2.2 .. 27.8). Converted to mg/dL on load.
* test.csv rows are isolated windows from 13 patients (5 unseen), unlabeled.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------- raw columns

RAW_ID = "id"
RAW_PATIENT = "p_num"
RAW_TIME_OF_DAY = "time"  # HH:MM:SS clock time, no date
RAW_TARGET = "bg+1:00"  # train.csv only

RAW_SLOT_MIN = 5
RAW_HISTORY_SLOTS = 72  # -5:55 .. -0:00
RAW_HISTORY_MIN = RAW_SLOT_MIN * RAW_HISTORY_SLOTS  # 360

# raw series prefix -> canonical long-format column
RAW_SERIES_TO_CANONICAL: dict[str, str] = {
    "bg": "glucose_mgdl",
    "insulin": "insulin_units",
    "carbs": "carbs_g",
    "hr": "hr_bpm",
    "steps": "steps",
    "cals": "cals_kcal",
    "activity": "activity",  # free-text activity label, see data/raw/activities.txt
}

RAW_GLUCOSE_UNIT = "mmol/L"
MMOL_TO_MGDL = 18.0182

_OFFSET_RE = re.compile(r"^(?P<prefix>[a-z]+)(?P<sign>[-+])(?P<h>\d+):(?P<m>\d{2})$")


def parse_offset_minutes(column: str) -> tuple[str, int]:
    """Split ``'bg-0:15'`` into ``('bg', -15)`` and ``'bg+1:00'`` into ``('bg', 60)``."""
    m = _OFFSET_RE.match(column)
    if m is None:
        raise ValueError(f"not a raw series column: {column!r}")
    minutes = int(m["h"]) * 60 + int(m["m"])
    return m["prefix"], -minutes if m["sign"] == "-" else minutes


def history_columns(columns: list[str], prefix: str) -> list[str]:
    """The 72 history columns for ``prefix``, ordered oldest first (``-5:55`` ... ``-0:00``)."""
    found = []
    for col in columns:
        try:
            p, offset = parse_offset_minutes(col)
        except ValueError:
            continue
        if p == prefix and offset <= 0:
            found.append((offset, col))
    cols = [col for _, col in sorted(found)]
    if len(cols) != RAW_HISTORY_SLOTS:
        raise ValueError(f"expected {RAW_HISTORY_SLOTS} '{prefix}-' columns, found {len(cols)}")
    return cols


def mmol_to_mgdl(value):  # noqa: ANN001 - works on floats, arrays and Series
    return value * MMOL_TO_MGDL


# ---------------------------------------------------------------------- canonical columns
# Long format: one row per patient per 5-minute grid slot, produced by cgm.data.load.

PATIENT_ID = "patient_id"
TIMESTAMP = "ts_utc"  # tz-aware UTC on a SYNTHETIC epoch, see below (rule 3)
DAY_INDEX = "day_index"  # 0-based day counter within a patient, from time-of-day wraps
SEGMENT_ID = "segment_id"  # 0-based contiguous-run counter within a patient
TIME_OF_DAY_MIN = "time_of_day_min"  # real clock time, minutes since local midnight
SAMPLING_MIN = "sampling_min"  # per-patient sensor rate: 5 or 15
GLUCOSE = RAW_SERIES_TO_CANONICAL["bg"]  # mg/dL after conversion
INSULIN = RAW_SERIES_TO_CANONICAL["insulin"]
CARBS = RAW_SERIES_TO_CANONICAL["carbs"]
HEART_RATE = RAW_SERIES_TO_CANONICAL["hr"]
STEPS = RAW_SERIES_TO_CANONICAL["steps"]
CALORIES = RAW_SERIES_TO_CANONICAL["cals"]
ACTIVITY = RAW_SERIES_TO_CANONICAL["activity"]

CANONICAL_COLUMNS = [
    PATIENT_ID,
    TIMESTAMP,
    DAY_INDEX,
    SEGMENT_ID,
    TIME_OF_DAY_MIN,
    SAMPLING_MIN,
    GLUCOSE,
    INSULIN,
    CARBS,
    HEART_RATE,
    STEPS,
    CALORIES,
    ACTIVITY,
]

GLUCOSE_UNIT = "mg/dL"

# Added by cgm.data.splits.assign_splits (rule 1).
SPLIT = "split"  # per patient: train | val | test
PERIOD = "period"  # per row: fit | purge | holdout

# The raw data has no dates, only clock time. The loader builds a monotonic timeline per
# patient by counting time-of-day wraps, then anchors it to this epoch so that TIMESTAMP is
# a real tz-aware UTC datetime and ordering / arithmetic work everywhere (rule 3).
# These datetimes are NOT the real dates of the study and must never be shown as such.
TIMESTAMPS_ARE_SYNTHETIC = True
SYNTHETIC_EPOCH_UTC = "2000-01-01T00:00:00Z"

# Patients present in the raw files (for split sanity checks; not a substitute for reading).
TRAIN_PATIENTS = ["p01", "p02", "p03", "p04", "p05", "p06", "p10", "p11", "p12"]
COARSE_PATIENTS = ["p01", "p05", "p06"]  # 15-minute sensors

# ---------------------------------------------------------- BrisT1D-Open raw layout (v2.1)
# BrisT1D-Open on data.bris (doi 10.5523/bris.33z5jc8fa6tob21ptrugzqog08, CC BY 4.0), read by
# cgm.data.load_open. Verified on the real files with scripts/inspect_open.py (a private
# inspection script that prints aggregates only; not part of the package):
#
# * One CSV per participant, device_data/processed_state/PNN.csv, 20 files, 95-226 days each.
# * One row = one device's values at one naive LOCAL (Europe/London wall-clock) time; a time
#   repeats once per device. CGM rows carry bg (mmol/L, 0.1 resolution) at the sensor's own
#   times, some with seconds; pump rows carry insulin on 5-min marks (total of the previous
#   5 min) and carbs at their own times; watch rows carry hr / dist / steps / cals / activity
#   on 5-min marks (previous 5 min).
# * The authors sorted by naive time and dropped duplicates, so the repeated autumn hour is
#   interleaved and cannot be resolved; no spring transition is in the data.
# * Device names may carry surrounding whitespace; a few rows have no device.

OPEN_FILE_GLOB = "**/device_data/processed_state/P*.csv"
OPEN_ID_RE = re.compile(r"^P(?P<num>\d{2})$")
OPEN_ID_PREFIX = "b"  # P<nn> -> b<nn>: never collides with the Kaggle p ids, implies no mapping
OPEN_TIMEZONE = "Europe/London"
OPEN_TIMESTAMP = "timestamp"
OPEN_DEVICE = "device"
OPEN_COLUMNS = [
    OPEN_TIMESTAMP,
    "bg",
    "insulin",
    "carbs",
    "hr",
    "dist",
    "steps",
    "cals",
    "activity",
    OPEN_DEVICE,
]
OPEN_GLUCOSE_UNIT = "mmol/L"
# readings at their own times, binned right-closed (t-5, t]: bg keeps the last, carbs sum
OPEN_BG = "bg"
OPEN_CARBS = "carbs"
# already on right-labelled 5-min marks (value covers the previous 5 min): taken as is
OPEN_GRIDDED = ["insulin", "hr", "steps", "cals", "activity"]
# Open column -> canonical column (dist and device are not in the canonical frame)
OPEN_SERIES_TO_CANONICAL: dict[str, str] = {
    "bg": GLUCOSE,
    "insulin": INSULIN,
    "carbs": CARBS,
    "hr": HEART_RATE,
    "steps": STEPS,
    "cals": CALORIES,
    "activity": ACTIVITY,
}
# DST (plan amendment A3): on each autumn and spring transition day every local 5-min bin
# labelled 01:00 .. 03:00 (readings in (00:55, 03:00]) is dropped, with a segment break.
OPEN_DST_DROP_FIRST_LABEL_MIN = 60
OPEN_DST_DROP_LAST_LABEL_MIN = 180
# a run with no signal at all longer than this is not emitted on the grid (plan 2, > 24 h)
OPEN_HOLE_MINUTES = 24 * 60
OPEN_SENSOR_RATES = (5, 15)

# Whether a dataset kind's TIMESTAMP holds synthetic dates (above) or real ones. Real dates are
# never shown or committed; only durations and day offsets.
TIMESTAMPS_ARE_SYNTHETIC_BY_KIND: dict[str, bool] = {
    "bristol_raw": True,
    "simulator": True,
    "bristol_open": False,
}
