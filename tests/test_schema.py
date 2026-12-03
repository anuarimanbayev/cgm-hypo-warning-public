"""The raw-column helpers and the unit conversion the loader relies on."""

from __future__ import annotations

import numpy as np
import pytest

from cgm.data import schema


def _raw_columns() -> list[str]:
    cols = ["id", "p_num", "time"]
    for prefix in schema.RAW_SERIES_TO_CANONICAL:
        for slot in range(schema.RAW_HISTORY_SLOTS - 1, -1, -1):
            cols.append(f"{prefix}-{slot * 5 // 60}:{slot * 5 % 60:02d}")
    cols.append("bg+1:00")
    return cols


def test_parse_offsets() -> None:
    assert schema.parse_offset_minutes("bg-0:15") == ("bg", -15)
    assert schema.parse_offset_minutes("bg-5:55") == ("bg", -355)
    assert schema.parse_offset_minutes("bg-0:00") == ("bg", 0)
    assert schema.parse_offset_minutes("bg+1:00") == ("bg", 60)
    with pytest.raises(ValueError):
        schema.parse_offset_minutes("p_num")


def test_history_columns_are_72_oldest_first() -> None:
    cols = schema.history_columns(_raw_columns(), "bg")
    assert len(cols) == 72
    assert cols[0] == "bg-5:55" and cols[-1] == "bg-0:00"
    assert "bg+1:00" not in cols


def test_history_columns_rejects_incomplete_window() -> None:
    with pytest.raises(ValueError, match="expected 72"):
        schema.history_columns(_raw_columns()[:-5], "activity")


def test_hypo_threshold_matches_clinical_mmol_convention() -> None:
    # 70 mg/dL is 3.885 mmol/L. With 0.1 mmol/L resolution, 3.8 is hypo and 3.9 is not,
    # which is the usual "< 3.9 mmol/L" clinical rule.
    assert schema.mmol_to_mgdl(3.8) < 70
    assert schema.mmol_to_mgdl(3.9) >= 70
    # No raw value sits close enough to 70 for float noise to flip it.
    grid = np.round(np.arange(2.2, 27.9, 0.1), 1)
    assert np.min(np.abs(schema.mmol_to_mgdl(grid) - 70)) > 0.2


def test_canonical_columns_unique_and_cover_every_series() -> None:
    assert len(set(schema.CANONICAL_COLUMNS)) == len(schema.CANONICAL_COLUMNS)
    for canonical in schema.RAW_SERIES_TO_CANONICAL.values():
        assert canonical in schema.CANONICAL_COLUMNS


def test_open_layout_constants() -> None:
    assert (
        schema.OPEN_COLUMNS[0] == schema.OPEN_TIMESTAMP
        and schema.OPEN_DEVICE in schema.OPEN_COLUMNS
    )
    assert set(schema.OPEN_SERIES_TO_CANONICAL.values()) <= set(schema.CANONICAL_COLUMNS)
    assert set(schema.OPEN_SERIES_TO_CANONICAL) == {
        schema.OPEN_BG,
        schema.OPEN_CARBS,
        *schema.OPEN_GRIDDED,
    }
    assert "dist" not in schema.OPEN_SERIES_TO_CANONICAL
    assert schema.OPEN_ID_RE.match("P90")["num"] == "90" and not schema.OPEN_ID_RE.match("P6")
    assert schema.OPEN_ID_PREFIX != "p"  # Kaggle ids keep their own prefix


def test_synthetic_timestamps_flag_per_dataset_kind() -> None:
    assert schema.TIMESTAMPS_ARE_SYNTHETIC is True  # unchanged for BrisT1D (Kaggle)
    assert schema.TIMESTAMPS_ARE_SYNTHETIC_BY_KIND == {
        "bristol_raw": True,
        "simulator": True,
        "bristol_open": False,
    }
