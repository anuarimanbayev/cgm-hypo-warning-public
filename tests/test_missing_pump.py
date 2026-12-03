"""features.missing_pump (v2.1/brist1d-open, before step 5): how a slot without a pump value
enters the pump-derived features.

zero: today's behaviour, missing insulin / carbs count as 0 (BrisT1D Kaggle, the bridges).
missing: (BrisT1D-Open, whose pump series reports every 5-min slot, 0 included, so a NaN means
"no pump data", not "no dose".) insulin_on_board stays NaN until the pump has been observed
(insulin non-NaN) at every slot of a full insulin action window (insulin_action_hours) within
the same (patient, segment); carbs_on_board likewise over a full carb window
(carb_absorption_hours). pump_observed is 1 only when the whole insulin window is observed.
Spec change by the user after the bridge run (2026-11-30): the first version masked only the
current slot.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import FeatureConfig, load_config
from cgm.data import schema
from cgm.features.build import build_features, feature_columns
from tests.test_features_no_leakage import CFG, canonical

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
MISSING = CFG.model_copy(update={"missing_pump": "missing"})
POB = ["insulin_on_board", "carbs_on_board"]

# build_features output on _frame() before missing_pump existed (pinned from commit 4a312a4)
DIGEST = {
    5: "4cb529878756617217fa26b8f3c177f8d893c67a989a3686fe1947d59759e0cd",
    15: "90b893979d7ed3d8e9ef3800daa06bc953cc5cb18ba261f629bc29fa29c8f802",
}


def _frame() -> pd.DataFrame:
    return pd.concat(
        [canonical(300, breaks=[120]), canonical(500, seed=3, patient="B", breaks=[50, 400])],
        ignore_index=True,
    )


def _digest(df: pd.DataFrame) -> str:
    h = hashlib.sha256("|".join(df.columns).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def _pump_frame(n: int = 300) -> pd.DataFrame:
    """A pump reporting every slot (0 when no dose), absent on rows 100-159 and 240-249."""
    df = canonical(n, breaks=[200])
    ins = df[schema.INSULIN].fillna(0.0)
    ins[100:160] = np.nan
    ins[240:250] = np.nan
    df[schema.INSULIN] = ins
    return df


# ------------------------------------------------------------------------- zero mode


@pytest.mark.parametrize("sampling", [5, 15])
def test_zero_mode_is_byte_identical_to_before(sampling: int) -> None:
    assert FeatureConfig().missing_pump == "zero"
    assert _digest(build_features(_frame(), CFG, sampling)) == DIGEST[sampling]
    explicit = CFG.model_copy(update={"missing_pump": "zero"})
    assert _digest(build_features(_frame(), explicit, sampling)) == DIGEST[sampling]


def test_zero_mode_adds_no_indicator() -> None:
    out = build_features(_pump_frame(), CFG, 5)
    assert "pump_observed" not in out.columns and "pump_observed" not in feature_columns(out, CFG)
    assert out[POB].notna().all().all()


def test_zero_is_not_written_to_snapshots() -> None:
    """A zero-mode config dumps exactly as before the option existed (Kaggle snapshots stay
    byte-identical); missing mode is recorded and round-trips."""
    assert "missing_pump" not in FeatureConfig().model_dump()
    assert "missing_pump" not in load_config(CONFIG).model_dump()["features"]
    dumped = MISSING.model_dump()
    assert dumped["missing_pump"] == "missing"
    assert FeatureConfig.model_validate(dumped) == MISSING


# ---------------------------------------------------------------------- missing mode


def _full_window(df: pd.DataFrame, slots: int) -> np.ndarray:
    """Reference: row t is True iff rows t-slots+1 .. t exist, all in t's (patient, segment),
    and all have an insulin value. A naive loop, independent of the implementation."""
    pid = df[schema.PATIENT_ID].to_numpy()
    seg = df[schema.SEGMENT_ID].to_numpy()
    obs = df[schema.INSULIN].notna().to_numpy()
    out = np.zeros(len(df), dtype=bool)
    for t in range(slots - 1, len(df)):
        w = slice(t - slots + 1, t + 1)
        out[t] = bool((pid[w] == pid[t]).all() and (seg[w] == seg[t]).all() and obs[w].all())
    return out


@pytest.mark.parametrize("sampling", [5, 15])
def test_missing_mode_needs_a_full_observed_window(sampling: int) -> None:
    df = _pump_frame()
    zero = build_features(df, CFG, sampling)
    miss = build_features(df, MISSING, sampling)
    ins_ok = _full_window(df, round(CFG.insulin_action_hours * 60 / sampling))
    carb_ok = _full_window(df, round(CFG.carb_absorption_hours * 60 / sampling))
    np.testing.assert_array_equal(miss["insulin_on_board"].notna().to_numpy(), ins_ok)
    np.testing.assert_array_equal(miss["carbs_on_board"].notna().to_numpy(), carb_ok)
    np.testing.assert_array_equal(miss["pump_observed"].to_numpy(), ins_ok.astype(float))
    # where the window is observed, the values are the zero-mode ones
    pd.testing.assert_series_equal(
        miss.loc[ins_ok, "insulin_on_board"], zero.loc[ins_ok, "insulin_on_board"]
    )
    pd.testing.assert_series_equal(
        miss.loc[carb_ok, "carbs_on_board"], zero.loc[carb_ok, "carbs_on_board"]
    )
    assert "pump_observed" in feature_columns(miss, MISSING)


def test_missing_mode_windows_spelled_out() -> None:
    """5-min slots, 4 h insulin (48 slots), 2 h carbs (24); segment break at row 200; pump
    absent on rows 100-159 and 240-249. A segment start counts as unobserved history."""
    miss = build_features(_pump_frame(), MISSING, 5)
    rows = np.arange(len(miss))
    ins = ((rows >= 47) & (rows <= 99)) | (rows >= 297)
    carb = (
        ((rows >= 23) & (rows <= 99))
        | ((rows >= 183) & (rows <= 199))
        | ((rows >= 223) & (rows <= 239))
        | (rows >= 273)
    )
    np.testing.assert_array_equal(miss["insulin_on_board"].notna().to_numpy(), ins)
    np.testing.assert_array_equal(miss["carbs_on_board"].notna().to_numpy(), carb)
    np.testing.assert_array_equal(miss["pump_observed"].to_numpy(), ins.astype(float))


def test_missing_mode_changes_nothing_but_the_pump_features() -> None:
    df = _pump_frame()
    zero = build_features(df, CFG, 5)
    miss = build_features(df, MISSING, 5)
    rest = [c for c in zero.columns if c not in POB]
    pd.testing.assert_frame_equal(miss[rest], zero[rest])


# rows on both sides of every window edge of _pump_frame, plus a few inside the gaps
EDGE_ROWS = [
    *(0, 130, 245),
    *range(22, 24),  # first full carb window
    *range(46, 48),  # first full insulin window
    *range(99, 101),  # pump gap starts
    *range(159, 161),  # pump gap ends
    *range(182, 184),  # carb window full again
    *range(206, 208),  # insulin window would be full again (segment ends at 199)
    *range(296, 300, 3),  # insulin window full in the last segment; last row
]


@pytest.mark.parametrize("t", EDGE_ROWS)
def test_missing_mode_uses_no_future_pump_value(t: int) -> None:
    """Rule 2: perturbing insulin and carbs after row t (values and pump presence) changes no
    feature at or before t."""
    df = _pump_frame()
    base = build_features(df, MISSING, 5)
    rng = np.random.default_rng(t)
    pert = df.copy()
    later = np.arange(len(df)) > t
    k = int(later.sum())
    pert.loc[later, schema.INSULIN] = np.where(rng.random(k) < 0.5, np.nan, rng.uniform(0, 5, k))
    pert.loc[later, schema.CARBS] = np.where(rng.random(k) < 0.5, np.nan, rng.uniform(0, 80, k))
    out = build_features(pert, MISSING, 5)
    cols = feature_columns(base, MISSING)
    upto = base[schema.TIMESTAMP] <= df[schema.TIMESTAMP].iloc[t]
    pd.testing.assert_frame_equal(base.loc[upto, cols], out.loc[upto, cols])


# ------------------------------------------------------------------------ per dataset


def test_mode_per_dataset(tmp_path: Path) -> None:
    assert load_config(CONFIG).features.missing_pump == "zero"
    assert load_config(CONFIG, ["dataset=sim_t2dm"]).features.missing_pump == "zero"
    for name in ("bristol_open", "bristol_open_all"):
        assert load_config(CONFIG, [f"dataset={name}"]).features.missing_pump == "missing"
    # a bridge entry without the key (as the overlay writes it) stays on zero
    ov = tmp_path / "bridge.yaml"
    ov.write_text(
        "datasets:\n  bridge_x:\n    kind: bristol_open\n    id_prefix: b\n"
        "    battery: {gate: {fold: b90}}\n"
    )
    assert load_config(CONFIG, ["dataset=bridge_x"], [ov]).features.missing_pump == "zero"
