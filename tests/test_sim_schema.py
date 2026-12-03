"""The simulator's contract with the pipeline (v2.0/t2dm-simulator, plan section 9).

The emitted frame must be indistinguishable in schema from the stitched BrisT1D frame, keep
latent truth out, follow the loader's segment rule exactly, be seeded per patient, and be
causal: an input changed at T changes nothing emitted before T. Written before the
implementation (tests first, like the Clarke scorer).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cgm.config import SIM_CLIP_MMOL, SimConfig, SimKnobs, load_config
from cgm.data import schema
from cgm.data.load import gap_break_slots
from cgm.sim import (
    METADATA_NAME,
    PARQUET_NAME,
    build_patient,
    patient_ids,
    regimen_cycle,
    run_patient,
    simulate_cohort,
    write_cohort,
)
from cgm.sim.sensor import quantize_mgdl

REPO_ROOT = Path(__file__).resolve().parents[1]
EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
SLOT = pd.Timedelta(minutes=5)
MAX_GAP_MIN = 30
MAX_GAP_SLOTS = MAX_GAP_MIN // 5
KNOBS = SimKnobs(intake_shortfall_p=0.15, rescue_delay_median_min=20)
SEED = 11

# Step 0 (plan section 0): dtypes of data/processed/stitched.parquet as read back by pandas.
EXPECTED_DTYPES = {
    schema.PATIENT_ID: "str",
    schema.TIMESTAMP: "datetime64[us, UTC]",
    schema.DAY_INDEX: "int64",
    schema.SEGMENT_ID: "int64",
    schema.TIME_OF_DAY_MIN: "int64",
    schema.SAMPLING_MIN: "int64",
    schema.GLUCOSE: "float64",
    schema.INSULIN: "float64",
    schema.CARBS: "float64",
    schema.HEART_RATE: "float64",
    schema.STEPS: "float64",
    schema.CALORIES: "float64",
    schema.ACTIVITY: "str",
}


def sim_config(**sensor) -> SimConfig:
    sim = load_config(REPO_ROOT / "config.yaml").sim
    assert sim is not None, "config.yaml needs a sim: block"
    sim = sim.model_copy(update={"knobs": KNOBS})
    if sensor:
        sim = sim.model_copy(update={"sensor": sim.sensor.model_copy(update=sensor)})
    return sim


def no_random_gaps() -> SimConfig:
    return sim_config(dropout_rate_per_day=0.0, single_missing_p=0.0)


@pytest.fixture(scope="module")
def cohort():
    # four patients: s03 (k = 2) is the 15-min sensor; five days
    return simulate_cohort(sim_config(), n_patients=4, days=5, seed=SEED)


@pytest.fixture(scope="module")
def frame(cohort) -> pd.DataFrame:
    return cohort.frame


def reference_breaks(missing: np.ndarray, max_gap_slots: int) -> list[int]:
    """The loader's rule, restated independently: a run of missing slots longer than
    ``max_gap_slots`` starts a new segment at the next slot with a reading."""
    out, run = [], 0
    for slot, miss in enumerate(missing):
        if miss:
            run += 1
        else:
            if run > max_gap_slots:
                out.append(slot)
            run = 0
    return out


def reading_slots(part: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(part[schema.GLUCOSE].notna().to_numpy())


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------ columns / dtypes


def test_columns_are_exactly_the_canonical_columns(frame) -> None:
    assert list(frame.columns) == schema.CANONICAL_COLUMNS


def test_dtypes_match_brist1d_after_a_parquet_round_trip(cohort, tmp_path) -> None:
    back = pd.read_parquet(write_cohort(cohort, tmp_path))
    assert {c: str(t) for c, t in back.dtypes.items()} == EXPECTED_DTYPES


@pytest.mark.skipif(
    not (REPO_ROOT / "data/processed/stitched.parquet").exists(), reason="no local BrisT1D"
)
def test_dtypes_equal_the_local_brist1d_frame(cohort, tmp_path) -> None:
    real = pd.read_parquet(REPO_ROOT / "data/processed/stitched.parquet").head(1)
    back = pd.read_parquet(write_cohort(cohort, tmp_path))
    assert dict(back.dtypes) == dict(real.dtypes)


def test_no_latent_or_regimen_column(cohort) -> None:
    assert set(cohort.frame.columns) == set(schema.CANONICAL_COLUMNS)
    regimens = {p["regimen"] for p in cohort.metadata["patients"]}
    for col in cohort.frame.columns:
        if cohort.frame[col].dtype == object or str(cohort.frame[col].dtype) == "str":
            values = set(cohort.frame[col].dropna().astype(str).unique())
            assert not values & (regimens | {"metformin", "sulfonylurea", "glargine"})


# ------------------------------------------------------------------------- timeline / ids


def test_timestamps_are_tz_aware_utc_on_the_synthetic_epoch(frame) -> None:
    ts = frame[schema.TIMESTAMP]
    assert str(ts.dt.tz) == "UTC"
    assert (frame.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].min() == EPOCH).all()


def test_sorted_unique_and_contiguous_five_minute_grid(frame) -> None:
    assert not frame.duplicated([schema.PATIENT_ID, schema.TIMESTAMP]).any()
    order = frame.sort_values([schema.PATIENT_ID, schema.TIMESTAMP], kind="stable")
    assert order.index.equals(frame.index)
    for _, part in frame.groupby(schema.PATIENT_ID):
        assert (part[schema.TIMESTAMP].diff().dropna() == SLOT).all()
        assert len(part) == 5 * 288


def test_time_of_day_and_day_index_follow_the_timestamp(frame) -> None:
    minutes = ((frame[schema.TIMESTAMP] - EPOCH) // pd.Timedelta(minutes=1)).to_numpy()
    assert (frame[schema.TIME_OF_DAY_MIN].to_numpy() == minutes % 1440).all()
    assert (frame[schema.DAY_INDEX].to_numpy() == minutes // 1440).all()


def test_patient_ids_are_disjoint_from_brist1d() -> None:
    ids = patient_ids(9)
    assert ids == [f"s{i:02d}" for i in range(1, 10)]
    assert not set(ids) & set(schema.TRAIN_PATIENTS)
    assert all(re.fullmatch(r"s\d{2}", i) for i in patient_ids(99))
    with pytest.raises(ValueError):
        patient_ids(100)
    with pytest.raises(ValueError):
        patient_ids(0)


def test_frame_ids_are_the_first_n(frame) -> None:
    assert sorted(frame[schema.PATIENT_ID].unique()) == patient_ids(4)


# ------------------------------------------------------------------- sampling / segments


def test_sampling_min_is_constant_and_matches_where_readings_land(frame) -> None:
    for pid, part in frame.groupby(schema.PATIENT_ID):
        rates = part[schema.SAMPLING_MIN].unique()
        assert len(rates) == 1
        slots = reading_slots(part)
        gaps, counts = np.unique(np.diff(slots), return_counts=True)
        assert int(gaps[np.argmax(counts)]) * 5 == rates[0]  # the loader's mode rule
        assert rates[0] == (15 if pid == "s03" else 5)
    coarse = reading_slots(frame[frame[schema.PATIENT_ID] == "s03"])
    assert len(np.unique(coarse % 3)) == 1  # a 15-min sensor reads on one phase only


def test_segment_id_follows_the_loader_rule(frame) -> None:
    for _, part in frame.groupby(schema.PATIENT_ID):
        missing = part[schema.GLUCOSE].isna().to_numpy()
        slots = np.arange(len(part))
        expected = np.searchsorted(reference_breaks(missing, MAX_GAP_SLOTS), slots, "right")
        shared = np.searchsorted(gap_break_slots(slots, missing, MAX_GAP_SLOTS), slots, "right")
        assert (part[schema.SEGMENT_ID].to_numpy() == expected).all()
        assert (part[schema.SEGMENT_ID].to_numpy() == shared).all()


def _segments_around(sim, pid: str, dropouts: list[tuple[int, int]]) -> pd.DataFrame:
    result = simulate_cohort(sim, n_patients=3, days=3, seed=SEED, forced_dropouts={pid: dropouts})
    return result.frame[result.frame[schema.PATIENT_ID] == pid].reset_index(drop=True)


def test_five_min_dropout_of_exactly_max_gap_keeps_the_segment() -> None:
    part = _segments_around(no_random_gaps(), "s01", [(300, MAX_GAP_SLOTS)])
    g, seg = part[schema.GLUCOSE], part[schema.SEGMENT_ID]
    assert g.iloc[300 : 300 + MAX_GAP_SLOTS].isna().all()
    assert g.iloc[288:300].notna().all() and g.iloc[306:318].notna().all()  # precondition
    assert seg.iloc[299] == seg.iloc[306]


def test_five_min_dropout_one_slot_longer_starts_a_segment_at_the_next_reading() -> None:
    part = _segments_around(no_random_gaps(), "s01", [(300, MAX_GAP_SLOTS + 1)])
    g, seg = part[schema.GLUCOSE], part[schema.SEGMENT_ID]
    assert g.iloc[288:300].notna().all() and g.iloc[307:319].notna().all()  # precondition
    assert seg.iloc[306] == seg.iloc[299]  # the missing slots stay in the old segment
    assert seg.iloc[307] == seg.iloc[299] + 1


def test_fifteen_min_sensor_breaks_only_after_two_missing_readings() -> None:
    sim = no_random_gaps()
    base = _segments_around(sim, "s03", [])
    r = int(reading_slots(base)[100])  # a reading well inside day 1
    assert base[schema.GLUCOSE].iloc[r - 12 : r + 13].notna().sum() == 9  # precondition
    one = _segments_around(sim, "s03", [(r, 1)])  # run = 2 + 1 + 2 = 5 slots: no break
    assert one[schema.GLUCOSE].iloc[r : r + 1].isna().all()
    assert one[schema.SEGMENT_ID].iloc[r - 3] == one[schema.SEGMENT_ID].iloc[r + 3]
    two = _segments_around(sim, "s03", [(r, 4)])  # loses r and r + 3: run = 8 > 6
    assert two[schema.SEGMENT_ID].iloc[r + 6] == two[schema.SEGMENT_ID].iloc[r - 3] + 1
    assert two[schema.SEGMENT_ID].iloc[r + 5] == two[schema.SEGMENT_ID].iloc[r - 3]


@settings(max_examples=200, deadline=None)
@given(
    st.lists(st.booleans(), min_size=1, max_size=120),
    st.integers(min_value=1, max_value=8),
)
def test_gap_break_slots_property(missing: list[bool], max_gap: int) -> None:
    miss = np.array(missing, dtype=bool)
    slots = np.arange(len(miss))
    assert list(gap_break_slots(slots, miss, max_gap)) == reference_breaks(miss, max_gap)


# --------------------------------------------------------------------- glucose / entries


def test_quantizer_lands_on_the_brist1d_lattice_and_clips() -> None:
    lo, hi = SIM_CLIP_MMOL
    assert (lo, hi) == (2.2, 22.2)
    x = np.array([100.0, 101.7, 10.0, 39.0, 400.5, 900.0, 5.649 * schema.MMOL_TO_MGDL])
    expected = schema.mmol_to_mgdl(
        np.array([5.5, 5.6, 2.2, 2.2, 22.2, 22.2, 5.6])  # parsed-decimal doubles
    )
    np.testing.assert_array_equal(quantize_mgdl(x), expected)


def test_glucose_is_on_the_lattice_and_inside_the_one_sensor_range(frame) -> None:
    g = frame[schema.GLUCOSE].dropna().to_numpy()
    tenths = np.rint(g / schema.MMOL_TO_MGDL * 10)
    np.testing.assert_array_equal(g, schema.mmol_to_mgdl(tenths / 10))
    assert tenths.min() >= 22 and tenths.max() <= 222


def test_insulin_and_carb_conventions_match_brist1d(cohort) -> None:
    f = cohort.frame
    ins, carbs = f[schema.INSULIN], f[schema.CARBS]
    assert ins.notna().all() and (ins >= 0).all()  # 0.0 = no entry
    assert (carbs.isna() | (carbs > 0)).all()  # NaN = no entry, never 0
    assert carbs.notna().any() and (ins > 0).any()
    for p in cohort.metadata["patients"]:
        own = f[f[schema.PATIENT_ID] == p["patient_id"]]
        if p["regimen"] in ("met", "met_su"):
            assert (own[schema.INSULIN] == 0).all()


def test_wearable_columns_are_empty(frame) -> None:
    for col in (schema.HEART_RATE, schema.STEPS, schema.CALORIES, schema.ACTIVITY):
        assert frame[col].isna().all()


def test_logged_insulin_entries_in_metadata_match_the_frame(cohort) -> None:
    f = cohort.frame
    for p in cohort.metadata["patients"]:
        own = f[f[schema.PATIENT_ID] == p["patient_id"]].reset_index(drop=True)
        logged = [e for e in p["insulin_entries"] if e["logged"]]
        for e in p["insulin_entries"]:
            assert e["kind"] in ("basal", "prandial")
            assert e["drug"] and e["units"] > 0
        by_slot: dict[int, float] = {}
        for e in logged:
            by_slot[e["slot"]] = by_slot.get(e["slot"], 0.0) + e["units"]
        nonzero = own.index[own[schema.INSULIN] > 0].tolist()
        assert sorted(by_slot) == nonzero
        for slot, units in by_slot.items():
            assert own[schema.INSULIN].iloc[slot] == pytest.approx(units)


def test_frame_carbs_equal_the_logged_carbs_in_truth_and_unlogged_meals_are_nan(cohort) -> None:
    """The carb twin of the insulin-entry test: the frame shows exactly what was logged."""
    f = cohort.frame
    unlogged_seen = 0
    for pid, truth in cohort.truth.items():
        own = f[f[schema.PATIENT_ID] == pid].reset_index(drop=True)
        at_slots = truth.iloc[::5].reset_index(drop=True)  # minute 5 * slot
        assert len(at_slots) == len(own)
        np.testing.assert_array_equal(
            own[schema.CARBS].to_numpy(), at_slots["carbs_logged_g"].to_numpy()
        )  # NaN == NaN here, slot for slot
        unlogged = (
            (at_slots["meal_g"] > 0)
            & ~at_slots["meal_logged"].astype(bool)
            & (at_slots["rescue_logged_g"] == 0)
        ).to_numpy()
        assert np.isnan(own[schema.CARBS].to_numpy()[unlogged]).all()
        unlogged_seen += int(unlogged.sum())
    assert unlogged_seen > 0  # meal_unlogged_p > 0: the case is exercised, not vacuous


# ------------------------------------------------------------------------------ metadata


def test_metadata_states_preset_knobs_seed_and_regimen_counts(cohort) -> None:
    m = cohort.metadata
    assert m["preset"] == "realistic"
    assert m["seed"] == SEED
    assert m["knobs"] == KNOBS.model_dump()
    regimens = [p["regimen"] for p in m["patients"]]
    assert m["regimen_counts"] == {r: regimens.count(r) for r in sorted(set(regimens))}
    for p in m["patients"]:
        assert {"patient_id", "regimen", "drugs", "sampling_min", "params"} <= set(p)
        assert p["guard_hits"] == 0


def test_regimen_cycle_gives_the_stated_counts() -> None:
    sim = sim_config()
    cycle = regimen_cycle(sim.presets["realistic"].regimen_mix)
    assert len(cycle) == 10
    counts = {r: cycle.count(r) for r in set(cycle)}
    assert counts == {"met": 3, "met_su": 2, "basal": 3, "basal_bolus": 2}
    first9 = {r: cycle[:9].count(r) for r in set(cycle[:9])}
    assert first9 == {"met": 3, "met_su": 2, "basal": 2, "basal_bolus": 2}
    assert "met" not in regimen_cycle(sim.presets["enriched"].regimen_mix)


def test_written_cohort_holds_only_the_parquet_and_the_metadata(cohort, tmp_path) -> None:
    write_cohort(cohort, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([PARQUET_NAME, METADATA_NAME])
    meta = json.loads((tmp_path / METADATA_NAME).read_text())
    assert meta["preset"] == "realistic"
    assert set(cohort.truth) == set(patient_ids(4))  # truth exists, in memory only
    text = (tmp_path / METADATA_NAME).read_text()
    assert '"G"' not in text and "plasma" not in text


def test_no_pipeline_module_imports_the_simulator() -> None:
    pkg = REPO_ROOT / "src/cgm"
    for sub in ("features", "labels.py", "data", "models", "eval", "pipeline.py", "cv.py"):
        for path in [pkg / sub] if sub.endswith(".py") else (pkg / sub).rglob("*.py"):
            text = path.read_text()
            assert "cgm.sim" not in text and "from cgm import sim" not in text, path


# ------------------------------------------------------------------------------- seeding


def test_same_seed_gives_identical_frame_and_bytes(cohort, tmp_path) -> None:
    again = simulate_cohort(sim_config(), n_patients=4, days=5, seed=SEED)
    pd.testing.assert_frame_equal(cohort.frame, again.frame)
    a = write_cohort(cohort, tmp_path / "a")
    b = write_cohort(again, tmp_path / "b")
    assert file_sha(a) == file_sha(b)
    assert file_sha(a.parent / METADATA_NAME) == file_sha(b.parent / METADATA_NAME)


def test_another_seed_differs(frame) -> None:
    other = simulate_cohort(sim_config(), n_patients=4, days=5, seed=SEED + 1).frame
    assert not frame[schema.GLUCOSE].equals(other[schema.GLUCOSE])


def test_patient_k_does_not_depend_on_n_patients() -> None:
    small = simulate_cohort(sim_config(), n_patients=2, days=3, seed=SEED)
    large = simulate_cohort(sim_config(), n_patients=4, days=3, seed=SEED)
    a = small.frame[small.frame[schema.PATIENT_ID] == "s02"].reset_index(drop=True)
    b = large.frame[large.frame[schema.PATIENT_ID] == "s02"].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert small.metadata["patients"][1] == large.metadata["patients"][1]


def test_a_longer_horizon_never_changes_earlier_days() -> None:
    # behaviour, sensor and dropouts are drawn day by day: days 0-2 of a 5-day run equal a
    # 3-day run (minus the segment ids, which only depend on the past either way)
    short = simulate_cohort(sim_config(), n_patients=3, days=3, seed=SEED).frame
    long = simulate_cohort(sim_config(), n_patients=3, days=5, seed=SEED).frame
    long = long[long[schema.DAY_INDEX] < 3].reset_index(drop=True)
    pd.testing.assert_frame_equal(short.reset_index(drop=True), long)


# ----------------------------------------------------------------------------- causality


def _run(setup, sim):
    return run_patient(setup, sim, KNOBS, max_gap_minutes=MAX_GAP_MIN)


def _assert_causal(base, changed, base_truth, changed_truth, t_slot: int) -> None:
    pd.testing.assert_frame_equal(base.iloc[:t_slot], changed.iloc[:t_slot])
    pd.testing.assert_frame_equal(base_truth.iloc[: 5 * t_slot], changed_truth.iloc[: 5 * t_slot])
    after = slice(t_slot, t_slot + 48)  # the next 4 h must differ: the test is not vacuous
    assert not base[schema.GLUCOSE].iloc[after].equals(changed[schema.GLUCOSE].iloc[after])


@pytest.mark.parametrize("t_slot", [150, 433, 700])
@pytest.mark.parametrize("change", ["add_meal", "add_dose"])
def test_an_input_at_t_changes_nothing_emitted_before_t(t_slot: int, change: str) -> None:
    sim = sim_config()
    setup = build_patient(sim, 3, KNOBS, days=3, seed=SEED, regimen="basal_bolus")
    base, base_truth = _run(setup, sim)
    inputs = setup.inputs.copy()
    if change == "add_meal":
        inputs.carbs_eaten_g[t_slot] += 80.0
        inputs.carbs_logged_g[t_slot] = 80.0
    else:
        inputs.rapid_units[t_slot] += 6.0
        inputs.insulin_logged_u[t_slot] += 6.0
    changed, changed_truth = _run(dataclasses.replace(setup, inputs=inputs), sim)
    _assert_causal(base, changed, base_truth, changed_truth, t_slot)


def test_deleting_a_planned_meal_changes_nothing_before_it() -> None:
    sim = sim_config()
    setup = build_patient(sim, 3, KNOBS, days=3, seed=SEED, regimen="basal_bolus")
    meals = np.flatnonzero(setup.inputs.carbs_eaten_g > 0)
    t_slot = int(meals[meals > 288][0])  # first meal on day 1
    base, base_truth = _run(setup, sim)
    inputs = setup.inputs.copy()
    inputs.carbs_eaten_g[t_slot] = 0.0
    inputs.carbs_logged_g[t_slot] = np.nan
    changed, changed_truth = _run(dataclasses.replace(setup, inputs=inputs), sim)
    _assert_causal(base, changed, base_truth, changed_truth, t_slot)


# ---------------------------------------------------------------------------------- CLI


def test_cli_simulate_writes_the_parquet_and_metadata(tmp_path) -> None:
    from cgm.cli import main

    out = tmp_path / "sim"
    rc = main(
        [
            "simulate",
            "--config",
            str(REPO_ROOT / "config.yaml"),
            "--out",
            str(out),
            "--override",
            "sim.n_patients=2",
            "--override",
            "sim.days=2",
            "--override",
            f"sim.seed={SEED}",
            "--override",
            "sim.knobs.intake_shortfall_p=0.15",
            "--override",
            "sim.knobs.rescue_delay_median_min=20",
        ]
    )
    assert rc == 0
    direct = simulate_cohort(sim_config(), n_patients=2, days=2, seed=SEED)
    assert file_sha(out / PARQUET_NAME) == file_sha(write_cohort(direct, tmp_path / "direct"))
    assert json.loads((out / METADATA_NAME).read_text())["preset"] == "realistic"


# ------------------------------------------------------------------------------- config


def test_sim_config_rules() -> None:
    sim = sim_config()
    assert sim.n_patients == 9 and sim.days == 90 and sim.preset == "realistic"
    assert set(sim.presets) == {"realistic", "enriched"}
    assert sim.calibration.k1_bounds == (0.0, 0.6)
    assert sim.calibration.k2_bounds_min == (5.0, 120.0)
    raw = sim.model_dump()
    with pytest.raises(ValueError):
        SimConfig.model_validate({**raw, "n_patients": 100})
    with pytest.raises(ValueError):
        SimConfig.model_validate({**raw, "preset": "nope"})
    bad = {**raw["presets"]["realistic"], "regimen_mix": {"met": 0.5, "basal": 0.4}}
    with pytest.raises(ValueError):
        SimConfig.model_validate({**raw, "presets": {**raw["presets"], "realistic": bad}})
