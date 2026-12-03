"""Spec for cgm.data.splits, written before the implementation (rule 1).

Frames are built directly in canonical form with exact 5-minute grids, so every count
below is derived by hand from the contract in the module docstring of cgm.data.splits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import SplitConfig
from cgm.data import schema
from cgm.data.splits import (
    FIT,
    HOLDOUT,
    PERIODS,
    PURGE,
    SPLIT_GROUPS,
    TEST,
    TRAIN,
    VAL,
    Splits,
    assert_no_patient_overlap,
    assert_time_ordered,
    assign_patients,
    assign_splits,
    split_by_patient_and_time,
)

SLOT = pd.Timedelta(minutes=5)
EPOCH = pd.Timestamp(schema.SYNTHETIC_EPOCH_UTC)
NINE = [f"p{i:02d}" for i in range(1, 10)]


def make_canonical(
    spans_h: dict[str, float],
    breaks: dict[str, list[int]] | None = None,
    start_min: int = 6 * 60,
) -> pd.DataFrame:
    """One patient per key, a contiguous 5-min grid ``spans_h`` hours long, all columns."""
    breaks = breaks or {}
    rng = np.random.default_rng(0)
    frames = []
    for patient, hours in spans_h.items():
        n = int(hours * 12)
        offsets = start_min + np.arange(n) * 5
        segment = np.zeros(n, dtype=int)
        for b in breaks.get(patient, []):
            segment[b:] += 1
        frames.append(
            pd.DataFrame(
                {
                    schema.PATIENT_ID: patient,
                    schema.TIMESTAMP: EPOCH + pd.to_timedelta(offsets, unit="min"),
                    schema.DAY_INDEX: offsets // 1440,
                    schema.SEGMENT_ID: segment,
                    schema.TIME_OF_DAY_MIN: offsets % 1440,
                    schema.SAMPLING_MIN: 5,
                    schema.GLUCOSE: rng.uniform(60, 250, n),
                    schema.INSULIN: np.nan,
                    schema.CARBS: np.nan,
                    schema.HEART_RATE: np.nan,
                    schema.STEPS: np.nan,
                    schema.CALORIES: np.nan,
                    schema.ACTIVITY: None,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[schema.CANONICAL_COLUMNS]


def cfg(**overrides) -> SplitConfig:
    base = dict(
        val_patient_frac=0.15,
        test_patient_frac=0.15,
        time_holdout_frac=0.25,
        purge_gap_minutes=420,
    )
    base.update(overrides)
    return SplitConfig(**base)


def periods_of(labelled: pd.DataFrame, patient: str) -> pd.Series:
    g = labelled[labelled[schema.PATIENT_ID] == patient].sort_values(schema.TIMESTAMP)
    return g[schema.PERIOD].reset_index(drop=True)


# ------------------------------------------------------------- patient assignment


def test_every_patient_lands_in_exactly_one_group_with_rounded_sizes() -> None:
    groups = assign_patients(NINE, cfg(), seed=0)
    assert set(groups) == set(NINE)
    assert set(groups.values()) <= set(SPLIT_GROUPS)
    counts = pd.Series(groups).value_counts()
    # round(0.15 * 9) = 1 for val and for test, 7 train
    assert counts[VAL] == 1 and counts[TEST] == 1 and counts[TRAIN] == 7


def test_group_sizes_round_and_never_drop_below_one_for_nonzero_fractions() -> None:
    twenty = [f"p{i:02d}" for i in range(1, 21)]
    counts = pd.Series(assign_patients(twenty, cfg(), seed=0)).value_counts()
    assert counts[VAL] == 3 and counts[TEST] == 3 and counts[TRAIN] == 14  # round(3.0)

    tiny = pd.Series(assign_patients(NINE, cfg(val_patient_frac=0.05), seed=0)).value_counts()
    assert tiny[VAL] == 1  # round(0.45) would be 0; the minimum for a non-zero fraction is 1

    none = pd.Series(assign_patients(NINE, cfg(test_patient_frac=0.0), seed=0)).value_counts()
    assert TEST not in none.index and none[VAL] == 1 and none[TRAIN] == 8


def test_assignment_is_deterministic_for_a_seed_and_varies_across_seeds() -> None:
    assert assign_patients(NINE, cfg(), seed=7) == assign_patients(NINE, cfg(), seed=7)
    distinct = {tuple(sorted(assign_patients(NINE, cfg(), seed=s).items())) for s in range(20)}
    assert len(distinct) > 1


def test_assignment_does_not_depend_on_input_order() -> None:
    forward = assign_patients(NINE, cfg(), seed=3)
    backward = assign_patients(list(reversed(NINE)), cfg(), seed=3)
    assert forward == backward


def test_explicit_patient_lists_override_the_fractions() -> None:
    groups = assign_patients(NINE, cfg(val_patients=["p03"], test_patients=["p07", "p08"]), 0)
    assert groups["p03"] == VAL
    assert groups["p07"] == TEST and groups["p08"] == TEST
    train = sorted(p for p, g in groups.items() if g == TRAIN)
    assert train == ["p01", "p02", "p04", "p05", "p06", "p09"]


def test_explicit_lists_must_name_known_patients() -> None:
    with pytest.raises(ValueError, match="unknown"):
        assign_patients(NINE, cfg(test_patients=["p42"]), 0)


def test_explicit_lists_must_be_disjoint() -> None:
    with pytest.raises(ValueError):
        cfg(val_patients=["p01"], test_patients=["p01"])


def test_explicit_lists_may_not_consume_every_patient() -> None:
    with pytest.raises(ValueError, match="train"):
        assign_patients(["p01", "p02"], cfg(val_patients=["p01"], test_patients=["p02"]), 0)


# ---------------------------------------------------------------- time periods


def test_period_cut_is_per_patient_by_elapsed_time() -> None:
    """A: 48 h (576 slots), B: 96 h (1152 slots), holdout 25 %, purge 420 min = 84 slots."""
    df = make_canonical({"A": 48, "B": 96})
    labelled = assign_splits(df, cfg(), seed=0)

    # A: span = 575 slots * 5 min; cut = 0.75 * 2875 = 2156.25 min -> first holdout slot 432
    a = periods_of(labelled, "A")
    assert (a[:348] == FIT).all()  # cut - 420 = 1736.25 min -> first purge slot 348
    assert (a[348:432] == PURGE).all()
    assert (a[432:] == HOLDOUT).all()
    assert len(a) == 576

    # B: cut = 0.75 * 5755 = 4316.25 min -> slot 864; purge from 3896.25 min -> slot 780
    b = periods_of(labelled, "B")
    assert (b[:780] == FIT).all()
    assert (b[780:864] == PURGE).all()
    assert (b[864:] == HOLDOUT).all()


def test_periods_follow_the_formula_for_any_span_and_fraction() -> None:
    df = make_canonical({"A": 30, "B": 70.5, "C": 12})
    c = cfg(time_holdout_frac=0.4, purge_gap_minutes=60)
    labelled = assign_splits(df, c, seed=0)
    for _, g in labelled.groupby(schema.PATIENT_ID):
        ts = g[schema.TIMESTAMP]
        first, last = ts.min(), ts.max()
        cut = first + (last - first) * (1 - c.time_holdout_frac)
        expected = np.where(
            ts >= cut, HOLDOUT, np.where(ts >= cut - pd.Timedelta(minutes=60), PURGE, FIT)
        )
        np.testing.assert_array_equal(g[schema.PERIOD].to_numpy(), expected)


def test_fit_ends_at_least_a_purge_gap_before_holdout_begins() -> None:
    df = make_canonical(
        {p: h for p, h in zip(NINE, [48, 72, 96, 50, 60, 33, 90, 40, 24], strict=True)}
    )
    c = cfg()
    labelled = assign_splits(df, c, seed=0)
    for _, g in labelled.groupby(schema.PATIENT_ID):
        fit_end = g.loc[g[schema.PERIOD] == FIT, schema.TIMESTAMP].max()
        hold_start = g.loc[g[schema.PERIOD] == HOLDOUT, schema.TIMESTAMP].min()
        assert hold_start - fit_end >= pd.Timedelta(minutes=c.purge_gap_minutes)


def test_periods_never_go_backwards_in_time() -> None:
    """Rule 1: no shuffling. Along each timeline the period code is non-decreasing."""
    df = make_canonical(
        {p: h for p, h in zip(NINE, [48, 72, 96, 50, 60, 33, 90, 40, 24], strict=True)}
    )
    labelled = assign_splits(df, cfg(), seed=0)
    code = {FIT: 0, PURGE: 1, HOLDOUT: 2}
    for patient in NINE:
        seq = periods_of(labelled, patient).map(code).to_numpy()
        assert (np.diff(seq) >= 0).all()
        assert seq[0] == 0 and seq[-1] == 2


def test_cut_ignores_segment_boundaries() -> None:
    plain = assign_splits(make_canonical({"A": 48}), cfg(), seed=0)
    broken = assign_splits(make_canonical({"A": 48}, breaks={"A": [100, 400, 500]}), cfg(), 0)
    pd.testing.assert_series_equal(periods_of(plain, "A"), periods_of(broken, "A"))
    assert broken[schema.SEGMENT_ID].max() == 3  # segments are passed through untouched


def test_a_patient_shorter_than_the_purge_gap_gets_no_fit_rows_but_no_error() -> None:
    labelled = assign_splits(make_canonical({"A": 2}), cfg(), seed=0)  # 2 h < 7 h purge
    p = periods_of(labelled, "A")
    assert (p == FIT).sum() == 0
    assert (p == HOLDOUT).sum() > 0 and (p == PURGE).sum() > 0
    assert set(p.unique()) <= set(PERIODS)


# ------------------------------------------------------------ labelled frame


def test_assign_splits_preserves_rows_order_and_columns() -> None:
    df = make_canonical({"B": 30, "A": 20})  # deliberately not sorted by patient
    labelled = assign_splits(df, cfg(val_patients=["A"]), seed=0)
    assert len(labelled) == len(df)
    assert list(labelled.columns) == schema.CANONICAL_COLUMNS + [schema.SPLIT, schema.PERIOD]
    pd.testing.assert_frame_equal(labelled[schema.CANONICAL_COLUMNS], df)
    assert not labelled[schema.SPLIT].isna().any() and not labelled[schema.PERIOD].isna().any()


def test_split_label_is_constant_within_a_patient() -> None:
    labelled = assign_splits(make_canonical({p: 30 for p in NINE}), cfg(), seed=1)
    first = labelled.groupby(schema.PATIENT_ID)[schema.SPLIT].transform("first")
    assert (labelled[schema.SPLIT] == first).all()


# ------------------------------------------------------------- trainer frames


def _nine_split(seed: int = 0) -> tuple[pd.DataFrame, Splits, SplitConfig]:
    df = make_canonical(
        {p: h for p, h in zip(NINE, [48, 72, 96, 50, 60, 33, 90, 40, 24], strict=True)}
    )
    c = cfg(val_patients=["p06"], test_patients=["p09"])
    return df, split_by_patient_and_time(df, c, seed=seed), c


def test_trainer_frames_are_the_specified_slices() -> None:
    _, s, _ = _nine_split()
    lab = s.labelled
    assert set(s.fit[schema.SPLIT]) == {TRAIN} and set(s.fit[schema.PERIOD]) == {FIT}
    assert set(s.test_later[schema.SPLIT]) == {TRAIN} and set(s.test_later[schema.PERIOD]) == {
        HOLDOUT
    }
    assert set(s.val[schema.PATIENT_ID]) == {"p06"} and set(s.val[schema.PERIOD]) == set(PERIODS)
    assert set(s.test_unseen[schema.PATIENT_ID]) == {"p09"}
    assert len(s.val) == (lab[schema.PATIENT_ID] == "p06").sum()  # every row, every period
    assert len(s.test_unseen) == (lab[schema.PATIENT_ID] == "p09").sum()


def test_trainer_frames_are_disjoint_and_exclude_only_train_purge_rows() -> None:
    df, s, _ = _nine_split()
    key = [schema.PATIENT_ID, schema.TIMESTAMP]
    parts = [s.fit, s.val, s.test_unseen, s.test_later]
    union = pd.concat(parts)
    assert not union.duplicated(key).any()
    lab = s.labelled
    train_purge = ((lab[schema.SPLIT] == TRAIN) & (lab[schema.PERIOD] == PURGE)).sum()
    assert len(union) == len(df) - train_purge
    assert train_purge > 0


def test_no_patient_is_both_seen_and_unseen() -> None:
    _, s, _ = _nine_split()
    seen = set(s.fit[schema.PATIENT_ID]) | set(s.test_later[schema.PATIENT_ID])
    unseen = set(s.val[schema.PATIENT_ID]) | set(s.test_unseen[schema.PATIENT_ID])
    assert not (seen & unseen)
    assert seen | unseen == set(NINE)


def test_later_period_is_strictly_after_fit_for_every_train_patient() -> None:
    _, s, c = _nine_split()
    assert_time_ordered(s.fit, s.test_later, purge_gap_minutes=c.purge_gap_minutes)  # no raise
    for patient in set(s.test_later[schema.PATIENT_ID]):
        fit_end = s.fit.loc[s.fit[schema.PATIENT_ID] == patient, schema.TIMESTAMP].max()
        later = s.test_later.loc[s.test_later[schema.PATIENT_ID] == patient, schema.TIMESTAMP]
        assert (later > fit_end + pd.Timedelta(minutes=c.purge_gap_minutes) - SLOT).all()


def test_trainer_frames_are_deterministic_for_a_seed() -> None:
    df = make_canonical({p: 30 for p in NINE})
    a = split_by_patient_and_time(df, cfg(), seed=5)
    b = split_by_patient_and_time(df, cfg(), seed=5)
    pd.testing.assert_frame_equal(a.labelled, b.labelled)


# ------------------------------------------------------------------- guards


def test_assert_no_patient_overlap_raises_on_shared_patient() -> None:
    df = make_canonical({"A": 10, "B": 10, "C": 10})
    a = df[df[schema.PATIENT_ID].isin(["A", "B"])]
    b = df[df[schema.PATIENT_ID].isin(["B", "C"])]
    c = df[df[schema.PATIENT_ID] == "C"]
    with pytest.raises(ValueError, match="B"):
        assert_no_patient_overlap(a, b)
    assert_no_patient_overlap(a, c)  # disjoint: no raise
    assert_no_patient_overlap(a)  # a single frame trivially passes


def test_assert_time_ordered_raises_when_held_out_precedes_fit() -> None:
    df = make_canonical({"A": 10}).sort_values(schema.TIMESTAMP)
    early, late = df.iloc[:60], df.iloc[60:]
    assert_time_ordered(early, late)  # no raise
    with pytest.raises(ValueError, match="A"):
        assert_time_ordered(late, early)


def test_assert_time_ordered_enforces_the_purge_gap() -> None:
    df = make_canonical({"A": 10}).sort_values(schema.TIMESTAMP)
    early, late = df.iloc[:60], df.iloc[60:]  # adjacent slots: 5 min apart
    assert_time_ordered(early, late, purge_gap_minutes=5)
    with pytest.raises(ValueError):
        assert_time_ordered(early, late, purge_gap_minutes=10)


def test_assert_time_ordered_ignores_patients_present_in_only_one_frame() -> None:
    df = make_canonical({"A": 10, "B": 10}).sort_values(schema.TIMESTAMP)
    fit = df[df[schema.PATIENT_ID] == "A"]
    held = df[df[schema.PATIENT_ID] == "B"]  # same timestamps, different patient
    assert_time_ordered(fit, held)  # no raise
