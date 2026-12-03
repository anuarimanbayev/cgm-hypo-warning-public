"""Patient-wise AND time-wise splits (rule 1).

Two independent axes are stamped onto the canonical frame by :func:`assign_splits`:

``split`` (per patient)   train | val | test
    Every patient belongs to exactly one group. When ``val_patients`` or ``test_patients``
    is given in the config, assignment is fully explicit: the listed patients form those
    groups, an unlisted group is empty, and everyone else is train. Otherwise a shuffle
    seeded with ``seed`` draws ``max(1, round(frac * n_patients))`` patients for each
    non-zero fraction, test first, then val, each draw capped so that at least one
    patient always stays in train; the rest are train.

``period`` (per row)      fit | purge | holdout
    Within each patient's own timeline, the last ``time_holdout_frac`` of the elapsed
    time span is ``holdout``; the ``purge_gap_minutes`` immediately before the cut are
    ``purge``; everything earlier is ``fit``. The cut is by time, not by row count, and
    ignores segment boundaries. Once a patient's rows enter ``purge`` or ``holdout`` they
    never return to ``fit``: points are never shuffled along a timeline.

:func:`split_by_patient_and_time` turns those labels into the frames a trainer uses:

    fit          train patients, fit period
    val          val patients, every period (unseen by the model; calibration / thresholds)
    test_unseen  test patients, every period (unseen patients)
    test_later   train patients, holdout period (seen patients, strictly later time)

Train patients' purge rows belong to none of them. Specified by tests/test_splits.py.

Leave-one-patient-out (``cfg.lopo_test_patient`` set; ``cgm cv``) reuses the same two
columns, so every trainer-facing slice above works unchanged. :func:`lopo_folds` gives the
folds (sorted ids; fold k tests patient k). In a fold the test patient is ``test`` on its
whole timeline. With ``lopo_calibration = later_period`` the other patients keep the time
rule: fit rows are ``train``, purge rows stay ``train``/``purge`` (in no frame) and their
holdout rows become ``val``, so in LOPO ``split`` is per row, not per patient. With
``rotated`` the next id in sorted order (wrapping) is ``val`` on its whole timeline and the
rest are ``train`` as in the fixed split. :func:`assert_lopo_fold` is the runtime guard.
Specified by tests/test_lopo.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cgm.config import SplitConfig
from cgm.data import schema

TRAIN, VAL, TEST = "train", "val", "test"
FIT, PURGE, HOLDOUT = "fit", "purge", "holdout"
SPLIT_GROUPS = (TRAIN, VAL, TEST)
PERIODS = (FIT, PURGE, HOLDOUT)


@dataclass(frozen=True)
class Splits:
    fit: pd.DataFrame
    val: pd.DataFrame
    test_unseen: pd.DataFrame
    test_later: pd.DataFrame
    labelled: pd.DataFrame  # the full frame with ``split`` and ``period`` columns


def _group_size(frac: float, n: int) -> int:
    return max(1, round(frac * n)) if frac > 0 else 0


def assign_patients(patients: list[str], cfg: SplitConfig, seed: int) -> dict[str, str]:
    """Map each patient id to train / val / test. See the module docstring."""
    known = sorted(set(patients))
    groups: dict[str, str] = dict.fromkeys(known, TRAIN)

    if cfg.val_patients is not None or cfg.test_patients is not None:
        for name, listed in ((VAL, cfg.val_patients), (TEST, cfg.test_patients)):
            for patient in listed or []:
                if patient not in groups:
                    raise ValueError(f"unknown patient in {name}_patients: {patient!r}")
                groups[patient] = name
    else:
        n = len(known)
        order = list(np.random.default_rng(seed).permutation(known))
        # test first, then val; each draw is capped so at least one patient stays in train
        n_test = min(_group_size(cfg.test_patient_frac, n), n - 1)
        n_val = min(_group_size(cfg.val_patient_frac, n), n - 1 - n_test)
        for patient in order[:n_test]:
            groups[patient] = TEST
        for patient in order[n_test : n_test + n_val]:
            groups[patient] = VAL

    if TRAIN not in groups.values():
        raise ValueError("no patients left for train")
    return groups


def assign_splits(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> pd.DataFrame:
    """Return ``df`` with ``split`` and ``period`` columns added; rows and order unchanged."""
    if cfg.lopo_test_patient is not None:
        return assign_lopo_fold(df, cfg.lopo_test_patient, cfg)
    patients = df[schema.PATIENT_ID].unique().tolist()
    groups = assign_patients(patients, cfg, seed)

    by_patient = df.groupby(schema.PATIENT_ID)[schema.TIMESTAMP]
    first = by_patient.transform("min")
    last = by_patient.transform("max")
    cut = first + (last - first) * (1 - cfg.time_holdout_frac)
    purge_start = cut - pd.Timedelta(minutes=cfg.purge_gap_minutes)
    ts = df[schema.TIMESTAMP]
    period = np.where(ts >= cut, HOLDOUT, np.where(ts >= purge_start, PURGE, FIT))

    out = df.copy()
    out[schema.SPLIT] = df[schema.PATIENT_ID].map(groups)
    out[schema.PERIOD] = period
    return out


def split_by_patient_and_time(df: pd.DataFrame, cfg: SplitConfig, seed: int) -> Splits:
    """:func:`assign_splits` then slice into the four trainer-facing frames."""
    labelled = assign_splits(df, cfg, seed)
    split, period = labelled[schema.SPLIT], labelled[schema.PERIOD]
    return Splits(
        fit=labelled[(split == TRAIN) & (period == FIT)],
        val=labelled[split == VAL],
        test_unseen=labelled[split == TEST],
        test_later=labelled[(split == TRAIN) & (period == HOLDOUT)],
        labelled=labelled,
    )


def assert_no_patient_overlap(*frames: pd.DataFrame) -> None:
    """Raise ``ValueError`` if any patient id appears in more than one of ``frames``."""
    seen: dict[str, int] = {}
    for i, frame in enumerate(frames):
        for patient in frame[schema.PATIENT_ID].unique():
            if patient in seen:
                raise ValueError(f"patient {patient!r} appears in frames {seen[patient]} and {i}")
            seen[patient] = i


def assert_time_ordered(
    fit: pd.DataFrame, held_out: pd.DataFrame, purge_gap_minutes: int = 0
) -> None:
    """Raise ``ValueError`` if, for any patient present in both frames, the earliest held-out
    timestamp is not at least ``purge_gap_minutes`` after the latest fitted timestamp."""
    fit_end = fit.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].max()
    held_start = held_out.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].min()
    gap = pd.Timedelta(minutes=purge_gap_minutes)
    for patient in fit_end.index.intersection(held_start.index):
        if held_start[patient] - fit_end[patient] < gap:
            raise ValueError(
                f"patient {patient!r}: held-out data starts at {held_start[patient]}, "
                f"less than {purge_gap_minutes} min after fitted data ends at {fit_end[patient]}"
            )


# ------------------------------------------------------------- leave-one-patient-out


def lopo_folds(patients: list[str]) -> list[str]:
    """Test patient of each fold, in fold order: sorted unique ids, no seed."""
    return sorted(set(patients))


def rotated_calibration_patient(patients: list[str], test_patient: str) -> str:
    """The id after ``test_patient`` in sorted order, wrapping to the first."""
    order = lopo_folds(patients)
    if test_patient not in order:
        raise ValueError(f"unknown lopo_test_patient: {test_patient!r}")
    if len(order) < 2:
        raise ValueError("a rotated calibration patient needs at least two patients")
    return order[(order.index(test_patient) + 1) % len(order)]


def _time_periods(df: pd.DataFrame, cfg: SplitConfig) -> np.ndarray:
    """fit | purge | holdout per row by each patient's own time span (module docstring)."""
    by_patient = df.groupby(schema.PATIENT_ID)[schema.TIMESTAMP]
    first = by_patient.transform("min")
    last = by_patient.transform("max")
    cut = first + (last - first) * (1 - cfg.time_holdout_frac)
    purge_start = cut - pd.Timedelta(minutes=cfg.purge_gap_minutes)
    ts = df[schema.TIMESTAMP]
    return np.where(ts >= cut, HOLDOUT, np.where(ts >= purge_start, PURGE, FIT))


def assign_lopo_fold(df: pd.DataFrame, test_patient: str, cfg: SplitConfig) -> pd.DataFrame:
    """``df`` with ``split`` and ``period`` for one LOPO fold; rows and order unchanged."""
    patient = df[schema.PATIENT_ID]
    known = patient.unique().tolist()
    if test_patient not in known:
        raise ValueError(f"unknown lopo_test_patient: {test_patient!r}")
    if len(known) < 2:
        raise ValueError("a LOPO fold needs at least one training patient")
    period = _time_periods(df, cfg)
    is_test = (patient == test_patient).to_numpy()
    if cfg.lopo_calibration == "rotated":
        calib = (patient == rotated_calibration_patient(known, test_patient)).to_numpy()
    else:
        calib = period == HOLDOUT
    out = df.copy()
    out[schema.SPLIT] = np.where(is_test, TEST, np.where(calib, VAL, TRAIN))
    out[schema.PERIOD] = period
    return out


def assert_lopo_fold(splits: Splits, cfg: SplitConfig) -> None:
    """Raise ``ValueError`` unless the fold's frames keep the test patient out of fit and
    val, keep a rotated calibration patient out of fit, and put every patient's val rows
    at least the purge gap after its fit rows."""
    if cfg.lopo_test_patient is None:
        raise ValueError("not a LOPO fold: split.lopo_test_patient is null")
    tested = set(splits.test_unseen[schema.PATIENT_ID].unique())
    if tested != {cfg.lopo_test_patient}:
        raise ValueError(
            f"fold for {cfg.lopo_test_patient!r} tests {sorted(tested)}; expected only it"
        )
    assert_no_patient_overlap(splits.test_unseen, splits.fit)
    assert_no_patient_overlap(splits.test_unseen, splits.val)
    if cfg.lopo_calibration == "rotated":
        assert_no_patient_overlap(splits.val, splits.fit)
    assert_time_ordered(splits.fit, splits.val, cfg.purge_gap_minutes)
