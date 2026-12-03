"""Leave-one-patient-out folds, their integrity rules and the LOPO rules, test-first.

Spec: docs/plans/v1.1-lopo-cv.md (cases numbered as there). Fold k tests patient k (sorted
ids) on its whole timeline. ``later_period`` (headline): the other patients keep the time
rule (last ``time_holdout_frac`` of their own span = holdout, ``purge_gap_minutes`` before
it = purge, earlier = fit); their holdout rows calibrate (``split = val``), purge rows stay
``train``/``purge`` and land in no frame. ``rotated`` (secondary arm): the next id in
sorted order, wrapping, calibrates on its whole timeline; the rest is the fixed-split
layout. Every fitted or chosen quantity (model, isotonic calibrator, early stopping, alarm
threshold, K = auto, positive class weight) sees fold-internal rows only.

Mutations that must fail here (run by hand before the implementation):
    calibration includes the test patient   cases 2 and 10
    purge skipped or purge rows reassigned  cases 3, 4, 5
    K = auto on the eight full timelines    case 9
    seed-dependent fold order               case 1
    rotation hits the test/a train patient  case 16
    guard removed from the runner           case 10 (call order); guard ignores purge: 17
    gbt early stopping on the test patient  case 10b

Every frame here is synthetic; no real data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from cgm import cv, forecast, pipeline
from cgm.config import (
    AblationRule,
    Config,
    DefaultKRule,
    FeatureConfig,
    LabelConfig,
    SplitConfig,
    ThresholdVerdict,
    load_config,
)
from cgm.data import schema
from cgm.data.splits import (
    FIT,
    HOLDOUT,
    PURGE,
    TEST,
    TRAIN,
    VAL,
    Splits,
    assert_lopo_fold,
    assert_time_ordered,
    assign_lopo_fold,
    assign_splits,
    lopo_folds,
    rotated_calibration_patient,
    split_by_patient_and_time,
)
from cgm.eval import lopo
from cgm.features.build import build_features, feature_columns
from cgm.labels import label_column, make_labels
from cgm.models import gbt
from cgm.models.calibration import Calibrator
from cgm.models.hgb import HGBModel
from tests.conftest import REPO_ROOT
from tests.test_forecast import FEATURES, TINY_PARAMS, series
from tests.test_forecast_weighting import dipping
from tests.test_splits import make_canonical

NINE = list(schema.TRAIN_PATIENTS)  # p01..p06, p10..p12
COARSE = set(schema.COARSE_PATIENTS)  # p01, p05, p06
POISON = 41.5  # a glucose value only the test patient carries


def lopo_cfg(test: str | None = "p05", arm: str = "later_period", purge: int = 60):
    return SplitConfig(
        time_holdout_frac=0.2,
        purge_gap_minutes=purge,
        lopo_test_patient=test,
        lopo_calibration=arm,
    )


def ten_hours(**extra_spans: float) -> pd.DataFrame:
    """Nine patients, 10 h on a 5-min grid: per training patient 84 fit, 12 purge and
    24 holdout rows under frac 0.2 and a 60-min purge (cut at 476 min, purge from 416)."""
    return make_canonical({p: 10.0 for p in NINE} | extra_spans)


def slices(labelled: pd.DataFrame) -> Splits:
    """The trainer-facing frames, sliced by the splits.py contract."""
    split, period = labelled[schema.SPLIT], labelled[schema.PERIOD]
    return Splits(
        fit=labelled[(split == TRAIN) & (period == FIT)],
        val=labelled[split == VAL],
        test_unseen=labelled[split == TEST],
        test_later=labelled[(split == TRAIN) & (period == HOLDOUT)],
        labelled=labelled,
    )


def keyed(df: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    return set(zip(df[schema.PATIENT_ID], df[schema.TIMESTAMP], strict=True))


def nine_dipping(days: int = 3, poison: str | None = None) -> pd.DataFrame:
    """Nine dipping series, three of them 15-min sensors; ``poison``'s readings = POISON."""
    n = days * 288
    frames = [
        dipping(n, i + 1, p, sampling_min=15 if p in COARSE else 5) for i, p in enumerate(NINE)
    ]
    df = pd.concat(frames, ignore_index=True)
    if poison is not None:
        hit = (df[schema.PATIENT_ID] == poison) & df[schema.GLUCOSE].notna()
        df.loc[hit, schema.GLUCOSE] = POISON
    return df


# ------------------------------------------------------- 1. folds and determinism


def test_nine_folds_sorted_each_patient_tested_once() -> None:
    folds = lopo_folds([*reversed(NINE), "p03"])
    assert folds == sorted(NINE)
    assert len(folds) == 9 and len(set(folds)) == 9


def test_fold_frames_do_not_depend_on_seed_or_input_order() -> None:
    df = ten_hours()
    cols = [schema.PATIENT_ID, schema.TIMESTAMP, schema.SPLIT, schema.PERIOD]
    ref = assign_lopo_fold(df, "p05", lopo_cfg())[cols]
    for seed in (0, 42):
        pd.testing.assert_frame_equal(assign_splits(df, lopo_cfg(), seed)[cols], ref)
    shuffled = assign_lopo_fold(df.sample(frac=1, random_state=1), "p05", lopo_cfg())[cols]
    pd.testing.assert_frame_equal(
        shuffled.sort_values(cols[:2]).reset_index(drop=True),
        ref.sort_values(cols[:2]).reset_index(drop=True),
    )


# ------------------------------------------- 2. no test-patient row in fit or calib


@pytest.mark.parametrize("test", NINE)
def test_test_patient_is_whole_and_only_in_test(test: str) -> None:
    df = ten_hours()
    s = split_by_patient_and_time(df, lopo_cfg(test), seed=0)
    mine = s.labelled[s.labelled[schema.PATIENT_ID] == test]
    assert (mine[schema.SPLIT] == TEST).all() and len(mine) == 120
    assert set(s.test_unseen[schema.PATIENT_ID]) == {test} and len(s.test_unseen) == 120
    assert test not in set(s.fit[schema.PATIENT_ID])
    assert test not in set(s.val[schema.PATIENT_ID])
    assert s.test_later.empty


# ----------------------------------------- 3-5. calibration = later period, purged


def test_calibration_is_the_other_eight_later_periods_by_hand() -> None:
    s = split_by_patient_and_time(ten_hours(), lopo_cfg("p05"), seed=0)
    others = sorted(set(NINE) - {"p05"})
    assert sorted(s.val[schema.PATIENT_ID].unique()) == others
    assert sorted(s.fit[schema.PATIENT_ID].unique()) == others
    assert (s.val.groupby(schema.PATIENT_ID).size() == 24).all()
    assert (s.fit.groupby(schema.PATIENT_ID).size() == 84).all()
    assert (s.val[schema.PERIOD] == HOLDOUT).all()


def test_calibration_starts_a_purge_gap_after_fit_per_patient() -> None:
    s = split_by_patient_and_time(ten_hours(), lopo_cfg("p05"), seed=0)
    assert_time_ordered(s.fit, s.val, purge_gap_minutes=60)
    gap = (
        s.val.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].min()
        - s.fit.groupby(schema.PATIENT_ID)[schema.TIMESTAMP].max()
    )
    assert (gap == pd.Timedelta(minutes=65)).all()  # last fit 415, first holdout 480


def test_purge_rows_are_dropped_not_reassigned() -> None:
    s = split_by_patient_and_time(ten_hours(), lopo_cfg("p05"), seed=0)
    lab = s.labelled
    purge = lab[(lab[schema.PERIOD] == PURGE) & (lab[schema.PATIENT_ID] != "p05")]
    assert len(purge) == 8 * 12
    assert (purge[schema.SPLIT] == TRAIN).all()
    assert not keyed(purge) & (keyed(s.fit) | keyed(s.val) | keyed(s.test_unseen))
    assert len(s.fit) + len(s.val) + len(s.test_unseen) + len(purge) == len(lab)


# ------------------------------------------------------ 6. short or empty later period


def test_patient_without_usable_later_rows_or_fit_rows_still_builds() -> None:
    df = ten_hours(p99=1.0)  # p99: 12 slots, cut at 44 min -> 9 purge, 3 holdout, no fit
    blank = assign_lopo_fold(df, "p05", lopo_cfg())
    gone = (blank[schema.PATIENT_ID] == "p02") & (blank[schema.PERIOD] == HOLDOUT)
    df.loc[gone.to_numpy(), schema.GLUCOSE] = np.nan  # p02: no reading after its cut

    s = split_by_patient_and_time(df, lopo_cfg("p05"), seed=0)
    assert_lopo_fold(s, lopo_cfg("p05"))
    manifest = cv.fold_manifest(s)
    assert manifest["p02"]["val"] == 0 and manifest["p02"]["fit"] == 84
    assert {k: manifest["p99"][k] for k in ("fit", "purge", "val", "test")} == {
        "fit": 0,
        "purge": 9,
        "val": 3,
        "test": 0,
    }
    assert manifest["p05"]["test"] == 120
    assert "p99" not in set(s.fit[schema.PATIENT_ID])


# ------------------------------------------------------------------ 7. config guards


def test_fold_takes_no_explicit_patient_lists() -> None:
    with pytest.raises(ValueError):
        SplitConfig(lopo_test_patient="p05", val_patients=["p06"])
    with pytest.raises(ValueError):
        SplitConfig(lopo_test_patient="p05", test_patients=["p11"])


def test_unknown_test_patient_is_rejected() -> None:
    with pytest.raises(ValueError, match="p42"):
        assign_lopo_fold(ten_hours(), "p42", lopo_cfg("p42"))
    with pytest.raises(ValueError, match="p42"):
        assign_splits(ten_hours(), lopo_cfg("p42"), seed=0)


def test_assign_splits_dispatches_to_the_fold_and_leaves_the_fixed_path_alone() -> None:
    df = ten_hours()
    pd.testing.assert_frame_equal(
        assign_splits(df, lopo_cfg("p05"), seed=0), assign_lopo_fold(df, "p05", lopo_cfg())
    )
    fixed = dict(val_patients=["p06"], test_patients=["p05", "p11"], purge_gap_minutes=60)
    pd.testing.assert_frame_equal(
        assign_splits(df, SplitConfig(**fixed), seed=0),
        assign_splits(df, SplitConfig(**fixed, lopo_calibration="rotated"), seed=0),
    )


# ------------------------------------------------------------- 8. fold config snapshot


@pytest.mark.parametrize(("arm", "folder"), [("later_period", "lopo"), ("rotated", "lopo_rotated")])
def test_fold_config_names_the_fold_and_round_trips(arm: str, folder: str) -> None:
    base = load_config(REPO_ROOT / "config.yaml", [f"split.lopo_calibration={arm}"])
    fc = cv.fold_config(base, "p05")
    assert fc.split.lopo_test_patient == "p05" and fc.split.lopo_calibration == arm
    assert fc.split.val_patients is None and fc.split.test_patients is None
    assert fc.run.name == f"{base.run.name}/{folder}/fold_p05"
    assert fc.run.run_dir == base.run.artifacts_dir / base.run.name / folder / "fold_p05"
    assert cv.lopo_root(base) == base.run.artifacts_dir / base.run.name / folder
    snapshot = yaml.safe_dump(json.loads(fc.model_dump_json()))
    assert Config.model_validate(yaml.safe_load(snapshot)) == fc
    assert base.split.val_patients == ["p06"]  # the base config is not modified


# ------------------------------------------------------- 9. K = auto is fold-internal


def _weighted_cfg(test: str = "p05", **split) -> Config:
    return Config.model_validate(
        {
            "run": {"name": "lopo_k"},
            "split": {
                "time_holdout_frac": 0.2,
                "purge_gap_minutes": 420,
                "lopo_test_patient": test,
                **split,
            },
            "features": FEATURES,
            "forecast": {
                "horizons_min": [30, 60],
                "models": ["persistence", "hgb_reg"],
                "params": TINY_PARAMS,
                "sample_weight": {"scheme": "step", "threshold_mgdl": 70},
                "weighted_models": {"hgb_reg_wauto": {"base": "hgb_reg", "low_weight": "auto"}},
            },
        }
    )


def _targets(df: pd.DataFrame, h: int) -> pd.Series:
    """Glucose at exactly t + h for the same patient (one segment per dipping series)."""
    obs = df[df[schema.GLUCOSE].notna()]
    pairs = zip(obs[schema.PATIENT_ID], obs[schema.TIMESTAMP], strict=True)
    lookup = dict(zip(pairs, obs[schema.GLUCOSE], strict=True))
    later = df[schema.TIMESTAMP] + pd.Timedelta(minutes=h)
    keys = zip(df[schema.PATIENT_ID], later, strict=True)
    return pd.Series([lookup.get(k, np.nan) for k in keys], index=df.index)


def test_k_auto_and_class_weight_come_from_the_folds_fit_rows_only() -> None:
    cfg = _weighted_cfg()
    df = nine_dipping(poison="p05")
    period = assign_lopo_fold(df, "p05", cfg.split)[schema.PERIOD].to_numpy()
    later = (df[schema.PATIENT_ID] != "p05").to_numpy() & (period == HOLDOUT)
    df.loc[later & df[schema.GLUCOSE].notna().to_numpy(), schema.GLUCOSE] = 50.0  # all low

    frame, _ = forecast.prepare(df, cfg)
    rows = forecast.forecast_rows(frame, cfg, 30)
    _, _, k = forecast.fit_weights(rows, cfg, "auto")

    y = _targets(df, 30)
    ok = df[schema.GLUCOSE].notna() & y.notna() & (df[schema.PATIENT_ID] != "p05")
    fit_y = y[ok & (period == FIT)]
    hand = (fit_y >= 70).sum() / (fit_y < 70).sum()
    assert k == pytest.approx(hand)
    wide = y[ok]  # the eight full timelines, poisoned later periods included
    assert k != pytest.approx((wide >= 70).sum() / (wide < 70).sum())
    assert POISON not in set(rows.fit[rows.target]) | set(rows.calib[rows.target])

    label = label_column(30)
    lab = make_labels(df, cfg.labels, 5)  # same row order as df, so ``period`` lines up
    fit = pipeline.usable(split_by_patient_and_time(lab, cfg.split, 0).fit, label)
    y_fit = fit[label].to_numpy(int)
    keep = (
        lab[schema.GLUCOSE].notna()
        & lab[label].notna()
        & (lab[schema.PATIENT_ID] != "p05")
        & (period == FIT)
    )
    yy = lab.loc[keep, label].to_numpy(int)
    assert pipeline.positive_weight(y_fit, cfg) == pytest.approx((yy == 0).sum() / yy.sum())


# ---------------------------------------------- 10. end to end, fold-internal only


def _e2e_cfg(tmp_path, arm: str = "later_period", models=None, weighted=None) -> Config:
    df = nine_dipping(poison="p05")
    processed = tmp_path / "processed"
    processed.mkdir()
    df.to_parquet(processed / "stitched.parquet", index=False)
    return Config.model_validate(
        {
            "run": {"name": "e2e", "artifacts_dir": str(tmp_path / "artifacts"), "seed": 0},
            "data": {"processed_dir": str(processed)},
            "split": {
                "time_holdout_frac": 0.2,
                "purge_gap_minutes": 420,
                "lopo_calibration": arm,
            },
            "labels": {"horizons_min": [30, 60]},
            "features": FEATURES,
            "model": {
                "name": "hgb",
                "horizon_min": 30,
                "params": {"hgb": {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5}},
            },
            "forecast": {
                "horizons_min": [30, 60],
                "models": models or ["persistence", "hgb_reg"],
                "params": TINY_PARAMS,
                "sample_weight": {"scheme": "step", "threshold_mgdl": 70},
                "weighted_models": (
                    {"hgb_reg_wauto": {"base": "hgb_reg", "low_weight": "auto"}}
                    if weighted is None
                    else weighted
                ),
                "decision": {"resamples": 200},
            },
            "eval": {"alarm": {"bootstrap": {"resamples": 200}}},
            "cv": {"bootstrap": {"resamples": 200}},
        }
    )


def _poisoned(X: pd.DataFrame | None) -> bool:
    if X is None:
        return False
    cols = [c for c in X.columns if c.startswith("glucose") and "diff" not in c]
    return bool((X[cols] == POISON).any().any())


def test_one_fold_end_to_end_sees_only_fold_internal_rows(tmp_path, monkeypatch) -> None:
    cfg = _e2e_cfg(tmp_path)
    seen: dict[str, list] = {k: [] for k in ("order", "X", "calib_n", "thr", "y_k", "rows")}

    def spy(name, fn, record):
        def wrapped(*a, **kw):
            record(*a, **kw)
            return fn(*a, **kw)

        return wrapped

    monkeypatch.setattr(
        cv,
        "assert_lopo_fold",
        spy("guard", cv.assert_lopo_fold, lambda s, c: seen["order"].append("guard")),
    )
    monkeypatch.setattr(
        pipeline, "train", spy("train", pipeline.train, lambda c: seen["order"].append("train"))
    )
    monkeypatch.setattr(
        HGBModel,
        "fit",
        spy(
            "fit",
            HGBModel.fit,
            lambda self, X, y, **kw: seen["X"].extend([X, kw.get("X_val")]),
        ),
    )
    monkeypatch.setattr(
        Calibrator,
        "fit",
        spy("cal", Calibrator.fit, lambda self, p, y: seen["calib_n"].append(len(p))),
    )
    monkeypatch.setattr(
        pipeline,
        "resolve_threshold",
        spy("thr", pipeline.resolve_threshold, lambda df, *a, **kw: seen["thr"].append(df)),
    )
    monkeypatch.setattr(
        forecast,
        "resolve_low_weight",
        spy("k", forecast.resolve_low_weight, lambda y, *a: seen["y_k"].append(np.asarray(y))),
    )
    monkeypatch.setattr(
        forecast,
        "fit_forecasts",
        spy("fc", forecast.fit_forecasts, lambda rows, *a, **kw: seen["rows"].append(rows)),
    )

    root = cv.run_cv(cfg, folds=["p05"], summarize=False)

    assert seen["order"][:2] == ["guard", "train"]
    others = set(NINE) - {"p05"}
    assert seen["X"] and not any(_poisoned(X) for X in seen["X"])

    stitched = pd.read_parquet(cfg.data.stitched_path)
    fold = cv.fold_config(cfg, "p05")
    lab = assign_splits(stitched, fold.split, 0)
    holdout = keyed(lab[(lab[schema.PERIOD] == HOLDOUT) & (lab[schema.SPLIT] == VAL)])
    (thr,) = seen["thr"]
    assert set(thr[schema.PATIENT_ID]) == others
    assert keyed(thr) <= holdout

    run_dir = root / "fold_p05"
    report = json.loads((run_dir / "train_report.json").read_text())
    assert report["calibration"]["source"] == "later_period_of_train_patients"
    assert set(report["calibration_rows"]["patients"]) == others
    assert seen["calib_n"] == [report["calibration_rows"]["rows"]]

    assert seen["y_k"] and all(POISON not in set(y) for y in seen["y_k"])
    for rows in seen["rows"]:
        assert set(rows.fit[schema.PATIENT_ID]) <= others
        assert set(rows.calib[schema.PATIENT_ID]) <= others
        assert keyed(rows.calib) <= holdout
        assert not _poisoned(rows.fit[rows.features]) and not _poisoned(rows.calib[rows.features])

    snap = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert snap["split"]["lopo_test_patient"] == "p05"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    unseen = [r for r in metrics["per_patient"] if r["eval_set"] == "unseen_patients"]
    assert [r["patient"] for r in unseen] == ["p05"]


def test_rotated_arm_two_folds_end_to_end_and_summary(tmp_path, monkeypatch) -> None:
    cfg = _e2e_cfg(tmp_path, arm="rotated", models=["persistence"], weighted={})
    thr: list[pd.DataFrame] = []
    real = pipeline.resolve_threshold
    monkeypatch.setattr(
        pipeline, "resolve_threshold", lambda df, *a, **kw: thr.append(df) or real(df, *a, **kw)
    )
    root = cv.run_cv(cfg, folds=["p04", "p05"])
    assert root == tmp_path / "artifacts" / "e2e" / "lopo_rotated"
    assert [set(df[schema.PATIENT_ID]) for df in thr] == [{"p05"}, {"p06"}]
    summary = json.loads((root / "summary.json").read_text())
    assert summary["folds"] == ["p04", "p05"]
    assert [r["patient"] for r in summary["per_fold"]] == ["p04", "p05"]
    assert [r["calibration_patients"] for r in summary["thresholds"]] == [["p05"], ["p06"]]


# ---------------------------------------------------------------- 11. default-K rule


def k_numbers(fl30=0.5, fl60=0.5, share30=0.3, share60=0.3, sens=0.5) -> dict:
    return {
        "false_low_per_day": {30: fl30, 60: fl60},
        "false_low_share": {30: share30, 60: share60},
        "sensitivity": {30: sens},
    }


def test_default_k_picks_the_most_sensitive_eligible_k() -> None:
    pooled = {"1": k_numbers(fl30=1.2), "10": k_numbers(sens=0.5), "auto": k_numbers(sens=0.6)}
    got = lopo.default_k(pooled, DefaultKRule())
    assert (got["k"], got["model"], got["source"]) == ("auto", "hgb_reg_wauto", "rule")
    assert got["eligible"] == ["10", "auto"]


def test_default_k_ties_go_to_the_smaller_k() -> None:
    pooled = {"1": k_numbers(sens=0.4), "10": k_numbers(sens=0.6), "auto": k_numbers(sens=0.6)}
    assert lopo.default_k(pooled, DefaultKRule())["k"] == "10"


def test_default_k_caps_must_hold_at_both_horizons() -> None:
    pooled = {
        "1": k_numbers(sens=0.4),
        "10": k_numbers(sens=0.5),
        "auto": k_numbers(share60=0.51, sens=0.9),
    }
    got = lopo.default_k(pooled, DefaultKRule())
    assert got["k"] == "10" and "auto" not in got["eligible"]


def test_default_k_caps_are_inclusive() -> None:
    pooled = {"1": k_numbers(fl60=1.01), "10": k_numbers(fl30=1.0, share60=0.5)}
    assert lopo.default_k(pooled, DefaultKRule())["k"] == "10"


def test_default_k_none_eligible_keeps_k_1_flagged() -> None:
    pooled = {"1": k_numbers(fl30=2.0), "10": k_numbers(share30=0.7)}  # auto not run
    got = lopo.default_k(pooled, DefaultKRule())
    assert (got["k"], got["model"], got["source"]) == ("1", "hgb_reg", "caps_not_met")
    assert got["eligible"] == []


# -------------------------------------------------------------- 12. feature switches


def test_feature_switches_remove_exactly_their_columns() -> None:
    raw = pd.concat([dipping(288, 1, "A"), dipping(288, 2, "B", 15)], ignore_index=True)
    df = build_features(raw, FeatureConfig(**FEATURES), 5)
    before = list(df.columns)
    base = feature_columns(df)
    assert feature_columns(df, FeatureConfig(**FEATURES)) == base

    def dropped(**switch) -> set[str]:
        cols = feature_columns(df, FeatureConfig(**FEATURES, **switch))
        assert cols == [c for c in base if c in cols]  # order kept
        return set(base) - set(cols)

    blind = {"glucose_lag_1", "glucose_lag_2", "glucose_diff_1", "glucose_diff_2"}
    assert dropped(include_sampling_min=False) == {schema.SAMPLING_MIN}
    assert dropped(sensor_blind=True) == blind
    assert dropped(include_sampling_min=False, sensor_blind=True) == blind | {schema.SAMPLING_MIN}
    assert list(df.columns) == before


def test_forecast_prepare_honours_the_switch() -> None:
    cfg = _weighted_cfg().model_copy(
        update={"features": FeatureConfig(**FEATURES, include_sampling_min=False)}
    )
    frame, features = forecast.prepare(nine_dipping(days=2), cfg)
    assert schema.SAMPLING_MIN not in features and schema.SAMPLING_MIN in frame
    assert forecast.forecast_rows(frame, cfg, 30).features == features


# ------------------------------------------------------------ 13. hypo-level counts


def readings(glucose: list[float]) -> pd.DataFrame:
    return series(np.arange(len(glucose)) * 5, glucose)


def test_hypo_levels_by_nadir_and_directly_at_54() -> None:
    g = [100.0] * 4 + [65, 60, 62] + [100.0] * 12 + [65, 50, 52, 66] + [100.0] * 4
    got = lopo.hypo_level_counts(readings(g), 70, 54, 30)
    assert got == {
        "l0_events": 2,
        "l0_known": 2,
        "l1_events": 1,
        "l0_nadir_below_l2": 1,
        "l2_events": 1,
        "l2_known": 1,
    }


def test_two_level2_dips_inside_one_level1_event() -> None:
    # 50, then 35 min of readings in [54, 70), then 50: one l0 event, two l2 events
    g = [100.0] * 3 + [50] + [60.0] * 7 + [50] + [100.0] * 3
    got = lopo.hypo_level_counts(readings(g), 70, 54, 30)
    assert (got["l0_events"], got["l1_events"], got["l0_nadir_below_l2"]) == (1, 0, 1)
    assert got["l2_events"] == 2


def test_l2_share_of_label_positive_rows_by_hand() -> None:
    g = [100.0] * 6 + [65, 50] + [100.0] * 10  # lows at slots 6 (l1) and 7 (l2)
    got = lopo.l2_share_of_positive_rows(readings(g), LabelConfig(horizons_min=[30, 60]), 54, 5)
    # 30 min: positives t = 0..6, of which t = 1..6 reach slot 7; 60 min: t = 0..5, all do
    assert got == {30: pytest.approx(6 / 7), 60: pytest.approx(1.0)}


# ------------------------------------------------------ 14. aggregation and bootstrap


def test_spread_ignores_missing_values() -> None:
    got = lopo.spread([1.0, 2.0, 3.0, 10.0, np.nan])
    assert got == {"n": 4, "mean": 4.0, "median": 2.5, "min": 1.0, "max": 10.0}


def test_patient_bootstrap_of_a_pooled_ratio() -> None:
    num, den = np.array([1.0, 2.0, 3.0]), np.array([10.0, 10.0, 10.0])
    a = lopo.bootstrap_ratio(num, den, 500, 0.95, seed=1)
    assert a == lopo.bootstrap_ratio(num, den, 500, 0.95, seed=1)
    assert a["value"] == pytest.approx(0.2)
    assert a["ci"][0] <= 0.2 <= a["ci"][1] and a["ci"][0] < a["ci"][1]
    one = lopo.bootstrap_ratio(np.array([3.0]), np.array([10.0]), 500, 0.95, seed=1)
    assert one["ci"] == [pytest.approx(0.3), pytest.approx(0.3)]  # a patient is the unit


def test_patient_bootstrap_of_a_mean() -> None:
    v = np.array([0.4, 0.5, 0.9])
    a = lopo.bootstrap_mean(v, 500, 0.95, seed=1)
    assert a["value"] == pytest.approx(0.6) and a["ci"][0] <= 0.6 <= a["ci"][1]
    one = lopo.bootstrap_mean(np.array([0.7]), 500, 0.95, seed=1)
    assert one["ci"] == [pytest.approx(0.7), pytest.approx(0.7)]


# ---------------------------------------------------------- 15. verdicts by hand


def fold(r: float, source: str = "calibration_rule", calib_fa: float = 0.8) -> dict:
    """One fold's record for the threshold verdict."""
    return {"r": r, "source": source, "calib_false_alarms_per_day": calib_fa}


# amended in pass 1b: per-fold records instead of bare ratios, >= 5 usable folds per case
@pytest.mark.parametrize(
    ("ratios", "fixed", "reading", "only_p06"),
    [
        ([0.5, 0.8, 0.9, 1.2, 0.7], 0.6, "conservative", False),
        ([1.5, 0.8, 1.9, 1.2, 1.7], 0.6, "optimistic", True),
        ([0.9, 1.0, 1.1, 0.8, 1.2], 0.6, "neutral", True),
        ([1.5, 1.2, 1.3, 1.1, 1.6], 1.4, "optimistic", False),
    ],
)
def test_threshold_verdict(ratios, fixed, reading, only_p06) -> None:
    records = [fold(r) for r in ratios] + [fold(np.nan)]
    got = lopo.threshold_verdict(records, fixed, ThresholdVerdict())
    assert got["reading"] == reading and got["only_because_of_p06"] is only_p06
    assert got["n"] == len(ratios) and got["median_r"] == pytest.approx(np.median(ratios))
    assert got["n_excluded"] == 1 and got["excluded_by_reason"] == {"no_ratio": 1}


FIFTEEN, FIVE = ["p01", "p05", "p06"], ["p02", "p03", "p04"]


def deltas(changes: dict[tuple[str, int, str], float]) -> pd.DataFrame:
    """Every (patient, horizon, metric) at 0 unless ``changes`` says otherwise."""
    rows = []
    for p in FIFTEEN + FIVE:
        for h in (30, 60):
            for m in ("pr_auc", "sensitivity", "ab_low/hgb_reg"):
                rows.append(
                    {
                        "patient": p,
                        "sampling_min": 15 if p in FIFTEEN else 5,
                        "horizon_min": h,
                        "metric": m,
                        "delta": changes.get((p, h, m), 0.0),
                    }
                )
    return pd.DataFrame(rows)


def both(patients, metric, value) -> dict:
    return {(p, h, metric): value for p in patients for h in (30, 60)}


@pytest.mark.parametrize(
    ("changes", "verdict", "adopt", "mixed"),
    [
        (both(["p01", "p05"], "pr_auc", 0.03), "shortcut", True, False),
        (
            both(["p01", "p05"], "pr_auc", 0.03) | both(FIVE, "pr_auc", -0.05),
            "shortcut",
            False,
            False,
        ),
        (both(["p05", "p06"], "pr_auc", -0.03), "needed", False, False),
        (both(["p01"], "pr_auc", 0.10), "no_effect", False, False),
        ({("p01", 30, "pr_auc"): 0.03, ("p05", 30, "pr_auc"): 0.03}, "no_effect", False, False),
        (both(["p01", "p06"], "ab_low/hgb_reg", 2.5), "shortcut", True, False),
        (
            both(["p01", "p05"], "pr_auc", 0.03) | both(["p05", "p06"], "sensitivity", -0.06),
            "no_effect",
            False,
            True,
        ),
        (both(FIVE, "pr_auc", 0.20), "no_effect", False, False),
    ],
    ids=[
        "shortcut",
        "shortcut-costly-on-5min",
        "needed",
        "one-fold-only",
        "one-horizon-only",
        "ab-low-margin-from-key",
        "mixed",
        "5min-never-decides",
    ],
)
def test_ablation_verdict_reads_the_15_min_folds_only(changes, verdict, adopt, mixed) -> None:
    got = lopo.ablation_verdict(deltas(changes), AblationRule())
    assert (got["verdict"], got["adopt_in_battery"], got["mixed"]) == (verdict, adopt, mixed)
    assert set(got["cost_5min"]) == {30, 60}


# -------------------------------------------------------- 16. rotated calibration


def test_rotation_is_the_next_id_wrapping_and_never_the_test_patient() -> None:
    shuffled = ["p11", "p03", "p01", "p12", "p06", "p02", "p10", "p05", "p04"]
    assert rotated_calibration_patient(shuffled, "p04") == "p05"
    assert rotated_calibration_patient(shuffled, "p06") == "p10"
    assert rotated_calibration_patient(shuffled, "p12") == "p01"
    calib = [rotated_calibration_patient(shuffled, t) for t in NINE]
    assert sorted(calib) == sorted(NINE) and all(c != t for c, t in zip(calib, NINE, strict=True))
    with pytest.raises(ValueError):
        rotated_calibration_patient(["p01"], "p01")
    with pytest.raises(ValueError):
        rotated_calibration_patient(NINE, "p42")


def test_rotated_fold_layout() -> None:
    df = ten_hours()
    cfg = lopo_cfg("p05", arm="rotated")
    lab = assign_lopo_fold(df, "p05", cfg)
    by = lab.groupby(schema.PATIENT_ID)
    assert (by.get_group("p06")[schema.SPLIT] == VAL).all()
    assert (by.get_group("p05")[schema.SPLIT] == TEST).all()
    for p in set(NINE) - {"p05", "p06"}:
        part = by.get_group(p)
        assert (part[schema.SPLIT] == TRAIN).all()
        assert part[schema.PERIOD].value_counts().to_dict() == {FIT: 84, HOLDOUT: 24, PURGE: 12}
    s = split_by_patient_and_time(df, cfg, seed=0)
    assert set(s.val[schema.PATIENT_ID]) == {"p06"} and len(s.val) == 120
    assert not {"p05", "p06"} & set(s.fit[schema.PATIENT_ID])
    assert len(s.test_later) == 7 * 24
    assert_lopo_fold(s, cfg)
    for seed in (0, 42):
        pd.testing.assert_frame_equal(assign_splits(df, cfg, seed), lab)


# --------------------------------------------------------------- 17. runtime guard


@pytest.mark.parametrize("arm", ["later_period", "rotated"])
def test_guard_passes_every_clean_fold(arm: str) -> None:
    df = ten_hours()
    for test in NINE:
        cfg = lopo_cfg(test, arm=arm)
        assert_lopo_fold(split_by_patient_and_time(df, cfg, seed=0), cfg)


def _poison(arm: str, mutate) -> tuple[Splits, SplitConfig]:
    cfg = lopo_cfg("p05", arm=arm)
    lab = assign_lopo_fold(ten_hours(), "p05", cfg).copy()
    mutate(lab)
    return slices(lab), cfg


def _relabel(patient: str, split: str, period: str | None = None, which: int = 0):
    def mutate(lab: pd.DataFrame) -> None:
        rows = lab.index[lab[schema.PATIENT_ID] == patient]
        if period == PURGE:  # the first purge row of that patient
            rows = lab.index[(lab[schema.PATIENT_ID] == patient) & (lab[schema.PERIOD] == PURGE)]
        lab.loc[rows[which], schema.SPLIT] = split
        if period is not None and period != PURGE:
            lab.loc[rows[which], schema.PERIOD] = period

    return mutate


@pytest.mark.parametrize(
    ("arm", "mutate"),
    [
        ("later_period", _relabel("p05", TRAIN, FIT)),
        ("later_period", _relabel("p05", VAL)),
        ("later_period", _relabel("p02", VAL, PURGE)),  # 5 min after p02's last fit row
        ("rotated", _relabel("p06", TRAIN, FIT)),
        ("rotated", _relabel("p05", VAL)),
    ],
    ids=["test-in-fit", "test-in-val", "val-inside-purge", "rot-calib-in-fit", "rot-test-in-val"],
)
def test_guard_raises_on_a_poisoned_fold(arm, mutate) -> None:
    splits, cfg = _poison(arm, mutate)
    with pytest.raises(ValueError):
        assert_lopo_fold(splits, cfg)


def test_guard_rejects_frames_of_another_fold_or_no_fold() -> None:
    s = split_by_patient_and_time(ten_hours(), lopo_cfg("p04"), seed=0)
    with pytest.raises(ValueError):
        assert_lopo_fold(s, lopo_cfg("p05"))
    with pytest.raises(ValueError):
        assert_lopo_fold(s, lopo_cfg(None))


# ================================================= pass 1b (added after test review)

# ------------------------------------------------------- 13b. level boundaries


def test_level_boundaries_54_is_l1_53_9_is_l2_70_is_no_event() -> None:
    g = (
        [100.0] * 4
        + [65, 54.0, 66]  # slots 4-6: nadir exactly 54.0 -> l1
        + [100.0] * 12
        + [65, 53.9, 66]  # slots 19-21: nadir 53.9 -> l2
        + [100.0] * 12
        + [80, 70.0, 80]  # slots 34-36: 70.0 is not below 70 -> no event
        + [100.0] * 4
    )
    got = lopo.hypo_level_counts(readings(g), 70, 54, 30)
    assert got == {
        "l0_events": 2,
        "l0_known": 2,
        "l1_events": 1,
        "l0_nadir_below_l2": 1,
        "l2_events": 1,
        "l2_known": 1,
    }
    share = lopo.l2_share_of_positive_rows(readings(g), LabelConfig(horizons_min=[30, 60]), 54, 5)
    # 30 min: positives t = 0..5 and 13..20 (14), reaching slot 20 (53.9): t = 14..19 (6)
    # 60 min: positives t = 0..5 and 7..20 (20), reaching slot 20: t = 8..19 (12)
    assert share == {30: pytest.approx(6 / 14), 60: pytest.approx(12 / 20)}


# ----------------------------------------- 15b. threshold verdict, usable folds only


def test_threshold_verdict_excludes_fallback_and_zero_calibration_folds() -> None:
    usable = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    records = [fold(r) for r in usable] + [
        fold(9.0, source="config_fallback"),
        fold(8.0, source="config_fallback", calib_fa=0.0),  # fallback counted first
        fold(np.inf, calib_fa=0.0),
    ]
    got = lopo.threshold_verdict(records, 0.6, ThresholdVerdict())
    assert got["n"] == 6 and got["median_r"] == pytest.approx(0.75)
    assert got["n_excluded"] == 3
    assert got["excluded_by_reason"] == {"config_fallback": 2, "zero_calibration_false_alarms": 1}
    assert got["reading"] == "conservative"


@pytest.mark.parametrize(
    ("n_usable", "reading"),
    [(4, "insufficient"), (5, "optimistic"), (9, "optimistic")],
)
def test_threshold_verdict_needs_min_usable_folds(n_usable: int, reading: str) -> None:
    records = [fold(1.5) for _ in range(n_usable)]
    records += [fold(0.2, source="config_fallback") for _ in range(9 - n_usable)]
    got = lopo.threshold_verdict(records, 0.6, ThresholdVerdict())
    assert got["n"] == n_usable and got["reading"] == reading
    if reading == "insufficient":
        assert got["only_because_of_p06"] is None
    else:
        assert got["only_because_of_p06"] is True


def test_repo_config_pre_registers_the_threshold_verdict() -> None:
    tv = load_config(REPO_ROOT / "config.yaml").cv.threshold_verdict
    assert (tv.arm, tv.ratio_cut, tv.min_usable_folds) == ("rotated", 1.0, 5)


# ------------------------------------- 15c. ablation: same metric at both horizons


def test_ablation_qualifying_metric_must_be_the_same_at_both_horizons() -> None:
    changes = {(p, 30, "pr_auc"): 0.03 for p in ("p01", "p05")}
    changes |= {(p, 60, "ab_low/hgb_reg"): 2.5 for p in ("p01", "p05")}
    got = lopo.ablation_verdict(deltas(changes), AblationRule())
    assert got["verdict"] == "no_effect" and got["mixed"] is False


# ------------------------------------------- 10b. gbt early stopping, fold-internal


def test_gbt_early_stopping_sees_only_the_eight_later_periods(tmp_path, monkeypatch) -> None:
    if not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load (libgomp.so.1 missing)")
    base = _e2e_cfg(
        tmp_path,
        models=["persistence", "gbt_reg"],
        weighted={"gbt_reg_wauto": {"base": "gbt_reg", "low_weight": "auto"}},
    )
    raw = base.model_dump(mode="json")
    raw["model"] = {
        "name": "gbt",
        "horizon_min": 30,
        "params": {"gbt": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5}},
    }
    cfg = Config.model_validate(raw)
    x_val: dict[str, list[pd.DataFrame]] = {"clf": [], "reg": []}

    def spy(cls, key):
        real = cls.fit

        def wrapped(self, X, y, **kw):
            x_val[key].append(kw.get("X_val"))
            return real(self, X, y, **kw)

        monkeypatch.setattr(cls, "fit", wrapped)

    spy(gbt.GBTModel, "clf")
    spy(gbt.GBTRegModel, "reg")
    cv.run_cv(cfg, folds=["p05"], summarize=False)

    fold_cfg = cv.fold_config(cfg, "p05")
    lab = assign_splits(pd.read_parquet(cfg.data.stitched_path), fold_cfg.split, 0)
    holdout = keyed(lab[(lab[schema.PERIOD] == HOLDOUT) & (lab[schema.SPLIT] == VAL)])
    others = set(NINE) - {"p05"}
    clf_frame, _, _ = pipeline.labelled_features(fold_cfg)
    reg_frame, _ = forecast.prepare(pipeline.load_stitched(fold_cfg), fold_cfg)

    assert len(x_val["clf"]) == 1 and len(x_val["reg"]) == 4  # gbt_reg, _wauto x 30, 60
    for key, frame in (("clf", clf_frame), ("reg", reg_frame)):
        for X in x_val[key]:
            assert X is not None and len(X) and not _poisoned(X)
            rows = frame.loc[X.index]
            assert set(rows[schema.PATIENT_ID]) <= others
            assert keyed(rows) <= holdout
