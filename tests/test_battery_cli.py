"""``cgm battery``: the runner on the synthetic nine-patient fixture, test-first.

Spec: docs/plans/v1.1-model-battery.md, "Run mechanism", "Consistency gate" and test 6.
Features and labels are prepared once; per fold ``split`` / ``period`` are restamped and
``assert_lopo_fold`` runs before anything is fitted. A head is refit only when its
``head.json`` is missing or its hash differs. Summary files hold aggregates only. The
battery's reference rows reproduce ``cgm cv`` exactly (the consistency gate).

Every frame here is synthetic (tests/test_lopo.nine_dipping, lows deepened so l2 occurs);
no real data.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cgm import battery, cli, cv, forecast, pipeline
from cgm.config import Config, FeatureConfig, LabelConfig
from cgm.data import schema
from cgm.data.splits import Splits
from cgm.eval import battery as battery_stats
from cgm.eval.battery import CONFIRMED, INCONCLUSIVE, REFUTED
from cgm.features.build import build_features, feature_columns
from cgm.labels import label_column, level_label_column, make_labels, make_level_labels
from cgm.models import gbt
from cgm.models.battery_registry import BATTERY_CLASSIFIERS, BATTERY_REGRESSORS
from cgm.models.levels import MultinomialHGB, OvOHGB, OvRHGB, class_sample_weight, three_class
from cgm.models.quantile import quantile_cdf_at
from tests.conftest import REPO_ROOT
from tests.test_battery_models import TINY
from tests.test_forecast import FEATURES, TINY_PARAMS
from tests.test_forecast_weighting import dipping
from tests.test_lopo import nine_dipping

FOLDS = ["p04", "p05"]
H = 30
HGB_TINY = {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 5}
GBT_TINY = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5}
CORE_CLASSIFIERS = (
    ["hgb", "gbt", "logistic", "rf"]
    if gbt.lightgbm_available()
    else [
        "hgb",
        "logistic",
        "rf",
    ]
)
FORBIDDEN = {schema.TIMESTAMP, schema.GLUCOSE, "onset", "p_raw", "p_cal", "pred", "lead_min"}

CELLS = [
    {"id": "T1", "family": "hgb", "vs": "logistic", "metric": "pr_auc", "predict": "winner"},
    {"id": "T2", "family": "logistic", "vs": "hgb", "metric": "sensitivity", "predict": "loser"},
    {"id": "T3", "family": "qhgb_q20", "vs": "hgb_reg", "metric": "ab_low", "predict": "winner"},
    {
        "id": "T4",
        "family": "ridge",
        "vs": "hgb_reg",
        "metric": "rmse",
        "predict": "indistinguishable",
    },
    {
        "id": "T5",
        "family": "qhgb_q20",
        "vs": "hgb_reg",
        "metric": "false_low_per_day",
        "predict": "loser",
    },
    {
        "id": "T6",
        "family": "logistic_none",
        "vs": "hgb_none",
        "metric": "raw_ece",
        "predict": "winner",
    },
    {
        "id": "T7",
        "family": "logistic_none",
        "vs": "hgb_none",
        "metric": "cal_ece",
        "predict": "indistinguishable",
    },
    {
        "id": "T8",
        "family": "hgb_cum",
        "vs": "hgb",
        "metric": "l1_pr_auc",
        "predict": "indistinguishable",
    },
    {
        "id": "T9",
        "family": "hgb_cum",
        "vs": "hgb",
        "metric": "l2_claim",
        "predict": "claim_not_met",
    },
    {
        "id": "T10",
        "family": "hgb_cum",
        "vs": "hgb_multi",
        "metric": "l2_pr_auc",
        "predict": "not_loser",
    },
    {
        "id": "T11",
        "family": "hgb_ovo",
        "vs": "hgb_cum",
        "metric": "ovo_dominated",
        "predict": "dominated",
    },
    {"id": "T12", "family": "qhgb_q20", "vs": "hgb", "metric": "lead_paired", "predict": "winner"},
    {
        "id": "T13",
        "family": "qhgb_q20",
        "vs": "hgb",
        "metric": "false_alarms_per_day",
        "predict": "loser",
    },
    {
        "id": "T14",
        "family": "qhgb_p",
        "vs": "hgb",
        "metric": "pr_auc",
        "predict": "indistinguishable",
    },
    {"id": "T15", "family": "rf", "vs": "hgb", "metric": "brier", "predict": "indistinguishable"},
]


def deep_dipping() -> pd.DataFrame:
    """Nine dipping patients with every reading below 80 lowered by 20, so l2 occurs."""
    df = nine_dipping(days=3)
    g = df[schema.GLUCOSE]
    df[schema.GLUCOSE] = np.where(g < 80, g - 20, g)
    return df


def battery_cfg(root: Path) -> Config:
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    deep_dipping().to_parquet(processed / "stitched.parquet", index=False)
    return Config.model_validate(
        {
            "run": {"name": "e2e", "artifacts_dir": str(root / "artifacts"), "seed": 0},
            "data": {"processed_dir": str(processed)},
            "split": {
                "time_holdout_frac": 0.2,
                "purge_gap_minutes": 420,
                "lopo_calibration": "later_period",
            },
            "labels": {"horizons_min": [30, 60]},
            "features": FEATURES,
            "model": {
                "name": "hgb",
                "horizon_min": H,
                "params": {"hgb": HGB_TINY, "gbt": GBT_TINY},
            },
            "forecast": {
                "horizons_min": [30, 60],
                "models": ["persistence", "hgb_reg"],
                "params": TINY_PARAMS,
                "sample_weight": {"scheme": "step", "threshold_mgdl": 70},
                "weighted_models": {},
                "decision": {"resamples": 200},
            },
            "eval": {
                "alarm": {
                    "threshold_rule": {"min_calib_days": 1},
                    "bootstrap": {"resamples": 200},
                }
            },
            "cv": {"bootstrap": {"resamples": 200}},
            "battery": {
                "name": "bat",
                "horizons_min": [H],
                "classifiers": {"core": CORE_CLASSIFIERS, "extended": ["et", "mlp", "nys_svc"]},
                "regressors": {
                    "core": ["persistence", "hgb_reg", "ridge", "rf_reg", "qhgb_reg"],
                    "extended": ["et_reg", "mlp_reg", "nys_svr"],
                },
                "raw_diagnostic": ["hgb", "logistic", "rf"],
                "level2_cumulative": CORE_CLASSIFIERS,
                "level_decompositions": ["l1_band", "ovr", "multinomial", "ovo"],
                "params": {k: v for k, v in TINY.items() if k not in {"hgb", "gbt", "hgb_reg"}},
                "verdict": {"resamples": 200},
                "gate": {"classifier_roots": {}, "regressor_root": None},
                "cells": [{**c, "h": H} for c in CELLS],
                "hypotheses": {
                    "HA": ["T1", "T2", "T3", "T4", "T5"],
                    "HB": [f"T{i}" for i in range(6, 16)],
                },
            },
        }
    )


def with_changes(cfg: Config, **changes) -> Config:
    """``cfg`` with dotted-path values replaced."""
    raw = cfg.model_dump(mode="json")
    for dotted, value in changes.items():
        node = raw
        *parents, leaf = dotted.split("__")
        for part in parents:
            node = node[part]
        node[leaf] = value
    return Config.model_validate(raw)


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tuple[Config, Path]:
    """One battery run, core families, folds p04 and p05, summary written, gate off."""
    cfg = battery_cfg(tmp_path_factory.mktemp("battery"))
    root = battery.run_battery(cfg, folds=FOLDS, families="core", gate=False)
    return cfg, root


def spy_fits(monkeypatch) -> list[str]:
    calls: list[str] = []
    real = battery._fit_head

    def spy(spec, ctx):
        calls.append(spec.name)
        return real(spec, ctx)

    monkeypatch.setattr(battery, "_fit_head", spy)
    return calls


def copied(cfg: Config, root: Path, dest: Path) -> Config:
    """``cfg`` pointed at a copy of the run's artifacts (the shared run stays untouched)."""
    shutil.copytree(cfg.run.artifacts_dir, dest)
    return with_changes(cfg, run__artifacts_dir=str(dest))


# --------------------------------------------------------------------------- CLI


def test_battery_arguments_parse() -> None:
    args = cli.build_parser().parse_args(
        ["battery", "--config", "c.yaml", "--folds", "p05, p11", "--families", "all", "--retrain"]
    )
    assert args.command == "battery"
    assert args.folds == ["p05", "p11"]
    assert args.families == "all"
    assert args.retrain and not args.summarize_only
    defaults = cli.build_parser().parse_args(["battery"])
    assert (defaults.folds, defaults.families, defaults.retrain) == (None, "core", False)
    assert battery.FAMILY_SETS == ("core", "extended", "all")


def test_cli_summarize_only_rebuilds_the_summary(run, tmp_path) -> None:
    cfg, root = run
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert cli.main(["battery", "--config", str(config), "--summarize-only"]) == 0
    assert (root / "battery_summary.json").exists()


# ------------------------------------------------- per-fold block (v1.1/findings-cards)

PER_FOLD_METRICS = ("pr_auc", "sensitivity", "false_alarms_per_day")


def _cache_bytes(root: Path) -> dict[str, bytes]:
    """Every file the head cache and the fit log consist of, by relative path."""
    files = [root / "timings.csv"]
    files += sorted(root.glob(f"fold_*/*/{battery.HEAD_MARKER}"))
    files += sorted(root.glob("fold_*/*/model.joblib"))
    return {str(p.relative_to(root)): p.read_bytes() for p in files}


def _clf_head_jsons(root: Path, cfg: Config) -> dict[tuple[str, int, str], dict]:
    out = {}
    for h in cfg.battery.horizons_min:
        for spec in battery.head_specs(cfg, h, "all"):
            if spec.kind != "clf":
                continue
            for path in sorted(root.glob(f"fold_*/{spec.folder}/{battery.HEAD_MARKER}")):
                head = json.loads(path.read_text())
                out[(spec.name, h, head["fold"])] = head
    return out


def test_summarize_only_refits_nothing_and_adds_per_fold(run, tmp_path, monkeypatch) -> None:
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    root = battery.battery_root(cfg)
    before = _cache_bytes(root)
    old = json.loads((root / "battery_summary.json").read_text())

    def refuse(*args, **kwargs):
        raise AssertionError("--summarize-only must not fit or run the battery")

    monkeypatch.setattr(battery, "_fit_head", refuse)
    monkeypatch.setattr(battery, "run_battery", refuse)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert cli.main(["battery", "--config", str(config), "--summarize-only"]) == 0

    assert _cache_bytes(root) == before  # timings.csv, every head.json and model untouched
    timings = pd.read_csv(root / "timings.csv")
    assert set(timings["head"]) >= {k[0] for k in _clf_head_jsons(root, cfg)}
    new = json.loads((root / "battery_summary.json").read_text())
    added = {"per_fold", "l2_curves"}
    assert added <= set(new)
    assert {k: v for k, v in new.items() if k not in added} == {
        k: v for k, v in old.items() if k not in added
    }  # additive only


def test_per_fold_equals_head_json_at_both_horizons(run, tmp_path) -> None:
    """The fixture fits 30 min only; the 60-min head.json files are cloned from the 30-min
    ones with distinct values, so the block is checked at both horizons without a refit.
    ``_Pool`` reads only head.json."""
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    root = battery.battery_root(cfg)
    cfg = with_changes(cfg, battery__horizons_min=[H, 60])
    for spec in battery.head_specs(cfg, H, "all"):
        for src in root.glob(f"fold_*/{spec.folder}/{battery.HEAD_MARKER}"):
            head = json.loads(src.read_text())
            head["horizon_min"] = 60
            if "l0" in head:
                for m in PER_FOLD_METRICS:
                    if head["l0"].get(m) is not None:
                        head["l0"][m] = head["l0"][m] / 2 + 0.125
            dest = src.parent.parent / src.parent.name.replace(f"_{H}min", "_60min")
            dest.mkdir(exist_ok=True)
            (dest / battery.HEAD_MARKER).write_text(json.dumps(head))

    per_fold = battery.per_fold_rows(battery._Pool(cfg, root))
    expected = _clf_head_jsons(root, cfg)
    assert {h for _, h, _ in expected} == {H, 60}
    got = {(r["head"], r["horizon_min"], r["fold"]): r for r in per_fold}
    assert set(got) == set(expected)
    for key, head in expected.items():
        row = got[key]
        assert row["family"] == head["family"]
        for m in PER_FOLD_METRICS:
            assert row[m] == head["l0"][m], (key, m)  # copied verbatim, not recomputed
    assert all(
        set(r) == {"head", "family", "horizon_min", "fold", *PER_FOLD_METRICS} for r in per_fold
    )


def test_per_fold_raises_on_a_head_json_without_pr_auc(run, tmp_path) -> None:
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    root = battery.battery_root(cfg)
    path = root / f"fold_{FOLDS[1]}" / f"rf_{H}min" / battery.HEAD_MARKER
    head = json.loads(path.read_text())
    del head["l0"]["pr_auc"]
    path.write_text(json.dumps(head))
    with pytest.raises(RuntimeError, match=rf"rf at {H} min, fold {FOLDS[1]}.*pr_auc"):
        battery.per_fold_rows(battery._Pool(cfg, root))


def test_per_fold_raises_on_a_classifier_head_missing_a_fold(run, tmp_path) -> None:
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    root = battery.battery_root(cfg)
    (root / f"fold_{FOLDS[0]}" / f"logistic_{H}min" / battery.HEAD_MARKER).unlink()
    with pytest.raises(RuntimeError, match=rf"logistic at {H} min has no head.json for"):
        battery.per_fold_rows(battery._Pool(cfg, root))


# --------------------------------------------------------------------- head specs


def test_head_names_and_dependencies() -> None:
    cfg = battery_cfg_real()
    specs = battery.head_specs(cfg, 60, "core")
    names = [s.name for s in specs]
    assert len(names) == len(set(names))
    expected = {
        "hgb",
        "gbt",
        "logistic",
        "rf",
        "hgb_none",
        "logistic_none",
        "rf_none",
        "hgb_l2",
        "gbt_l2",
        "logistic_l2",
        "rf_l2",
        "hgb_cum",
        "gbt_cum",
        "logistic_cum",
        "rf_cum",
        "hgb_l1band",
        "hgb_ovr",
        "hgb_multi",
        "hgb_ovo",
        "persistence",
        "hgb_reg",
        "ridge",
        "rf_reg",
        *(f"qhgb_reg_q{q:02d}" for q in (5, 10, 20, 30, 50, 70, 90)),
        "qhgb_q20",
        "qhgb_q50",
        "qhgb_p",
    }
    assert set(names) == expected
    extended = {s.name for s in battery.head_specs(cfg, 60, "extended")}
    assert extended == {"et", "mlp", "nys_svc", "et_reg", "mlp_reg", "nys_svr"}
    assert {s.name for s in battery.head_specs(cfg, 60, "all")} == expected | extended
    by_name = {s.name: s for s in specs}
    assert by_name["hgb_cum"].deps == ("hgb", "hgb_l2")
    assert by_name["qhgb_q20"].deps == ("qhgb_reg_q20",)
    assert len(by_name["qhgb_p"].deps) == 7
    for i, spec in enumerate(specs):  # dependencies come first
        assert set(spec.deps) <= set(names[:i]), spec.name
    assert all(s.horizon_min == 60 for s in specs)
    assert by_name["hgb"].folder == "hgb_60min"


def battery_cfg_real() -> Config:
    from cgm.config import load_config

    return load_config(REPO_ROOT / "config.yaml")


def test_every_pre_registered_cell_names_a_head() -> None:
    cfg = battery_cfg_real()
    for h in cfg.battery.horizons_min:
        names = {s.name for s in battery.head_specs(cfg, h, "core")}
        for cell in cfg.battery.cells:
            if cell.h == h:
                assert cell.family in names, cell.id
                assert cell.vs in names, cell.id


# ----------------------------------------------------------- guard before any fit


def test_the_guard_runs_before_any_fit(tmp_path, monkeypatch) -> None:
    cfg = battery_cfg(tmp_path)
    order: list[str] = []
    real_guard = battery.assert_lopo_fold

    class Stop(Exception):
        pass

    def guard(splits, split_cfg):
        order.append("guard")
        return real_guard(splits, split_cfg)

    def fit(spec, ctx):
        order.append("fit")
        raise Stop

    monkeypatch.setattr(battery, "assert_lopo_fold", guard)
    monkeypatch.setattr(battery, "_fit_head", fit)
    with pytest.raises(Stop):
        battery.run_battery(cfg, folds=["p05"], families="core", gate=False)
    assert order == ["guard", "fit"]


def test_a_poisoned_fold_raises_before_any_fit(tmp_path, monkeypatch) -> None:
    cfg = battery_cfg(tmp_path)
    real_split = battery.split_by_patient_and_time

    def poisoned(df, split_cfg, seed):
        s = real_split(df, split_cfg, seed)  # the test patient leaks into the fit rows
        return Splits(
            fit=pd.concat([s.fit, s.test_unseen]),
            val=s.val,
            test_unseen=s.test_unseen,
            test_later=s.test_later,
            labelled=s.labelled,
        )

    monkeypatch.setattr(battery, "split_by_patient_and_time", poisoned)
    calls = spy_fits(monkeypatch)
    with pytest.raises(ValueError, match="p05"):
        battery.run_battery(cfg, folds=["p05"], families="core", gate=False)
    assert calls == []


# ------------------------------------------------------------- prepared once


def test_prepared_once_equals_the_cgm_cv_frames(tmp_path) -> None:
    cfg = battery_cfg(tmp_path)
    prepared = battery.prepare_once(cfg)
    assert schema.SPLIT not in prepared.frame and schema.PERIOD not in prepared.frame
    fc, splits = battery.fold_splits(prepared, cfg, "p05")
    ref_cfg = cv.fold_config(cfg, "p05")
    assert fc.split == ref_cfg.split
    ref, features, label = pipeline.labelled_features(ref_cfg)
    assert prepared.features == features
    assert len(features) == len(feature_columns(ref, cfg.features))
    cols = [*features, label, schema.PATIENT_ID, schema.TIMESTAMP, schema.SPLIT, schema.PERIOD]
    pd.testing.assert_frame_equal(
        splits.labelled[cols].reset_index(drop=True), ref[cols].reset_index(drop=True)
    )
    for lv in ("l1", "l2"):
        assert level_label_column(H, lv) in splits.labelled
    frame_fc, _ = forecast.prepare(pipeline.load_stitched(ref_cfg), ref_cfg)
    for h in (30, 60):
        mine = forecast.forecast_rows(splits.labelled, fc, h)
        theirs = forecast.forecast_rows(frame_fc, ref_cfg, h)
        keep = [*features, mine.target, schema.PATIENT_ID, schema.TIMESTAMP]
        for part in ("fit", "calib", "held"):
            pd.testing.assert_frame_equal(
                getattr(mine, part)[keep].reset_index(drop=True),
                getattr(theirs, part)[keep].reset_index(drop=True),
            )


# ------------------------------------------------------------------ the run


def test_every_head_is_written_with_its_marker_last(run) -> None:
    cfg, root = run
    assert root == cfg.run.artifacts_dir / "bat" / battery.ROOT_FOLDER
    assert root == battery.battery_root(cfg)
    folders = {s.folder for s in battery.head_specs(cfg, H, "core")}
    for patient in FOLDS:
        fold = root / f"fold_{patient}"
        written = {p.parent.name for p in fold.glob(f"*/{battery.HEAD_MARKER}")}
        assert written == folders
        head = json.loads((fold / "hgb_30min" / battery.HEAD_MARKER).read_text())
        assert head["hash"] and head["fold"] == patient
        assert (fold / "hgb_30min" / "scores.parquet").exists()
        assert (fold / "hgb_30min" / "events.parquet").exists()
    timings = pd.read_csv(root / "timings.csv")
    assert {"head", "fold", "horizon_min", "seconds", "fitted"} <= set(timings.columns)
    assert len(timings) == len(folders) * len(FOLDS)


def test_a_second_run_fits_nothing_and_a_changed_head_refits_only_itself(
    run, tmp_path, monkeypatch
) -> None:
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    calls = spy_fits(monkeypatch)
    battery.run_battery(cfg, folds=FOLDS, families="core", summarize=False, gate=False)
    assert calls == []

    params = cfg.battery.params | {"logistic": {**cfg.battery.params["logistic"], "C": 0.5}}
    changed = with_changes(cfg, battery__params=params)
    battery.run_battery(changed, folds=FOLDS, families="core", summarize=False, gate=False)
    logistic = {"logistic", "logistic_none", "logistic_l2", "logistic_cum"}
    assert set(calls) == logistic
    assert len(calls) == len(logistic) * len(FOLDS)


def test_summary_files_hold_aggregates_only(run) -> None:
    cfg, root = run
    summary = pd.read_csv(root / "battery_summary.csv")
    assert not FORBIDDEN & set(summary.columns)
    n_heads = len(battery.head_specs(cfg, H, "core"))
    assert 0 < len(summary) <= 3 * n_heads  # one row per head, horizon and level at most
    assert {"head", "horizon_min", "level", "sensitivity", "pr_auc", "brier"} <= set(
        summary.columns
    )

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for v in node:
                yield from keys(v)

    text = (root / "battery_summary.json").read_text()
    assert len(text) < 2_000_000
    assert not FORBIDDEN & set(keys(json.loads(text)))
    for name in ("verdicts.csv", "confusion.csv"):
        frame = pd.read_csv(root / name)
        assert not FORBIDDEN & set(frame.columns), name
    assert (root / "battery_verdicts.png").stat().st_size > 0


def test_ovo_rows_have_no_probability_metrics(run) -> None:
    _, root = run
    summary = pd.read_csv(root / "battery_summary.csv")
    ovo = summary[summary["head"] == "hgb_ovo"]
    assert len(ovo)
    assert ovo[["pr_auc", "brier", "raw_ece", "cal_ece"]].isna().all().all()
    l0 = ovo[ovo["level"] == "l0"]
    assert len(l0) == 1 and l0["sensitivity"].notna().all()


def test_levels_and_verdicts_are_reported(run) -> None:
    cfg, root = run
    summary = pd.read_csv(root / "battery_summary.csv")
    cum_l2 = summary[(summary["head"] == "hgb_cum") & (summary["level"] == "l2")]
    assert len(cum_l2) == 1 and cum_l2["events_known"].iloc[0] > 0  # the fixture reaches l2
    verdicts = pd.read_csv(root / "verdicts.csv")
    assert list(verdicts["id"]) == [c["id"] for c in CELLS]
    assert set(verdicts["match"]) <= {"match", "contradict", "open"}
    out = json.loads((root / "battery_summary.json").read_text())
    assert set(out["hypotheses"]) == {"HA", "HB"}
    assert {v["verdict"] for v in out["hypotheses"].values()} <= {
        CONFIRMED,
        REFUTED,
        INCONCLUSIVE,
    }
    confusion = pd.read_csv(root / "confusion.csv")
    assert {"hgb_cum", "hgb_ovo"} <= set(confusion["head"])


# --------------------------------------------------------------- no leakage


def leak_frames(seed: int = 3):
    """(clean, perturbed) feature frames of one deep-dipping patient; every raw value after
    the cut is changed in the perturbed one. Returns the rows at or before the cut too."""
    df = dipping(864, seed, "A")
    df[schema.GLUCOSE] = np.where(
        df[schema.GLUCOSE] < 80, df[schema.GLUCOSE] - 20, df[schema.GLUCOSE]
    )
    cut = df[schema.TIMESTAMP].iloc[500]
    later = df[schema.TIMESTAMP] > cut
    rng = np.random.default_rng(seed)
    bad = df.copy()
    bad.loc[later, schema.GLUCOSE] = rng.uniform(40, 400, later.sum())
    bad.loc[later, schema.INSULIN] = rng.uniform(0, 10, later.sum())
    bad.loc[later, schema.CARBS] = rng.uniform(0, 100, later.sum())
    labels = LabelConfig(horizons_min=[H])

    def build(frame):
        lab = make_labels(frame, labels, 5)
        lab = lab.join(make_level_labels(lab, labels, 5))
        return build_features(lab, FeatureConfig(), 5)

    clean, dirty = build(df), build(bad)
    features = feature_columns(clean, FeatureConfig())
    keep = clean[schema.TIMESTAMP] <= cut
    return clean, dirty, features, keep.to_numpy()


@pytest.mark.parametrize("name", sorted(BATTERY_CLASSIFIERS))
def test_no_leakage_classifiers(name: str) -> None:
    if name == "gbt" and not gbt.lightgbm_available():
        pytest.skip("lightgbm cannot load on this machine")
    clean, dirty, features, keep = leak_frames()
    rows = clean[clean[label_column(H)].notna()]
    model = BATTERY_CLASSIFIERS[name](TINY[name], seed=0)
    model.fit(rows[features], rows[label_column(H)].to_numpy(int))
    np.testing.assert_array_equal(
        model.predict_proba(clean.loc[keep, features]),
        model.predict_proba(dirty.loc[keep, features]),
    )


@pytest.mark.parametrize("name", sorted(BATTERY_REGRESSORS))
def test_no_leakage_regressors(name: str) -> None:
    clean, dirty, features, keep = leak_frames()
    y = clean[schema.GLUCOSE].shift(-H // 5)
    ok = clean[schema.GLUCOSE].notna() & y.notna()
    model = BATTERY_REGRESSORS[name](TINY[name], seed=0)
    model.fit(clean.loc[ok, features], y[ok].to_numpy(float))
    obs = keep & clean[schema.GLUCOSE].notna().to_numpy()
    np.testing.assert_array_equal(
        model.predict(clean.loc[obs, features]), model.predict(dirty.loc[obs, features])
    )


def test_no_leakage_level_heads_and_the_quantile_cdf() -> None:
    clean, dirty, features, keep = leak_frames()
    rows = clean[clean[label_column(H)].notna()]
    y3 = three_class(
        rows[label_column(H)].to_numpy(float), rows[level_label_column(H, "l2")].to_numpy(float)
    )
    for cls in (MultinomialHGB, OvRHGB, OvOHGB):
        model = cls(HGB_TINY, seed=0).fit(rows[features], y3, sample_weight=class_sample_weight(y3))
        out = model.predict_votes if cls is OvOHGB else model.predict_proba3
        np.testing.assert_array_equal(
            out(clean.loc[keep, features]), out(dirty.loc[keep, features]), err_msg=cls.name
        )
    y = clean[schema.GLUCOSE].shift(-H // 5)
    ok = clean[schema.GLUCOSE].notna() & y.notna()
    levels = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    grid_clean, grid_dirty = [], []
    for tau in levels:
        model = BATTERY_REGRESSORS["qhgb_reg"]({**TINY["qhgb_reg"], "quantile": tau}, seed=0)
        model.fit(clean.loc[ok, features], y[ok].to_numpy(float))
        grid_clean.append(model.predict(clean.loc[keep, features]))
        grid_dirty.append(model.predict(dirty.loc[keep, features]))
    np.testing.assert_array_equal(
        quantile_cdf_at(np.column_stack(grid_clean), levels, 70.0),
        quantile_cdf_at(np.column_stack(grid_dirty), levels, 70.0),
    )


# ------------------------------------------------------------ consistency gate


def test_the_gate_reproduces_cgm_cv_exactly(run) -> None:
    cfg, root = run
    cv_root = cv.run_cv(cfg, folds=["p05"])  # model hgb at 30, regressors persistence, hgb_reg
    gate_cfg = with_changes(
        cfg,
        battery__gate={
            "fold": "p05",
            "exact": ["hgb", "hgb_reg", "persistence"],
            "rel_tol": {},
            "classifier_roots": {"hgb": {str(H): str(cv_root)}},
            "regressor_root": str(cv_root),
        },
    )
    result = battery.consistency_gate(gate_cfg, root, folds=["p05"])
    rows = result["rows"]
    checked = {(r["head"], r["column"]) for r in rows}
    for pair in [
        ("hgb", "threshold"),
        ("hgb", "threshold_source"),
        ("hgb", "sensitivity"),
        ("hgb", "false_alarms_per_day"),
        ("hgb", "pr_auc"),
        ("hgb", "brier"),
        ("hgb_reg", "rmse"),
        ("hgb_reg", "ab_low"),
        ("hgb_reg", "alarm_sensitivity"),
        ("hgb_reg", "false_low_per_day"),
        ("persistence", "rmse"),
        ("persistence", "ab_all"),
    ]:
        assert pair in checked, pair
    bad = [r for r in rows if not r["ok"]]
    assert bad == []
    assert result["pass"] is True
    assert all(r["fold"] == "p05" and r["horizon_min"] == H for r in rows)
    saved = json.loads((root / "gate.json").read_text())
    assert saved["pass"] is True


# ------------------------------------------------ l2_curves block (v1.1/findings-cards)


def test_l2_curves_are_exactly_what_ovo_dominated_evaluated(run) -> None:
    cfg, root = run
    summary = json.loads((root / "battery_summary.json").read_text())
    verdicts = pd.read_csv(root / "verdicts.csv")
    cells = verdicts[verdicts["metric"] == "ovo_dominated"]
    assert len(cells) > 0
    curves = pd.DataFrame(summary["l2_curves"])
    assert set(zip(curves["head"], curves["horizon_min"], strict=True)) == {
        (r.vs, int(r.h)) for r in cells.itertuples()
    }
    for r in cells.itertuples():
        mine = curves[(curves["head"] == r.vs) & (curves["horizon_min"] == r.h)]
        assert mine["threshold"].is_monotonic_increasing and mine["threshold"].is_unique
        # re-reading the stored block reproduces the cell's verdict, nothing re-decided
        again = battery_stats.ovo_dominated(r.point_f, r.point_c, mine)
        observed = battery_stats.DOMINATED if again else battery_stats.NOT_DOMINATED
        assert observed == r.observed, r.id
        pool = battery._Pool(cfg, root)
        helper = battery.pooled_l2_curve(pool, r.vs, int(r.h))
        cols = [
            "threshold",
            "events_known",
            "detected",
            "false_alarms",
            "monitored_days",
            "sensitivity",
            "false_alarms_per_day",
        ]
        assert mine[cols].reset_index(drop=True).equals(helper[cols].reset_index(drop=True))


def test_l2_curves_raise_on_a_comparator_missing_a_fold(run, tmp_path) -> None:
    cfg, root = run
    cfg = copied(cfg, root, tmp_path / "art")
    root = battery.battery_root(cfg)
    (root / f"fold_{FOLDS[0]}" / f"hgb_cum_{H}min" / battery.HEAD_MARKER).unlink()
    pool = battery._Pool(cfg, root)
    with pytest.raises(RuntimeError, match=rf"l2_curves: head hgb_cum at {H} min"):
        battery.l2_curve_rows(pool, battery._battery(cfg).cells)
