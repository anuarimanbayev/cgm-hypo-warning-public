"""Dataset guards (v2.0/dataset-option, plan section 5): ids, provenance, split lists, roots.

Written before the code they test. Synthetic frames and tiny simulated cohorts only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cgm import battery, cli, cv, pipeline
from cgm.config import Config, DatasetInfo, load_config
from cgm.data import schema
from cgm.data.provenance import (
    RECORD_NAME,
    DatasetMismatchError,
    check_ids,
    check_record,
    sha256_file,
)
from cgm.data.splits import assign_patients
from cgm.sim.prepare import CoverageStatusError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "config.yaml"
SIM_INFO = load_config(CONFIG, ["dataset=sim_t2dm"]).dataset
BRISTOL = DatasetInfo()


def _frame(ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({schema.PATIENT_ID: ids, schema.GLUCOSE: [100.0] * len(ids)})


# ------------------------------------------------------------------ 1. id prefix


def test_ids_matching_the_dataset_pass() -> None:
    check_ids(_frame(["p01", "p12"]), BRISTOL)
    check_ids(_frame(["s01", "s09"]), SIM_INFO)


@pytest.mark.parametrize(
    ("ids", "info"),
    [
        (["s01"], BRISTOL),
        (["p01"], SIM_INFO),
        (["p01", "s01"], BRISTOL),
        (["p01", "s01"], SIM_INFO),
        (["p1"], BRISTOL),
        (["p001"], BRISTOL),
    ],
)
def test_ids_of_another_dataset_or_a_mix_raise(ids, info) -> None:
    with pytest.raises(DatasetMismatchError, match="patient ids"):
        check_ids(_frame(ids), info)


# ------------------------------------------------------------------ 2. split lists


@pytest.mark.parametrize(
    "overrides",
    [
        ["split.val_patients=[s03]"],
        ["split.test_patients=[p05, s04]"],
        ["dataset=sim_t2dm", "split.val_patients=[p06]"],
        ["dataset=sim_t2dm", "battery.gate.fold=p05"],
        ["data.patients=[s01]"],
        ["split.val_patients=null", "split.test_patients=null", "split.lopo_test_patient=s01"],
    ],
)
def test_lists_naming_the_other_prefix_raise_at_load(overrides) -> None:
    with pytest.raises(ValueError, match="prefix"):
        load_config(CONFIG, overrides)


def test_both_entries_load() -> None:
    load_config(CONFIG)
    load_config(CONFIG, ["dataset=sim_t2dm"])


# ------------------------------------------------------------------ 3. provenance record


def _write(tmp: Path, ids: list[str], record: dict | None) -> Path:
    path = tmp / "stitched.parquet"
    _frame(ids).to_parquet(path, index=False)
    if record is not None:
        (tmp / RECORD_NAME).write_text(json.dumps(record))
    return path


def test_matching_record_passes(tmp_path) -> None:
    path = _write(tmp_path, ["s01"], None)
    rec = {"dataset": "sim_t2dm", "kind": "simulator", "parquet_sha256": sha256_file(path)}
    (tmp_path / RECORD_NAME).write_text(json.dumps(rec))
    check_record(path, SIM_INFO)


def test_record_of_another_dataset_raises(tmp_path) -> None:
    path = _write(tmp_path, ["s01"], None)
    rec = {"dataset": "bristol_t1d", "kind": "bristol_raw", "parquet_sha256": sha256_file(path)}
    (tmp_path / RECORD_NAME).write_text(json.dumps(rec))
    with pytest.raises(DatasetMismatchError, match="recorded"):
        check_record(path, SIM_INFO)


def test_parquet_changed_under_its_record_raises(tmp_path) -> None:
    path = _write(tmp_path, ["s01"], {"dataset": "sim_t2dm", "parquet_sha256": "0" * 64})
    with pytest.raises(DatasetMismatchError, match="sha256"):
        check_record(path, SIM_INFO)


def test_missing_record_is_accepted_for_bristol_only(tmp_path) -> None:
    path = _write(tmp_path, ["p01"], None)
    check_record(path, BRISTOL)  # the legacy data/processed has no record
    with pytest.raises(DatasetMismatchError, match="no dataset.json"):
        check_record(path, SIM_INFO)


def _cfg(tmp: Path, dataset: str = "bristol_t1d") -> Config:
    return load_config(CONFIG, [f"dataset={dataset}", f"data.processed_dir={tmp}"])


def test_load_stitched_checks_ids_and_record(tmp_path) -> None:
    _write(tmp_path, ["s01"], None)
    with pytest.raises(DatasetMismatchError, match="patient ids"):
        pipeline.load_stitched(_cfg(tmp_path))
    with pytest.raises(DatasetMismatchError, match="no dataset.json"):
        pipeline.load_stitched(_cfg(tmp_path, "sim_t2dm"))
    _write(tmp_path, ["p01"], None)
    assert pipeline.load_stitched(_cfg(tmp_path))[schema.PATIENT_ID].tolist() == ["p01"]


# ------------------------------------------------------------------ prepare-data dispatch


def test_prepare_bristol_records_the_parquet(tmp_path, monkeypatch) -> None:
    frame = _frame(["p01", "p02"])
    frame.attrs["stitch_stats"] = []
    monkeypatch.setattr(pipeline, "load_raw", lambda *a, **kw: frame.copy())
    path = cli.prepare(_cfg(tmp_path))
    rec = json.loads((tmp_path / RECORD_NAME).read_text())
    assert rec["dataset"] == "bristol_t1d" and rec["kind"] == "bristol_raw"
    assert rec["parquet_sha256"] == sha256_file(path)
    assert rec["patients"] == ["p01", "p02"] and rec["rows"] == 2
    pipeline.load_stitched(_cfg(tmp_path))


def test_prepare_simulated_writes_cohort_and_record(tmp_path) -> None:
    cfg = load_config(
        CONFIG,
        [
            "dataset=sim_t2dm",
            f"data.processed_dir={tmp_path}",
            "sim.n_patients=3",
            "sim.days=2",
            "sim.knobs.intake_shortfall_p=0.1",
            "sim.knobs.rescue_delay_median_min=20",
            # the coverage gate at prepare-data needs the fixed split's patients in the cohort
            "split.val_patients=[s01]",
            "split.test_patients=[s02]",
        ],
    )
    with pytest.raises(ValueError, match="simulated"):
        pipeline.prepare_data(cfg)  # the pipeline never imports the simulator
    path = cli.prepare(cfg)
    assert path == tmp_path / "stitched.parquet"
    assert (tmp_path / "sim_metadata.json").exists()
    rec = json.loads((tmp_path / RECORD_NAME).read_text())
    assert rec["dataset"] == "sim_t2dm" and rec["kind"] == "simulator"
    assert rec["preset"] == "realistic" and rec["seed"] == cfg.sim.seed
    assert rec["n_patients"] == 3 and rec["days"] == 2
    assert rec["parquet_sha256"] == sha256_file(path)
    assert rec["patients"] == ["s01", "s02", "s03"]
    ids = pipeline.load_stitched(cfg)[schema.PATIENT_ID].unique().tolist()
    assert ids == ["s01", "s02", "s03"]
    gate = json.loads((tmp_path / "coverage_gate.json").read_text())
    assert gate["pass"] is False and rec["coverage_gate_pass"] is False  # 3 patients x 2 days
    assert gate["dataset"] == "Simulated T2DM (realistic, coverage gate failed)"
    unlabelled = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={"status": None})})
    with pytest.raises(DatasetMismatchError, match="coverage gate"):
        pipeline.load_stitched(unlabelled)
    with pytest.raises(CoverageStatusError, match="fails the coverage gate"):
        cli.prepare(unlabelled)


# ------------------------------------------------------------------ 4. absent patients


def test_split_list_naming_an_absent_sim_patient_raises() -> None:
    cfg = load_config(CONFIG, ["dataset=sim_t2dm"]).split
    with pytest.raises(ValueError, match="unknown patient"):
        assign_patients(["s01", "s02", "s03", "s04", "s05"], cfg, 0)  # no s06


# ------------------------------------------------------------------ 8. roots of another dataset


def _fold(cfg: Config, dataset: DatasetInfo) -> dict:
    return {"patient": "s06", "cfg": cfg.model_copy(update={"dataset": dataset})}


def test_gate_refuses_a_root_of_another_dataset(monkeypatch, tmp_path) -> None:
    cfg = load_config(CONFIG, ["dataset=sim_t2dm"])
    monkeypatch.setattr(cv, "_read_folds", lambda root: [_fold(cfg, BRISTOL)])
    with pytest.raises(DatasetMismatchError, match="gate root"):
        battery.consistency_gate(cfg, tmp_path, folds=["s06"])


def test_fixed_split_of_another_dataset_is_refused(tmp_path) -> None:
    cfg = load_config(CONFIG, ["dataset=sim_t2dm", f"run.artifacts_dir={tmp_path}"])
    run = cfg.run.run_dir
    run.mkdir(parents=True)
    snap = json.loads(load_config(CONFIG).model_dump_json())  # a BrisT1D run's snapshot
    (run / "config.yaml").write_text(yaml.safe_dump(snap))
    (run / "metrics.json").write_text(json.dumps({"model": cfg.model.name}))
    with pytest.raises(DatasetMismatchError, match="fixed-split run"):
        cv._fixed_split(cfg, 9)
