"""`dataset` as a config option (v2.0/dataset-option): resolution, overrides, snapshots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cgm import battery, cv
from cgm.config import Config, DatasetInfo, load_config, resolve_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "config.yaml"
PRE = Path(__file__).resolve().parent / "data" / "resolved_config_bristol_pre_dataset.json"
SIM = ["dataset=sim_t2dm"]


def _dump(cfg: Config) -> dict:
    return cfg.model_dump(mode="json")


def test_default_is_bristol_and_resolves_as_before() -> None:
    """Every block a BrisT1D run reads equals the resolved config from before the switch."""
    cfg = load_config(CONFIG)
    assert cfg.dataset == DatasetInfo()
    d = _dump(cfg)
    d.pop("dataset"), d.pop("sim")
    assert d == json.loads(PRE.read_text())


def test_dataset_info_defaults_are_the_bristol_entry() -> None:
    raw = yaml.safe_load(CONFIG.read_text())
    entry = raw["datasets"]["bristol_t1d"]
    info = DatasetInfo()
    assert raw["dataset"] == info.name == "bristol_t1d"
    assert (entry["kind"], entry["label"], entry["public"], entry["id_prefix"]) == (
        info.kind,
        info.label,
        info.public,
        info.id_prefix,
    )


def test_sim_entry_resolves() -> None:
    cfg = load_config(CONFIG, SIM)
    assert cfg.dataset.name == "sim_t2dm" and cfg.dataset.simulated
    assert cfg.dataset.public and cfg.dataset.id_prefix == "s"
    assert cfg.dataset.preset == cfg.sim.preset == "realistic"
    assert cfg.dataset.status == "coverage gate failed"  # Part B outcome (results doc)
    assert cfg.dataset.display == "Simulated T2DM (realistic, coverage gate failed)"
    assert cfg.run.run_dir == Path("artifacts/sim_t2dm") / cfg.run.name
    assert cfg.data.stitched_path == Path("data/sim/t2dm_realistic/stitched.parquet")
    assert cfg.split.val_patients == ["s03"] and cfg.split.test_patients == ["s04", "s06"]
    assert cfg.battery.gate.fold == "s06"
    assert cfg.split.time_holdout_frac == load_config(CONFIG).split.time_holdout_frac


def test_every_entry_sets_its_gate_fold() -> None:
    raw = yaml.safe_load(CONFIG.read_text())
    for name, entry in raw["datasets"].items():
        assert entry["battery"]["gate"]["fold"], name


def test_sim_gate_has_60_min_classifier_roots_only() -> None:
    gate = load_config(CONFIG, SIM).battery.gate
    assert {h for by_h in gate.classifier_roots.values() for h in by_h} == {60}


def test_gate_with_60_min_roots_checks_60_only(monkeypatch, tmp_path) -> None:
    cfg = load_config(CONFIG, SIM)
    assert cfg.battery.horizons_min == [30, 60]
    monkeypatch.setattr(cv, "_read_folds", lambda root: [])
    cfg = cfg.model_copy(
        update={
            "battery": cfg.battery.model_copy(
                update={"gate": cfg.battery.gate.model_copy(update={"regressor_root": None})}
            )
        }
    )
    result = battery.consistency_gate(cfg, tmp_path, folds=["s06"])
    assert {(r["head"], r["horizon_min"]) for r in result["rows"]} == {("hgb", 60), ("gbt", 60)}


def test_explicit_override_on_a_resolved_key_wins_in_any_order() -> None:
    for overrides in (
        ["dataset=sim_t2dm", "data.processed_dir=elsewhere"],
        ["data.processed_dir=elsewhere", "dataset=sim_t2dm"],
    ):
        cfg = load_config(CONFIG, overrides)
        assert cfg.dataset.name == "sim_t2dm"
        assert cfg.data.processed_dir == Path("elsewhere")
    cfg = load_config(CONFIG, ["dataset=sim_t2dm", "split.val_patients=[s05]"])
    assert cfg.split.val_patients == ["s05"]
    cfg = load_config(CONFIG, ["run.artifacts_dir=tmp_art"])
    assert cfg.run.artifacts_dir == Path("tmp_art") and cfg.dataset.name == "bristol_t1d"


def test_preset_override_is_recorded() -> None:
    cfg = load_config(CONFIG, ["dataset=sim_t2dm", "sim.preset=enriched"])
    assert cfg.dataset.preset == "enriched"


def test_unknown_dataset_or_entry_key_raises() -> None:
    with pytest.raises(ValueError, match="not in datasets"):
        load_config(CONFIG, ["dataset=nope"])
    raw = yaml.safe_load(CONFIG.read_text())
    raw["datasets"]["sim_t2dm"]["model"] = {"name": "hgb"}
    with pytest.raises(ValueError, match="unknown keys"):
        resolve_dataset(raw)


def test_a_named_dataset_needs_a_datasets_block() -> None:
    with pytest.raises(ValueError, match="no datasets"):
        resolve_dataset({"dataset": "sim_t2dm", "run": {"name": "x"}})


def test_snapshot_records_dataset_and_round_trips() -> None:
    cfg = load_config(CONFIG, SIM)
    snap = yaml.safe_load(yaml.safe_dump(json.loads(cfg.model_dump_json())))
    assert snap["dataset"]["name"] == "sim_t2dm" and "datasets" not in snap
    assert Config.model_validate(snap) == cfg


def test_old_snapshot_without_dataset_loads_as_bristol() -> None:
    snap = json.loads(load_config(CONFIG).model_dump_json())
    snap.pop("dataset")
    old = Config.model_validate(snap)
    assert old.dataset == DatasetInfo()
    assert old == load_config(CONFIG)  # cv._same_config still reuses a cached fold


def test_a_fold_cached_for_another_dataset_is_not_reused(tmp_path) -> None:
    bristol = load_config(CONFIG)
    other = bristol.model_copy(update={"dataset": DatasetInfo(name="x", label="x")})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(json.loads(other.model_dump_json())))
    (tmp_path / cv.TRAINED_MARKER).write_text("{}")
    assert not cv._same_config(tmp_path, bristol)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(json.loads(bristol.model_dump_json())))
    assert cv._same_config(tmp_path, bristol)


def test_simulated_dataset_must_name_its_preset() -> None:
    snap = json.loads(load_config(CONFIG, SIM).model_dump_json())
    snap["dataset"]["preset"] = "enriched"
    with pytest.raises(ValueError, match="preset"):
        Config.model_validate(snap)
    snap = json.loads(load_config(CONFIG).model_dump_json())
    snap["dataset"]["preset"] = "realistic"
    with pytest.raises(ValueError, match="preset"):
        Config.model_validate(snap)
