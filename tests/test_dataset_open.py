"""BrisT1D-Open as a dataset (v2.1/brist1d-open step 3): config entries, the --overlay file
that carries the git-ignored bridge, prepare-data dispatch and its provenance record.
Synthetic files only."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cgm import cli, pipeline
from cgm.config import DATASET_KINDS, load_config
from cgm.data import schema
from cgm.data.provenance import DatasetMismatchError, check_record

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "config.yaml"
ALL_OPEN = [
    f"b{n:02d}" for n in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23, 24)
]


def test_headline_entry_is_the_preregistered_cohort() -> None:
    cfg = load_config(CONFIG, ["dataset=bristol_open"])
    d = cfg.dataset
    assert (d.kind, d.id_prefix, d.public, d.simulated) == ("bristol_open", "b", False, False)
    assert not d.synthetic_timestamps
    # amendment A4: insulin coverage >= 50 %, i.e. all 20 but b07 and b17
    assert cfg.data.patients == [p for p in ALL_OPEN if p not in ("b07", "b17")]
    assert cfg.run.run_dir.parent == Path("artifacts/bristol_open")
    assert cfg.data.stitched_path == Path("data/processed/bristol_open/stitched.parquet")
    assert cfg.battery.gate.fold == "b05"
    assert d.spans is None


def test_sensitivity_entry_is_all_20_and_labelled() -> None:
    cfg = load_config(CONFIG, ["dataset=bristol_open_all"])
    assert cfg.data.patients is None
    assert cfg.dataset.display == "BrisT1D-Open (T1D) (all 20, sensitivity)"
    assert cfg.run.run_dir.parent == Path("artifacts/bristol_open_all")
    assert (
        cfg.data.processed_dir != load_config(CONFIG, ["dataset=bristol_open"]).data.processed_dir
    )


def test_every_kind_states_whether_its_timestamps_are_synthetic() -> None:
    assert set(DATASET_KINDS) == set(schema.TIMESTAMPS_ARE_SYNTHETIC_BY_KIND)
    assert load_config(CONFIG).dataset.synthetic_timestamps
    assert load_config(CONFIG, ["dataset=sim_t2dm"]).dataset.synthetic_timestamps


def _overlay(tmp: Path, entry: dict, extra: dict | None = None) -> Path:
    path = tmp / "bridge.yaml"
    path.write_text(yaml.safe_dump({"datasets": {"bridge_x": entry}, **(extra or {})}))
    return path


BRIDGE = {
    "kind": "bristol_open",
    "label": "BrisT1D-Open bridge (T1D)",
    "public": False,
    "id_prefix": "b",
    "spans": {"b90": [[0.5, 1.0]]},
    "data": {"patients": ["b90"], "processed_dir": "x/bridge"},
    "run": {"artifacts_dir": "x/art"},
    "battery": {"gate": {"fold": "b90"}},
}


def test_overlay_adds_a_dataset_entry(tmp_path: Path) -> None:
    ov = _overlay(tmp_path, BRIDGE)
    cfg = load_config(CONFIG, ["dataset=bridge_x"], [ov])
    assert cfg.dataset.name == "bridge_x" and cfg.dataset.spans == {"b90": [[0.5, 1.0]]}
    assert cfg.data.patients == ["b90"] and cfg.run.artifacts_dir == Path("x/art")
    # the overlay changes nothing else: the default dataset resolves exactly as without it
    assert load_config(CONFIG, overlays=[ov]) == load_config(CONFIG)


def test_overlay_may_only_carry_dataset_entries(tmp_path: Path) -> None:
    ov = _overlay(tmp_path, BRIDGE, {"split": {"val_patients": ["b90"]}})
    with pytest.raises(ValueError, match="overlay"):
        load_config(CONFIG, overlays=[ov])


# ------------------------------------------------------------------- prepare-data


def _raw(root: Path) -> Path:
    d = root / "raw" / "doi" / "device_data" / "processed_state"
    d.mkdir(parents=True)
    t = pd.date_range("2001-01-10 00:02", "2001-01-11 23:57", freq="5min")
    df = pd.DataFrame({c: None for c in schema.OPEN_COLUMNS}, index=range(len(t)))
    df["timestamp"] = t.strftime("%Y-%m-%d %H:%M:%S")
    df["bg"], df["device"] = 6.0, "CGM"
    df.to_csv(d / "P90.csv", index=False)
    return root / "raw"


def _cfg_overrides(tmp: Path, raw: Path) -> list[str]:
    return [
        f"data.raw_dir={raw}",
        f"data.processed_dir={tmp / 'proc'}",
        "data.patients=null",
        "split.val_patients=null",
        "split.test_patients=null",
        "battery.gate.fold=b90",
    ]


def test_prepare_data_reads_open_files_and_records_them(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    cfg = load_config(CONFIG, ["dataset=bristol_open", *_cfg_overrides(tmp_path, raw)])
    path = pipeline.prepare_data(cfg)
    rec = json.loads((path.parent / "dataset.json").read_text())
    assert rec["dataset"] == "bristol_open" and rec["kind"] == "bristol_open"
    assert rec["patients"] == ["b90"]
    stats = json.loads((path.parent / "load_stats.json").read_text())
    assert stats[0]["patient"] == "b90" and stats[0]["sampling_min"] == 5
    df = pipeline.load_stitched(cfg)
    assert list(df.columns) == schema.CANONICAL_COLUMNS and str(df[schema.TIMESTAMP].dt.tz) == "UTC"


def test_open_folder_without_a_record_is_refused(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    cfg = load_config(CONFIG, ["dataset=bristol_open", *_cfg_overrides(tmp_path, raw)])
    path = pipeline.prepare_data(cfg)
    (path.parent / "dataset.json").unlink()
    with pytest.raises(DatasetMismatchError, match="dataset.json"):
        check_record(path, cfg.dataset)


def test_cli_prepare_with_an_overlay_applies_the_spans(tmp_path: Path) -> None:
    raw = _raw(tmp_path)
    entry = {**BRIDGE, "data": {"raw_dir": str(raw), "processed_dir": str(tmp_path / "bridge")}}
    ov = _overlay(tmp_path, entry)
    assert cli.main(["prepare-data", "--overlay", str(ov), "--override", "dataset=bridge_x"]) == 0
    df = pd.read_parquet(tmp_path / "bridge" / "stitched.parquet")
    t = df[schema.TIMESTAMP]
    assert t.min() == pd.Timestamp("2001-01-10 12:00", tz="UTC")
    assert t.max() == pd.Timestamp("2001-01-10 23:55", tz="UTC")
