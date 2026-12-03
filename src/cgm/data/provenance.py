"""Which dataset a stitched parquet came from (v2.0/dataset-option, plan section 5).

``prepare-data`` writes ``dataset.json`` next to ``stitched.parquet``: the dataset name and
kind, the parquet's sha256 and, for simulated data, preset, seed and cohort size. Every stage
that loads the parquet (``pipeline.load_stitched``) checks that the patient ids carry the
selected dataset's prefix and that the record names that dataset and still matches the bytes.
A BrisT1D (Kaggle) folder without a record (written before this item) is accepted; a simulated
or BrisT1D-Open one is not.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from cgm.config import GATE_FAILED_STATUS, DatasetInfo
from cgm.data import schema

RECORD_NAME = "dataset.json"


class DatasetMismatchError(ValueError):
    """Data, a record or a run root does not belong to the selected dataset."""


def id_pattern(prefix: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(prefix)}\d{{2}}$")


def bad_ids(ids: list[str], info: DatasetInfo) -> list[str]:
    pat = id_pattern(info.id_prefix)
    return sorted({str(i) for i in ids if not pat.match(str(i))})


def check_ids(df: pd.DataFrame, info: DatasetInfo) -> None:
    bad = bad_ids(df[schema.PATIENT_ID].unique().tolist(), info)
    if bad:
        raise DatasetMismatchError(
            f"patient ids {bad} do not belong to dataset {info.name!r} "
            f"(ids must be {info.id_prefix}NN)"
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_record(path: Path, info: DatasetInfo, extra: dict[str, Any]) -> dict[str, Any]:
    """Write ``dataset.json`` next to the parquet at ``path``; return the record."""
    df = pd.read_parquet(path, columns=[schema.PATIENT_ID])
    record = {
        "dataset": info.name,
        "kind": info.kind,
        "label": info.display,
        **extra,
        "rows": int(len(df)),
        "patients": sorted(df[schema.PATIENT_ID].unique().tolist()),
        "parquet_sha256": sha256_file(path),
    }
    (path.parent / RECORD_NAME).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def check_record(path: Path, info: DatasetInfo) -> None:
    rec_path = path.parent / RECORD_NAME
    if not rec_path.exists():
        if info.kind != "bristol_raw":
            raise DatasetMismatchError(
                f"{path.parent} has no dataset.json: run `cgm prepare-data` for {info.name!r}"
            )
        return
    rec = json.loads(rec_path.read_text())
    if rec.get("dataset") != info.name:
        raise DatasetMismatchError(
            f"{path} was recorded as dataset {rec.get('dataset')!r}, not {info.name!r}"
        )
    if rec.get("parquet_sha256") != sha256_file(path):
        raise DatasetMismatchError(f"{path}: sha256 differs from its dataset.json record")
    if rec.get("coverage_gate_pass") is False and info.status != GATE_FAILED_STATUS:
        raise DatasetMismatchError(
            f"{path} failed the coverage gate at prepare-data, but dataset {info.name!r} is not "
            f"labelled {GATE_FAILED_STATUS!r}"
        )


def check_run_dataset(cfg_dataset: DatasetInfo, run_dataset: DatasetInfo, what: str) -> None:
    if run_dataset.name != cfg_dataset.name:
        raise DatasetMismatchError(
            f"{what} belongs to dataset {run_dataset.name!r}, not {cfg_dataset.name!r}"
        )
