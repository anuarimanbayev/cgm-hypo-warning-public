"""Synthetic LOPO fold folders for the demo-page tests (v2.0/public-demo).

Every value is drawn from a seeded generator; ids are simulated (``s..``). The layout mirrors
``artifacts/<run>/lopo/fold_<pid>/``: ``config.yaml`` (dataset block only), ``metrics.json``
(horizon and resolved threshold), ``fold.json`` and ``predictions.parquet``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cgm.app_runs import dataset_config

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
PATIENT = "s02"
N = 600  # about two days at 5 min


def sim_dataset_block() -> dict:
    return dataset_config(CONFIG, "sim_t2dm").dataset.model_dump()


def predictions(patient: str = PATIENT, seed: int = 0, n: int = N) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01 06:00", tz="UTC")
    ts = start + pd.to_timedelta(np.arange(n) * 5, unit="min")
    ts = ts.delete(range(200, 212))  # a one-hour gap: no reading
    m = len(ts)
    minutes = (ts - start.normalize()).total_seconds().astype(int) // 60
    glucose = 140 + 60 * np.sin(np.arange(m) / 40) + rng.normal(0, 4, m)
    insulin = np.where(rng.random(m) < 0.03, rng.uniform(0.5, 6, m), 0.0)
    carbs = np.where(rng.random(m) < 0.02, rng.uniform(10, 70, m), np.nan)
    own = pd.DataFrame(
        {
            "patient_id": patient,
            "ts_utc": ts,
            "day_index": minutes // 1440,
            "segment_id": 0,
            "time_of_day_min": minutes % 1440,
            "sampling_min": 5,
            "glucose_mgdl": glucose,
            "insulin_units": insulin,
            "carbs_g": carbs,
            "split": "test",
            "period": "test",
            "eval_set": "unseen_patients",
            "label": (glucose < 90).astype(float),
            "p_raw": rng.random(m),
            "p_cal": rng.random(m) ** 3,
        }
    )
    other = own.head(50).assign(patient_id="s05", eval_set="calibration_val")
    return pd.concat([other, own], ignore_index=True)


def make_fold(
    root: Path,
    horizon: int,
    patient: str = PATIENT,
    dataset: dict | None = None,
    preds: pd.DataFrame | None = None,
    threshold: float = 0.3,
    seed: int = 0,
) -> Path:
    """``root/lopo/fold_<patient>``; ``dataset=None`` writes the simulated block, ``{}`` none."""
    fold = root / "lopo" / f"fold_{patient}"
    fold.mkdir(parents=True)
    block = sim_dataset_block() if dataset is None else dataset
    snap = {"run": {"name": f"{root.name}/lopo/fold_{patient}"}}
    if block:
        snap["dataset"] = block
    (fold / "config.yaml").write_text(yaml.safe_dump(snap))
    metrics = {
        "horizon_min": horizon,
        "clinical": {
            "alarm": {"classifier": {"threshold": {"value": threshold, "source": "rule"}}}
        },
    }
    (fold / "metrics.json").write_text(json.dumps(metrics))
    (fold / "fold.json").write_text(json.dumps({"patient": patient, "arm": "later_period"}))
    frame = predictions(patient, seed) if preds is None else preds
    frame.to_parquet(fold / "predictions.parquet", index=False)
    return fold


def forecast_frame(preds: pd.DataFrame, patient: str = PATIENT) -> pd.DataFrame:
    """What ``fold_forecast`` returns: one row per held-out reading, pred_30 / pred_60."""
    own = preds[(preds["patient_id"] == patient) & (preds["eval_set"] == "unseen_patients")]
    rng = np.random.default_rng(7)
    out = own[["ts_utc"]].copy()
    out["pred_30"] = own["glucose_mgdl"].to_numpy() + rng.normal(0, 9, len(own))
    out["pred_60"] = own["glucose_mgdl"].to_numpy() + rng.normal(0, 15, len(own))
    out.loc[out.index[-6:], "pred_30"] = np.nan  # no target at t + h: no forecast row
    out.loc[out.index[-12:], "pred_60"] = np.nan
    return out.reset_index(drop=True)


def gate(patient: str = PATIENT) -> dict:
    counts = {f"s0{k}": 0 for k in range(1, 10)}
    counts[patient] = 5
    return {"plasma": {"confirmed_per_patient": counts}, "pass": False}
