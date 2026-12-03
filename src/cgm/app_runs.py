"""Which dataset and run the Streamlit app shows, and how it labels them (v2.0/dataset-option).

Kept out of ``app/streamlit_app.py`` so it can be tested without Streamlit.

- The sidebar lists the config's ``datasets:`` entries; the public view
  (``CGM_APP_PUBLIC=1``) lists only ``public: true`` (synthetic) ones.
- The banner comes from the **run's own config snapshot**, not from the selector, so a run
  folder typed by hand is still labelled by what it was trained on.
- The public view refuses a run whose snapshot dataset is not public.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from cgm.config import Config, DatasetInfo, load_config

PUBLIC_ENV = "CGM_APP_PUBLIC"


class NotPublicError(ValueError):
    """The public app view was pointed at a run on non-public (real) data."""


def public_view(env: dict[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get(PUBLIC_ENV, "") == "1"


def dataset_names(config_path: str | Path, public: bool) -> list[str]:
    """Selectable entries in config order; the default (config ``dataset:``) first if listed."""
    raw = yaml.safe_load(Path(config_path).read_text()) or {}
    entries = raw.get("datasets") or {}
    names = [n for n, e in entries.items() if not public or (e or {}).get("public") is True]
    default = raw.get("dataset")
    if default in names:
        names.remove(default)
        names.insert(0, default)
    return names


def dataset_config(config_path: str | Path, name: str) -> Config:
    return load_config(config_path, [f"dataset={name}"])


def run_dataset(run_dir: str | Path) -> DatasetInfo:
    """The dataset recorded in a run's ``config.yaml`` snapshot (BrisT1D if it has none)."""
    snap = yaml.safe_load((Path(run_dir) / "config.yaml").read_text()) or {}
    return DatasetInfo.model_validate(snap.get("dataset") or {})


def banner(info: DatasetInfo) -> str | None:
    """Shown on every page for simulated runs; None for real data."""
    if not info.simulated:
        return None
    return f"{info.display}: simulated data. It validates the pipeline, not clinical skill."


def check_public(info: DatasetInfo, public: bool) -> None:
    if public and not info.public:
        raise NotPublicError(
            f"this run was trained on {info.display}, which is not public; "
            "the public view shows synthetic data only"
        )
