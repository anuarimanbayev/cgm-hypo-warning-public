"""Synthetic CGM fixtures. Tests never need the real BrisT1D data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm.config import Config, load_config
from cgm.data import schema

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config() -> Config:
    return load_config(REPO_ROOT / "config.yaml")


@pytest.fixture
def synthetic_cgm() -> pd.DataFrame:
    """Three patients, 6 hours each at 5-min resolution, tz-aware UTC, with one hypo dip each.

    Uses canonical column names from cgm.data.schema so tests do not depend on raw names.
    """
    rng = np.random.default_rng(0)
    frames = []
    for pid in ("p01", "p02", "p03"):
        n = 72
        ts = pd.date_range("2024-01-01 00:00", periods=n, freq="5min", tz="UTC")
        glucose = 140 + 20 * np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 3, n)
        glucose[40:46] = 62  # a hypo episode
        insulin = np.zeros(n)
        insulin[[10, 50]] = [4.0, 2.5]
        carbs = np.zeros(n)
        carbs[[12, 52]] = [45.0, 20.0]
        frames.append(
            pd.DataFrame(
                {
                    schema.PATIENT_ID: pid,
                    schema.TIMESTAMP: ts,
                    schema.GLUCOSE: glucose,
                    schema.INSULIN: insulin,
                    schema.CARBS: carbs,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
