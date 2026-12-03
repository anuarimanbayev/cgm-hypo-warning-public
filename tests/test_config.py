from __future__ import annotations

import pytest

from cgm.config import Config, load_config
from cgm.models.registry import MODELS
from tests.conftest import REPO_ROOT


def test_repo_config_loads(config: Config) -> None:
    assert config.model.name in MODELS
    assert config.labels.hypo_threshold_mgdl == 70
    assert config.labels.horizons_min == [30, 60]


def test_override_changes_model_name() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml", ["model.name=lstm"])
    assert cfg.model.name == "lstm"
    assert "hidden_size" in cfg.model.active_params


def test_override_parses_yaml_values() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml", ["labels.horizons_min=[15, 60]"])
    assert cfg.labels.horizons_min == [15, 60]


def test_model_horizon_must_be_labelled() -> None:
    with pytest.raises(ValueError, match="horizon"):
        load_config(REPO_ROOT / "config.yaml", ["labels.horizons_min=[15, 45]"])


def test_zero_or_negative_lag_is_rejected() -> None:
    # Rule 2: lag features must be strictly in the past.
    with pytest.raises(ValueError, match="past-only"):
        load_config(REPO_ROOT / "config.yaml", ["features.lag_steps=[0, 1]"])


def test_patient_fracs_must_leave_train() -> None:
    with pytest.raises(ValueError):
        load_config(
            REPO_ROOT / "config.yaml",
            ["split.val_patient_frac=0.5", "split.test_patient_frac=0.5"],
        )


def test_an_old_snapshot_with_removed_fields_still_validates(config: Config) -> None:
    """features.history_minutes was removed in v1.1/lgbm-cleanup; old artifact snapshots that
    still carry it must load (pydantic ignores unknown keys; no model forbids extras)."""
    raw = config.model_dump(mode="json")
    raw["features"]["history_minutes"] = 120
    assert Config.model_validate(raw).features == config.features
