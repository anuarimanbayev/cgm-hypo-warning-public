"""Dataset selection and labelling for the Streamlit app (cgm.app_runs). No Streamlit needed."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cgm import app_runs
from cgm.config import DatasetInfo

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def test_selector_lists_every_dataset_default_first() -> None:
    # v2.1/brist1d-open adds the two BrisT1D-Open entries (private, after the existing ones)
    assert app_runs.dataset_names(CONFIG, public=False) == [
        "bristol_t1d",
        "sim_t2dm",
        "bristol_open",
        "bristol_open_all",
    ]


def test_public_view_lists_synthetic_datasets_only() -> None:
    assert app_runs.dataset_names(CONFIG, public=True) == ["sim_t2dm"]
    assert app_runs.public_view({"CGM_APP_PUBLIC": "1"})
    assert not app_runs.public_view({})


def test_selector_resolves_the_dataset_run_folder() -> None:
    cfg = app_runs.dataset_config(CONFIG, "sim_t2dm")
    assert cfg.run.run_dir.parent == Path("artifacts/sim_t2dm")
    assert app_runs.dataset_config(CONFIG, "bristol_t1d").run.run_dir.parent == Path("artifacts")


def _run(tmp_path: Path, dataset: dict | None) -> Path:
    snap = {"run": {"name": "x"}} | ({"dataset": dataset} if dataset is not None else {})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(snap))
    return tmp_path


def test_banner_follows_the_run_snapshot_not_the_selector(tmp_path) -> None:
    sim = app_runs.dataset_config(CONFIG, "sim_t2dm").dataset
    info = app_runs.run_dataset(_run(tmp_path, sim.model_dump()))
    assert info == sim
    assert app_runs.banner(info) == (
        "Simulated T2DM (realistic, coverage gate failed): simulated data. It validates the "
        "pipeline, not clinical skill."
    )
    app_runs.check_public(info, public=True)


def test_public_view_refuses_a_real_data_run(tmp_path) -> None:
    info = app_runs.run_dataset(_run(tmp_path, None))  # pre-dataset snapshot = BrisT1D
    assert info == DatasetInfo() and app_runs.banner(info) is None
    app_runs.check_public(info, public=False)
    with pytest.raises(app_runs.NotPublicError, match="synthetic data only"):
        app_runs.check_public(info, public=True)
