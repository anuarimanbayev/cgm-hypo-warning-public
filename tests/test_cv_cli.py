"""``cgm cv``: argument parsing, the clinical-first printout, the per-patient plot and the
fold cache (trained only when the completion marker exists).

The folds come from the synthetic nine-patient fixture of tests/test_lopo.py; no real data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from cgm import cli, cv, pipeline
from cgm.config import Config
from cgm.eval import report
from tests.test_lopo import _e2e_cfg


def test_cv_arguments_parse() -> None:
    args = cli.build_parser().parse_args(
        [
            "cv",
            "--config",
            "c.yaml",
            "--override",
            "model.name=hgb",
            "--folds",
            "p05, p11",
            "--jobs",
            "3",
            "--retrain",
            "--baseline",
            "artifacts/all_hgb/lopo",
            "--baseline",
            "artifacts/all_gbt/lopo",
            "--ablation-pair",
            "artifacts/abl/lopo",
        ]
    )
    assert args.command == "cv"
    assert args.folds == ["p05", "p11"]
    assert args.jobs == 3
    assert args.retrain and not args.evaluate_only and not args.summarize_only
    assert args.baseline == [Path("artifacts/all_hgb/lopo"), Path("artifacts/all_gbt/lopo")]
    assert args.ablation_pair == Path("artifacts/abl/lopo")


def test_cv_defaults() -> None:
    args = cli.build_parser().parse_args(["cv"])
    assert (args.folds, args.jobs, args.baseline, args.ablation_pair) == (None, 1, [], None)


def test_cv_prints_the_report_clinical_first(tmp_path, capsys) -> None:
    cfg = _e2e_cfg(tmp_path)
    root = cv.run_cv(cfg, folds=["p04", "p05"])
    assert (root / cv.PLOT_NAME).stat().st_size > 0

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    assert cli.main(["cv", "--config", str(config), "--summarize-only"]) == 0
    out = capsys.readouterr().out
    sections = ["(1) per fold", "(2) threshold rule", "(3) default K", "(5) hypo levels"]
    positions = [out.index(s) for s in sections]
    assert positions == sorted(positions)
    assert "(4) ablation" not in out  # no --baseline
    assert out.index("sensitivity") < out.index("PR-AUC") < out.index("RMSE")

    summary = json.loads((root / "summary.json").read_text())
    folds = report.lopo_fold_table(summary)
    assert list(folds["fold"]) == ["p04", "p05"]
    assert folds["A+B<70 %"].notna().all()  # hgb_reg at the classifier's horizon
    thresholds = report.lopo_threshold_table(summary)
    assert list(thresholds["calibrated on"]) == ["8 later periods"] * 2
    families = [name for name, _, _ in report.lopo_default_k_tables(summary)]
    assert families == ["hgb", "hgb pooled"]  # gbt not run: no table


def _spy_train(monkeypatch) -> list[str]:
    calls: list[str] = []
    real = pipeline.train

    def spy(cfg):
        calls.append(cfg.split.lopo_test_patient)
        return real(cfg)

    monkeypatch.setattr(pipeline, "train", spy)
    return calls


def test_fold_with_a_model_but_no_completion_marker_is_retrained(tmp_path, monkeypatch) -> None:
    cfg = _e2e_cfg(tmp_path, models=["persistence"], weighted={})
    root = cv.run_cv(cfg, folds=["p05"], summarize=False)
    fold = root / "fold_p05"
    calls = _spy_train(monkeypatch)

    cv.run_cv(cfg, folds=["p05"], summarize=False)
    assert calls == []  # completed and same config: cached

    # a train killed after model.joblib, before train_report.json
    (fold / cv.TRAINED_MARKER).unlink()
    assert (fold / "model.joblib").exists() and (fold / "config.yaml").exists()
    cv.run_cv(cfg, folds=["p05"], summarize=False)
    assert calls == ["p05"]
    assert (fold / cv.TRAINED_MARKER).exists()


def test_an_interrupted_retrain_leaves_no_stale_marker(tmp_path, monkeypatch) -> None:
    cfg = _e2e_cfg(tmp_path, models=["persistence"], weighted={})
    root = cv.run_cv(cfg, folds=["p05"], summarize=False)
    fold = root / "fold_p05"

    class Killed(Exception):
        pass

    def killed(fold_cfg):
        (fold_cfg.run.run_dir / "model.joblib").write_bytes(b"partial")
        raise Killed

    monkeypatch.setattr(pipeline, "train", killed)
    with pytest.raises(Killed):
        cv.run_cv(cfg, folds=["p05"], retrain=True, summarize=False)
    assert not (fold / cv.TRAINED_MARKER).exists()  # the old run's marker is gone
    with pytest.raises(FileNotFoundError):
        cv.run_cv(cfg, folds=["p05"], evaluate_only=True, summarize=False)

    monkeypatch.undo()  # the real pipeline.train again
    calls = _spy_train(monkeypatch)
    cv.run_cv(cfg, folds=["p05"], summarize=False)
    assert calls == ["p05"]


# ------------------------------------------- fold cache vs battery: and lightgbm: (lgbm-cleanup)


def _snapshot(cfg, patient: str = "p05"):
    """A completed fold (snapshot + marker) for ``cfg``, without training anything."""
    fc = cv.fold_config(cfg, patient)
    run_dir = fc.run.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(fc.model_dump(mode="json")))
    (run_dir / cv.TRAINED_MARKER).write_text("{}")
    return run_dir


def _with(cfg, **top):
    raw = cfg.model_dump(mode="json")
    raw.update(top)
    return Config.model_validate(raw)


def test_same_config_ignores_the_battery_block(tmp_path) -> None:
    from tests.test_battery_cli import battery_cfg

    cfg = _e2e_cfg(tmp_path)
    assert cfg.battery is None
    run_dir = _snapshot(cfg)  # an old snapshot: no battery: block
    battery_block = battery_cfg(tmp_path / "b").model_dump(mode="json")["battery"]
    with_battery = _with(cfg, battery=battery_block)
    assert cv._same_config(run_dir, cv.fold_config(with_battery, "p05"))
    # and the other way round: a snapshot with battery: equals a config without it
    run_dir = _snapshot(with_battery)
    assert cv._same_config(run_dir, cv.fold_config(cfg, "p05"))


def test_same_config_still_sees_every_other_change(tmp_path) -> None:
    cfg = _e2e_cfg(tmp_path)
    run_dir = _snapshot(cfg)
    assert cv._same_config(run_dir, cv.fold_config(cfg, "p05"))
    raw = cfg.model_dump(mode="json")
    raw["features"]["time_of_day"] = not raw["features"]["time_of_day"]
    assert not cv._same_config(run_dir, cv.fold_config(Config.model_validate(raw), "p05"))
    # a fold trained before the lightgbm: block was not deterministic: it refits
    with_rt = _with(cfg, lightgbm={"num_threads": 2, "deterministic": True, "force_col_wise": True})
    assert not cv._same_config(run_dir, cv.fold_config(with_rt, "p05"))


def test_parallel_folds_refuse_more_threads_than_cpus(tmp_path, monkeypatch) -> None:
    cfg = _with(
        _e2e_cfg(tmp_path),
        lightgbm={"num_threads": 8, "deterministic": True, "force_col_wise": True},
    )
    monkeypatch.setattr(cv.os, "cpu_count", lambda: 24)
    spawned: list[int] = []
    monkeypatch.setattr(cv, "ProcessPoolExecutor", lambda *a, **k: spawned.append(1))
    with pytest.raises(ValueError, match="num_threads"):
        cv.run_cv(cfg, folds=["p05"], jobs=4, summarize=False)  # 4 x 8 = 32 > 24
    assert spawned == []


def test_one_job_warns_when_threads_exceed_cpus(tmp_path, monkeypatch, caplog) -> None:
    cfg = _with(
        _e2e_cfg(tmp_path, models=["persistence"], weighted={}),
        lightgbm={"num_threads": 8, "deterministic": True, "force_col_wise": True},
    )
    monkeypatch.setattr(cv.os, "cpu_count", lambda: 4)  # a 4-CPU laptop
    with caplog.at_level("WARNING", logger="cgm.cv"):
        root = cv.run_cv(cfg, folds=["p05"], jobs=1, summarize=False)
    assert (root / "fold_p05" / cv.TRAINED_MARKER).exists()
    assert any("num_threads" in r.getMessage() for r in caplog.records)
