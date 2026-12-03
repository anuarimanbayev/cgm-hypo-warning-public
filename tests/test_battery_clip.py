"""Regressor predictions are clipped at 0 mg/dL in one place before any scoring.

Added 2026-11-10 after the untuned extended ``mlp_reg`` predicted negative glucose on a
real fold (the Clarke scorer refuses negative values). The clip must be a no-op on
non-negative predictions and its count must be recorded. Synthetic data only.
"""

from __future__ import annotations

import numpy as np

from cgm import battery
from cgm.data import schema
from cgm.labels import label_column, level_label_column
from tests.test_battery_cli import H, battery_cfg


def test_clip_is_a_no_op_on_non_negative_predictions() -> None:
    pred = np.array([0.0, 39.9, 70.0, 400.0])
    out, n, low = battery.clip_forecast(pred)
    np.testing.assert_array_equal(out, pred)
    assert n == 0 and low == 0.0


def test_clip_counts_and_reports_the_minimum_raw_prediction() -> None:
    out, n, low = battery.clip_forecast(np.array([-198.0, -0.5, 0.0, 85.0]))
    np.testing.assert_array_equal(out, [0.0, 0.0, 0.0, 85.0])
    assert n == 2 and low == -198.0


class Shifted:
    """Persistence minus 500 mg/dL on every third row: negative glucose on purpose."""

    def predict(self, X):
        g = X[schema.GLUCOSE].to_numpy(float).copy()
        g[::3] -= 500.0
        return g


class Persistence:
    def predict(self, X):
        return X[schema.GLUCOSE].to_numpy(float).copy()


def test_regressor_scoring_clips_before_clarke_and_counts(tmp_path) -> None:
    cfg = battery_cfg(tmp_path)
    prepared = battery.prepare_once(cfg)
    fc, splits = battery.fold_splits(prepared, cfg, "p05")
    ctx = battery._Ctx(
        cfg=fc,
        patient="p05",
        h=H,
        features=prepared.features,
        splits=splits,
        fold_dir=tmp_path / "fold",
        y0=label_column(H),
        y1=level_label_column(H, "l1"),
        y2=level_label_column(H, "l2"),
    )
    out, _, _ = battery._regressor_numbers(ctx, Shifted())  # no ValueError from Clarke
    n_held = int((ctx.rows.held[battery.EVAL_SET] == battery.UNSEEN).sum())
    assert out["n_pred_clipped"] == len(range(0, n_held, 3))
    assert out["n_pred_clipped_alarm"] == len(range(0, len(ctx.test), 3))
    assert out["min_raw_pred"] < 0
    assert out["n_pred_below_low"] >= out["n_pred_clipped"]  # clipped rows score as 0 mg/dL
    plain, _, _ = battery._regressor_numbers(ctx, Persistence())
    assert plain["n_pred_clipped"] == 0 and plain["n_pred_clipped_alarm"] == 0
    assert plain["min_raw_pred"] > 0
