"""Class-imbalance reporting (rule 4): prevalence, PR-AUC, Brier, calibration curve."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def prevalence(y: np.ndarray) -> float:
    y = np.asarray(y, float)
    return float(np.mean(y)) if len(y) else float("nan")


def calibration_bins(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Quantile bins of predicted probability with observed rate, for a reliability plot."""
    y_true, p = np.asarray(y_true, float), np.asarray(p, float)
    if len(p) == 0:
        return []
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    bins = []
    for b in range(max(len(edges) - 1, 1)):
        m = idx == b
        if m.any():
            bins.append(
                {
                    "mean_predicted": float(p[m].mean()),
                    "observed_rate": float(y_true[m].mean()),
                    "count": int(m.sum()),
                }
            )
    return bins


def imbalance_report(y_true: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Prevalence, counts, PR-AUC, ROC-AUC, Brier score and calibration bins."""
    y_true, p = np.asarray(y_true, int), np.asarray(p, float)
    n_pos = int(y_true.sum())
    report: dict[str, Any] = {
        "n": int(len(y_true)),
        "n_positive": n_pos,
        "prevalence": prevalence(y_true),
        "pr_auc": float("nan"),
        "roc_auc": float("nan"),
        "brier": float("nan"),
        "brier_baseline": float("nan"),  # predicting the prevalence everywhere
        "calibration_bins": [],
    }
    if len(y_true) == 0:
        return report
    report["brier"] = float(brier_score_loss(y_true, p))
    report["brier_baseline"] = float(np.mean((y_true - y_true.mean()) ** 2))
    report["calibration_bins"] = calibration_bins(y_true, p)
    if 0 < n_pos < len(y_true):
        report["pr_auc"] = float(average_precision_score(y_true, p))
        report["roc_auc"] = float(roc_auc_score(y_true, p))
    return report
