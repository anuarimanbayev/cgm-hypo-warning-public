"""Quantile HGB (``qhgb_reg``) and P(glucose(t + h) < x) read off a quantile grid.

``qhgb_reg`` is ``hgb_reg`` with the pinball loss: one model per quantile level (the level
is ``params["quantile"]``), so the tree learner is held fixed and only the loss changes.

:func:`quantile_cdf_at` turns one row of grid predictions into F(x):

1. sort each row (rearrangement: never worsens pinball loss, removes crossing);
2. enforce a minimum gap between adjacent sorted values (strictly increasing CDF);
3. inside [q_first, q_last]: linear interpolation of tau against q;
4. below q_first: tau_1 * exp(-s_lo * (q_1 - x) / tau_1), s_lo = (tau_2 - tau_1) /
   (q_2 - q_1), continuous with the matching slope at the knot and > 0 (rows deep in the
   tail stay ranked);
5. above q_last: 1 - (1 - tau_K) * exp(-s_hi * (x - q_K) / (1 - tau_K)), s_hi =
   (tau_K - tau_{K-1}) / (q_K - q_{K-1}).

Specified by tests/test_quantile_cdf.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cgm.models.hgb import HGBRegModel


class QuantileHGBRegModel(HGBRegModel):
    name = "qhgb_reg"

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42) -> None:
        params = dict(params or {})
        if "quantile" not in params:
            raise ValueError("qhgb_reg needs params['quantile'] (one model per level)")
        params["loss"] = "quantile"  # pinball loss; everything else is hgb_reg's
        super().__init__(params, seed)


def rearrange(preds: np.ndarray, min_gap: float = 1.0) -> np.ndarray:
    """Rows sorted ascending, each value at least ``min_gap`` above its left neighbour."""
    q = np.sort(np.atleast_2d(np.asarray(preds, dtype=float)), axis=1)
    k = q.shape[1]
    steps = np.arange(k) * float(min_gap)
    # q_j >= q_{j-1} + gap for every j  <=>  (q_j - j * gap) is non-decreasing
    return np.maximum.accumulate(q - steps, axis=1) + steps


def quantile_cdf_at(
    preds: np.ndarray, levels: Sequence[float], x: float | np.ndarray, min_gap: float = 1.0
) -> np.ndarray:
    """F(x) per row from (n, K) predictions at increasing ``levels``; see the module doc."""
    q = rearrange(preds, min_gap)
    tau = np.asarray(levels, dtype=float)
    n, k = q.shape
    if k != len(tau) or k < 2:
        raise ValueError(f"{k} prediction columns for {len(tau)} levels")
    x = np.broadcast_to(np.asarray(x, dtype=float), (n,)).astype(float)
    out = np.empty(n)
    lo, hi = x < q[:, 0], x > q[:, -1]
    mid = ~(lo | hi)
    s_lo = (tau[1] - tau[0]) / (q[:, 1] - q[:, 0])
    s_hi = (tau[-1] - tau[-2]) / (q[:, -1] - q[:, -2])
    out[lo] = tau[0] * np.exp(-s_lo[lo] * (q[lo, 0] - x[lo]) / tau[0])
    out[hi] = 1 - (1 - tau[-1]) * np.exp(-s_hi[hi] * (x[hi] - q[hi, -1]) / (1 - tau[-1]))
    if mid.any():
        qm, xm = q[mid], x[mid]
        j = np.clip((qm <= xm[:, None]).sum(axis=1) - 1, 0, k - 2)  # segment [q_j, q_j+1]
        rows = np.arange(len(xm))
        q0, q1 = qm[rows, j], qm[rows, j + 1]
        out[mid] = tau[j] + (tau[j + 1] - tau[j]) * (xm - q0) / (q1 - q0)
    return out
