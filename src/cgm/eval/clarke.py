"""Clarke Error Grid zone scorer (rule 6; spec in ``tests/test_clarke.py``).

Convention: Clarke et al. 1987, conventional implementation. x = reference (measured CGM
glucose), y = prediction, both mg/dL. Zones are checked in the order A, E, C, D, else B;
the order decides points that satisfy more than one rule. Boundaries are in exact integer
form so floating point cannot move a point across a line:

    A: (x <= 70 and y <= 70) or (4x <= 5y <= 6x)
    E: (x <= 70 and y >= 180) or (x >= 180 and y <= 70)
    C: (70 <= x <= 290 and y >= x + 110) or (130 <= x <= 180 and 5y <= 7x - 910)
    D: (x >= 240 and 70 <= y <= 180) or (3x <= 175 and 70 <= y <= 180)
       or (3x >= 175 and x <= 70 and 5y >= 6x)

Integer inputs are scored exactly. Non-integer inputs go through float products such as
4x and 5y, which can round for values with many decimals; converted mmol/L data (x18) is
non-integer anyway, so exact-on-line ties are rare in practice and inputs are not rescaled.

Validation raises ValueError, in this order: non-1-D input, length mismatch (no
broadcasting), empty input, NaN or inf, negative values, median of ref below 30 mg/dL.
0 mg/dL is allowed and there is no upper cap. The units check runs on ref only: a real
CGM cannot have a median below 30 mg/dL, while a single low prediction such as (150, 25)
is a legitimate zone C point. Mixed units are caught at the pipeline level, not here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ZONES = ("A", "B", "C", "D", "E")


def _as_pair(ref: Any, pred: Any) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(ref, float), np.asarray(pred, float)
    if x.ndim > 1 or y.ndim > 1:
        raise ValueError("inputs must be scalars or 1-D arrays")
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    if len(x) != len(y):
        raise ValueError(f"length mismatch: ref has {len(x)} values, pred has {len(y)}")
    if len(x) == 0:
        raise ValueError("empty input")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("NaN or inf in input; values must be finite")
    if (x < 0).any() or (y < 0).any():
        raise ValueError("negative glucose value in input")
    if np.median(x) < 30:
        raise ValueError("ref median is below 30 mg/dL; input is likely mmol/L")
    return x, y


def clarke_zone(ref: Any, pred: Any) -> np.ndarray:
    """Zone letter 'A'..'E' per (reference, predicted) pair, mg/dL; always 1-D."""
    x, y = _as_pair(ref, pred)
    a = ((x <= 70) & (y <= 70)) | ((4 * x <= 5 * y) & (5 * y <= 6 * x))
    e = ((x <= 70) & (y >= 180)) | ((x >= 180) & (y <= 70))
    c = ((x >= 70) & (x <= 290) & (y >= x + 110)) | (
        (x >= 130) & (x <= 180) & (5 * y <= 7 * x - 910)
    )
    d_band = (y >= 70) & (y <= 180)
    d = (
        ((x >= 240) & d_band)
        | ((3 * x <= 175) & d_band)
        | ((3 * x >= 175) & (x <= 70) & (5 * y >= 6 * x))
    )
    return np.select([a, e, c, d], ["A", "E", "C", "D"], default="B")


def clarke_summary(ref: Any, pred: Any) -> dict[str, Any]:
    """Counts and percentages (0-100) per zone, all of A..E present, plus percent A+B."""
    zones = clarke_zone(ref, pred)
    n = len(zones)
    counts = {z: int((zones == z).sum()) for z in ZONES}
    return {
        "n": n,
        "counts": counts,
        "percent": {z: 100 * c / n for z, c in counts.items()},
        "percent_AB": 100 * (counts["A"] + counts["B"]) / n,
    }
