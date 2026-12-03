"""Pure functions behind the battery summary: pooled statistics, the paired patient
bootstrap, calibration diagnostics, the pre-registered verdict rule and the level checks.

Every statistic is pooled over the test patients (one patient per fold). A bootstrap
resample redraws patients with replacement (``eval/lopo._multiplicity``); a drawn patient's
rows or events enter with its multiplicity as weight, and the same draws serve every family
and every pair (:class:`PatientBootstrap`). The verdict rule is in config.yaml,
``battery.verdict``. Specified by tests/test_battery_verdicts.py.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cgm.config import BatteryVerdictRule
from cgm.eval import lopo

WINNER, LOSER, INDIST = "winner", "loser", "indistinguishable"
MATCH, CONTRADICT, OPEN = "match", "contradict", "open"
CONFIRMED, REFUTED, INCONCLUSIVE = "confirmed", "refuted", "inconclusive"
CLAIM_MET, CLAIM_NOT_MET = "claim_met", "claim_not_met"
DOMINATED, NOT_DOMINATED = "dominated", "not_dominated"

# direction of "better" for each verdict metric (rule cells have none)
HIGHER_IS_BETTER: dict[str, bool] = {
    "pr_auc": True,
    "brier": False,
    "sensitivity": True,
    "false_alarms_per_day": False,
    "raw_ece": False,
    "cal_ece": False,
    "l1_pr_auc": True,
    "l2_pr_auc": True,
    "lead_paired": True,
    "rmse": False,
    "ab_low": True,
    "false_low_per_day": False,
    "rmse_gap_growth": True,  # "winner" = the gap F - C grows from 30 to 60 min
}
LEVEL_OF_METRIC = {"l1_pr_auc": "l1", "l2_pr_auc": "l2"}

# ------------------------------------------------------------------- ranking


def _ranked_counts(
    y: np.ndarray, score: np.ndarray, group: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative positives / negatives per group at each distinct score, highest first:
    two (n_thresholds, n_groups) arrays. One step per distinct score (sklearn's ties)."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    s_sorted = score[order]
    step = np.concatenate([[0], np.cumsum(s_sorted[1:] != s_sorted[:-1])])
    n_thr = int(step[-1]) + 1 if len(step) else 0
    pos = np.zeros((n_thr, n_groups))
    neg = np.zeros((n_thr, n_groups))
    g = np.asarray(group)[order]
    ys = y[order]
    np.add.at(pos, (step, g), ys)
    np.add.at(neg, (step, g), 1.0 - ys)
    return np.cumsum(pos, axis=0), np.cumsum(neg, axis=0)


def _ap_from_cum(tps: np.ndarray, fps: np.ndarray) -> np.ndarray:
    """AP = sum_k (R_k - R_k-1) * P_k over thresholds (axis 0), per column."""
    total = tps[-1]
    ps = tps + fps
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(ps > 0, tps / np.where(ps > 0, ps, 1), 0.0)
        gain = np.diff(tps, axis=0, prepend=0.0)
        ap = (gain * precision).sum(axis=0) / total
    return np.where(total > 0, ap, np.nan)


def weighted_average_precision(
    y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None
) -> float:
    """Average precision with sklearn's tie handling (one step per distinct score)."""
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    keep = w != 0  # sklearn drops zero-weight rows
    if not keep.any():
        return float("nan")
    yk, sk, wk = y[keep], np.asarray(score, dtype=float)[keep], w[keep]
    order = np.argsort(-sk, kind="stable")
    s_sorted = sk[order]
    step = np.concatenate([[0], np.cumsum(s_sorted[1:] != s_sorted[:-1])])
    tps = np.zeros(int(step[-1]) + 1)
    fps = np.zeros_like(tps)
    np.add.at(tps, step, (yk * wk)[order])
    np.add.at(fps, step, ((1 - yk) * wk)[order])
    return float(_ap_from_cum(np.cumsum(tps)[:, None], np.cumsum(fps)[:, None])[0])


class PatientBootstrap:
    """``resamples`` x ``n`` patient multiplicities, shared by every family and pair."""

    def __init__(self, n_patients: int, resamples: int, seed: int) -> None:
        self.n = n_patients
        self.resamples = resamples
        self.seed = seed
        self.mult: np.ndarray = lopo._multiplicity(n_patients, resamples, seed)

    def ratio(self, num: np.ndarray, den: np.ndarray) -> np.ndarray:
        """sum(m * num) / sum(m * den) per resample, from per-patient sums."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.mult @ np.asarray(num, float)) / (self.mult @ np.asarray(den, float))

    def average_precision(
        self, y: np.ndarray, score: np.ndarray, group: np.ndarray, chunk: int = 250
    ) -> np.ndarray:
        """Weighted AP per resample; ``group`` = patient index of each row."""
        pos, neg = _ranked_counts(y, score, group, self.n)
        out = np.empty(self.resamples)
        for a in range(0, self.resamples, chunk):
            m = self.mult[a : a + chunk].T  # (n, chunk)
            out[a : a + chunk] = _ap_from_cum(pos @ m, neg @ m)
        return out

    def median(self, values: np.ndarray, group: np.ndarray) -> np.ndarray:
        """Multiplicity-weighted median per resample (the median of the expanded sample)."""
        values = np.asarray(values, dtype=float)
        group = np.asarray(group)
        order = np.argsort(values, kind="stable")
        v, g = values[order], group[order]
        return np.array(
            [_sorted_weighted_median(v, self.mult[r, g]) for r in range(self.resamples)]
        )

    def ece(self, count: np.ndarray, sum_p: np.ndarray, sum_y: np.ndarray) -> np.ndarray:
        """ECE per resample from (n_patients, bins) bin sums."""
        c, sp, sy = self.mult @ count, self.mult @ sum_p, self.mult @ sum_y
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.abs(sp - sy).sum(axis=1) / c.sum(axis=1)


def interval(values: np.ndarray, ci_level: float) -> list[float]:
    """Percentile interval, NaN-tolerant."""
    return lopo._interval(np.asarray(values, dtype=float), ci_level)


# --------------------------------------------------------------- calibration


def ece_edges(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-mass bin edges (``imbalance.calibration_bins``' rule) from a point sample."""
    return np.unique(np.quantile(np.asarray(p, dtype=float), np.linspace(0, 1, n_bins + 1)))


def ece_bin_sums(
    y: np.ndarray, p: np.ndarray, edges: np.ndarray, group: np.ndarray, n_groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(count, sum of p, sum of y), each (n_groups, bins), for fixed ``edges``."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n_bins = max(len(edges) - 1, 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    g = np.asarray(group)
    out = []
    for values in (np.ones(len(p)), p, y):
        acc = np.zeros((n_groups, n_bins))
        np.add.at(acc, (g, idx), values)
        out.append(acc)
    return out[0], out[1], out[2]


def ece_from_sums(count: np.ndarray, sum_p: np.ndarray, sum_y: np.ndarray) -> float:
    """sum over bins |sum p - sum y| / total count (count-weighted |mean p - rate|)."""
    total = float(np.sum(count))
    return float(np.abs(np.asarray(sum_p) - np.asarray(sum_y)).sum() / total) if total else np.nan


def expected_calibration_error(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> float:
    count, sp, sy = ece_bin_sums(y, p, edges, np.zeros(len(np.asarray(p)), dtype=int), 1)
    return ece_from_sums(count[0], sp[0], sy[0])


def calibration_slope(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Unpenalized logistic fit of y on logit(p), p clipped to [1e-6, 1 - 1e-6].
    slope > 1: squeezed toward the middle; < 1: too extreme."""
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return {"slope": float("nan"), "intercept": float("nan")}
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))[:, None]
    # C = inf is unpenalized; penalty=None is deprecated since sklearn 1.8
    fit = LogisticRegression(C=np.inf, max_iter=1000).fit(z, y)
    return {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


# --------------------------------------------------------------------- lead

EVENT_KEYS = ["patient_id", "segment_id", "onset"]


def _sorted_weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    """Median of sorted ``v`` repeated ``w`` times (np.median convention)."""
    cum = np.cumsum(w)
    total = int(cum[-1]) if len(cum) else 0
    if total == 0:
        return float("nan")
    lo = v[np.searchsorted(cum, (total - 1) // 2, side="right")]
    hi = v[np.searchsorted(cum, total // 2, side="right")]
    return float((lo + hi) / 2)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` repeated ``weights`` (non-negative integers) times."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    return _sorted_weighted_median(values[order], np.asarray(weights)[order])


def _median(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.median(values)) if len(values) else float("nan")


def paired_lead(events_f: pd.DataFrame, events_c: pd.DataFrame, min_common: int) -> dict:
    """Lead of F minus lead of C on known events both alarms detected.

    Returns ``diffs`` (patient_id, diff per common event), ``median``, ``per_fold`` (patient
    -> paired median, NaN with fewer than ``min_common`` common events), ``n_common``, and
    description: the unpaired medians and the share of known events only one alarm
    detected."""
    cols = [*EVENT_KEYS, "detected", "lead_min"]

    def known(ev: pd.DataFrame) -> pd.DataFrame:
        return ev.loc[~ev["censored"].astype(bool), cols]

    f, c = known(events_f), known(events_c)
    m = f.merge(c, on=EVENT_KEYS, how="outer", suffixes=("_f", "_c"))
    det_f = m["detected_f"].fillna(False).astype(bool).to_numpy()
    det_c = m["detected_c"].fillna(False).astype(bool).to_numpy()
    both = det_f & det_c
    diffs = pd.DataFrame(
        {
            "patient_id": m.loc[both, "patient_id"].to_numpy(),
            "diff": (m.loc[both, "lead_min_f"] - m.loc[both, "lead_min_c"]).to_numpy(float),
        }
    )
    per_fold: dict[str, float] = {}
    for patient in sorted(m["patient_id"].unique()):
        d = diffs.loc[diffs["patient_id"] == patient, "diff"]
        per_fold[patient] = _median(d) if len(d) >= min_common else float("nan")
    n_known = len(m)
    return {
        "diffs": diffs,
        "median": _median(diffs["diff"]),
        "per_fold": per_fold,
        "n_common": int(both.sum()),
        "n_known": int(n_known),
        "unpaired_median_f": _median(f.loc[f["detected"].astype(bool), "lead_min"]),
        "unpaired_median_c": _median(c.loc[c["detected"].astype(bool), "lead_min"]),
        "share_only_f": float((det_f & ~det_c).sum() / n_known) if n_known else float("nan"),
        "share_only_c": float((det_c & ~det_f).sum() / n_known) if n_known else float("nan"),
    }


# ------------------------------------------------------------------ verdicts


def cell_outcome(
    point_diff: float,
    boot_diff: np.ndarray,
    fold_diff: Sequence[float],
    higher_is_better: bool,
    rule: BatteryVerdictRule,
    eligible: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """winner / loser / indistinguishable for one cell. ``fold_diff`` holds F - C per fold
    (NaN = neither); ``eligible`` (l1 / l2 metrics) restricts the fold leg."""
    ci = interval(boot_diff, rule.ci_level)
    d = np.asarray(fold_diff, dtype=float)
    sign = 1.0 if higher_is_better else -1.0
    pooled_only = False
    if eligible is None:
        mask = np.ones(len(d), dtype=bool)
        needed = rule.min_better_folds
    else:
        mask = np.asarray(eligible, dtype=bool)
        n_eligible = int(mask.sum())
        needed = math.ceil(rule.level_fold_share * n_eligible - 1e-9)
        pooled_only = n_eligible < rule.level_min_eligible_folds
    better = int((sign * d[mask] > 0).sum())  # NaN compares False: neither
    worse = int((sign * d[mask] < 0).sum())
    lo, hi = ci
    good = bool(sign * lo > 0 if higher_is_better else sign * hi > 0)
    bad = bool(sign * hi < 0 if higher_is_better else sign * lo < 0)
    if good and (pooled_only or better >= needed):
        outcome = WINNER
    elif bad and (pooled_only or worse >= needed):
        outcome = LOSER
    else:
        outcome = INDIST
    return {
        "outcome": outcome,
        "point": float(point_diff),
        "ci": ci,
        "folds_better": better,
        "folds_worse": worse,
        "folds_needed": int(needed),
        "eligible_folds": int(mask.sum()),
        "pooled_only": pooled_only,
    }


def cell_match(predict: str, observed: str) -> str:
    """match / contradict / open for one cell's prediction and observed outcome."""
    if predict in (WINNER, LOSER):
        opposite = LOSER if predict == WINNER else WINNER
        return MATCH if observed == predict else CONTRADICT if observed == opposite else OPEN
    if predict == INDIST:
        return MATCH if observed == INDIST else CONTRADICT
    if predict == "not_winner":
        return CONTRADICT if observed == WINNER else MATCH
    if predict == "not_loser":
        return CONTRADICT if observed == LOSER else MATCH
    if predict == CLAIM_NOT_MET:
        return MATCH if observed == CLAIM_NOT_MET else CONTRADICT
    if predict == DOMINATED:
        return MATCH if observed == DOMINATED else CONTRADICT
    raise ValueError(f"unknown prediction {predict!r}")


def hypothesis_verdict(matches: Sequence[str]) -> str:
    """confirmed (all match) / refuted (any contradict) / inconclusive."""
    if any(m == CONTRADICT for m in matches):
        return REFUTED
    if matches and all(m == MATCH for m in matches):
        return CONFIRMED
    return INCONCLUSIVE


def l2_claim(ap_ci: Sequence[float], prevalence: float, diff_ci: Sequence[float]) -> bool:
    """The l2 head's PR-AUC interval lies above prevalence AND the paired interval of
    PR-AUC(l2 head) - PR-AUC(P(l0) as the l2 score) lies above 0."""
    return bool(ap_ci[0] > prevalence and diff_ci[0] > 0)


def ovo_dominated(ovo_sensitivity: float, ovo_fa_per_day: float, curve: pd.DataFrame) -> bool:
    """Some grid threshold of ``curve`` (sensitivity, false_alarms_per_day) has sensitivity
    >= OvO's and false alarms/day <= OvO's."""
    hit = (curve["sensitivity"] >= ovo_sensitivity) & (
        curve["false_alarms_per_day"] <= ovo_fa_per_day
    )
    return bool(hit.any())


# -------------------------------------------------------------------- levels


def predicted_level(p0: np.ndarray, p2: np.ndarray, t0: float, t2: float) -> np.ndarray:
    """2 if P(l2) >= t2, else 1 if P(l0) >= t0, else 0."""
    p0, p2 = np.asarray(p0, dtype=float), np.asarray(p2, dtype=float)
    return np.where(p2 >= t2, 2, np.where(p0 >= t0, 1, 0))


def confusion3(y3: np.ndarray, pred3: np.ndarray) -> np.ndarray:
    """3 x 3 counts, rows = true level, columns = predicted level."""
    y3 = np.asarray(y3, dtype=float)
    pred3 = np.asarray(pred3)
    known = ~np.isnan(y3)
    out = np.zeros((3, 3), dtype=int)
    np.add.at(out, (y3[known].astype(int), pred3[known].astype(int)), 1)
    return out
