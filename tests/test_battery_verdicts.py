"""Battery statistics and the pre-registered verdict rule, test-first.

Spec: docs/plans/v1.1-model-battery.md, "Primary comparison and verdict rule", H7, H8 and
test 5; the rule's numbers are config.yaml ``battery.verdict`` (here the model defaults,
which equal it). Every statistic is pooled over the test patients with a paired patient
bootstrap: one ``PatientBootstrap`` (``eval/lopo._multiplicity``) serves every family and
every pair, and a drawn patient's rows or events enter with its multiplicity as weight.

Mutation that must fail here: the paired lead computed as the difference of each alarm's
own (unpaired) median instead of the median over events both alarms detected (H8 case).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from cgm.config import BatteryVerdictRule, load_config
from cgm.eval import lopo
from cgm.eval.battery import (
    CLAIM_MET,
    CLAIM_NOT_MET,
    CONFIRMED,
    CONTRADICT,
    DOMINATED,
    HIGHER_IS_BETTER,
    INCONCLUSIVE,
    INDIST,
    LOSER,
    MATCH,
    NOT_DOMINATED,
    OPEN,
    REFUTED,
    WINNER,
    PatientBootstrap,
    calibration_slope,
    cell_match,
    cell_outcome,
    confusion3,
    ece_bin_sums,
    ece_edges,
    ece_from_sums,
    expected_calibration_error,
    hypothesis_verdict,
    interval,
    l2_claim,
    ovo_dominated,
    paired_lead,
    predicted_level,
    weighted_average_precision,
    weighted_median,
)
from tests.conftest import REPO_ROOT

RULE = BatteryVerdictRule()
N_PATIENTS = 9
RESAMPLES = 300
SEED = 42


def pooled_rows(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(y, score, patient index) for nine patients of uneven size, each with positives;
    scores rounded to two decimals so ties are common."""
    rng = np.random.default_rng(seed)
    ys, ss, gs = [], [], []
    for g in range(N_PATIENTS):
        n = int(rng.integers(40, 120))
        y = (rng.random(n) < 0.2).astype(int)
        y[0] = 1
        s = np.round(np.clip(0.3 * y + rng.uniform(0, 0.7, n), 0, 1), 2)
        ys.append(y)
        ss.append(s)
        gs.append(np.full(n, g))
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(gs)


def expanded(values: np.ndarray, group: np.ndarray, mult_row: np.ndarray) -> np.ndarray:
    return np.repeat(values, mult_row[group])


# ---------------------------------------------------------------------- ranking


def test_weighted_average_precision_equals_sklearn_with_ties() -> None:
    y, s, _ = pooled_rows()
    assert len(np.unique(s)) < len(s) / 3  # many ties
    rng = np.random.default_rng(1)
    for w in (None, rng.integers(0, 4, len(y)).astype(float), rng.uniform(0.1, 3, len(y))):
        expected = average_precision_score(y, s, sample_weight=w)
        assert weighted_average_precision(y, s, w) == pytest.approx(expected, abs=1e-12)


def test_weighted_average_precision_by_hand() -> None:
    # sorted by score: (0.9, 1), (0.8, 0), (0.8, 1), (0.1, 0); the 0.8 tie is one step
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.8, 0.1])
    # recall 0.5 at precision 1, then recall 1 at precision 2/3
    assert weighted_average_precision(y, s) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


# -------------------------------------------------------------------- bootstrap


def test_bootstrap_draws_are_lopos_and_shared() -> None:
    boot = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    np.testing.assert_array_equal(boot.mult, lopo._multiplicity(N_PATIENTS, RESAMPLES, SEED))
    assert boot.mult.shape == (RESAMPLES, N_PATIENTS)
    again = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    np.testing.assert_array_equal(again.mult, boot.mult)
    # a pair's difference is taken draw by draw on the same multiplicities
    rng = np.random.default_rng(2)
    den = rng.uniform(5, 50, N_PATIENTS)
    num_f, num_c = rng.uniform(0, 5, N_PATIENTS), rng.uniform(0, 5, N_PATIENTS)
    diff = boot.ratio(num_f, den) - boot.ratio(num_c, den)
    np.testing.assert_allclose(diff, (boot.mult @ (num_f - num_c)) / (boot.mult @ den))


def test_bootstrap_ratio_equals_the_expanded_sample() -> None:
    boot = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    rng = np.random.default_rng(3)
    num, den = rng.integers(0, 20, N_PATIENTS).astype(float), rng.uniform(1, 30, N_PATIENTS)
    out = boot.ratio(num, den)
    assert out.shape == (RESAMPLES,)
    for r in range(0, RESAMPLES, 37):
        m = boot.mult[r]
        assert out[r] == pytest.approx((m * num).sum() / (m * den).sum())


def test_bootstrap_average_precision_equals_the_expanded_sample() -> None:
    y, s, g = pooled_rows()
    boot = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    out = boot.average_precision(y, s, g)
    assert out.shape == (RESAMPLES,)
    for r in range(0, RESAMPLES, 23):
        m = boot.mult[r]
        direct = average_precision_score(expanded(y, g, m), expanded(s, g, m))
        assert out[r] == pytest.approx(direct, abs=1e-12)
        assert out[r] == pytest.approx(weighted_average_precision(y, s, m[g]), abs=1e-12)


def test_bootstrap_median_equals_the_expanded_sample() -> None:
    rng = np.random.default_rng(4)
    g = rng.integers(0, N_PATIENTS, 200)
    values = np.round(rng.normal(10, 20, 200))
    boot = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    out = boot.median(values, g)
    for r in range(0, RESAMPLES, 19):
        m = boot.mult[r]
        if m[g].sum():
            assert out[r] == np.median(expanded(values, g, m))


def test_weighted_median_is_the_median_of_the_repeated_values() -> None:
    assert weighted_median(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 1, 1, 1])) == 2.5
    assert weighted_median(np.array([5.0, 50.0]), np.array([6, 6])) == 27.5
    assert weighted_median(np.array([1.0, 9.0]), np.array([3, 0])) == 1.0
    assert np.isnan(weighted_median(np.array([1.0, 2.0]), np.array([0, 0])))
    rng = np.random.default_rng(5)
    for _ in range(20):
        v = rng.normal(size=15)
        w = rng.integers(0, 4, 15)
        if w.sum():
            assert weighted_median(v, w) == np.median(np.repeat(v, w))


def test_interval_is_a_nan_tolerant_percentile_interval() -> None:
    values = np.arange(1001, dtype=float)
    assert interval(values, 0.95) == pytest.approx([25.0, 975.0])
    with_nan = np.concatenate([values, [np.nan] * 50])
    assert interval(with_nan, 0.95) == pytest.approx([25.0, 975.0])
    assert all(np.isnan(interval(np.full(10, np.nan), 0.95)))


# ------------------------------------------------------------------ calibration


def test_ece_by_hand() -> None:
    edges = np.array([0.0, 0.5, 1.0])
    p = np.array([0.1, 0.2, 0.6, 0.9])
    y = np.array([0, 1, 1, 1])
    # bin 0: sum p 0.3, sum y 1; bin 1: sum p 1.5, sum y 2 -> (0.7 + 0.5) / 4
    assert expected_calibration_error(y, p, edges) == pytest.approx(0.3)
    count, sum_p, sum_y = ece_bin_sums(y, p, edges, np.zeros(4, dtype=int), 1)
    np.testing.assert_array_equal(count, [[2, 2]])
    np.testing.assert_allclose(sum_p, [[0.3, 1.5]])
    np.testing.assert_array_equal(sum_y, [[1, 2]])
    assert ece_from_sums(count[0], sum_p[0], sum_y[0]) == pytest.approx(0.3)


def test_ece_edges_follow_the_calibration_bins_rule() -> None:
    rng = np.random.default_rng(6)
    p = np.round(rng.beta(1, 8, 500), 3)
    np.testing.assert_array_equal(
        ece_edges(p, 10), np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    )


def test_bootstrap_ece_with_fixed_edges_equals_the_expanded_sample() -> None:
    y, s, g = pooled_rows(7)
    edges = ece_edges(s, RULE.ece_bins)
    count, sum_p, sum_y = ece_bin_sums(y, s, edges, g, N_PATIENTS)
    assert count.shape == (N_PATIENTS, len(edges) - 1)
    assert ece_from_sums(count.sum(0), sum_p.sum(0), sum_y.sum(0)) == pytest.approx(
        expected_calibration_error(y, s, edges)
    )
    boot = PatientBootstrap(N_PATIENTS, RESAMPLES, SEED)
    out = boot.ece(count, sum_p, sum_y)
    for r in range(0, RESAMPLES, 29):
        m = boot.mult[r]
        direct = expected_calibration_error(expanded(y, g, m), expanded(s, g, m), edges)
        assert out[r] == pytest.approx(direct, abs=1e-12)


def test_calibration_slope_reads_a_squeezed_sample() -> None:
    rng = np.random.default_rng(8)
    z = rng.normal(-1.0, 1.5, 50_000)
    y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(int)
    squeezed = 1 / (1 + np.exp(-z / 2))  # logits halved: pulled toward the middle
    fit = calibration_slope(y, squeezed)
    assert fit["slope"] == pytest.approx(2.0, abs=0.1)
    assert fit["intercept"] == pytest.approx(0.0, abs=0.1)
    honest = calibration_slope(y, 1 / (1 + np.exp(-z)))
    assert honest["slope"] == pytest.approx(1.0, abs=0.05)


# ------------------------------------------------------------------ paired lead

EVENT_COLS = ["patient_id", "segment_id", "onset", "censored", "detected", "lead_min"]
T0 = pd.Timestamp("2024-01-01", tz="UTC")


def events(patient: str, rows: list[tuple[int, bool, bool, float]]) -> pd.DataFrame:
    """rows: (onset hour, censored, detected, lead)."""
    return pd.DataFrame(
        [
            (patient, 0, T0 + pd.Timedelta(hours=h), c, d, lead if d else np.nan)
            for h, c, d, lead in rows
        ],
        columns=EVENT_COLS,
    )


def h8_case() -> tuple[pd.DataFrame, pd.DataFrame]:
    """p01: six slow dips (C lead 40, q20 lead 50), six fast dips (q20 lead 5, C misses),
    and one censored event both 'detected' (excluded: not a known event)."""
    slow, fast = range(0, 6), range(6, 12)
    f = events(
        "p01",
        [(h, False, True, 50.0) for h in slow]
        + [(h, False, True, 5.0) for h in fast]
        + [(12, True, True, 100.0)],
    )
    c = events(
        "p01",
        [(h, False, True, 40.0) for h in slow]
        + [(h, False, False, np.nan) for h in fast]
        + [(12, True, True, 0.0)],
    )
    return f, c


def test_h8_paired_lead_disagrees_with_the_unpaired_medians() -> None:
    f, c = h8_case()
    out = paired_lead(f, c, RULE.paired_lead_min_common_events)
    assert out["n_common"] == 6
    assert out["median"] == 10.0  # q20 warns 10 min earlier on every event both caught
    assert out["unpaired_median_f"] == 27.5  # six 50s and six 5s
    assert out["unpaired_median_c"] == 40.0
    assert out["unpaired_median_f"] < out["unpaired_median_c"]  # the unpaired view flips
    assert out["share_only_f"] == 0.5
    assert out["share_only_c"] == 0.0
    diffs = out["diffs"]
    assert list(diffs["patient_id"]) == ["p01"] * 6
    np.testing.assert_array_equal(diffs["diff"], [10.0] * 6)
    assert out["per_fold"] == {"p01": 10.0}


def test_h8_cell_on_the_paired_lead_is_a_winner() -> None:
    f, c = h8_case()
    out = paired_lead(f, c, RULE.paired_lead_min_common_events)
    fold = [out["per_fold"]["p01"]] * 6 + [np.nan] * 3  # three folds: too few common events
    res = cell_outcome(
        out["median"], np.full(500, 10.0), fold, HIGHER_IS_BETTER["lead_paired"], RULE
    )
    assert res["outcome"] == WINNER
    assert res["folds_better"] == 6


def test_paired_lead_fold_with_too_few_common_events_is_nan_and_bootstrap_is_shared() -> None:
    f1, c1 = h8_case()
    f2 = events("p02", [(h, False, True, 10.0) for h in range(3)])
    c2 = events("p02", [(h, False, True, 30.0) for h in range(3)])  # q20 later here
    out = paired_lead(pd.concat([f1, f2]), pd.concat([c1, c2]), min_common=5)
    assert out["n_common"] == 9
    assert out["per_fold"]["p01"] == 10.0
    assert np.isnan(out["per_fold"]["p02"])  # three common events < 5
    assert out["median"] == 10.0  # -20 x 3, +10 x 6
    diffs = out["diffs"]
    index = {"p01": 0, "p02": 1}
    group = diffs["patient_id"].map(index).to_numpy()
    boot = PatientBootstrap(2, RESAMPLES, SEED)
    med = boot.median(diffs["diff"].to_numpy(float), group)
    for r in range(RESAMPLES):
        m = boot.mult[r]
        assert med[r] == weighted_median(diffs["diff"].to_numpy(float), m[group])
    assert {-20.0, 10.0} <= set(np.unique(med))  # some draws take p02 only, some p01 only


# --------------------------------------------------------------------- verdicts

UP = np.linspace(0.01, 0.05, 2000)  # interval excludes 0, above
SPANS = np.linspace(-0.02, 0.05, 2000)  # interval includes 0


def test_clear_winner_and_clear_loser() -> None:
    fold = [0.02] * 7 + [-0.01] * 2
    res = cell_outcome(0.03, UP, fold, True, RULE)
    assert res["outcome"] == WINNER
    assert res["folds_better"] == 7 and res["folds_needed"] == 6
    assert res["ci"][0] > 0 and not res["pooled_only"]
    # a down-is-better metric (false alarms/day): F has more, on 8 folds
    res = cell_outcome(0.3, UP * 10, [0.2] * 8 + [-0.1], False, RULE)
    assert res["outcome"] == LOSER
    assert res["folds_worse"] == 8
    # and fewer, on 7 folds: a winner
    res = cell_outcome(-0.3, -UP * 10, [-0.2] * 7 + [0.1] * 2, False, RULE)
    assert res["outcome"] == WINNER


def test_interval_excluding_zero_with_a_five_four_split_is_indistinguishable() -> None:
    res = cell_outcome(0.03, UP, [0.02] * 5 + [-0.01] * 4, True, RULE)
    assert res["outcome"] == INDIST


def test_interval_including_zero_with_nine_of_nine_is_indistinguishable() -> None:
    res = cell_outcome(0.01, SPANS, [0.02] * 9, True, RULE)
    assert res["outcome"] == INDIST


def test_ties_and_nan_folds_count_as_neither() -> None:
    res = cell_outcome(0.03, UP, [0.02] * 6 + [0.0] * 3, True, RULE)
    assert res["outcome"] == WINNER and res["folds_better"] == 6 and res["folds_worse"] == 0
    res = cell_outcome(0.03, UP, [0.02] * 5 + [0.0] * 2 + [np.nan] * 2, True, RULE)
    assert res["outcome"] == INDIST and res["folds_better"] == 5 and res["folds_worse"] == 0


def test_level_metrics_use_the_eligible_folds() -> None:
    eligible = [True] * 6 + [False] * 3
    # four of six eligible folds better (ceil(2/3 * 6) = 4); the ineligible ones are worse
    res = cell_outcome(0.03, UP, [0.02] * 4 + [-0.01] * 2 + [-0.5] * 3, True, RULE, eligible)
    assert res["outcome"] == WINNER
    assert res["folds_needed"] == 4 and res["folds_better"] == 4 and not res["pooled_only"]
    # three eligible better: not enough, even with the three ineligible folds better too
    res = cell_outcome(0.03, UP, [0.02] * 3 + [-0.01] * 3 + [0.5] * 3, True, RULE, eligible)
    assert res["outcome"] == INDIST and res["folds_better"] == 3


def test_fewer_than_five_eligible_folds_is_pooled_only() -> None:
    eligible = [True] * 4 + [False] * 5
    res = cell_outcome(0.03, UP, [-0.01] * 9, True, RULE, eligible)
    assert res["pooled_only"] and res["outcome"] == WINNER  # the interval alone decides
    res = cell_outcome(0.01, SPANS, [0.02] * 9, True, RULE, eligible)
    assert res["pooled_only"] and res["outcome"] == INDIST


@pytest.mark.parametrize(
    ("predict", "observed", "expected"),
    [
        ("winner", WINNER, MATCH),
        ("winner", INDIST, OPEN),
        ("winner", LOSER, CONTRADICT),
        ("loser", LOSER, MATCH),
        ("loser", INDIST, OPEN),
        ("loser", WINNER, CONTRADICT),
        ("indistinguishable", INDIST, MATCH),
        ("indistinguishable", WINNER, CONTRADICT),
        ("indistinguishable", LOSER, CONTRADICT),
        ("not_winner", INDIST, MATCH),
        ("not_winner", LOSER, MATCH),
        ("not_winner", WINNER, CONTRADICT),
        ("not_loser", INDIST, MATCH),
        ("not_loser", WINNER, MATCH),
        ("not_loser", LOSER, CONTRADICT),
        ("claim_not_met", CLAIM_NOT_MET, MATCH),
        ("claim_not_met", CLAIM_MET, CONTRADICT),
        ("dominated", DOMINATED, MATCH),
        ("dominated", NOT_DOMINATED, CONTRADICT),
    ],
)
def test_cell_match(predict: str, observed: str, expected: str) -> None:
    assert cell_match(predict, observed) == expected


def test_hypothesis_verdict() -> None:
    assert hypothesis_verdict([MATCH, MATCH, MATCH]) == CONFIRMED
    assert hypothesis_verdict([MATCH, OPEN, MATCH]) == INCONCLUSIVE
    assert hypothesis_verdict([MATCH, OPEN, CONTRADICT]) == REFUTED  # refuted beats open
    # a predicted-indistinguishable cell observed as winner refutes the hypothesis
    refuting = cell_match("indistinguishable", WINNER)
    assert hypothesis_verdict([MATCH, refuting]) == REFUTED


def test_l2_claim_needs_both_intervals_clear() -> None:
    assert l2_claim([0.3, 0.5], 0.1, [0.01, 0.2]) is True
    assert l2_claim([0.05, 0.3], 0.1, [0.01, 0.2]) is False  # AP interval reaches prevalence
    assert l2_claim([0.3, 0.5], 0.1, [-0.01, 0.2]) is False  # no gain over P(l0)
    assert l2_claim([np.nan, np.nan], 0.1, [0.01, 0.2]) is False


def test_ovo_dominance_is_inclusive() -> None:
    curve = pd.DataFrame(
        {
            "threshold": [0.1, 0.5, 0.9],
            "sensitivity": [0.9, 0.5, 0.2],
            "false_alarms_per_day": [3.0, 1.0, 0.2],
        }
    )
    assert ovo_dominated(0.5, 1.0, curve) is True  # equal on both
    assert ovo_dominated(0.6, 1.1, curve) is False
    assert ovo_dominated(0.4, 0.9, curve) is False
    assert ovo_dominated(0.2, 2.0, curve) is True


def test_predicted_level_and_confusion() -> None:
    p0 = np.array([0.1, 0.5, 0.9, 0.3])
    p2 = np.array([0.0, 0.1, 0.6, 0.7])
    np.testing.assert_array_equal(predicted_level(p0, p2, 0.4, 0.5), [0, 1, 2, 2])
    y3 = np.array([0, 1, 2, 2, np.nan])
    pred = np.array([0, 1, 2, 0, 1])
    cm = confusion3(y3, pred)
    expected = np.zeros((3, 3), dtype=int)
    expected[0, 0] = expected[1, 1] = expected[2, 2] = expected[2, 0] = 1
    np.testing.assert_array_equal(cm, expected)  # the NaN-level row is not counted


def test_every_verdict_metric_has_a_direction() -> None:
    cfg = load_config(REPO_ROOT / "config.yaml")
    rule_cells = {"l2_claim", "ovo_dominated"}
    used = {c.metric for c in cfg.battery.cells} - rule_cells
    assert used <= set(HIGHER_IS_BETTER)
    assert len(cfg.battery.cells) == 69
