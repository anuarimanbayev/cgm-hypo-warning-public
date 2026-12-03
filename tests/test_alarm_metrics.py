"""Alarm scorer, test-first (rule 6 style): hand-built traces with known answers.

Definitions under test (docs/plans/v1.1-alarm-metrics.md, config ``eval.alarm``):

* A **block** is (patient, eval_set, segment). Nothing spans two blocks.
* A **hypo event** starts at the first observed reading < 70 in a block; a later reading
  < 70 starts a new event only if it comes more than ``event_separation_min`` after the
  previous one AND an observed reading >= 70 lies between them. An event ends at its last
  reading < 70. An event whose onset is the block's first reading is censored.
* An **alarm** is a rising edge of "on" over consecutive observed rows; a rising edge within
  ``refractory_min`` of the previous counted alarm is suppressed.
* Alarm status, in precedence order: ``in_event`` (t inside [onset, end] of an event),
  ``true`` (an onset in (t, t + H]), ``indeterminate`` ((t, t + H] runs past the block's
  last reading or holds no reading), ``false``.
* An event is **detected** if the model is on at a row in [onset - H, onset) that lies in
  no event span; lead = onset - the first such row.

Frames hold only rows with an observed reading; a missing reading is an absent row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cgm.config import AlarmConfig, Config, EvalConfig, load_config
from cgm.data import schema
from cgm.eval.clinical import (
    bootstrap_alarms,
    false_low_block,
    find_events,
    operating_curve,
    resolve_threshold,
    score_alarms,
    summarize_alarms,
    time_in_range,
)
from tests.conftest import REPO_ROOT

EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
HIGH, LOW = 100.0, 60.0
H = 60
RULES = AlarmConfig()  # event_separation_min 30, refractory_min 30


def trace(
    glucose,
    *,
    start: int = 0,
    step: int = 5,
    patient: str = "p01",
    segment: int = 0,
    eval_set: str = "unseen_patients",
) -> pd.DataFrame:
    """One block of readings every ``step`` minutes from ``start``; NaN = no reading (row
    dropped). ``sampling_min`` = ``step``."""
    glucose = np.asarray(glucose, dtype=float)
    minutes = start + step * np.arange(len(glucose))
    df = pd.DataFrame(
        {
            schema.PATIENT_ID: patient,
            "eval_set": eval_set,
            schema.SEGMENT_ID: segment,
            schema.TIMESTAMP: EPOCH + pd.to_timedelta(minutes, unit="min"),
            schema.DAY_INDEX: minutes // 1440,
            schema.SAMPLING_MIN: step,
            schema.GLUCOSE: glucose,
        }
    )
    return df[df[schema.GLUCOSE].notna()].reset_index(drop=True)


def flat(n: int, lows: list[int] | range = ()) -> np.ndarray:
    g = np.full(n, HIGH)
    g[list(lows)] = LOW
    return g


def on_at(n: int, idx) -> np.ndarray:
    on = np.zeros(n, dtype=bool)
    on[list(idx)] = True
    return on


def statuses(score) -> list[str]:
    return score.alarms.sort_values(schema.TIMESTAMP)["status"].tolist()


def summary(df, on, horizon=H, **kw):
    return summarize_alarms(score_alarms(df, on, horizon, RULES), RULES, **kw)


# ----------------------------------------------------------------- 1. clean event, lead 20


def test_clean_event_alarm_20_min_ahead():
    df = trace(flat(48, range(24, 28)))  # onset at minute 120
    s = summary(df, on_at(48, range(20, 24)))  # on from minute 100 to 115
    assert s["events"] == 1 and s["events_known"] == 1
    assert s["detected"] == 1 and s["sensitivity"] == 1.0
    assert s["lead_median_min"] == 20
    assert (s["alarms"], s["true_alarms"], s["false_alarms"]) == (1, 1, 0)
    assert s["ppv"] == 1.0


# ------------------------------------------------- 2. alarm exactly H before onset is true


def test_alarm_exactly_horizon_before_onset_is_true_with_lead_h():
    df = trace(flat(48, range(24, 28)))  # onset 120
    score = score_alarms(df, on_at(48, [12]), H, RULES)  # minute 60 = onset - H
    assert statuses(score) == ["true"]
    s = summarize_alarms(score, RULES)
    assert s["detected"] == 1 and s["lead_median_min"] == H


# ------------------------------------------------------------------------ 3. missed event


def test_on_only_from_onset_is_missed_and_in_event():
    df = trace(flat(48, range(24, 28)))
    score = score_alarms(df, on_at(48, range(24, 28)), H, RULES)
    assert statuses(score) == ["in_event"]
    s = summarize_alarms(score, RULES)
    assert s["detected"] == 0 and s["sensitivity"] == 0.0
    assert np.isnan(s["lead_median_min"])


# -------------------------------------------------------------------------- 4. false alarm


def test_false_alarm_with_full_window_and_no_onset():
    df = trace(flat(40))
    score = score_alarms(df, on_at(40, [5]), H, RULES)  # window (25, 85], all observed
    assert statuses(score) == ["false"]
    s = summarize_alarms(score, RULES)
    assert (s["true_alarms"], s["false_alarms"]) == (0, 1)
    assert s["ppv"] == 0.0
    assert s["events"] == 0 and np.isnan(s["sensitivity"])


# --------------------------------------------------------------------- 5. refractory snooze


def test_flicker_within_refractory_counts_once():
    df = trace(flat(60))
    score = score_alarms(df, on_at(60, [5, 7]), H, RULES)  # edges 10 min apart
    assert len(score.alarms) == 1


def test_rising_edge_after_refractory_is_a_new_alarm():
    df = trace(flat(60))
    score = score_alarms(df, on_at(60, [5, 12]), H, RULES)  # edges 35 min apart
    assert len(score.alarms) == 2


def test_rising_edges_exactly_refractory_apart_are_two_alarms():
    df = trace(flat(60))
    score = score_alarms(df, on_at(60, [5, 11]), H, RULES)  # edges at 25 and 55
    assert len(score.alarms) == 2


def test_snooze_runs_from_the_last_counted_alarm_not_a_suppressed_edge():
    df = trace(flat(60))
    score = score_alarms(df, on_at(60, [0, 4, 8]), H, RULES)  # edges at 0, 20, 40
    alarm_min = (score.alarms[schema.TIMESTAMP] - EPOCH).dt.total_seconds() / 60
    assert sorted(alarm_min.tolist()) == [0, 40]  # 20 is snoozed; 40 is 40 min after 0


# ---------------------------------------------------------------------- 6. in-event alarm


def test_in_event_alarm_is_neither_true_nor_false():
    df = trace(flat(48, range(24, 28)))  # event 120..135
    score = score_alarms(df, on_at(48, [18, 25]), H, RULES)  # 90 (true), 125 (in event)
    assert statuses(score) == ["true", "in_event"]
    s = summarize_alarms(score, RULES)
    assert (s["true_alarms"], s["false_alarms"], s["in_event_alarms"]) == (1, 0, 1)
    assert s["ppv"] == 1.0


# --------------------------------------------------------------------- 7. event separation


def test_two_dips_10_min_apart_are_one_event():
    df = trace(flat(48, [20, 22]))  # lows at 100 and 110
    assert len(find_events(df, 70, RULES.event_separation_min)) == 1


def test_two_dips_40_min_apart_are_two_events():
    df = trace(flat(48, [20, 28]))  # lows at 100 and 140
    events = find_events(df, 70, RULES.event_separation_min)
    assert len(events) == 2
    assert events["onset"].tolist() == [EPOCH + pd.Timedelta(minutes=m) for m in (100, 140)]


def test_dips_40_min_apart_with_only_missing_readings_between_are_one_event():
    g = flat(48, [20, 28])
    g[21:28] = np.nan  # no reading >= 70 seen between the two lows
    assert len(find_events(trace(g), 70, RULES.event_separation_min)) == 1


# ------------------------------------------------------------ 8. segment boundary, 9. gap


def test_events_never_cross_a_segment_boundary():
    seg0 = trace(flat(24, [22, 23]), segment=0)  # lows at 110, 115
    seg1 = trace(flat(24, [0]), start=125, segment=1)  # low at 125, seg 1's first reading
    events = find_events(pd.concat([seg0, seg1], ignore_index=True), 70, 30)
    assert len(events) == 2
    assert events.sort_values("onset")["censored"].tolist() == [False, True]


def test_alarm_before_segment_end_with_onset_in_next_segment_is_indeterminate():
    seg0 = trace(flat(24), segment=0)  # 0..115, no lows
    seg1 = trace(flat(24, [2]), start=125, segment=1)  # low at 135, not censored
    df = pd.concat([seg0, seg1], ignore_index=True)
    on = np.zeros(len(df), dtype=bool)
    on[18] = True  # minute 90 in seg 0: (90, 150] runs past seg 0's end at 115
    score = score_alarms(df, on, H, RULES)
    assert statuses(score) == ["indeterminate"]
    s = summarize_alarms(score, RULES)
    assert s["indeterminate_alarms"] == 1 and s["false_alarms"] == 0 and s["true_alarms"] == 0
    assert s["detected"] == 0  # seg 0's on row cannot detect seg 1's event


def test_alarm_whose_window_holds_no_reading_is_indeterminate():
    g = np.full(61, HIGH)
    g[11:24] = np.nan  # readings 0..50, then nothing until 120
    df = trace(g)
    on = np.zeros(len(df), dtype=bool)
    on[[0, 10]] = True  # minute 0: (0, 60] has readings; minute 50: (50, 110] has none
    assert statuses(score_alarms(df, on, H, RULES)) == ["false", "indeterminate"]


# --------------------------------------------------------------- 10. event at segment start


def test_event_at_segment_start_is_censored_and_excluded_from_lead_time():
    df = trace(flat(60, [0, 1, 30, 31]))  # censored event at 0, known event at 150
    s = summary(df, on_at(60, range(26, 30)))  # on from 130: lead 20
    assert s["events"] == 2 and s["events_censored"] == 1 and s["events_known"] == 1
    assert s["detected"] == 1 and s["sensitivity"] == 1.0
    assert s["lead_median_min"] == 20


def test_event_soon_after_block_start_is_short_history_but_known():
    df = trace(flat(48, [4, 5]))  # onset at minute 20, less than H after the block start
    s = summary(df, on_at(48, [1]))  # on at minute 5: lead 15
    assert s["events_short_history"] == 1 and s["events_censored"] == 0
    assert s["events_known"] == 1
    assert s["detected"] == 1 and s["sensitivity"] == 1.0
    assert s["lead_median_min"] == 15


# ------------------------------------------------------------- 11. long-on alarm edge case


def test_long_on_alarm_is_false_and_still_detects_at_lead_h():
    df = trace(flat(60, range(30, 34)))  # onset 150
    score = score_alarms(df, on_at(60, range(12, 30)), H, RULES)  # on 60..145
    assert statuses(score) == ["false"]  # (60, 120] holds no onset
    s = summarize_alarms(score, RULES)
    assert s["detected"] == 1 and s["lead_median_min"] == H
    assert s["detections_from_early_alarm"] == 1


# --------------------------------------------------------------------- 12. 15-min sensors


@pytest.mark.parametrize(("on_idx", "lead"), [(18, 30), (19, 15)])
def test_15_min_sensor_lead_time_in_minutes(on_idx, lead):
    df = trace(flat(30, [20]), step=15)  # onset at minute 300
    s = summary(df, on_at(30, [on_idx]))
    assert s["detected"] == 1 and s["lead_median_min"] == lead


@pytest.mark.parametrize(("lows", "n_events"), [([20, 22], 1), ([20, 23], 2)])
def test_15_min_sensor_separation_needs_more_than_30_min(lows, n_events):
    df = trace(flat(30, lows), step=15)  # 30 min apart -> one event; 45 min -> two
    assert len(find_events(df, 70, RULES.event_separation_min)) == n_events


def test_15_min_sensor_on_for_two_hours_is_exactly_one_alarm():
    df = trace(flat(24), step=15)
    score = score_alarms(df, on_at(24, range(4, 13)), H, RULES)  # on 60..180
    assert len(score.alarms) == 1


# ---------------------------------------------------------------- 13. per-day denominator


def test_monitored_days_come_from_observed_readings():
    five = trace(flat(288), patient="p01", step=5)
    fifteen = trace(flat(96), patient="p05", step=15)
    assert score_alarms(five, np.zeros(288, bool), H, RULES).monitored_days == pytest.approx(1.0)
    assert score_alarms(fifteen, np.zeros(96, bool), H, RULES).monitored_days == pytest.approx(1.0)
    both = pd.concat([five, fifteen], ignore_index=True)
    on = np.zeros(len(both), dtype=bool)
    on[5] = True  # one false alarm on p01
    s = summary(both, on)
    assert s["monitored_days"] == pytest.approx(2.0)
    assert s["false_alarms_per_day"] == pytest.approx(0.5)
    assert s["alarms_per_day"] == pytest.approx(0.5)


def test_gap_shortens_monitored_days():
    g = flat(288)
    g[:144] = np.nan  # half the day unobserved
    assert score_alarms(trace(g), np.zeros(144, bool), H, RULES).monitored_days == pytest.approx(
        0.5
    )


# ---------------------------------------------------------------- 14. persistence as alarm


def test_persistence_as_alarm_is_all_in_event_with_no_warning():
    g = flat(48, range(24, 28))
    score = score_alarms(trace(g), g < 70, H, RULES)
    assert set(statuses(score)) == {"in_event"}
    s = summarize_alarms(score, RULES)
    assert (s["true_alarms"], s["false_alarms"], s["detected"]) == (0, 0, 0)


def test_persistence_on_two_events_40_min_apart_detects_neither():
    # event 1 at 120..135, event 2 at 175..190: event 1's on rows sit in event 2's
    # [onset - H, onset) window but lie inside an event span, so they never count
    g = flat(60, [*range(24, 28), *range(35, 39)])
    score = score_alarms(trace(g), g < 70, H, RULES)
    s = summarize_alarms(score, RULES)
    assert s["events_known"] == 2
    assert s["detected"] == 0
    assert (s["in_event_alarms"], s["true_alarms"], s["false_alarms"]) == (2, 0, 0)


# ------------------------------------------------------------------- 15. consensus events


def test_event_duration_and_consensus_row():
    five_single = trace(flat(48, [24]), patient="p01")
    five_three = trace(flat(48, range(24, 27)), patient="p02")
    fifteen_single = trace(flat(30, [20]), patient="p05", step=15)
    df = pd.concat([five_single, five_three, fifteen_single], ignore_index=True)
    events = find_events(df, 70, 30).set_index(schema.PATIENT_ID)
    assert events.loc["p01", "duration_min"] == 5
    assert events.loc["p02", "duration_min"] == 15
    assert events.loc["p05", "duration_min"] == 15
    score = score_alarms(df, np.zeros(len(df), dtype=bool), H, RULES)
    assert summarize_alarms(score, RULES)["events"] == 3
    assert summarize_alarms(score, RULES, event_min_duration_min=15)["events"] == 2


# -------------------------------------------------------------------- 16. threshold rule


def _calibration_day() -> tuple[pd.DataFrame, np.ndarray]:
    """One 5-min day: background p 0.15, isolated spikes 0.25, 0.25, 0.45, 0.65 (false
    alarms), one known event near the end. At 0.1 the model is on all day (one alarm), so
    false alarms/day over the grid 0.1 .. 0.9 is 1, 4, 2, 2, 1, 1, 0, 0, 0."""
    df = trace(flat(288, range(280, 284)))
    p = np.full(288, 0.15)
    p[[20, 60, 100, 140]] = [0.25, 0.25, 0.45, 0.65]
    return df, p


def _rule(**kw) -> AlarmConfig:
    rule = {"max_false_alarms_per_day": 1.0, "grid": [0.1, 0.9, 0.1]}
    rule |= {"min_calib_events": 1, "min_calib_days": 0.5} | kw
    return AlarmConfig(threshold_rule=rule)


def test_threshold_rule_picks_lowest_point_meeting_the_ceiling_everywhere_above():
    df, p = _calibration_day()
    res = resolve_threshold(df, p, H, _rule(), fallback=0.42)
    assert res["source"] == "calibration_rule"
    assert res["value"] == pytest.approx(0.5)  # not 0.1, where the all-day run merges
    assert res["calib"]["false_alarms_per_day"] == pytest.approx(1.0)


def test_threshold_rule_falls_back_with_too_few_calibration_events():
    df, p = _calibration_day()
    res = resolve_threshold(df, p, H, _rule(min_calib_events=10), fallback=0.42)
    assert res["source"] == "config_fallback" and res["value"] == pytest.approx(0.42)


def test_threshold_rule_falls_back_with_too_few_calibration_days():
    df, p = _calibration_day()
    res = resolve_threshold(df, p, H, _rule(min_calib_days=7), fallback=0.42)
    assert res["source"] == "config_fallback" and res["value"] == pytest.approx(0.42)


def test_threshold_rule_takes_highest_grid_point_when_ceiling_is_never_met():
    df, p = _calibration_day()
    p[200] = 0.95  # on even at 0.9
    res = resolve_threshold(df, p, H, _rule(max_false_alarms_per_day=0.0), fallback=0.42)
    assert res["source"] == "ceiling_not_met" and res["value"] == pytest.approx(0.9)


def test_operating_curve_over_the_grid():
    df, p = _calibration_day()
    curve = operating_curve(df, p, H, _rule())
    assert curve["threshold"].tolist() == pytest.approx([0.1 * k for k in range(1, 10)])
    assert curve["false_alarms_per_day"].tolist() == pytest.approx([1, 4, 2, 2, 1, 1, 0, 0, 0])


# ------------------------------------------------------------------------- row order


def test_score_alarms_ignores_row_order_and_leaves_the_input_unchanged():
    a = trace(flat(60, [*range(24, 28), 50]), patient="p01")
    b = trace(flat(30, [20]), patient="p05", step=15)
    c = trace(flat(24, [3]), start=200, patient="p01", segment=1)
    df = pd.concat([a, b, c], ignore_index=True)
    on = np.zeros(len(df), dtype=bool)
    on[[5, 20, 21, 40, 75, 90]] = True
    expected = score_alarms(df, on, H, RULES)

    perm = np.random.default_rng(3).permutation(len(df))
    shuffled = df.iloc[perm]
    before = shuffled.copy()
    got = score_alarms(shuffled, on[perm], H, RULES)
    pd.testing.assert_frame_equal(shuffled, before)

    def canon(frame: pd.DataFrame, by: str) -> pd.DataFrame:
        keys = [schema.PATIENT_ID, schema.SEGMENT_ID, by]
        return frame.sort_values(keys).reset_index(drop=True)

    pd.testing.assert_frame_equal(canon(got.events, "onset"), canon(expected.events, "onset"))
    pd.testing.assert_frame_equal(
        canon(got.alarms, schema.TIMESTAMP), canon(expected.alarms, schema.TIMESTAMP)
    )
    assert got.monitored_days == expected.monitored_days
    assert summarize_alarms(got, RULES) == summarize_alarms(expected, RULES)


# ------------------------------------------------------------------- 17. false-low block


def test_false_low_block_counts():
    ref = np.array([65, 75, 85, 100, 60], dtype=float)
    pred = np.array([60, 65, 69, 120, 80], dtype=float)
    b = false_low_block(ref, pred, monitored_days=2.0, low_mgdl=70, near_miss_mgdl=80)
    assert b["n"] == 5 and b["n_pred_below_low"] == 3
    assert b["n_false_low"] == 2 and b["false_low_share"] == pytest.approx(2 / 3)
    assert b["n_false_low_near_miss"] == 1
    assert b["false_low_share_near_miss"] == pytest.approx(1 / 3)
    assert b["false_low_per_day"] == pytest.approx(1.0)


def test_false_low_block_without_low_predictions_has_nan_share():
    b = false_low_block(np.array([100.0]), np.array([100.0]), 1.0, 70, 80)
    assert b["n_pred_below_low"] == 0 and np.isnan(b["false_low_share"])
    assert b["false_low_per_day"] == 0.0


# ------------------------------------------------------------------- 18. time in range


def test_time_in_range_bounds_are_inclusive():
    g = np.array([69.9, 70.0, 180.0, 180.1])
    assert time_in_range(g, EvalConfig()) == pytest.approx(0.5)


def test_time_in_range_ignores_missing_readings():
    assert time_in_range(np.array([100.0, np.nan, 50.0]), EvalConfig()) == pytest.approx(0.5)


# ---------------------------------------------------------------------- 19. bootstrap


def _three_days():
    days = []
    for d in range(3):
        g = flat(288, range(120, 124))  # event at minute 600 of each day
        days.append(trace(g, start=1440 * d))
    df = pd.concat(days, ignore_index=True)
    on = np.zeros(len(df), dtype=bool)
    on[[116, 288 + 116]] = True  # days 0 and 1 warned 20 min ahead
    on[2 * 288 + 20] = True  # day 2: a false alarm, event missed
    return df, on


def test_bootstrap_is_deterministic_and_brackets_the_point_estimate():
    df, on = _three_days()
    score = score_alarms(df, on, H, RULES)
    a = bootstrap_alarms(score, resamples=500, ci_level=0.95, seed=7)
    b = bootstrap_alarms(score, resamples=500, ci_level=0.95, seed=7)
    assert a == b
    assert a["n_blocks"] == 3
    assert a["sensitivity"]["value"] == pytest.approx(2 / 3)
    assert a["false_alarms_per_day"]["value"] == pytest.approx(1 / 3)
    for key in ("sensitivity", "false_alarms_per_day", "ppv"):
        lo, hi = a[key]["ci"]
        assert lo <= a[key]["value"] <= hi


# ------------------------------------------------------------------- config pins (rule 4)


def test_config_pins_the_pre_registered_alarm_rules():
    cfg = load_config(REPO_ROOT / "config.yaml")
    a = cfg.eval.alarm
    assert (a.event_separation_min, a.refractory_min, a.consensus_min_duration_min) == (30, 30, 15)
    assert a.threshold_rule.max_false_alarms_per_day == 1.0
    assert list(a.threshold_rule.grid) == [0.05, 0.95, 0.05]
    assert (a.threshold_rule.min_calib_events, a.threshold_rule.min_calib_days) == (10, 7)
    assert list(a.lead_bins_min) == [15, 30]
    assert a.near_miss_mgdl == 80
    assert cfg.eval.lead_time_max_min is None


def test_lead_time_max_min_must_equal_the_model_horizon():
    raw = {"run": {"name": "x"}, "model": {"horizon_min": 60}}
    Config.model_validate(raw | {"eval": {"lead_time_max_min": 60}})
    Config.model_validate(raw | {"eval": {"lead_time_max_min": None}})
    with pytest.raises(ValueError, match="lead_time_max_min"):
        Config.model_validate(raw | {"eval": {"lead_time_max_min": 30}})
