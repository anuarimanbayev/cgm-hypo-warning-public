"""Load and validate config.yaml.

The config is the single source of experiment settings. Column names are deliberately not
part of it; they live in :mod:`cgm.data.schema`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_serializer, model_validator

from cgm.data import schema


class RunConfig(BaseModel):
    name: str
    artifacts_dir: Path = Path("artifacts")
    seed: int = 42

    @property
    def run_dir(self) -> Path:
        return self.artifacts_dir / self.name


class DataConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    patients: list[str] | None = None  # None = every patient in train.csv
    sampling_minutes: int = Field(5, gt=0)
    max_gap_minutes: int = Field(30, gt=0)

    @property
    def stitched_path(self) -> Path:
        return self.processed_dir / "stitched.parquet"


class SplitConfig(BaseModel):
    val_patient_frac: float = Field(0.15, ge=0, lt=1)
    test_patient_frac: float = Field(0.15, ge=0, lt=1)
    val_patients: list[str] | None = None  # explicit lists override the fractions
    test_patients: list[str] | None = None
    time_holdout_frac: float = Field(0.2, gt=0, lt=1)
    purge_gap_minutes: int = Field(420, ge=0)
    # LOPO fold (cgm cv sets these per fold; null = the fixed split above)
    lopo_test_patient: str | None = None
    # later_period: the training patients' holdout rows calibrate (headline);
    # rotated: the next patient id in sorted order (wrapping) calibrates, whole timeline
    lopo_calibration: Literal["later_period", "rotated"] = "later_period"

    @model_validator(mode="after")
    def _fracs_leave_room_for_train(self) -> SplitConfig:
        if self.val_patient_frac + self.test_patient_frac >= 1:
            raise ValueError("val_patient_frac + test_patient_frac must leave patients for train")
        if self.lopo_test_patient is not None and (self.val_patients or self.test_patients):
            raise ValueError("a LOPO fold (lopo_test_patient) takes no val_patients/test_patients")
        if self.val_patients and self.test_patients:
            overlap = set(self.val_patients) & set(self.test_patients)
            if overlap:
                raise ValueError(f"patients in both val and test: {sorted(overlap)}")
        return self


class LabelConfig(BaseModel):
    hypo_threshold_mgdl: float = Field(70, gt=0)
    horizons_min: list[int] = Field(default_factory=lambda: [30, 60])
    event_rule: Literal["any", "consecutive"] = "any"
    min_consecutive: int = Field(1, ge=1)
    # hypo levels (v1.1/model-battery): l2 = lowest reading in the window < this, l1 = l0
    # and not l2; used by the battery only, never by make_labels
    level2_mgdl: float = Field(54, gt=0)

    @model_validator(mode="after")
    def _horizons_positive(self) -> LabelConfig:
        if not self.horizons_min or any(h <= 0 for h in self.horizons_min):
            raise ValueError("horizons_min must be a non-empty list of positive minutes")
        return self


class FeatureConfig(BaseModel):
    lag_steps: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows_min: list[int] = Field(default_factory=lambda: [15, 30, 60])
    insulin_action_hours: float = Field(4.0, gt=0)
    carb_absorption_hours: float = Field(2.0, gt=0)
    time_of_day: bool = True
    # model-input switches for the LOPO ablation; the frame itself is never changed
    include_sampling_min: bool = True
    sensor_blind: bool = False  # drop lag/diff columns whose offset is not a multiple of 15 min
    # How a slot without a pump value enters the pump-derived features (v2.1/brist1d-open):
    # zero = missing insulin / carbs count as 0 (every run before the option); missing = IOB and
    # COB are NaN where the pump has no insulin value, plus a 0/1 pump_observed feature.
    missing_pump: Literal["zero", "missing"] = "zero"

    @model_serializer(mode="wrap")
    def _zero_is_not_written(self, handler):  # noqa: ANN001, ANN202
        # zero-mode snapshots dump exactly as before the option existed
        out = handler(self)
        if isinstance(out, dict) and self.missing_pump == "zero":
            out.pop("missing_pump", None)
        return out

    @model_validator(mode="after")
    def _lags_are_past_only(self) -> FeatureConfig:
        # Rule 2: a lag of 0 or negative would look at the present or the future.
        if any(lag < 1 for lag in self.lag_steps):
            raise ValueError("lag_steps must all be >= 1 (past-only features)")
        return self


class ModelConfig(BaseModel):
    name: str = "gbt"
    horizon_min: int = Field(60, gt=0)  # one model per horizon; must be in labels.horizons_min
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def active_params(self) -> dict[str, Any]:
        return self.params.get(self.name, {})


class SampleWeightConfig(BaseModel):
    """Fit-time weight from the training target only: ``low_weight`` if glucose at t + h is
    below ``threshold_mgdl`` (strict, as for the hypo label), else 1. ``none`` = unweighted."""

    scheme: Literal["none", "step"] = "none"
    threshold_mgdl: float = Field(70, gt=0)


class WeightedVariant(BaseModel):
    """A weighted copy of an unweighted forecast model, scored next to it."""

    base: str
    low_weight: float | Literal["auto"]  # auto = (# target >= threshold) / (# below), fit rows

    @model_validator(mode="after")
    def _weight_at_least_one(self) -> WeightedVariant:
        if self.low_weight != "auto" and self.low_weight < 1:
            raise ValueError("low_weight must be >= 1 or 'auto'")
        return self


class WeightingDecision(BaseModel):
    """Pre-registered rule for keeping a weighted variant (see config.yaml)."""

    resamples: int = Field(2000, ge=100)
    ci_level: float = Field(0.95, gt=0, lt=1)
    max_ab_drop_at_or_above_low_pts: float = Field(1.0, ge=0)


class ForecastConfig(BaseModel):
    """Glucose forecast head: one regressor per (model, horizon), graded with Clarke."""

    horizons_min: list[int] = Field(default_factory=lambda: [30, 60])
    models: list[str] = Field(default_factory=lambda: ["persistence", "hgb_reg", "gbt_reg"])
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    sample_weight: SampleWeightConfig = SampleWeightConfig()
    weighted_models: dict[str, WeightedVariant] = Field(default_factory=dict)
    decision: WeightingDecision = WeightingDecision()

    @model_validator(mode="after")
    def _horizons_on_both_sensor_grids(self) -> ForecastConfig:
        # 15-min sensors only have a reading every 15 min, so t + h must land on one
        if not self.horizons_min or any(h <= 0 or h % 15 for h in self.horizons_min):
            raise ValueError("forecast.horizons_min must be positive multiples of 15 minutes")
        if not self.models or len(set(self.models)) != len(self.models):
            raise ValueError("forecast.models must be a non-empty list without duplicates")
        for name, variant in self.weighted_models.items():
            if name in self.models:
                raise ValueError(f"weighted model {name!r} clashes with an unweighted model")
            if variant.base not in self.models:
                raise ValueError(f"weighted model {name!r}: base {variant.base!r} not in models")
        return self


class ImbalanceConfig(BaseModel):
    strategy: Literal["none", "class_weight", "focal"] = "class_weight"
    positive_weight: float | Literal["auto"] = "auto"


class CalibrationConfig(BaseModel):
    method: Literal["none", "platt", "isotonic"] = "isotonic"
    fit_on: Literal["val"] = "val"


class ThresholdRule(BaseModel):
    """Pre-registered alarm threshold rule, applied on the calibration patient only."""

    max_false_alarms_per_day: float = Field(1.0, ge=0)
    grid: tuple[float, float, float] = (0.05, 0.95, 0.05)  # start, stop (inclusive), step
    min_calib_events: int = Field(10, ge=0)  # fewer known-onset events -> config fallback
    min_calib_days: float = Field(7, ge=0)  # fewer monitored days -> config fallback

    @model_validator(mode="after")
    def _grid_is_a_probability_range(self) -> ThresholdRule:
        start, stop, step = self.grid
        if not (0 < start <= stop < 1 and step > 0):
            raise ValueError(
                "threshold_rule.grid must be (start, stop, step) with 0 < start <= stop < 1"
            )
        return self


class AlarmBootstrap(BaseModel):
    resamples: int = Field(2000, ge=100)
    ci_level: float = Field(0.95, gt=0, lt=1)


class AlarmConfig(BaseModel):
    """Event, alarm and threshold rules for the alarm scorer (``eval/clinical.py``)."""

    event_separation_min: int = Field(30, ge=0)
    refractory_min: int = Field(30, ge=0)
    consensus_min_duration_min: int = Field(15, ge=0)  # second event row, event side only
    lead_bins_min: list[int] = Field(default_factory=lambda: [15, 30])
    near_miss_mgdl: float = Field(80, gt=0)  # regressor false-low band: ref >= this
    threshold_rule: ThresholdRule = ThresholdRule()
    bootstrap: AlarmBootstrap = AlarmBootstrap()


class EvalConfig(BaseModel):
    alarm_threshold: float = Field(0.5, gt=0, lt=1)  # fallback when the rule cannot resolve
    tir_range_mgdl: tuple[float, float] = (70, 180)
    lead_time_max_min: int | None = Field(None, gt=0)  # None = model.horizon_min
    report_rmse: bool = True
    alarm: AlarmConfig = AlarmConfig()


class DefaultKRule(BaseModel):
    """Pre-registered default-K rule for the weighted regressors (see config.yaml)."""

    # K label -> model name, in tie-break order (smaller K first)
    candidates: dict[str, str] = Field(
        default_factory=lambda: {"1": "hgb_reg", "10": "hgb_reg_w10", "auto": "hgb_reg_wauto"}
    )
    gbt_candidates: dict[str, str] = Field(
        default_factory=lambda: {"1": "gbt_reg", "10": "gbt_reg_w10", "auto": "gbt_reg_wauto"}
    )
    max_false_low_per_day: float = Field(1.0, ge=0)
    max_false_low_share: float = Field(0.5, ge=0, le=1)
    cap_horizons_min: list[int] = Field(default_factory=lambda: [30, 60])
    sensitivity_horizon_min: int = Field(30, gt=0)


class AblationRule(BaseModel):
    """Pre-registered sampling_min / sensor-blind verdict, read on the 15-min folds only."""

    margins: dict[str, float] = Field(
        default_factory=lambda: {"pr_auc": 0.02, "ab_low": 2.0, "sensitivity": 0.05}
    )
    min_folds: int = Field(2, ge=1)  # of the 15-min folds, with the same sign
    max_cost: dict[str, float] = Field(  # 5-min folds' mean loss allowed for adoption
        default_factory=lambda: {"pr_auc": 0.01, "ab_low": 1.0}
    )


class ThresholdVerdict(BaseModel):
    """Pre-registered reading of question (a): r = test / calibration false alarms per day."""

    arm: Literal["rotated", "later_period"] = "rotated"  # the verdict reads this arm
    ratio_cut: float = Field(1.0, gt=0)  # median r below: conservative; above: optimistic
    min_usable_folds: int = Field(5, ge=1)  # fewer usable folds -> "insufficient"


class CVConfig(BaseModel):
    """Leave-one-patient-out evaluation (``cgm cv``); see docs/plans/v1.1-lopo-cv.md."""

    bootstrap: AlarmBootstrap = AlarmBootstrap()  # patients resampled, not patient-days
    default_k: DefaultKRule = DefaultKRule()
    threshold_verdict: ThresholdVerdict = ThresholdVerdict()
    ablation: AblationRule = AblationRule()


BatteryMetric = Literal[
    # classifier rows (and any row with an alarm: sensitivity, false alarms/day)
    "pr_auc",
    "brier",
    "sensitivity",
    "false_alarms_per_day",
    "raw_ece",
    "cal_ece",
    "l1_pr_auc",
    "l2_pr_auc",
    "lead_paired",
    # regressor rows
    "rmse",
    "ab_low",
    "false_low_per_day",
    "rmse_gap_growth",
    # rule cells
    "l2_claim",
    "ovo_dominated",
]
BatteryPrediction = Literal[
    "winner",
    "loser",
    "indistinguishable",
    "not_winner",
    "not_loser",
    "claim_not_met",
    "dominated",
]


class BatteryCell(BaseModel):
    """One pre-registered comparison: ``family`` vs ``vs`` on ``metric`` at horizon ``h``."""

    id: str
    family: str
    vs: str
    metric: BatteryMetric
    h: int = Field(gt=0)
    predict: BatteryPrediction

    @model_validator(mode="after")
    def _prediction_fits_the_metric(self) -> BatteryCell:
        rule_cells = {"l2_claim": "claim_not_met", "ovo_dominated": "dominated"}
        expected = rule_cells.get(self.metric)
        if expected is not None and self.predict != expected:
            raise ValueError(f"cell {self.id}: {self.metric} cells predict {expected!r}")
        if expected is None and self.predict in rule_cells.values():
            raise ValueError(f"cell {self.id}: {self.predict!r} only fits a rule cell")
        return self


class BatteryVerdictRule(BaseModel):
    """Pre-registered verdict rule for one cell (see config.yaml, battery.verdict)."""

    resamples: int = Field(2000, ge=100)
    ci_level: float = Field(0.95, gt=0, lt=1)
    min_better_folds: int = Field(6, ge=1)  # of the nine folds
    level_min_test_events: int = Field(10, ge=0)  # l1 / l2 fold eligibility
    level_fold_share: float = Field(2 / 3, gt=0, le=1)  # ceil(share * eligible folds)
    level_min_eligible_folds: int = Field(5, ge=1)  # fewer: pooled interval only
    paired_lead_min_common_events: int = Field(5, ge=1)  # fewer: the fold counts as neither
    ece_bins: int = Field(10, ge=2)


class QuantileConfig(BaseModel):
    levels: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    point: float = 0.5
    low_guard: float = 0.2
    min_gap_mgdl: float = Field(1.0, gt=0)

    @model_validator(mode="after")
    def _levels_are_a_grid(self) -> QuantileConfig:
        lv = self.levels
        if len(lv) < 2 or lv != sorted(set(lv)) or not all(0 < t < 1 for t in lv):
            raise ValueError("quantile.levels must be >= 2 increasing values in (0, 1)")
        if self.point not in lv or self.low_guard not in lv:
            raise ValueError("quantile.point and quantile.low_guard must be grid levels")
        return self


class FamilyLists(BaseModel):
    core: list[str]
    extended: list[str] = Field(default_factory=list)


class GateConfig(BaseModel):
    """The battery's reference rows must reproduce these LOPO roots before any verdict."""

    fold: str = "p05"  # the timed fold, checked first
    exact: list[str] = Field(default_factory=lambda: ["hgb", "hgb_reg", "persistence"])
    rel_tol: dict[str, float] = Field(default_factory=lambda: {"gbt": 1e-5})
    classifier_roots: dict[str, dict[int, Path]] = Field(default_factory=dict)
    regressor_root: Path | None = None


class BatteryConfig(BaseModel):
    """Classical model battery on the LOPO folds (``cgm battery``); see
    docs/plans/v1.1-model-battery.md. Pre-registered before any battery run."""

    name: str = "battery"  # artifacts/<name>/lopo
    horizons_min: list[int] = Field(default_factory=lambda: [30, 60])
    classifiers: FamilyLists
    regressors: FamilyLists
    raw_diagnostic: list[str] = Field(default_factory=list)  # <family>_none rows, l0 only
    level2_cumulative: list[str] = Field(default_factory=list)  # <family>_cum rows
    level_decompositions: list[Literal["l1_band", "ovr", "multinomial", "ovo"]] = Field(
        default_factory=list
    )
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    quantile: QuantileConfig = QuantileConfig()
    near_miss_l2_mgdl: float = Field(64, gt=0)
    verdict: BatteryVerdictRule = BatteryVerdictRule()
    gate: GateConfig = GateConfig()
    budget_hours: dict[str, float] = Field(default_factory=lambda: {"core": 1.5, "total": 2.5})
    cells: list[BatteryCell] = Field(default_factory=list)
    hypotheses: dict[str, list[str]] = Field(default_factory=dict)  # name -> cell ids

    @model_validator(mode="after")
    def _cells_and_hypotheses_agree(self) -> BatteryConfig:
        ids = [c.id for c in self.cells]
        if len(ids) != len(set(ids)):
            raise ValueError("battery.cells ids must be unique")
        referenced = {i for refs in self.hypotheses.values() for i in refs}
        unknown = referenced - set(ids)
        if unknown:
            raise ValueError(f"hypotheses reference unknown cells: {sorted(unknown)}")
        orphan = set(ids) - referenced
        if orphan:
            raise ValueError(f"cells in no hypothesis: {sorted(orphan)}")
        bad_h = {c.id for c in self.cells if c.h not in self.horizons_min}
        if bad_h:
            raise ValueError(f"cells at a horizon the battery does not run: {sorted(bad_h)}")
        return self


# LightGBM runtime keys and their aliases; set only under lightgbm:, never inside params
LIGHTGBM_RUNTIME_KEYS = (
    "num_threads",
    "n_jobs",
    "nthread",
    "num_thread",
    "nthreads",
    "deterministic",
    "force_col_wise",
    "force_row_wise",
)


class LightGBMRuntime(BaseModel):
    """Runtime for every LightGBM fit (gbt, gbt_reg and its variants, battery gbt heads).

    ``deterministic`` only promises the same trees at the same thread count, so the count is
    fixed here, never derived from ``--jobs`` or the machine. ``force_col_wise`` replaces
    LightGBM's fit-time timing test between col-wise and row-wise histograms."""

    num_threads: int = Field(gt=0)
    deterministic: bool = True
    force_col_wise: bool = True


class FindingsConfig(BaseModel):
    """``cgm findings`` (v1.1/findings-cards): aggregate result roots in, cards out."""

    out_dir: Path = Path("docs/findings")
    min_bin_count: int = Field(10, ge=1)
    # documents every rendered number must already be stated in
    stated_in: list[Path] = [
        Path("README.md"),
        Path("docs/plans/v1.1-lopo-cv-results.md"),
        Path("docs/plans/v1.1-model-battery-results.md"),
        Path("docs/plans/v1.1-lgbm-cleanup-results.md"),
    ]
    battery: Path = Path("artifacts/lc_battery/lopo")
    runs: dict[str, Path] = {
        "gbt_60": Path("artifacts/lc_all_gbt"),
        "gbt_30": Path("artifacts/lc_all_gbt_h30"),
        "hgb_60": Path("artifacts/lc_all_hgb"),
        "hgb_30": Path("artifacts/lc_all_hgb_h30"),
    }
    forecast_run: str = "gbt_60"  # the run with every forecast regressor
    ablation: dict[str, Path] = {
        "a": Path("artifacts/lc_abl_a_hgb_h30"),
        "b": Path("artifacts/lc_abl_b_hgb_h30"),
        "a_60": Path("artifacts/lc_abl_a_hgb"),
        "b_60": Path("artifacts/lc_abl_b_hgb"),
    }

    @model_validator(mode="after")
    def _forecast_run_is_a_run(self) -> FindingsConfig:
        if self.forecast_run not in self.runs:
            raise ValueError(f"findings.forecast_run {self.forecast_run!r} is not in runs")
        return self


# ------------------------------------------------------------------ T2DM simulator

REGIMENS = ("met", "met_su", "basal", "basal_bolus")
Regimen = Literal["met", "met_su", "basal", "basal_bolus"]
SIM_CLIP_MMOL = (2.2, 22.2)  # one sensor range for every simulated sensor (40-400 mg/dL)


class Dist(BaseModel):
    """A per-patient (or per-event) draw. ``lognormal``: median and coefficient of
    variation; ``normal``: mean = ``median`` and ``sd``. cv = 0 / sd = 0 is a fixed value.
    Draws are clipped to [lo, hi] when given."""

    kind: Literal["lognormal", "normal"] = "lognormal"
    median: float
    cv: float = Field(0.0, ge=0)
    sd: float = Field(0.0, ge=0)
    lo: float | None = None
    hi: float | None = None

    @model_validator(mode="after")
    def _bounds_hold_the_median(self) -> Dist:
        if self.lo is not None and self.hi is not None and not self.lo <= self.hi:
            raise ValueError("Dist: lo must be <= hi")
        if self.kind == "lognormal" and self.median <= 0:
            raise ValueError("Dist: a lognormal median must be positive")
        return self


class SimPreset(BaseModel):
    """Regimen mix and per-level hypo targets (CGM events per patient-week)."""

    regimen_mix: dict[Regimen, float]
    targets_per_week: dict[Literal["l0", "l2"], float]

    @model_validator(mode="after")
    def _mix_and_targets(self) -> SimPreset:
        if any(v <= 0 for v in self.regimen_mix.values()):
            raise ValueError("sim preset: regimen shares must be positive (leave a regimen out)")
        if abs(sum(self.regimen_mix.values()) - 1) > 1e-9:
            raise ValueError("sim preset: regimen_mix must sum to 1")
        if set(self.targets_per_week) != {"l0", "l2"}:
            raise ValueError("sim preset: targets_per_week needs l0 and l2")
        if not 0 < self.targets_per_week["l2"] < self.targets_per_week["l0"]:
            raise ValueError("sim preset: need 0 < l2 target < l0 target")
        return self


class SimCalibration(BaseModel):
    """Deterministic hypo-knob calibration on a cohort with seeds disjoint from the emitted
    one. A target outside the bounds is reported as not reached, never chased."""

    n_patients: int = Field(18, ge=1, le=99)
    days: int = Field(28, ge=1)
    rounds: int = Field(3, ge=1)
    iterations: int = Field(8, ge=1)
    k1_bounds: tuple[float, float] = (0.0, 0.6)
    k2_bounds_min: tuple[float, float] = (5.0, 120.0)
    tolerance_rel: float = Field(0.2, ge=0)
    tolerance_abs_per_week: float = Field(0.03, ge=0)

    @model_validator(mode="after")
    def _bounds_ordered(self) -> SimCalibration:
        lo, hi = self.k1_bounds
        if not 0 <= lo < hi <= 1:
            raise ValueError("sim.calibration.k1_bounds must satisfy 0 <= lo < hi <= 1")
        lo, hi = self.k2_bounds_min
        if not 0 < lo < hi:
            raise ValueError("sim.calibration.k2_bounds_min must satisfy 0 < lo < hi")
        return self


class SimKnobs(BaseModel):
    """The two hypo knobs. null = set by calibration for the preset.

    K1 ``intake_shortfall_p``: per planned, not-skipped meal (snacks included), the
    probability that only a fraction U(behaviour.shortfall_fraction) of the planned carbs is
    eaten; the dose and the log use the planned carbs.
    K2 ``rescue_delay_median_min``: median of the per-episode rescue delay (lognormal)."""

    intake_shortfall_p: float | None = Field(None, ge=0, le=1)
    rescue_delay_median_min: float | None = Field(None, gt=0)


class SuDeescalation(BaseModel):
    """Sulfonylurea de-escalation (v2.0/dataset-option, lever 1; parameters pre-registered in
    docs/plans/v2.0-dataset-option-results.md section 3, never tuned). After
    ``min_episodes`` rescue episodes (hypos the patient noticed) within a trailing
    ``window_days``, the breakfast SU dose steps to the next value of ``steps`` from the next
    day; the count restarts after each step; no re-escalation. Active from burn-in."""

    enabled: bool = False
    min_episodes: int = Field(2, ge=1)
    window_days: int = Field(7, ge=1)
    steps: list[float] = Field(default_factory=lambda: [0.5, 0.0])

    @model_validator(mode="after")
    def _steps_go_down(self) -> SuDeescalation:
        doses = [1.0, *self.steps]
        falls = all(b < a for a, b in zip(doses, doses[1:], strict=False))
        if not self.steps or not falls or doses[-1] < 0:
            raise ValueError("su_deescalation.steps must fall strictly from 1.0 and stay >= 0")
        return self


class SimBehaviour(BaseModel):
    """Meals, logging, dosing, exercise and rescue. Times are minutes since local midnight."""

    meal_times_min: dict[str, int] = Field(
        default_factory=lambda: {"breakfast": 450, "lunch": 750, "snack": 930, "dinner": 1140}
    )
    meal_carbs_g: dict[str, float] = Field(
        default_factory=lambda: {"breakfast": 45, "lunch": 60, "snack": 20, "dinner": 70}
    )
    meal_skip_p: dict[str, float] = Field(
        default_factory=lambda: {"breakfast": 0.08, "lunch": 0.10, "snack": 0.0, "dinner": 0.03}
    )
    snack_p: float = Field(0.35, ge=0, le=1)
    meal_shift_sd_min: float = Field(45, ge=0)  # per patient
    meal_jitter_sd_min: float = Field(30, ge=0)  # per day
    carbs_cv_between: float = Field(0.25, ge=0)
    carbs_cv_day: float = Field(0.30, ge=0)
    shortfall_fraction: tuple[float, float] = (0.2, 0.6)
    meal_unlogged_p: float = Field(0.15, ge=0, le=1)
    unlogged_meal_bolus_p: float = Field(0.5, ge=0, le=1)
    carb_error_log_mean: float = -0.10
    carb_error_log_sd: float = Field(0.25, ge=0)
    exercise_per_week: float = Field(2.0, ge=0)
    exercise_duration_min: tuple[float, float] = (30, 60)
    exercise_intensity: tuple[float, float] = (0.5, 1.0)
    dose_omitted_p: float = Field(0.03, ge=0, le=1)  # not taken, not logged
    dose_unlogged_p: float = Field(0.05, ge=0, le=1)  # taken, logged as 0.0
    basal_time_min: int = 1320
    # how a taken, logged basal dose appears in insulin_units: one pen entry at injection
    # ("pen", v2.0/t2dm-simulator) or dose / 288 per 5-min slot over the next 24 h
    # ("spread_24h", pump-like, v2.0/dataset-option Part C). Absorption is the same.
    basal_log: Literal["pen", "spread_24h"] = "pen"
    basal_shift_sd_min: float = Field(60, ge=0)
    basal_jitter_sd_min: float = Field(30, ge=0)
    prebolus_min: tuple[int, int] = (0, 15)
    metformin_with_basal_p: float = Field(0.8, ge=0, le=1)
    metformin_with_basal_bolus_p: float = Field(0.5, ge=0, le=1)
    fpg_target_mgdl: Dist = Dist(median=120, cv=0.10, lo=100, hi=150)
    titration_aggressiveness: Dist = Dist(median=1.0, cv=0.08, lo=0.85, hi=1.3)
    icr_rule: float = Field(500, gt=0)  # ICR = rule / TDD
    icr_bounds_g_per_u: tuple[float, float] = (5, 25)
    basal_share_of_tdd: float = Field(0.5, gt=0, le=1)
    basal_max_u_per_kg: float = Field(0.5, gt=0)  # titration ceiling (overbasalization)
    rescue_threshold_mgdl: float = Field(70, gt=0)
    rescue_asleep_threshold_mgdl: float = Field(54, gt=0)
    sleep_window_min: tuple[int, int] = (1380, 420)  # 23:00 -> 07:00
    rescue_carbs_g: float = Field(15, gt=0)
    rescue_repeat_min: int = Field(15, gt=0)
    rescue_delay_cv: float = Field(0.6, ge=0)
    rescue_logged_p: float = Field(0.5, ge=0, le=1)
    su_deescalation: SuDeescalation = SuDeescalation()


class SiDaily(BaseModel):
    """A1 (v2.0/simulator-hypo-fidelity, results doc section 3.1): a per-day multiplier m_d on
    insulin sensitivity SI in the insulin-action equation. ln m_d = mu + u_d with
    u_d = phi u_(d-1) + sqrt(1 - phi^2) sigma z_d, sigma^2 = ln(1 + cv^2), mu = -sigma^2 / 2
    (so E[m_d] = 1 and CV(m_d) = cv); days start at ``day_start_min`` (04:00). Titration
    uses the nominal SI. Source: assumption (unverified: Visentin et al. 2018, UVA/Padova
    S2017 day-to-day SI variability, T1D; cv 0.20 and phi 0.5 from neither, no T2DM source).
    Off by default: the top-level sim: block stays the v2.0/t2dm-simulator baseline."""

    enabled: bool = False
    cv: float = Field(0.20, gt=0)
    phi: float = Field(0.5, ge=0, lt=1)
    day_start_min: int = Field(240, ge=0, lt=1440)


class SimPhysiology(BaseModel):
    """Compartment-model parameters (docs/plans/v2.0-t2dm-simulator.md section 2)."""

    bw_kg: Dist = Dist(kind="normal", median=90, sd=15, lo=60, hi=140)
    vg_dl_per_kg: Dist = Dist(median=1.6)
    # M1 failure, mechanism change (plan doc): constant insulin-independent uptake Uii and
    # UVA/Padova-form EGP = max(0, kp1 - kp2 G - kp3 Id), Id = I delayed at rate ki
    uii_mg_per_kg_min: Dist = Dist(median=1.0)
    kp2_per_min: Dist = Dist(median=0.0025)
    ki_per_min: float = Field(0.0086, gt=0)
    kp3: float = Field(0.008, ge=0)  # mg/dL/min per uU/mL of delayed insulin
    # round 3: tissue uptake Vm0 G / (Km0 + G); Vm0 derived. Km0 = 225.59 mg/kg at VG 1.6,
    # fixed in mg/dL (identification-pass correction: VG must not move it)
    km0_mgdl: float = Field(140.99375, gt=0)
    p2_per_min: Dist = Dist(median=0.025)
    n_per_min: Dist = Dist(median=0.14)
    vi_l_per_kg: Dist = Dist(median=0.12)
    # joint severity draw: one latent z_s per patient; beta and SI fall, basal EGP rises
    severity_corr: float = Field(0.6, ge=0, lt=1)  # beta and SI fall as G_untreated rises
    severity_redraw_margin_mgdl: float = Field(20, ge=0)  # insulin: G_untreated >= target + this
    max_severity_redraws: int = Field(20, ge=0)
    beta_by_regimen: dict[Regimen, Dist] = Field(
        default_factory=lambda: {
            "met": Dist(median=0.5, cv=0.3, lo=0.03, hi=0.9),
            "met_su": Dist(median=0.35, cv=0.3, lo=0.03, hi=0.9),
            "basal": Dist(median=0.25, cv=0.3, lo=0.03, hi=0.9),
            "basal_bolus": Dist(median=0.12, cv=0.3, lo=0.03, hi=0.9),
        }
    )
    si_by_regimen: dict[Regimen, Dist] = Field(  # /min per uU/mL
        default_factory=lambda: {
            "met": Dist(median=2.0e-4, cv=0.4),
            "met_su": Dist(median=1.7e-4, cv=0.4),
            "basal": Dist(median=1.4e-4, cv=0.4),
            "basal_bolus": Dist(median=1.1e-4, cv=0.4),
        }
    )
    # severity variable (candidate B): untreated fasting glucose, mg/dL; egp0 is derived
    g_untreated_by_regimen: dict[Regimen, Dist] = Field(
        default_factory=lambda: {
            "met": Dist(median=150, cv=0.15, lo=126, hi=350),
            "met_su": Dist(median=170, cv=0.15, lo=126, hi=350),
            "basal": Dist(median=230, cv=0.15, lo=126, hi=350),
            "basal_bolus": Dist(median=250, cv=0.15, lo=126, hi=350),
        }
    )
    i_max_uu_ml: float = Field(100, gt=0)
    k_beta_mgdl: float = Field(150, gt=0)
    hill: int = Field(3, ge=1)
    tau_y_min: float = Field(15, gt=0)
    f_su: float = Field(0.25, ge=0)
    su_ka_tau_min: float = Field(90, gt=0)
    su_half_life_h: Dist = Dist(median=9, cv=0.25)
    m_met: Dist = Dist(median=0.24, cv=0.15, lo=0.15, hi=0.30)
    a_dawn: Dist = Dist(median=0.15, cv=0.4, lo=0.0, hi=0.3)
    dawn_center_min: int = 300
    dawn_sd_min: float = Field(90, gt=0)
    c_cr: float = Field(2.0, ge=0)
    g_cr_mgdl: float = Field(70, gt=0)
    k_r_per_min: float = Field(0.0005, ge=0)
    g_r_mgdl: float = Field(180, gt=0)
    a_g: float = Field(0.8, gt=0, le=1)
    tau_g_min: Dist = Dist(median=40, cv=0.25, lo=20, hi=90)  # per meal
    tau_i_min: float = Field(55, gt=0)
    tau_b_h: float = Field(5, gt=0)
    e_ex: float = Field(1.0, ge=0)
    s_ex: float = Field(0.5, ge=0)
    tau_ex_min: float = Field(120, gt=0)
    max_rate_dt: float = Field(0.3, gt=0)  # draw raises if any rate x dt exceeds this
    g_floor_mgdl: float = Field(10, gt=0)  # numerical guard only; hits are counted
    si_daily: SiDaily = SiDaily()  # A1, day-to-day SI variability (off = baseline)


class SimSensor(BaseModel):
    """CGM sensor: lag, noise, per-session calibration error, wear, dropouts, range."""

    tau_s_min: Dist = Dist(median=7, cv=0.3, lo=4, hi=12)
    noise_phi: float = Field(0.7, ge=0, lt=1)  # AR(1) per 5-min reading
    noise_abs_mgdl: float = Field(4.0, ge=0)
    noise_rel: float = Field(0.05, ge=0)
    gain_sd: float = Field(0.04, ge=0)
    offset_sd_mgdl: float = Field(4.0, ge=0)
    drift_sd: float = Field(0.02, ge=0)  # gain change over one wear
    wear_days: dict[int, int] = Field(default_factory=lambda: {5: 10, 15: 14})
    warmup_min: dict[int, int] = Field(default_factory=lambda: {5: 120, 15: 60})
    dropout_rate_per_day: float = Field(0.5, ge=0)
    dropout_median_min: float = Field(20, gt=0)
    dropout_log_sd: float = Field(1.0, ge=0)
    single_missing_p: float = Field(0.01, ge=0, lt=1)
    fifteen_min_every: int = Field(3, ge=0)  # k is 15-min if k % every == every - 1

    @model_validator(mode="after")
    def _both_rates_described(self) -> SimSensor:
        for name in ("wear_days", "warmup_min"):
            if set(getattr(self, name)) != {5, 15}:
                raise ValueError(f"sim.sensor.{name} needs keys 5 and 15")
        return self


IDENT_THETA = ("s_si", "i_max", "k_beta", "tau_y", "vg")


class IdentTarget(BaseModel):
    """One pre-registered identification target. Residual r = ln(sim / value) / sigma
    (scale log) or (sim - value) / sigma (scale linear). Only role ``train`` enters the loss;
    ``holdout`` is scored after the fit and reported with its residual."""

    value: float = Field(gt=0)
    sigma: float = Field(gt=0)
    scale: Literal["log", "linear"]
    role: Literal["train", "holdout"]
    experiment: Literal["E1", "E2", "E3"]
    source: str


class IdentBound(BaseModel):
    start: float = Field(gt=0)
    lo: float = Field(gt=0)
    hi: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> IdentBound:
        if not self.lo <= self.start <= self.hi:
            raise ValueError("identification bound needs lo <= start <= hi")
        return self


class FpgWindow(BaseModel):
    """E1 inclusion window on untreated fasting glucose: mean +- 1 SD of Basu's T2DM group."""

    mean_mgdl: float = Field(gt=0)
    sd_mgdl: float = Field(gt=0)
    label: str

    @property
    def lo(self) -> float:
        return self.mean_mgdl - self.sd_mgdl

    @property
    def hi(self) -> float:
        return self.mean_mgdl + self.sd_mgdl


class SimIdentification(BaseModel):
    """Identification pass (docs/plans/v2.0-t2dm-simulator-identification.md): 5 global
    parameters fitted once on a dedicated cohort (seed purpose IDENTIFY) against the
    pre-registered training targets; the fidelity card stays held out."""

    n_per_regimen: int = Field(12, ge=1)
    targets: dict[str, IdentTarget]
    theta: dict[str, IdentBound]
    # s_si multiplies these pre-fit SI medians (1/min per uU/mL), so a refit after the fitted
    # values are written into physiology starts from the same base
    si_base_by_regimen: dict[Regimen, float]
    # E1: Basu 2009 meal protocol, drug-free met / met_su draws, dawn bump off
    e1_glucose_g_per_kg: float = Field(1.2, gt=0)
    e1_gut_tau_min: float = Field(25, gt=0)
    e1_hours: int = Field(6, ge=1)
    e1_fpg_window: FpgWindow
    # E2: Riddle 2003 treat-to-target ratio
    e2_inclusion_fpg_mgdl: float = Field(140, gt=0)
    e2_target_fpg_mgdl: float = Field(117, gt=0)
    # E3: correction factor x TDD; twin runs with / without one rapid dose
    e3_basal_time_min: int = Field(1320, ge=0, lt=1440)
    e3_dose_u: float = Field(1.0, gt=0)
    e3_dose_minute: int = Field(1620, ge=0)  # day-1 03:00 from the run start (day-0 00:00)
    e3_window_h: int = Field(6, ge=1)
    # Nelder-Mead on log theta, fixed initial simplex (start x (1 + simplex_step))
    simplex_step: float = Field(0.1, gt=0)
    xatol: float = Field(1e-3, gt=0)
    fatol: float = Field(1e-3, gt=0)
    maxfev: int = Field(600, ge=1)
    # pre-registered reading: fitted VG above this is a structural stand-in, not physiology
    vg_structural_above: float = Field(2.5, gt=0)

    @model_validator(mode="after")
    def _theta_names(self) -> SimIdentification:
        if set(self.theta) != set(IDENT_THETA):
            raise ValueError(f"sim.identification.theta needs exactly {IDENT_THETA}")
        if not any(t.role == "train" for t in self.targets.values()):
            raise ValueError("sim.identification.targets needs at least one train target")
        return self


class CoverageGate(BaseModel):
    """Event-coverage gate on an emitted simulated cohort (v2.0/dataset-option), evaluated on
    the CGM frame before any model run; see docs/plans/v2.0-dataset-option-results.md.

    G1: >= ``min_patients`` patients with >= ``min_events_per_patient`` l0 events.
    G2: no patient carries more than ``max_patient_share`` of the cohort's l0 events.
    G3: every LOPO fold's fit period (later_period arm) and the fixed split's train fit hold
        >= ``min_fit_events`` l0 events and >= ``min_fit_positive_rows`` l0-positive
        usable rows at ``horizon_min``."""

    min_events_per_patient: int = Field(10, ge=1)
    min_patients: int = Field(5, ge=0)
    max_patient_share: float = Field(0.4, gt=0, le=1)
    horizon_min: int = Field(60, gt=0)
    min_fit_events: int = Field(20, ge=0)
    min_fit_positive_rows: int = Field(100, ge=0)


class SimConfig(BaseModel):
    """Seeded T2DM simulator (``cgm simulate``); docs/plans/v2.0-t2dm-simulator.md.

    The emitted frame holds CANONICAL_COLUMNS only; latent truth never leaves memory."""

    seed: int = 20261116
    preset: str = "realistic"
    n_patients: int = Field(9, ge=1, le=99)
    days: int = Field(90, ge=1)
    burn_in_days: int = Field(3, ge=0)
    dt_min: float = Field(1.0, gt=0, le=1)
    out_dir: Path = Path("data/sim/realistic")
    presets: dict[str, SimPreset]
    calibration: SimCalibration = SimCalibration()
    knobs: SimKnobs = SimKnobs()
    behaviour: SimBehaviour = SimBehaviour()
    physiology: SimPhysiology = SimPhysiology()
    sensor: SimSensor = SimSensor()
    identification: SimIdentification | None = None
    coverage_gate: CoverageGate = CoverageGate()

    @model_validator(mode="after")
    def _preset_and_step(self) -> SimConfig:
        if self.preset not in self.presets:
            raise ValueError(f"sim.preset {self.preset!r} is not in sim.presets")
        steps = 5 / self.dt_min
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("sim.dt_min must divide the 5-minute grid")
        return self

    @property
    def active_preset(self) -> SimPreset:
        return self.presets[self.preset]


DATASET_KINDS = ("bristol_raw", "simulator", "bristol_open")
DATASET_BLOCKS = (
    "run",
    "data",
    "split",
    "features",
    "battery",
    "sim",
)  # an entry may override these
DATASET_META = ("kind", "label", "public", "id_prefix", "status", "spans")
# the only top-level key an --overlay file may carry (v2.1/brist1d-open: the git-ignored bridge)
OVERLAY_KEYS = ("datasets",)

# the status a simulated dataset must carry while its emitted cohort fails the coverage gate
GATE_FAILED_STATUS = "coverage gate failed"


class DatasetInfo(BaseModel):
    """The resolved data source, recorded in every config snapshot (v2.0/dataset-option).

    The defaults are BrisT1D's, so a snapshot written before this field existed loads as
    BrisT1D and still equals a freshly resolved BrisT1D config."""

    name: str = "bristol_t1d"
    kind: Literal["bristol_raw", "simulator", "bristol_open"] = "bristol_raw"
    label: str = "BrisT1D (T1D)"
    public: bool = False
    id_prefix: str = Field("p", pattern=r"^[a-z]$")
    preset: str | None = None  # simulator preset; None for real data
    # a qualifier shown in every label, e.g. GATE_FAILED_STATUS (checked by prepare-data)
    status: str | None = None
    # the dataset entry's fixed split (report wording only; a LOPO fold has none of its own)
    fixed_val_patients: list[str] = Field(default_factory=lambda: ["p06"])
    fixed_test_patients: list[str] = Field(default_factory=lambda: ["p05", "p11"])
    # BrisT1D-Open bridge only (v2.1/brist1d-open, amendment A1): per patient, the bins kept,
    # [[start, end), ...] in days from the file's first local midnight. None = whole files.
    spans: dict[str, list[list[float]]] | None = None

    @property
    def simulated(self) -> bool:
        return self.kind == "simulator"

    @property
    def synthetic_timestamps(self) -> bool:
        """False for BrisT1D-Open, whose real dates are never shown or committed."""
        return schema.TIMESTAMPS_ARE_SYNTHETIC_BY_KIND[self.kind]

    @property
    def display(self) -> str:
        """``Simulated T2DM (realistic)`` / ``Simulated T2DM (realistic, coverage gate
        failed)`` / ``BrisT1D (T1D)``."""
        quals = [q for q in (self.preset, self.status) if q]
        return f"{self.label} ({', '.join(quals)})" if quals else self.label


class Config(BaseModel):
    dataset: DatasetInfo = DatasetInfo()
    run: RunConfig
    data: DataConfig = DataConfig()
    split: SplitConfig = SplitConfig()
    labels: LabelConfig = LabelConfig()
    features: FeatureConfig = FeatureConfig()
    model: ModelConfig = ModelConfig()
    forecast: ForecastConfig = ForecastConfig()
    imbalance: ImbalanceConfig = ImbalanceConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    eval: EvalConfig = EvalConfig()
    cv: CVConfig = CVConfig()
    battery: BatteryConfig | None = None
    findings: FindingsConfig = FindingsConfig()
    # None = LightGBM's own defaults (every run before v1.1/lgbm-cleanup)
    lightgbm: LightGBMRuntime | None = None
    # T2DM simulator (cgm simulate); None = no sim block
    sim: SimConfig | None = None

    @model_validator(mode="after")
    def _simulated_dataset_names_its_preset(self) -> Config:
        d = self.dataset
        if d.simulated and (self.sim is None or d.preset != self.sim.preset):
            raise ValueError("a simulator dataset needs a sim: block and records its preset")
        if not d.simulated and d.preset is not None:
            raise ValueError(f"dataset {d.name!r} is not simulated but names a preset")
        return self

    @model_validator(mode="after")
    def _lightgbm_runtime_has_one_source(self) -> Config:
        for where, params in (
            ("model.params.gbt", self.model.params.get("gbt", {})),
            ("forecast.params.gbt_reg", self.forecast.params.get("gbt_reg", {})),
        ):
            clash = sorted(set(params) & set(LIGHTGBM_RUNTIME_KEYS))
            if clash:
                raise ValueError(f"{where} sets {clash}; LightGBM runtime belongs under lightgbm:")
        return self

    @model_validator(mode="after")
    def _levels_need_the_any_rule(self) -> Config:
        # l1 / l2 are read off the lowest reading in the window, i.e. the "any" rule
        if self.battery is not None:
            if self.labels.event_rule != "any":
                raise ValueError("hypo levels (battery:) need labels.event_rule = any")
            if not self.labels.level2_mgdl < self.labels.hypo_threshold_mgdl:
                raise ValueError("labels.level2_mgdl must be below labels.hypo_threshold_mgdl")
        return self

    @model_validator(mode="after")
    def _model_horizon_is_labelled(self) -> Config:
        if self.model.horizon_min not in self.labels.horizons_min:
            raise ValueError(
                f"model.horizon_min={self.model.horizon_min} is not in "
                f"labels.horizons_min={self.labels.horizons_min}"
            )
        # a shorter look-ahead would call alarms false that the label calls positive
        lead = self.eval.lead_time_max_min
        if lead is not None and lead != self.model.horizon_min:
            raise ValueError(
                f"eval.lead_time_max_min={lead} must equal model.horizon_min="
                f"{self.model.horizon_min} (or be null)"
            )
        return self


def _apply_override(raw: dict[str, Any], dotted_key: str, value: str) -> None:
    """Set ``raw[a][b][c] = value`` for ``dotted_key='a.b.c'``, parsing value as YAML."""
    parts = dotted_key.split(".")
    node = raw
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(value)


def check_listed_ids(cfg: Config) -> None:
    """Every patient id the config names carries the dataset's prefix (plan section 5,
    guard 2). Run by :func:`load_config`; a run's snapshot is checked when it was loaded."""
    pat = re.compile(rf"^{re.escape(cfg.dataset.id_prefix)}\d{{2}}$")
    named = {
        "data.patients": cfg.data.patients or [],
        "split.val_patients": cfg.split.val_patients or [],
        "split.test_patients": cfg.split.test_patients or [],
        "split.lopo_test_patient": [cfg.split.lopo_test_patient]
        if cfg.split.lopo_test_patient
        else [],
        "battery.gate.fold": [cfg.battery.gate.fold] if cfg.battery else [],
    }
    for where, ids in named.items():
        bad = [i for i in ids if not pat.match(i)]
        if bad:
            raise ValueError(
                f"{where} {bad}: dataset {cfg.dataset.name!r} needs id prefix "
                f"{cfg.dataset.id_prefix!r}"
            )


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """``over`` merged into a copy of ``base``: dicts recursively, anything else replaced."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_dataset(raw: dict[str, Any]) -> dict[str, Any]:
    """Merge the selected ``datasets:`` entry into the top-level blocks; return a new dict
    with ``dataset`` set to the resolved :class:`DatasetInfo` fields and no ``datasets``.

    Without a ``datasets:`` block the dict is returned unchanged (a run's config snapshot is
    already resolved)."""
    if "datasets" not in raw:
        if isinstance(raw.get("dataset"), str):
            raise ValueError("dataset is named but the config has no datasets: block")
        return raw
    out = {k: v for k, v in raw.items() if k != "datasets"}
    entries = raw["datasets"] or {}
    name = raw.get("dataset", DatasetInfo().name)
    if not isinstance(name, str):
        raise ValueError("dataset must name an entry of datasets:")
    if name not in entries:
        raise ValueError(f"dataset {name!r} is not in datasets: {sorted(entries)}")
    for key, each in entries.items():
        unknown = set(each or {}) - set(DATASET_BLOCKS) - set(DATASET_META)
        if unknown:
            raise ValueError(f"datasets.{key}: unknown keys {sorted(unknown)}")
    entry = entries[name] or {}
    for block in DATASET_BLOCKS:
        if block in entry:
            out[block] = _deep_merge(out.get(block) or {}, entry[block])
    info: dict[str, Any] = {"name": name, **{k: entry[k] for k in DATASET_META if k in entry}}
    split = out.get("split") or {}
    info["fixed_val_patients"] = list(split.get("val_patients") or [])
    info["fixed_test_patients"] = list(split.get("test_patients") or [])
    if info.get("kind") == "simulator":
        info["preset"] = (out.get("sim") or {}).get("preset")
    out["dataset"] = info
    return out


def _is_dataset_key(key: str) -> bool:
    return key == "dataset" or key.startswith("datasets.")


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    overlays: list[str | Path] | None = None,
) -> Config:
    """Load ``config.yaml``, resolve the selected dataset, apply ``key.path=value`` overrides.

    Order: ``overlays`` (YAML files holding ``datasets:`` entries only, deep-merged into the
    file, e.g. the git-ignored BrisT1D-Open bridge), then ``dataset`` / ``datasets.*``
    overrides, then the dataset entry is merged over the top-level blocks, then every other
    override, so an explicit override on a resolved key wins."""
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    for overlay in overlays or []:
        extra = yaml.safe_load(Path(overlay).read_text()) or {}
        stray = sorted(set(extra) - set(OVERLAY_KEYS))
        if stray:
            raise ValueError(f"overlay {overlay}: only {list(OVERLAY_KEYS)} allowed, got {stray}")
        raw = _deep_merge(raw, extra)
    parsed = []
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not key or not _:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        parsed.append((key.strip(), value.strip()))
    for key, value in parsed:
        if _is_dataset_key(key):
            _apply_override(raw, key, value)
    raw = resolve_dataset(raw)
    for key, value in parsed:
        if not _is_dataset_key(key):
            _apply_override(raw, key, value)
    info = raw.get("dataset")
    if isinstance(info, dict) and info.get("kind") == "simulator":  # after a sim.preset override
        info["preset"] = (raw.get("sim") or {}).get("preset")
    cfg = Config.model_validate(raw)
    check_listed_ids(cfg)
    return cfg
