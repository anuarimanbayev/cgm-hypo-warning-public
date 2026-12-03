"""Report wording from the resolved split (v2.0/dataset-option). The BrisT1D strings are
pinned verbatim from main (c64017c), where they were hardcoded."""

from __future__ import annotations

from pathlib import Path

from cgm.config import ThresholdVerdict, load_config
from cgm.eval import lopo, wording

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
BRISTOL = load_config(CONFIG)
SIM = load_config(CONFIG, ["dataset=sim_t2dm"])
FOLD = BRISTOL.split.model_copy(
    update={"val_patients": None, "test_patients": None, "lopo_test_patient": "p05"}
)

MAIN_CALIBRATION_NOTE = (
    "p06 drives early stopping for gbt_reg and its weighted variants (whose stopping "
    "loss is weighted by p06's targets); no weight value was chosen on it"
)
MAIN_FIXED_NOTE = "fixed split: six training patients, calibrated on unseen p06"
MAIN_LOPO_NOTES = [
    "each fold's test patient is unseen; n = 9 patients gives wide intervals and a "
    "percentile bootstrap over nine patients under-covers",
    "later_period arm: trains on eight patients' fit periods and calibrates on their "
    "later periods (seen patients); the fixed split trains on six and calibrates on "
    "unseen p06",
    "rotated arm: the next patient id (wrapping) calibrates on its whole timeline; seven train",
]


def test_bristol_strings_are_the_ones_main_hardcoded() -> None:
    assert wording.calibration_val_note(BRISTOL) == MAIN_CALIBRATION_NOTE
    fold_cfg = BRISTOL.model_copy(update={"split": FOLD})  # a LOPO fold snapshot
    assert wording.calibration_val_note(fold_cfg) == MAIN_CALIBRATION_NOTE
    assert wording.fixed_split_note(BRISTOL, 9) == MAIN_FIXED_NOTE
    assert wording.lopo_notes(BRISTOL, 9) == MAIN_LOPO_NOTES
    assert wording.only_because_key(BRISTOL.dataset.fixed_val_patients) == "only_because_of_p06"


def test_old_fold_snapshot_without_dataset_words_like_main() -> None:
    raw = BRISTOL.model_dump(mode="json")
    raw.pop("dataset")
    old = type(BRISTOL).model_validate(raw)
    assert wording.lopo_notes(old, 9) == MAIN_LOPO_NOTES


def test_sim_strings_name_sim_patients_only() -> None:
    texts = [
        wording.calibration_val_note(SIM),
        wording.fixed_split_note(SIM, 9),
        *wording.lopo_notes(SIM, 9),
    ]
    joined = " ".join(texts)
    assert "s03" in joined and "p0" not in joined and "p1" not in joined
    assert wording.fixed_split_note(SIM, 9).startswith("fixed split: six training patients")


def test_counts_follow_the_number_of_folds() -> None:
    notes = wording.lopo_notes(SIM, 12)
    assert "n = 12 patients" in notes[0] and "over twelve patients" in notes[0]
    assert "trains on eleven patients'" in notes[1] and "trains on nine and" in notes[1]
    assert notes[2].endswith("ten train")


def test_threshold_verdict_key_follows_the_calibration_patients() -> None:
    records = [{"r": 0.5, "source": "rule", "calib_false_alarms_per_day": 1.0}] * 6
    default = lopo.threshold_verdict(records, 0.6, ThresholdVerdict())
    assert "only_because_of_p06" in default
    sim = lopo.threshold_verdict(records, 0.6, ThresholdVerdict(), calibration=["s03"])
    assert "only_because_of_s03" in sim and "only_because_of_p06" not in sim
    assert wording.only_because(sim) == ("s03", sim["only_because_of_s03"])


def test_labels_only_for_simulated_data() -> None:
    assert wording.simulated_banner(BRISTOL) is None and wording.dataset_block(BRISTOL) is None
    banner = wording.simulated_banner(SIM)
    assert banner == (
        "SIMULATED DATA, Simulated T2DM (realistic, coverage gate failed): validates the "
        "pipeline, not clinical skill"
    )
    assert wording.dataset_block(SIM)["preset"] == "realistic"
    assert wording.dataset_block(SIM)["status"] == "coverage gate failed"


def test_number_words() -> None:
    assert [wording.number_word(n) for n in (0, 6, 9, 20, 21)] == [
        "zero",
        "six",
        "nine",
        "twenty",
        "21",
    ]
    assert wording.join_ids(["s04", "s06"]) == "s04 and s06"


def test_partial_lopo_run_counts_training_patients_from_the_cohort() -> None:
    # cgm cv --folds s04,s06 on a 9-patient cohort: the bootstrap covers the 2 tested patients,
    # but every fold still trains on the other 8 (found in the v2.0/dataset-option smoke)
    notes = wording.lopo_notes(SIM, 2, 9)
    assert notes[0].startswith("each fold's test patient is unseen; n = 2 patients")
    assert "trains on eight patients' fit periods" in notes[1]
    assert "the fixed split trains on six and calibrates on unseen s03" in notes[1]
    assert notes[2].endswith("seven train")
    assert wording.lopo_notes(SIM, 9) == wording.lopo_notes(SIM, 9, 9)


def test_cohort_size_reads_the_dataset_record(tmp_path) -> None:
    import json

    import pandas as pd

    from cgm import cv

    cfg = SIM.model_copy(update={"data": SIM.data.model_copy(update={"processed_dir": tmp_path})})
    assert cv._cohort_size(cfg, 2) == 2  # no data: the fold count
    pd.DataFrame({"patient_id": ["s01", "s01", "s02", "s03"]}).to_parquet(
        tmp_path / "stitched.parquet"
    )
    assert cv._cohort_size(cfg, 2) == 3  # no record: the parquet's patients
    (tmp_path / "dataset.json").write_text(
        json.dumps({"patients": [f"s0{i}" for i in range(1, 10)]})
    )
    assert cv._cohort_size(cfg, 2) == 9
