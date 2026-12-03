"""Golden reference for the simulated dataset's own settings (v2.0/dataset-option).

The top-level sim: block keeps its reference (tests/test_sim_golden.py). This pins the
``datasets.sim_t2dm`` entry merged over it (spread basal log, and any later lever), with the
same tolerance rules, on 7 patients (every regimen, both sensor rates) x 6 days. Regenerate
with ``python -m tests.test_sim_golden_dataset --write`` only after an intended change, in its
own commit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cgm.config import load_config
from cgm.data import schema
from cgm.sim import simulate_cohort

from .test_sim_golden import KNOBS, MAX_DIFF_TENTHS, MIN_EQUAL_SHARE, SEED, compare

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent / "data" / "sim_golden_reference_sim_t2dm.json"
N_PATIENTS, DAYS = 7, 6


def fingerprint() -> dict:
    sim = load_config(REPO_ROOT / "config.yaml", ["dataset=sim_t2dm"]).sim
    frame = simulate_cohort(sim, n_patients=N_PATIENTS, days=DAYS, seed=SEED, knobs=KNOBS).frame
    out = {}
    for pid, part in frame.groupby(schema.PATIENT_ID, sort=True):
        g = part[schema.GLUCOSE].to_numpy()
        tenths = np.rint(g / schema.MMOL_TO_MGDL * 10)
        ins = part[schema.INSULIN].to_numpy()
        carbs = part[schema.CARBS].to_numpy()
        out[str(pid)] = {
            "glucose_tenths_mmol": [None if np.isnan(v) else int(v) for v in tenths],
            "insulin": {str(i): float(ins[i]) for i in np.flatnonzero(ins > 0)},
            "carbs": {str(i): float(carbs[i]) for i in np.flatnonzero(~np.isnan(carbs))},
        }
    return out


def test_simulated_dataset_reproduces_its_reference_within_tolerance() -> None:
    result = compare(fingerprint(), json.loads(REFERENCE.read_text()))
    assert result["nan_mismatch"] == 0, result
    assert result["entry_mismatch"] == 0, result
    assert result["equal_share"] >= MIN_EQUAL_SHARE, result
    assert result["max_diff_tenths"] <= MAX_DIFF_TENTHS, result


if __name__ == "__main__":
    if "--write" in sys.argv:
        REFERENCE.write_text(json.dumps(fingerprint(), separators=(",", ":"), sort_keys=True))
        print(REFERENCE)
    else:
        print(json.dumps(compare(fingerprint(), json.loads(REFERENCE.read_text())), indent=2))
