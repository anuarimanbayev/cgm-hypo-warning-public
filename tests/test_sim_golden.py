"""Cross-machine reproducibility of the simulator, with tolerance (review change 1).

numpy's exp and its random generators may differ in the last bit between CPU code paths
(AVX2 vs AVX-512), and one bit can flip a rescue decision or a 0.1 mmol/L rounding. So this
is not a bit-exact hash. Against a pinned reference of a small cohort (2 patients x 3 days,
simulated data only, regenerable from the seed) it requires:

- the same NaN pattern of glucose readings;
- the same insulin and carb entries (slot and amount);
- glucose equal on >= 99.9 % of readings and never more than 0.2 mmol/L off.

The exact, single-machine check (same seed twice -> same parquet sha256) lives in
tests/test_sim_schema.py. Regenerate the reference with
``python tests/test_sim_golden.py --write`` only after an intended model change.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cgm.config import SimKnobs, load_config
from cgm.data import schema
from cgm.sim import simulate_cohort

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent / "data" / "sim_golden_reference.json"
SEED, N_PATIENTS, DAYS = 11, 2, 3
KNOBS = SimKnobs(intake_shortfall_p=0.15, rescue_delay_median_min=20)
MIN_EQUAL_SHARE = 0.999
MAX_DIFF_TENTHS = 2  # 0.2 mmol/L


def fingerprint() -> dict:
    sim = load_config(REPO_ROOT / "config.yaml").sim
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


def compare(current: dict, reference: dict) -> dict:
    """Tolerance numbers of ``current`` against ``reference``."""
    assert sorted(current) == sorted(reference)
    readings = equal = 0
    max_diff = 0
    nan_mismatch = entry_mismatch = 0
    for pid, ref in reference.items():
        cur = current[pid]
        a, b = ref["glucose_tenths_mmol"], cur["glucose_tenths_mmol"]
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            if (x is None) != (y is None):
                nan_mismatch += 1
                continue
            if x is None:
                continue
            readings += 1
            equal += x == y
            max_diff = max(max_diff, abs(x - y))
        for kind in ("insulin", "carbs"):
            if set(ref[kind]) != set(cur[kind]) or any(
                abs(ref[kind][s] - cur[kind][s]) > 1e-9 for s in ref[kind]
            ):
                entry_mismatch += 1
    return {
        "readings": readings,
        "equal_share": equal / readings if readings else 1.0,
        "max_diff_tenths": max_diff,
        "nan_mismatch": nan_mismatch,
        "entry_mismatch": entry_mismatch,
    }


def test_simulator_reproduces_the_pinned_reference_within_tolerance() -> None:
    reference = json.loads(REFERENCE.read_text())
    result = compare(fingerprint(), reference)
    assert result["nan_mismatch"] == 0, result
    assert result["entry_mismatch"] == 0, result
    assert result["equal_share"] >= MIN_EQUAL_SHARE, result
    assert result["max_diff_tenths"] <= MAX_DIFF_TENTHS, result


if __name__ == "__main__":
    if "--write" in sys.argv:
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE.write_text(json.dumps(fingerprint(), separators=(",", ":"), sort_keys=True))
        print(REFERENCE)
    else:
        print(json.dumps(compare(fingerprint(), json.loads(REFERENCE.read_text())), indent=2))
