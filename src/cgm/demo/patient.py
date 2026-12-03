"""Which simulated patient the demo page shows (v2.0/public-demo plan, "Demo patient rule").

Fixed in the plan before the cohort was regenerated: the patient with the most
plasma-confirmed l0 events in the cohort's ``coverage_gate.json``
(``plasma.confirmed_per_patient``), ties to the lowest id. It reads that one aggregate field
only: no trace, no alarm, no model output. No eligible patient stops the build; there is no
fallback.
"""

from __future__ import annotations

from typing import Any


class NoEligiblePatient(ValueError):
    """No patient has a plasma-confirmed l0 event: the rule picks nobody."""


def select_demo_patient(gate: dict[str, Any]) -> str:
    counts: dict[str, int] = (gate.get("plasma") or {}).get("confirmed_per_patient") or {}
    best = max(counts.values(), default=0)
    if best < 1:
        raise NoEligiblePatient(
            "no patient has a plasma-confirmed l0 event in coverage_gate.json: stop and ask "
            "(the demo patient rule has no fallback)"
        )
    return min(pid for pid, n in counts.items() if n == best)
