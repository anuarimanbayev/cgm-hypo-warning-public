"""Report sentences built from the resolved split, so no report hardcodes a patient id
(v2.0/dataset-option). For BrisT1D every sentence is byte-identical to the text it replaced
(pinned in tests/test_wording.py).

``fixed_val`` is the dataset's fixed-split calibration patients
(``cfg.dataset.fixed_val_patients``). A LOPO fold's snapshot has no val list of its own, and
the replaced text named the fixed split's calibration patient in fold outputs too; that
behaviour is kept (see the results doc, open questions).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cgm.config import Config

_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()

ONLY_BECAUSE_PREFIX = "only_because_of_"


def number_word(n: int) -> str:
    return _WORDS[n] if 0 <= n < len(_WORDS) else str(n)


def join_ids(ids: Sequence[str]) -> str:
    ids = list(ids)
    if not ids:
        return "the calibration patient"
    return ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " and " + ids[-1]


def fixed_val(cfg: Config) -> list[str]:
    return list(cfg.split.val_patients or cfg.dataset.fixed_val_patients)


def _n_fixed_train(cfg: Config, n_patients: int) -> int:
    fixed = len(cfg.dataset.fixed_val_patients) + len(cfg.dataset.fixed_test_patients)
    return n_patients - fixed


def calibration_val_note(cfg: Config) -> str:
    v = join_ids(fixed_val(cfg))
    return (
        f"{v} drives early stopping for gbt_reg and its weighted variants (whose stopping "
        f"loss is weighted by {v}'s targets); no weight value was chosen on it"
    )


def fixed_split_note(cfg: Config, n_patients: int) -> str:
    return (
        f"fixed split: {number_word(_n_fixed_train(cfg, n_patients))} training patients, "
        f"calibrated on unseen {join_ids(cfg.dataset.fixed_val_patients)}"
    )


def lopo_notes(cfg: Config, n_folds: int, n_patients: int | None = None) -> list[str]:
    """``n_folds`` tested patients (the bootstrap resamples them); ``n_patients`` in the
    cohort (training counts). They differ only in a partial run (``cgm cv --folds``)."""
    k = n_folds
    n = n_folds if n_patients is None else n_patients
    return [
        f"each fold's test patient is unseen; n = {k} patients gives wide intervals and a "
        f"percentile bootstrap over {number_word(k)} patients under-covers",
        f"later_period arm: trains on {number_word(n - 1)} patients' fit periods and "
        "calibrates on their later periods (seen patients); the fixed split trains on "
        f"{number_word(_n_fixed_train(cfg, n))} and calibrates on unseen "
        f"{join_ids(cfg.dataset.fixed_val_patients)}",
        "rotated arm: the next patient id (wrapping) calibrates on its whole timeline; "
        f"{number_word(n - 2)} train",
    ]


def only_because_key(calibration: Sequence[str]) -> str:
    """``only_because_of_p06`` for BrisT1D: the threshold verdict's fixed-split flag."""
    ids = list(calibration)
    return ONLY_BECAUSE_PREFIX + ("_".join(ids) if ids else "calibration_patient")


def only_because(verdict: dict[str, Any]) -> tuple[str, Any]:
    """(the patients named in the flag's key, its value) from a threshold verdict."""
    (key,) = [k for k in verdict if k.startswith(ONLY_BECAUSE_PREFIX)]
    return key.removeprefix(ONLY_BECAUSE_PREFIX).replace("_", ", "), verdict[key]


def dataset_block(cfg: Config) -> dict[str, Any] | None:
    """The ``dataset`` key of a simulated run's JSON outputs; None (no key) for real data,
    so BrisT1D outputs keep their bytes."""
    if not cfg.dataset.simulated:
        return None
    return {
        "name": cfg.dataset.name,
        "kind": cfg.dataset.kind,
        "preset": cfg.dataset.preset,
        "status": cfg.dataset.status,
        "public": cfg.dataset.public,
        "id_prefix": cfg.dataset.id_prefix,
        "label": cfg.dataset.display,
        "banner": simulated_banner(cfg),
    }


def simulated_banner(cfg: Config) -> str | None:
    """First line of a simulated run's printed report; None for real data."""
    if not cfg.dataset.simulated:
        return None
    return f"SIMULATED DATA, {cfg.dataset.display}: validates the pipeline, not clinical skill"
