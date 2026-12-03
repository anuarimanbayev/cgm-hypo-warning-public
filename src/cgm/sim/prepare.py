"""``cgm prepare-data`` for a simulated dataset: the seeded cohort into ``data.processed_dir``
with its ``sim_metadata.json``, its ``dataset.json`` record and the coverage-gate report
``coverage_gate.json`` (v2.0/dataset-option).

The gate (G1-G3 on CGM events, G1 / G2 on plasma-confirmed events; results doc sections 1
and 7) is evaluated on the emitted cohort before any model run. The dataset's ``status``
must say whether it failed: a failing cohort without ``status: coverage gate failed`` (or a
passing one with it) is refused, so no simulated output is labelled better than its gate."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from cgm.config import GATE_FAILED_STATUS, Config
from cgm.data.provenance import check_ids, write_record
from cgm.sim.cohort import SimResult, simulate_cohort, write_cohort
from cgm.sim.coverage import coverage_gate, plasma_gate
from cgm.sim.fidelity import event_rows
from cgm.sim.params import draw_params

log = logging.getLogger(__name__)

GATE_REPORT_NAME = "coverage_gate.json"


class CoverageStatusError(ValueError):
    """The dataset's ``status`` disagrees with its emitted cohort's coverage gate."""


def gate_report(cfg: Config, result: SimResult) -> dict[str, Any]:
    """CGM gate + plasma amendment on an emitted cohort. Aggregates only."""
    assert cfg.sim is not None
    cgm = coverage_gate(
        result.frame,
        cfg.labels,
        cfg.split,
        cfg.sim.coverage_gate,
        cfg.data.sampling_minutes,
        cfg.eval.alarm.event_separation_min,
        cfg.run.seed,
    )
    md = result.metadata
    params = {
        q["patient_id"]: draw_params(cfg.sim, q["k"], md["seed"], regimen=q["regimen"])
        for q in md["patients"]
    }
    plasma = plasma_gate(
        cgm, event_rows(result, params, cfg), cfg.sim.coverage_gate, cfg.labels.hypo_threshold_mgdl
    )
    return {
        "dataset": cfg.dataset.display,
        "cgm": cgm,
        "plasma": plasma,
        "pass": plasma["eligible"],
    }


def check_status(cfg: Config, passed: bool) -> None:
    failed_label = cfg.dataset.status == GATE_FAILED_STATUS
    if not passed and not failed_label:
        raise CoverageStatusError(
            f"dataset {cfg.dataset.name!r}: the emitted cohort fails the coverage gate; set "
            f"datasets.{cfg.dataset.name}.status: {GATE_FAILED_STATUS} so every output says so"
        )
    if passed and failed_label:
        raise CoverageStatusError(
            f"dataset {cfg.dataset.name!r}: the emitted cohort passes the coverage gate but its "
            f"status says {GATE_FAILED_STATUS!r}"
        )


def prepare_simulated(cfg: Config) -> Path:
    if not cfg.dataset.simulated or cfg.sim is None:
        raise ValueError(f"dataset {cfg.dataset.name!r} is not a simulator dataset")
    result = simulate_cohort(cfg.sim, max_gap_minutes=cfg.data.max_gap_minutes)
    check_ids(result.frame, cfg.dataset)
    report = gate_report(cfg, result)
    check_status(cfg, report["pass"])
    path = write_cohort(result, cfg.data.processed_dir)
    (path.parent / GATE_REPORT_NAME).write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n"
    )
    meta = result.metadata
    write_record(
        path,
        cfg.dataset,
        {
            "preset": meta["preset"],
            "seed": meta["seed"],
            "n_patients": meta["n_patients"],
            "days": meta["days"],
            "knobs": meta["knobs"],
            "note": meta["note"],
            "coverage_gate_pass": report["pass"],
        },
    )
    log.info("wrote %s: %s, %d patients", path, cfg.dataset.display, meta["n_patients"])
    return path
