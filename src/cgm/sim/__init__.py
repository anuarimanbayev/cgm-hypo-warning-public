"""Seeded T2DM patient simulator (v2.0/t2dm-simulator).

Emits a frame with exactly :data:`cgm.data.schema.CANONICAL_COLUMNS`, so every downstream
stage runs on it unchanged. It validates the pipeline, not clinical skill: no result on
simulated data is evidence about real patients. Latent truth stays in memory
(:attr:`SimResult.truth`) and is never written next to the stitched parquet.
See docs/plans/v2.0-t2dm-simulator.md.
"""

from cgm.sim.cohort import (
    METADATA_NAME,
    PARQUET_NAME,
    PatientSetup,
    SimResult,
    build_patient,
    run_patient,
    simulate_cohort,
    write_cohort,
)
from cgm.sim.params import PatientParams, draw_params, patient_ids, patient_seed, regimen_cycle

__all__ = [
    "METADATA_NAME",
    "PARQUET_NAME",
    "PatientParams",
    "PatientSetup",
    "SimResult",
    "build_patient",
    "draw_params",
    "patient_ids",
    "patient_seed",
    "regimen_cycle",
    "run_patient",
    "simulate_cohort",
    "write_cohort",
]
