"""Command-line entry points: prepare-data, train, evaluate, cv, battery, simulate,
identify-sim, findings, demo-page."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from cgm import battery, cv, pipeline
from cgm.config import load_config
from cgm.eval import report


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="config.yaml", help="path to config.yaml")
    p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. model.name=lstm (repeatable)",
    )
    p.add_argument(
        "--overlay",
        action="append",
        default=[],
        metavar="PATH",
        help="YAML with extra datasets: entries merged into the config (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cgm", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-data", help="stitch raw rows -> processed parquet (UTC grid)")
    _add_common(p)

    p = sub.add_parser("train", help="fit the model named in config.yaml and calibrate it")
    _add_common(p)

    p = sub.add_parser("evaluate", help="score held-out rows; clinical metrics first, RMSE second")
    _add_common(p)
    p.add_argument("--run", type=Path, default=None, help="artifacts/<run> (default: run.name)")

    p = sub.add_parser("cv", help="leave-one-patient-out folds: train, evaluate, summarize")
    _add_common(p)
    p.add_argument(
        "--folds",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        metavar="ID,ID",
        help="comma-separated test patients (default: every patient)",
    )
    p.add_argument("--jobs", type=int, default=1, help="folds run in N worker processes")
    p.add_argument("--retrain", action="store_true", help="refit folds even when cached")
    p.add_argument("--evaluate-only", action="store_true", help="re-evaluate, never fit")
    p.add_argument("--summarize-only", action="store_true", help="rebuild the summary only")
    p.add_argument(
        "--baseline",
        type=Path,
        action="append",
        default=[],
        metavar="LOPO_ROOT",
        help="ablation baseline lopo root, e.g. artifacts/all_hgb/lopo (repeatable)",
    )
    p.add_argument(
        "--ablation-pair",
        type=Path,
        default=None,
        metavar="LOPO_ROOT",
        help="the other horizon's ablation root, for the two-horizon verdict",
    )

    p = sub.add_parser("battery", help="model battery on the LOPO folds: fit, score, verdicts")
    _add_common(p)
    p.add_argument(
        "--folds",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        metavar="ID,ID",
        help="comma-separated test patients (default: every patient)",
    )
    p.add_argument(
        "--families",
        choices=battery.FAMILY_SETS,
        default="core",
        help="core families, extended (et, mlp, nys), or all",
    )
    p.add_argument("--retrain", action="store_true", help="refit heads even when cached")
    p.add_argument("--summarize-only", action="store_true", help="rebuild the summary only")

    p = sub.add_parser("simulate", help="seeded T2DM cohort -> stitched parquet + metadata")
    _add_common(p)
    p.add_argument("--out", type=Path, default=None, help="output folder (default: sim.out_dir)")
    p.add_argument(
        "--fidelity",
        action="store_true",
        help="also write the fidelity report (artifacts/sim_fidelity/<preset>/) and the AGP figure",
    )

    p = sub.add_parser(
        "sim-split-levels",
        help="pipeline smoke: prevalence and event counts per split for l0 / l1 / l2",
    )
    _add_common(p)
    p.add_argument("--out", type=Path, default=None, help="also write the table as JSON")

    p = sub.add_parser(
        "identify-sim", help="fit the simulator's 5 global parameters (identification pass)"
    )
    _add_common(p)
    p.add_argument(
        "--out", type=Path, default=Path("artifacts/sim_identification"), help="output folder"
    )
    p.add_argument("--maxfev", type=int, default=None, help="evaluation budget override")

    p = sub.add_parser(
        "demo-page", help="static demo page from one simulated patient (config demo: block)"
    )
    _add_common(p)
    p.add_argument(
        "--select-patient",
        action="store_true",
        help="print the patient the demo rule picks from coverage_gate.json, then stop",
    )
    p.add_argument("--out", type=Path, default=None, help="output folder (default demo.out_dir)")

    p = sub.add_parser("findings", help="finding cards from the aggregate result files")
    _add_common(p)
    p.add_argument(
        "--public", action="store_true", help="tier P cards only; refuse any tier L card"
    )

    return parser


def prepare(cfg) -> Path:  # noqa: ANN001
    """``prepare-data`` for the selected dataset: stitch BrisT1D or run the simulator."""
    if cfg.dataset.simulated:
        from cgm.sim.prepare import prepare_simulated

        return prepare_simulated(cfg)
    return pipeline.prepare_data(cfg)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.override, args.overlay)
    if args.command == "prepare-data":
        print(prepare(cfg))
    elif args.command == "train":
        print(pipeline.train(cfg))
    elif args.command == "evaluate":
        print(pipeline.evaluate(cfg, args.run))
    elif args.command == "cv":
        if args.evaluate_only and args.retrain:
            raise SystemExit("--evaluate-only and --retrain exclude each other")
        root = cv.run_cv(
            cfg,
            folds=args.folds,
            jobs=args.jobs,
            retrain=args.retrain,
            evaluate_only=args.evaluate_only,
            summarize_only=args.summarize_only,
            baseline=args.baseline,
            ablation_pair=args.ablation_pair,
        )
        print(report.format_lopo_report(json.loads((root / "summary.json").read_text())))
        print(root)
    elif args.command == "battery":
        if args.summarize_only and args.retrain:
            raise SystemExit("--summarize-only and --retrain exclude each other")
        if args.summarize_only:
            root = battery.battery_root(cfg)
            battery.summarize(cfg, root)
        else:
            root = battery.run_battery(
                cfg, folds=args.folds, families=args.families, retrain=args.retrain
            )
        print(root)
    elif args.command == "simulate":
        from cgm.sim import simulate_cohort, write_cohort

        if cfg.sim is None:
            raise SystemExit("config has no sim: block")
        result = simulate_cohort(cfg.sim, max_gap_minutes=cfg.data.max_gap_minutes)
        print(write_cohort(result, args.out or cfg.sim.out_dir))
        if args.fidelity:
            import shutil

            import pandas as pd

            from cgm.sim.fidelity import AGP_PATH_NAME, fidelity_report

            # the BrisT1D contrast always reads the BrisT1D entry, whatever dataset is selected
            stitched = load_config(args.config, ["dataset=bristol_t1d"]).data.stitched_path
            bristol = pd.read_parquet(stitched) if stitched.exists() else None
            # artifacts/sim_fidelity/<preset> by default; a simulated dataset's own folder
            # (artifacts/sim_t2dm/sim_fidelity/<preset>) under dataset=sim_t2dm
            out = cfg.run.artifacts_dir / "sim_fidelity" / cfg.sim.preset
            fidelity_report(cfg, result, out, bristol)
            print(out / "fidelity.json")
            if not cfg.dataset.simulated:  # the v2.0/t2dm-simulator figure in docs/
                agp = Path("docs/plans") / f"v2.0-t2dm-simulator-agp-{cfg.sim.preset}.png"
                shutil.copyfile(out / AGP_PATH_NAME, agp)
                print(agp)
    elif args.command == "sim-split-levels":
        from cgm.sim.fidelity import split_level_summary

        table = split_level_summary(cfg)
        text = json.dumps(table, indent=1)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        print(text)
    elif args.command == "identify-sim":
        from cgm.sim.identify import fit, write_fit

        if cfg.sim is None or cfg.sim.identification is None:
            raise SystemExit("config has no sim.identification block")
        result = fit(cfg.sim, maxfev=args.maxfev)
        print(write_fit(result, cfg.sim, args.out, Path(args.config)))
    elif args.command == "findings":
        from cgm.findings.build import build_findings

        print(build_findings(cfg, public=args.public))
    elif args.command == "demo-page":
        from cgm.demo import build as demo
        from cgm.demo.patient import select_demo_patient

        settings = demo.load_settings(args.config)
        if args.out is not None:
            settings = settings.model_copy(update={"out_dir": args.out})
        data_cfg = load_config(args.config, [f"dataset={settings.dataset}"])
        gate = json.loads((data_cfg.data.processed_dir / "coverage_gate.json").read_text())
        if args.select_patient:
            print(select_demo_patient(gate))
        else:
            print(demo.build(settings, gate))
    else:  # pragma: no cover - argparse enforces the choices
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
