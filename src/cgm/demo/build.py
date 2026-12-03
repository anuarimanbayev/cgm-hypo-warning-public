"""``cgm demo-page``: a self-contained static page replaying one simulated patient
(v2.0/public-demo plan, Part B).

Inputs are the demo patient's LOPO folds (later_period arm), one per classifier horizon, named
by the ``demo:`` block of ``config.yaml`` (run roots; the fold is ``<root>/lopo/fold_<pid>``,
``<pid>`` from :func:`cgm.demo.patient.select_demo_patient`). Each fold must:

- be recorded as a public dataset in its config snapshot (``app_runs.check_public``, the
  public app view's guard; no second guard here);
- carry only the dataset's own ids (``provenance.check_ids``);
- be the fold of the patient the rule picks.

Per held-out reading the page embeds glucose, insulin, carbs, the calibrated P(hypo) at 30 and
60 min, the alarm state (``p_cal >= threshold``, the app's rule, from the exact stored
probability) and the ``demo.forecast_model`` forecast at both horizons. Values are rounded as
declared in :data:`ROUNDING`; nothing is computed in the browser except drawing. The
real-patient headline (``demo.brist1d_headline``) quotes ``docs/public/open_headline.json``,
the BrisT1D-Open aggregates (CC BY 4.0) the export publishes, and is never computed here.

The output depends only on its inputs: sorted keys, no build time, so two builds are
byte-identical.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from cgm import app_runs
from cgm.data import schema
from cgm.data.provenance import DatasetMismatchError, check_ids
from cgm.demo.patient import select_demo_patient

LABEL = (
    "Simulated type 2 diabetes patient. The simulator does not yet produce realistic lows "
    "across patients (coverage gate failed), so this shows how the pipeline works, not "
    "clinical skill."
)
MAX_BYTES = 2_000_000
# decimals kept per embedded series (values are stored as scaled integers)
ROUNDING = {"glucose_mgdl": 1, "insulin_units": 2, "carbs_g": 1, "p_cal": 3, "forecast": 1}
UNSEEN = "unseen_patients"
HEADLINE_RUN = "gbt_60min"  # the open_headline.json run the page quotes
HEADLINE_RATES = {"5min": "5-min sensors", "15min": "15-min sensors", "all_mixture": "all 18"}
HEADLINE_KEYS = ("patients", "sensitivity", "lead_median_min", "false_alarms_per_day", "ppv")
HORIZONS = (30, 60)


class PageTooLarge(ValueError):
    """The page would exceed :data:`MAX_BYTES`."""


class DemoPatientMismatch(ValueError):
    """A demo fold tests another patient than the demo patient rule picks."""


class DemoSettings(BaseModel):
    """The ``demo:`` block of ``config.yaml``. Read on its own, never part of a run's
    :class:`cgm.config.Config`, so no run snapshot changes."""

    dataset: str = "sim_t2dm"
    runs: dict[int, Path]  # classifier horizon -> run root (LOPO later_period arm)
    forecast_model: str = "gbt_reg"
    forecast_run: int = 60  # whose fold's forecast/ models are used (both horizons)
    out_dir: Path = Path("docs/demo")
    headline_json: Path = Path("docs/public/open_headline.json")
    repo_url: str = "https://github.com/anuarimanbayev/cgm-hypo-warning-public"
    title: str = "CGM hypoglycemia early-warning: simulated patient replay"
    max_history_h: int = Field(12, ge=1)
    # Quote the BrisT1D-Open aggregates (headline_json) on the page. Off by default; config.yaml
    # turns it on (rule 7, 2026-12-02: Open aggregates may be public with attribution, Kaggle
    # results never).
    brist1d_headline: bool = False


def load_settings(config_path: str | Path) -> DemoSettings:
    raw = yaml.safe_load(Path(config_path).read_text()) or {}
    if "demo" not in raw:
        raise ValueError(f"{config_path} has no demo: block")
    return DemoSettings.model_validate(raw["demo"])


def fold_dir(root: Path, patient: str) -> Path:
    return Path(root) / "lopo" / f"fold_{patient}"


@dataclass
class Fold:
    path: Path
    info: Any  # DatasetInfo from the snapshot
    preds: pd.DataFrame  # the test patient's held-out rows, time order
    metrics: dict[str, Any]
    record: dict[str, Any]


def load_fold(path: Path, dataset: str, patient: str) -> Fold:
    """Guards first (public, dataset, patient, ids), then the fold's held-out rows."""
    if not path.is_dir():
        raise DemoPatientMismatch(
            f"no fold {path} for the patient the demo rule picks, {patient!r} "
            f"(run `cgm cv --folds {patient}` for this root)"
        )
    info = app_runs.run_dataset(path)
    app_runs.check_public(info, public=True)
    if info.name != dataset:
        raise DatasetMismatchError(f"{path} belongs to dataset {info.name!r}, not {dataset!r}")
    record = json.loads((path / "fold.json").read_text())
    if record.get("patient") != patient:
        raise DemoPatientMismatch(
            f"{path} tests {record.get('patient')!r}; the demo patient rule picks {patient!r} "
            f"(run `cgm cv --folds {patient}` for this root)"
        )
    preds = pd.read_parquet(path / "predictions.parquet")
    check_ids(preds, info)
    own = preds[(preds[schema.PATIENT_ID] == patient) & (preds["eval_set"] == UNSEEN)]
    if own.empty:
        raise ValueError(f"{path}: no held-out rows for {patient}")
    own = own.sort_values(schema.TIMESTAMP).set_index(schema.TIMESTAMP)
    metrics = json.loads((path / "metrics.json").read_text())
    return Fold(path=path, info=info, preds=own, metrics=metrics, record=record)


def threshold(metrics: dict[str, Any]) -> dict[str, Any]:
    """The threshold the run resolved (rule or config fallback), as stored in metrics.json."""
    t = metrics["clinical"]["alarm"]["classifier"]["threshold"]
    return {"value": float(t["value"]), "source": str(t["source"])}


def fold_forecast(path: Path, model: str, horizons: list[int]) -> pd.DataFrame:
    """The fold's ``model`` forecasts on its test patient's held-out rows: ``ts_utc``,
    ``pred_<h>`` per horizon. Rows without a target at t + h have none (as in evaluate)."""
    from cgm import forecast, pipeline
    from cgm.config import Config

    cfg = Config.model_validate(yaml.safe_load((path / "config.yaml").read_text()))
    patient = cfg.split.lopo_test_patient
    frame, _ = forecast.prepare(pipeline.load_stitched(cfg), cfg)
    out: pd.DataFrame | None = None
    for h in horizons:
        rows = forecast.forecast_rows(frame, cfg, h)
        fitted = forecast.model_class(model, cfg).load(pipeline.forecast_model_path(path, model, h))
        scored = forecast.predict_held_out(rows, {model: fitted})
        scored = scored[(scored[schema.PATIENT_ID] == patient) & (scored["eval_set"] == UNSEEN)]
        part = scored[[schema.TIMESTAMP, forecast.pred_column(model)]].rename(
            columns={forecast.pred_column(model): f"pred_{h}"}
        )
        out = part if out is None else out.merge(part, on=schema.TIMESTAMP, how="outer")
    assert out is not None
    return out.sort_values(schema.TIMESTAMP).reset_index(drop=True)


def open_headline(path: Path) -> dict[str, Any]:
    """The page's real-patient headline, read from ``open_headline.json``: the gbt 60-min
    alarm row per sensor rate (5 min, 15 min, all 18 as a mixture) and the attribution."""
    data = json.loads(Path(path).read_text())
    run = data["alarm"][HEADLINE_RUN]
    return {
        "rates": {r: {k: run[r][k] for k in HEADLINE_KEYS} for r in HEADLINE_RATES},
        "attribution": data["about"]["attribution"],
        "licence": data["about"]["licence"],
        "threshold": data["about"]["threshold"],
        "lead_time": data["about"]["lead_time"],
    }


# ------------------------------------------------------------------------------ encoding


def _scaled(values: pd.Series, decimals: int) -> list[int | None]:
    """``round(values, decimals)`` as integers ``value * 10**decimals``; NaN -> None."""
    v = np.rint(values.to_numpy(dtype=float) * 10**decimals)
    return [None if np.isnan(x) else int(x) for x in v]


def _sparse(values: pd.Series, decimals: int) -> list[list[int]]:
    v = _scaled(values.fillna(0.0), decimals)
    return [[i, x] for i, x in enumerate(v) if x]


def payload(
    folds: dict[int, Fold],
    forecast: pd.DataFrame,
    headline: dict[str, Any] | None,
    settings: DemoSettings,
    patient: str,
) -> dict[str, Any]:
    base = folds[60].preds
    index = base.index
    minute = (base[schema.DAY_INDEX] * 1440 + base[schema.TIME_OF_DAY_MIN]).astype(int)
    elapsed = ((index - index[0]).total_seconds() // 60).astype(int)
    offset = minute.to_numpy() - np.asarray(elapsed)
    if len(set(offset.tolist())) != 1:
        raise ValueError("day_index / time_of_day_min do not follow ts_utc on the 5-min grid")
    r = ROUNDING
    series: dict[str, Any] = {
        "dt": np.diff(np.asarray(elapsed), prepend=0).tolist(),
        "glucose": _scaled(base[schema.GLUCOSE], r["glucose_mgdl"]),
        "insulin": _sparse(base[schema.INSULIN], r["insulin_units"]),
        "carbs": _sparse(base[schema.CARBS], r["carbs_g"]),
    }
    thresholds: dict[str, Any] = {}
    for h in HORIZONS:
        fold = folds[h]
        thr = threshold(fold.metrics)
        thresholds[str(h)] = thr
        p = fold.preds["p_cal"].reindex(index)
        if h != 60:
            both = fold.preds.index.intersection(index)
            g = fold.preds.loc[both, schema.GLUCOSE].to_numpy()
            if not np.array_equal(g, base.loc[both, schema.GLUCOSE].to_numpy(), equal_nan=True):
                raise ValueError(f"the {h}-min fold's glucose differs from the 60-min fold's")
        series[f"p_{h}"] = _scaled(p, r["p_cal"])
        alarm = (p >= thr["value"]).astype(float).where(p.notna())
        series[f"alarm_{h}"] = [None if np.isnan(a) else int(a) for a in alarm]
        f = forecast.set_index(schema.TIMESTAMP)[f"pred_{h}"].reindex(index)
        series[f"forecast_{h}"] = _scaled(f, r["forecast"])
    info = folds[60].info
    return {
        "meta": {
            "label": LABEL,
            "dataset": info.display,
            "patient": patient,
            "sampling_min": int(base[schema.SAMPLING_MIN].iloc[0]),
            "arm": folds[60].record.get("arm"),
            "model": folds[60].metrics.get("model", "gbt"),
            "forecast_model": settings.forecast_model,
            "thresholds": thresholds,
            # the threshold rule's minimum calibration events (None if the run has no rule)
            "min_calib_events": (
                folds[60].metrics["clinical"]["alarm"]["classifier"]["threshold"].get("rule") or {}
            ).get("min_calib_events"),
            "hypo_mgdl": float(folds[60].metrics.get("hypo_threshold_mgdl", 70)),
            "headline": headline,
            "rounding": ROUNDING,
            "origin_utc": index[0].isoformat(),
            "clock_offset_min": int(offset[0]),
            "n": int(len(index)),
            "runs": {str(h): folds[h].path.as_posix() for h in HORIZONS},
        },
        "series": series,
    }


def decode(data: dict[str, Any]) -> pd.DataFrame:
    """The embedded series back as a frame indexed by ``ts_utc`` (tests and checks)."""
    meta, s = data["meta"], data["series"]
    elapsed = np.cumsum(s["dt"])
    index = pd.Timestamp(meta["origin_utc"]) + pd.to_timedelta(elapsed, unit="min")
    n, r = len(elapsed), meta["rounding"]

    def unscale(v: list[int | None], d: int) -> np.ndarray:
        return np.array([np.nan if x is None else x for x in v], dtype=float) / 10**d

    def dense(pairs: list[list[int]], d: int) -> np.ndarray:
        out = np.zeros(n)
        for i, x in pairs:
            out[i] = x / 10**d
        return out

    cols: dict[str, Any] = {
        "minute": elapsed + meta["clock_offset_min"],
        "glucose_mgdl": unscale(s["glucose"], r["glucose_mgdl"]),
        "insulin_units": dense(s["insulin"], r["insulin_units"]),
        "carbs_g": dense(s["carbs"], r["carbs_g"]),
    }
    for h in HORIZONS:
        cols[f"p_{h}"] = unscale(s[f"p_{h}"], r["p_cal"])
        cols[f"alarm_{h}"] = np.array(
            [np.nan if a is None else a for a in s[f"alarm_{h}"]], dtype=float
        )
        cols[f"forecast_{h}"] = unscale(s[f"forecast_{h}"], r["forecast"])
    return pd.DataFrame(cols, index=pd.DatetimeIndex(index, name=schema.TIMESTAMP))


# ------------------------------------------------------------------------------ page

_DATA_RE = re.compile(r'<script type="application/json" id="data">(.*?)</script>', re.S)


def extract_payload(page: str) -> dict[str, Any]:
    m = _DATA_RE.search(page)
    if m is None:
        raise ValueError("no embedded data block")
    return json.loads(m.group(1).replace("<\\/", "</"))


NOT_QUOTED = (
    "<p>This build quotes no results on real patients. The repository README has the "
    'BrisT1D-Open aggregates: <a href="{repo}">the repository</a>.</p>'
)
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"


def _linked(text: str) -> str:
    """Escape ``text`` and turn its https URLs into links."""
    parts = re.split(r"(https://\S+)", text)
    out = []
    for k, part in enumerate(parts):
        if k % 2:
            url = html.escape(part)
            out.append(f'<a href="{url}">{url}</a>')
        else:
            out.append(html.escape(part, quote=False))
    return "".join(out)


def _headline_block(hl: dict[str, Any] | None, settings: DemoSettings) -> str:
    """The BrisT1D-Open headline (quoted from open_headline.json) or, off, a pointer."""
    repo = html.escape(settings.repo_url)
    if hl is None:
        return NOT_QUOTED.format(repo=repo)
    rows = []
    for rate, label in HEADLINE_RATES.items():
        c = hl["rates"][rate]
        name = (
            f"{label} ({c['patients']} patients)"
            if rate != "all_mixture"
            else (f"{label} together (mixture of the two)")
        )
        rows.append(
            f"    <tr><th>{html.escape(name)}</th><td>{c['sensitivity']:.3f}</td>"
            f"<td>{c['lead_median_min']:g}</td><td>{c['false_alarms_per_day']:.3f}</td>"
            f"<td>{c['ppv']:.3f}</td></tr>"
        )
    return (
        '<div id="real-patients">\n'
        "<p>Measured on BrisT1D-Open, a public type 1 diabetes dataset: each of 18 patients "
        "tested once on a model trained without them (leave-one-patient-out), LightGBM, "
        "60-minute horizon, pooled over patients. Patients on 5-minute and 15-minute sensors "
        "behave differently, so they are shown apart; the 18 together are a mixture of the "
        "two. Aggregates only, quoted from the repository; no real patient data is on this "
        "page.</p>\n"
        '<table class="headline">\n'
        "    <tr><th></th><th>events warned before onset</th><th>median warning lead, "
        "minutes</th><th>false alarms per day</th><th>alarms that were right (PPV)</th></tr>\n"
        + "\n".join(rows)
        + "\n</table>\n"
        f"<p>{html.escape(hl['lead_time'], quote=False)} "
        f"{html.escape(hl['threshold'], quote=False)}</p>\n"
        f'<p class="caption">Data: {_linked(hl["attribution"])}. Licence: '
        f'<a href="{LICENCE_URL}">CC BY 4.0</a>. Changes made and every number: '
        f'<a href="{repo}#results-on-real-patients-brist1d-open">the repository README</a>.</p>\n'
        "<!-- /real-patients -->"
    )


def render(data: dict[str, Any], settings: DemoSettings) -> str:
    template = resources.files("cgm.demo").joinpath("page.html").read_text(encoding="utf-8")
    meta = data["meta"]
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    subs = {
        "__TITLE__": html.escape(settings.title),
        "__LABEL__": html.escape(LABEL),
        "__DATASET__": html.escape(meta["dataset"]),
        "__PATIENT__": html.escape(meta["patient"]),
        "__HEADLINE_BLOCK__": _headline_block(meta["headline"], settings),
        "__REPO_URL__": html.escape(settings.repo_url),
        "__FORECAST_MODEL__": html.escape(meta["forecast_model"]),
    }
    out = template
    for key, value in subs.items():
        out = out.replace(key, value)
    return out.replace("__DATA__", blob.replace("</", "<\\/"))


def build(
    settings: DemoSettings,
    gate: dict[str, Any],
    forecast_fn: Callable[[Path, str, list[int]], pd.DataFrame] = fold_forecast,
) -> Path:
    """Write ``<out_dir>/index.html``; return its path."""
    patient = select_demo_patient(gate)
    folds = {
        h: load_fold(fold_dir(settings.runs[h], patient), settings.dataset, patient)
        for h in HORIZONS
    }
    forecast = forecast_fn(
        fold_dir(settings.runs[settings.forecast_run], patient),
        settings.forecast_model,
        list(HORIZONS),
    )
    headline = open_headline(settings.headline_json) if settings.brist1d_headline else None
    data = payload(folds, forecast, headline, settings, patient)
    page = render(data, settings).encode("utf-8")
    if len(page) >= MAX_BYTES:
        raise PageTooLarge(f"demo page is {len(page):,} bytes (cap {MAX_BYTES:,})")
    out = Path(settings.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_bytes(page)
    return path
