"""Streamlit demo: scrub along a patient's held-out CGM trace and watch the hypo risk.

Reads artifacts/<run>/ written by `cgm train` and `cgm evaluate`; the sidebar picks the
dataset (BrisT1D or simulated T2DM, `config.yaml` datasets:). A simulated run carries a banner
on every page; `CGM_APP_PUBLIC=1` lists synthetic datasets only and refuses real-data runs
(`cgm.app_runs`). The default view shows
only what the model could know at the cursor: the trace up to now and the calibrated
probability of glucose < threshold within the horizon. What actually happened next is
hidden behind a toggle.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cgm import app_runs
from cgm.data import schema
from cgm.pipeline import LABEL, P_CAL

st.set_page_config(page_title="CGM hypo early-warning", layout="wide")


@st.cache_data
def load_run(run_dir: str) -> tuple[pd.DataFrame, dict, dict]:
    run = Path(run_dir)
    preds = pd.read_parquet(run / "predictions.parquet")
    metrics = json.loads((run / "metrics.json").read_text())
    report = json.loads((run / "train_report.json").read_text())
    return preds, metrics, report


def clock(row: pd.Series) -> str:
    minutes = int(row[schema.TIME_OF_DAY_MIN])
    return f"day {int(row[schema.DAY_INDEX]) + 1}, {minutes // 60:02d}:{minutes % 60:02d}"


def risk_word(p: float, alarm: float) -> str:
    if p >= alarm:
        return "ALARM"
    if p >= alarm / 2:
        return "elevated"
    return "low"


CONFIG = "config.yaml"
public = app_runs.public_view()
names = app_runs.dataset_names(CONFIG, public)
if not names:
    st.error("No dataset is available in this view.")
    st.stop()
dataset_name = st.sidebar.selectbox(
    "dataset",
    names,
    format_func=lambda n: app_runs.dataset_config(CONFIG, n).dataset.display,
)
cfg = app_runs.dataset_config(CONFIG, dataset_name)
run_dir = st.sidebar.text_input("run folder", str(cfg.run.run_dir))
if not (Path(run_dir) / "predictions.parquet").exists():
    st.title("CGM hypoglycemia early-warning")
    st.info(
        f"No evaluated run at `{run_dir}`. Run `cgm prepare-data`, `cgm train`, "
        f"`cgm evaluate` with `--override dataset={dataset_name}` (see README), then reload."
    )
    st.stop()
run_info = app_runs.run_dataset(run_dir)
try:
    app_runs.check_public(run_info, public)
except app_runs.NotPublicError as err:
    st.error(str(err))
    st.stop()
if (run_banner := app_runs.banner(run_info)) is not None:
    st.warning(run_banner)

preds, metrics, report = load_run(run_dir)
horizon = metrics["horizon_min"]
threshold = metrics["hypo_threshold_mgdl"]
# the threshold the pre-registered rule resolved on the calibration patient; config fallback
resolved = metrics.get("clinical", {}).get("alarm", {}).get("classifier", {}).get("threshold")
alarm = resolved["value"] if resolved else cfg.eval.alarm_threshold
alarm_source = (
    f"{resolved['source'].replace('_', ' ')}, metrics.json" if resolved else "config fallback"
)

st.title("CGM hypoglycemia early-warning")
st.caption(
    f"Model `{metrics['model']}`: probability of glucose < {threshold:g} mg/dL in the next "
    f"{horizon} min, calibrated ({report['calibration']['method']}, on "
    f"{report['calibration']['source'].replace('_', ' ')}). Held-out data the model never saw."
)

# ------------------------------------------------------------------------ controls
per_patient = {r["patient"]: r for r in metrics.get("per_patient", [])}
patients = sorted(preds[schema.PATIENT_ID].unique())


def patient_label(pid: str) -> str:
    r = per_patient.get(pid)
    if r is None:
        return pid
    return f"{pid}  ({r['eval_set'].replace('_', ' ')}, {r['sampling_min']}-min sensor)"


unseen_first = [p for p in patients if per_patient.get(p, {}).get("eval_set") == "unseen_patients"]
default_patient = patients.index(unseen_first[0]) if unseen_first else 0
patient = st.sidebar.selectbox(
    "patient", patients, index=default_patient, format_func=patient_label
)
window_h = st.sidebar.slider("history shown (hours)", 2, 12, 6)
reveal = st.sidebar.toggle(f"reveal the next {horizon} min", value=False)
st.sidebar.markdown(
    f"**Alarm threshold** {alarm:.2f} ({alarm_source}). "
    "Timestamps are synthetic: the data has clock time but no dates."
)

trace = preds[preds[schema.PATIENT_ID] == patient].sort_values(schema.TIMESTAMP)
trace = trace.reset_index(drop=True)
n = len(trace)
default = int(trace[LABEL].fillna(0).to_numpy().argmax()) if trace[LABEL].fillna(0).any() else 0
default = max(0, default - 6)  # start half an hour before the first hypo window
i = st.slider("now", 0, n - 1, default, help="drag, or use the arrow keys")
now = trace.iloc[i]

# --------------------------------------------------------------------------- numbers
c1, c2, c3, c4 = st.columns(4)
c1.metric("time", clock(now))
c2.metric("glucose now", f"{now[schema.GLUCOSE]:.0f} mg/dL")
c3.metric(f"risk in {horizon} min", f"{now[P_CAL]:.1%}", risk_word(now[P_CAL], alarm))
if reveal:
    label = now[LABEL]
    truth = "unknown" if pd.isna(label) else ("hypo occurred" if label == 1 else "no hypo")
    c4.metric("what happened", truth)
else:
    c4.metric("what happened", "hidden")

# ----------------------------------------------------------------------------- chart
slot = pd.Timedelta(minutes=cfg.data.sampling_minutes)
start_ts = now[schema.TIMESTAMP] - pd.Timedelta(hours=window_h)
past = trace[(trace[schema.TIMESTAMP] >= start_ts) & (trace.index <= i)]
future = trace[
    (trace.index > i)
    & (
        trace[schema.TIMESTAMP]
        <= now[schema.TIMESTAMP] + slot * (horizon // cfg.data.sampling_minutes)
    )
]

x_past = (past[schema.TIMESTAMP] - now[schema.TIMESTAMP]).dt.total_seconds() / 60
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=x_past,
        y=past[schema.GLUCOSE],
        name="glucose",
        mode="lines+markers",
        line={"color": "#1f77b4"},
        marker={"size": 4},
        connectgaps=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=x_past,
        y=past[P_CAL],
        name=f"risk ({horizon} min)",
        yaxis="y2",
        mode="lines",
        line={"color": "#d62728", "width": 2},
        fill="tozeroy",
        fillcolor="rgba(214,39,40,0.15)",
    )
)
BOLUS_UNITS = 0.5  # the raw insulin column includes basal delivery (~0.1 U per 5 min)
bolus = past[past[schema.INSULIN] >= BOLUS_UNITS]
if len(bolus):
    fig.add_trace(
        go.Scatter(
            x=(bolus[schema.TIMESTAMP] - now[schema.TIMESTAMP]).dt.total_seconds() / 60,
            y=bolus[schema.GLUCOSE],
            mode="markers",
            name=f"insulin ≥ {BOLUS_UNITS} U",
            marker={"symbol": "triangle-down", "size": 11, "color": "#9467bd"},
            text=[f"{u:.1f} U" for u in bolus[schema.INSULIN]],
            hoverinfo="text+x",
        )
    )
carbs = past[past[schema.CARBS] > 0]
if len(carbs):
    fig.add_trace(
        go.Scatter(
            x=(carbs[schema.TIMESTAMP] - now[schema.TIMESTAMP]).dt.total_seconds() / 60,
            y=carbs[schema.GLUCOSE],
            mode="markers",
            name="carbs",
            marker={"symbol": "square", "size": 9, "color": "#ff7f0e"},
            text=[f"{g:.0f} g" for g in carbs[schema.CARBS]],
            hoverinfo="text+x",
        )
    )
if reveal and len(future):
    x_future = (future[schema.TIMESTAMP] - now[schema.TIMESTAMP]).dt.total_seconds() / 60
    fig.add_trace(
        go.Scatter(
            x=x_future,
            y=future[schema.GLUCOSE],
            name="next hour (revealed)",
            mode="lines",
            line={"color": "grey", "dash": "dot"},
            connectgaps=False,
        )
    )
fig.add_hline(
    y=threshold, line={"color": "#d62728", "dash": "dash"}, annotation_text=f"{threshold:g} mg/dL"
)
fig.add_hline(y=alarm, yref="y2", line={"color": "rgba(214,39,40,0.5)", "dash": "dot"})
fig.add_vline(x=0, line={"color": "black", "width": 1})
fig.update_layout(
    height=460,
    margin={"l": 40, "r": 40, "t": 20, "b": 40},
    xaxis={"title": "minutes relative to now", "range": [-window_h * 60, horizon if reveal else 5]},
    yaxis={
        "title": "glucose (mg/dL)",
        "range": [40, max(300, float(np.nanmax(past[schema.GLUCOSE])) + 20)],
    },
    yaxis2={
        "title": "risk",
        "overlaying": "y",
        "side": "right",
        "range": [0, 1],
        "showgrid": False,
    },
    legend={"orientation": "h", "y": 1.08},
    hovermode="x unified",
)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------- honesty box
m = metrics["imbalance"]
tab_metrics, tab_notes = st.tabs(["held-out metrics", "how to read this"])
with tab_metrics:
    mine = per_patient.get(patient)
    if mine is not None:
        st.markdown(
            f"**{patient}** ({mine['eval_set'].replace('_', ' ')}): {mine['rows_labelled']} rows, "
            f"prevalence {mine['prevalence']:.3f}, PR-AUC {mine['pr_auc']:.3f} "
            f"(raw {mine['pr_auc_raw']:.3f}), Brier {mine['brier']:.4f} "
            f"vs {mine['brier_baseline']:.4f} predicting the prevalence."
        )
    rows = []
    for name, part in m.items():
        for kind in ("raw", "calibrated"):
            r = part[kind]
            rows.append(
                {
                    "eval set": name.replace("_", " "),
                    "scores": kind,
                    "patients": ", ".join(part["patients"]),
                    "rows": r["n"],
                    "prevalence": f"{r['prevalence']:.3f}",
                    "PR-AUC": f"{r['pr_auc']:.3f}",
                    "ROC-AUC": f"{r['roc_auc']:.3f}",
                    "Brier": f"{r['brier']:.4f}",
                    "Brier (predict prevalence)": f"{r['brier_baseline']:.4f}",
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "PR-AUC of a random model equals the prevalence. Clarke zones, alarm lead time and "
        "false alarms per day are in metrics.json and the README."
    )
with tab_notes:
    st.markdown(
        f"""
- The chart shows only readings **up to the cursor**; the model's features are built the
  same way, so the risk curve never uses future glucose.
- **Risk** is the calibrated probability that any reading in the next {horizon} min is
  below {threshold:g} mg/dL. The dotted red line on the right axis is the alarm threshold.
- The model was fitted on this patient's **earlier** weeks
  (fit period ends {report["fit"]["end"][:16]}); everything here is later, with a
  {cfg.split.purge_gap_minutes // 60} h purge gap in between.
- Prevalence in the fit period was {report["fit"]["prevalence"]:.1%}; class weight
  {report["positive_weight"]:.0f} was applied to positives.
- Data: **{run_info.display}**.
        """
    )
    if run_info.simulated:
        st.markdown(
            "- A seeded T2DM simulator produced these patients; no real person is shown. "
            "Its event coverage is reported in `docs/plans/v2.0-dataset-option-results.md`."
        )
    else:
        st.markdown(
            "- Glucose was converted from the raw mmol/L on load; the data has clock time but "
            'no dates, so "day N" counts from the first stitched day.'
        )
