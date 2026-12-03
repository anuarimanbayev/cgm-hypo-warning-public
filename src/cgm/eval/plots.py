"""Static figures for the forecast evaluation (PNG, matplotlib, headless).

``plot_clarke``     scatter of (reference, prediction) pairs over the Clarke grid. It plots
                    real readings, so it is written only under artifacts/ (gitignored).
``plot_zone_bars``  aggregate zone shares per model and horizon, all held-out rows vs.
                    references below the hypo threshold. Aggregate only; safe to commit.
``plot_operating_curve``  alarm sensitivity vs false alarms/day over thresholds, per pool.
                    Aggregate only; safe to commit.
``plot_lopo_per_patient``  one dot per LOPO fold (PR-AUC, sensitivity, false alarms/day)
                    with the fixed-split p05 / p11 markers. Aggregate only; safe to commit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cgm.eval.clarke import ZONES, clarke_zone  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
# A/B (clinically acceptable) on one blue ramp, C/D/E (erroneous) warm and darkening
ZONE_COLORS = {
    "A": "#1c5cab",
    "B": "#86b6ef",
    "C": "#eda100",
    "D": "#eb6834",
    "E": "#e34948",
}
_LIMIT = 400  # Clarke et al. 1987 axes, mg/dL

# Conventional Clarke grid boundaries, mg/dL: (x0, x1), (y0, y1)
_CLARKE_LINES = [
    ((0, 175 / 3), (70, 70)),
    ((175 / 3, 400 / 1.2), (70, 400)),
    ((70, 70), (84, 400)),
    ((0, 70), (180, 180)),
    ((70, 290), (180, 400)),
    ((70, 70), (0, 56)),
    ((70, 400), (56, 320)),
    ((180, 180), (0, 70)),
    ((180, 400), (70, 70)),
    ((240, 240), (70, 180)),
    ((240, 400), (180, 180)),
    ((130, 180), (0, 70)),
]
_ZONE_LABELS = [  # (zone, x, y); C, D and E each have two regions
    ("A", 30, 15),
    ("B", 370, 260),
    ("C", 160, 370),
    ("C", 160, 15),
    ("D", 30, 140),
    ("D", 370, 120),
    ("E", 30, 370),
    ("E", 370, 15),
]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)


def _stamp(fig: Any, dataset_label: str | None) -> None:
    """Footer naming simulated data (v2.0/dataset-option); nothing for real data."""
    if dataset_label:
        fig.text(
            0.01, 0.005, dataset_label, fontsize=7, color=INK_SECONDARY, ha="left", va="bottom"
        )


def plot_clarke(ref: Any, pred: Any, path: Path, title: str) -> Path:
    """Clarke grid scatter, points coloured by zone. Writes ``path``; returns it."""
    ref, pred = np.asarray(ref, float), np.asarray(pred, float)
    zones = clarke_zone(ref, pred)
    fig, ax = plt.subplots(figsize=(6.4, 6.4), facecolor=SURFACE)
    _style(ax)
    for z in ZONES:
        m = zones == z
        if m.any():
            ax.scatter(
                ref[m], pred[m], s=3, alpha=0.35, color=ZONE_COLORS[z], lw=0, rasterized=True
            )
    ax.plot([0, _LIMIT], [0, _LIMIT], color=INK_SECONDARY, lw=0.8, ls=":")
    for xs, ys in _CLARKE_LINES:
        ax.plot(xs, ys, color=INK, lw=1)
    for z, x, y in _ZONE_LABELS:
        ax.text(x, y, z, fontsize=13, color=INK, weight="bold")
    outside = int(((ref > _LIMIT) | (pred > _LIMIT)).sum())
    ax.set(xlim=(0, _LIMIT), ylim=(0, _LIMIT), aspect="equal")
    ax.set_xlabel("Reference: CGM glucose at t + h (mg/dL)", color=INK)
    ax.set_ylabel("Forecast (mg/dL)", color=INK)
    note = f"n = {len(ref):,}" + (f", {outside:,} beyond 400 mg/dL not drawn" if outside else "")
    ax.set_title(f"{title}\n{note}", color=INK, fontsize=11, loc="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_zone_bars(
    forecast: dict[str, Any],
    path: Path,
    pool: str = "all_held_out",
    dataset_label: str | None = None,
) -> Path:
    """100 % stacked horizontal bars of Clarke zone shares, one panel per horizon.

    For each model, two bars: every pooled held-out row, and only rows whose reference is
    below the hypo threshold, where a missed low lands in zone D. Aggregate only.
    """
    horizons = list(forecast["horizons"])
    low = forecast.get("low_mgdl", 70)
    n_bars = 2 * max(len(v) for v in forecast["horizons"].values())
    fig, axes = plt.subplots(
        1,
        len(horizons),
        figsize=(5.2 * len(horizons), 0.6 + 0.5 * n_bars),
        sharey=True,
        facecolor=SURFACE,
    )
    axes = np.atleast_1d(axes)
    for ax, horizon in zip(axes, horizons, strict=True):
        _style(ax)
        labels, shares, totals = [], [], []
        for model, blocks in forecast["horizons"][horizon].items():
            block = blocks["pooled"][pool]
            for subset, key, n_key in (
                ("all", "clarke", "n"),
                (f"ref < {low:g}", "clarke_below_low", "n_ref_below_low"),
            ):
                summary = block[key]
                labels.append(f"{model}\n{subset}")
                shares.append([summary["percent"][z] if summary else 0.0 for z in ZONES])
                totals.append(block[n_key])
        y = np.arange(len(labels))[::-1]
        left = np.zeros(len(labels))
        for i, z in enumerate(ZONES):
            width = np.array([s[i] for s in shares])
            ax.barh(
                y,
                width,
                left=left,
                height=0.62,
                color=ZONE_COLORS[z],
                edgecolor=SURFACE,
                linewidth=2,  # 2px surface gap between segments
                label=z,
            )
            left += width
        for yi, s, n in zip(y, shares, totals, strict=True):
            ax.text(
                101.5,
                yi,
                f"A+B {s[0] + s[1]:.1f}%  (n={n:,})",
                va="center",
                fontsize=8,
                color=INK_SECONDARY,
            )
        ax.set_yticks(y, labels, fontsize=8, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("share of pooled held-out rows (%)", color=INK_SECONDARY, fontsize=9)
        ax.set_title(f"{horizon}-minute forecast", color=INK, fontsize=11, loc="left")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [f"zone {n}" for n in names],
        loc="upper center",
        ncol=len(ZONES),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.06),
    )
    fig.text(
        0.0,
        -0.04,
        "Reference is the CGM reading at t + h, not lab blood glucose. "
        "Pooled over later-period and unseen-patient rows; the calibration patient is "
        "excluded.",
        fontsize=8,
        color=INK_SECONDARY,
    )
    fig.tight_layout(w_pad=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    _stamp(fig, dataset_label)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


# first three categorical slots of the reference palette: distinct for every pair, CVD too
POOL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def plot_operating_curve(
    curve: list[dict[str, Any]], threshold: float, path: Path, title: str
) -> Path:
    """Event sensitivity against false alarms per monitored day over the threshold grid,
    one line per pool, the resolved threshold ringed. Aggregate only; descriptive."""
    pools = list(dict.fromkeys(r["pool"] for r in curve))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    _style(ax)
    for color, pool in zip(POOL_COLORS, pools, strict=False):
        rows = [r for r in curve if r["pool"] == pool]
        x = [r["false_alarms_per_day"] for r in rows]
        y = [r["sensitivity"] for r in rows]
        ax.plot(x, y, color=color, lw=2, label=pool.replace("_", " "))
        chosen = [r for r in rows if abs(r["threshold"] - threshold) < 1e-9]
        if chosen:
            c = chosen[0]
            ax.plot(
                c["false_alarms_per_day"],
                c["sensitivity"],
                "o",
                ms=8,
                color=color,
                mec=SURFACE,
                mew=2,
            )
            ax.annotate(
                f"{c['false_alarms_per_day']:.2f}/day, {c['sensitivity']:.2f}",
                (c["false_alarms_per_day"], c["sensitivity"]),
                xytext=(6, -12),
                textcoords="offset points",
                fontsize=8,
                color=INK_SECONDARY,
            )
    ax.set_ylim(0, 1.02)
    ax.set_xlim(left=0)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("false alarms per monitored day", color=INK)
    ax.set_ylabel("event sensitivity (warned before onset)", color=INK)
    ax.set_title(
        f"{title}\nring = threshold {threshold:.2f} chosen on the calibration patient",
        color=INK,
        fontsize=11,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


_LOPO_PANELS = [
    ("pr_auc", "PR-AUC"),
    ("sensitivity", "alarm sensitivity"),
    ("false_alarms_per_day", "false alarms / day"),
]


def plot_lopo_per_patient(summary: dict[str, Any], path: Path) -> Path:
    """One dot per LOPO fold (test patient) for PR-AUC, alarm sensitivity and false alarms
    per day, coloured by sensor; the fixed split's unseen p05 / p11 as hollow diamonds and
    the LOPO median as a thin line. Patient-level aggregates only; safe to commit."""
    folds = summary["per_fold"]
    patients = [r["patient"] for r in folds]
    x = {p: i for i, p in enumerate(patients)}
    fixed = (summary.get("fixed_split") or {}).get("per_patient", [])
    sensors = sorted({int(r["sampling_min"]) for r in folds}, reverse=True)
    colors = dict(zip(sensors, POOL_COLORS, strict=False))
    fig, axes = plt.subplots(
        1, len(_LOPO_PANELS), figsize=(12, 3.8), facecolor=SURFACE, layout="constrained"
    )
    for ax, (key, label) in zip(axes, _LOPO_PANELS, strict=True):
        _style(ax)
        values = np.array([r[key] for r in folds], dtype=float)
        if np.isfinite(values).any():
            ax.axhline(np.nanmedian(values), color=INK_SECONDARY, lw=1, ls="--", zorder=1)
        for sensor in sensors:
            mine = [r for r in folds if int(r["sampling_min"]) == sensor]
            ax.plot(
                [x[r["patient"]] for r in mine],
                [r[key] for r in mine],
                "o",
                ms=8,
                color=colors[sensor],
                mec=SURFACE,
                mew=2,
                zorder=3,
                clip_on=False,
                label=f"LOPO fold, {sensor}-min sensor",
            )
        shown = [r for r in fixed if r["patient"] in x and r.get(key) is not None]
        if shown:
            ax.plot(
                [x[r["patient"]] + 0.25 for r in shown],
                [r[key] for r in shown],
                "D",
                ms=7,
                mfc="none",
                mec=INK,
                mew=1.5,
                zorder=4,
                clip_on=False,
                label="fixed split (unseen test patient)",
            )
        ax.set_xticks(range(len(patients)), patients, fontsize=8)
        ax.set_xlim(-0.6, len(patients) - 0.4)
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(label, color=INK, fontsize=10, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=INK_SECONDARY, lw=1, ls="--"))
    labels.append("LOPO median")
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="outside lower center", ncol=4)
    fig.suptitle(
        f"LOPO per test patient: {summary['model']} {summary['horizon_min']} min, "
        f"{summary['arm'].replace('_', ' ')} calibration",
        color=INK,
        fontsize=11,
        x=0.01,
        ha="left",
    )
    _stamp(fig, (summary.get("dataset") or {}).get("banner"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_battery_verdicts(verdicts: Any, path: Path, dataset_label: str | None = None) -> Path:
    """Heat map of the pre-registered cells (rows) by observed outcome, from verdicts.csv
    only (aggregates; no per-row values)."""
    frame = pd.DataFrame(verdicts)
    colors = {
        "winner": "#1c5cab",
        "loser": "#e34948",
        "indistinguishable": GRID,
        "claim_met": "#1c5cab",
        "claim_not_met": GRID,
        "dominated": "#e34948",
        "not_dominated": GRID,
    }
    marks = {"match": "match", "contradict": "CONTRADICT", "open": "open"}
    n = max(len(frame), 1)
    fig, ax = plt.subplots(figsize=(7, 0.22 * n + 1.2), facecolor=SURFACE, layout="constrained")
    ax.set_facecolor(SURFACE)
    for i, row in enumerate(frame.itertuples(index=False)):
        observed = str(getattr(row, "observed", ""))
        ax.add_patch(plt.Rectangle((0, i), 1, 0.9, color=colors.get(observed, "#f2f1ee"), lw=0))
        ax.text(
            0.02,
            i + 0.45,
            f"{row.id}  {row.family} vs {row.vs}  {row.metric} @{row.h}  "
            f"pred {row.predict} / obs {observed}",
            va="center",
            fontsize=6.5,
            color=INK,
        )
        ax.text(
            1.02, i + 0.45, marks.get(str(row.match), str(row.match)), va="center", fontsize=6.5
        )
    ax.set_xlim(0, 1.25)
    ax.set_ylim(n, 0)
    ax.axis("off")
    ax.set_title("Model battery: pre-registered cells (observed outcome)", fontsize=9, color=INK)
    _stamp(fig, dataset_label)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path
