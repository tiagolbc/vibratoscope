"""
vibrato_complexity.py
=====================

Vibrato Complexity & Integrative Analysis module for Vibrato Scope 2.0.

This module generates a SECOND figure PNG with analyses that COMPLEMENT
(never duplicate) what vibrato_dynamics.py and regularity.py already produce.

New panels provided here
------------------------
A. Cycle-by-cycle scatter: rate vs extent per cycle (from RegularityResult)
   with convex-hull density zone and color-coded by cycle index (time).

B. Vibrato trajectory map: 2D evolution over time using a rolling window
   over rate and extent — shows "where the vibrato travels" across the note.

C. Stability decomposition bar chart: breaks stability_index into its three
   components (CV-rate, CV-extent, fragmentation) as a stacked horizontal bar,
   plus a regularity overlay bar (from RegularityResult.regularity_index).

D. Nonlinear complexity radar: DET, L (normalized), SampEn (inverted),
   jitter, shimmer, CV-rate, CV-extent — displayed as a filled radar/spider.

E. Phase duration waterfall: horizontal stacked bar showing how much time
   each detected phase occupies (pre_vibrato, onset_build, steady,
   release, fragmented, partial_active, post_vibrato).

F. Integrative text panel: combined pedagogical summary merging dynamics
   and regularity findings into a single plain-English report, with a
   dual-gauge (stability vs regularity) and a short scoring table.

Integration with GUI
--------------------
Call signature (mirrors vibrato_dynamics.py):

    from vibrato_complexity import plot_vibrato_complexity_panel

    path = plot_vibrato_complexity_panel(
        dynamics_result=dyn_result,      # VibratoDynamicsResult
        regularity_result=reg_result,    # RegularityResult  (may be None)
        filename="test.wav",
        save_path="test_complexity.png", # None → auto-named
        show_figure=False,
    )

The function returns a str with the saved PNG path.

Dependencies
------------
numpy, matplotlib, scipy  — already present in the Vibrato Scope environment.
No new external libraries required.
"""

from __future__ import annotations

import os
import textwrap
from typing import Optional, Any

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from scipy.spatial import ConvexHull

# ---------------------------------------------------------------------------
# Typing stubs (avoid hard import cycles; real objects are duck-typed)
# ---------------------------------------------------------------------------
# VibratoDynamicsResult  — from vibrato_dynamics.py
# RegularityResult       — from regularity.py


# ---------------------------------------------------------------------------
# Internal palette (consistent with vibrato_dynamics.py)
# ---------------------------------------------------------------------------
_PAL = {
    "pitch":     "#1d3557",
    "reference": "#e76f51",
    "residual":  "#6c757d",
    "vibrato":   "#4361ee",
    "extent":    "#00b4d8",
    "rate":      "#f77f00",
    "energy":    "#2a9d8f",
    "stability": "#9b5de5",
    "amplitude": "#ef476f",
    "steady":    "#2a9d8f",
    "phase": {
        "pre_vibrato":    "#6c757d",
        "onset_build":    "#f77f00",
        "steady":         "#2a9d8f",
        "release":        "#9b5de5",
        "post_vibrato":   "#adb5bd",
        "fragmented":     "#e63946",
        "partial_active": "#457b9d",
    },
}

_PHASE_ORDER = [
    "pre_vibrato", "onset_build", "steady",
    "release", "fragmented", "partial_active", "post_vibrato",
]
_PHASE_LABELS = {
    "pre_vibrato":    "Pre-vibrato",
    "onset_build":    "Onset build",
    "steady":         "Steady",
    "release":        "Release",
    "fragmented":     "Fragmented",
    "partial_active": "Partial active",
    "post_vibrato":   "Post-vibrato",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _add_gradient_background(ax, color_top="#ffffff", color_bottom="#f6f9fc"):
    cmap = LinearSegmentedColormap.from_list("g", [color_top, color_bottom])
    grad = np.linspace(0, 1, 256).reshape(256, 1)
    ax.imshow(
        grad,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        extent=(0, 1, 0, 1),
        transform=ax.transAxes,
        interpolation="bicubic",
        alpha=1.0,
        zorder=0,
    )


def _set_data_limits(ax, x, y, pad=0.15):
    """
    2.2.0: set the axis limits from the plotted data.  The gradient image
    drawn by _add_gradient_background (extent 0..1) is included in the
    autoscale limits, which forced both axes to start at 0 and squeezed the
    data into a corner.
    """
    for vals, setter in ((x, ax.set_xlim), (y, ax.set_ylim)):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        lo, hi = float(np.min(vals)), float(np.max(vals))
        span = hi - lo
        if span <= 0:
            span = max(abs(hi) * 0.1, 1e-6)
        setter(lo - pad * span, hi + pad * span)


def _style_legend(leg):
    if leg is None:
        return
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("#d9e2ec")
    leg.get_frame().set_linewidth(0.9)
    leg.get_frame().set_alpha(0.98)
    for txt in leg.get_texts():
        txt.set_fontsize(7.5)


def _safe(val, fmt=".2f"):
    if val is None:
        return "N/A"
    try:
        if not np.isfinite(float(val)):
            return "N/A"
        return format(float(val), fmt)
    except Exception:
        return "N/A"

def _get_float(obj: Any, name: str, default=np.nan) -> float:
    """Safely get a numeric attribute from a duck-typed result object."""
    if obj is None:
        return default
    try:
        value = getattr(obj, name, default)
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def _get_str(obj: Any, name: str, default="not_available") -> str:
    """Safely get a string attribute from a duck-typed result object."""
    if obj is None:
        return default
    try:
        value = getattr(obj, name, default)
        if value is None:
            return default
        return str(value)
    except Exception:
        return default


def _component_value(value, default=np.nan):
    """Return component score constrained to 0-100 when available."""
    try:
        value = float(value)
        if not np.isfinite(value):
            return default
        return float(np.clip(value, 0.0, 100.0))
    except Exception:
        return default


def _has_integrated_result(integrated) -> bool:
    """Check whether an IntegratedRegularityResult-like object is available."""
    if integrated is None:
        return False
    idx = _get_float(integrated, "integrated_regularity_index", np.nan)
    return np.isfinite(idx)


def _wrap(text, width=52):
    return textwrap.fill(str(text), width=width, subsequent_indent="  ")


def _style_card_axis(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=10, color="#15253a")
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=8.8, color="#425466")
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=8.8, color="#425466")

    ax.set_facecolor("white")
    ax.grid(True, alpha=0.16, color="#cfd8e3", linewidth=0.8)
    ax.tick_params(axis="both", labelsize=8.4, colors="#4b5d70")

    for spine in ax.spines.values():
        spine.set_color("#dbe3ec")
        spine.set_linewidth(1.0)


def _draw_progress_gauge(ax, y, value, label, color="#2a9d8f"):
    value = 0.0 if not np.isfinite(value) else float(np.clip(value, 0.0, 100.0))

    ax.add_patch(
        FancyBboxPatch(
            (0.12, y - 0.03), 0.78, 0.06,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            linewidth=0.0,
            facecolor="#e9eef5",
            transform=ax.transAxes,
            zorder=1,
        )
    )

    grad = np.linspace(0, 1, 256).reshape(1, 256)
    gauge_cmap = LinearSegmentedColormap.from_list(
        "gauge", ["#ef4444", "#f59e0b", "#10b981"]
    )
    ax.imshow(
        grad,
        extent=(0.12, 0.90, y - 0.03, y + 0.03),
        aspect="auto",
        cmap=gauge_cmap,
        transform=ax.transAxes,
        zorder=2,
        alpha=0.78,
        interpolation="bicubic",
    )

    xm = 0.12 + 0.78 * (value / 100.0)
    ax.plot([xm, xm], [y - 0.042, y + 0.042], color="#1f2937", linewidth=1.8, transform=ax.transAxes, zorder=3)
    ax.text(xm, y + 0.055, f"{value:.1f}", ha="center", va="bottom",
            fontsize=8.4, fontweight="bold", color="#1f2937", transform=ax.transAxes)
    ax.text(0.105, y, label, ha="right", va="center",
            fontsize=8.2, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.12, y - 0.055, "less", ha="left", va="top",
            fontsize=6.8, color="#6b7280", transform=ax.transAxes)
    ax.text(0.90, y - 0.055, "more", ha="right", va="top",
            fontsize=6.8, color="#6b7280", transform=ax.transAxes)


# ---------------------------------------------------------------------------
# Panel A — Rate × Extent scatter coloured by cycle index
# ---------------------------------------------------------------------------
def _panel_rate_extent_scatter(ax, reg):
    _add_gradient_background(ax, "#ffffff", "#f8fbff")
    _style_card_axis(ax, "Rate × Extent per cycle", "Rate (Hz)", "Extent (cents)")

    if reg is None:
        ax.text(
            0.5, 0.5, "Regularity result not available",
            ha="center", va="center",
            transform=ax.transAxes,
            color="#6c757d",
            fontsize=10,
        )
        return

    rates = np.asarray(reg.cycle_rates_hz, dtype=float)
    extents = np.asarray(reg.cycle_extents_cents, dtype=float)
    valid = np.isfinite(rates) & np.isfinite(extents)

    if np.sum(valid) < 3:
        ax.text(
            0.5, 0.5, "Insufficient cycles",
            ha="center", va="center",
            transform=ax.transAxes,
            color="#6c757d",
            fontsize=10,
        )
        return

    r = rates[valid]
    e = extents[valid]
    idx = np.arange(len(r))

    cmap = plt.get_cmap("plasma")
    sc = ax.scatter(
        r, e,
        c=idx,
        cmap=cmap,
        s=42,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.45,
        zorder=4,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.03, fraction=0.05)
    cbar.set_label("Cycle index", fontsize=7.5, color="#475569")
    cbar.ax.tick_params(labelsize=7, colors="#475569")
    cbar.outline.set_edgecolor("#dbe3ec")

    if len(r) >= 5:
        try:
            pts = np.column_stack([r, e])
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
            hull_pts = np.vstack([hull_pts, hull_pts[0]])
            ax.fill(
                hull_pts[:, 0], hull_pts[:, 1],
                alpha=0.07,
                color="#60a5fa",
                zorder=1,
            )
            ax.plot(
                hull_pts[:, 0], hull_pts[:, 1],
                color="#93c5fd",
                alpha=0.55,
                linewidth=1.1,
                zorder=2,
            )
        except Exception:
            pass

    mean_r = np.nanmean(r)
    mean_e = np.nanmean(e)

    ax.axvline(
        mean_r,
        color="#fb923c",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label=f"Mean rate {mean_r:.2f} Hz",
        zorder=2,
    )
    ax.axhline(
        mean_e,
        color="#38bdf8",
        linestyle="--",
        linewidth=1.1,
        alpha=0.85,
        label=f"Mean extent {mean_e:.1f} ¢",
        zorder=2,
    )

    _set_data_limits(ax, r, e)
    leg = ax.legend(fontsize=7.4, loc="best")
    _style_legend(leg)


# ---------------------------------------------------------------------------
# Panel B — Vibrato trajectory map
# ---------------------------------------------------------------------------
def _panel_trajectory_map(ax, dyn, integrated=None):
    """
    Panel B.

    Prefer the integrated rolling-window trajectory when available.
    Fallback to the previous continuous dynamics trajectory if the integrated
    layer is not available.
    """
    _add_gradient_background(ax, "#ffffff", "#faf7ff")
    _style_card_axis(ax, "Time-varying rate × extent trajectory", "Rate (Hz)", "Extent (cents)")

    # ------------------------------------------------------------------
    # Preferred source: integrated rolling-window analysis
    # ------------------------------------------------------------------
    if integrated is not None:
        centers = np.asarray(getattr(integrated, "rolling_centers_s", []), dtype=float)
        r_roll = np.asarray(getattr(integrated, "rolling_rate_mean_hz", []), dtype=float)
        e_roll = np.asarray(getattr(integrated, "rolling_extent_mean_cents", []), dtype=float)
        consistency = np.asarray(getattr(integrated, "rolling_consistency_index", []), dtype=float)

        n = min(centers.size, r_roll.size, e_roll.size)
        if n >= 3:
            centers = centers[:n]
            r_roll = r_roll[:n]
            e_roll = e_roll[:n]
            consistency = consistency[:n] if consistency.size >= n else np.full(n, np.nan)

            valid = np.isfinite(centers) & np.isfinite(r_roll) & np.isfinite(e_roll)
            if np.sum(valid) >= 3:
                rv = r_roll[valid]
                ev = e_roll[valid]
                cv = consistency[valid] if consistency.size == n else np.full(np.sum(valid), np.nan)

                if np.any(np.isfinite(cv)):
                    color_values = np.nan_to_num(cv, nan=np.nanmedian(cv[np.isfinite(cv)]))
                    cmap = plt.get_cmap("viridis")
                    norm = plt.Normalize(vmin=0, vmax=100)
                    for i in range(len(rv) - 1):
                        ax.plot(
                            rv[i:i + 2],
                            ev[i:i + 2],
                            color=cmap(norm(color_values[i])),
                            linewidth=2.0,
                            alpha=0.88,
                            zorder=3,
                        )

                    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                    sm.set_array([])
                    cbar = plt.colorbar(sm, ax=ax, pad=0.03, fraction=0.05)
                    cbar.set_label("Rolling consistency", fontsize=7.5, color="#475569")
                    cbar.ax.tick_params(labelsize=7, colors="#475569")
                    cbar.outline.set_edgecolor("#dbe3ec")
                else:
                    ax.plot(rv, ev, color="#4361ee", linewidth=2.0, alpha=0.88, zorder=3)

                ax.scatter(rv[0], ev[0], color="#16a34a", s=72, zorder=5, label="Start", marker="^")
                ax.scatter(rv[-1], ev[-1], color="#ef4444", s=72, zorder=5, label="End", marker="v")

                ax.text(
                    0.03, 0.96,
                    f"Rolling window: {_safe(getattr(integrated, 'rolling_window_s', np.nan), '.2f')} s",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.8,
                    color="#334155",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dbe3ec", alpha=0.95),
                )

                _set_data_limits(ax, rv, ev)
                leg = ax.legend(fontsize=7.4, loc="best")
                _style_legend(leg)
                return

    # ------------------------------------------------------------------
    # Fallback: previous dynamics-based trajectory
    # ------------------------------------------------------------------
    extent = np.asarray(dyn.dynamic_extent_cents, dtype=float)
    rate = np.asarray(dyn.dynamic_rate_hz, dtype=float)
    times = np.asarray(dyn.times_uniform, dtype=float)

    valid = np.isfinite(extent) & np.isfinite(rate)
    if np.sum(valid) < 10:
        ax.text(
            0.5, 0.5, "Insufficient data",
            ha="center", va="center",
            transform=ax.transAxes,
            color="#6c757d",
            fontsize=10,
        )
        return

    window = max(5, int(0.15 * 100))
    import pandas as pd

    r_sm = np.full_like(rate, np.nan)
    e_sm = np.full_like(extent, np.nan)
    r_sm[valid] = rate[valid]
    e_sm[valid] = extent[valid]

    r_sm = pd.Series(r_sm).rolling(window, center=True, min_periods=1).mean().values
    e_sm = pd.Series(e_sm).rolling(window, center=True, min_periods=1).mean().values

    valid2 = np.isfinite(r_sm) & np.isfinite(e_sm)
    if np.sum(valid2) < 5:
        ax.text(
            0.5, 0.5, "Insufficient smoothed data",
            ha="center", va="center",
            transform=ax.transAxes,
            color="#6c757d",
            fontsize=10,
        )
        return

    rv = r_sm[valid2]
    ev = e_sm[valid2]
    tv = times[valid2]
    tn = (tv - tv[0]) / max(tv[-1] - tv[0], 1e-9)

    cmap = plt.get_cmap("viridis")
    for i in range(len(rv) - 1):
        ax.plot(
            rv[i:i + 2], ev[i:i + 2],
            color=cmap(tn[i]),
            linewidth=1.7,
            alpha=0.82,
            zorder=3,
        )

    ax.scatter(rv[0], ev[0], color="#16a34a", s=68, zorder=5, label="Start", marker="^")
    ax.scatter(rv[-1], ev[-1], color="#ef4444", s=68, zorder=5, label="End", marker="v")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.03, fraction=0.05)
    cbar.set_label("Time (normalised)", fontsize=7.5, color="#475569")
    cbar.ax.tick_params(labelsize=7, colors="#475569")
    cbar.outline.set_edgecolor("#dbe3ec")

    _set_data_limits(ax, rv, ev)
    leg = ax.legend(fontsize=7.4, loc="best")
    _style_legend(leg)


# ---------------------------------------------------------------------------
# Panel C — Stability decomposition + regularity comparison
# ---------------------------------------------------------------------------
def _panel_stability_decomposition(ax, dyn, reg, integrated=None):
    """
    Panel C.

    When integrated_result is available, this panel becomes a component-level
    decomposition of the new integrated regularity index.
    """
    ax.axis("off")
    _add_gradient_background(ax, "#ffffff", "#f7fbf9")

    ax.text(
        0.02, 0.96, "Integrated regularity decomposition",
        ha="left", va="top",
        fontsize=11.5, fontweight="bold", color="#15253a",
        transform=ax.transAxes,
    )

    has_int = _has_integrated_result(integrated)

    if has_int:
        int_idx = _get_float(integrated, "integrated_regularity_index", np.nan)
        int_label = _get_str(integrated, "integrated_label", "not_available").replace("_", " ")
        reliability = _get_str(integrated, "reliability_label", "not_available").replace("_", " ")

        components = [
            ("Dynamic stability", _get_float(integrated, "dynamic_stability_component", np.nan), "#8b5cf6"),
            ("Nonlinear regularity", _get_float(integrated, "nonlinear_regularity_component", np.nan), "#2a9d8f"),
            ("Phase continuity", _get_float(integrated, "phase_continuity_component", np.nan), "#4361ee"),
            ("Excursion balance", _get_float(integrated, "excursion_balance_component", np.nan), "#00b4d8"),
            ("AM/FM phase lock", _get_float(integrated, "amfm_phase_locking_component", np.nan), "#ef476f"),
            ("Rolling consistency", _get_float(integrated, "rolling_consistency_component", np.nan), "#f77f00"),
        ]

        # Main gauge
        ax.add_patch(
            FancyBboxPatch(
                (0.08, 0.80), 0.84, 0.08,
                boxstyle="round,pad=0.004,rounding_size=0.015",
                linewidth=0,
                facecolor="#e9eef5",
                transform=ax.transAxes,
                zorder=1,
            )
        )

        grad = np.linspace(0, 1, 256).reshape(1, 256)
        gauge_cmap = LinearSegmentedColormap.from_list(
            "integrated_complexity_gauge", ["#ef4444", "#f59e0b", "#10b981"]
        )
        ax.imshow(
            grad,
            extent=(0.08, 0.92, 0.80, 0.88),
            aspect="auto",
            cmap=gauge_cmap,
            transform=ax.transAxes,
            zorder=2,
            alpha=0.90,
            interpolation="bicubic",
        )

        if np.isfinite(int_idx):
            xm = 0.08 + 0.84 * np.clip(int_idx / 100.0, 0.0, 1.0)
            ax.plot([xm, xm], [0.785, 0.895], color="#1f2937", linewidth=2.0, transform=ax.transAxes, zorder=3)
            ax.text(
                xm, 0.905, f"{int_idx:.1f}",
                ha="center", va="bottom",
                fontsize=8.2, fontweight="bold",
                color="#1f2937",
                transform=ax.transAxes,
            )

        ax.text(
            0.08, 0.755,
            f"{int_label} | reliability: {reliability}",
            ha="left", va="top",
            fontsize=7.8,
            color="#334155",
            transform=ax.transAxes,
        )

        # Component bars
        y0 = 0.66
        dy = 0.085
        for i, (label, value, color) in enumerate(components):
            y = y0 - i * dy
            val = _component_value(value, np.nan)

            ax.text(
                0.06, y,
                label,
                ha="left", va="center",
                fontsize=7.4,
                fontweight="bold",
                color="#334155",
                transform=ax.transAxes,
            )

            ax.add_patch(
                FancyBboxPatch(
                    (0.42, y - 0.025), 0.42, 0.045,
                    boxstyle="round,pad=0.004,rounding_size=0.010",
                    linewidth=0,
                    facecolor="#edf2f7",
                    transform=ax.transAxes,
                    zorder=1,
                )
            )

            if np.isfinite(val):
                ax.add_patch(
                    FancyBboxPatch(
                        (0.42, y - 0.025), 0.42 * (val / 100.0), 0.045,
                        boxstyle="round,pad=0.004,rounding_size=0.010",
                        linewidth=0,
                        facecolor=color,
                        alpha=0.86,
                        transform=ax.transAxes,
                        zorder=2,
                    )
                )
                ax.text(
                    0.86, y,
                    f"{val:.1f}",
                    ha="left", va="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#1f2937",
                    transform=ax.transAxes,
                )
            else:
                ax.text(
                    0.86, y,
                    "N/A",
                    ha="left", va="center",
                    fontsize=7.2,
                    color="#64748b",
                    transform=ax.transAxes,
                )

        return

    # ------------------------------------------------------------------
    # Fallback: old stability/regularity decomposition
    # ------------------------------------------------------------------
    stab_idx = dyn.stability_index
    reg_idx = getattr(reg, "regularity_index", np.nan) if reg else np.nan
    cv_rate = dyn.stable_cv_rate_percent
    cv_extent = dyn.stable_cv_extent_percent
    frag = dyn.fragmentation_index

    def _term(val, cap):
        if not np.isfinite(val):
            return 0.0
        return float(np.clip(1.0 - val / cap, 0.0, 1.0))

    # 2.2.0: same rule as vibrato_dynamics._compute_stability_index: a
    # missing term is left out and the remaining weights are renormalized, so
    # the segments add up to the stability index printed beside the bar.
    raw_terms = [(cv_rate, 20.0, 40.0), (cv_extent, 35.0, 35.0), (frag, 100.0, 25.0)]
    used_weight = sum(w for v, _, w in raw_terms if np.isfinite(v))
    scale = 100.0 / used_weight if used_weight > 0 else 0.0
    cr_term, ce_term, fr_term = [
        (_term(v, cap) * w * scale) if np.isfinite(v) else np.nan for v, cap, w in raw_terms
    ]

    bar_y = 0.78
    ax.add_patch(FancyBboxPatch((0.18, bar_y - 0.05), 0.72, 0.09,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor="#edf2f7", edgecolor="none",
                                transform=ax.transAxes))
    left = 0.18
    total_w = 0.72
    widths = [
        total_w * (cr_term / 100.0),
        total_w * (ce_term / 100.0),
        total_w * (fr_term / 100.0),
    ]
    colors = ["#4361ee", "#00b4d8", "#ef4444"]
    values = [cr_term, ce_term, fr_term]

    for w, c, v in zip(widths, colors, values):
        if not np.isfinite(w) or w <= 0:
            continue
        ax.add_patch(FancyBboxPatch((left, bar_y - 0.05), w, 0.09,
                                    boxstyle="round,pad=0.004,rounding_size=0.012",
                                    facecolor=c, edgecolor="none",
                                    alpha=0.88,
                                    transform=ax.transAxes))
        if w > 0.09:
            ax.text(left + w / 2, bar_y - 0.005, f"{v:.1f}",
                    ha="center", va="center", fontsize=7.6,
                    color="white", fontweight="bold",
                    transform=ax.transAxes)
        left += w

    ax.text(0.15, bar_y - 0.005, "Stability",
            ha="right", va="center", fontsize=8.3,
            color="#8b5cf6", fontweight="bold",
            transform=ax.transAxes)
    ax.text(0.91, bar_y - 0.005, f"{_safe(stab_idx, '.1f')} / 100",
            ha="left", va="center", fontsize=8.3,
            color="#8b5cf6", fontweight="bold",
            transform=ax.transAxes)

    reg_y = 0.64
    reg_val = 0.0 if not np.isfinite(reg_idx) else float(np.clip(reg_idx, 0.0, 100.0))
    ax.add_patch(FancyBboxPatch((0.18, reg_y - 0.05), 0.72, 0.09,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor="#edf2f7", edgecolor="none",
                                transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0.18, reg_y - 0.05), 0.72 * (reg_val / 100.0), 0.09,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor="#2a9d8f", edgecolor="none",
                                alpha=0.82,
                                transform=ax.transAxes))
    ax.text(0.15, reg_y - 0.005, "Regularity",
            ha="right", va="center", fontsize=8.3,
            color="#2a9d8f", fontweight="bold",
            transform=ax.transAxes)
    # 2.1.0: report N/A instead of "0.0 / 100" when no regularity index exists.
    ax.text(0.91, reg_y - 0.005, f"{_safe(reg_idx, '.1f')} / 100" if np.isfinite(reg_idx) else "N/A",
            ha="left", va="center", fontsize=8.3,
            color="#2a9d8f", fontweight="bold",
            transform=ax.transAxes)

    rows = [
        ("Stability index", _safe(stab_idx, ".1f")),
        ("Regularity index", _safe(reg_idx, ".1f")),
        ("CV rate (%)", _safe(cv_rate)),
        ("CV extent (%)", _safe(cv_extent)),
        ("Fragmentation", _safe(frag, ".1f")),
    ]

    ax_tbl = ax.inset_axes([0.04, 0.13, 0.92, 0.38])
    ax_tbl.axis("off")
    tbl = ax_tbl.table(
        cellText=[[r, v] for r, v in rows],
        colLabels=["Metric", "Value"],
        cellLoc="left",
        colLoc="left",
        loc="upper left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.6)
    tbl.scale(1, 1.22)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#dbe3ec")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#eef3f8")
            cell.set_text_props(fontweight="bold", color="#1f2937")
        else:
            cell.set_facecolor("#ffffff" if row % 2 == 1 else "#f8fbff")
            if col == 1:
                cell.set_text_props(color="#1f3b5c", fontweight="bold")
            else:
                cell.set_text_props(color="#374151")


# ---------------------------------------------------------------------------
# Panel D — Nonlinear complexity radar
# ---------------------------------------------------------------------------
def _panel_radar(ax, dyn, reg, integrated=None):
    """
    Panel D.

    If integrated_result is available, radar displays the six integrated
    regularity components. Otherwise it falls back to the old nonlinear radar.
    """
    has_int = _has_integrated_result(integrated)

    if has_int:
        categories = [
            "Dynamic\nstability",
            "Nonlinear\nregularity",
            "Phase\ncontinuity",
            "Excursion\nbalance",
            "AM/FM\nphase lock",
            "Rolling\nconsistency",
        ]

        values = [
            _component_value(_get_float(integrated, "dynamic_stability_component", np.nan), np.nan) / 100.0,
            _component_value(_get_float(integrated, "nonlinear_regularity_component", np.nan), np.nan) / 100.0,
            _component_value(_get_float(integrated, "phase_continuity_component", np.nan), np.nan) / 100.0,
            _component_value(_get_float(integrated, "excursion_balance_component", np.nan), np.nan) / 100.0,
            _component_value(_get_float(integrated, "amfm_phase_locking_component", np.nan), np.nan) / 100.0,
            _component_value(_get_float(integrated, "rolling_consistency_component", np.nan), np.nan) / 100.0,
        ]

        title = "Integrated regularity radar\n(higher = stronger component)"

    else:
        categories = [
            "DET",
            "L (norm)",
            "SampEn\n(inv)",
            "Jitter\n(inv)",
            "Shimmer\n(inv)",
            "CV-rate\n(inv)",
            "CV-extent\n(inv)",
        ]

        def _norm_inv(val, cap):
            if not np.isfinite(val):
                return np.nan
            return float(np.clip(1.0 - val / cap, 0.0, 1.0))

        det = getattr(reg, "determinism", np.nan) if reg else np.nan
        L = getattr(reg, "line_length", np.nan) if reg else np.nan
        sampen = getattr(reg, "sample_entropy", np.nan) if reg else np.nan
        jitter = getattr(reg, "jitter_local_percent", np.nan) if reg else np.nan
        shimmer = getattr(reg, "shimmer_local_percent", np.nan) if reg else np.nan
        cv_rate = dyn.stable_cv_rate_percent
        cv_ext = dyn.stable_cv_extent_percent

        values = [
            float(np.clip(det, 0, 1)) if np.isfinite(det) else np.nan,
            float(np.clip(L / 3.0, 0, 1)) if np.isfinite(L) else np.nan,
            _norm_inv(sampen, 2.0),
            _norm_inv(jitter, 20.0),
            _norm_inv(shimmer, 50.0),
            _norm_inv(cv_rate, 25.0),
            _norm_inv(cv_ext, 50.0),
        ]

        title = "Complexity radar\n(higher = better / more regular)"

    # 2.1.0: a component that could not be computed is drawn at zero and
    # labelled "n/a"; it was previously drawn at the mid-scale value 0.5,
    # which displayed an imputed score as if it had been measured.
    categories = [
        c if np.isfinite(v) else f"{c}\n(n/a)" for c, v in zip(categories, values)
    ]
    # 2.2.0: a missing component is not drawn at the centre (the position of
    # the worst score); the outline is interrupted there, a cross marks the
    # axis and the area is filled only when every component exists.
    missing = [not np.isfinite(v) for v in values]
    values = [float(v) if np.isfinite(v) else np.nan for v in values]

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_plot = values + [values[0]]
    angles_plot = angles + [angles[0]]

    ax.set_facecolor("white")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.degrees(angles), categories, fontsize=7.0, color="#64748b")
    ax.plot(angles_plot, values_plot, color="#4f6df5", linewidth=1.55, alpha=0.88,
            marker="o", markersize=3.0)
    if not any(missing):
        ax.fill(angles_plot, values_plot, color="#4f6df5", alpha=0.12)
    for ang, miss in zip(angles, missing):
        if miss:
            ax.plot([ang], [1.0], marker="x", markersize=7, color="#94a3b8",
                    linestyle="none", clip_on=False)

    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=5.8, color="#94a3b8")
    ax.grid(color="#dbe3ec", alpha=0.55, linewidth=0.75)
    ax.set_title(
        title,
        fontsize=10.0,
        fontweight="bold",
        pad=12,
        color="#15253a",
    )

# ---------------------------------------------------------------------------
# Panel E — Phase timeline
# ---------------------------------------------------------------------------
def _panel_phase_waterfall(ax, dyn):
    _add_gradient_background(ax, "#ffffff", "#fffdf8")
    _style_card_axis(ax, "Phase timeline", "% of total duration", None)

    phases = dyn.phases
    if not phases:
        ax.text(
            0.5, 0.5, "No phases detected",
            ha="center", va="center",
            transform=ax.transAxes,
            color="#6c757d",
            fontsize=10,
        )
        ax.axis("off")
        return

    durations = {}
    for ph in phases:
        name = str(ph.name)
        durations[name] = durations.get(name, 0.0) + float(ph.duration_s)

    total = max(sum(durations.values()), 1e-9)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.12)

    y_main = 0.64
    left = 0.0
    handles = []

    for pname in _PHASE_ORDER:
        dur = durations.get(pname, 0.0)
        if dur <= 0:
            continue

        color = _PAL["phase"].get(pname, "#999999")
        w = dur / total * 100.0

        ax.barh(y_main, w, left=left, height=0.18, color=color, alpha=0.84, edgecolor="none")

        if w > 7:
            ax.text(
                left + w / 2,
                y_main,
                f"{dur:.2f}s\n({w:.0f}%)",
                ha="center",
                va="center",
                fontsize=7.0,
                color="white",
                fontweight="bold",
            )

        handles.append(
            mpatches.Patch(
                color=color,
                alpha=0.84,
                label=f"{_PHASE_LABELS.get(pname, pname)} ({dur:.2f}s)",
            )
        )
        left += w

    t0 = float(dyn.times_uniform[0]) if len(dyn.times_uniform) else 0.0
    t1 = float(dyn.times_uniform[-1]) if len(dyn.times_uniform) else 1.0
    span = max(t1 - t0, 1e-9)
    y_mini = 0.28

    for ph in phases:
        name = str(ph.name)
        color = _PAL["phase"].get(name, "#999999")
        x0 = (ph.start_time_s - t0) / span * 100.0
        w = ph.duration_s / span * 100.0
        ax.barh(y_mini, w, left=x0, height=0.05, color=color, alpha=0.64, edgecolor="none")

    # 2.2.0: say what each bar is.  The upper bar groups the phases by type
    # (it is not a time axis); only the lower bar is chronological.
    ax.text(0.0, y_main + 0.12, "Share of the duration by phase type (not in time order)",
            ha="left", va="bottom", fontsize=7.2, color="#475569")
    ax.text(0.0, y_mini + 0.045, "Timeline (chronological; 0-100 % of the excerpt)",
            ha="left", va="bottom", fontsize=7.2, color="#475569")

    leg = ax.legend(
        handles=handles,
        fontsize=6.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=True,
    )
    _style_legend(leg)


# ---------------------------------------------------------------------------
# Panel F — Integrative text + dual gauge
# ---------------------------------------------------------------------------
def _panel_integrative_text(ax, dyn, reg, integrated=None, filename=""):
    """
    Panel F.

    Uses the new IntegratedRegularityResult when available, while preserving
    the previous dynamics + regularity fallback.
    """
    ax.axis("off")
    _add_gradient_background(ax, "#fafafa", "#f0f4ff")

    has_int = _has_integrated_result(integrated)

    stab_idx = dyn.stability_index
    reg_idx = getattr(reg, "regularity_index", np.nan) if reg else np.nan
    reg_lbl = getattr(reg, "regularity_label", "N/A") if reg else "N/A"

    if has_int:
        int_idx = _get_float(integrated, "integrated_regularity_index", np.nan)
        int_label = _get_str(integrated, "integrated_label", "not_available").replace("_", " ")
        reliability = _get_str(integrated, "reliability_label", "not_available").replace("_", " ")
        polarity = _get_str(integrated, "initial_polarity", "not_available").replace("_", " ")
        balance_label = _get_str(integrated, "excursion_balance_label", "not_available").replace("_", " ")
        amfm_label = _get_str(integrated, "amfm_phase_stability_label", "not_available").replace("_", " ")
    else:
        int_idx = np.nan
        int_label = "not available"
        reliability = "not available"
        polarity = "not available"
        balance_label = "not available"
        amfm_label = "not available"

    gauge_cmap = LinearSegmentedColormap.from_list(
        "g", ["#e63946", "#f4a261", "#2a9d8f"]
    )

    ax.text(
        0.03, 0.96, "Integrated interpretation",
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold", color="#0f172a"
    )

    gauges = [
        (0.83, "Integrated", int_idx, "#1d4ed8"),
        (0.71, "Stability", stab_idx, _PAL["stability"]),
        (0.59, "Regularity", reg_idx, _PAL["energy"]),
    ]

    for (gy, gy_title, gval, gcolor) in gauges:
        ax_g = ax.inset_axes([0.18, gy, 0.72, 0.075])
        ax_g.axis("off")

        grad = np.linspace(0, 1, 256).reshape(1, 256)
        ax_g.imshow(
            grad,
            extent=(0, 1, 0.20, 0.72),
            aspect="auto",
            cmap=gauge_cmap,
            alpha=0.92,
        )

        ax.text(
            0.03, gy + 0.030, gy_title,
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=8.1, fontweight="bold", color=gcolor
        )

        if np.isfinite(gval):
            xm = np.clip(float(gval) / 100.0, 0.0, 1.0)
            ax_g.plot([xm, xm], [0.10, 0.95], color="#1d3557", linewidth=2.0)
            ax_g.text(
                xm, 1.00, f"{gval:.1f}",
                ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#1d3557"
            )

        ax_g.text(0.0, -0.10, "less", ha="left", va="top", fontsize=6.5, color="#64748b")
        ax_g.text(1.0, -0.10, "more", ha="right", va="top", fontsize=6.5, color="#64748b")
        ax_g.set_xlim(0, 1)
        ax_g.set_ylim(0, 1)

    table_rows = [
        ("Integrated label", int_label),
        ("Reliability", reliability),
        ("Initial polarity", polarity),
        ("Excursion balance", balance_label),
        ("AM/FM phase", amfm_label),
        ("Mean rate (Hz)", _safe(dyn.stable_mean_rate_hz)),
        ("Mean extent (¢)", _safe(dyn.stable_mean_extent_cents)),
        ("Drift (¢/s)", _safe(dyn.drift_rate_cents_per_s)),
    ]

    ax_tbl = ax.inset_axes([0.03, 0.28, 0.46, 0.25])
    ax_tbl.axis("off")

    tbl = ax_tbl.table(
        cellText=[[r, v] for r, v in table_rows],
        colLabels=["Metric", "Value"],
        loc="upper left",
        cellLoc="left",
        bbox=[0, 0, 1, 1],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.8)

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cfd8dc")
        if row == 0:
            cell.set_facecolor("#e8edf7")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor("#ffffff" if row % 2 == 0 else "#f7f9ff")

    ax_fb = ax.inset_axes([0.53, 0.28, 0.44, 0.25])
    ax_fb.axis("off")

    lines = []

    if has_int:
        int_fb = list(getattr(integrated, "feedback_lines", [])[:4])
        int_notes = list(getattr(integrated, "notes", [])[:2])
        lines.extend([f"• {line}" for line in int_fb])
        lines.extend([f"• {line}" for line in int_notes])
    else:
        dyn_fb = list(dyn.teacher_feedback_lines[:3])
        reg_fb = list(getattr(reg, "notes", [])[:2]) if reg else []
        tech_fb = list(dyn.technical_notes[:2])
        lines.extend([f"• {line}" for line in dyn_fb])
        lines.extend([f"• {line}" for line in reg_fb])
        lines.extend([f"• {line}" for line in tech_fb])

    fb_text = "\n".join(lines) if lines else "No additional integrated notes."

    ax_fb.text(
        0.02, 0.98, fb_text,
        transform=ax_fb.transAxes,
        va="top", ha="left",
        fontsize=6.8,
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#ffffff",
            edgecolor="#cfd8dc",
            alpha=0.97,
        ),
        clip_on=False,
    )

    summary_parts = []

    if has_int and np.isfinite(int_idx):
        if int_idx >= 75:
            summary_parts.append("The integrated regularity profile is strong, combining stable dynamics with organized temporal structure.")
        elif int_idx >= 55:
            summary_parts.append("The integrated regularity profile is moderate, with some stable features and some local variability.")
        else:
            summary_parts.append("The integrated regularity profile is weak or unstable, suggesting fragmented or inconsistent vibrato organization.")

        if polarity not in {"not available", "not_available"}:
            summary_parts.append(f"The first clear vibrato movement is classified as {polarity}.")

        if balance_label not in {"not available", "not_available"}:
            summary_parts.append(f"The upper/lower excursion pattern is {balance_label}.")

        if amfm_label not in {"not available", "not_available"}:
            summary_parts.append(f"AM/FM phase behavior is classified as {amfm_label}.")
    else:
        if np.isfinite(stab_idx) and np.isfinite(reg_idx):
            if stab_idx >= 70 and reg_idx >= 70:
                summary_parts.append("Both stability and regularity are high. The vibrato is well controlled and consistent.")
            elif stab_idx >= 70 and reg_idx < 50:
                summary_parts.append("The vibrato is dynamically stable but less predictable in its fine structure.")
            elif stab_idx < 50 and reg_idx >= 70:
                summary_parts.append("The vibrato is cyclically regular but dynamically unstable over the note.")
            elif stab_idx < 50 and reg_idx < 50:
                summary_parts.append("Both stability and regularity are low. The vibrato is fragmented and inconsistent.")
            else:
                summary_parts.append("The vibrato shows intermediate stability and regularity, with partial control.")

    if not summary_parts:
        summary_parts.append("Insufficient data to generate an integrated summary.")

    summary = " ".join(summary_parts)

    ax_int = ax.inset_axes([0.03, 0.06, 0.94, 0.16])
    ax_int.axis("off")
    ax_int.text(
        0.02, 0.96, _wrap(summary, width=80),
        transform=ax_int.transAxes,
        va="top", ha="left",
        fontsize=7.2,
        linespacing=1.18,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#ffffff",
            edgecolor="#cfd8dc",
            alpha=0.97,
        ),
        clip_on=False,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def plot_vibrato_complexity_panel(
    dynamics_result,
    regularity_result=None,
    integrated_result=None,
    filename: str = "",
    save_path: Optional[str] = None,
    show_figure: bool = False,
) -> str:
    base_name = os.path.basename(filename) if filename else "Vibrato Analysis"

    if save_path is None:
        stem = os.path.splitext(base_name)[0]
        save_path = f"{stem}_complexity_analysis.png"

    dyn = dynamics_result
    reg = regularity_result
    integrated = integrated_result

    fig = plt.figure(figsize=(17.2, 9.9), facecolor="#f4f7fb")

    gs = GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[0.98, 0.94],
        hspace=0.28,
        wspace=0.20,
    )
    fig.subplots_adjust(left=0.038, right=0.978, top=0.905, bottom=0.065)

    fig.text(
        0.043, 0.968,
        "Complexity, Phase & Integrated Regularity",
        ha="left", va="top",
        fontsize=18.5, fontweight="bold", color="#15253a",
    )
    fig.text(
        0.043, 0.942,
        base_name,
        ha="left", va="top",
        fontsize=9.9, color="#64748b",
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    ax_d = fig.add_subplot(gs[1, 0], polar=True)
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    _panel_rate_extent_scatter(ax_a, reg)
    _panel_trajectory_map(ax_b, dyn, integrated)
    _panel_stability_decomposition(ax_c, dyn, reg, integrated)
    _panel_radar(ax_d, dyn, reg, integrated)
    _panel_phase_waterfall(ax_e, dyn)
    _panel_integrative_text(ax_f, dyn, reg, integrated, filename)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show_figure:
        plt.show()
    else:
        plt.close(fig)

    return save_path
