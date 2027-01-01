from __future__ import annotations

"""
PySide6 preview GUI for Vibrato Scope.

This file keeps the existing analysis pipeline and focuses on the presentation
layer only. It is intended as a UI migration sketch that gets much closer to a
modern product-style interface while preserving the current analysis logic.

Important:
- This is a main-window migration preview.
- The legacy audio recorder window is still implemented in Tkinter in
  audio_recorder.py and should be migrated separately for a full Qt-only app.
- run.py also needs a small update because this class is now a QMainWindow,
  not a Tkinter widget.
"""

import os
import sys
import shutil
import traceback
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import SpanSelector
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

import sounddevice as sd

try:
    from PySide6.QtCore import Qt, QTimer, QSize
    from PySide6.QtGui import QPixmap, QGuiApplication, QIcon, QColor, QPainter, QAction
    from PySide6.QtWidgets import (
        QApplication,
        QMainWindow,
        QWidget,
        QFrame,
        QLabel,
        QPushButton,
        QVBoxLayout,
        QHBoxLayout,
        QFormLayout,
        QListWidget,
        QComboBox,
        QLineEdit,
        QTextEdit,
        QMessageBox,
        QFileDialog,
        QDialog,
        QDialogButtonBox,
        QScrollArea,
        QButtonGroup,
        QRadioButton,
        QSizePolicy,
        QProgressBar,
        QGridLayout,
    )
except ImportError as exc:
    raise ImportError(
        "PySide6 is required for this preview GUI. Install it with: pip install PySide6"
    ) from exc

from pitch import (
    load_audio,
    extract_pitch_with_praat,
    extract_pitch_with_praat_adaptive,
    extract_pitch_with_yin,
    extract_pitch_with_hps,
    extract_pitch_with_reaper,
    extract_pitch_with_sfeeds,
    extract_harmonic_pitch,
)
from filters import filter_pitch_outliers, preprocess_vibrato_contour
from utils import (
    convert_to_cents,
    remove_mean_or_median,
    resample_to_uniform_time,
    sample_entropy,
    frequency_to_note_name,
)
from spectrogram import plot_spectrogram
from core import (
    detect_vibrato_cycles,
    compute_cycle_parameters,
    filter_vibrato_cycles,
    compute_cv,
    analyze_vibrato,
    create_vibrato_dataframe,
    smooth_vibrato_parameters,
    compute_jitter_metrics,
    exclude_edge_half_cycles,
)
from cycle_model import (
    half_cycles_from_params,
    full_cycle_measurements,
    summarize_full_cycles,
    shape_codebook,
    full_cycle_jitter_metrics,
)
from f0_noise_floor import noise_floor_for_regions
from web_corefm import compute_web_corefm
# Experimental (2.2.0): cycle-to-cycle periodicity. Optional; a failure here
# must never break the analysis.
try:
    from vibrato_periodicity import (
        analyze_periodicity,
        combine_periodicity_summaries,
        periodicity_empty_dict,
        periodicity_result_to_dict,
        plot_periodicity_panel,
    )
except Exception as _periodicity_import_error:  # pragma: no cover
    print(f"[WARN] Experimental periodicity module unavailable: {_periodicity_import_error}")
    analyze_periodicity = None

    def periodicity_empty_dict(status="not_computed"):
        return {
            "Periodicity_ExperimentalNote": "Experimental: cycle-to-cycle periodicity; module unavailable.",
            "Periodicity_Index_0_100": np.nan, "Periodicity_S": np.nan,
            "Periodicity_Loss_Rate": np.nan, "Periodicity_Loss_Extent": np.nan,
            "Periodicity_Loss_ShapeNoise": np.nan, "Periodicity_Pairs": np.nan,
            "Periodicity_Cycles": np.nan, "Periodicity_Coverage": np.nan,
            "Periodicity_Runs": np.nan, "Periodicity_AnalysableSpan_s": np.nan,
            "Periodicity_RateTrend_pct_per_s": np.nan, "Periodicity_ExtentTrend_pct_per_s": np.nan,
            "Periodicity_Status": "module_unavailable",
            "Periodicity_DefinitionsVersion": "experimental-2.2.0",
        }
from audio_recorder import AudioRecorder

from regularity import (
    analyze_vibrato_regularity,
    regularity_result_to_dict,
    plot_regularity_analysis,
    fit_batch_regularity_pca,
)
from vibrato_dynamics import (
    analyze_vibrato_dynamics,
    DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS,
    dynamics_result_to_dict,
    dynamics_series_to_dataframe,
    plot_vibrato_dynamics_panel,
    phases_to_dataframe,
    VIBRATO_DYNAMICS_OPTION_HELP,
)

from vibrato_integrated_regularity import (
    analyze_integrated_vibrato_regularity,
    integrated_regularity_result_to_dict,
    integrated_regularity_series_to_dataframe,
    integrated_regularity_rolling_to_dataframe,
    plot_integrated_regularity_panel,
)

from research_profile import (
    analyze_research_profile,
    research_profile_result_to_dict,
    profile_series_to_dataframe,
    profile_segment_summary_to_dataframe,
    profile_trend_descriptors_to_dataframe,
    plot_research_profile_panel,
)

from vibrato_modulation_shape import (
    analyze_modulation_shape_from_dynamics,
    modulation_shape_result_to_dict,
    modulation_shape_empty_dict,
    modulation_shape_spectrum_to_dataframe,
    modulation_shape_rolling_to_dataframe,
    modulation_shape_waveforms_to_dataframe,
    plot_modulation_shape_panel,
)

from vibrato_source_filter_amfm import (
    analyze_source_filter_amfm_from_dynamics,
    source_filter_amfm_result_to_dict,
    source_filter_amfm_series_to_dataframe,
    source_filter_amfm_harmonics_to_dataframe,
    plot_source_filter_amfm_panel,
)

from vibrato_advanced_options import (
    ADVANCED_ANALYSIS_DEFAULTS,
    ADVANCED_ANALYSIS_OPTION_HELP,
    ADVANCED_CREDITS_ADDITION,
)

APP_VERSION = "2.2.1"

UI_BG = "#09111f"
UI_PANEL = "#0f1b2d"
UI_PANEL_ALT = "#13243a"
UI_PANEL_ALT_2 = "#172a43"
UI_BORDER = "#223858"
UI_TEXT = "#edf4ff"
UI_MUTED = "#93a9cb"
UI_ACCENT = "#38bdf8"
UI_ENTRY_BG = "#0d1726"
UI_PURPLE = "#8b5cf6"
UI_MAGENTA = "#ec4899"

# -------------------------------------------------------------------------
# GUI-local report plot style
# -------------------------------------------------------------------------
# These functions intentionally live in gui_pyside6_fixed.py so the release
# styling can be changed without modifying spectrogram.py or the analysis math.

_VS_DARK_BG = "#07111f"
_VS_DARK_CARD = "#0d1b2f"
_VS_DARK_AX = "#0a1728"
_VS_DARK_GRID = "#35506d"
_VS_DARK_SPINE = "#365f8a"
_VS_DARK_TEXT = "#edf4ff"
_VS_DARK_MUTED = "#9fb5d6"
_VS_CYAN = "#38d8ff"
_VS_BLUE = "#2563ff"
_VS_RED = "#ff4d45"
_VS_GREEN = "#35d64f"
_VS_RAW_RATE = "#a89984"


def _vs_as_float_array(x):
    return np.asarray(x, dtype=float).ravel()


def _vs_save_figure(fig, save_path=None, dpi=300):
    if save_path:
        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
            edgecolor="none",
        )
    plt.close(fig)
    return save_path


def _vs_add_brand(fig, right=False):
    x = 0.955 if right else 0.035
    ha = "right" if right else "left"
    fig.text(
        x,
        0.965,
        "∿  VibratoScope",
        ha=ha,
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#dbeafe",
    )


def _vs_add_panel_card(fig, ax, pad_x=0.012, pad_y=0.028):
    """
    Draw a rounded card behind an axis using figure coordinates.
    """
    pos = ax.get_position()
    x0 = max(0.0, pos.x0 - pad_x)
    y0 = max(0.0, pos.y0 - pad_y)
    w = min(1.0, pos.width + 2 * pad_x)
    h = min(1.0, pos.height + 2 * pad_y)

    card = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=fig.transFigure,
        linewidth=1.05,
        edgecolor="#1f4f7d",
        facecolor="#0b1a2e",
        alpha=0.92,
        zorder=-10,
        clip_on=False,
    )
    fig.patches.append(card)


def _vs_style_dark_axis(ax, title, xlabel=None, ylabel=None, title_size=13.0):
    ax.set_facecolor(_VS_DARK_AX)

    ax.set_title(
        title,
        fontsize=title_size,
        fontweight="bold",
        color=_VS_DARK_TEXT,
        pad=12,
    )

    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=11.0, color=_VS_DARK_TEXT, labelpad=8)

    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=11.0, color=_VS_DARK_TEXT, labelpad=8)

    ax.tick_params(axis="both", colors=_VS_DARK_TEXT, labelsize=10.0)
    ax.grid(
        True,
        color=_VS_DARK_GRID,
        alpha=0.42,
        linewidth=0.8,
        linestyle="--",
    )
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color(_VS_DARK_SPINE)
        spine.set_linewidth(1.0)


def _vs_style_legend(legend):
    if legend is None:
        return

    frame = legend.get_frame()
    frame.set_facecolor("#0d1d31")
    frame.set_edgecolor("#3a638d")
    frame.set_linewidth(1.0)
    frame.set_alpha(0.92)

    for text in legend.get_texts():
        text.set_color(_VS_DARK_TEXT)
        text.set_fontsize(10.0)


def plot_before_after_filter(
    t_uniform,
    cents_uniform,
    filtered_cents,
    save_path="analysis_before_after_filter.png",
):
    """
    GUI-local dark-mode version of the before/after filtering figure.

    Same inputs and output behavior as the original spectrogram.py function.
    Only the visual style is changed.
    """
    t_uniform = _vs_as_float_array(t_uniform)
    cents_uniform = _vs_as_float_array(cents_uniform)
    filtered_cents = _vs_as_float_array(filtered_cents)

    n = min(len(t_uniform), len(cents_uniform), len(filtered_cents))
    t_uniform = t_uniform[:n]
    cents_uniform = cents_uniform[:n]
    filtered_cents = filtered_cents[:n]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14.8, 8.3),
        sharex=True,
        facecolor=_VS_DARK_BG,
    )

    fig.subplots_adjust(
        left=0.075,
        right=0.965,
        top=0.865,
        bottom=0.085,
        hspace=0.36,
    )

    fig.text(
        0.5,
        0.965,
        "Before and After Filtering",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        color=_VS_DARK_TEXT,
    )
    _vs_add_brand(fig, right=True)

    ax1, ax2 = axes

    # ------------------------------------------------------------------
    # Top panel: centered pitch contour
    # ------------------------------------------------------------------
    _vs_style_dark_axis(
        ax1,
        "Centered Pitch Contour",
        ylabel="Cents",
        title_size=14,
    )

    valid_raw = np.isfinite(t_uniform) & np.isfinite(cents_uniform)
    if np.any(valid_raw):
        ax1.plot(
            t_uniform[valid_raw],
            cents_uniform[valid_raw],
            color=_VS_CYAN,
            linewidth=2.1,
            alpha=0.98,
            label="Centered Pitch",
        )

    ax1.axhline(
        0,
        color="#dbeafe",
        linewidth=1.05,
        linestyle=(0, (5, 3)),
        alpha=0.65,
    )
    leg1 = ax1.legend(loc="upper right", fontsize=10)
    _vs_style_legend(leg1)

    # ------------------------------------------------------------------
    # Bottom panel: filtered vibrato component
    # ------------------------------------------------------------------
    _vs_style_dark_axis(
        ax2,
        "Filtered Vibrato Component",
        xlabel="Time (s)",
        ylabel="Cents",
        title_size=14,
    )

    valid_filt = np.isfinite(t_uniform) & np.isfinite(filtered_cents)
    if np.any(valid_filt):
        ax2.plot(
            t_uniform[valid_filt],
            filtered_cents[valid_filt],
            color=_VS_RED,
            linewidth=2.1,
            alpha=0.98,
            label="Vibrato Component (Filtered)",
        )

    ax2.axhline(
        0,
        color="#dbeafe",
        linewidth=1.05,
        linestyle=(0, (5, 3)),
        alpha=0.65,
    )
    leg2 = ax2.legend(loc="upper right", fontsize=10)
    _vs_style_legend(leg2)

    for ax in axes:
        _vs_add_panel_card(fig, ax)

    return _vs_save_figure(fig, save_path)


def plot_peaks_troughs(
    t_valid,
    cents_filtered,
    peaks,
    troughs,
    save_path="peak_trough_detection.png",
    title="Peak and Trough Detection",
):
    """
    GUI-local dark-mode version of the peak/trough detection figure.

    Used for both:
    - global peak/trough figure
    - per-region peak/trough figure
    """
    t_valid = _vs_as_float_array(t_valid)
    cents_filtered = _vs_as_float_array(cents_filtered)
    peaks = np.asarray(peaks, dtype=int)
    troughs = np.asarray(troughs, dtype=int)

    n = min(len(t_valid), len(cents_filtered))
    t_valid = t_valid[:n]
    cents_filtered = cents_filtered[:n]

    fig, ax = plt.subplots(
        figsize=(14.8, 8.3),
        facecolor=_VS_DARK_BG,
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.965,
        top=0.84,
        bottom=0.12,
    )

    _vs_add_brand(fig, right=False)

    _vs_style_dark_axis(
        ax,
        title,
        xlabel="Time (s)",
        ylabel="Cents (centered)",
        title_size=19,
    )

    valid = np.isfinite(t_valid) & np.isfinite(cents_filtered)
    if np.any(valid):
        ax.plot(
            t_valid[valid],
            cents_filtered[valid],
            color=_VS_CYAN,
            linewidth=2.35,
            alpha=0.98,
            label="Filtered Signal",
            zorder=2,
        )

    if len(peaks) > 0 and n > 0:
        good_peaks = peaks[(peaks >= 0) & (peaks < n)]
        good_peaks = good_peaks[np.isfinite(cents_filtered[good_peaks])]
        if len(good_peaks) > 0:
            ax.scatter(
                t_valid[good_peaks],
                cents_filtered[good_peaks],
                s=64,
                color="#ff1f2d",
                edgecolors="#ffd1d1",
                linewidths=0.8,
                label="Peaks",
                zorder=4,
            )

    if len(troughs) > 0 and n > 0:
        good_troughs = troughs[(troughs >= 0) & (troughs < n)]
        good_troughs = good_troughs[np.isfinite(cents_filtered[good_troughs])]
        if len(good_troughs) > 0:
            ax.scatter(
                t_valid[good_troughs],
                cents_filtered[good_troughs],
                s=64,
                color=_VS_GREEN,
                edgecolors="#b9ffbf",
                linewidths=0.8,
                label="Troughs",
                zorder=4,
            )

    leg = ax.legend(loc="upper left", fontsize=11, frameon=True)
    _vs_style_legend(leg)

    _vs_add_panel_card(fig, ax, pad_x=0.018, pad_y=0.04)

    return _vs_save_figure(fig, save_path)


def plot_vibrato_rate(df, df_smoothed, save_path="vibrato_rate.png"):
    """
    GUI-local dark-mode version of the vibrato-rate figure.

    Same inputs and output behavior as the original spectrogram.py function.
    Only the visual style is changed.
    """
    df_plot = df.copy()

    if "VibratoRate" not in df_plot.columns:
        df_plot["VibratoRate"] = 1.0 / (2.0 * df_plot["cycle_time"])

    fig, ax = plt.subplots(
        figsize=(14.8, 8.3),
        facecolor=_VS_DARK_BG,
    )

    fig.subplots_adjust(
        left=0.085,
        right=0.965,
        top=0.84,
        bottom=0.12,
    )

    _vs_add_brand(fig, right=False)

    _vs_style_dark_axis(
        ax,
        "Vibrato Rate per Half-Cycle",
        xlabel="Cycle #",
        ylabel="Rate (Hz)",
        title_size=21,
    )

    x_raw = np.asarray(df_plot.index, dtype=float)
    y_raw = df_plot["VibratoRate"].to_numpy(dtype=float)
    valid_raw = np.isfinite(x_raw) & np.isfinite(y_raw)

    if np.any(valid_raw):
        ax.plot(
            x_raw[valid_raw],
            y_raw[valid_raw],
            color=_VS_RAW_RATE,
            linewidth=1.65,
            marker="o",
            markersize=4.2,
            markerfacecolor="#07111f",
            markeredgecolor=_VS_RAW_RATE,
            alpha=0.95,
            label="Rate",
            zorder=2,
        )

    if (
        df_smoothed is not None
        and not df_smoothed.empty
        and ("cycle_time", "mean") in df_smoothed.columns
    ):
        smoothed_rate = 1.0 / (2.0 * df_smoothed[("cycle_time", "mean")])
        x_s = np.asarray(smoothed_rate.index, dtype=float)
        y_s = smoothed_rate.to_numpy(dtype=float)
        valid_s = np.isfinite(x_s) & np.isfinite(y_s)

        if np.any(valid_s):
            ax.plot(
                x_s[valid_s],
                y_s[valid_s],
                color=_VS_BLUE,
                linewidth=2.35,
                marker="o",
                markersize=5.2,
                markerfacecolor=_VS_BLUE,
                markeredgecolor="#93c5fd",
                label="Smoothed Rate",
                zorder=3,
            )

    leg = ax.legend(loc="lower right", fontsize=11, frameon=True)
    _vs_style_legend(leg)

    _vs_add_panel_card(fig, ax, pad_x=0.018, pad_y=0.04)

    return _vs_save_figure(fig, save_path)


class tk:
    NORMAL = "normal"
    DISABLED = "disabled"
    END = "end"


class Var:
    def __init__(self, value=None):
        self._value = value
        self._callbacks = []

    def get(self):
        return self._value

    def set(self, value):
        old = self._value
        self._value = value
        if old != value:
            for cb in list(self._callbacks):
                try:
                    cb(None, None, None)
                except TypeError:
                    try:
                        cb()
                    except Exception:
                        pass
                except Exception:
                    pass

    def trace_add(self, mode, callback):
        self._callbacks.append(callback)


class messagebox:
    @staticmethod
    def showinfo(title, text, **kwargs):
        QMessageBox.information(kwargs.get("parent"), title, str(text))
        return True

    @staticmethod
    def showwarning(title, text, **kwargs):
        QMessageBox.warning(kwargs.get("parent"), title, str(text))
        return True

    @staticmethod
    def showerror(title, text, **kwargs):
        QMessageBox.critical(kwargs.get("parent"), title, str(text))
        return True

    @staticmethod
    def askyesno(title, text, **kwargs):
        result = QMessageBox.question(
            kwargs.get("parent"),
            title,
            str(text),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        return result == QMessageBox.Yes


class filedialog:
    @staticmethod
    def _filters(filetypes):
        if not filetypes:
            return "All Files (*)"
        parts = []
        for label, pattern in filetypes:
            if isinstance(pattern, (list, tuple)):
                pattern = " ".join(pattern)
            parts.append(f"{label} ({pattern})")
        return ";;".join(parts)

    @staticmethod
    def askopenfilename(filetypes=None, title="Open File", initialdir=""):
        path, _ = QFileDialog.getOpenFileName(None, title, initialdir or "", filedialog._filters(filetypes))
        return path

    @staticmethod
    def askopenfilenames(filetypes=None, title="Open Files", initialdir=""):
        paths, _ = QFileDialog.getOpenFileNames(None, title, initialdir or "", filedialog._filters(filetypes))
        return paths

    @staticmethod
    def askdirectory(title="Select Folder", initialdir=""):
        return QFileDialog.getExistingDirectory(None, title, initialdir or "")


class QtButtonAdapter:
    def __init__(self, widget: QPushButton):
        self.widget = widget

    def config(self, **kwargs):
        if "state" in kwargs:
            state = kwargs.pop("state")
            self.widget.setEnabled(state != tk.DISABLED)
        if "text" in kwargs:
            self.widget.setText(str(kwargs.pop("text")))

    configure = config

    def cget(self, key):
        if key == "state":
            return tk.NORMAL if self.widget.isEnabled() else tk.DISABLED
        if key == "text":
            return self.widget.text()
        return None


class QtComboAdapter:
    def __init__(self, widget: QComboBox, var: Var | None = None):
        self.widget = widget
        self.var = var
        self.widget.currentTextChanged.connect(self._sync_var)

    def _sync_var(self, text):
        if self.var is not None:
            self.var.set(text)

    def __setitem__(self, key, value):
        if key == "values":
            current = self.widget.currentText()
            self.widget.blockSignals(True)
            self.widget.clear()
            self.widget.addItems(list(value))
            self.widget.blockSignals(False)
            if current:
                idx = self.widget.findText(current)
                if idx >= 0:
                    self.widget.setCurrentIndex(idx)
                elif self.widget.count() > 0:
                    self.widget.setCurrentIndex(0)
        else:
            raise KeyError(key)

    def current(self, index):
        self.widget.setCurrentIndex(index)

    def get(self):
        return self.widget.currentText()

    def set(self, text):
        idx = self.widget.findText(str(text))
        if idx >= 0:
            self.widget.setCurrentIndex(idx)


class QtListBoxAdapter:
    def __init__(self, widget: QListWidget):
        self.widget = widget

    def insert(self, index, text):
        self.widget.addItem(str(text))

    def delete(self, start, end=None):
        self.widget.clear()

    def see(self, index):
        self.widget.scrollToBottom()

    def config(self, **kwargs):
        return None

    configure = config


ANALYSIS_CREDITS_TEXT = (
    "Selected background concepts acknowledged in Vibrato Scope 2.0 include:\n"
    "• HoE / rHE half-extent approaches associated with Herbst et al. (2017) and Glasner and Johnson (2020).\n"
    "• Rate of Frequency Change (RFC) concept discussed by Vatti et al. (2014), with related perceptual rate-extent discussion by Wooding and Nix (2016).\n"
    "• Nonlinear regularity analysis, including Sample Entropy, recurrence analysis, DET, L, and PCA-oriented interpretation inspired by Acosta Martínez and Daffern (2023).\n\n"
    "Functions implemented independently in Vibrato Scope 2.0 by Dr. Tiago Lima Bicalho Cruz include:\n"
    "• Dynamic vibrato episode analysis with time-varying extent and rate tracking from a single selected pitch contour.\n"
    "• Excerpt classification distinguishing full vibrato events, stable excerpts, emergence-to-stable material, stable-to-release material, and partial fragments.\n"
    "• Teacher-facing feedback, stability interpretation, and segment-based description of vibrato behavior across the note.\n"
    "• Research-profile analysis with full-versus-steady comparison, segment summaries, onset-transition duration descriptors, and interpretable descriptive profile labels.\n"
    "• Integrated regularity visualization combining dynamic stability, nonlinear regularity, phase-slip continuity, excursion balance, AM/FM phase locking, and rolling consistency.\n"
    "• Optional observed RMS-envelope FM/AM coupling when raw audio is available, "
    "reported cautiously as an acoustic association rather than proof of active amplitude vibrato.\n\n"
    "Important interpretation note:\n"
    "Dynamic outputs are most informative when the selected region includes a meaningful portion of the vibrato event. "
    "If only a short stable excerpt is selected, onset and release conclusions may not be available.\n\n"
    "The software implementation here is an independent adaptation by Dr. Tiago Lima Bicalho Cruz for Vibrato Scope 2.0."
)

ANALYSIS_CREDITS_TEXT = ANALYSIS_CREDITS_TEXT + ADVANCED_CREDITS_ADDITION

ANALYSIS_OPTION_HELP = {
    "smoothing_window": (
        "Smoothing window (cycles)\n\n"
        "What it is:\n"
        "This controls the rolling window used to smooth half-cycle measurements such as rate and extent.\n\n"
        "What it does:\n"
        "It reduces short-term fluctuations and makes the smoothed curves more stable.\n\n"
        "If you increase it:\n"
        "The curve becomes smoother and less noisy, but small local changes may disappear.\n\n"
        "If you decrease it:\n"
        "You preserve more local variation, but the curve may look noisier.\n\n"
        "Default:\n"
        "3 is usually a good compromise between stability and detail."
    ),
    "resample_method": (
        "Resampling method\n\n"
        "What it is:\n"
        "This defines how the original pitch contour is interpolated onto a uniform time grid.\n\n"
        "Options:\n"
        "• linear: safest and most conservative for peak/trough detection\n"
        "• pchip: smoother, but shape-preserving\n"
        "• cubic: smoothest, but may create overshoot or artificial extrema\n\n"
        "Recommendation:\n"
        "For vibrato detection, linear is usually the safest default."
    ),
    "extent_mode": (
        "Extent mode\n\n"
        "What it is:\n"
        "This chooses how half-extent is measured.\n\n"
        "Options:\n"
        "• hoe: Half-of-Extent. Based on the difference between successive extrema.\n"
        "• rhe: Relative Half-Extent. Measured relative to an estimated middle pitch line.\n\n"
        "What changes:\n"
        "HoE is more conservative and less sensitive to pitch drift.\n"
        "rHE is more sensitive to changes relative to the intended pitch line and may better capture drift-related behavior."
    ),
    "extent_source": (
        "Extent source\n\n"
        "What it is:\n"
        "This chooses which contour is used for measuring extent values.\n\n"
        "Options:\n"
        "• raw: extent is measured from the unfiltered centered contour\n"
        "• filtered: extent is measured from the band-pass filtered contour\n\n"
        "What changes:\n"
        "Raw usually preserves amplitude better.\n"
        "Filtered is attenuated near the band-pass cutoffs: with the default 3-9 Hz band, "
        "extent is about 10% low at 8 Hz and about 50% low at 9 Hz. Use raw for research measurements."
    ),
    "peak_prominence": (
        "Peak prominence\n\n"
        "What it is:\n"
        "Minimum prominence required for a peak or trough to be accepted.\n\n"
        "If you increase it:\n"
        "Only stronger extrema are kept. This reduces false detections, but may miss weak vibrato.\n\n"
        "If you decrease it:\n"
        "More extrema are detected, but noise and spurious peaks may appear."
    ),
    "peak_distance": (
        "Peak distance (samples)\n\n"
        "What it is:\n"
        "Minimum separation between peaks of the same polarity in the resampled contour.\n\n"
        "If you increase it:\n"
        "Detection becomes more conservative and may prevent unrealistically fast oscillations.\n\n"
        "If you decrease it:\n"
        "More closely spaced peaks may be detected, but false cycles can increase."
    ),
    "detection_smoothing_window": (
        "Detection smoothing window\n\n"
        "What it is:\n"
        "A light moving-average smoothing applied before peak/trough detection only.\n\n"
        "If you increase it:\n"
        "Peak detection becomes more stable, but very fine oscillatory detail may be lost.\n\n"
        "If you decrease it:\n"
        "Detection becomes more sensitive to local variation and noise.\n\n"
        "Default:\n"
        "3 is usually a good balance."
    ),
    "rhe_window_size": (
        "rHE middle-line window\n\n"
        "What it is:\n"
        "Window size used to estimate the middle pitch line for rHE calculations.\n\n"
        "If you increase it:\n"
        "The middle line becomes smoother and slower to follow local pitch drift.\n\n"
        "If you decrease it:\n"
        "The middle line follows local pitch changes more closely."
    ),
    "bandpass_lowcut": (
        "Band-pass low cut (Hz)\n\n"
        "What it is:\n"
        "Lower cutoff of the vibrato band-pass filter used in the cycle-based analysis.\n\n"
        "If you increase it:\n"
        "You remove slower fluctuations and drift more aggressively.\n\n"
        "If you decrease it:\n"
        "More slow variation is retained.\n\n"
        "Typical use:\n"
        "3.0 Hz is a common default for vibrato-oriented filtering."
    ),
    "bandpass_highcut": (
        "Band-pass high cut (Hz)\n\n"
        "What it is:\n"
        "Upper cutoff of the vibrato band-pass filter used in the cycle-based analysis.\n\n"
        "If you increase it:\n"
        "Faster oscillations are retained.\n\n"
        "If you decrease it:\n"
        "The filter becomes more restrictive and may suppress rapid fluctuations."
    ),
    "bandpass_order": (
        "Band-pass order\n\n"
        "What it is:\n"
        "Filter steepness.\n\n"
        "If you increase it:\n"
        "The filter becomes sharper and more selective, but can become more sensitive to artifacts.\n\n"
        "If you decrease it:\n"
        "The filter is smoother and more forgiving, but less selective."
    ),
    "median_kernel_size": (
        "Median kernel after band-pass\n\n"
        "What it is:\n"
        "Optional median filter applied after band-pass filtering.\n\n"
        "Options:\n"
        "• 0: disabled\n"
        "• 3 or 5: increasing levels of spike reduction\n\n"
        "If you increase it:\n"
        "Small spikes are reduced, but sharp contour details may be softened."
    ),
    "outlier_threshold": (
        "Pitch outlier threshold (MAD)\n\n"
        "What it is:\n"
        "Controls how aggressively pitch outliers are removed before analysis.\n\n"
        "If you increase it:\n"
        "Filtering becomes more tolerant and keeps more values.\n\n"
        "If you decrease it:\n"
        "Filtering becomes more aggressive and removes more suspicious pitch points."
    ),
    "min_half_extent": (
        "Min half-extent (cents)\n\n"
        "What it is:\n"
        "Minimum half-extent required for a cycle to be kept.\n\n"
        "If you increase it:\n"
        "Small-amplitude oscillations are rejected more often.\n\n"
        "If you decrease it:\n"
        "More weak cycles are kept, including some that may be noise."
    ),
    "max_half_extent": (
        "Max half-extent (cents)\n\n"
        "What it is:\n"
        "Maximum half-extent allowed for a cycle to be considered plausible.\n\n"
        "If you increase it:\n"
        "Very large excursions remain accepted.\n\n"
        "If you decrease it:\n"
        "Extreme cycles are rejected more aggressively."
    ),
    "min_rate_hz": (
        "Min rate (Hz)\n\n"
        "What it is:\n"
        "Minimum vibrato rate allowed when filtering detected cycles.\n\n"
        "If you increase it:\n"
        "Slower oscillations are rejected.\n\n"
        "If you decrease it:\n"
        "More slow fluctuations are accepted."
    ),
    "max_rate_hz": (
        "Max rate (Hz)\n\n"
        "What it is:\n"
        "Maximum vibrato rate allowed when filtering detected cycles.\n\n"
        "If you increase it:\n"
        "Faster oscillations are accepted.\n\n"
        "If you decrease it:\n"
        "Fast oscillations are rejected more aggressively."
    ),

    # Dynamics options reuse the longer explanations from vibrato_dynamics.py
    "dynamics_reference_window_s": VIBRATO_DYNAMICS_OPTION_HELP["reference_window_s"],
    "dynamics_bandpass_low_hz": VIBRATO_DYNAMICS_OPTION_HELP["bandpass_low_hz"],
    "dynamics_bandpass_high_hz": VIBRATO_DYNAMICS_OPTION_HELP["bandpass_high_hz"],
    "dynamics_emergence_ratio": VIBRATO_DYNAMICS_OPTION_HELP["emergence_ratio"],
    "dynamics_stable_extent_tolerance_ratio": VIBRATO_DYNAMICS_OPTION_HELP["stable_extent_tolerance_ratio"],
    "dynamics_stable_rate_tolerance_ratio": VIBRATO_DYNAMICS_OPTION_HELP["stable_rate_tolerance_ratio"],
    "dynamics_min_stable_duration_s": VIBRATO_DYNAMICS_OPTION_HELP["min_stable_duration_s"],
    "dynamics_compute_amplitude_coupling": VIBRATO_DYNAMICS_OPTION_HELP["compute_amplitude_coupling"],

    "enable_research_profile": (
        "Research profile mode\n\n"
        "What it is:\n"
        "This enables the optional research-oriented profile module.\n\n"
        "What it adds:\n"
        "It computes HoE/rHE research descriptors, full-versus-steady comparisons, phase summaries, "
        "trend labels, profile labels, and QC flags.\n\n"
        "Important:\n"
        "HoE and rHE in this module are research/profile descriptors. They should not be read as "
        "the same measure as Dynamic Extent or the standard Final Analysis extent summary.\n\n"
        "If you enable it:\n"
        "More research outputs and figures are generated.\n\n"
        "If you disable it:\n"
        "The standard Final Analysis, Nonlinear Regularity, Dynamics, and Integrated Regularity outputs still run normally."
    ),
}

ANALYSIS_OPTION_HELP.update(ADVANCED_ANALYSIS_OPTION_HELP)

# -------------------------------------------------------------------------
# Extra help texts for optional advanced modules
# -------------------------------------------------------------------------
# This block guarantees that the new Analysis Options always have an "i" help
# text, even if vibrato_advanced_options.py is incomplete or edited later.

ANALYSIS_OPTION_HELP.update({
    "enable_modulation_shape": (
        "Modulation shape analysis\n\n"
        "What it is:\n"
        "This enables an optional analysis of the shape of the vibrato modulation.\n\n"
        "What it does:\n"
        "It analyzes whether the vibrato modulation is dominated by one frequency component, "
        "whether the modulation shape is close to a sine wave, and whether the cycle waveform "
        "is consistent across the selected vibrato event.\n\n"
        "Important:\n"
        "This is not the same thing as overall vibrato regularity. A vibrato can be regular and "
        "organized without being perfectly sinusoidal.\n\n"
        "If you enable it:\n"
        "The software generates modulation-shape CSV files and a modulation-shape figure.\n\n"
        "If you disable it:\n"
        "The standard analysis, dynamics, regularity, and integrated outputs still run normally."
    ),

    "modulation_shape_min_freq_hz": (
        "Modulation shape min frequency (Hz)\n\n"
        "What it is:\n"
        "Lower frequency limit used when analyzing the spectrum of the vibrato modulation.\n\n"
        "What it does:\n"
        "It prevents very slow pitch drift or non-vibrato motion from being interpreted as part "
        "of the modulation shape.\n\n"
        "If you increase it:\n"
        "Slower modulation components are ignored more aggressively.\n\n"
        "If you decrease it:\n"
        "More slow modulation energy is included, but pitch drift may contaminate the result.\n\n"
        "Default:\n"
        "2.0 Hz is a conservative lower boundary for vibrato-oriented modulation-shape analysis."
    ),

    "modulation_shape_max_freq_hz": (
        "Modulation shape max frequency (Hz)\n\n"
        "What it is:\n"
        "Upper frequency limit used when analyzing the spectrum of the vibrato modulation.\n\n"
        "What it does:\n"
        "It prevents fast noise, tracking artifacts, or non-vibrato fluctuations from dominating "
        "the shape analysis.\n\n"
        "If you increase it:\n"
        "Faster components are included, but noise sensitivity may increase.\n\n"
        "If you decrease it:\n"
        "The analysis becomes more restrictive and may ignore genuine fast vibrato behavior.\n\n"
        "Default:\n"
        "15.0 Hz is intentionally broad enough to include fast vibrato-like modulation."
    ),

    "modulation_shape_compute_rolling": (
        "Rolling modulation shape\n\n"
        "What it is:\n"
        "This enables a moving-window version of the modulation-shape analysis.\n\n"
        "What it does:\n"
        "It estimates how modulation purity, spectral entropy, and dominant-frequency behavior "
        "change across time.\n\n"
        "If you enable it:\n"
        "The software creates a rolling modulation-shape table and plot panel.\n\n"
        "If you disable it:\n"
        "Only the global modulation-shape summary is computed.\n\n"
        "Recommendation:\n"
        "Keep this enabled for research analysis, especially when studying time-varying vibrato behavior."
    ),

    "modulation_shape_rolling_window_s": (
        "Modulation shape rolling window (s)\n\n"
        "What it is:\n"
        "Length of the moving time window used for rolling modulation-shape analysis.\n\n"
        "If you increase it:\n"
        "The rolling curves become smoother and more stable, but local changes may be averaged out.\n\n"
        "If you decrease it:\n"
        "The rolling analysis becomes more sensitive to local changes, but may become unstable "
        "if the window contains too few vibrato cycles.\n\n"
        "Default:\n"
        "0.80 s usually contains enough vibrato cycles for a stable local estimate."
    ),

    "modulation_shape_rolling_step_s": (
        "Modulation shape rolling step (s)\n\n"
        "What it is:\n"
        "Time step between consecutive rolling modulation-shape windows.\n\n"
        "If you increase it:\n"
        "Fewer rolling measurements are produced and the output becomes lighter.\n\n"
        "If you decrease it:\n"
        "More detailed time tracking is produced, but processing and output size increase.\n\n"
        "Default:\n"
        "0.10 s gives a detailed but still manageable time-varying profile."
    ),

    "enable_source_filter_amfm": (
        "Experimental source-filter AM/FM\n\n"
        "What it is:\n"
        "This enables an experimental module that analyzes the relationship between frequency "
        "modulation, amplitude modulation, and harmonic-specific amplitude behavior.\n\n"
        "What it does:\n"
        "It estimates observed amplitude modulation, harmonic-specific amplitude modulation, "
        "common-mode amplitude modulation, and residual/unexplained AM behavior.\n\n"
        "Important:\n"
        "This does not prove that the singer intentionally produced amplitude vibrato. "
        "Observed AM may arise from source-filter interaction, microphone conditions, room acoustics, "
        "compression, vowel changes, or harmonic-resonance interaction.\n\n"
        "If you enable it:\n"
        "The software generates experimental source-filter AM/FM CSV files and a figure.\n\n"
        "If you disable it:\n"
        "All standard vibrato analyses continue normally."
    ),

    "source_filter_amfm_max_harmonic": (
        "SF-AM/FM max harmonic\n\n"
        "What it is:\n"
        "Maximum harmonic number to track during the experimental source-filter AM/FM analysis.\n\n"
        "If you increase it:\n"
        "More harmonics are analyzed, which may improve source-filter interpretation, but may also "
        "include weak or noisy high-frequency harmonics.\n\n"
        "If you decrease it:\n"
        "The analysis focuses on stronger lower harmonics, but may lose useful spectral information.\n\n"
        "Default:\n"
        "12 is a reasonable starting point for sustained sung vowels."
    ),

    "source_filter_amfm_max_frequency_hz": (
        "SF-AM/FM max frequency (Hz)\n\n"
        "What it is:\n"
        "Upper frequency limit for harmonic tracking in the experimental source-filter AM/FM module.\n\n"
        "If you increase it:\n"
        "More high-frequency harmonic information may be included.\n\n"
        "If you decrease it:\n"
        "The analysis becomes more focused on lower spectral regions and may become more robust.\n\n"
        "Default:\n"
        "5000 Hz is broad enough for many singing-voice harmonic analyses."
    ),

    "source_filter_amfm_window_ms": (
        "SF-AM/FM window (ms)\n\n"
        "What it is:\n"
        "Analysis window length used to estimate harmonic amplitudes over time.\n\n"
        "If you increase it:\n"
        "Harmonic amplitude estimates become smoother and more stable, but temporal detail decreases.\n\n"
        "If you decrease it:\n"
        "Temporal resolution improves, but harmonic amplitude estimates may become noisier.\n\n"
        "Default:\n"
        "46 ms is a practical compromise for sung voice."
    ),

    "source_filter_amfm_step_ms": (
        "SF-AM/FM step (ms)\n\n"
        "What it is:\n"
        "Time step between consecutive harmonic-amplitude analysis frames.\n\n"
        "If you increase it:\n"
        "The output becomes smaller and faster to compute, but less detailed in time.\n\n"
        "If you decrease it:\n"
        "The output becomes more detailed, but processing time and file size increase.\n\n"
        "Default:\n"
        "5 ms gives fine temporal tracking for vibrato-related AM/FM behavior."
    ),

    "source_filter_amfm_bandpass_low_hz": (
        "SF-AM/FM band-pass low cut (Hz)\n\n"
        "What it is:\n"
        "Lower cutoff used to isolate amplitude modulation in the vibrato-related frequency range.\n\n"
        "If you increase it:\n"
        "Slow amplitude drift is rejected more strongly.\n\n"
        "If you decrease it:\n"
        "More slow amplitude variation is retained, but loudness drift may contaminate the result.\n\n"
        "Default:\n"
        "2.0 Hz is a conservative lower bound."
    ),

    "source_filter_amfm_bandpass_high_hz": (
        "SF-AM/FM band-pass high cut (Hz)\n\n"
        "What it is:\n"
        "Upper cutoff used to isolate amplitude modulation in the vibrato-related frequency range.\n\n"
        "If you increase it:\n"
        "Faster AM fluctuations are retained, but noise sensitivity may increase.\n\n"
        "If you decrease it:\n"
        "The analysis becomes more restrictive and may ignore fast AM behavior.\n\n"
        "Default:\n"
        "15.0 Hz is intentionally broad for experimental AM/FM analysis."
    ),

    "source_filter_amfm_min_valid_harmonics": (
        "SF-AM/FM min valid harmonics\n\n"
        "What it is:\n"
        "Minimum number of valid harmonics required for the experimental source-filter AM/FM "
        "interpretation to be considered usable.\n\n"
        "If you increase it:\n"
        "The module becomes more conservative and requires stronger harmonic evidence.\n\n"
        "If you decrease it:\n"
        "The module may return results for weaker or noisier material, but reliability may drop.\n\n"
        "Default:\n"
        "3 valid harmonics is a minimal practical requirement."
    ),

    "source_filter_amfm_export_harmonic_table": (
        "Export SF-AM/FM harmonic table\n\n"
        "What it is:\n"
        "This controls whether the detailed harmonic-level table is exported.\n\n"
        "If you enable it:\n"
        "The software saves a harmonic-specific CSV table. This is useful for research, debugging, "
        "and source-filter interpretation.\n\n"
        "If you disable it:\n"
        "Only the summary and time-series source-filter AM/FM files are saved.\n\n"
        "Recommendation:\n"
        "Keep this enabled during development and validation."
    ),
})

class AnalysisOptionsDialog(QDialog):
    def __init__(self, parent, initial_options):
        super().__init__(parent)
        self.setWindowTitle("Analysis Options")
        self.resize(700, 760)
        self.setStyleSheet(parent.styleSheet())
        self.result = None
        self.initial_options = dict(initial_options)
        self.widgets = {}

        outer = QVBoxLayout(self)
        title = QLabel("Analysis Options")
        title.setObjectName("PanelTitle")
        outer.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)

        body = QWidget()
        scroll.setWidget(body)
        form = QFormLayout(body)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(10)

        def option_label_widget(key, label_text):
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)

            label = QLabel(label_text)
            label.setStyleSheet(f"color: {UI_TEXT}; font-weight: 600;")
            row_layout.addWidget(label)

            row_layout.addStretch(1)

            info_btn = QPushButton("i")
            info_btn.setFixedSize(22, 22)
            info_btn.setCursor(Qt.PointingHandCursor)
            info_btn.setToolTip("Show information about this option")
            info_btn.setStyleSheet(
                f"""
                QPushButton {{
                    background: {UI_ACCENT};
                    color: #06111f;
                    border: 1px solid #7dd3fc;
                    border-radius: 11px;
                    font-weight: 800;
                    font-size: 10pt;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background: #7dd3fc;
                    border: 1px solid #ffffff;
                }}
                QPushButton:pressed {{
                    background: #0284c7;
                    color: white;
                }}
                """
            )

            def show_help():
                help_text = ANALYSIS_OPTION_HELP.get(
                    key,
                    "No help text is available for this option."
                )
                QMessageBox.information(self, label_text, help_text)

            info_btn.clicked.connect(show_help)
            row_layout.addWidget(info_btn)

            return row

        def add_entry(key, label):
            w = QLineEdit(str(initial_options.get(key, "")))
            self.widgets[key] = w
            form.addRow(option_label_widget(key, label), w)

        def add_combo(key, label, values):
            w = QComboBox()
            w.addItems([str(v) for v in values])
            raw_current = initial_options.get(key, values[0])
            # Yes/no options are stored as booleans; str(True) is "True",
            # which matched no item and silently reset the combo to "no".
            if isinstance(raw_current, (bool, np.bool_)):
                raw_current = "yes" if raw_current else "no"
            current = str(raw_current)
            idx = w.findText(current)
            if idx >= 0:
                w.setCurrentIndex(idx)
            self.widgets[key] = w
            form.addRow(option_label_widget(key, label), w)

        add_combo("smoothing_window", "Smoothing window (cycles)", ["3", "5", "7", "9", "11"])
        add_combo("resample_method", "Resampling method", ["linear", "pchip", "cubic"])
        add_combo("extent_mode", "Extent mode", ["hoe", "rhe"])
        add_combo("extent_source", "Extent source", ["raw", "filtered"])
        add_entry("peak_prominence", "Peak prominence")
        add_entry("peak_distance", "Peak distance (samples)")
        add_combo("detection_smoothing_window", "Detection smoothing window", ["1", "3", "5", "7"])
        add_combo("rhe_window_size", "rHE middle-line window", ["3", "5", "7", "9"])
        add_entry("bandpass_lowcut", "Band-pass low cut (Hz)")
        add_entry("bandpass_highcut", "Band-pass high cut (Hz)")
        add_combo("bandpass_order", "Band-pass order", ["2", "3", "4", "5", "6"])
        add_combo("median_kernel_size", "Median kernel after band-pass", ["0", "3", "5"])
        add_entry("outlier_threshold", "Pitch outlier threshold (MAD)")
        add_entry("min_half_extent", "Min half-extent (cents)")
        add_entry("max_half_extent", "Max half-extent (cents)")
        add_entry("min_rate_hz", "Min rate (Hz)")
        add_entry("max_rate_hz", "Max rate (Hz)")
        add_entry("dynamics_reference_window_s", "Dynamics reference window (s)")
        add_entry("dynamics_bandpass_low_hz", "Dynamics band-pass low cut (Hz)")
        add_entry("dynamics_bandpass_high_hz", "Dynamics band-pass high cut (Hz)")
        add_entry("dynamics_emergence_ratio", "Emergence ratio")
        add_entry("dynamics_stable_extent_tolerance_ratio", "Stable extent tolerance ratio")
        add_entry("dynamics_stable_rate_tolerance_ratio", "Stable rate tolerance ratio")
        add_entry("dynamics_min_stable_duration_s", "Minimum stable duration (s)")
        add_combo(
            "dynamics_compute_amplitude_coupling",
            "Observed RMS-envelope FM/AM coupling",
            ["yes", "no"],
        )
        add_combo("enable_research_profile", "Research profile mode", ["no", "yes"])
        add_combo("enable_modulation_shape", "Modulation shape analysis", ["no", "yes"])
        add_entry("modulation_shape_min_freq_hz", "Modulation shape min frequency (Hz)")
        add_entry("modulation_shape_max_freq_hz", "Modulation shape max frequency (Hz)")
        add_combo("modulation_shape_compute_rolling", "Rolling modulation shape", ["yes", "no"])
        add_entry("modulation_shape_rolling_window_s", "Modulation shape rolling window (s)")
        add_entry("modulation_shape_rolling_step_s", "Modulation shape rolling step (s)")
        add_combo("enable_source_filter_amfm", "Experimental source-filter AM/FM", ["no", "yes"])
        add_entry("source_filter_amfm_max_harmonic", "SF-AM/FM max harmonic")
        add_entry("source_filter_amfm_max_frequency_hz", "SF-AM/FM max frequency (Hz)")
        add_entry("source_filter_amfm_window_ms", "SF-AM/FM window (ms)")
        add_entry("source_filter_amfm_step_ms", "SF-AM/FM step (ms)")
        add_entry("source_filter_amfm_bandpass_low_hz", "SF-AM/FM band-pass low cut (Hz)")
        add_entry("source_filter_amfm_bandpass_high_hz", "SF-AM/FM band-pass high cut (Hz)")
        add_entry("source_filter_amfm_min_valid_harmonics", "SF-AM/FM min valid harmonics")
        add_combo("source_filter_amfm_export_harmonic_table", "Export SF-AM/FM harmonic table", ["yes", "no"])

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.on_ok)
        buttons.rejected.connect(self.on_cancel)
        outer.addWidget(buttons)

    def on_ok(self):
        try:
            get_text = lambda key: self.widgets[key].currentText() if isinstance(self.widgets[key], QComboBox) else self.widgets[key].text()
            result = {
                "smoothing_window": int(float(get_text("smoothing_window"))),
                "resample_method": str(get_text("resample_method")).strip().lower(),
                "extent_mode": str(get_text("extent_mode")).strip().lower(),
                "extent_source": str(get_text("extent_source")).strip().lower(),
                "peak_prominence": float(get_text("peak_prominence")),
                "peak_distance": int(float(get_text("peak_distance"))),
                "detection_smoothing_window": int(float(get_text("detection_smoothing_window"))),
                "rhe_window_size": int(float(get_text("rhe_window_size"))),
                "bandpass_lowcut": float(get_text("bandpass_lowcut")),
                "bandpass_highcut": float(get_text("bandpass_highcut")),
                "bandpass_order": int(float(get_text("bandpass_order"))),
                "median_kernel_size": int(float(get_text("median_kernel_size"))),
                "outlier_threshold": float(get_text("outlier_threshold")),
                "min_half_extent": float(get_text("min_half_extent")),
                "max_half_extent": float(get_text("max_half_extent")),
                "min_rate_hz": float(get_text("min_rate_hz")),
                "max_rate_hz": float(get_text("max_rate_hz")),
                "dynamics_reference_window_s": float(get_text("dynamics_reference_window_s")),
                "dynamics_bandpass_low_hz": float(get_text("dynamics_bandpass_low_hz")),
                "dynamics_bandpass_high_hz": float(get_text("dynamics_bandpass_high_hz")),
                "dynamics_emergence_ratio": float(get_text("dynamics_emergence_ratio")),
                "dynamics_stable_extent_tolerance_ratio": float(get_text("dynamics_stable_extent_tolerance_ratio")),
                "dynamics_stable_rate_tolerance_ratio": float(get_text("dynamics_stable_rate_tolerance_ratio")),
                "dynamics_min_stable_duration_s": float(get_text("dynamics_min_stable_duration_s")),
                "dynamics_compute_amplitude_coupling": str(get_text("dynamics_compute_amplitude_coupling")).strip().lower() == "yes",
                "enable_research_profile": str(get_text("enable_research_profile")).strip().lower() == "yes",
                "enable_modulation_shape": str(get_text("enable_modulation_shape")).strip().lower() == "yes",
                "modulation_shape_min_freq_hz": float(get_text("modulation_shape_min_freq_hz")),
                "modulation_shape_max_freq_hz": float(get_text("modulation_shape_max_freq_hz")),
                "modulation_shape_compute_rolling": str(
                    get_text("modulation_shape_compute_rolling")).strip().lower() == "yes",
                "modulation_shape_rolling_window_s": float(get_text("modulation_shape_rolling_window_s")),
                "modulation_shape_rolling_step_s": float(get_text("modulation_shape_rolling_step_s")),
                "enable_source_filter_amfm": str(get_text("enable_source_filter_amfm")).strip().lower() == "yes",
                "source_filter_amfm_max_harmonic": int(float(get_text("source_filter_amfm_max_harmonic"))),
                "source_filter_amfm_max_frequency_hz": float(get_text("source_filter_amfm_max_frequency_hz")),
                "source_filter_amfm_window_ms": float(get_text("source_filter_amfm_window_ms")),
                "source_filter_amfm_step_ms": float(get_text("source_filter_amfm_step_ms")),
                "source_filter_amfm_bandpass_low_hz": float(get_text("source_filter_amfm_bandpass_low_hz")),
                "source_filter_amfm_bandpass_high_hz": float(get_text("source_filter_amfm_bandpass_high_hz")),
                "source_filter_amfm_min_valid_harmonics": int(
                    float(get_text("source_filter_amfm_min_valid_harmonics"))),
                "source_filter_amfm_export_harmonic_table": str(
                    get_text("source_filter_amfm_export_harmonic_table")).strip().lower() == "yes",
            }
            self.result = result
            self.accept()
        except Exception as exc:
            messagebox.showerror("Invalid Options", str(exc), parent=self)

    def on_cancel(self):
        self.result = None
        self.reject()


class BatchOutputModeDialog(QDialog):
    def __init__(
        self,
        parent,
        initial_mode="csv_and_figures",
        modes=None,
        window_title="Output Options",
        title_text="Choose what the process should save:",
    ):
        super().__init__(parent)
        self.setWindowTitle(window_title)
        self.setStyleSheet(parent.styleSheet())
        self.result = None

        if modes is None:
            modes = ["csv_only", "csv_and_figures", "figures_only"]

        self.modes = list(modes)

        layout = QVBoxLayout(self)

        title = QLabel(title_text)
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        self.combo = QComboBox()
        self.combo.addItems(self.modes)

        idx = self.combo.findText(initial_mode)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)

        layout.addWidget(self.combo)

        hint_lines = []

        if "csv_only" in self.modes:
            hint_lines.append("csv_only = save tables only")

        if "csv_and_figures" in self.modes:
            hint_lines.append("csv_and_figures = save tables and plots")

        if "figures_only" in self.modes:
            hint_lines.append("figures_only = save plots only")

        hint = QLabel("\n".join(hint_lines))
        hint.setObjectName("MutedLabel")
        layout.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.on_ok)
        buttons.rejected.connect(self.on_cancel)
        layout.addWidget(buttons)

    def on_ok(self):
        self.result = self.combo.currentText().strip()
        self.accept()

    def on_cancel(self):
        self.result = None
        self.reject()


class VibratoGUI(QMainWindow):
    def __init__(self, root=None, app_mode="research"):
        # Safety net: if this class is instantiated from an old launcher
        # that forgot to create QApplication first, create it here.
        # This avoids the classic Qt error:
        # "QWidget: Must construct a QApplication before a QWidget".
        self._qt_app = QApplication.instance() or QApplication(sys.argv)
        super().__init__()
        self.root = self
        self._apply_window_icon()
        self.app_mode = str(app_mode or "research").strip().lower()
        if self.app_mode not in {"research", "user"}:
            self.app_mode = "research"

        self.user_mode = self.app_mode == "user"
        self.research_mode = self.app_mode == "research"
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._refresh_canvas_only)
        self._apply_theme()
        mode_label = "User Mode" if self.user_mode else "Research Mode"
        self.title(f"Vibrato Scope - version {APP_VERSION} - {mode_label}")

        self.ui_scale = self._compute_ui_scale()
        self.compact_ui = self.ui_scale < 0.92

        self._apply_adaptive_window_size()

        self.audio_data = None
        self.recording_stopped = False
        self.sr = None
        self.times = None
        self.pitch_hz = None
        self.pitch_hz_for_display = None
        self.cents_centered = None
        self.t_uniform = None
        self.cents_uniform = None
        self.selected_regions = []
        self.file_path = ""
        self.df_detailed = None
        self.df_avg = None
        self.df_region = None
        self.df_detailed_nofilter = None
        self.df_smoothed = None
        self.df_smoothed_nofilter = None
        self.df_regularity = None
        self.df_dynamics = None
        self.df_dynamics_phases = None
        self.df_dynamics_series = None

        self.df_integrated = None
        self.df_integrated_series = None
        self.df_integrated_rolling = None

        self.df_profile = None
        self.df_profile_series = None
        self.df_profile_phases = None
        self.df_profile_models = None
        self.df_modulation_shape = None
        self.df_modulation_shape_spectrum = None
        self.df_modulation_shape_rolling = None
        self.df_modulation_shape_waveforms = None
        self.df_source_filter_amfm = None
        self.df_source_filter_amfm_series = None
        self.df_source_filter_amfm_harmonics = None
        self.summary_data = {}
        self.last_fig = None
        self.generated_figures = []
        self.last_output_dir = None
        self.batch_quick_list = []
        self.batch_generated_files = []
        self.alternative_used = False
        self.harmonic_used = None
        self.harmonic_frequency = None
        self.last_praat_adaptive_used = False
        self.last_praat_pitch_floor_hz = np.nan
        self.last_praat_preliminary_median_f0_hz = np.nan
        self.analysis_options = self.get_default_analysis_options()
        self._apply_app_mode_analysis_preset()

        self.spectrogram_type = Var("standard")
        self.pitch_method = Var("praat")
        self.actual_pitch_method = Var("praat")
        self.sampen_target = Var("rate")
        self.sampen_distance = Var("chebyshev")
        self.sampen_m = Var("2")
        self.sampen_r = Var("0.2")
        self.input_device_var = Var("")
        self.output_device_var = Var("")
        self.fmin = Var("50.114")
        self.fmax = Var("1500")
        self.pitch_method.trace_add("write", self.on_pitch_method_change)

        central = QWidget()
        self.setCentralWidget(central)
        self.main_layout = QVBoxLayout(central)
        self.main_layout.setContentsMargins(18, 16, 18, 16)
        self.main_layout.setSpacing(18)


        header = QFrame()
        header.setObjectName("HeaderFrame")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 14, 18, 14)
        header_layout.setSpacing(18)
        self.main_layout.addWidget(header, 0)

        logo_box = QFrame()
        logo_box.setObjectName("LogoBox")
        logo_box.setFixedWidth(195)
        logo_layout = QVBoxLayout(logo_box)
        logo_layout.setContentsMargins(12, 12, 12, 12)
        logo_layout.setSpacing(8)
        logo_label = QLabel()
        logo_label.setAlignment(Qt.AlignCenter)
        logo_file = self._resource_path("logo.png")
        if os.path.exists(logo_file):
            pix = QPixmap(logo_file)
            if not pix.isNull():
                logo_label.setPixmap(pix.scaled(120, 120, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                logo_label.setText("VibratoScope")
        else:
            logo_label.setText("VibratoScope")
        title = QLabel("VibratoScope")
        title.setObjectName("AppTitle")
        title.setAlignment(Qt.AlignCenter)

        self.mode_badge_label = QLabel("Research Mode")
        self.mode_badge_label.setObjectName("MutedChip")
        self.mode_badge_label.setAlignment(Qt.AlignCenter)

        logo_layout.addWidget(logo_label)
        logo_layout.addWidget(title)
        logo_layout.addWidget(self.mode_badge_label)
        header_layout.addWidget(logo_box, 0)

        controls_wrap = QWidget()
        controls_layout = QVBoxLayout(controls_wrap)
        controls_layout.setContentsMargins(0, 4, 0, 0)
        controls_layout.setSpacing(14)
        header_layout.addWidget(controls_wrap, 1)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        controls_layout.addLayout(row1)

        # Center the whole first control row, matching the F0 tracking row.
        row1.addStretch(1)

        self.btn_select = QtButtonAdapter(self._make_button("Select WAV File", self.load_file, kind="primary"))
        row1.addWidget(self.btn_select.widget)
        self.btn_play = QtButtonAdapter(self._make_button("Play Audio", self.play_audio, kind="success"))
        self.btn_play.config(state=tk.DISABLED)
        row1.addWidget(self.btn_play.widget)
        self.btn_stop = QtButtonAdapter(self._make_button("Stop", self.stop_audio, kind="danger"))
        self.btn_stop.config(state=tk.DISABLED)
        row1.addWidget(self.btn_stop.widget)
        self.fmin_label = self._mini_label("Fmin:")
        row1.addWidget(self.fmin_label)

        self.fmin_edit = self._make_lineedit(self.fmin, width=78)
        row1.addWidget(self.fmin_edit)

        self.fmax_label = self._mini_label("Fmax:")
        row1.addWidget(self.fmax_label)

        self.fmax_edit = self._make_lineedit(self.fmax, width=78)
        row1.addWidget(self.fmax_edit)
        self.btn_batch = QtButtonAdapter(self._make_button("Batch Process", self.batch_process, kind="violet"))
        row1.addWidget(self.btn_batch.widget)
        self.spec_type_label = self._mini_label("Spec Type:")
        row1.addWidget(self.spec_type_label)

        self.spec_combo_widget = self._make_combo(
            ["standard", "mel", "cqt", "praat_narrow"],
            self.spectrogram_type,
            width=132,
        )
        row1.addWidget(self.spec_combo_widget)
        self.btn_update_spec = QtButtonAdapter(self._make_button("Update", self.update_spectrogram, kind="neutral"))
        self.btn_update_spec.config(state=tk.DISABLED)
        row1.addWidget(self.btn_update_spec.widget)
        self.btn_about = QtButtonAdapter(
            self._make_button("About / Credits", self.show_about_credits, kind="neutral")
        )
        row1.addWidget(self.btn_about.widget)

        self.btn_switch_mode = QtButtonAdapter(
            self._make_button("Switch Mode", self.toggle_app_mode, kind="neutral")
        )
        row1.addWidget(self.btn_switch_mode.widget)

        self.btn_donate = QtButtonAdapter(
            self._make_button("Donate", self.on_donate, kind="warning")
        )
        row1.addWidget(self.btn_donate.widget)

        row1.addStretch(1)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        controls_layout.addLayout(row2)
        row2.addStretch(1)
        self.f0_tracking_label = self._mini_label("F0 Tracking Method:")
        row2.addWidget(self.f0_tracking_label)

        self.pitch_group = QButtonGroup(self)
        for method in ["praat", "yin", "hps", "reaper", "sfeeds"]:
            rb = QRadioButton(method.upper())
            rb.setChecked(method == self.pitch_method.get())
            rb.toggled.connect(lambda checked, m=method: self.pitch_method.set(m) if checked else None)
            self.pitch_group.addButton(rb)
            row2.addWidget(rb)
        row2.addStretch(1)

        self.user_mode_banner = QFrame()
        self.user_mode_banner.setObjectName("Card")
        self.user_mode_banner.setStyleSheet(
            """
            QFrame#Card {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                            stop:0 #0b2440, stop:1 #123b5f);
                border: 1px solid #38bdf8;
                border-radius: 14px;
            }
            QLabel#UserBannerTitle {
                color: #ffffff;
                font-size: 15px;
                font-weight: 700;
            }
            QLabel#UserBannerText {
                color: #cfe8ff;
                font-size: 11px;
            }
            """
        )

        user_banner_layout = QVBoxLayout(self.user_mode_banner)
        user_banner_layout.setContentsMargins(14, 10, 14, 10)
        user_banner_layout.setSpacing(4)

        self.user_mode_banner_title = QLabel("User Mode: simplified vibrato analysis")
        self.user_mode_banner_title.setObjectName("UserBannerTitle")
        user_banner_layout.addWidget(self.user_mode_banner_title)

        self.user_mode_banner_text = QLabel(
            "Use this mode for practical analysis. Load or record audio, select the sustained note region, "
            "and run the analysis. VibratoScope will report rate, half-extent, accepted cycles, and Core FM regularity."
        )
        self.user_mode_banner_text.setObjectName("UserBannerText")
        self.user_mode_banner_text.setWordWrap(True)
        user_banner_layout.addWidget(self.user_mode_banner_text)

        controls_layout.addWidget(self.user_mode_banner)
        self.user_mode_banner.hide()

        self.spectrogram_card = QFrame()
        self.spectrogram_card.setObjectName("Card")
        self.spectrogram_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.spectrogram_card.setMinimumHeight(self._scaled(560, minimum=420))
        spec_layout = QVBoxLayout(self.spectrogram_card)
        spec_layout.setContentsMargins(14, 12, 14, 18)
        spec_layout.setSpacing(8)
        self.main_layout.addWidget(self.spectrogram_card, 1)
        self.spec_title_label = QLabel("Standard Spectrogram & F0")
        self.spec_title_label.setObjectName("PanelTitle")
        spec_layout.addWidget(self.spec_title_label)

        fig_w = 14.6
        fig_h = 5.6 if self.compact_ui else 6.6
        self.fig = Figure(figsize=(fig_w, fig_h), facecolor=UI_PANEL)
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.075, right=0.925, top=0.93, bottom=0.20)
        self._apply_matplotlib_dark_theme()
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(self._scaled(430, minimum=320))
        self.canvas.setStyleSheet("background: #0b1525; border: 0; margin: 0; padding: 0;")
        spec_layout.addWidget(self.canvas, 1)

        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setMovable(False)
        self.toolbar.setIconSize(QSize(20, 20))
        self.toolbar.setStyleSheet(
            "QToolBar { "
            "background: #081425; "
            "border: 0; "
            "spacing: 4px; "
            "padding: 2px 0; "
            "} "
            "QToolButton { "
            "color: #ffffff; "
            "background: transparent; "
            "border: 1px solid transparent; "
            "border-radius: 6px; "
            "padding: 4px 7px; "
            "font-weight: 800; "
            "} "
            "QToolButton:hover { "
            "background: #10233f; "
            "border: 1px solid #7dd3fc; "
            "} "
            "QToolButton:checked { "
            "background: #1d4ed8; "
            "border: 1px solid #93c5fd; "
            "} "
            "QLabel { "
            "color: #ffffff; "
            "}"
        )

        self._add_toolbar_zoom_buttons()
        self._make_toolbar_icons_white()

        spec_layout.addWidget(self.toolbar)
        self.ax.set_title("Load Audio File - Spectrogram will appear here")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Frequency (Hz)")

        device_row = QFrame()
        device_row.setObjectName("InfoRow")
        device_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        device_row.setMinimumHeight(self._scaled(76, minimum=62))
        device_row.setMaximumHeight(self._scaled(96, minimum=72))
        device_layout = QHBoxLayout(device_row)
        device_layout.setContentsMargins(12, 12, 12, 8)
        device_layout.setSpacing(14)
        self.main_layout.addWidget(device_row, 0)

        io_group = QGridLayout()
        io_group.setHorizontalSpacing(8)
        io_group.setVerticalSpacing(8)
        io_group.addWidget(self._mini_label("Sound Input:"), 0, 0)
        self.input_combo = QtComboAdapter(self._make_combo([], self.input_device_var, width=300), self.input_device_var)
        io_group.addWidget(self.input_combo.widget, 0, 1)
        io_group.addWidget(self._mini_label("Sound Output:"), 0, 2)
        self.output_combo = QtComboAdapter(self._make_combo([], self.output_device_var, width=300), self.output_device_var)
        io_group.addWidget(self.output_combo.widget, 0, 3)
        device_layout.addLayout(io_group, 5)

        self.monitor_card = QFrame()
        self.monitor_card.setObjectName("MiniPanel")
        monitor_layout = QGridLayout(self.monitor_card)
        monitor_layout.setContentsMargins(12, 8, 12, 8)
        monitor_layout.setHorizontalSpacing(8)
        monitor_layout.setVerticalSpacing(6)
        monitor_layout.addWidget(self._mini_label("Signal Level"), 0, 0)
        self.input_level_bar = QProgressBar()
        self.input_level_bar.setRange(0, 100)
        self.input_level_bar.setTextVisible(False)
        self.input_level_bar.setFixedWidth(140)
        monitor_layout.addWidget(self.input_level_bar, 0, 1)
        monitor_layout.addWidget(self._mini_label("Playback Peak"), 1, 0)
        self.output_level_bar = QProgressBar()
        self.output_level_bar.setRange(0, 100)
        self.output_level_bar.setTextVisible(False)
        self.output_level_bar.setFixedWidth(140)
        monitor_layout.addWidget(self.output_level_bar, 1, 1)
        device_layout.addWidget(self.monitor_card, 0)

        self.sampen_compact_card = QFrame()
        self.sampen_compact_card.setObjectName("MiniPanel")
        sampen_compact_layout = QGridLayout(self.sampen_compact_card)
        sampen_compact_layout.setContentsMargins(12, 8, 12, 8)
        sampen_compact_layout.setHorizontalSpacing(8)
        sampen_compact_layout.setVerticalSpacing(6)
        sampen_compact_layout.addWidget(self._mini_label("SampEn Distance:"), 0, 0)
        self.sampen_distance_combo = self._make_combo(["chebyshev", "euclidean", "manhattan"], self.sampen_distance, width=118)
        sampen_compact_layout.addWidget(self.sampen_distance_combo, 0, 1)
        sampen_compact_layout.addWidget(self._mini_label("SampEn Target:"), 1, 0)
        self.sampen_target_combo = self._make_combo(["rate", "cycle_time", "extent"], self.sampen_target, width=118)
        sampen_compact_layout.addWidget(self.sampen_target_combo, 1, 1)
        sampen_compact_layout.addWidget(self._mini_label("m"), 0, 2)
        self.sampen_m_edit = self._make_lineedit(self.sampen_m, width=38)
        self.sampen_m_edit.setAlignment(Qt.AlignCenter)
        self.sampen_m_edit.setFixedHeight(24)
        self.sampen_m_edit.setStyleSheet(
            f"""
            QLineEdit {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 8px;
                padding: 1px 4px;
                font-weight: 600;
            }}
            """
        )
        sampen_compact_layout.addWidget(self.sampen_m_edit, 0, 3)

        sampen_compact_layout.addWidget(self._mini_label("r"), 1, 2)
        self.sampen_r_edit = self._make_lineedit(self.sampen_r, width=38)
        self.sampen_r_edit.setAlignment(Qt.AlignCenter)
        self.sampen_r_edit.setFixedHeight(24)
        self.sampen_r_edit.setStyleSheet(
            f"""
            QLineEdit {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 8px;
                padding: 1px 4px;
                font-weight: 600;
            }}
            """
        )
        sampen_compact_layout.addWidget(self.sampen_r_edit, 1, 3)
        device_layout.addWidget(self.sampen_compact_card, 0)

        bottom_wrap = QWidget()
        bottom_wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        bottom_wrap.setMaximumHeight(self._scaled(215, minimum=180))
        bottom_layout = QHBoxLayout(bottom_wrap)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(10)
        self.main_layout.addWidget(bottom_wrap, 0)

        actions_card = QFrame()
        actions_card.setObjectName("Card")
        actions_card.setMinimumHeight(self._scaled(146, minimum=120))
        actions_card.setMaximumHeight(self._scaled(176, minimum=140))
        actions_layout = QVBoxLayout(actions_card)
        actions_layout.setContentsMargins(16, 16, 16, 14)
        actions_layout.setSpacing(14)
        bottom_layout.addWidget(actions_card, 3)

        action_cards = QHBoxLayout()
        action_cards.setSpacing(12)
        actions_layout.addLayout(action_cards)
        self.btn_record = QtButtonAdapter(self._make_card_button("Record Audio", "Live recording preview", self.open_audio_recorder, kind="magenta"))
        action_cards.addWidget(self.btn_record.widget)
        self.btn_analyze = QtButtonAdapter(self._make_card_button("Run Analysis", "Use current ROI selection", self.run_analysis, kind="cyan"))
        self.btn_analyze.config(state=tk.DISABLED)
        action_cards.addWidget(self.btn_analyze.widget)
        self.btn_options = QtButtonAdapter(self._make_card_button("Analysis Options", "Filtering and dynamics setup", self.open_analysis_options_dialog, kind="violet"))
        action_cards.addWidget(self.btn_options.widget)

        actions_layout.addStretch(1)
        footer_actions = QHBoxLayout()
        footer_actions.setSpacing(10)
        self.btn_save = QtButtonAdapter(self._make_button("Save Results", self.save_results, kind="neutral"))
        self.btn_save.config(state=tk.DISABLED)
        footer_actions.addWidget(self.btn_save.widget)
        self.btn_exit = QtButtonAdapter(self._make_button("Exit", self.on_closing, kind="danger"))
        footer_actions.addWidget(self.btn_exit.widget)
        self.footer_status = QLabel("Ready")
        self.footer_status.setObjectName("MutedChip")
        footer_actions.addWidget(self.footer_status, 1)
        actions_layout.addLayout(footer_actions)

        regions_card = QFrame()
        regions_card.setObjectName("Card")
        regions_card.setMinimumHeight(self._scaled(146, minimum=120))
        regions_card.setMaximumHeight(self._scaled(176, minimum=140))
        regions_layout = QVBoxLayout(regions_card)
        regions_layout.setContentsMargins(16, 16, 16, 14)
        regions_layout.setSpacing(10)
        bottom_layout.addWidget(regions_card, 2)
        self.regions_title_label = QLabel("Regions")
        self.regions_title_label.setObjectName("PanelTitle")
        regions_layout.addWidget(self.regions_title_label)
        self.lb_widget = QListWidget()
        self.lb_widget.setObjectName("RegionList")

        # Simple scroll for ROI lists longer than the visible area.
        # Does not change ROI storage, deletion, selection, or analysis.
        self.lb_widget.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.lb_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.lb_widget.setAutoScroll(True)

        regions_layout.addWidget(self.lb_widget, 1)
        self.lb = QtListBoxAdapter(self.lb_widget)

        region_buttons_row = QHBoxLayout()
        region_buttons_row.setContentsMargins(0, 0, 0, 0)
        region_buttons_row.setSpacing(8)

        self.btn_delete_region = QtButtonAdapter(
            self._make_button("Delete Selected ROI", self.delete_selected_region, kind="danger")
        )
        region_buttons_row.addWidget(self.btn_delete_region.widget)

        self.btn_clear = QtButtonAdapter(
            self._make_button("Clear Regions", self.clear_regions, kind="neutral")
        )
        region_buttons_row.addWidget(self.btn_clear.widget)

        regions_layout.addLayout(region_buttons_row)

        self.sampen_card = QFrame()
        self.sampen_card.setObjectName("Card")
        self.sampen_card.setMinimumHeight(self._scaled(146, minimum=120))
        self.sampen_card.setMaximumHeight(self._scaled(176, minimum=140))
        sampen_layout = QVBoxLayout(self.sampen_card)
        sampen_layout.setContentsMargins(16, 16, 16, 14)
        sampen_layout.setSpacing(8)
        bottom_layout.addWidget(self.sampen_card, 2)
        sampen_title = QLabel("Sample Entropy (SampEn)")
        sampen_title.setObjectName("PanelTitle")
        sampen_layout.addWidget(sampen_title)
        sampen_meta = QLabel("m = 2   |   r = 0.2   |   Distance = chebyshev")
        sampen_meta.setObjectName("MutedLabel")
        self.sampen_meta_label = sampen_meta
        sampen_layout.addWidget(sampen_meta)
        sampen_layout.addStretch(1)
        self.sampen_value_label = QLabel("SampEn: Run Analysis")
        self.sampen_value_label.setObjectName("MetricValue")
        sampen_layout.addWidget(self.sampen_value_label)

        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 0, 0, 0)
        footer_row.setSpacing(8)
        self.info_footer = QLabel("No file loaded")
        self.info_footer.setObjectName("FooterInfo")
        footer_row.addWidget(self.info_footer, 1)
        self.status_footer = QLabel("Ready")
        self.status_footer.setObjectName("FooterInfo")
        self.status_footer.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        footer_row.addWidget(self.status_footer, 0)
        self.main_layout.addLayout(footer_row)
        self.info_footer.setMaximumHeight(16)
        self.status_footer.setMaximumHeight(16)

        self.main_layout.setStretch(0, 0)
        self.main_layout.setStretch(1, 1)
        self.main_layout.setStretch(2, 9)
        self.main_layout.setStretch(3, 0)
        self.main_layout.setStretch(4, 0)

        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self._update_monitor_levels)
        self._monitor_index = 0
        self._monitor_block = 2048
        self._playing_levels = False

        self.span = None
        self.populate_audio_devices()
        self._update_sampen_summary_meta()
        self._set_sampen_display_pending()
        self._update_loaded_footer()
        self._apply_app_mode_ui()

    def _resource_path(self, relative_path: str) -> str:
        """
        Return a path that works both in development and in a PyInstaller bundle.
        """
        try:
            base_path = Path(sys._MEIPASS)  # type: ignore[attr-defined]
        except Exception:
            base_path = Path(__file__).resolve().parent

        return str(base_path / relative_path)

    def _apply_window_icon(self):
        """
        Apply the application icon to the main window.
        """
        icon = self._app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

    def _app_icon(self):
        """
        Application icon. PNG is read by QtGui without an image-format plugin,
        so it is loaded first; the ICO is added for the small Windows sizes.
        """
        icon = QIcon()
        for name in ("logo.png", "logo.ico"):
            path = self._resource_path(name)
            if os.path.exists(path):
                icon.addFile(path)
        return icon

    def _apply_dialog_icon(self, dialog):
        """
        Apply the app icon to dialogs.
        """
        try:
            icon = self._app_icon()
            if not icon.isNull():
                dialog.setWindowIcon(icon)
        except Exception:
            pass

    def _apply_app_mode_analysis_preset(self):
        """
        Apply analysis presets according to the selected app mode.

        Research Mode:
            Full VibratoScope environment. Advanced modules are enabled.

        User Mode:
            Locked, simplified analysis for singers, teachers, and clinicians.
            Advanced and experimental modules are disabled.
        """
        if self.research_mode:
            self.analysis_options.update({
                "enable_research_profile": True,
                "enable_modulation_shape": True,
                "enable_source_filter_amfm": True,
                "dynamics_compute_amplitude_coupling": True,
            })
            return

        # User Mode: keep robust defaults, but turn off advanced/experimental layers.
        self.analysis_options.update({
            # Core cycle-based analysis
            "smoothing_window": 3,
            "resample_method": "linear",
            "extent_mode": "hoe",
            "extent_source": "raw",
            "peak_prominence": 5.0,
            "peak_distance": 5,
            "detection_smoothing_window": 3,
            "rhe_window_size": 5,
            "bandpass_lowcut": 3.0,
            "bandpass_highcut": 9.0,
            "bandpass_order": 4,
            "median_kernel_size": 0,
            "outlier_threshold": 5.0,
            "min_half_extent": 10.0,
            "max_half_extent": 300.0,
            "min_rate_hz": 2.0,
            "max_rate_hz": 15.0,

            # Dynamic layer needed for Core FM, but with amplitude coupling off
            "dynamics_reference_window_s": 0.45,
            "dynamics_bandpass_low_hz": 2.0,
            "dynamics_bandpass_high_hz": 15.0,
            "dynamics_emergence_ratio": 0.20,
            "dynamics_stable_extent_tolerance_ratio": 0.25,
            "dynamics_stable_rate_tolerance_ratio": 0.15,
            "dynamics_min_stable_duration_s": 0.25,
            "dynamics_compute_amplitude_coupling": False,

            # Advanced / research-only layers disabled in User Mode
            "enable_research_profile": False,
            "enable_modulation_shape": False,
            "enable_source_filter_amfm": False,
        })

    def _user_profile_label_from_excerpt_kind(self, excerpt_kind):
        """
        Convert internal dynamics excerpt_kind into a simple User Mode label.
        """
        key = str(excerpt_kind or "").strip().lower()

        labels = {
            "full_episode": "Full vibrato episode",
            "steady_excerpt": "Stable vibrato excerpt",
            "cropped_steady_excerpt": "Cropped stable vibrato excerpt",
            "onset_to_steady_excerpt": "Onset-to-steady vibrato",
            "steady_to_offset_excerpt": "Steady-to-offset vibrato",
            "partial_onset_excerpt": "Partial onset fragment",
            "partial_release_excerpt": "Partial release fragment",
            "partial_fragment": "Partial vibrato fragment",
            "uncertain": "Uncertain vibrato profile",
            "uncertain_excerpt": "Uncertain vibrato profile",
        }

        return labels.get(key, key.replace("_", " ").title() if key else "Not available")

    def _fmt_time_or_na(self, value):
        try:
            value = float(value)
            if np.isfinite(value):
                return f"{value:.2f} s"
        except Exception:
            pass
        return "N/A"

    def _build_user_vibrato_profile_summary(self, data=None):
        """
        Short User Mode profile summary using dynamics/integrated output.

        This summarizes the temporal profile of the selected vibrato region
        without exposing research-only details. It is intended for the User Mode
        report, Simple Results card, and user_summary.csv.
        """
        if data is None:
            data = self.summary_data if isinstance(getattr(self, "summary_data", None), dict) else {}

        def get(keys, default=np.nan):
            return self._get_first_available_value(data, keys, default=default)

        def finite_number(value):
            try:
                value = float(value)
                return value if np.isfinite(value) else np.nan
            except Exception:
                return np.nan

        excerpt_kind = get(
            ["Dynamics_ExcerptKind", "VibratoProfileKind", "Integrated_ExcerptKind"],
            default="not_available",
        )

        profile_label = self._user_profile_label_from_excerpt_kind(excerpt_kind)

        emergence = get(["Dynamics_VibratoEmergenceTime_s", "VibratoEmergenceTime_s"])
        steady_start = get(["Dynamics_SteadyStart_s", "StablePartStart_s"])
        steady_end = get(["Dynamics_SteadyEnd_s", "StablePartEnd_s"])
        release_start = get(["Dynamics_ReleaseStart_s", "ReleaseStart_s"])
        release_end = get(["Dynamics_ReleaseEnd_s", "ReleaseEnd_s"])

        stable_core_ratio = get(
            ["Dynamics_StableCoreRatio", "StableCoreRatio", "Integrated_StableCoreRatio"],
            default=np.nan,
        )

        fragmentation_index = get(
            ["Dynamics_FragmentationIndex", "FragmentationIndex", "Integrated_FragmentationIndex"],
            default=np.nan,
        )

        dynamic_stability_index = get(
            ["Dynamics_StabilityIndex", "DynamicStabilityIndex", "Integrated_StabilityIndex"],
            default=np.nan,
        )

        rolling_consistency_index = get(
            [
                "Integrated_Component_RollingConsistency",
                "Integrated_RollingConsistencyComponent",
                "RollingConsistencyIndex",
            ],
            default=np.nan,
        )

        emergence_n = finite_number(emergence)
        steady_start_n = finite_number(steady_start)
        steady_end_n = finite_number(steady_end)
        release_start_n = finite_number(release_start)
        release_end_n = finite_number(release_end)

        stable_duration = np.nan
        if np.isfinite(steady_start_n) and np.isfinite(steady_end_n) and steady_end_n > steady_start_n:
            stable_duration = steady_end_n - steady_start_n

        if np.isfinite(stable_duration):
            stable_part_text = (
                f"{self._fmt_time_or_na(steady_start_n)} to "
                f"{self._fmt_time_or_na(steady_end_n)} "
                f"({stable_duration:.2f} s)"
            )
        else:
            stable_part_text = "Not clearly detected"

        details = []

        if str(profile_label).strip().lower() != "not available":
            details.append(f"Detected vibrato profile: {profile_label}.")
        else:
            details.append("Detected vibrato profile: not available.")

        if stable_part_text != "Not clearly detected":
            details.append(f"Stable part: {stable_part_text}.")
        else:
            details.append("Stable part: not clearly detected.")

        if np.isfinite(emergence_n):
            details.append(f"Vibrato emergence: {self._fmt_time_or_na(emergence_n)}.")

        if np.isfinite(release_start_n):
            details.append(f"Release starts: {self._fmt_time_or_na(release_start_n)}.")

        dynamic_stability_n = finite_number(dynamic_stability_index)
        fragmentation_n = finite_number(fragmentation_index)

        if np.isfinite(dynamic_stability_n):
            details.append(f"Dynamic stability: {dynamic_stability_n:.1f}/100.")

        if np.isfinite(fragmentation_n):
            details.append(f"Fragmentation: {fragmentation_n:.1f}/100.")

        return {
            "profile_label": profile_label,
            "stable_part_text": stable_part_text,
            "emergence_time_s": emergence_n,
            "steady_start_s": steady_start_n,
            "steady_end_s": steady_end_n,
            "stable_duration_s": stable_duration,
            "release_start_s": release_start_n,
            "release_end_s": release_end_n,
            "stable_core_ratio": finite_number(stable_core_ratio),
            "fragmentation_index": fragmentation_n,
            "dynamic_stability_index": dynamic_stability_n,
            "rolling_consistency_index": finite_number(rolling_consistency_index),
            "summary_text": " ".join(details),
        }

    def _apply_app_mode_ui(self):
        """
        Adapt the interface to the selected mode.

        Research Mode:
            Full controls and advanced configuration.

        User Mode:
            Simplified visual interface with locked settings and basic results.
        """
        mode_label = "User Mode" if self.user_mode else "Research Mode"

        try:
            if hasattr(self, "mode_badge_label"):
                self.mode_badge_label.setText(mode_label)

            if hasattr(self, "btn_switch_mode"):
                if self.user_mode:
                    self.btn_switch_mode.config(text="Switch to Research")
                else:
                    self.btn_switch_mode.config(text="Switch to User")
        except Exception:
            pass

        # ------------------------------------------------------------
        # Research Mode: restore full interface
        # ------------------------------------------------------------
        if self.research_mode:
            try:
                if hasattr(self, "user_mode_banner"):
                    self.user_mode_banner.hide()
            except Exception:
                pass

            try:
                self.footer_status.setText("Research Mode - full analysis environment")
                self.status_footer.setText("Research Mode")
            except Exception:
                pass

            # Restore button labels.
            try:
                self.btn_select.config(text="Select WAV File")
                self.btn_batch.config(text="Batch Process")
                self.btn_analyze.config(text="Run Analysis")
                self.btn_save.config(text="Save Results")
                self.btn_record.config(text="Record Audio")
            except Exception:
                pass

            # Restore titles.
            try:
                if hasattr(self, "spec_title_label"):
                    self.spec_title_label.setText("Standard Spectrogram & F0")
                if hasattr(self, "regions_title_label"):
                    self.regions_title_label.setText("Regions")
            except Exception:
                pass

            # Show advanced header controls.
            for widget in [
                getattr(self, "fmin_label", None),
                getattr(self, "fmin_edit", None),
                getattr(self, "fmax_label", None),
                getattr(self, "fmax_edit", None),
                getattr(self, "spec_type_label", None),
                getattr(self, "spec_combo_widget", None),
                getattr(self, "btn_update_spec", None).widget if getattr(self, "btn_update_spec", None) else None,
                getattr(self, "f0_tracking_label", None),
            ]:
                try:
                    if widget is not None:
                        widget.show()
                        widget.setEnabled(True)
                except Exception:
                    pass

            # Show pitch method buttons.
            try:
                for btn in self.pitch_group.buttons():
                    btn.show()
                    btn.setEnabled(True)
            except Exception:
                pass

            # Show Analysis Options.
            try:
                self.btn_options.widget.show()
                self.btn_options.widget.setEnabled(True)
            except Exception:
                pass

            # Show SampEn compact controls if they exist.
            try:
                if getattr(self, "sampen_compact_card", None) is not None:
                    self.sampen_compact_card.show()
                    self.sampen_compact_card.setEnabled(True)
            except Exception:
                pass

            # Restore research SampEn card.
            try:
                self._build_research_mode_sampen_card()
            except Exception as exc:
                print(f"[WARN] Could not restore Research Mode SampEn card: {exc}")

            return

        # ------------------------------------------------------------
        # User Mode: simplify interface
        # ------------------------------------------------------------
        try:
            if hasattr(self, "user_mode_banner"):
                self.user_mode_banner.show()
        except Exception:
            pass

        try:
            self.footer_status.setText("Select or record audio, choose the sustained note region, then analyze.")
            self.status_footer.setText("User Mode")
        except Exception:
            pass

        # Rename buttons with simpler language.
        try:
            self.btn_select.config(text="Select Audio")
            self.btn_batch.config(text="Batch Analyze")
            self.btn_analyze.config(text="Analyze Vibrato")
            self.btn_save.config(text="Save Simple Results")
            self.btn_record.config(text="Record Audio")
        except Exception:
            pass

        # Spectrogram title and region card title.
        try:
            if hasattr(self, "spec_title_label"):
                self.spec_title_label.setText("Spectrogram and pitch contour")
            if hasattr(self, "regions_title_label"):
                self.regions_title_label.setText("Selected Region")
        except Exception:
            pass

        # Lock fixed defaults.
        try:
            self.pitch_method.set("praat")
            self.actual_pitch_method.set("praat")
            self.fmin.set("50.114")
            self.fmax.set("1500")
            self.spectrogram_type.set("standard")
        except Exception:
            pass

        # Hide advanced header controls.
        for widget in [
            getattr(self, "fmin_label", None),
            getattr(self, "fmin_edit", None),
            getattr(self, "fmax_label", None),
            getattr(self, "fmax_edit", None),
            getattr(self, "spec_type_label", None),
            getattr(self, "spec_combo_widget", None),
            getattr(self, "btn_update_spec", None).widget if getattr(self, "btn_update_spec", None) else None,
            getattr(self, "f0_tracking_label", None),
        ]:
            try:
                if widget is not None:
                    widget.hide()
            except Exception:
                pass

        # Hide all pitch method buttons in User Mode.
        try:
            for btn in self.pitch_group.buttons():
                btn.hide()
        except Exception:
            pass

        # Hide Analysis Options.
        try:
            self.btn_options.widget.hide()
        except Exception:
            pass

        # Hide SampEn compact controls if they exist.
        try:
            if getattr(self, "sampen_compact_card", None) is not None:
                self.sampen_compact_card.hide()
        except Exception:
            pass

        # Repurpose the SampEn card as a simple User Mode results card.
        try:
            self._build_user_mode_result_card()
        except Exception as exc:
            print(f"[WARN] Could not build User Mode result card: {exc}")

        # Make the user mode footer more instructive.
        try:
            self.footer_status.setText("Select or record audio, choose the sustained note region, then analyze.")
        except Exception:
            pass

    def toggle_app_mode(self):
        """
        Toggle between User Mode and Research Mode without restarting the app.
        """
        target_mode = "research" if self.user_mode else "user"

        if target_mode == "research":
            question = (
                "Switch to Research Mode?\n\n"
                "Research Mode enables the complete VibratoScope environment, "
                "including advanced parameters, research outputs, nonlinear regularity, "
                "modulation shape, and experimental source-filter AM/FM tools."
            )
        else:
            question = (
                "Switch to User Mode?\n\n"
                "User Mode locks the analysis settings and shows a simplified workflow "
                "focused on rate, half-extent, accepted cycles, and Core FM regularity."
            )

        result = QMessageBox.question(
            self,
            "Switch VibratoScope Mode",
            question,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )

        if result != QMessageBox.Yes:
            return

        self.set_app_mode(target_mode)

    def set_app_mode(self, mode):
        """
        Set the application mode at runtime.

        This updates:
        - app mode flags;
        - analysis presets;
        - title bar;
        - visible/hidden interface elements;
        - result cards.
        """
        mode = str(mode or "research").strip().lower()
        if mode not in {"user", "research"}:
            mode = "research"

        self.app_mode = mode
        self.user_mode = mode == "user"
        self.research_mode = mode == "research"

        mode_label = "User Mode" if self.user_mode else "Research Mode"
        try:
            self.title(f"Vibrato Scope - version {APP_VERSION} - {mode_label}")
        except Exception:
            pass

        self._apply_app_mode_analysis_preset()
        self._apply_app_mode_ui()

        try:
            self._update_loaded_footer()
        except Exception:
            pass

        if self.user_mode:
            self._refresh_user_mode_result_preview()
        else:
            try:
                self._update_sampen_summary_meta()
                self._set_sampen_display_pending()
            except Exception:
                pass

        try:
            messagebox.showinfo(
                "VibratoScope Mode",
                f"VibratoScope is now running in {mode_label}.",
                parent=self,
            )
        except Exception:
            pass

    def _build_research_mode_sampen_card(self):
        """
        Restore the original Sample Entropy card used in Research Mode.

        This is needed because User Mode repurposes the same visual area for
        simplified results.
        """
        card = getattr(self, "sampen_card", None)
        if card is None:
            return

        layout = card.layout()
        if layout is None:
            return

        self._clear_layout(layout)

        card.setVisible(True)
        card.setMinimumHeight(self._scaled(146, minimum=120))
        card.setMaximumHeight(self._scaled(176, minimum=140))

        sampen_title = QLabel("Sample Entropy (SampEn)")
        sampen_title.setObjectName("PanelTitle")
        layout.addWidget(sampen_title)

        sampen_meta = QLabel("m = 2   |   r = 0.2   |   Distance = chebyshev")
        sampen_meta.setObjectName("MutedLabel")
        self.sampen_meta_label = sampen_meta
        layout.addWidget(sampen_meta)

        layout.addStretch(1)

        self.sampen_value_label = QLabel("SampEn: Run Analysis")
        self.sampen_value_label.setObjectName("MetricValue")
        layout.addWidget(self.sampen_value_label)

        try:
            self._update_sampen_summary_meta()
            self._set_sampen_display_pending()
        except Exception:
            pass

    def _clear_layout(self, layout):
        """
        Remove all widgets/items from a Qt layout.
        """
        if layout is None:
            return

        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()

            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
            elif child_layout is not None:
                self._clear_layout(child_layout)

    def _make_user_metric_label(self, title, value="--"):
        """
        Small metric block used in User Mode.
        Uses dedicated object names to avoid conflicts with the global MetricValue style.
        """
        box = QFrame()
        box.setObjectName("UserMetricBox")
        box.setMinimumHeight(58)
        box.setStyleSheet(
            """
            QFrame#UserMetricBox {
                background: #0b1a2e;
                border: 1px solid #2563eb;
                border-radius: 12px;
            }
            QLabel#UserMetricTitle {
                color: #b7c9e6;
                font-size: 9px;
                font-weight: 600;
                background: transparent;
            }
            QLabel#UserMetricValue {
                color: #edf4ff;
                font-size: 13px;
                font-weight: 800;
                background: transparent;
            }
            """
        )

        layout = QVBoxLayout(box)
        layout.setContentsMargins(8, 5, 8, 6)
        layout.setSpacing(2)

        title_label = QLabel(title)
        title_label.setObjectName("UserMetricTitle")
        title_label.setAlignment(Qt.AlignCenter)

        value_label = QLabel(value)
        value_label.setObjectName("UserMetricValue")
        value_label.setAlignment(Qt.AlignCenter)
        value_label.setMinimumHeight(22)
        value_label.setWordWrap(False)

        layout.addWidget(title_label)
        layout.addWidget(value_label)

        return box, value_label

    def _build_user_mode_result_card(self):
        """
        Replace the SampEn card with a simplified User Mode result card.

        The temporal profile is intentionally NOT shown here. It appears only
        in the saved User Mode report PNG to avoid overcrowding the GUI card.
        """
        card = getattr(self, "sampen_card", None)
        if card is None:
            return

        layout = card.layout()
        if layout is None:
            return

        self._clear_layout(layout)

        card.setVisible(True)
        card.setMinimumHeight(self._scaled(160, minimum=145))
        card.setMaximumHeight(self._scaled(190, minimum=165))

        title = QLabel("Simple Results")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        hint = QLabel("Main vibrato values from the last analysis.")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(8)
        layout.addLayout(metrics_row)

        rate_box, self.user_rate_value_label = self._make_user_metric_label("Rate", "--")
        extent_box, self.user_extent_value_label = self._make_user_metric_label("Half-extent", "--")
        core_box, self.user_corefm_value_label = self._make_user_metric_label("Core FM", "--")

        metrics_row.addWidget(rate_box)
        metrics_row.addWidget(extent_box)
        metrics_row.addWidget(core_box)

        self.user_regular_label = QLabel("Regularity: pending | Reliability: pending")
        self.user_regular_label.setObjectName("MutedLabel")
        self.user_regular_label.setAlignment(Qt.AlignCenter)
        self.user_regular_label.setWordWrap(False)
        self.user_regular_label.setMinimumHeight(22)
        self.user_regular_label.setStyleSheet(
            """
            QLabel {
                color: #dbeafe;
                background: #071426;
                border: 1px solid #1e3a5f;
                border-radius: 7px;
                padding: 3px 6px;
                font-size: 9px;
                font-weight: 700;
            }
            """
        )
        layout.addWidget(self.user_regular_label)

        # Kept only to avoid errors if older code references this attribute.
        # It is hidden because the temporal profile should appear only in the PNG report.
        self.user_profile_label = QLabel("")
        self.user_profile_label.setVisible(False)
        layout.addWidget(self.user_profile_label)

        layout.addStretch(1)

    def _refresh_user_mode_result_preview(self):
        """
        Update the simplified User Mode result card after analysis.
        """
        if not self.user_mode:
            return

        values = self._get_user_mode_result_values()

        def set_text(label, text):
            try:
                if label is not None:
                    label.setText(str(text))
                    label.repaint()
            except Exception:
                pass

        core_label_simple = self._simple_core_fm_label(
            values["core_fm"],
            values["core_fm_label"],
        )

        set_text(
            getattr(self, "user_rate_value_label", None),
            self._fmt_value(values["mean_rate"], ".2f", " Hz"),
        )

        set_text(
            getattr(self, "user_extent_value_label", None),
            self._fmt_value(values["mean_extent"], ".1f", " cents"),
        )

        set_text(
            getattr(self, "user_corefm_value_label", None),
            self._fmt_value(values["core_fm"], ".1f", " / 100"),
        )

        try:
            reliability = str(values.get("reliability", "not available"))
            self.user_regular_label.setText(
                f"Regularity: {core_label_simple}   |   Reliability: {reliability}"
            )
            self.user_regular_label.repaint()
        except Exception:
            pass

        # Do not show the temporal profile in the GUI card.
        # It remains available in the saved PNG report.
        try:
            if hasattr(self, "user_profile_label"):
                self.user_profile_label.setText("")
                self.user_profile_label.setVisible(False)
        except Exception:
            pass

        try:
            self.footer_status.setText(
                f"User Mode result: Rate {self._fmt_value(values['mean_rate'], '.2f', ' Hz')} | "
                f"Extent {self._fmt_value(values['mean_extent'], '.1f', ' cents')} | "
                f"Core FM {self._fmt_value(values['core_fm'], '.1f', ' / 100')}"
            )
        except Exception:
            pass

        try:
            QApplication.processEvents()
        except Exception:
            pass

    def _get_first_available_value(self, data, keys, default=np.nan):
        """
        Return the first available value from a dictionary or pandas Series.

        This makes User Mode robust when values come from either:
        - summary_data, using internal analysis keys;
        - df_user_summary, using simplified exported keys.
        """
        if data is None:
            return default

        for key in keys:
            try:
                if isinstance(data, dict) and key in data:
                    value = data.get(key)
                elif hasattr(data, "index") and key in data.index:
                    value = data[key]
                else:
                    continue

                if value is None:
                    continue

                # Keep text labels as text.
                if isinstance(value, str):
                    if value.strip():
                        return value
                    continue

                # Numeric values.
                try:
                    v = float(value)
                    if np.isfinite(v):
                        return v
                except Exception:
                    return value

            except Exception:
                continue

        return default

    def _get_user_mode_result_values(self):
        """
        Collect the values displayed in the User Mode Simple Results card and report.

        Priority:
        1. self.summary_data, generated by the analysis pipeline;
        2. self.df_user_summary, generated by the simplified User Mode export.
        """
        summary = self.summary_data if isinstance(getattr(self, "summary_data", None), dict) else {}

        user_row = None
        try:
            if self.df_user_summary is not None and not self.df_user_summary.empty:
                user_row = self.df_user_summary.iloc[0]
        except Exception:
            user_row = None

        def get(keys, default=np.nan):
            value = self._get_first_available_value(summary, keys, default=None)
            if value is not None:
                return value
            return self._get_first_available_value(user_row, keys, default=default)

        mean_rate = get([
            "mean_rate_unsmoothed",
            "MeanRate_Hz",
            "Regularity_MeanRate_Hz",
            "Integrated_StableMeanRate_Hz",
        ])

        mean_extent = get([
            "mean_extent_unsmoothed",
            "MeanHalfExtent_cents",
            "Regularity_MeanHalfExtent_cents",
            "Regularity_MeanExtent_cents",
            "Integrated_StableMeanExtent_cents",
        ])

        cv_rate = get([
            "CV_Rate_Filtered_%",
            "CVRate_percent",
            "Regularity_CV_Rate_%",
            "Regularity_CV_NonlinearCycleRate_%",
            "Integrated_StableCVRate_%",
        ])

        cv_extent = get([
            "CV_Extent_Filtered_%",
            "CVHalfExtent_percent",
            "Regularity_CV_HalfExtent_%",
            "Regularity_CV_Extent_%",
            "Regularity_CV_NonlinearCycleHalfExtent_%",
            "Integrated_StableCVExtent_%",
        ])

        accepted_cycles = get([
            "AcceptedCycles",
            "Regularity_NumCycles",
        ], default=np.nan)

        core_fm = get([
            "Integrated_CoreFMRegularityIndex",
            "CoreFMRegularityIndex_0_100",
            "core_fm_regularity_index",
        ])

        core_fm_label = get([
            "CoreFMRegularityLabel",
            "Integrated_CoreFMLabel",
            "CoreFMResearchLabel",
            "core_fm_label",
        ], default="not_available")

        reliability = get([
            "ReliabilityLabel",
            "Integrated_ReliabilityLabel",
            "Regularity_Reliability",
            "NonlinearRegularity_Reliability",
        ], default="not_available")

        return {
            "mean_rate": mean_rate,
            "mean_extent": mean_extent,
            "cv_rate": cv_rate,
            "cv_extent": cv_extent,
            "accepted_cycles": accepted_cycles,
            "core_fm": core_fm,
            "core_fm_label": core_fm_label,
            "reliability": reliability,
        }

    def _screen_available_geometry(self):
        """
        Return available screen geometry, excluding taskbar/dock when possible.
        """
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return None
        return screen.availableGeometry()

    def _compute_ui_scale(self) -> float:
        """
        Compute a conservative UI scale based on available screen size.

        Reference design was roughly comfortable around 1680 x 980.
        On 1920 x 1080 with taskbar and Windows scaling, available height may
        be closer to 1000 px, so the GUI must become more compact.
        """
        geo = self._screen_available_geometry()
        if geo is None:
            return 1.0

        available_w = max(1, int(geo.width()))
        available_h = max(1, int(geo.height()))

        scale_w = available_w / 1680.0
        scale_h = available_h / 980.0

        scale = min(scale_w, scale_h, 1.0)
        return float(max(0.78, min(scale, 1.0)))

    def _scaled(self, value: int, minimum: int | None = None) -> int:
        """
        Scale a pixel value using the adaptive UI scale.
        """
        out = int(round(float(value) * float(getattr(self, "ui_scale", 1.0))))
        if minimum is not None:
            out = max(int(minimum), out)
        return out

    def _apply_adaptive_window_size(self):
        """
        Resize the window to fit the current screen and avoid vertical clipping.
        """
        geo = self._screen_available_geometry()

        if geo is None:
            self.resize(1500, 900)
            self.setMinimumSize(1180, 760)
            return

        available_w = int(geo.width())
        available_h = int(geo.height())

        target_w = min(1680, max(1180, int(available_w * 0.96)))
        target_h = min(980, max(760, int(available_h * 0.94)))

        min_w = min(1280, max(1120, int(available_w * 0.72)))
        min_h = min(860, max(720, int(available_h * 0.72)))

        self.resize(target_w, target_h)
        self.setMinimumSize(min_w, min_h)

        # Center on screen
        try:
            x = geo.x() + (available_w - target_w) // 2
            y = geo.y() + (available_h - target_h) // 2
            self.move(x, y)
        except Exception:
            pass

    def _apply_theme(self):
        self.setStyleSheet("""
            QWidget {{
                background: {UI_BG};
                color: {UI_TEXT};
                font-family: Calibri, Segoe UI, Arial;
                font-size: 10pt;
            }}
            QMainWindow {{ background: {UI_BG}; }}
            QFrame#HeaderFrame, QFrame#Card, QFrame#InfoRow, QFrame#LogoBox {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {UI_PANEL}, stop:1 {UI_PANEL_ALT});
                border: 1px solid {UI_BORDER};
                border-radius: 16px;
            }}
            QFrame#MiniPanel {{
                background: {UI_PANEL_ALT_2};
                border: 1px solid {UI_BORDER};
                border-radius: 12px;
            }}
            QLabel#AppTitle {{ font-size: 18pt; font-weight: 700; color: {UI_TEXT}; padding: 2px 0 0 0; }}
            QLabel#PanelTitle {{ font-size: 12pt; font-weight: 700; color: {UI_TEXT}; }}
            QLabel#MutedLabel, QLabel#FooterInfo {{ color: {UI_MUTED}; font-size: 9pt; }}
            QLabel#MutedChip {{
                background: {UI_PANEL_ALT_2};
                border: 1px solid {UI_BORDER};
                border-radius: 10px;
                padding: 8px 12px;
                color: {UI_MUTED};
            }}
            QLabel#MetricValue {{ font-size: 20pt; font-weight: 700; color: {UI_ACCENT}; padding-top: 8px; }}
            QLineEdit, QComboBox, QListWidget {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 10px;
                padding: 7px 10px;
            }}
            QLineEdit {{ min-height: 20px; }}
            QComboBox::drop-down {{ border: none; width: 22px; }}
            QComboBox QAbstractItemView {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                selection-background-color: #1d4ed8;
                selection-color: white;
                border: 1px solid {UI_BORDER};
            }}
            QListWidget#RegionList {{
                min-height: 70px;
            }}
            QRadioButton {{ spacing: 8px; color: {UI_TEXT}; }}
            QRadioButton::indicator {{ width: 14px; height: 14px; }}
            QRadioButton::indicator:unchecked {{ border: 1px solid {UI_BORDER}; border-radius: 7px; background: {UI_ENTRY_BG}; }}
            QRadioButton::indicator:checked {{ border: 1px solid {UI_ACCENT}; border-radius: 7px; background: {UI_ACCENT}; }}
            QProgressBar {{
                background: #0a1322;
                border: 1px solid {UI_BORDER};
                border-radius: 7px;
                min-height: 10px;
                max-height: 10px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #22c55e, stop:0.6 #facc15, stop:1 #ef4444);
                border-radius: 6px;
            }}
            QScrollArea {{ border: none; }}
        """.format(
            UI_BG=UI_BG,
            UI_TEXT=UI_TEXT,
            UI_PANEL=UI_PANEL,
            UI_PANEL_ALT=UI_PANEL_ALT,
            UI_PANEL_ALT_2=UI_PANEL_ALT_2,
            UI_BORDER=UI_BORDER,
            UI_ACCENT=UI_ACCENT,
            UI_MUTED=UI_MUTED,
            UI_ENTRY_BG=UI_ENTRY_BG,
        ))

    def _mini_label(self, text):
        label = QLabel(text)
        label.setStyleSheet(f"color: {UI_MUTED}; font-weight: 600;")
        return label

    def _make_lineedit(self, var: Var, width=120):
        edit = QLineEdit(str(var.get()))
        edit.setFixedWidth(width)
        edit.textChanged.connect(var.set)
        edit.textChanged.connect(lambda *_: self._update_sampen_summary_meta() if hasattr(self, "sampen_meta_label") else None)
        return edit

    def _make_combo(self, values, var: Var, width=140):
        combo = QComboBox()
        combo.addItems([str(v) for v in values])
        combo.setFixedWidth(width)
        current = str(var.get())
        if current:
            idx = combo.findText(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        combo.currentTextChanged.connect(var.set)
        combo.currentTextChanged.connect(lambda *_: self._update_sampen_summary_meta() if hasattr(self, "sampen_meta_label") else None)
        return combo

    def _make_button(self, text, callback, kind="primary"):
        btn = QPushButton(text)
        btn.clicked.connect(callback)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(38)
        palettes = {
            "primary": ("#0ea5e9", "#2563eb", "#7dd3fc"),
            "success": ("#10b981", "#0f766e", "#99f6e4"),
            "violet": ("#7c3aed", "#4f46e5", "#c4b5fd"),
            "warning": ("#f59e0b", "#ea580c", "#fde68a"),
            "danger": ("#ef4444", "#b91c1c", "#fecaca"),
            "neutral": ("#334155", "#1e293b", "#94a3b8"),
        }
        a, b, border = palettes.get(kind, palettes["primary"])
        btn.setStyleSheet(f'''
            QPushButton {{
                color: white;
                font-weight: 700;
                border-radius: 12px;
                border: 1px solid {border};
                padding: 8px 14px;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {a}, stop:1 {b});
            }}
            QPushButton:hover {{ border: 1px solid white; }}
            QPushButton:disabled {{ color: #cbd5e1; border: 1px solid #4b5563; background: #334155; }}
        ''')
        return btn

    def _make_card_button(self, title, subtitle, callback, kind="primary"):
        btn = QPushButton(f"{title}\n{subtitle}")
        btn.clicked.connect(callback)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(self._scaled(84, minimum=58))
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        palettes = {
            "cyan": ("#0f172a", "#13243a", UI_ACCENT),
            "violet": ("#111827", "#1f1b3a", UI_PURPLE),
            "magenta": ("#161229", "#2b1842", UI_MAGENTA),
        }
        bg1, bg2, accent = palettes.get(kind, palettes["cyan"])
        btn.setStyleSheet(f'''
            QPushButton {{
                text-align: left;
                color: {UI_TEXT};
                border-radius: 18px;
                border: 1px solid {UI_BORDER};
                padding: 11px 14px;
                font-size: 10pt;
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {bg1}, stop:1 {bg2});
            }}
            QPushButton:hover {{ border: 1px solid {accent}; }}
            QPushButton:disabled {{ color: #94a3b8; background: #1f2937; border: 1px solid #334155; }}
        ''')
        return btn

    def _refresh_canvas_only(self):
        try:
            self.canvas.draw_idle()
        except Exception:
            pass

    def _make_white_icon(self, icon, size=22):
        """
        Convert a QIcon pixmap to white while preserving transparency.
        """
        try:
            if icon is None or icon.isNull():
                return icon

            pixmap = icon.pixmap(QSize(size, size))
            if pixmap.isNull():
                return icon

            white_pixmap = QPixmap(pixmap.size())
            white_pixmap.fill(Qt.transparent)

            painter = QPainter(white_pixmap)
            painter.drawPixmap(0, 0, pixmap)
            painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
            painter.fillRect(white_pixmap.rect(), QColor("#ffffff"))
            painter.end()

            return QIcon(white_pixmap)

        except Exception as exc:
            print(f"[WARN] Could not recolor toolbar icon: {exc}")
            return icon

    def _make_toolbar_icons_white(self):
        """
        Recolor Matplotlib navigation toolbar icons to white.
        Stylesheet alone does not recolor the built-in Matplotlib pixmap icons.
        """
        try:
            for action in self.toolbar.actions():
                icon = action.icon()
                if icon is not None and not icon.isNull():
                    action.setIcon(self._make_white_icon(icon, size=22))
        except Exception as exc:
            print(f"[WARN] Could not apply white toolbar icons: {exc}")


    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize_timer.start(120)

    def update_idletasks(self):
        QApplication.processEvents()

    def wait_window(self, dialog):
        if hasattr(dialog, "exec"):
            dialog.exec()

    def quit(self):
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def destroy(self):
        self.close()

    def title(self, text=None):
        if text is not None:
            self.setWindowTitle(str(text))
        return self.windowTitle()

    def _zoom_spectrogram_view(self, factor=0.8):
        """
        Zoom the current spectrogram view around the visible center in time and
        around the drawn F0 contour in frequency (2.2.1, C27).

        factor < 1.0 = zoom in
        factor > 1.0 = zoom out
        """
        try:
            if self.ax is None:
                return

            x0, x1 = self.ax.get_xlim()
            y0, y1 = self.ax.get_ylim()

            if not np.isfinite([x0, x1, y0, y1]).all():
                return

            x_center = (x0 + x1) / 2.0
            y_center = (y0 + y1) / 2.0
            if len(self.fig.axes) == 1 and self.ax.lines:
                # F0 is in the lower part of the view: keep it in place, so
                # that zooming in does not move it out of the window.
                drawn_f0 = float(np.nanmedian(np.asarray(self.ax.lines[0].get_ydata(), dtype=float)))
                if y0 < drawn_f0 < y1:
                    y_center = drawn_f0

            x_half = abs(x1 - x0) * factor / 2.0

            # 2.2.1 (C27): the view stays within the spectrogram. Zooming out
            # from the first view extends it upwards, not below 0 Hz.
            limits = self.ax.dataLim
            left = max(float(limits.x0), x_center - x_half)
            right = min(float(limits.x1), left + 2.0 * x_half)
            left = max(float(limits.x0), right - 2.0 * x_half)
            height = (y1 - y0) * factor
            bottom = max(0.0, float(limits.y0), y_center - (y_center - y0) * factor)
            top = min(float(limits.y1), bottom + height)
            if not (left < right and bottom < top):
                return
            self.ax.set_xlim(left, right)
            self.ax.set_ylim(bottom, top)

            # Keep the Matplotlib toolbar history usable.
            try:
                self.toolbar.push_current()
            except Exception:
                pass

            self.canvas.draw_idle()

        except Exception as exc:
            print(f"[WARN] Zoom failed: {exc}")

    def _add_toolbar_zoom_buttons(self):
        """
        Add explicit Zoom In and Zoom Out buttons next to the Matplotlib zoom tool.
        """
        try:
            zoom_in_action = QAction("+", self)
            zoom_in_action.setToolTip("Zoom In")
            zoom_in_action.triggered.connect(lambda: self._zoom_spectrogram_view(0.75))

            zoom_out_action = QAction("−", self)
            zoom_out_action.setToolTip("Zoom Out")
            zoom_out_action.triggered.connect(lambda: self._zoom_spectrogram_view(1.333))

            zoom_action = None

            for action in self.toolbar.actions():
                text = str(action.text()).lower()
                tooltip = str(action.toolTip()).lower()

                if "zoom" in text or "zoom" in tooltip:
                    zoom_action = action
                    break

            if zoom_action is not None:
                actions = self.toolbar.actions()
                idx = actions.index(zoom_action)

                if idx + 1 < len(actions):
                    self.toolbar.insertAction(actions[idx + 1], zoom_in_action)
                    self.toolbar.insertAction(actions[idx + 1], zoom_out_action)
                else:
                    self.toolbar.addAction(zoom_in_action)
                    self.toolbar.addAction(zoom_out_action)
            else:
                self.toolbar.addAction(zoom_in_action)
                self.toolbar.addAction(zoom_out_action)

            # Make text buttons visually match the dark toolbar.
            self.toolbar.setStyleSheet(
                self.toolbar.styleSheet()
                + """
                QToolButton {
                    color: #ffffff;
                    font-weight: 800;
                }
                QToolButton:checked {
                    background: #1d4ed8;
                    border: 1px solid #93c5fd;
                }
                """
            )

        except Exception as exc:
            print(f"[WARN] Could not add toolbar zoom buttons: {exc}")


    def _apply_matplotlib_dark_theme(self):
        self.fig.patch.set_facecolor(UI_PANEL)
        self.fig.patch.set_edgecolor(UI_PANEL)
        self.ax.set_facecolor("#030812")
        self.ax.tick_params(axis="x", colors="#e6f0ff", labelsize=10)
        self.ax.tick_params(axis="y", colors="#e6f0ff", labelsize=10)
        self.ax.xaxis.label.set_color("#f8fbff")
        self.ax.yaxis.label.set_color("#f8fbff")
        self.ax.title.set_color("#f8fbff")
        self.ax.xaxis.labelpad = 8
        self.ax.yaxis.labelpad = 10
        for spine in self.ax.spines.values():
            spine.set_color("#2b4d78")
            spine.set_linewidth(1.0)
        self.ax.grid(False)

    def _style_spectrogram_after_plot(self):
        try:
            self.fig.patch.set_facecolor(UI_PANEL)
            self.fig.patch.set_edgecolor(UI_PANEL)
            self.ax.set_facecolor("#030812")
            self.ax.tick_params(axis="x", colors="#e6f0ff", labelsize=10)
            self.ax.tick_params(axis="y", colors="#e6f0ff", labelsize=10)
            self.ax.xaxis.label.set_color("#f8fbff")
            self.ax.yaxis.label.set_color("#f8fbff")
            self.ax.title.set_color("#f8fbff")
            self.ax.xaxis.labelpad = 8
            self.ax.yaxis.labelpad = 10
            for spine in self.ax.spines.values():
                spine.set_color("#2b4d78")
                spine.set_linewidth(1.0)
            leg = self.ax.get_legend()
            if leg is not None:
                frame = leg.get_frame()
                frame.set_facecolor("#102138")
                frame.set_edgecolor("#2b4d78")
                frame.set_alpha(0.92)
                for txt in leg.get_texts():
                    txt.set_color("#eef6ff")
            pitch_ax = None
            if len(self.fig.axes) > 1:
                pitch_ax = self.fig.axes[-1]
            if pitch_ax is not None and pitch_ax is not self.ax:
                pitch_ax.set_facecolor("none")
                pitch_ax.tick_params(axis="y", colors="#47d7e7", labelsize=10)
                pitch_ax.yaxis.label.set_color("#47d7e7")
                pitch_ax.yaxis.labelpad = 10
                if "right" in pitch_ax.spines:
                    pitch_ax.spines["right"].set_color("#47d7e7")
                    pitch_ax.spines["right"].set_linewidth(1.0)
                for side in ["left", "top", "bottom"]:
                    if side in pitch_ax.spines:
                        pitch_ax.spines[side].set_visible(False)
            self.fig.subplots_adjust(left=0.075, right=0.925, top=0.93, bottom=0.20)
            self.canvas.setStyleSheet("background: #0b1525; border: 0; margin: 0; padding: 0;")
        except Exception:
            pass

    def _update_sampen_summary_meta(self):
        try:
            self.sampen_meta_label.setText(
                f"m = {self.sampen_m.get()}   |   r = {self.sampen_r.get()}   |   Distance = {self.sampen_distance.get()}"
            )
        except Exception:
            pass

    def _reset_monitor_levels(self):
        try:
            self.input_level_bar.setValue(0)
            self.output_level_bar.setValue(0)
        except Exception:
            pass

    def _start_monitor_levels(self):
        self._monitor_index = 0
        self._playing_levels = True
        if not self.monitor_timer.isActive():
            self.monitor_timer.start(120)

    def _stop_monitor_levels(self):
        self._playing_levels = False
        self.monitor_timer.stop()
        self._reset_monitor_levels()

    def _update_monitor_levels(self):
        if self.audio_data is None or not self._playing_levels:
            self._reset_monitor_levels()
            return
        try:
            audio = np.asarray(self.audio_data)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            n = len(audio)
            if n == 0:
                self._reset_monitor_levels()
                return
            end = min(self._monitor_index + self._monitor_block, n)
            chunk = audio[self._monitor_index:end]
            if chunk.size == 0:
                self._monitor_index = 0
                return
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            peak = float(np.max(np.abs(chunk)))
            in_val = max(0, min(100, int(rms * 240)))
            out_val = max(0, min(100, int(peak * 140)))
            self.input_level_bar.setValue(in_val)
            self.output_level_bar.setValue(out_val)
            self._monitor_index = end
            if self._monitor_index >= n:
                self._monitor_index = 0
        except Exception:
            self._reset_monitor_levels()

    def _set_sampen_display_pending(self):
        try:
            self.sampen_value_label.setText("SampEn: Run Analysis")
            self.sampen_value_label.setStyleSheet(f"font-size: 16pt; font-weight: 700; color: {UI_MUTED}; padding-top: 8px;")
        except Exception:
            pass

    def _set_sampen_display_value(self, value, target=None):
        try:
            if value is None or not np.isfinite(float(value)):
                self.sampen_value_label.setText("SampEn: N/A")
                self.sampen_value_label.setStyleSheet(f"font-size: 18pt; font-weight: 700; color: {UI_MUTED}; padding-top: 8px;")
            else:
                label = f"SampEn ({target})" if target else "SampEn"
                self.sampen_value_label.setText(f"{label}: {float(value):.3f}")
                self.sampen_value_label.setStyleSheet(f"font-size: 20pt; font-weight: 700; color: {UI_ACCENT}; padding-top: 8px;")
        except Exception:
            pass

    def _update_loaded_footer(self):
        try:
            if self.file_path and self.audio_data is not None and self.sr:
                duration = len(self.audio_data) / float(self.sr) if len(self.audio_data) else 0.0
                self.info_footer.setText(f"Loaded: {os.path.basename(self.file_path)}   |   Duration: {duration:.2f} s   |   Sample Rate: {int(self.sr)} Hz")
            else:
                self.info_footer.setText("No file loaded")
        except Exception:
            self.info_footer.setText("No file loaded")

    def _rebuild_span_selector(self):
        """
        Rebuild ROI selector after the spectrogram axes are redrawn.

        This is important because update_spectrogram_plot() clears the axes and
        recreates the secondary pitch axis. Rebuilding the selector keeps ROI
        selection stable across different display backends and DPI settings.
        """
        try:
            if self.span is not None:
                self.span.disconnect_events()
        except Exception:
            pass

        self.span = None

        try:
            self.span = SpanSelector(
                self.ax,
                self.on_select,
                "horizontal",
                useblit=False,
                props=dict(alpha=0.28, facecolor="#ef4444"),
                interactive=True,
                drag_from_anywhere=True,
            )
        except TypeError:
            # Compatibility with older matplotlib versions.
            self.span = SpanSelector(
                self.ax,
                self.on_select,
                "horizontal",
                useblit=False,
                props=dict(alpha=0.28, facecolor="#ef4444"),
                interactive=True,
            )

    def get_default_analysis_options(self):
        defaults = {
            "smoothing_window": 3,
            "resample_method": "linear",
            "extent_mode": "hoe",
            "extent_source": "raw",
            "peak_prominence": 5.0,
            "peak_distance": 5,
            "detection_smoothing_window": 3,
            "rhe_window_size": 5,
            "bandpass_lowcut": 3.0,
            "bandpass_highcut": 9.0,
            "bandpass_order": 4,
            "median_kernel_size": 0,
            "outlier_threshold": 5.0,
            "min_half_extent": 10.0,
            "max_half_extent": 300.0,
            "min_rate_hz": 2.0,
            "max_rate_hz": 15.0,

            "dynamics_reference_window_s": 0.45,
            "dynamics_bandpass_low_hz": 2.0,
            "dynamics_bandpass_high_hz": 15.0,
            "dynamics_emergence_ratio": 0.20,
            "dynamics_stable_extent_tolerance_ratio": 0.25,
            "dynamics_stable_rate_tolerance_ratio": 0.15,
            "dynamics_min_stable_duration_s": 0.25,
            "dynamics_compute_amplitude_coupling": True,

            "enable_research_profile": False,
        }

        # Adds modulation-shape options and experimental source-filter AM/FM options.
        defaults.update(ADVANCED_ANALYSIS_DEFAULTS)

        return defaults

    def open_analysis_options_dialog(self):
        dialog = AnalysisOptionsDialog(self, self.analysis_options)
        self.wait_window(dialog)
        if dialog.result is not None:
            self.analysis_options.update(dialog.result)
            research_mode = "enabled" if self.analysis_options.get("enable_research_profile", False) else "disabled"
            modulation_mode = "enabled" if self.analysis_options.get("enable_modulation_shape", False) else "disabled"
            sfamfm_mode = "enabled" if self.analysis_options.get("enable_source_filter_amfm", False) else "disabled"

            messagebox.showinfo(
                "Analysis Options",
                "Analysis settings updated for Vibrato Scope 2.0.\n"
                f"Extent mode: {self.analysis_options['extent_mode'].upper()}\n"
                f"Extent source: {self.analysis_options['extent_source']}\n"
                f"Resampling: {self.analysis_options['resample_method']}\n"
                f"Research profile mode: {research_mode}\n"
                f"Modulation shape analysis: {modulation_mode}\n"
                f"Experimental source-filter AM/FM: {sfamfm_mode}",
                parent=self,
            )

    def show_about_credits(self):
        """
        Show About / Credits dialog with clear explanation of:
        - User Mode
        - Research Mode
        - Core FM
        - Extended Vibrato Organization
        - Advanced and experimental modules
        """
        dlg = QDialog(self)
        self._apply_dialog_icon(dlg)
        dlg.setWindowTitle("About / Credits")
        dlg.resize(980, 760)
        dlg.setStyleSheet(self.styleSheet())

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel(f"VibratoScope {APP_VERSION}")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        mode_line = QLabel(
            f"Current mode: {'User Mode' if self.user_mode else 'Research Mode'}"
        )
        mode_line.setObjectName("MutedChip")
        layout.addWidget(mode_line)

        about_text = f"""
VibratoScope {APP_VERSION}
Automatic vibrato analysis for singing voice research, teaching, and clinical voice work.

Developed by:
Dr. Tiago Lima Bicalho Cruz

CONTACT
tiagolbc@gmail.com

CURRENT MODES

1. User Mode
User Mode is designed for singers, singing teachers, and clinicians who need a simple and practical vibrato analysis workflow.

In this mode, VibratoScope uses preconfigured analysis settings and focuses on the basic outputs:
• mean vibrato rate;
• mean half-extent;
• rate and extent variability;
• accepted vibrato cycles;
• Core FM Regularity.

User Mode does not expose advanced parameter editing and does not emphasize research-only metrics such as recurrence analysis, modulation-shape descriptors, or experimental source-filter AM/FM outputs.

2. Research Mode
Research Mode opens the complete VibratoScope environment.

It is intended for researchers who need access to:
• pitch extraction options;
• filtering and detection parameters;
• cycle-by-cycle vibrato analysis;
• nonlinear regularity analysis;
• dynamic vibrato analysis;
• integrated regularity;
• research profile analysis;
• modulation-shape analysis;
• experimental source-filter AM/FM analysis;
• full CSV and figure exports.

MAIN REGULARITY INDEX

Core FM Regularity
Core FM is the main simplified regularity index used in User Mode.

It focuses specifically on the regularity of frequency modulation and combines:
• dynamic stability;
• nonlinear regularity;
• phase-slip continuity;
• rolling rate/extent consistency.

Core FM does not include excursion balance or AM/FM coupling. This makes it more appropriate as a direct frequency-modulation regularity index.

The current Core FM weights are:
• dynamic stability: 0.25
• nonlinear regularity: 0.20
• phase-slip continuity: 0.10
• rolling consistency: 0.45

These weights were selected after synthetic validation and real-audio checks, using an intermediate configuration that keeps rolling consistency as the strongest contributor without allowing it to dominate the index completely.

EXTENDED VIBRATO ORGANIZATION

Extended Vibrato Organization is a broader research-oriented index. It combines Core FM-type information with additional dimensions such as excursion balance and AM/FM phase locking when available.

It should not be interpreted as the same thing as Core FM. Core FM is narrower and safer for simple regularity interpretation. Extended Vibrato Organization is broader and more exploratory.

ADVANCED RESEARCH MODULES

Nonlinear Regularity
This layer includes Sample Entropy, recurrence analysis, determinism, mean diagonal line length, and related measures of temporal complexity and regularity.

Dynamic Vibrato Analysis
This layer describes time-varying vibrato behavior, including dynamic rate, dynamic extent, stability, fragmentation, onset/stable/offset behavior, phase-slip continuity, and teacher-facing feedback.

Research Profile
This layer describes vibrato behavior in a research-oriented cycle domain, including HoE, rHE, full-versus-steady comparisons, trend descriptors, phase summaries, and profile labels.

Modulation Shape
This optional layer describes the shape of the frequency-modulation function. It estimates modulation-spectrum descriptors, dominant modulation frequency, spectral concentration, waveform similarity, and sinusoidal-like behavior.

Important: modulation shape is not the same as overall vibrato regularity. A vibrato can be regular without being a pure sine wave.

EXPERIMENTAL SOURCE-FILTER AM/FM MODULE

The source-filter AM/FM module is experimental.

It estimates relationships among:
• frequency modulation;
• observed amplitude modulation;
• harmonic-specific amplitude behavior;
• common-mode amplitude modulation;
• residual amplitude modulation;
• simplified source-filter prediction.

This module does not prove physiological AM/FM coupling. Observed amplitude modulation can arise from source-filter interaction, microphone conditions, room acoustics, vowel changes, compression, or harmonic-resonance effects.

Therefore, this module should be interpreted as an experimental AM/FM explorer, not as definitive evidence of active amplitude vibrato or true physiological coupling.

ACKNOWLEDGMENTS AND SCIENTIFIC CONTEXT

{ANALYSIS_CREDITS_TEXT}

DISCLAIMER

VibratoScope is intended for research, education, singing voice study, and clinical voice exploration. Results are approximate and depend on audio quality, pitch extraction, selected region, parameter settings, and interpretive context.

The software does not provide a medical diagnosis and does not replace professional clinical or pedagogical judgment.

LICENSE AND USE

This software is released as an independent implementation by Dr. Tiago Lima Bicalho Cruz. If used in research, teaching, or publications, please cite the software and describe the analysis settings used.
"""

        text_box = QTextEdit()
        text_box.setReadOnly(True)
        text_box.setPlainText(about_text.strip())
        text_box.setStyleSheet(
            f"""
            QTextEdit {{
                background: {UI_ENTRY_BG};
                color: {UI_TEXT};
                border: 1px solid {UI_BORDER};
                border-radius: 12px;
                padding: 12px;
                font-family: Calibri, Segoe UI, Arial;
                font-size: 11pt;
            }}
            """
        )
        layout.addWidget(text_box, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).clicked.connect(dlg.accept)
        layout.addWidget(buttons)

        dlg.exec()

    def on_donate(self):
        import webbrowser
        webbrowser.open("https://buymeacoffee.com/vibratoscope")
    def _default_save_dir(self):
        default_dir = Path.home() / "Documents" / "VibratoScope"
        default_dir.mkdir(parents=True, exist_ok=True)
        return default_dir

    def _sanitize_base_name(self, file_path):
        return os.path.splitext(os.path.basename(file_path))[0]

    def _single_region_matches_global(self, selected_regions, t_uniform, tolerance_s=0.025):
        """
        Return True when the user selected a single region that effectively
        covers the whole analyzed time range.

        In that case, the global peak/trough plot and region_1 peak/trough plot
        are visually redundant, so the global version can be skipped.
        """
        try:
            if selected_regions is None or len(selected_regions) != 1:
                return False

            t = np.asarray(t_uniform, dtype=float)
            t = t[np.isfinite(t)]

            if t.size < 2:
                return False

            global_start = float(t[0])
            global_end = float(t[-1])

            region_start, region_end = selected_regions[0]
            region_start = float(region_start)
            region_end = float(region_end)

            starts_match = abs(region_start - global_start) <= float(tolerance_s)
            ends_match = abs(region_end - global_end) <= float(tolerance_s)

            return bool(starts_match and ends_match)

        except Exception:
            return False

    def _analysis_file_paths(self, save_dir, base_name):
        return {
            "vibrato_component_csv": os.path.join(save_dir, f"{base_name}_vibrato_component.csv"),
            "detailed_csv": os.path.join(save_dir, f"{base_name}_detailed_vibrato_data.csv"),
            "detailed_smoothed_csv": os.path.join(save_dir, f"{base_name}_detailed_vibrato_data_smoothed.csv"),
            "detailed_nofilter_csv": os.path.join(save_dir, f"{base_name}_detailed_vibrato_data_nofilter.csv"),
            "detailed_nofilter_smoothed_csv": os.path.join(save_dir, f"{base_name}_detailed_vibrato_data_nofilter_smoothed.csv"),
            "region_csv": os.path.join(save_dir, f"{base_name}_region_vibrato_data.csv"),
            "full_cycles_csv": os.path.join(save_dir, f"{base_name}_full_cycle_data.csv"),
            "averaged_csv": os.path.join(save_dir, f"{base_name}_averaged_vibrato_data.csv"),
            "quick_csv": os.path.join(save_dir, f"{base_name}_file_quick_summary.csv"),

            # Simplified User Mode outputs
            "user_summary_csv": os.path.join(save_dir, f"{base_name}_user_summary.csv"),
            "user_cycles_csv": os.path.join(save_dir, f"{base_name}_user_cycle_data.csv"),
            "user_report_png": os.path.join(save_dir, f"{base_name}_user_vibrato_report.png"),

            "regularity_csv": os.path.join(save_dir, f"{base_name}_regularity_metrics.csv"),

            "dynamics_csv": os.path.join(save_dir, f"{base_name}_dynamics_metrics.csv"),

            # Experimental (2.2.0): cycle-to-cycle periodicity.
            "periodicity_csv": os.path.join(save_dir, f"{base_name}_periodicity.csv"),
            "periodicity_png": os.path.join(save_dir, f"{base_name}_periodicity.png"),
            "dynamics_phases_csv": os.path.join(save_dir, f"{base_name}_dynamics_phases.csv"),
            "dynamics_series_csv": os.path.join(save_dir, f"{base_name}_dynamics_series.csv"),

            "integrated_csv": os.path.join(save_dir, f"{base_name}_integrated_regularity_metrics.csv"),
            "integrated_series_csv": os.path.join(save_dir, f"{base_name}_integrated_regularity_series.csv"),
            "integrated_rolling_csv": os.path.join(save_dir, f"{base_name}_integrated_regularity_rolling.csv"),

            "profile_csv": os.path.join(save_dir, f"{base_name}_profile_metrics.csv"),
            "profile_series_csv": os.path.join(save_dir, f"{base_name}_profile_series.csv"),
            "profile_phases_csv": os.path.join(save_dir, f"{base_name}_profile_phases.csv"),

            # Preferred descriptive name.
            # This is not a model-comparison file.
            "profile_trend_descriptors_csv": os.path.join(
                save_dir,
                f"{base_name}_research_profile_trend_descriptors.csv",
            ),

            # Internal backward-compatible alias only.
            # It points to the same descriptive trend descriptor file.
            # Do not create a separate *_models.csv file.
            "profile_models_csv": os.path.join(
                save_dir,
                f"{base_name}_research_profile_trend_descriptors.csv",
            ),
            "modulation_shape_csv": os.path.join(save_dir, f"{base_name}_modulation_shape.csv"),
            "modulation_shape_spectrum_csv": os.path.join(save_dir, f"{base_name}_modulation_shape_spectrum.csv"),
            "modulation_shape_rolling_csv": os.path.join(save_dir, f"{base_name}_modulation_shape_rolling.csv"),
            "modulation_shape_waveforms_csv": os.path.join(save_dir, f"{base_name}_modulation_shape_waveforms.csv"),
            "modulation_shape_png": os.path.join(save_dir, f"{base_name}_modulation_shape.png"),
            "before_after_png": os.path.join(save_dir, f"{base_name}_analysis_before_after_filter.png"),
            "peaks_global_png": os.path.join(save_dir, f"{base_name}_analysis_peaks_troughs_global.png"),
            "vibrato_rate_png": os.path.join(save_dir, f"{base_name}_analysis_vibrato_rate.png"),
            "regularity_png": os.path.join(save_dir, f"{base_name}_regularity_analysis.png"),
            "dynamics_png": os.path.join(save_dir, f"{base_name}_dynamics_analysis.png"),
            "integrated_png": os.path.join(save_dir, f"{base_name}_integrated_regularity_analysis.png"),
            "profile_png": os.path.join(save_dir, f"{base_name}_research_profile_analysis.png"),
            "source_filter_amfm_csv": os.path.join(save_dir, f"{base_name}_source_filter_amfm.csv"),
            "source_filter_amfm_series_csv": os.path.join(save_dir, f"{base_name}_source_filter_amfm_series.csv"),
            "source_filter_amfm_harmonics_csv": os.path.join(save_dir, f"{base_name}_source_filter_amfm_harmonics.csv"),
            "source_filter_amfm_png": os.path.join(save_dir, f"{base_name}_source_filter_amfm.png"),
            "final_png": os.path.join(save_dir, f"{base_name}_final_analysis.png"),
        }

    def _get_selected_output_device_id(self):
        selected_output = self.output_device_var.get().strip()
        if not selected_output:
            return None
        try:
            return int(selected_output.split(":")[0])
        except Exception:
            return None

    def populate_audio_devices(self):
        try:
            devices = sd.query_devices()
            input_devices = []
            output_devices = []
            for idx, device in enumerate(devices):
                name = device["name"]
                hostapi = device.get("hostapi", None)
                max_in = device.get("max_input_channels", 0)
                max_out = device.get("max_output_channels", 0)
                samplerate = device.get("default_samplerate", 0)
                if hostapi is not None and samplerate > 0:
                    if max_in > 0:
                        input_devices.append(f"{idx}: {name}")
                    if max_out > 0:
                        output_devices.append(f"{idx}: {name}")
            input_devices = list(dict.fromkeys(input_devices))
            output_devices = list(dict.fromkeys(output_devices))
            self.input_combo["values"] = input_devices
            self.output_combo["values"] = output_devices
            default_input_idx, default_output_idx = sd.default.device
            if input_devices:
                for i, dev in enumerate(input_devices):
                    if dev.startswith(f"{default_input_idx}:"):
                        self.input_combo.current(i)
                        break
                else:
                    self.input_combo.current(0)
            if output_devices:
                for i, dev in enumerate(output_devices):
                    if dev.startswith(f"{default_output_idx}:"):
                        self.output_combo.current(i)
                        break
                else:
                    self.output_combo.current(0)
        except Exception as exc:
            print(f"Error loading audio devices: {exc}")

    def reset_analysis_state(self):
        self.audio_data = None
        self.sr = None
        self.times = None
        self.pitch_hz = None
        self.pitch_hz_for_display = None
        self.cents_centered = None
        self.t_uniform = None
        self.cents_uniform = None
        self.selected_regions = []
        self.lb.delete(0, tk.END)
        self.file_path = ""
        self.df_detailed = None
        self.df_avg = None
        self.df_region = None
        self.df_detailed_nofilter = None
        self.df_smoothed = None
        self.df_smoothed_nofilter = None
        self.df_regularity = None
        self.df_dynamics = None
        self.df_dynamics_phases = None
        self.df_dynamics_series = None

        self.df_integrated = None
        self.df_integrated_series = None
        self.df_integrated_rolling = None
        self.df_user_summary = None
        self.df_user_cycles = None
        self.batch_user_summary_df = pd.DataFrame()
        self.batch_user_cycles_df = pd.DataFrame()

        self.df_profile = None
        self.df_profile_series = None
        self.df_profile_phases = None
        self.df_profile_models = None
        self.df_modulation_shape = None
        self.df_modulation_shape_spectrum = None
        self.df_modulation_shape_rolling = None
        self.df_modulation_shape_waveforms = None
        self.df_source_filter_amfm = None
        self.df_source_filter_amfm_series = None
        self.df_source_filter_amfm_harmonics = None
        self.summary_data = {}
        self.last_fig = None
        self.generated_figures = []
        self.last_output_dir = None
        self.batch_quick_list = []
        self.batch_generated_files = []
        self.alternative_used = False
        self.harmonic_used = None
        self.harmonic_frequency = None
        self.last_praat_adaptive_used = False
        self.last_praat_pitch_floor_hz = np.nan
        self.last_praat_preliminary_median_f0_hz = np.nan
        self.actual_pitch_method.set("praat")
        self.ax.clear()
        self._apply_matplotlib_dark_theme()
        self.ax.set_title("Load Audio File - Spectrogram will appear here")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Frequency (Hz)")
        self.fig.subplots_adjust(left=0.075, right=0.925, top=0.93, bottom=0.20)
        self.canvas.draw_idle()
        self.btn_play.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.DISABLED)
        self.btn_analyze.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)
        self.btn_update_spec.config(state=tk.DISABLED)
        if self.span:
            self.span.disconnect_events()
            self.span = None
        mode_label = "User Mode" if self.user_mode else "Research Mode"
        self.root.title(f"Vibrato Scope - version {APP_VERSION} - {mode_label}")
        self._apply_app_mode_ui()
        self._set_sampen_display_pending()
        self._update_loaded_footer()

    def _default_profile_summary(self):
        return {
            "Research_ModeEnabled": False,
            "Research_ModeNote": "Research profile mode was not run.",

            "Profile_Label": "not_run_research_mode_disabled",
            "Profile_FullVsSteady_Label": "not_available",

            "Profile_PrimaryTrendDescriptor": "not_available",
            "Profile_PrimaryTrendSource": "not_available",
            "Profile_HoETrendLabel": "not_available",
            "Profile_rHETrendLabel": "not_available",
            "Profile_RateTrendLabel": "not_available",
            "Profile_DescriptorBasis": "descriptive_rule_based_trend_no_AIC_BIC_4PL",

            "Profile_OnsetDuration_s": np.nan,
            "Profile_OnsetTransitionDuration_s": np.nan,
            "Profile_FullMeanHoE_cents": np.nan,
            "Profile_SteadyMeanHoE_cents": np.nan,
            "Profile_FullMeanRHE_cents": np.nan,
            "Profile_SteadyMeanRHE_cents": np.nan,
            "Profile_QCFlags": "",

            "Research_HoE_Definition": "",
            "Research_rHE_Definition": "",
        }

    def on_closing(self):
        try:
            self.root.quit()
            self.root.destroy()
        except Exception as exc:
            print(f"Error during closing: {exc}")
        sys.exit(0)

    def _read_fmin_fmax(self):
        try:
            fmin = float(self.fmin.get())
            fmax = float(self.fmax.get())
            if fmin < 0 or fmin >= fmax:
                raise ValueError
            return fmin, fmax
        except Exception:
            raise ValueError("Invalid Fmin/Fmax. Please enter valid numeric bounds.")

    def _octave_guard_enabled(self):
        """Octave guard for pYIN and REAPER (2.1.1, C25) and SFEEDS (2.2.1, C26).

        ``f0_octave_guard=False`` in the analysis options returns the
        contour of the first pass, as before C25.
        """
        return bool(self.analysis_options.get("f0_octave_guard", True))

    def _octave_guard_field(self, key, default=np.nan):
        """Octave-guard outcome of the last pYIN, REAPER or SFEEDS extraction."""
        info = getattr(__import__("pitch"), "LAST_OCTAVE_GUARD_INFO", {})
        if self.actual_pitch_method.get() not in ("yin", "reaper", "sfeeds"):
            return default
        if info.get("tracker") != self.actual_pitch_method.get():
            return default
        return info.get(key, default)

    def _extract_pitch_for_current_method(self, audio_data, sr, file_path, fmin, fmax, allow_fallback=True):
        method = self.pitch_method.get().strip().lower()
        if method == "praat":
            try:
                # VibratoScope 2.1.0: the adaptive two-pass floor is used in
                # both modes.  With the fixed 50 Hz floor, Praat's longer
                # analysis window smoothed the vibrato and underestimated
                # half-extent by 4-6% on synthetic voices (adaptive: about 1%).
                # A fixed floor remains available through the analysis option
                # ``praat_fixed_floor`` for replication of earlier results.
                if not bool(self.analysis_options.get("praat_fixed_floor", False)):
                    times, pitch_hz, praat_info = extract_pitch_with_praat_adaptive(
                        file_path,
                        fmin=fmin,
                        fmax=fmax,
                        floor_factor=0.75,
                        return_info=True,
                    )
                    self.last_praat_adaptive_used = bool(praat_info.get("adaptive_used", False))
                    self.last_praat_pitch_floor_hz = float(praat_info.get("final_floor_hz", fmin))
                    self.last_praat_preliminary_median_f0_hz = float(
                        praat_info.get("preliminary_median_f0_hz", np.nan)
                    )
                else:
                    times, pitch_hz = extract_pitch_with_praat(file_path, fmin=fmin, fmax=fmax)
                    self.last_praat_adaptive_used = False
                    self.last_praat_pitch_floor_hz = float(fmin)
                    self.last_praat_preliminary_median_f0_hz = np.nan
                self.actual_pitch_method.set("praat")
                return times, np.asarray(pitch_hz, dtype=float)
            except Exception as exc:
                print(f"Praat failed: {exc}")
                if not allow_fallback:
                    raise
                try:
                    times, pitch_hz = extract_pitch_with_yin(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
                    self.actual_pitch_method.set("yin")
                    return times, np.asarray(pitch_hz, dtype=float)
                except Exception as exc2:
                    print(f"YIN fallback failed: {exc2}")
                    try:
                        times, pitch_hz = extract_pitch_with_reaper(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
                        self.actual_pitch_method.set("reaper")
                        return times, np.asarray(pitch_hz, dtype=float)
                    except Exception as exc3:
                        print(f"REAPER fallback failed: {exc3}")
                        times, pitch_hz = extract_pitch_with_hps(audio_data, sr, file_path, fmin=fmin, fmax=fmax)
                        self.actual_pitch_method.set("hps")
                        return times, np.asarray(pitch_hz, dtype=float)
        if method == "yin":
            times, pitch_hz = extract_pitch_with_yin(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
            self.actual_pitch_method.set("yin")
            return times, np.asarray(pitch_hz, dtype=float)
        if method == "hps":
            times, pitch_hz = extract_pitch_with_hps(audio_data, sr, file_path, fmin=fmin, fmax=fmax)
            self.actual_pitch_method.set("hps")
            return times, np.asarray(pitch_hz, dtype=float)
        if method == "reaper":
            times, pitch_hz = extract_pitch_with_reaper(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
            self.actual_pitch_method.set("reaper")
            return times, np.asarray(pitch_hz, dtype=float)
        if method == "sfeeds":
            times, pitch_hz = extract_pitch_with_sfeeds(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
            self.actual_pitch_method.set("sfeeds")
            return times, np.asarray(pitch_hz, dtype=float)
        times, pitch_hz = extract_pitch_with_yin(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path, octave_guard=self._octave_guard_enabled())
        self.actual_pitch_method.set("yin")
        return times, np.asarray(pitch_hz, dtype=float)

    def _pitch_time_step_for_current_method(self):
        """Return the configured frame step for the active pitch backend."""
        method = str(self.actual_pitch_method.get()).strip().lower()
        if method in {"praat", "yin"}:
            return 0.005
        if method == "hps":
            return 0.010
        if method == "sfeeds":
            return 0.0033
        return None

    def _repair_pitch_time_axis(self, times, pitch_hz, duration_s=None, force=False):
        """Repair an unusable pitch time axis without stretching valid data.

        Native extractor times are always preserved when they are finite,
        aligned with the pitch vector, and strictly increasing. If repair is
        unavoidable, the function uses the backend frame step and centers the
        reconstructed frame support within the audio duration. It never maps
        frame centers to both audio endpoints with ``linspace``.
        """
        pitch = np.asarray(pitch_hz, dtype=float).ravel()
        t = np.asarray(times, dtype=float).ravel()

        if pitch.size == 0:
            return t

        if duration_s is None:
            try:
                if self.audio_data is not None and self.sr:
                    duration_s = len(self.audio_data) / float(self.sr)
            except Exception:
                duration_s = None

        try:
            duration_s = float(duration_s)
            if not np.isfinite(duration_s) or duration_s <= 0:
                duration_s = None
        except Exception:
            duration_s = None

        valid_native = False
        if not force and t.size == pitch.size:
            finite_t = np.isfinite(t)
            if np.sum(finite_t) >= 2:
                tv = t[finite_t]
                diffs = np.diff(tv)
                valid_native = (
                    np.all(diffs > 0)
                    and np.isfinite(tv[0])
                    and np.isfinite(tv[-1])
                )
                if valid_native and duration_s is not None:
                    span = float(tv[-1] - tv[0])
                    valid_native = (
                        span > 0.25 * duration_s
                        and span < 1.50 * duration_s
                        and tv[0] >= -0.05 * duration_s
                        and tv[-1] <= 1.25 * duration_s
                    )

        if valid_native:
            return t

        step = None
        finite_t = t[np.isfinite(t)] if t.size else np.array([], dtype=float)
        if finite_t.size >= 2:
            diffs = np.diff(finite_t)
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            if diffs.size:
                step = float(np.nanmedian(diffs))

        if step is None or not np.isfinite(step) or step <= 0:
            step = self._pitch_time_step_for_current_method()

        if step is None or not np.isfinite(step) or step <= 0:
            if duration_s is not None:
                step = duration_s / float(max(1, pitch.size))
            else:
                step = 0.01

        support_span = step * float(max(0, pitch.size - 1))
        if duration_s is not None:
            start_time = max(0.0, 0.5 * (duration_s - support_span))
            if start_time + support_span > duration_s + max(1e-9, 0.5 * step):
                start_time = 0.0
        else:
            start_time = 0.0

        print(
            "[WARN] Repairing pitch time axis without endpoint stretching "
            f"(n={pitch.size}, step={step:.6f}s, start={start_time:.6f}s)."
        )
        return start_time + np.arange(pitch.size, dtype=float) * step

    def _prepare_centered_pitch_contour(self, times, pitch_hz, duration_s=None):
        threshold = float(self.analysis_options.get("outlier_threshold", 5.0))

        original_pitch = np.asarray(pitch_hz, dtype=float)
        pitch_hz = filter_pitch_outliers(original_pitch, threshold=threshold, times=times)

        # If the local environment/filtering removes almost all valid Praat
        # points, keep the raw extracted pitch instead of killing the analysis.
        valid_filtered = np.isfinite(pitch_hz) & (pitch_hz > 0)
        if np.sum(valid_filtered) < 2:
            print("[WARN] Filtered pitch contour had too few valid points. Using raw pitch for analysis.")
            pitch_hz = original_pitch.copy()

        times_for_analysis = self._repair_pitch_time_axis(
            times,
            pitch_hz,
            duration_s=duration_s,
            force=False,
        )

        cents = convert_to_cents(pitch_hz)
        cents_centered = remove_mean_or_median(cents, use_median=True)

        t_uniform, cents_uniform = resample_to_uniform_time(
            times_for_analysis,
            cents_centered,
            new_sr=100,
            method=self.analysis_options.get("resample_method", "linear"),
        )

        # Last fallback: force a clean audio-duration-based time axis.
        if t_uniform is None or cents_uniform is None or len(t_uniform) < 2:
            times_for_analysis = self._repair_pitch_time_axis(
                times,
                pitch_hz,
                duration_s=duration_s,
                force=True,
            )

            t_uniform, cents_uniform = resample_to_uniform_time(
                times_for_analysis,
                cents_centered,
                new_sr=100,
                method=self.analysis_options.get("resample_method", "linear"),
            )

        return pitch_hz, cents_centered, t_uniform, cents_uniform

    def _safe_sampen(self, series, label="series"):
        series = np.asarray(series, dtype=float)
        series = series[np.isfinite(series)]
        if len(series) >= 5 and np.nanstd(series) > 0:
            norm = (series - np.nanmean(series)) / np.nanstd(series)
            m = int(float(self.sampen_m.get()))
            r = float(self.sampen_r.get())
            value = sample_entropy(norm, m=m, r=r, distance=self.sampen_distance.get())
            return value
        return np.nan

    def _default_regularity_summary(self):
        return {
            "Regularity_MeanF0_Hz": np.nan,
            "Regularity_NumCycles": np.nan,
            "Regularity_MeanRate_Hz": np.nan,
            "Regularity_MeanExtent_cents": np.nan,
            "Regularity_Jitter_Local_%": np.nan,
            "Regularity_Shimmer_Local_%": np.nan,
            "Regularity_CV_Rate_%": np.nan,
            "Regularity_CV_Extent_%": np.nan,
            "Regularity_SampEn": np.nan,
            "Regularity_DET": np.nan,
            "Regularity_L": np.nan,
            "Regularity_RR": np.nan,
            "Regularity_Epsilon": np.nan,
            "Regularity_Index": np.nan,
            "Regularity_Label": "Not available",
            "Regularity_Reliability": "not_available",
        }

    def _default_dynamics_summary(self):
        return {
            "Dynamics_ExcerptKind": "uncertain_excerpt",
            "Dynamics_OnsetPresent": False,
            "Dynamics_OffsetPresent": False,
            "Dynamics_BoundaryCaution": "",
            "Dynamics_OnsetCandidateTime_s": np.nan,
            "Dynamics_ReleaseCandidateTime_s": np.nan,
            "Dynamics_VibratoEmergenceTime_s": np.nan,
            "Dynamics_OnsetStabilizationTime_s": np.nan,
            "Dynamics_SteadyStart_s": np.nan,
            "Dynamics_SteadyEnd_s": np.nan,
            "Dynamics_ReleaseStart_s": np.nan,
            "Dynamics_ReleaseEnd_s": np.nan,
            "Dynamics_ReleaseDestabilizationTime_s": np.nan,
            "Dynamics_StableMeanRate_Hz": np.nan,
            "Dynamics_StableMeanExtent_cents": np.nan,
            "Dynamics_StableCVRate_%": np.nan,
            "Dynamics_StableCVExtent_%": np.nan,
            "Dynamics_StableRateSD_Hz": np.nan,
            "Dynamics_StableExtentSD_cents": np.nan,
            "Dynamics_DriftRate_cents_per_s": np.nan,
            "Dynamics_FragmentationIndex": np.nan,
            "Dynamics_StabilityIndex": np.nan,
            "Dynamics_DynamicRangeExtent_cents": np.nan,
            "Dynamics_DynamicRangeRate_Hz": np.nan,

            # NEW RFC PLACEHOLDERS
            "Dynamics_StableMeanAbsRFC_cents_per_s": np.nan,
            "Dynamics_StablePeakAbsRFC_cents_per_s": np.nan,
            "Dynamics_StableCVRFC_%": np.nan,
            "Dynamics_StableRiseMeanRFC_cents_per_s": np.nan,
            "Dynamics_StableFallMeanRFC_cents_per_s": np.nan,
            "Dynamics_StableRFCSymmetry_%": np.nan,

            "Dynamics_Label": "undetermined_dynamic_profile",
            "Dynamics_AmplitudeCoupling_r": np.nan,
            "Dynamics_AmplitudeCouplingLag_s": np.nan,
            "Dynamics_AmplitudeCouplingLabel": "not_available",
            "Dynamics_Feedback": "",
            "Dynamics_TechnicalNotes": "",
        }

    def _default_integrated_summary(self):
        return {
            "Integrated_Duration_s": np.nan,
            "Integrated_ExcerptKind": "uncertain",
            "Integrated_ReliabilityLabel": "not_available",
            "Integrated_Label": "not_available",
            "Integrated_RegularityIndex": np.nan,

            # Explicit two-level integrated output
            "Integrated_CoreFMRegularityIndex": np.nan,
            "Integrated_CoreFMUncappedIndex": np.nan,
            "Integrated_CoreFMLabel": "not_available",
            "Integrated_CoreFMScoreAdjustmentNote": "",
            "Integrated_DefinitionsVersion": '',
            "Integrated_VibratoDetected": False,
            "Integrated_CoreFMThreeComponentIndex": np.nan,
            "Integrated_CoreFMNote": '',
            "Integrated_DynamicStabilityCVRate_%": np.nan,
            "Integrated_DynamicStabilityCVExtent_%": np.nan,
            "Integrated_TotalCVRate_%": np.nan,
            "Integrated_TotalCVExtent_%": np.nan,
            "Integrated_RateTrendRange_%": np.nan,
            "Integrated_ExtentTrendRange_%": np.nan,
            "Integrated_AMComponentSD_dB": np.nan,
            "Integrated_AMMeasurable": False,
            "Integrated_RegionsTotal": 0,
            "Integrated_RegionsScored": 0,
            "Integrated_ScoredDuration_s": np.nan,

            "Integrated_ExtendedVibratoOrganizationIndex": np.nan,
            "Integrated_ExtendedVibratoOrganizationUncappedIndex": np.nan,
            "Integrated_ExtendedVibratoOrganizationLabel": "not_available",
            "Integrated_ExtendedVibratoOrganizationScoreAdjustmentNote": "",

            "Integrated_Component_DynamicStability": np.nan,
            "Integrated_Component_NonlinearRegularity": np.nan,
            "Integrated_Component_PhaseContinuity": np.nan,
            "Integrated_Component_ExcursionBalance": np.nan,
            "Integrated_Component_AMFMPhaseLocking": np.nan,
            "Integrated_Component_RollingConsistency": np.nan,

            "Integrated_StabilityIndex": np.nan,
            "Integrated_FragmentationIndex": np.nan,
            "Integrated_StableMeanRate_Hz": np.nan,
            "Integrated_StableMeanExtent_cents": np.nan,
            "Integrated_StableCVRate_%": np.nan,
            "Integrated_StableCVExtent_%": np.nan,
            "Integrated_StableCVRFC_%": np.nan,
            "Integrated_StableRFCSymmetry_%": np.nan,

            "Integrated_InitialPolarity": "not_available",
            "Integrated_InitialPhase_rad": np.nan,
            "Integrated_InitialPhase_degrees": np.nan,
            "Integrated_PhaseContinuityIndex": np.nan,
            "Integrated_PhaseSlipCount": 0,
            "Integrated_PhaseSlipRate_per_s": np.nan,
            "Integrated_PhaseSlipFraction": np.nan,

            "Integrated_UpperExcursionMean_cents": np.nan,
            "Integrated_LowerExcursionMean_cents": np.nan,
            "Integrated_ExcursionAsymmetry_%": np.nan,
            "Integrated_ExcursionBalanceLabel": "not_available",

            "Integrated_AmplitudeCoupling_r": np.nan,
            "Integrated_AmplitudeCouplingLag_s": np.nan,
            "Integrated_AmplitudeCouplingLabel": "not_available",
            "Integrated_AMFMPhaseLag_rad": np.nan,
            "Integrated_AMFMPhaseLag_degrees": np.nan,
            "Integrated_AMFMPhaseLockingValue": np.nan,
            "Integrated_AMFMPhaseStabilityLabel": "not_available",

            "Integrated_NonlinearRegularityIndex": np.nan,
            "Integrated_SampleEntropy": np.nan,
            "Integrated_Determinism": np.nan,
            "Integrated_LineLength": np.nan,
            "Integrated_NonlinearCVRate_%": np.nan,
            "Integrated_NonlinearCVExtent_%": np.nan,
            "Integrated_NonlinearJitterLocal_%": np.nan,
            "Integrated_NonlinearShimmerLocal_%": np.nan,

            "Integrated_RollingMeanInstabilityIndex": np.nan,
            "Integrated_RollingPeakInstabilityIndex": np.nan,
            "Integrated_RollingMeanConsistencyIndex": np.nan,
            "Integrated_RollingRateDrift_Hz_per_s": np.nan,
            "Integrated_RollingExtentDrift_cents_per_s": np.nan,
            "Integrated_RollingWindow_s": np.nan,
            "Integrated_RollingStep_s": np.nan,

            "Integrated_Feedback": "",
            "Integrated_Notes": "",
        }

    def _extract_selected_region_track(self, times, values, selected_regions):
        times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
        if times.size == 0 or values.size == 0:
            return np.array([], dtype=float), np.array([], dtype=float)
        if not selected_regions:
            valid = np.isfinite(times) & np.isfinite(values)
            t = times[valid]
            v = values[valid]
            if t.size == 0:
                return np.array([], dtype=float), np.array([], dtype=float)
            return t - t[0], v
        out_t = []
        out_v = []
        cursor = 0.0
        gap = 0.01
        for t_start, t_end in sorted(selected_regions, key=lambda x: x[0]):
            mask = (times >= t_start) & (times <= t_end) & np.isfinite(times) & np.isfinite(values)
            if np.sum(mask) < 2:
                cursor = float(cursor + (float(t_end) - float(t_start)))
                continue
            t_seg = times[mask]
            v_seg = values[mask]
            order = np.argsort(t_seg)
            t_seg = t_seg[order]
            v_seg = v_seg[order]
            t_seg = t_seg - float(t_start) + cursor
            out_t.append(t_seg)
            out_v.append(v_seg)
            dt = np.nanmedian(np.diff(t_seg)) if len(t_seg) > 1 else gap
            if not np.isfinite(dt) or dt <= 0:
                dt = gap
            cursor = float(cursor + (float(t_end) - float(t_start)))
        if not out_t:
            return np.array([], dtype=float), np.array([], dtype=float)
        return np.concatenate(out_t), np.concatenate(out_v)

    def _selected_region_time_offset(self, times, values, selected_regions):
        """Audio time (s, from the first sample of the selected audio) of time 0
        of the track returned by _extract_selected_region_track (2.2.0)."""
        if selected_regions:
            return 0.0
        times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
        valid = np.isfinite(times) & np.isfinite(values)
        return float(times[valid][0]) if np.any(valid) else 0.0

    def _extract_selected_audio_signal(self, audio_data, sr, selected_regions):
        if audio_data is None or sr is None:
            return None
        y = np.asarray(audio_data, dtype=float)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if not selected_regions:
            return y
        segments = []
        n = len(y)
        for t_start, t_end in sorted(selected_regions, key=lambda x: x[0]):
            s0 = max(0, int(round(t_start * sr)))
            s1 = min(n, int(round(t_end * sr)))
            if s1 > s0:
                segments.append(y[s0:s1])
        if not segments:
            return None
        return np.concatenate(segments)

    def _apply_full_cycle_summary(self, summary_data, analysis_options, paths):
        """Add complete-cycle measures and make them the primary rate (2.1.0).

        Half-cycle rate (1 / (2 x half-cycle duration)) is biased upward and its
        variability is inflated when rise and fall durations differ, even for a
        perfectly periodic contour. The complete-cycle rate (reciprocal
        duration between same-kind extrema) is unbiased for periodic shapes.
        The half-cycle values remain available as HalfCycle_* fields, and
        analysis_options['primary_rate_definition'] = 'full_cycle' (2.1.x) or 'half_cycle' restores
        the 2.0.x primary fields.
        """
        full = list(getattr(self, "full_cycle_windows", []) or [])
        fc = summarize_full_cycles(full)
        summary_data.update(fc)
        contour = getattr(self, "_full_cycle_contour", None)
        if contour is not None and full:
            try:
                summary_data.update(shape_codebook(contour[0], contour[1], full))
            except Exception as exc:
                print(f"[WARN] Shape codebook failed: {exc}")
        summary_data["HalfCycle_Mean_Rate_Hz"] = summary_data.get("mean_rate_unsmoothed", np.nan)
        summary_data["HalfCycle_SD_Rate_Hz"] = summary_data.get("stdev_rate_unsmoothed", np.nan)
        summary_data["HalfCycle_Median_Rate_Hz"] = summary_data.get("median_rate_unsmoothed", np.nan)
        summary_data["HalfCycle_CV_Rate_%"] = summary_data.get("Global_CV_Rate_%", np.nan)

        regions = list(getattr(self, "cycle_model_regions", []) or [])
        summary_data["CycleModel"] = "lowpass20_chord_midpoint (2.2.0)" if regions else "detection (2.0.x)"
        summary_data["CycleModel_ShapePreserved_Regions"] = int(sum(1 for r in regions if r.get("preserve_shape")))
        summary_data["CycleModel_Regions"] = int(len(regions))
        summary_data["CycleModel_Rejected_HalfCycles"] = int(sum(int(r.get("n_rejected_half_cycles", 0)) for r in regions))
        summary_data["CycleModel_Split_Extrema"] = int(sum(int(r.get("n_split_extrema", 0)) for r in regions))

        # 2.2.0: the primary rate is the reciprocal of the mean period of the
        # complete cycles ("mean_period", cycles per second). The mean of the
        # per-cycle rates ("full_cycle", primary in 2.1.x) exceeds it by about
        # the squared CV when the periods vary; it stays in FullCycle_Rate_Hz.
        primary = str(analysis_options.get("primary_rate_definition", "mean_period")).strip().lower()
        summary_data["PrimaryRateDefinition"] = primary
        if primary in ("full_cycle", "mean_period") and fc.get("FullCycle_Windows", 0) >= 2:
            rates = np.array([c["rate_hz"] for c in full], dtype=float)
            rates = rates[np.isfinite(rates)]
            summary_data["mean_rate_unsmoothed"] = fc["FullCycle_Rate_FromMeanPeriod_Hz"] if primary == "mean_period" else fc["FullCycle_Rate_Hz"]
            summary_data["stdev_rate_unsmoothed"] = fc["FullCycle_Rate_SD_Hz"]
            summary_data["median_rate_unsmoothed"] = float(np.median(rates)) if rates.size else np.nan
            summary_data["Global_CV_Rate_%"] = fc["FullCycle_Rate_CV_percent"]

        if full and paths and paths.get("full_cycles_csv"):
            try:
                pd.DataFrame(full).to_csv(paths["full_cycles_csv"], index=False)
            except Exception as exc:
                print(f"[WARN] Could not save full-cycle table: {exc}")

    def _collect_full_cycles(self, filtered_params, contour_times, contour_cents, all_idx, t_start, t_end, file_name):
        """Complete-cycle windows for one region (web 0.9.9 cycle model)."""
        try:
            region_full = full_cycle_measurements(
                half_cycles_from_params(filtered_params), contour_times, contour_cents
            )
        except Exception as exc:
            print(f"[WARN] Full-cycle measurement failed: {exc}")
            region_full = []
        for c in region_full:
            c["File_Name"] = file_name
            c["Region_Start"] = t_start
            c["Region_End"] = t_end
        if not hasattr(self, "full_cycle_windows"):
            self.full_cycle_windows = []
        if not hasattr(self, "cycle_model_regions"):
            self.cycle_model_regions = []
        self.full_cycle_windows.extend(region_full)
        self._full_cycle_contour = (contour_times, contour_cents)
        info = getattr(all_idx, "cycle_model_info", None)
        if isinstance(info, dict):
            self.cycle_model_regions.append(dict(info))
        return region_full

    def _compute_region_stats(self, df_region_cycles, region_pitch_hz, t_start, t_end, file_name):
        if df_region_cycles.empty:
            return None
        rate = 1.0 / (2.0 * df_region_cycles["cycle_time"])
        avg_rate = float(np.nanmean(rate)) if len(rate) else np.nan
        std_rate = float(np.nanstd(rate, ddof=1)) if len(rate) > 1 else np.nan
        median_rate = float(np.nanmedian(rate)) if len(rate) else np.nan
        avg_extent = float(np.nanmean(df_region_cycles["half_extent_cents"])) if len(df_region_cycles) else np.nan
        std_extent = float(np.nanstd(df_region_cycles["half_extent_cents"], ddof=1)) if len(df_region_cycles) > 1 else np.nan
        median_extent = float(np.nanmedian(df_region_cycles["half_extent_cents"])) if len(df_region_cycles) else np.nan
        avg_rfc = float(np.nanmean(df_region_cycles.get("rfc_cents_per_s", np.nan))) if len(df_region_cycles) else np.nan
        std_rfc = float(np.nanstd(df_region_cycles.get("rfc_cents_per_s", np.nan), ddof=1)) if len(df_region_cycles) > 1 else np.nan
        median_rfc = float(np.nanmedian(df_region_cycles.get("rfc_cents_per_s", np.nan))) if len(df_region_cycles) else np.nan
        mean_cycle_time = float(np.nanmean(df_region_cycles["cycle_time"])) if len(df_region_cycles) else np.nan
        _g = analyze_vibrato(
            df_region_cycles["cycle_time"].values, df_region_cycles["half_extent_cents"].values,
            start_times=df_region_cycles["extrema_time_1_s"].values if "extrema_time_1_s" in df_region_cycles else None)
        jitter = _g.get("jitter", np.nan)
        cv_rate = float((np.nanstd(rate, ddof=1) / np.nanmean(rate)) * 100.0) if len(rate) > 1 and np.nanmean(rate) != 0 else np.nan
        cv_extent = float((np.nanstd(df_region_cycles["half_extent_cents"], ddof=1) / np.nanmean(df_region_cycles["half_extent_cents"])) * 100.0) if len(df_region_cycles) > 1 and np.nanmean(df_region_cycles["half_extent_cents"]) != 0 else np.nan
        avg_f0 = float(np.nanmean(region_pitch_hz)) if region_pitch_hz is not None and np.any(np.isfinite(region_pitch_hz)) else np.nan
        min_f0 = float(np.nanmin(region_pitch_hz)) if region_pitch_hz is not None and np.any(np.isfinite(region_pitch_hz)) else np.nan
        max_f0 = float(np.nanmax(region_pitch_hz)) if region_pitch_hz is not None and np.any(np.isfinite(region_pitch_hz)) else np.nan
        return {
            "Region_Start": t_start,
            "Region_End": t_end,
            "Num_Cycles": int(len(df_region_cycles)),
            "Avg_Rate_Hz": avg_rate,
            "StDev_Rate_Hz": std_rate,
            "Median_Rate_Hz": median_rate,
            "Avg_Extent_cents": avg_extent,
            "StDev_Extent_cents": std_extent,
            "Median_Extent_cents": median_extent,
            "Avg_RFC_cents_per_s": avg_rfc,
            "StDev_RFC_cents_per_s": std_rfc,
            "Median_RFC_cents_per_s": median_rfc,
            # 2.2.0: 'Jitter' is a cycle-to-cycle jitter of same-kind extrema
            # (a fraction). The former value (CV of half-cycle durations) is
            # CV_HalfCycleDuration_%.
            "Jitter": jitter,
            "CV_HalfCycleDuration_%": _g.get("cv_cycle_time_percent", np.nan),
            "CV_Rate_%": cv_rate,
            "CV_Extent_%": cv_extent,
            "Avg_F0_Hz": avg_f0,
            "Min_F0_Hz": min_f0,
            "Max_F0_Hz": max_f0,
            "File_Name": file_name,
        }

    def _make_quick_summary_row(self, summary_data, df_detailed, file_path, duration_s):
        """
        Main research-ready one-row-per-file summary.

        This table is intentionally wide. It keeps the main numeric outputs plus
        short categorical labels, but excludes long narrative text fields.
        """
        extent_vals = (
            df_detailed["half_extent_cents"].dropna().values
            if df_detailed is not None and not df_detailed.empty and "half_extent_cents" in df_detailed.columns
            else np.array([])
        )
        num_cycles = int(extent_vals.size)
        median_half_extent = float(np.nanmedian(extent_vals)) if num_cycles > 0 else np.nan
        has_vibrato = bool(num_cycles >= 3 and np.isfinite(median_half_extent) and median_half_extent >= 5.0)

        row = {
            "File_Name": os.path.basename(file_path),
            "Duration_s": duration_s,
            "HasVibrato": has_vibrato,
            "NumCycles": num_cycles,

            # Core analysis settings / labels
            "PitchMethod": summary_data.get("PitchMethod", "N/A"),
            "HarmonicUsed": summary_data.get("HarmonicUsed", "Fundamental"),
            "HarmonicFrequency_Hz": summary_data.get("HarmonicFrequency", np.nan),
            "ExtentMode": summary_data.get("ExtentMode", "HOE"),
            "ExtentSource": summary_data.get("ExtentSource", "raw"),
            "ResampleMethod": summary_data.get("ResampleMethod", "linear"),
            "SampEn_Target": summary_data.get("SampEn_Target", ""),
            "SampEn_Distance": summary_data.get("SampEn_Distance", ""),

            # Pitch / vibrato means
            "MeanF0_Hz": summary_data.get("mean_pitch_hz", np.nan),
            "MinF0_Hz": summary_data.get("min_pitch_hz", np.nan),
            "MaxF0_Hz": summary_data.get("max_pitch_hz", np.nan),

            "VibratoRate_Hz": summary_data.get("mean_rate_unsmoothed", np.nan),
            "VibratoHalfExtent_cents": summary_data.get("mean_extent_unsmoothed", np.nan),
            "VibratoRFC_cents_per_s": summary_data.get("mean_rfc_unsmoothed", np.nan),

            "VibratoRate_Smoothed_Hz": summary_data.get("mean_rate_smooth", np.nan),
            "VibratoHalfExtent_Smoothed_cents": summary_data.get("mean_extent_smooth", np.nan),
            "VibratoRFC_Smoothed_cents_per_s": summary_data.get("mean_rfc_smooth", np.nan),

            "StDevRate_Hz": summary_data.get("stdev_rate_unsmoothed", np.nan),
            "StDevHalfExtent_cents": summary_data.get("stdev_extent_unsmoothed", np.nan),
            "MedianRate_Hz": summary_data.get("median_rate_unsmoothed", np.nan),
            "MedianHalfExtent_cents": summary_data.get("median_extent_unsmoothed", np.nan),

            "Global_Jitter": summary_data.get("Global_Jitter", np.nan),
            "Global_CV_Rate_%": summary_data.get("Global_CV_Rate_%", np.nan),
            "Global_CV_HalfExtent_%": summary_data.get("Global_CV_Extent_%", np.nan),

            # Complete-cycle model (2.1.0; port of VibratoScope Web 0.9.9)
            "PrimaryRateDefinition": summary_data.get("PrimaryRateDefinition", "half_cycle"),
            "CycleModel": summary_data.get("CycleModel", ""),
            "CycleModel_ShapePreserved_Regions": summary_data.get("CycleModel_ShapePreserved_Regions", np.nan),
            "FullCycle_Windows": summary_data.get("FullCycle_Windows", np.nan),
            "FullCycle_Rate_Hz": summary_data.get("FullCycle_Rate_Hz", np.nan),
            "FullCycle_Rate_FromMeanPeriod_Hz": summary_data.get("FullCycle_Rate_FromMeanPeriod_Hz", np.nan),
            "FullCycle_Rate_CV_%": summary_data.get("FullCycle_Rate_CV_percent", np.nan),
            "FullCycle_HalfExtent_cents": summary_data.get("FullCycle_HalfExtent_cents", np.nan),
            "FullCycle_HalfExtent_CV_%": summary_data.get("FullCycle_HalfExtent_CV_percent", np.nan),
            "FullCycle_Period_Jitter_SameAnchor_%": summary_data.get("FullCycle_Period_Jitter_SameAnchor_percent", np.nan),
            "FullCycle_Extent_Shimmer_SameAnchor_%": summary_data.get("FullCycle_Extent_Shimmer_SameAnchor_percent", np.nan),
            "HalfCycle_Mean_Rate_Hz": summary_data.get("HalfCycle_Mean_Rate_Hz", np.nan),
            "HalfCycle_CV_Rate_%": summary_data.get("HalfCycle_CV_Rate_%", np.nan),
            "CV_HalfCycleDuration_%": summary_data.get("CV_HalfCycleDuration_%", np.nan),
            "Shape_Upper_Extent_cents": summary_data.get("Shape_Upper_Extent_cents", np.nan),
            "Shape_Lower_Extent_cents": summary_data.get("Shape_Lower_Extent_cents", np.nan),
            "Shape_Amplitude_Asymmetry_%": summary_data.get("Shape_Amplitude_Asymmetry_percent", np.nan),
            "Shape_Duration_Asymmetry_%": summary_data.get("Shape_Duration_Asymmetry_percent", np.nan),
            "Shape_Contour_Skewness": summary_data.get("Shape_Contour_Skewness", np.nan),
            "Shape_Cycle_MAD_cents": summary_data.get("Shape_Cycle_MAD_cents", np.nan),
            "F0NoiseFloor_SD_cents": summary_data.get("F0NoiseFloor_SD_cents", np.nan),
            "F0NoiseFloor_Ratio_to_HalfExtent_%": summary_data.get("F0NoiseFloor_Ratio_to_HalfExtent_%", np.nan),
            "F0NoiseFloor_Level": summary_data.get("F0NoiseFloor_Level", "unavailable"),
            "Shape_Codebook_Pattern": summary_data.get("Shape_Codebook_Pattern", ""),
            "Shape_Codebook_K1_Error_%": summary_data.get("Shape_Codebook_K1_Error_percent", np.nan),
            "Shape_Codebook_K2_Gain_%": summary_data.get("Shape_Codebook_K2_Gain_percent", np.nan),
            "Shape_Codebook_K2_Transition_Entropy_bits": summary_data.get("Shape_Codebook_K2_Transition_Entropy_bits", np.nan),
            "CoreFM_Web099": summary_data.get("CoreFM_Web099", np.nan),
            "CoreFM_Web099_Label": summary_data.get("CoreFM_Web099_Label", "not available"),
            "CoreFM_Web099_DynamicStability": summary_data.get("CoreFM_Web099_DynamicStability", np.nan),
            "CoreFM_Web099_NonlinearRegularity": summary_data.get("CoreFM_Web099_NonlinearRegularity", np.nan),
            "CoreFM_Web099_PhaseContinuity": summary_data.get("CoreFM_Web099_PhaseContinuity", np.nan),
            "CoreFM_Web099_RollingConsistency": summary_data.get("CoreFM_Web099_RollingConsistency", np.nan),
            "CoreFM_Web099_SampEn_Excess": summary_data.get("CoreFM_Web099_SampEn_Excess", np.nan),
            "CoreFM_Web099_SampEn_Observed": summary_data.get("CoreFM_Web099_SampEn_Observed", np.nan),
            "CoreFM_Web099_SampEn_Reference": summary_data.get("CoreFM_Web099_SampEn_Reference", np.nan),
            "CoreFM_Web099_Fragmentation": summary_data.get("CoreFM_Web099_Fragmentation", np.nan),
            "CoreFM_Web099_Cycles": summary_data.get("CoreFM_Web099_Cycles", 0),
            "CoreFM_Web099_PhaseSlipCount": summary_data.get("CoreFM_Web099_PhaseSlipCount", 0),
            "CoreFM_Web099_RegionsTotal": summary_data.get("CoreFM_Web099_RegionsTotal", 0),
            "CoreFM_Web099_RegionsScored": summary_data.get("CoreFM_Web099_RegionsScored", 0),
            "CoreFM_Web099_Note": summary_data.get("CoreFM_Web099_Note", ''),
            "CoreFM_Web099_DefinitionsVersion": summary_data.get("CoreFM_Web099_DefinitionsVersion", ''),
            # Experimental (2.2.0): cycle-to-cycle periodicity (Research Mode only).
            **({} if self.user_mode else {
                _k: summary_data.get(_k, _v) for _k, _v in periodicity_empty_dict().items()
            }),

            "CV_Rate_Filtered_%": summary_data.get("CV_Rate_Filtered_%", np.nan),
            "CV_Rate_NoFilter_%": summary_data.get("CV_Rate_NoFilter_%", np.nan),
            "CV_HalfExtent_Filtered_%": summary_data.get("CV_Extent_Filtered_%", np.nan),
            "CV_HalfExtent_NoFilter_%": summary_data.get("CV_Extent_NoFilter_%", np.nan),

            "SampEn_Rate_Filtered": summary_data.get("SampEn_Rate_Filtered", np.nan),
            "SampEn_HalfExtent_Filtered": summary_data.get("SampEn_Extent_Filtered", np.nan),
            "SampEn_CycleTime_Filtered": summary_data.get("SampEn_CycleTime_Filtered", np.nan),
            "SampEn_Rate_NoFilter": summary_data.get("SampEn_Rate_NoFilter", np.nan),
            "SampEn_HalfExtent_NoFilter": summary_data.get("SampEn_Extent_NoFilter", np.nan),
            "SampEn_CycleTime_NoFilter": summary_data.get("SampEn_CycleTime_NoFilter", np.nan),
            "SampEn_SelectedValue": summary_data.get("Selected_SampEn_Value", np.nan),

            # Regularity aliases with "half extent" wording
            "Regularity_Index": summary_data.get("Regularity_Index", np.nan),
            "Regularity_Label": summary_data.get("Regularity_Label", "Not available"),
            "Regularity_Reliability": summary_data.get("Regularity_Reliability", "not_available"),
            "Regularity_MeanF0_Hz": summary_data.get("Regularity_MeanF0_Hz", np.nan),
            "Regularity_NumCycles": summary_data.get("Regularity_NumCycles", np.nan),
            "Regularity_MeanRate_Hz": summary_data.get("Regularity_MeanRate_Hz", np.nan),
            "Regularity_MeanHalfExtent_cents": summary_data.get("Regularity_MeanExtent_cents", np.nan),
            "Regularity_Jitter_Local_%": summary_data.get("Regularity_Jitter_Local_%", np.nan),
            "Regularity_Shimmer_Local_%": summary_data.get("Regularity_Shimmer_Local_%", np.nan),
            "Regularity_CV_Rate_%": summary_data.get("Regularity_CV_Rate_%", np.nan),
            "Regularity_CV_HalfExtent_%": summary_data.get("Regularity_CV_Extent_%", np.nan),
            "Regularity_SampEn": summary_data.get("Regularity_SampEn", np.nan),
            "Regularity_DET": summary_data.get("Regularity_DET", np.nan),
            "Regularity_L": summary_data.get("Regularity_L", np.nan),
            "Regularity_RR": summary_data.get("Regularity_RR", np.nan),
            "Regularity_Epsilon": summary_data.get("Regularity_Epsilon", np.nan),

            # Dynamics
            "Dynamics_Label": summary_data.get("Dynamics_Label", "undetermined_dynamic_profile"),
            "Dynamics_ExcerptKind": summary_data.get("Dynamics_ExcerptKind", "uncertain_excerpt"),
            "Dynamics_OnsetPresent": summary_data.get("Dynamics_OnsetPresent", False),
            "Dynamics_OffsetPresent": summary_data.get("Dynamics_OffsetPresent", False),
            "Dynamics_OnsetCandidateTime_s": summary_data.get("Dynamics_OnsetCandidateTime_s", np.nan),
            "Dynamics_ReleaseCandidateTime_s": summary_data.get("Dynamics_ReleaseCandidateTime_s", np.nan),
            "Dynamics_VibratoEmergenceTime_s": summary_data.get("Dynamics_VibratoEmergenceTime_s", np.nan),
            "Dynamics_OnsetStabilizationTime_s": summary_data.get("Dynamics_OnsetStabilizationTime_s", np.nan),
            "Dynamics_SteadyStart_s": summary_data.get("Dynamics_SteadyStart_s", np.nan),
            "Dynamics_SteadyEnd_s": summary_data.get("Dynamics_SteadyEnd_s", np.nan),
            "Dynamics_ReleaseStart_s": summary_data.get("Dynamics_ReleaseStart_s", np.nan),
            "Dynamics_ReleaseEnd_s": summary_data.get("Dynamics_ReleaseEnd_s", np.nan),
            "Dynamics_ReleaseDestabilizationTime_s": summary_data.get("Dynamics_ReleaseDestabilizationTime_s", np.nan),
            "Dynamics_StableMeanRate_Hz": summary_data.get("Dynamics_StableMeanRate_Hz", np.nan),
            "Dynamics_StableMeanHalfExtent_cents": summary_data.get("Dynamics_StableMeanExtent_cents", np.nan),
            "Dynamics_StableCVRate_%": summary_data.get("Dynamics_StableCVRate_%", np.nan),
            "Dynamics_StableCVHalfExtent_%": summary_data.get("Dynamics_StableCVExtent_%", np.nan),
            "Dynamics_StableRateSD_Hz": summary_data.get("Dynamics_StableRateSD_Hz", np.nan),
            "Dynamics_StableHalfExtentSD_cents": summary_data.get("Dynamics_StableExtentSD_cents", np.nan),
            "Dynamics_DriftRate_cents_per_s": summary_data.get("Dynamics_DriftRate_cents_per_s", np.nan),
            "Dynamics_FragmentationIndex": summary_data.get("Dynamics_FragmentationIndex", np.nan),
            "Dynamics_StabilityIndex": summary_data.get("Dynamics_StabilityIndex", np.nan),
            "Dynamics_DynamicRangeHalfExtent_cents": summary_data.get("Dynamics_DynamicRangeExtent_cents", np.nan),
            "Dynamics_DynamicRangeRate_Hz": summary_data.get("Dynamics_DynamicRangeRate_Hz", np.nan),
            "Dynamics_StableMeanAbsRFC_cents_per_s": summary_data.get("Dynamics_StableMeanAbsRFC_cents_per_s", np.nan),
            "Dynamics_StablePeakAbsRFC_cents_per_s": summary_data.get("Dynamics_StablePeakAbsRFC_cents_per_s", np.nan),
            "Dynamics_StableCVRFC_%": summary_data.get("Dynamics_StableCVRFC_%", np.nan),
            "Dynamics_StableRiseMeanRFC_cents_per_s": summary_data.get("Dynamics_StableRiseMeanRFC_cents_per_s",
                                                                       np.nan),
            "Dynamics_StableFallMeanRFC_cents_per_s": summary_data.get("Dynamics_StableFallMeanRFC_cents_per_s",
                                                                       np.nan),
            "Dynamics_StableRFCSymmetry_%": summary_data.get("Dynamics_StableRFCSymmetry_%", np.nan),
            "Dynamics_AmplitudeCoupling_r": summary_data.get("Dynamics_AmplitudeCoupling_r", np.nan),
            "Dynamics_AmplitudeCouplingLag_s": summary_data.get("Dynamics_AmplitudeCouplingLag_s", np.nan),
            "Dynamics_AmplitudeCouplingLabel": summary_data.get("Dynamics_AmplitudeCouplingLabel", "not_available"),

            # Integrated regularity
            "Integrated_RegularityIndex": summary_data.get("Integrated_RegularityIndex", np.nan),
            "Integrated_Label": summary_data.get("Integrated_Label", "not_available"),
            "Integrated_ReliabilityLabel": summary_data.get("Integrated_ReliabilityLabel", "not_available"),
            "Integrated_ExcerptKind": summary_data.get("Integrated_ExcerptKind", "uncertain"),

            # Explicit two-level integrated output
            "Integrated_CoreFMRegularityIndex": summary_data.get("Integrated_CoreFMRegularityIndex", np.nan),
            "Integrated_CoreFMLabel": summary_data.get("Integrated_CoreFMLabel", "not_available"),
            "Integrated_CoreFMUncappedIndex": summary_data.get("Integrated_CoreFMUncappedIndex", np.nan),
            "Integrated_CoreFMScoreAdjustmentNote": summary_data.get("Integrated_CoreFMScoreAdjustmentNote", ""),
            "Integrated_DefinitionsVersion": summary_data.get("Integrated_DefinitionsVersion", ''),
            "Integrated_VibratoDetected": summary_data.get("Integrated_VibratoDetected", False),
            "Integrated_CoreFMThreeComponentIndex": summary_data.get("Integrated_CoreFMThreeComponentIndex", np.nan),
            "Integrated_CoreFMNote": summary_data.get("Integrated_CoreFMNote", ''),
            "Integrated_DynamicStabilityCVRate_%": summary_data.get("Integrated_DynamicStabilityCVRate_%", np.nan),
            "Integrated_DynamicStabilityCVExtent_%": summary_data.get("Integrated_DynamicStabilityCVExtent_%", np.nan),
            "Integrated_TotalCVRate_%": summary_data.get("Integrated_TotalCVRate_%", np.nan),
            "Integrated_TotalCVExtent_%": summary_data.get("Integrated_TotalCVExtent_%", np.nan),
            "Integrated_RateTrendRange_%": summary_data.get("Integrated_RateTrendRange_%", np.nan),
            "Integrated_ExtentTrendRange_%": summary_data.get("Integrated_ExtentTrendRange_%", np.nan),
            "Integrated_AMComponentSD_dB": summary_data.get("Integrated_AMComponentSD_dB", np.nan),
            "Integrated_AMMeasurable": summary_data.get("Integrated_AMMeasurable", False),
            "Integrated_RegionsTotal": summary_data.get("Integrated_RegionsTotal", 0),
            "Integrated_RegionsScored": summary_data.get("Integrated_RegionsScored", 0),
            "Integrated_ScoredDuration_s": summary_data.get("Integrated_ScoredDuration_s", np.nan),

            "Integrated_ExtendedVibratoOrganizationIndex": summary_data.get(
                "Integrated_ExtendedVibratoOrganizationIndex",
                np.nan,
            ),
            "Integrated_ExtendedVibratoOrganizationLabel": summary_data.get(
                "Integrated_ExtendedVibratoOrganizationLabel",
                "not_available",
            ),
            "Integrated_ExtendedVibratoOrganizationUncappedIndex": summary_data.get(
                "Integrated_ExtendedVibratoOrganizationUncappedIndex",
                np.nan,
            ),
            "Integrated_ExtendedVibratoOrganizationScoreAdjustmentNote": summary_data.get(
                "Integrated_ExtendedVibratoOrganizationScoreAdjustmentNote",
                "",
            ),
            "Integrated_Component_DynamicStability": summary_data.get("Integrated_Component_DynamicStability", np.nan),
            "Integrated_Component_NonlinearRegularity": summary_data.get("Integrated_Component_NonlinearRegularity",
                                                                         np.nan),
            "Integrated_Component_PhaseContinuity": summary_data.get("Integrated_Component_PhaseContinuity", np.nan),
            "Integrated_Component_ExcursionBalance": summary_data.get("Integrated_Component_ExcursionBalance", np.nan),
            "Integrated_Component_AMFMPhaseLocking": summary_data.get("Integrated_Component_AMFMPhaseLocking", np.nan),
            "Integrated_Component_RollingConsistency": summary_data.get("Integrated_Component_RollingConsistency",
                                                                        np.nan),
            "Integrated_InitialPolarity": summary_data.get("Integrated_InitialPolarity", "not_available"),
            "Integrated_PhaseContinuityIndex": summary_data.get("Integrated_PhaseContinuityIndex", np.nan),
            "Integrated_PhaseSlipCount": summary_data.get("Integrated_PhaseSlipCount", np.nan),
            "Integrated_UpperExcursionMean_cents": summary_data.get("Integrated_UpperExcursionMean_cents", np.nan),
            "Integrated_LowerExcursionMean_cents": summary_data.get("Integrated_LowerExcursionMean_cents", np.nan),
            "Integrated_ExcursionAsymmetry_%": summary_data.get("Integrated_ExcursionAsymmetry_%", np.nan),
            "Integrated_ExcursionBalanceLabel": summary_data.get("Integrated_ExcursionBalanceLabel", "not_available"),
            "Integrated_AMFMPhaseLockingValue": summary_data.get("Integrated_AMFMPhaseLockingValue", np.nan),
            "Integrated_AMFMPhaseStabilityLabel": summary_data.get("Integrated_AMFMPhaseStabilityLabel",
                                                                   "not_available"),
            "Integrated_RollingMeanInstabilityIndex": summary_data.get("Integrated_RollingMeanInstabilityIndex",
                                                                       np.nan),
            "Integrated_RollingMeanConsistencyIndex": summary_data.get("Integrated_RollingMeanConsistencyIndex",
                                                                       np.nan),
            "Integrated_RollingRateDrift_Hz_per_s": summary_data.get("Integrated_RollingRateDrift_Hz_per_s", np.nan),
            "Integrated_RollingExtentDrift_cents_per_s": summary_data.get("Integrated_RollingExtentDrift_cents_per_s",
                                                                          np.nan),

            # Profile / research mode
            "Research_ModeEnabled": summary_data.get("Research_ModeEnabled", False),
            "Research_ModeNote": summary_data.get("Research_ModeNote", ""),
            "Profile_Label": summary_data.get("Profile_Label", "not_available"),
            "Profile_FullVsSteady_Label": summary_data.get("Profile_FullVsSteady_Label", "not_available"),
            "Profile_PrimaryTrendDescriptor": summary_data.get("Profile_PrimaryTrendDescriptor", "not_available"),
            "Profile_PrimaryTrendSource": summary_data.get("Profile_PrimaryTrendSource", "not_available"),
            "Profile_HoETrendLabel": summary_data.get("Profile_HoETrendLabel", "not_available"),
            "Profile_rHETrendLabel": summary_data.get("Profile_rHETrendLabel", "not_available"),
            "Profile_RateTrendLabel": summary_data.get("Profile_RateTrendLabel", "not_available"),
            "Profile_DescriptorBasis": summary_data.get(
                "Profile_DescriptorBasis",
                "descriptive_rule_based_trend_no_AIC_BIC_4PL",
            ),
            "Profile_OnsetDuration_s": summary_data.get("Profile_OnsetDuration_s", np.nan),
            "Profile_OnsetTransitionDuration_s": summary_data.get(
                "Profile_OnsetTransitionDuration_s",
                summary_data.get("Profile_OnsetDuration_s", np.nan),
            ),
            "Profile_FullMeanHoE_cents": summary_data.get("Profile_FullMeanHoE_cents", np.nan),
            "Profile_SteadyMeanHoE_cents": summary_data.get("Profile_SteadyMeanHoE_cents", np.nan),
            "Profile_FullMeanRHE_cents": summary_data.get("Profile_FullMeanRHE_cents", np.nan),
            "Profile_SteadyMeanRHE_cents": summary_data.get("Profile_SteadyMeanRHE_cents", np.nan),
            "Profile_QCFlags": summary_data.get("Profile_QCFlags", ""),
        }

        # Keep useful short categorical fields, but exclude long prose.
        keep_short_text = {
            "PitchMethod",
            "HarmonicUsed",
            "ExtentMode",
            "ExtentSource",
            "ResampleMethod",
            "SampEn_Target",
            "SampEn_Distance",
            "Regularity_Label",
            "Regularity_Reliability",
            "Dynamics_Label",
            "Dynamics_ExcerptKind",
            "Dynamics_AmplitudeCouplingLabel",
            "Profile_Label",
            "Profile_FullVsSteady_Label",
            "Profile_PrimaryTrendDescriptor",
            "Profile_PrimaryTrendSource",
            "Profile_HoETrendLabel",
            "Profile_rHETrendLabel",
            "Profile_RateTrendLabel",
            "Profile_DescriptorBasis",
            "Profile_QCFlags",
            "Research_ProfileLabel",
            "Research_HoE_TrendLabel",
            "Research_rHE_TrendLabel",
            "Research_Rate_TrendLabel",
            "Research_QCFlags",
            "Research_ModeNote",
            "Integrated_Label",
            "Integrated_ReliabilityLabel",
            "Integrated_ExcerptKind",
            "Integrated_CoreFMLabel",
            "Integrated_CoreFMScoreAdjustmentNote",
            "Integrated_CoreFMNote",
            "Integrated_DefinitionsVersion",
            "CoreFM_Web099_Label",
            "CoreFM_Web099_Note",
            "CoreFM_Web099_DefinitionsVersion",
            "Periodicity_ExperimentalNote",
            "Periodicity_Status",
            "Periodicity_DefinitionsVersion",
            "Integrated_ExtendedVibratoOrganizationLabel",
            "Integrated_ExtendedVibratoOrganizationScoreAdjustmentNote",
            "Integrated_InitialPolarity",
            "Integrated_ExcursionBalanceLabel",
            "Integrated_AMFMPhaseStabilityLabel",
            "Integrated_AmplitudeCouplingLabel",

            "ModShape_ReliabilityLabel",
            "ModShape_ShapeLabel",
            "SFAMFM_ReliabilityLabel",
            "SFAMFM_InterpretationLabel",
            "SFAMFM_ClassificationBasis",
            "SFAMFM_AudioSource",
        }

        exclude_long_text = {
            "AnalysisCredits",
            "ROI_InterpretationNote",
            "Dynamics_BoundaryCaution",
            "Dynamics_Feedback",
            "Dynamics_TechnicalNotes",
            "Research_Reasoning",
            "Research_Interpretation",
            "Research_File",
            "Research_HoE_Definition",
            "Research_rHE_Definition",
            "Integrated_Feedback",
            "Integrated_Notes",
        }

        for key, value in summary_data.items():
            if key in exclude_long_text or key in row:
                continue

            if isinstance(value, (bool, np.bool_)):
                row[key] = bool(value)
            elif isinstance(value, (int, float, np.integer, np.floating)):
                row[key] = value
            elif value is None:
                row[key] = np.nan
            elif key in keep_short_text:
                row[key] = value

        if self.user_mode:
            # The experimental periodicity output is Research Mode only.
            row = {k: v for k, v in row.items() if not str(k).startswith("Periodicity_")}

        return row

    def _simple_core_fm_label(self, value, fallback_label="not_available"):
        """
        Convert Core FM score into a simple user-facing label.

        This is intentionally simpler than the research labels. It is meant for
        singers, singing teachers, and clinicians who need a quick interpretation.
        """
        try:
            value = float(value)
        except Exception:
            return "Not available"

        if not np.isfinite(value):
            return "Not available"

        if value >= 85:
            return "Very regular"
        if value >= 70:
            return "Regular"
        if value >= 55:
            return "Moderately regular"
        if value >= 40:
            return "Low-to-moderate regularity"
        return "Low regularity"

    def _make_user_summary_row(self, summary_data, df_detailed, file_path, duration_s):
        """
        Simplified one-row summary for User Mode.

        This output is intended for singers, singing teachers, and clinicians.
        It avoids research-only parameters and exposes only the basic vibrato
        descriptors plus Core FM regularity.
        """
        if df_detailed is not None and not df_detailed.empty:
            df = df_detailed.copy()
            if "VibratoRate" not in df.columns and "cycle_time" in df.columns:
                df["VibratoRate"] = 1.0 / (2.0 * df["cycle_time"])

            rate_vals = (
                df["VibratoRate"].to_numpy(dtype=float)
                if "VibratoRate" in df.columns
                else np.array([], dtype=float)
            )
            extent_vals = (
                df["half_extent_cents"].to_numpy(dtype=float)
                if "half_extent_cents" in df.columns
                else np.array([], dtype=float)
            )
        else:
            rate_vals = np.array([], dtype=float)
            extent_vals = np.array([], dtype=float)

        rate_vals = rate_vals[np.isfinite(rate_vals)]
        extent_vals = extent_vals[np.isfinite(extent_vals)]

        num_cycles = int(len(extent_vals))
        median_half_extent = float(np.nanmedian(extent_vals)) if num_cycles > 0 else np.nan
        has_vibrato = bool(
            num_cycles >= 3
            and np.isfinite(median_half_extent)
            and median_half_extent >= 5.0
        )

        core_fm = self._get_first_available_value(
            summary_data,
            [
                "Integrated_CoreFMRegularityIndex",
                "CoreFMRegularityIndex_0_100",
                "core_fm_regularity_index",
            ],
            default=np.nan,
        )

        core_fm_label_raw = self._get_first_available_value(
            summary_data,
            [
                "Integrated_CoreFMLabel",
                "CoreFMResearchLabel",
                "CoreFMRegularityLabel",
                "core_fm_label",
            ],
            default="not_available",
        )
        core_fm_label_simple = self._simple_core_fm_label(core_fm, core_fm_label_raw)

        reliability = summary_data.get(
            "Integrated_ReliabilityLabel",
            summary_data.get("Regularity_Reliability", "not_available"),
        )

        profile = self._build_user_vibrato_profile_summary(summary_data)

        return {
            "File_Name": os.path.basename(file_path) if file_path else "",
            "App_Mode": "user",
            "Duration_s": duration_s,

            "HasVibrato": has_vibrato,
            "AcceptedCycles": num_cycles,

            "MeanF0_Hz": summary_data.get("mean_pitch_hz", np.nan),
            "MinF0_Hz": summary_data.get("min_pitch_hz", np.nan),
            "MaxF0_Hz": summary_data.get("max_pitch_hz", np.nan),

            "MeanRate_Hz": summary_data.get("mean_rate_unsmoothed", np.nan),
            "MedianRate_Hz": summary_data.get("median_rate_unsmoothed", np.nan),
            "StDevRate_Hz": summary_data.get("stdev_rate_unsmoothed", np.nan),
            "CVRate_percent": summary_data.get("CV_Rate_Filtered_%", np.nan),

            "MeanHalfExtent_cents": summary_data.get("mean_extent_unsmoothed", np.nan),
            "MedianHalfExtent_cents": summary_data.get("median_extent_unsmoothed", np.nan),
            "StDevHalfExtent_cents": summary_data.get("stdev_extent_unsmoothed", np.nan),
            "CVHalfExtent_percent": summary_data.get("CV_Extent_Filtered_%", np.nan),

            "MeanRFC_cents_per_s": summary_data.get("mean_rfc_unsmoothed", np.nan),

            "CoreFMRegularityIndex_0_100": core_fm,
            "CoreFMRegularityLabel": core_fm_label_simple,
            "CoreFMResearchLabel": core_fm_label_raw,
            "ReliabilityLabel": reliability,

            "PitchMethod": summary_data.get("PitchMethod", "N/A"),
            "PraatAdaptiveFloorUsed": summary_data.get("PraatAdaptiveFloorUsed", False),
            "PraatPitchFloor_Hz": summary_data.get("PraatPitchFloor_Hz", np.nan),
            "PraatPreliminaryMedianF0_Hz": summary_data.get("PraatPreliminaryMedianF0_Hz", np.nan),
            "F0_OctaveGuard_Status": summary_data.get("F0_OctaveGuard_Status", "not_applicable"),
            "ExtentMode": summary_data.get("ExtentMode", "HOE"),
            "ExtentSource": summary_data.get("ExtentSource", "raw"),

            "VibratoProfileKind": self._get_first_available_value(
                summary_data,
                ["Dynamics_ExcerptKind", "Integrated_ExcerptKind", "VibratoProfileKind"],
                default="not_available",
            ),
            "VibratoProfileLabel": profile["profile_label"],
            "VibratoProfileSummary": profile["summary_text"],

            "TemporalProfileSummary": profile["summary_text"],

            "VibratoEmergenceTime_s": profile["emergence_time_s"],
            "StablePartStart_s": profile["steady_start_s"],
            "StablePartEnd_s": profile["steady_end_s"],
            "StablePartDuration_s": profile["stable_duration_s"],
            "ReleaseStart_s": profile["release_start_s"],
            "ReleaseEnd_s": profile["release_end_s"],

            "StableCoreRatio": profile["stable_core_ratio"],
            "FragmentationIndex": profile["fragmentation_index"],
            "DynamicStabilityIndex": profile["dynamic_stability_index"],
            "RollingConsistencyIndex": profile["rolling_consistency_index"],

            "InterpretationNote": self._build_user_mode_interpretation_note(
                has_vibrato=has_vibrato,
                num_cycles=num_cycles,
                median_half_extent=median_half_extent,
                core_fm=core_fm,
                reliability=reliability,
            ),
        }

    def _build_user_mode_interpretation_note(
        self,
        has_vibrato,
        num_cycles,
        median_half_extent,
        core_fm,
        reliability,
    ):
        """
        Short user-facing interpretation note.
        """
        notes = []

        if not has_vibrato:
            notes.append(
                "Vibrato was not clearly detected according to the minimum cycle and extent criteria."
            )
        else:
            notes.append("Vibrato was detected in the selected region.")

        try:
            core_fm = float(core_fm)
        except Exception:
            core_fm = np.nan

        if np.isfinite(core_fm):
            if core_fm >= 70:
                notes.append("The frequency modulation appears generally regular.")
            elif core_fm >= 55:
                notes.append("The frequency modulation shows moderate regularity.")
            else:
                notes.append("The frequency modulation shows relevant instability.")
        else:
            notes.append("The regularity index could not be computed reliably.")

        if str(reliability).strip().lower() in {"low", "very_low", "not_available"}:
            notes.append("Interpret the result cautiously because reliability is limited.")

        return " ".join(notes)

    def _make_user_cycle_table(self, df_detailed):
        """
        Simplified cycle-by-cycle table for User Mode.
        """
        if df_detailed is None or df_detailed.empty:
            return pd.DataFrame()

        df = df_detailed.copy()

        if "VibratoRate" not in df.columns and "cycle_time" in df.columns:
            df["VibratoRate"] = 1.0 / (2.0 * df["cycle_time"])

        keep = {
            "center_time_s": "CenterTime_s",
            "cycle_time": "HalfCycleTime_s",
            "VibratoRate": "Rate_Hz",
            "half_extent_cents": "HalfExtent_cents",
            "full_extent_cents": "FullExtent_cents",
            "rfc_cents_per_s": "RFC_cents_per_s",
            "Region_Start": "RegionStart_s",
            "Region_End": "RegionEnd_s",
        }

        available = [c for c in keep.keys() if c in df.columns]
        if not available:
            return pd.DataFrame()

        out = df[available].copy()
        out = out.rename(columns=keep)
        out.insert(0, "CycleIndex", np.arange(1, len(out) + 1))
        return out

    def _remove_user_mode_research_outputs(self, paths):
        """
        Remove research/advanced outputs after User Mode analysis.

        The analysis may compute internal regularity/dynamics/integrated metrics
        to obtain Core FM, but the user-facing folder should remain simple.
        """
        if not isinstance(paths, dict):
            return

        keep_keys = {
            "user_summary_csv",
            "user_cycles_csv",
            "user_report_png",
        }

        for key, path in paths.items():
            if key in keep_keys:
                continue

            try:
                if isinstance(path, str) and os.path.isfile(path):
                    os.remove(path)
            except Exception as exc:
                print(f"[WARN] Could not remove User Mode internal output {path}: {exc}")

    def _generate_user_mode_report(self, df_detailed, summary_data, filename, save_path):
        """
        Create a polished simplified User Mode report figure.

        This report is intended for singers, singing teachers, and clinicians.
        It shows only the most important vibrato information:
        - mean rate
        - mean half-extent
        - variability
        - accepted cycles
        - Core FM regularity
        - cycle-by-cycle behavior
        """
        df_plot = df_detailed.copy() if df_detailed is not None else pd.DataFrame()

        if not df_plot.empty and "VibratoRate" not in df_plot.columns and "cycle_time" in df_plot.columns:
            df_plot["VibratoRate"] = 1.0 / (2.0 * df_plot["cycle_time"])

        # Temporarily expose the current summary to the robust value helper.
        old_summary = getattr(self, "summary_data", None)
        self.summary_data = summary_data if isinstance(summary_data, dict) else {}

        values = self._get_user_mode_result_values()

        if old_summary is not None:
            self.summary_data = old_summary

        core_fm = values["core_fm"]
        core_label = self._simple_core_fm_label(core_fm, values["core_fm_label"])
        profile = self._build_user_vibrato_profile_summary(summary_data)

        # ------------------------------------------------------------
        # Palette
        # ------------------------------------------------------------
        bg = "#07111f"
        card = "#0d1f36"
        card2 = "#102944"
        grid = "#284767"
        text = "#edf4ff"
        muted = "#a9bdd8"
        rate_color = "#38bdf8"      # cyan-blue
        extent_color = "#f59e0b"    # amber
        core_color = "#22c55e"      # green
        magenta = "#ec4899"
        purple = "#8b5cf6"

        fig = plt.figure(figsize=(14.6, 9.8), facecolor=bg)

        gs = fig.add_gridspec(
            4,
            1,
            height_ratios=[0.34, 1.05, 1.38, 0.52],
            hspace=0.42,
            left=0.055,
            right=0.955,
            top=0.93,
            bottom=0.055,
        )

        # ------------------------------------------------------------
        # Header
        # ------------------------------------------------------------
        ax_header = fig.add_subplot(gs[0, 0])
        ax_header.axis("off")
        ax_header.set_facecolor(bg)

        ax_header.text(
            0.0,
            0.70,
            "VibratoScope",
            ha="left",
            va="center",
            fontsize=24,
            fontweight="bold",
            color=text,
            transform=ax_header.transAxes,
        )

        ax_header.text(
            0.0,
            0.26,
            "User Mode Report",
            ha="left",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=rate_color,
            transform=ax_header.transAxes,
        )

        ax_header.text(
            1.0,
            0.62,
            os.path.basename(filename) if filename else "",
            ha="right",
            va="center",
            fontsize=13,
            color=muted,
            transform=ax_header.transAxes,
        )

        ax_header.text(
            1.0,
            0.26,
            "Basic vibrato analysis: rate, half-extent, cycles, and Core FM",
            ha="right",
            va="center",
            fontsize=10.5,
            color=muted,
            transform=ax_header.transAxes,
        )

        # ------------------------------------------------------------
        # Result cards
        # ------------------------------------------------------------
        ax_cards = fig.add_subplot(gs[1, 0])
        ax_cards.axis("off")
        ax_cards.set_facecolor(bg)

        def draw_card(x, y, w, h, title, value, accent, subtitle=None):
            import textwrap

            value = str(value)

            # Font size adapts to longer labels such as "Moderately regular"
            # and "Low-to-moderate regularity".
            if len(value) >= 24:
                value_fs = 11.8
            elif len(value) >= 18:
                value_fs = 13.2
            elif len(value) >= 14:
                value_fs = 15.2
            else:
                value_fs = 20.0

            rect = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                linewidth=1.2,
                edgecolor=accent,
                facecolor=card,
                alpha=0.98,
                transform=ax_cards.transAxes,
            )
            ax_cards.add_patch(rect)

            ax_cards.add_patch(
                FancyBboxPatch(
                    (x, y + h - 0.065),
                    w,
                    0.065,
                    boxstyle="round,pad=0.012,rounding_size=0.025",
                    linewidth=0,
                    facecolor=accent,
                    alpha=0.22,
                    transform=ax_cards.transAxes,
                )
            )

            ax_cards.text(
                x + 0.026,
                y + h - 0.045,
                title,
                ha="left",
                va="top",
                fontsize=10,
                color=muted,
                transform=ax_cards.transAxes,
            )

            # Wrap only very long categorical labels.
            if title.lower() in {"regularity", "reliability"} and len(value) > 18:
                value_to_show = "\n".join(
                    textwrap.wrap(
                        value,
                        width=18,
                        break_long_words=False,
                        break_on_hyphens=False,
                    )
                )
                y_value = y + 0.060
            else:
                value_to_show = value
                y_value = y + 0.080

            txt = ax_cards.text(
                x + 0.026,
                y_value,
                value_to_show,
                ha="left",
                va="bottom",
                fontsize=value_fs,
                fontweight="bold",
                color=text,
                transform=ax_cards.transAxes,
                linespacing=0.95,
                clip_on=True,
            )

            txt.set_clip_path(rect)

            if subtitle:
                ax_cards.text(
                    x + w - 0.026,
                    y + 0.082,
                    subtitle,
                    ha="right",
                    va="bottom",
                    fontsize=9,
                    color=accent,
                    transform=ax_cards.transAxes,
                )

        card_w = 0.225
        gap = 0.025
        x0 = 0.0
        y_top = 0.54
        y_bottom = 0.08
        h = 0.36

        draw_card(
            x0,
            y_top,
            card_w,
            h,
            "Mean rate",
            self._fmt_value(values["mean_rate"], ".2f", " Hz"),
            rate_color,
        )
        draw_card(
            x0 + card_w + gap,
            y_top,
            card_w,
            h,
            "Mean half-extent",
            self._fmt_value(values["mean_extent"], ".1f", " cents"),
            extent_color,
        )
        draw_card(
            x0 + 2 * (card_w + gap),
            y_top,
            card_w,
            h,
            "CV rate",
            self._fmt_value(values["cv_rate"], ".2f", "%"),
            purple,
        )
        draw_card(
            x0 + 3 * (card_w + gap),
            y_top,
            card_w,
            h,
            "CV half-extent",
            self._fmt_value(values["cv_extent"], ".2f", "%"),
            magenta,
        )

        draw_card(
            x0,
            y_bottom,
            card_w,
            h,
            "Accepted cycles",
            self._fmt_value(values["accepted_cycles"], ".0f", ""),
            "#60a5fa",
        )
        draw_card(
            x0 + card_w + gap,
            y_bottom,
            card_w,
            h,
            "Core FM",
            self._fmt_value(core_fm, ".1f", " / 100"),
            core_color,
        )
        draw_card(
            x0 + 2 * (card_w + gap),
            y_bottom,
            card_w,
            h,
            "Regularity",
            core_label,
            core_color,
        )
        draw_card(
            x0 + 3 * (card_w + gap),
            y_bottom,
            card_w,
            h,
            "Reliability",
            str(values["reliability"]),
            "#c084fc",
        )

        # Core FM gauge line
        try:
            core_num = float(core_fm)
        except Exception:
            core_num = np.nan

        if np.isfinite(core_num):
            gx = 0.252
            gy = 0.015
            gw = 0.470
            gh = 0.026

            ax_cards.add_patch(
                FancyBboxPatch(
                    (gx, gy),
                    gw,
                    gh,
                    boxstyle="round,pad=0.002,rounding_size=0.012",
                    linewidth=0,
                    facecolor="#1e293b",
                    transform=ax_cards.transAxes,
                )
            )

            fill_w = gw * float(np.clip(core_num / 100.0, 0.0, 1.0))
            ax_cards.add_patch(
                FancyBboxPatch(
                    (gx, gy),
                    fill_w,
                    gh,
                    boxstyle="round,pad=0.002,rounding_size=0.012",
                    linewidth=0,
                    facecolor=core_color if core_num >= 70 else (extent_color if core_num >= 55 else "#ef4444"),
                    transform=ax_cards.transAxes,
                )
            )

            ax_cards.text(
                gx + gw + 0.015,
                gy + gh / 2,
                "Core FM",
                ha="left",
                va="center",
                fontsize=8,
                color=muted,
                transform=ax_cards.transAxes,
            )

        # ------------------------------------------------------------
        # Cycle plot
        # ------------------------------------------------------------
        ax = fig.add_subplot(gs[2, 0])
        ax.set_facecolor("#0a192b")

        for spine in ax.spines.values():
            spine.set_color("#315f8c")
            spine.set_linewidth(1.1)

        ax.tick_params(axis="both", colors=text, labelsize=10)
        ax.grid(True, color=grid, alpha=0.46, linewidth=0.8, linestyle="--")
        ax.set_axisbelow(True)

        ax.set_title(
            "Cycle-by-cycle vibrato behavior",
            fontsize=18,
            fontweight="bold",
            color=text,
            pad=14,
        )
        ax.set_xlabel("Cycle index", fontsize=12, color=text, labelpad=2)
        ax.set_ylabel("Rate (Hz)", fontsize=12, color=rate_color, labelpad=8)

        if df_plot is not None and not df_plot.empty:
            x = np.arange(1, len(df_plot) + 1)

            # Rate
            if "VibratoRate" in df_plot.columns:
                y_rate = df_plot["VibratoRate"].to_numpy(dtype=float)
                valid_rate = np.isfinite(y_rate)
                if np.any(valid_rate):
                    ax.plot(
                        x[valid_rate],
                        y_rate[valid_rate],
                        color=rate_color,
                        marker="o",
                        markersize=5.8,
                        linewidth=2.25,
                        alpha=0.98,
                        label="Rate",
                        zorder=3,
                    )
                    ax.fill_between(
                        x[valid_rate],
                        y_rate[valid_rate],
                        np.nanmin(y_rate[valid_rate]),
                        color=rate_color,
                        alpha=0.08,
                        zorder=1,
                    )

            # Half-extent on second axis
            ax2 = ax.twinx()
            ax2.set_ylabel("Half-extent (cents)", fontsize=12, color=extent_color, labelpad=8)
            ax2.tick_params(axis="y", colors=extent_color, labelsize=10)
            ax2.spines["right"].set_color("#315f8c")
            ax2.spines["right"].set_linewidth(1.1)

            if "half_extent_cents" in df_plot.columns:
                y_ext = df_plot["half_extent_cents"].to_numpy(dtype=float)
                valid_ext = np.isfinite(y_ext)
                if np.any(valid_ext):
                    ax2.plot(
                        x[valid_ext],
                        y_ext[valid_ext],
                        color=extent_color,
                        marker="s",
                        markersize=5.2,
                        linewidth=2.25,
                        linestyle="--",
                        alpha=0.98,
                        label="Half-extent",
                        zorder=4,
                    )
                    ax2.fill_between(
                        x[valid_ext],
                        y_ext[valid_ext],
                        np.nanmin(y_ext[valid_ext]),
                        color=extent_color,
                        alpha=0.08,
                        zorder=1,
                    )

            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            leg = ax.legend(
                lines1 + lines2,
                labels1 + labels2,
                loc="upper right",
                frameon=True,
                fontsize=10,
            )
            frame = leg.get_frame()
            frame.set_facecolor("#102944")
            frame.set_edgecolor("#60a5fa")
            frame.set_alpha(0.95)

            for txt in leg.get_texts():
                txt.set_color(text)

        else:
            ax.text(
                0.5,
                0.5,
                "No valid vibrato cycles were detected.",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=13,
                color=muted,
            )

        # ------------------------------------------------------------
        # Footer interpretation
        # ------------------------------------------------------------
        note = self._build_user_mode_interpretation_note(
            has_vibrato=bool(len(df_plot) >= 3),
            num_cycles=int(len(df_plot)) if df_plot is not None else 0,
            median_half_extent=values["mean_extent"],
            core_fm=core_fm,
            reliability=values["reliability"],
        )

        ax_footer = fig.add_subplot(gs[3, 0])
        ax_footer.axis("off")
        ax_footer.set_facecolor(bg)

        footer_box = FancyBboxPatch(
            (0.0, 0.08),
            1.0,
            0.84,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=1.0,
            edgecolor="#315f8c",
            facecolor="#0d1f36",
            alpha=0.98,
            transform=ax_footer.transAxes,
        )
        ax_footer.add_patch(footer_box)

        import textwrap

        profile_footer = textwrap.fill(
            str(profile.get("summary_text", "")),
            width=145,
            break_long_words=False,
            break_on_hyphens=False,
        )

        note_footer = textwrap.fill(
            str(note),
            width=150,
            break_long_words=False,
            break_on_hyphens=False,
        )

        ax_footer.text(
            0.025,
            0.66,
            profile_footer,
            ha="left",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#dbeafe",
            transform=ax_footer.transAxes,
            linespacing=1.12,
        )

        ax_footer.text(
            0.025,
            0.24,
            note_footer,
            ha="left",
            va="center",
            fontsize=8.5,
            color=muted,
            transform=ax_footer.transAxes,
            linespacing=1.10,
        )

        fig.savefig(save_path, dpi=300, facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    def _show_user_report_preview_dialog(self, image_path, title="VibratoScope User Mode Report"):
        """
        Show the saved User Mode report immediately after analysis.

        This avoids forcing the user to open the output folder just to see the result.
        """
        if not self.user_mode:
            return

        if not image_path or not os.path.exists(image_path):
            return

        dialog = QDialog(self)
        self._apply_dialog_icon(dialog)
        dialog.setWindowTitle(title)
        dialog.resize(1180, 820)
        dialog.setStyleSheet(self.styleSheet())

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title_label = QLabel("VibratoScope User Mode Report")
        title_label.setObjectName("PanelTitle")
        layout.addWidget(title_label)

        hint = QLabel("The report was also saved in the selected output folder.")
        hint.setObjectName("MutedLabel")
        layout.addWidget(hint)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, 1)

        image_label = QLabel()
        image_label.setAlignment(Qt.AlignCenter)

        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                1120,
                700,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            image_label.setPixmap(scaled)
        else:
            image_label.setText("Could not load report preview.")

        scroll.setWidget(image_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)

        dialog.exec()

    def _make_batch_notes_row(self, summary_data, file_path, duration_s):
        """
        Separate narrative/prose export.
        """
        return {
            "File_Name": os.path.basename(file_path),
            "Duration_s": duration_s,
            "ROI_InterpretationNote": summary_data.get("ROI_InterpretationNote", ""),
            "Dynamics_BoundaryCaution": summary_data.get("Dynamics_BoundaryCaution", ""),
            "Dynamics_Feedback": summary_data.get("Dynamics_Feedback", ""),
            "Dynamics_TechnicalNotes": summary_data.get("Dynamics_TechnicalNotes", ""),
            "Integrated_Feedback": summary_data.get("Integrated_Feedback", ""),
            "Integrated_Notes": summary_data.get("Integrated_Notes", ""),
            "Research_ModeNote": summary_data.get("Research_ModeNote", ""),
            "Research_Reasoning": summary_data.get("Research_Reasoning", ""),
            "Research_Interpretation": summary_data.get("Research_Interpretation", ""),
            "Research_QCFlags": summary_data.get("Research_QCFlags", ""),
            "Profile_QCFlags": summary_data.get("Profile_QCFlags", ""),
        }

    def _numeric_metric_frame(self, df, id_cols=None, keep_short_text=None):
        if df is None or df.empty:
            return pd.DataFrame()

        id_cols = id_cols or []
        keep_short_text = keep_short_text or []

        keep = [c for c in id_cols if c in df.columns]
        keep += [c for c in keep_short_text if c in df.columns and c not in keep]

        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        ordered_cols = keep + [c for c in numeric_cols if c not in keep]

        return df[ordered_cols].copy()

    def _text_metric_frame(self, df, id_cols=None, text_cols=None):
        if df is None or df.empty:
            return pd.DataFrame()

        id_cols = id_cols or []
        text_cols = text_cols or []

        cols = [c for c in id_cols if c in df.columns]
        cols += [c for c in text_cols if c in df.columns and c not in cols]

        if not cols:
            return pd.DataFrame()

        return df[cols].copy()

    def _fmt_value(self, value, fmt=".2f", suffix=""):
        try:
            if value is None:
                return "N/A"
            value = float(value)
            if not np.isfinite(value):
                return "N/A"
            return f"{format(value, fmt)}{suffix}"
        except Exception:
            return "N/A"

    def _build_roi_interpretation_note(self, summary_data):
        """
        Build a conservative interpretation note about ROI-dependent onset/offset
        findings.

        This avoids overinterpreting a missing onset when the selected region may
        begin after consonantal articulation or after the real beginning of the
        sung syllable.
        """
        onset_present = bool(summary_data.get("Dynamics_OnsetPresent", False))
        offset_present = bool(summary_data.get("Dynamics_OffsetPresent", False))

        excerpt_kind = str(
            summary_data.get("Dynamics_ExcerptKind", "uncertain_excerpt") or ""
        ).strip().lower()

        boundary_caution = str(
            summary_data.get("Dynamics_BoundaryCaution", "") or ""
        ).strip()

        notes = []

        if not onset_present:
            notes.append(
                "No acoustic vibrato onset was observed inside the selected ROI. "
                "In consonant-trimmed or vowel-only syllables, this should be read "
                "as 'onset not observable in the selected excerpt', not automatically "
                "as absence of a produced onset."
            )

        if not offset_present and ("offset" in excerpt_kind or "release" in excerpt_kind):
            notes.append(
                "Offset/release interpretation may depend on whether the ROI includes "
                "the true end of the sung vowel."
            )

        if "fragment" in excerpt_kind:
            notes.append(
                "A fragmented label describes the selected acoustic excerpt and should "
                "not automatically be generalized to the complete syllable or musical note."
            )

        if boundary_caution:
            notes.append(boundary_caution)

        return " ".join(notes)

    def _style_final_axis(self, ax, title, title_color="#0f172a"):
        ax.set_title(title, fontsize=11, fontweight="bold", color=title_color, pad=10)
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.16, linewidth=0.8)
        ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
        for spine in ax.spines.values():
            spine.set_color("#dbe4f0")
            spine.set_linewidth(1.0)

    def _draw_summary_card(self, ax, x, y, w, h, title, lines, accent="#2563eb", wrap_width=None):
        import textwrap

        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=1.0,
            edgecolor="#d9e3f0",
            facecolor="white",
            transform=ax.transAxes,
            zorder=1,
        )
        ax.add_patch(card)

        # Smaller header strip, leaving more white space for the text body.
        header_h = 0.038
        header_y = y + h - 0.050

        ax.add_patch(
            FancyBboxPatch(
                (x + 0.012, header_y), w - 0.024, header_h,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                linewidth=0,
                facecolor=accent,
                alpha=0.11,
                transform=ax.transAxes,
                zorder=2,
            )
        )

        ax.text(
            x + 0.018,
            y + h - 0.031,
            title,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=8.45,
            fontweight="bold",
            color="#0f172a",
            zorder=3,
        )

        if wrap_width is None:
            wrap_width = max(26, int(w * 128))

        wrapped_lines = []
        for line in lines:
            line = str(line).strip()
            if not line:
                wrapped_lines.append("")
                continue

            wrapped = textwrap.fill(
                line,
                width=wrap_width,
                break_long_words=False,
                break_on_hyphens=False,
            )
            wrapped_lines.extend(wrapped.splitlines())

        # Text body limits. This prevents text from escaping the white card.
        body_top = y + h - 0.064
        body_bottom = y + 0.026
        available_h = max(0.05, body_top - body_bottom)

        # Approximate line height in axes coordinates for fontsize around 6.
        max_lines = max(4, int(available_h / 0.0205))

        if len(wrapped_lines) > max_lines:
            wrapped_lines = wrapped_lines[:max_lines - 1] + ["..."]

        body_text = ax.text(
            x + 0.018,
            body_top,
            "\n".join(wrapped_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.10,
            color="#334155",
            linespacing=1.02,
            zorder=3,
            clip_on=True,
        )

        # Clip the text to the rounded card itself.
        body_text.set_clip_path(card)

    def _generate_final_analysis_figure(self, df_detailed, df_smoothed, summary_data, jitter_metrics, filename, save_path):
        fig = plt.figure(figsize=(17.2, 12.4), facecolor="#f4f7fb")
        gs = GridSpec(
            3, 3,
            height_ratios=[0.92, 0.92, 1.52],
            hspace=0.48,
            wspace=0.28,
            figure=fig
        )

        base_name = os.path.basename(filename)
        pitch_method = str(summary_data.get("PitchMethod", "N/A")).upper()
        extent_mode = str(summary_data.get("ExtentMode", "HOE"))

        fig.text(
            0.035, 0.965,
            "Final Analysis",
            fontsize=20,
            fontweight="bold",
            color="#0f172a",
            ha="left",
            va="top",
        )
        fig.text(
            0.035, 0.938,
            "Comprehensive vibrato metrics and final summary",
            fontsize=10.5,
            color="#64748b",
            ha="left",
            va="top",
        )
        fig.text(
            0.965, 0.957,
            f"File: {base_name}\nPitch: {pitch_method}   |   Extent: {extent_mode}",
            fontsize=9.3,
            color="#475569",
            ha="right",
            va="top",
        )

        df_plot = df_detailed.copy()
        if "VibratoRate" not in df_plot.columns:
            df_plot["VibratoRate"] = 1.0 / (2.0 * df_plot["cycle_time"])
        if "rfc_cents_per_s" not in df_plot.columns:
            df_plot["rfc_cents_per_s"] = df_plot["VibratoRate"] * df_plot["half_extent_cents"]

        # ---------- Card 1: Raw Rate ----------
        ax1 = fig.add_subplot(gs[0, 0])
        self._style_final_axis(ax1, "Raw Rate (Hz)")
        if not df_plot.empty:
            x = np.arange(len(df_plot))
            y = df_plot["VibratoRate"].to_numpy(dtype=float)
            ax1.plot(x, y, color="#2563eb", linewidth=1.8, alpha=0.95)
            ax1.scatter(x, y, color="#2563eb", s=18, edgecolors="white", linewidths=0.4, zorder=3)
            mean_val = np.nanmean(y) if np.any(np.isfinite(y)) else np.nan
            if np.isfinite(mean_val):
                ax1.axhline(mean_val, color="#93c5fd", linestyle="--", linewidth=1.1)
                ax1.text(
                    0.98, 0.92, f"Mean: {mean_val:.2f}",
                    transform=ax1.transAxes, ha="right", va="top",
                    fontsize=8.2, color="#1e3a8a",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#bfdbfe")
                )
        ax1.set_xlabel("Cycle #", fontsize=8.5, color="#334155")
        ax1.set_ylabel("Rate (Hz)", fontsize=8.5, color="#334155")

        # ---------- Card 2: Raw Half-Extent ----------
        ax2 = fig.add_subplot(gs[0, 1])
        self._style_final_axis(ax2, f"Raw Half-Extent ({extent_mode})")
        if not df_plot.empty:
            x = np.arange(len(df_plot))
            y = df_plot["half_extent_cents"].to_numpy(dtype=float)
            ax2.plot(x, y, color="#7c3aed", linewidth=1.8, alpha=0.95)
            ax2.scatter(x, y, color="#8b5cf6", s=18, edgecolors="white", linewidths=0.4, zorder=3)
            mean_val = np.nanmean(y) if np.any(np.isfinite(y)) else np.nan
            if np.isfinite(mean_val):
                ax2.axhline(mean_val, color="#c4b5fd", linestyle="--", linewidth=1.1)
                ax2.text(
                    0.98, 0.92, f"Mean: {mean_val:.2f}",
                    transform=ax2.transAxes, ha="right", va="top",
                    fontsize=8.2, color="#5b21b6",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#f5f3ff", ec="#ddd6fe")
                )
        ax2.set_xlabel("Cycle #", fontsize=8.5, color="#334155")
        ax2.set_ylabel("Extent (cents)", fontsize=8.5, color="#334155")

        # ---------- Card 3: Smoothed Rate ----------
        ax3 = fig.add_subplot(gs[0, 2])
        self._style_final_axis(ax3, "Smoothed Rate (Hz)")
        if not df_smoothed.empty and ('cycle_time', 'mean') in df_smoothed.columns:
            rate_smooth = 1.0 / (2.0 * df_smoothed[('cycle_time', 'mean')])
            x = np.arange(len(rate_smooth))
            y = rate_smooth.to_numpy(dtype=float)
            ax3.plot(x, y, color="#0f766e", linewidth=2.0, alpha=0.95)
            ax3.fill_between(x, y, np.nanmin(y) if np.any(np.isfinite(y)) else 0, color="#99f6e4", alpha=0.18)
            mean_val = np.nanmean(y) if np.any(np.isfinite(y)) else np.nan
            if np.isfinite(mean_val):
                ax3.axhline(mean_val, color="#5eead4", linestyle="--", linewidth=1.1)
                ax3.text(
                    0.98, 0.92, f"Mean: {mean_val:.2f}",
                    transform=ax3.transAxes, ha="right", va="top",
                    fontsize=8.2, color="#115e59",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#ecfeff", ec="#99f6e4")
                )
        ax3.set_xlabel("Cycle #", fontsize=8.5, color="#334155")
        ax3.set_ylabel("Rate (Hz)", fontsize=8.5, color="#334155")

        # ---------- Card 4: Smoothed Half-Extent ----------
        ax4 = fig.add_subplot(gs[1, 0])
        self._style_final_axis(ax4, f"Smoothed Half-Extent ({extent_mode})")
        if not df_smoothed.empty and ('half_extent_cents', 'mean') in df_smoothed.columns:
            extent_smooth = df_smoothed[('half_extent_cents', 'mean')]
            x = np.arange(len(extent_smooth))
            y = extent_smooth.to_numpy(dtype=float)
            ax4.plot(x, y, color="#0891b2", linewidth=2.0, alpha=0.95)
            ax4.fill_between(x, y, np.nanmin(y) if np.any(np.isfinite(y)) else 0, color="#bae6fd", alpha=0.20)
            mean_val = np.nanmean(y) if np.any(np.isfinite(y)) else np.nan
            if np.isfinite(mean_val):
                ax4.axhline(mean_val, color="#7dd3fc", linestyle="--", linewidth=1.1)
                ax4.text(
                    0.98, 0.92, f"Mean: {mean_val:.2f}",
                    transform=ax4.transAxes, ha="right", va="top",
                    fontsize=8.2, color="#0c4a6e",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#f0f9ff", ec="#bae6fd")
                )
        ax4.set_xlabel("Cycle #", fontsize=8.5, color="#334155")
        ax4.set_ylabel("Extent (cents)", fontsize=8.5, color="#334155")

        # ---------- Card 5: CV ----------
        ax5 = fig.add_subplot(gs[1, 1])
        self._style_final_axis(ax5, "Coefficient of Variation (%)")
        cv_labels = ["Rate\nFilt.", "Extent\nFilt.", "Rate\nNoFilt.", "Extent\nNoFilt."]
        cv_values = [
            summary_data.get("CV_Rate_Filtered_%", np.nan),
            summary_data.get("CV_Extent_Filtered_%", np.nan),
            summary_data.get("CV_Rate_NoFilter_%", np.nan),
            summary_data.get("CV_Extent_NoFilter_%", np.nan),
        ]
        cv_plot = [0.0 if not np.isfinite(v) else float(v) for v in cv_values]
        cv_colors = ["#2563eb", "#7c3aed", "#14b8a6", "#f59e0b"]
        bars = ax5.bar(cv_labels, cv_plot, color=cv_colors, alpha=0.88, width=0.64)
        max_cv = max(cv_plot) if cv_plot else 1.0
        if max_cv <= 0:
            max_cv = 1.0
        ax5.set_ylim(0, max_cv * 1.28)
        ax5.set_ylabel("CV (%)", fontsize=8.5, color="#334155")
        for rect, value in zip(bars, cv_values):
            label = self._fmt_value(value, ".2f")
            ax5.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + max_cv * 0.04,
                label,
                ha="center", va="bottom",
                fontsize=8.0, color="#334155"
            )

        # ---------- Card 6: SampEn ----------
        ax6 = fig.add_subplot(gs[1, 2])
        self._style_final_axis(ax6, "Sample Entropy (Filtered)")
        se_labels = ["Rate", "Extent", "CycleTime"]
        se_values = [
            summary_data.get("SampEn_Rate_Filtered", np.nan),
            summary_data.get("SampEn_Extent_Filtered", np.nan),
            summary_data.get("SampEn_CycleTime_Filtered", np.nan),
        ]
        se_plot = [0.0 if (not np.isfinite(v) or np.isinf(v)) else float(v) for v in se_values]
        se_colors = ["#2563eb", "#7c3aed", "#16a34a"]
        bars2 = ax6.bar(se_labels, se_plot, color=se_colors, alpha=0.88, width=0.62)
        max_se = max(se_plot) if se_plot else 1.0
        if max_se <= 0:
            max_se = 1.0
        ax6.set_ylim(0, max_se * 1.34)
        for rect, value in zip(bars2, se_values):
            if np.isinf(value):
                label = "∞"
            else:
                label = self._fmt_value(value, ".2f")
            ax6.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + max_se * 0.05,
                label,
                ha="center", va="bottom",
                fontsize=8.0, color="#334155"
            )

        # ---------- Bottom summary area ----------
        ax_table = fig.add_subplot(gs[2, :])
        ax_table.set_facecolor("#f4f7fb")
        ax_table.set_xlim(0, 1)
        ax_table.set_ylim(0, 1)
        ax_table.axis("off")

        mean_pitch = summary_data.get("mean_pitch_hz", np.nan)
        min_pitch = summary_data.get("min_pitch_hz", np.nan)
        max_pitch = summary_data.get("max_pitch_hz", np.nan)

        if np.isfinite(min_pitch) and np.isfinite(max_pitch) and abs(max_pitch - min_pitch) > 1e-6:
            pitch_info = [
                f"Mean Pitch: {self._fmt_value(mean_pitch, '.2f', ' Hz')}",
                f"Pitch Range: {self._fmt_value(min_pitch, '.2f')} - {self._fmt_value(max_pitch, '.2f')} Hz",
                f"Notes: {frequency_to_note_name(min_pitch)} - {frequency_to_note_name(max_pitch)}",
            ]
        else:
            pitch_info = [
                f"Mean Pitch: {self._fmt_value(mean_pitch, '.2f', ' Hz')}",
                f"Note: {frequency_to_note_name(mean_pitch) if np.isfinite(mean_pitch) else 'N/A'}",
                "",
            ]

        settings_lines = [
            f"Pitch Method: {summary_data.get('PitchMethod', 'N/A').upper()}",
            f"Harmonic Used: {summary_data.get('HarmonicUsed', 'Fundamental')}",
            f"Harmonic Freq.: {self._fmt_value(summary_data.get('HarmonicFrequency', np.nan), '.2f', ' Hz')}",
            f"Extent Mode: {summary_data.get('ExtentMode', 'HOE')}",
            f"Extent Source: {summary_data.get('ExtentSource', 'raw')}",
            f"Resampling: {summary_data.get('ResampleMethod', 'linear')}",
            f"Band-pass: {self._fmt_value(summary_data.get('BandpassLowHz', np.nan), '.1f')} - {self._fmt_value(summary_data.get('BandpassHighHz', np.nan), '.1f')} Hz",
            f"Order: {summary_data.get('BandpassOrder', 'N/A')}",
        ]

        unsmoothed_lines = [
            f"Mean Rate: {self._fmt_value(summary_data.get('mean_rate_unsmoothed', np.nan), '.2f', ' Hz')}",
            f"Median Rate: {self._fmt_value(summary_data.get('median_rate_unsmoothed', np.nan), '.2f', ' Hz')}",
            f"Mean Extent: {self._fmt_value(summary_data.get('mean_extent_unsmoothed', np.nan), '.2f', ' ¢')}",
            f"Median Extent: {self._fmt_value(summary_data.get('median_extent_unsmoothed', np.nan), '.2f', ' ¢')}",
            f"Mean RFC: {self._fmt_value(summary_data.get('mean_rfc_unsmoothed', np.nan), '.2f')}",
            "",
        ]

        smoothed_lines = [
            f"Mean Rate: {self._fmt_value(summary_data.get('mean_rate_smooth', np.nan), '.2f', ' Hz')}",
            f"Median Rate: {self._fmt_value(summary_data.get('median_rate_smooth', np.nan), '.2f', ' Hz')}",
            f"Mean Extent: {self._fmt_value(summary_data.get('mean_extent_smooth', np.nan), '.2f', ' ¢')}",
            f"Median Extent: {self._fmt_value(summary_data.get('median_extent_smooth', np.nan), '.2f', ' ¢')}",
            f"Mean RFC: {self._fmt_value(summary_data.get('mean_rfc_smooth', np.nan), '.2f')}",
            "",
        ]

        variability_lines = [
            f"CV Rate (Filt.): {self._fmt_value(summary_data.get('CV_Rate_Filtered_%', np.nan), '.2f', '%')}",
            f"CV Extent (Filt.): {self._fmt_value(summary_data.get('CV_Extent_Filtered_%', np.nan), '.2f', '%')}",
            f"CV Rate (NoFilt.): {self._fmt_value(summary_data.get('CV_Rate_NoFilter_%', np.nan), '.2f', '%')}",
            f"CV Extent (NoFilt.): {self._fmt_value(summary_data.get('CV_Extent_NoFilter_%', np.nan), '.2f', '%')}",
            f"Global Jitter: {self._fmt_value(summary_data.get('Global_Jitter', np.nan), '.2f')}",
            f"Local Jitter: {self._fmt_value(jitter_metrics.get('jitter_local_percent', np.nan), '.2f', '%')}",
        ]

        regularity_lines = [
            f"Index: {self._fmt_value(summary_data.get('Regularity_Index', np.nan), '.2f')}",
            f"Label: {summary_data.get('Regularity_Label', 'Not available')}",
            f"Reliability: {summary_data.get('Regularity_Reliability', 'not_available')}",
            f"DET: {self._fmt_value(summary_data.get('Regularity_DET', np.nan), '.3f')}",
            f"L (periods): {self._fmt_value(summary_data.get('Regularity_L', np.nan), '.3f')}",
            f"RR: {self._fmt_value(summary_data.get('Regularity_RR', np.nan), '.3f')}",
        ]

        boundary_caution = str(summary_data.get("Dynamics_BoundaryCaution", "") or "").strip()
        roi_note = str(summary_data.get("ROI_InterpretationNote", "") or "").strip()

        dynamics_excerpt = str(
            summary_data.get("Dynamics_ExcerptKind", "uncertain_excerpt")
        ).replace("_", " ")

        dynamics_label = str(
            summary_data.get("Dynamics_Label", "undetermined_dynamic_profile")
        ).replace("_", " ")

        integrated_label = str(
            summary_data.get("Integrated_Label", "not_available")
        ).replace("_", " ")

        integrated_reliability = str(
            summary_data.get("Integrated_ReliabilityLabel", "not_available")
        ).replace("_", " ")

        integrated_polarity = str(
            summary_data.get("Integrated_InitialPolarity", "not_available")
        ).replace("_", " ")

        onset_status = "observed" if bool(summary_data.get("Dynamics_OnsetPresent", False)) else "not observed in ROI"
        offset_status = "observed" if bool(summary_data.get("Dynamics_OffsetPresent", False)) else "not observed in ROI"

        # ------------------------------------------------------------
        # Clean summary cards
        # ------------------------------------------------------------

        settings_lines = [
            f"Pitch: {summary_data.get('PitchMethod', 'N/A').upper()}",
            f"Harmonic: {summary_data.get('HarmonicUsed', 'Fundamental')}",
            f"Harm. Freq.: {self._fmt_value(summary_data.get('HarmonicFrequency', np.nan), '.2f', ' Hz')}",
            f"Extent mode: {summary_data.get('ExtentMode', 'HOE')}",
            f"Extent source: {summary_data.get('ExtentSource', 'raw')}",
            f"Resampling: {summary_data.get('ResampleMethod', 'linear')}",
            f"Band-pass: {self._fmt_value(summary_data.get('BandpassLowHz', np.nan), '.1f')} - {self._fmt_value(summary_data.get('BandpassHighHz', np.nan), '.1f')} Hz",
            f"Order: {summary_data.get('BandpassOrder', 'N/A')}",
        ]

        raw_summary_lines = [
            f"Mean rate: {self._fmt_value(summary_data.get('mean_rate_unsmoothed', np.nan), '.2f', ' Hz')}",
            f"Median rate: {self._fmt_value(summary_data.get('median_rate_unsmoothed', np.nan), '.2f', ' Hz')}",
            f"Mean extent: {self._fmt_value(summary_data.get('mean_extent_unsmoothed', np.nan), '.2f', ' ¢')}",
            f"Median extent: {self._fmt_value(summary_data.get('median_extent_unsmoothed', np.nan), '.2f', ' ¢')}",
            f"Mean RFC: {self._fmt_value(summary_data.get('mean_rfc_unsmoothed', np.nan), '.2f')}",
        ]

        smoothed_summary_lines = [
            f"Mean rate: {self._fmt_value(summary_data.get('mean_rate_smooth', np.nan), '.2f', ' Hz')}",
            f"Median rate: {self._fmt_value(summary_data.get('median_rate_smooth', np.nan), '.2f', ' Hz')}",
            f"Mean extent: {self._fmt_value(summary_data.get('mean_extent_smooth', np.nan), '.2f', ' ¢')}",
            f"Median extent: {self._fmt_value(summary_data.get('median_extent_smooth', np.nan), '.2f', ' ¢')}",
            f"Mean RFC: {self._fmt_value(summary_data.get('mean_rfc_smooth', np.nan), '.2f')}",
        ]

        variability_lines = [
            f"CV rate filt.: {self._fmt_value(summary_data.get('CV_Rate_Filtered_%', np.nan), '.2f', '%')}",
            f"CV extent filt.: {self._fmt_value(summary_data.get('CV_Extent_Filtered_%', np.nan), '.2f', '%')}",
            f"CV rate raw: {self._fmt_value(summary_data.get('CV_Rate_NoFilter_%', np.nan), '.2f', '%')}",
            f"CV extent raw: {self._fmt_value(summary_data.get('CV_Extent_NoFilter_%', np.nan), '.2f', '%')}",
            f"Global jitter: {self._fmt_value(summary_data.get('Global_Jitter', np.nan), '.2f')}",
            f"Local jitter: {self._fmt_value(jitter_metrics.get('jitter_local_percent', np.nan), '.2f', '%')}",
        ]

        nonlinear_lines = [
            f"Index: {self._fmt_value(summary_data.get('Regularity_Index', np.nan), '.1f')}",
            f"Label: {str(summary_data.get('Regularity_Label', 'Not available')).replace('_', ' ')}",
            f"Reliability: {str(summary_data.get('Regularity_Reliability', 'not_available')).replace('_', ' ')}",
            f"DET: {self._fmt_value(summary_data.get('Regularity_DET', np.nan), '.3f')}",
            f"L (periods): {self._fmt_value(summary_data.get('Regularity_L', np.nan), '.3f')}",
            f"RR: {self._fmt_value(summary_data.get('Regularity_RR', np.nan), '.3f')}",
        ]

        dynamics_summary_lines = [
            f"Label: {dynamics_label}",
            f"Excerpt: {dynamics_excerpt}",
            f"Onset: {onset_status}",
            f"Offset: {offset_status}",
            f"Stability: {self._fmt_value(summary_data.get('Dynamics_StabilityIndex', np.nan), '.1f')}",
            f"Fragmentation: {self._fmt_value(summary_data.get('Dynamics_FragmentationIndex', np.nan), '.1f')}",
        ]

        def _compact_label(value):
            """
            Make long integrated labels readable inside the Final Analysis card.
            This only changes display text, not the exported values.
            """
            text = str(value or "not_available").replace("_", " ").strip()

            replacements = [
                " integrated regularity",
                " vibrato organization",
                " regularity",
            ]

            for rep in replacements:
                text = text.replace(rep, "")

            return text if text else "not available"

        core_fm_index = summary_data.get(
            "Integrated_CoreFMRegularityIndex",
            summary_data.get("Integrated_RegularityIndex", np.nan),
        )

        core_fm_label = _compact_label(
            summary_data.get(
                "Integrated_CoreFMLabel",
                summary_data.get("Integrated_Label", "not_available"),
            )
        )

        extended_org_index = summary_data.get(
            "Integrated_ExtendedVibratoOrganizationIndex",
            summary_data.get("Integrated_RegularityIndex", np.nan),
        )

        extended_org_label = _compact_label(
            summary_data.get(
                "Integrated_ExtendedVibratoOrganizationLabel",
                summary_data.get("Integrated_Label", "not_available"),
            )
        )

        integrated_summary_lines = [
            (
                f"Core FM: {self._fmt_value(core_fm_index, '.1f')}"
                f" | {core_fm_label}"
            ),
            (
                f"Extended org.: {self._fmt_value(extended_org_index, '.1f')}"
                f" | {extended_org_label}"
            ),
            f"Reliability: {integrated_reliability}",
            f"Initial polarity: {integrated_polarity}",
            f"Phase-slip cont.: {self._fmt_value(summary_data.get('Integrated_PhaseContinuityIndex', np.nan), '.1f')}",
            f"Excursion asym.: {self._fmt_value(summary_data.get('Integrated_ExcursionAsymmetry_%', np.nan), '.1f', '%')}",
            f"Obs. RMS FM/AM PLV: {self._fmt_value(summary_data.get('Integrated_AMFMPhaseLockingValue', np.nan), '.2f')}",
        ]

        # ------------------------------------------------------------
        # Optional advanced-layer summaries
        # ------------------------------------------------------------
        modshape_label = str(
            summary_data.get("ModShape_ShapeLabel", "not_run")
        ).replace("_", " ")

        modshape_reliability = str(
            summary_data.get("ModShape_ReliabilityLabel", "not_available")
        ).replace("_", " ")

        sfamfm_label = str(
            summary_data.get("SFAMFM_InterpretationLabel", "not_run")
        ).replace("_", " ")

        sfamfm_reliability = str(
            summary_data.get("SFAMFM_ReliabilityLabel", "not_available")
        ).replace("_", " ")

        modshape_notes = str(summary_data.get("ModShape_Notes", "") or "").strip()

        modulation_shape_lines = [
            f"Shape: {modshape_label}",
            f"Reliability: {modshape_reliability}",
            (
                f"Dominant: {self._fmt_value(summary_data.get('ModShape_DominantFrequency_Hz', np.nan), '.2f')} Hz"
                f" | Band fraction: {self._fmt_value(summary_data.get('ModShape_DominantBandPowerFraction', np.nan), '.3f')}"
            ),
            (
                f"Sine fit: r={self._fmt_value(summary_data.get('ModShape_SineTemplateCorrelation', np.nan), '.3f')}"
                f" | Cycles: {self._fmt_value(summary_data.get('ModShape_ShapeCyclesUsed', np.nan), '.0f')}"
            ),
        ]

        if modshape_label == "analysis failed" and modshape_notes:
            modulation_shape_lines = [
                "Shape: analysis failed",
                f"Reason: {modshape_notes[:80]}",
            ]

        sf_audio_source = str(
            summary_data.get("SFAMFM_AudioSource", "not_available")
        ).replace("_", " ")

        source_filter_lines = [
            f"Interpretation: {sfamfm_label}",
            f"Reliability: {sfamfm_reliability}",
            (
                f"Audio SR: {self._fmt_value(summary_data.get('SFAMFM_AudioSR_Hz', np.nan), '.0f', ' Hz')}"
                f" | Source: {sf_audio_source}"
            ),
            (
                f"Observed AM: {self._fmt_value(summary_data.get('SFAMFM_ObservedAM_SD_dB', np.nan), '.2f')} dB"
                f" | Residual: {self._fmt_value(summary_data.get('SFAMFM_ResidualAM_SD_dB', np.nan), '.2f')} dB"
            ),
            (
                f"Pred. fraction: {self._fmt_value(summary_data.get('SFAMFM_PredictedFractionOfObservedVariance', np.nan), '.3f')}"
                f" | Residual PLV: {self._fmt_value(summary_data.get('SFAMFM_Residual_FM_AM_PLV', np.nan), '.3f')}"
            ),
        ]

        # 4 cards in the first row, 3 cards in the second row,
        # and 2 wider advanced-layer cards in the third row.
        #
        # This layout moves the first row upward, increases the white text area,
        # increases vertical spacing between rows, and gives more room to the
        # advanced Modulation Shape and Experimental Source-filter AM/FM cards.
        cards = [
            # Row 1: core descriptive summaries
            (0.010, 0.710, 0.235, 0.275, "Analysis Settings", settings_lines, "#2563eb", 31),
            (0.255, 0.710, 0.235, 0.275, "Raw Summary", raw_summary_lines, "#7c3aed", 31),
            (0.500, 0.710, 0.235, 0.275, "Smoothed Summary", smoothed_summary_lines, "#0891b2", 31),
            (0.745, 0.710, 0.245, 0.275, "Variability / Jitter", variability_lines, "#f59e0b", 31),

            # Row 2: regularity / dynamics / integrated interpretation
            (0.010, 0.385, 0.310, 0.285, "Nonlinear Regularity", nonlinear_lines, "#16a34a", 40),
            (0.345, 0.385, 0.310, 0.285, "Dynamics Summary", dynamics_summary_lines, "#0ea5e9", 40),
            (0.680, 0.385, 0.310, 0.285, "Integrated Summary", integrated_summary_lines, "#ec4899", 40),

            # Row 3: optional advanced modules
            (0.010, 0.060, 0.475, 0.275, "Modulation Shape", modulation_shape_lines, "#6366f1", 58),
            (0.515, 0.060, 0.475, 0.275, "Experimental Source-filter AM/FM", source_filter_lines, "#f97316", 58),
        ]

        for x, y, w, h, title, lines, accent, wrap_width in cards:
            self._draw_summary_card(
                ax_table,
                x, y, w, h,
                title,
                lines,
                accent=accent,
                wrap_width=wrap_width,
            )

        # ------------------------------------------------------------
        # Footer note
        # ------------------------------------------------------------
        if roi_note:
            footer_note = "Notes: ROI-dependent interpretation. Onset evidence may be limited when the selected region begins after consonantal articulation or after the true start of the vowel."
        elif boundary_caution:
            footer_note = f"Notes: {boundary_caution}"
        else:
            footer_note = "Notes: ROI-dependent interpretation. Onset and offset evidence depend on whether the selected region includes the true beginning and ending of the sung vowel."

        ax_table.text(
            0.012,
            0.022,
            footer_note,
            transform=ax_table.transAxes,
            ha="left",
            va="center",
            fontsize=6.6,
            color="#64748b",
            bbox=dict(
                boxstyle="round,pad=0.24",
                facecolor="#ffffff",
                edgecolor="#d9e3f0",
                alpha=0.96,
            ),
            zorder=5,
        )

        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return save_path

    def _run_cycle_detection(self, t_region, cents_region, options, no_filter=False, precomputed_filtered=None):
        if no_filter:
            cents_processed = np.asarray(cents_region, dtype=float)
        elif precomputed_filtered is not None and len(precomputed_filtered) == len(cents_region):
            # VibratoScope 2.1.0: the band-pass is applied once to the whole
            # contour and the ROI is sliced afterwards, so ROI boundaries that
            # fall inside a voiced segment carry no filter transients.
            cents_processed = np.asarray(precomputed_filtered, dtype=float)
        else:
            cents_processed = preprocess_vibrato_contour(
                cents_region,
                fs=100,
                lowcut=options["bandpass_lowcut"],
                highcut=options["bandpass_highcut"],
                order=options["bandpass_order"],
                median_kernel_size=options["median_kernel_size"],
                preserve_nans=True,
            )
        peaks, troughs, cycle_times, cycle_extents, t_valid, raw_valid, all_idx = detect_vibrato_cycles(
            t_region,
            cents_region,
            cents_processed,
            prominence=options["peak_prominence"],
            distance=options["peak_distance"],
            smoothing_window=options["detection_smoothing_window"],
            extent_mode=options["extent_mode"],
            extent_source=options["extent_source"],
            rhe_window_size=options["rhe_window_size"],
            extremum_model=options.get("extremum_model", "shape_adaptive"),
        )
        return cents_processed, peaks, troughs, cycle_times, cycle_extents, t_valid, raw_valid, all_idx

    def _extract_harmonic_contour(self, audio_data, sr, pitch_hz):
        valid_f0 = pitch_hz[np.isfinite(pitch_hz) & (pitch_hz > 0)]
        if len(valid_f0) == 0:
            return None, None, None
        f0_est = float(np.nanmedian(valid_f0))
        try:
            t_h, harmonic_pitch, harmonic_num = extract_harmonic_pitch(audio_data, sr, f0_est=f0_est)
            if t_h is None or harmonic_pitch is None or np.all(~np.isfinite(harmonic_pitch)):
                return None, None, None
            return t_h, harmonic_pitch, harmonic_num
        except Exception as exc:
            print(f"Harmonic extraction failed: {exc}")
            return None, None, None

    def _compute_regularity_and_dynamics(
            self,
            df_detailed,
            pitch_times_source,
            pitch_values_source,
            selected_regions,
            file_path,
            paths,
            audio_data=None,
            sr=None,
            generate_figures=True,
    ):
        regularity_summary = self._default_regularity_summary()
        dynamics_summary = self._default_dynamics_summary()
        integrated_summary = self._default_integrated_summary()
        profile_summary = self._default_profile_summary()

        df_regularity = pd.DataFrame([regularity_summary])
        df_dynamics = pd.DataFrame([dynamics_summary])
        df_dynamics_phases = pd.DataFrame()
        df_dynamics_series = pd.DataFrame()

        df_integrated = pd.DataFrame([integrated_summary])
        df_integrated_series = pd.DataFrame()
        df_integrated_rolling = pd.DataFrame()

        df_profile = pd.DataFrame([profile_summary])
        df_profile_series = pd.DataFrame()
        df_profile_phases = pd.DataFrame()
        df_profile_models = pd.DataFrame()

        modulation_shape_summary = modulation_shape_empty_dict()

        df_modulation_shape = pd.DataFrame([modulation_shape_summary])
        df_modulation_shape_spectrum = pd.DataFrame()
        df_modulation_shape_rolling = pd.DataFrame()
        df_modulation_shape_waveforms = pd.DataFrame()

        source_filter_summary = {
            "SFAMFM_Duration_s": np.nan,
            "SFAMFM_ReliabilityLabel": "not_available",
            "SFAMFM_InterpretationLabel": "not_run",
            "SFAMFM_AudioSR_Hz": np.nan,
            "SFAMFM_UsedOriginalSampleRate": False,
            "SFAMFM_AudioSource": "not_available",
            "SFAMFM_ObservedAM_SD_dB": np.nan,
            "SFAMFM_PredictedFilterAM_SD_dB": np.nan,
            "SFAMFM_ResidualAM_SD_dB": np.nan,
            "SFAMFM_PredictedFractionOfObservedVariance": np.nan,
            "SFAMFM_CommonModeAM_SD_dB": np.nan,
            "SFAMFM_HarmonicSpecificAM_SD_dB": np.nan,
            "SFAMFM_HarmonicSpecificFraction": np.nan,
            "SFAMFM_ClassificationBasis": "not_available",
            "SFAMFM_Observed_FM_AM_r": np.nan,
            "SFAMFM_Observed_FM_AM_Lag_s": np.nan,
            "SFAMFM_Observed_FM_AM_PLV": np.nan,
            "SFAMFM_Predicted_FM_AM_r": np.nan,
            "SFAMFM_Predicted_FM_AM_Lag_s": np.nan,
            "SFAMFM_Predicted_FM_AM_PLV": np.nan,
            "SFAMFM_Residual_FM_AM_r": np.nan,
            "SFAMFM_Residual_FM_AM_Lag_s": np.nan,
            "SFAMFM_Residual_FM_AM_PLV": np.nan,
            "SFAMFM_ValidHarmonics": 0,
            "SFAMFM_Notes": "Experimental source-filter AM/FM analysis was not run.",
        }

        df_source_filter_amfm = pd.DataFrame([source_filter_summary])
        df_source_filter_amfm_series = pd.DataFrame()
        df_source_filter_amfm_harmonics = pd.DataFrame()

        generated_extra = []

        reg_result = None
        dyn_result = None
        dyn_result_for_integrated = None
        integrated_result = None
        profile_result = None

        reg_t, reg_f0 = self._extract_selected_region_track(
            pitch_times_source,
            pitch_values_source,
            selected_regions,
        )

        f0_time_offset_s = self._selected_region_time_offset(
            pitch_times_source, pitch_values_source, selected_regions)

        valid_track = reg_t.size >= 5 and np.sum(np.isfinite(reg_f0) & (reg_f0 > 0)) >= 5

        # ------------------------------------------------------------
        # Regularity
        # ------------------------------------------------------------
        if valid_track:
            try:
                _rt = np.asarray(pitch_times_source, dtype=float)
                _rf = np.asarray(pitch_values_source, dtype=float)
                if selected_regions:
                    _rm = np.zeros(_rt.shape, dtype=bool)
                    for _a, _b in selected_regions:
                        _rm |= (_rt >= _a) & (_rt <= _b)
                    _rt, _rf = _rt[_rm], _rf[_rm]
                regularity_kwargs = dict(
                    resample_method=self.analysis_options.get("resample_method", "linear"),
                    resample_fs=100.0,
                    lowpass_cutoff_hz=20.0,
                    lowpass_order=4,
                    min_rate_hz=self.analysis_options.get("min_rate_hz", 2.0),
                    max_rate_hz=self.analysis_options.get("max_rate_hz", 15.0),
                    peak_prominence_cents=max(float(self.analysis_options.get("peak_prominence", 5.0)), 12.0),
                    min_extent_cents=max(float(self.analysis_options.get("min_half_extent", 10.0)), 12.0),
                    sampen_m=3,
                    sampen_r=0.1,
                    sampen_distance="chebyshev",
                    embedding_dimension=3,
                    embedding_delay=4,
                    target_recurrence_rate=0.05,
                    epsilon_step=0.05,
                    lmin=2,
                )
                reg_result = analyze_vibrato_regularity(_rt, _rf, **regularity_kwargs)

                regularity_summary = regularity_result_to_dict(reg_result)
                df_regularity = pd.DataFrame([regularity_summary])
                df_regularity.to_csv(paths["regularity_csv"], index=False)

                if generate_figures:
                    generated_extra.append(
                        plot_regularity_analysis(
                            reg_result,
                            filename=file_path,
                            save_path=paths["regularity_png"],
                            show_figure=False,
                        )
                    )

            except Exception as exc:
                print(f"[WARN] Regularity analysis failed: {exc}")
                df_regularity = pd.DataFrame([regularity_summary])
                df_regularity.to_csv(paths["regularity_csv"], index=False)
        else:
            df_regularity.to_csv(paths["regularity_csv"], index=False)

        # ------------------------------------------------------------
        # Dynamics
        # ------------------------------------------------------------
        if valid_track:
            try:
                selected_audio = self._extract_selected_audio_signal(audio_data, sr, selected_regions)
                # 2.2.0: the F0 track starts at its first valid frame; start
                # the audio at the same instant so AM and FM share one time axis.
                if selected_audio is not None and f0_time_offset_s > 0:
                    selected_audio = selected_audio[max(0, int(round(f0_time_offset_s * sr))):]

                dyn_options = {
                    "resample_fs": 100.0,
                    "resample_method": self.analysis_options.get("resample_method", "linear"),
                    "reference_window_s": self.analysis_options.get("dynamics_reference_window_s", 0.45),
                    "bandpass_low_hz": self.analysis_options.get("dynamics_bandpass_low_hz", 2.0),
                    "bandpass_high_hz": self.analysis_options.get("dynamics_bandpass_high_hz", 15.0),
                    "bandpass_order": int(self.analysis_options.get("bandpass_order", 4)),
                    "emergence_ratio": self.analysis_options.get("dynamics_emergence_ratio", 0.20),
                    "stable_extent_tolerance_ratio": self.analysis_options.get("dynamics_stable_extent_tolerance_ratio", 0.25),
                    "stable_rate_tolerance_ratio": self.analysis_options.get("dynamics_stable_rate_tolerance_ratio", 0.15),
                    "min_stable_duration_s": self.analysis_options.get("dynamics_min_stable_duration_s", 0.25),
                    "compute_amplitude_coupling": self.analysis_options.get("dynamics_compute_amplitude_coupling", True),
                    "feedback_style": "pedagogical",
                }

                dyn_result = analyze_vibrato_dynamics(
                    reg_t,
                    reg_f0,
                    audio_signal=selected_audio,
                    sr=sr,
                    options=dyn_options,
                )

                # 2.2.0 Core FM definition: "2.2" (default: corrected dynamics and
                # components, each selected region analysed on its own),
                # "2.0.3+period_sync" (2.1.x default) or "2.0.3" (published values).
                # The older switch corefm_2_0_3_compatibility=False also selects "2.2".
                corefm_definition = str(self.analysis_options.get("corefm_definition", "2.2"))
                if not bool(self.analysis_options.get("corefm_2_0_3_compatibility", True)):
                    corefm_definition = "2.2"
                dyn_result_for_integrated = dyn_result
                reg_result_for_integrated = reg_result
                if corefm_definition in ("2.0.3", "2.0.3+period_sync"):
                    legacy_options = dict(dyn_options)
                    legacy_options.update(DYNAMICS_2_0_3_COMPATIBILITY_OPTIONS)
                    legacy_options["period_synchronous_tracks"] = corefm_definition == "2.0.3+period_sync"
                    dyn_result_for_integrated = analyze_vibrato_dynamics(
                        reg_t, reg_f0, audio_signal=selected_audio, sr=sr, options=legacy_options)
                elif selected_regions and len(selected_regions) > 1:
                    dyn_result_for_integrated, reg_result_for_integrated = [], []
                    for region in sorted(selected_regions, key=lambda x: x[0]):
                        r_t, r_f0 = self._extract_selected_region_track(
                            pitch_times_source, pitch_values_source, [region])
                        if r_t.size < 5:
                            continue
                        r_audio = self._extract_selected_audio_signal(audio_data, sr, [region])
                        try:
                            r_reg = analyze_vibrato_regularity(r_t, r_f0, **regularity_kwargs)
                        except Exception:
                            r_reg = None
                        dyn_result_for_integrated.append(analyze_vibrato_dynamics(
                            r_t, r_f0, audio_signal=r_audio, sr=sr, options=dyn_options))
                        reg_result_for_integrated.append(r_reg)
                    if not dyn_result_for_integrated:
                        dyn_result_for_integrated, reg_result_for_integrated = dyn_result, reg_result

                dynamics_summary = dynamics_result_to_dict(dyn_result)
                df_dynamics = pd.DataFrame([dynamics_summary])
                df_dynamics.to_csv(paths["dynamics_csv"], index=False)

                df_dynamics_phases = phases_to_dataframe(dyn_result)
                if not df_dynamics_phases.empty:
                    df_dynamics_phases.to_csv(paths["dynamics_phases_csv"], index=False)

                df_dynamics_series = dynamics_series_to_dataframe(dyn_result)
                if not df_dynamics_series.empty:
                    df_dynamics_series.to_csv(paths["dynamics_series_csv"], index=False)

                if generate_figures:
                    dyn_png = plot_vibrato_dynamics_panel(
                        dyn_result,
                        filename=file_path,
                        save_path=paths["dynamics_png"],
                        show_figure=False,
                    )
                    generated_extra.append(dyn_png)



            except Exception as exc:
                print(f"[WARN] Dynamics analysis failed: {exc}")
                traceback.print_exc()
                df_dynamics = pd.DataFrame([dynamics_summary])
                df_dynamics.to_csv(paths["dynamics_csv"], index=False)
                df_dynamics_phases = pd.DataFrame()
                df_dynamics_series = pd.DataFrame()

        # ------------------------------------------------------------
        # Experimental (2.2.0): cycle-to-cycle periodicity
        # ------------------------------------------------------------
        # Same selected-region F0 track as the dynamics module. Each selected
        # region is analysed on its own and the regions are combined by number
        # of cycle pairs (never paired across regions). It changes no other
        # value; any failure leaves the NaN defaults.
        self._periodicity_summary_last = periodicity_empty_dict()
        try:
            if analyze_periodicity is not None:
                _per_regions = sorted(selected_regions, key=lambda x: x[0]) if selected_regions else [None]
                _per_results = []
                for _region in _per_regions:
                    _p_t, _p_f0 = self._extract_selected_region_track(
                        pitch_times_source, pitch_values_source, [_region] if _region is not None else [])
                    if _p_t.size < 8:
                        continue
                    _per_results.append(analyze_periodicity(_p_t, _p_f0, unit="hz"))
                if _per_results:
                    periodicity_summary = combine_periodicity_summaries(
                        [periodicity_result_to_dict(_r) for _r in _per_results])
                else:
                    periodicity_summary = periodicity_empty_dict("too_short")
                self._periodicity_summary_last = periodicity_summary
                if not self.user_mode:
                    pd.DataFrame([{"File_Name": os.path.basename(file_path), **periodicity_summary}]).to_csv(
                        paths["periodicity_csv"], index=False)
                    if generate_figures and _per_results:
                        _per_shown = max(_per_results, key=lambda _r: _r.get("pairs", 0))
                        generated_extra.append(plot_periodicity_panel(
                            _per_shown,
                            filename=file_path,
                            save_path=paths["periodicity_png"],
                            summary=periodicity_summary,
                            show_figure=False,
                        ))
        except Exception as exc:
            print(f"[WARN] Experimental periodicity analysis failed: {exc}")
            traceback.print_exc()

        # ------------------------------------------------------------
        # Integrated regularity
        # ------------------------------------------------------------
        if dyn_result_for_integrated is not None:
            try:
                integrated_result = analyze_integrated_vibrato_regularity(
                    dynamics_result=dyn_result_for_integrated,
                    regularity_result=reg_result_for_integrated,
                    options={
                        "rolling_window_s": 0.50,
                        "rolling_step_s": 0.10,
                        "rolling_min_valid_fraction": 0.50,
                    },
                )

                integrated_summary = integrated_regularity_result_to_dict(integrated_result)
                df_integrated = pd.DataFrame([integrated_summary])
                df_integrated.to_csv(paths["integrated_csv"], index=False)

                df_integrated_series = integrated_regularity_series_to_dataframe(integrated_result)
                if not df_integrated_series.empty:
                    df_integrated_series.to_csv(paths["integrated_series_csv"], index=False)

                df_integrated_rolling = integrated_regularity_rolling_to_dataframe(integrated_result)
                if not df_integrated_rolling.empty:
                    df_integrated_rolling.to_csv(paths["integrated_rolling_csv"], index=False)

                if generate_figures:
                    generated_extra.append(
                        plot_integrated_regularity_panel(
                            integrated_result,
                            filename=file_path,
                            save_path=paths["integrated_png"],
                            show_figure=False,
                        )
                    )

            except Exception as exc:
                print(f"[WARN] Integrated regularity analysis failed: {exc}")
                traceback.print_exc()
                df_integrated = pd.DataFrame([integrated_summary])
                df_integrated.to_csv(paths["integrated_csv"], index=False)
                df_integrated_series = pd.DataFrame()
                df_integrated_rolling = pd.DataFrame()
        else:
            df_integrated.to_csv(paths["integrated_csv"], index=False)

        # ------------------------------------------------------------
        # Optional Modulation Shape analysis
        # ------------------------------------------------------------
        if dyn_result is not None and bool(self.analysis_options.get("enable_modulation_shape", False)):
            shape_result = None

            try:
                shape_options = {
                    "min_mod_freq_hz": float(self.analysis_options.get("modulation_shape_min_freq_hz", 2.0)),
                    "max_mod_freq_hz": float(self.analysis_options.get("modulation_shape_max_freq_hz", 15.0)),
                    "compute_rolling_shape": bool(self.analysis_options.get("modulation_shape_compute_rolling", True)),
                    "rolling_window_s": float(self.analysis_options.get("modulation_shape_rolling_window_s", 0.80)),
                    "rolling_step_s": float(self.analysis_options.get("modulation_shape_rolling_step_s", 0.10)),
                }

                # Some versions of vibrato_modulation_shape.py accept filename,
                # others do not. Keep compatibility with both.
                try:
                    shape_result = analyze_modulation_shape_from_dynamics(
                        dynamics_result=dyn_result,
                        filename=file_path,
                        options=shape_options,
                    )
                except TypeError:
                    shape_result = analyze_modulation_shape_from_dynamics(
                        dynamics_result=dyn_result,
                        options=shape_options,
                    )

                # Core result succeeded. From here onward, do not let secondary
                # export/plot errors overwrite the valid summary.
                modulation_shape_summary = modulation_shape_result_to_dict(shape_result)
                df_modulation_shape = pd.DataFrame([modulation_shape_summary])
                df_modulation_shape.to_csv(paths["modulation_shape_csv"], index=False)

            except Exception as exc:
                print(f"[WARN] Modulation shape core analysis failed: {exc}")
                traceback.print_exc()

                modulation_shape_summary["ModShape_ShapeLabel"] = "analysis_failed"
                modulation_shape_summary["ModShape_ReliabilityLabel"] = "failed"
                modulation_shape_summary["ModShape_Notes"] = str(exc)

                df_modulation_shape = pd.DataFrame([modulation_shape_summary])
                df_modulation_shape.to_csv(paths["modulation_shape_csv"], index=False)

                shape_result = None

            # --------------------------------------------------------
            # Secondary modulation-shape exports.
            # These should never turn a valid core result into failure.
            # --------------------------------------------------------
            if shape_result is not None:
                try:
                    df_modulation_shape_spectrum = modulation_shape_spectrum_to_dataframe(shape_result)
                    df_modulation_shape_spectrum.to_csv(paths["modulation_shape_spectrum_csv"], index=False)
                except Exception as exc:
                    print(f"[WARN] Modulation shape spectrum export failed: {exc}")
                    traceback.print_exc()
                    df_modulation_shape_spectrum = pd.DataFrame()
                    df_modulation_shape_spectrum.to_csv(paths["modulation_shape_spectrum_csv"], index=False)

                try:
                    df_modulation_shape_rolling = modulation_shape_rolling_to_dataframe(shape_result)
                    df_modulation_shape_rolling.to_csv(paths["modulation_shape_rolling_csv"], index=False)
                except Exception as exc:
                    print(f"[WARN] Modulation shape rolling export failed: {exc}")
                    traceback.print_exc()
                    df_modulation_shape_rolling = pd.DataFrame()
                    df_modulation_shape_rolling.to_csv(paths["modulation_shape_rolling_csv"], index=False)

                try:
                    df_modulation_shape_waveforms = modulation_shape_waveforms_to_dataframe(shape_result)
                    df_modulation_shape_waveforms.to_csv(paths["modulation_shape_waveforms_csv"], index=False)
                except Exception as exc:
                    print(f"[WARN] Modulation shape waveform export failed: {exc}")
                    traceback.print_exc()
                    df_modulation_shape_waveforms = pd.DataFrame()
                    df_modulation_shape_waveforms.to_csv(paths["modulation_shape_waveforms_csv"], index=False)

                if generate_figures:
                    try:
                        mod_png = plot_modulation_shape_panel(
                            shape_result,
                            filename=file_path,
                            save_path=paths["modulation_shape_png"],
                            show_figure=False,
                        )
                        generated_extra.append(mod_png)
                    except Exception as exc:
                        print(f"[WARN] Modulation shape plot failed: {exc}")
                        traceback.print_exc()

        else:
            df_modulation_shape.to_csv(paths["modulation_shape_csv"], index=False)
            df_modulation_shape_spectrum.to_csv(paths["modulation_shape_spectrum_csv"], index=False)
            df_modulation_shape_rolling.to_csv(paths["modulation_shape_rolling_csv"], index=False)
            df_modulation_shape_waveforms.to_csv(paths["modulation_shape_waveforms_csv"], index=False)

        # ------------------------------------------------------------
        # Optional experimental source-filter AM/FM analysis
        # ------------------------------------------------------------
        if dyn_result is not None and bool(self.analysis_options.get("enable_source_filter_amfm", False)):
            try:
                # For the experimental source-filter AM/FM module, prefer the
                # original file sample rate. This preserves high-frequency
                # harmonic information without changing the main VibratoScope
                # pitch, playback, spectrogram, or cycle-analysis pipeline.
                #
                # Main analysis audio may still be 22050 Hz. This is fine for
                # F0/vibrato tracking, but source-filter harmonic tracking is
                # better performed from the original-rate audio when possible.
                sf_audio_data = audio_data
                sf_sr = sr
                sf_audio_source = "analysis_audio"
                sf_used_original_sr = False

                try:
                    if file_path and os.path.isfile(file_path):
                        sf_audio_data, sf_sr = load_audio(file_path, sr=None)
                        sf_audio_source = "original_file_sample_rate"
                        sf_used_original_sr = bool(
                            sr is not None
                            and sf_sr is not None
                            and int(sf_sr) != int(sr)
                        )
                        print(
                            "[INFO] Source-filter AM/FM using original sample rate audio: "
                            f"{sf_sr} Hz"
                        )
                except Exception as load_exc:
                    print(
                        "[WARN] Could not load original-rate audio for source-filter AM/FM. "
                        f"Falling back to analysis audio: {load_exc}"
                    )
                    sf_audio_data = audio_data
                    sf_sr = sr
                    sf_audio_source = "analysis_audio_fallback"
                    sf_used_original_sr = False

                selected_audio = self._extract_selected_audio_signal(
                    sf_audio_data,
                    sf_sr,
                    selected_regions,
                )

                if selected_audio is None or sf_sr is None:
                    raise ValueError("Raw audio is not available for source-filter AM/FM analysis.")

                sf_options = {
                    "max_harmonic": int(self.analysis_options.get("source_filter_amfm_max_harmonic", 12)),
                    "max_frequency_hz": float(self.analysis_options.get("source_filter_amfm_max_frequency_hz", 5000.0)),
                    "window_ms": float(self.analysis_options.get("source_filter_amfm_window_ms", 46.0)),
                    "step_ms": float(self.analysis_options.get("source_filter_amfm_step_ms", 5.0)),
                    "bandpass_low_hz": float(self.analysis_options.get("source_filter_amfm_bandpass_low_hz", 2.0)),
                    "bandpass_high_hz": float(self.analysis_options.get("source_filter_amfm_bandpass_high_hz", 15.0)),
                    "bandpass_order": int(self.analysis_options.get("source_filter_amfm_bandpass_order", 4)),
                    "min_valid_harmonics": int(self.analysis_options.get("source_filter_amfm_min_valid_harmonics", 3)),
                }

                sf_result = analyze_source_filter_amfm_from_dynamics(
                    dynamics_result=dyn_result,
                    audio_signal=selected_audio,
                    sr=sf_sr,
                    options=sf_options,
                    time_offset_s=f0_time_offset_s,
                )

                source_filter_summary = source_filter_amfm_result_to_dict(sf_result)

                # Add audio provenance metadata for the experimental module.
                source_filter_summary.update({
                    "SFAMFM_AudioSR_Hz": float(sf_sr) if sf_sr is not None else np.nan,
                    "SFAMFM_UsedOriginalSampleRate": bool(sf_used_original_sr),
                    "SFAMFM_AudioSource": sf_audio_source,
                })

                df_source_filter_amfm = pd.DataFrame([source_filter_summary])
                df_source_filter_amfm.to_csv(paths["source_filter_amfm_csv"], index=False)

                df_source_filter_amfm_series = source_filter_amfm_series_to_dataframe(sf_result)
                df_source_filter_amfm_series.to_csv(paths["source_filter_amfm_series_csv"], index=False)

                if bool(self.analysis_options.get("source_filter_amfm_export_harmonic_table", True)):
                    df_source_filter_amfm_harmonics = source_filter_amfm_harmonics_to_dataframe(sf_result)
                    df_source_filter_amfm_harmonics.to_csv(paths["source_filter_amfm_harmonics_csv"], index=False)

                if generate_figures:
                    generated_extra.append(
                        plot_source_filter_amfm_panel(
                            sf_result,
                            filename=file_path,
                            save_path=paths["source_filter_amfm_png"],
                            show_figure=False,
                        )
                    )

            except Exception as exc:
                print(f"[WARN] Source-filter AM/FM analysis failed: {exc}")
                traceback.print_exc()
                source_filter_summary["SFAMFM_InterpretationLabel"] = "analysis_failed"
                source_filter_summary["SFAMFM_Notes"] = str(exc)
                df_source_filter_amfm = pd.DataFrame([source_filter_summary])
                df_source_filter_amfm.to_csv(paths["source_filter_amfm_csv"], index=False)

        else:
            df_source_filter_amfm.to_csv(paths["source_filter_amfm_csv"], index=False)

        # ------------------------------------------------------------
        # Research profile module
        # ------------------------------------------------------------
        run_research_profile = bool(
            self.analysis_options.get("enable_research_profile", False)
        )

        if valid_track and run_research_profile:
            try:
                profile_summary["Research_ModeEnabled"] = True
                profile_summary["Research_ModeNote"] = "Research profile mode was enabled."

                profile_result = analyze_research_profile(
                    times=reg_t,
                    pitch_hz=reg_f0,
                    filename=file_path,
                    options={
                        "resample_method": self.analysis_options.get("resample_method", "linear"),
                        "peak_prominence_cents": max(
                            float(self.analysis_options.get("peak_prominence", 5.0)),
                            8.0,
                        ),
                        "peak_distance_samples": int(
                            self.analysis_options.get("peak_distance", 5)
                        ),
                        "bandpass_low_hz": float(
                            self.analysis_options.get("dynamics_bandpass_low_hz", 2.0)
                        ),
                        "bandpass_high_hz": float(
                            self.analysis_options.get("dynamics_bandpass_high_hz", 15.0)
                        ),
                        "bandpass_order": int(
                            self.analysis_options.get("bandpass_order", 4)
                        ),
                        "min_cycles_for_analysis": 6,
                    },
                )

                # Full research export dictionary
                research_dict = research_profile_result_to_dict(profile_result)

                # GUI-facing summary keys expected elsewhere in the GUI
                full_vs_steady_delta = profile_result.full_vs_steady_hoe_delta_percent

                if np.isfinite(full_vs_steady_delta):
                    if full_vs_steady_delta > 10.0:
                        full_vs_steady_label = "steady_wider_than_full"
                    elif full_vs_steady_delta < -10.0:
                        full_vs_steady_label = "full_wider_than_steady"
                    else:
                        full_vs_steady_label = "similar_full_and_steady"
                else:
                    full_vs_steady_label = "not_available"

                profile_summary = {
                    **research_dict,
                    "Research_ModeEnabled": True,
                    "Research_ModeNote": "Research profile mode was enabled.",
                    "Profile_Label": profile_result.profile_label,
                    "Profile_FullVsSteady_Label": full_vs_steady_label,

                    # Descriptive trend descriptor.
                    # This is not model fitting and does not use AIC, BIC, or 4PL.
                    "Profile_PrimaryTrendDescriptor": profile_result.hoe_trend_label,
                    "Profile_PrimaryTrendSource": "HoE_descriptive_trend",
                    "Profile_HoETrendLabel": profile_result.hoe_trend_label,
                    "Profile_rHETrendLabel": profile_result.rhe_trend_label,
                    "Profile_RateTrendLabel": profile_result.rate_trend_label,
                    "Profile_DescriptorBasis": "descriptive_rule_based_trend_no_AIC_BIC_4PL",

                    "Profile_OnsetDuration_s": profile_result.onset_transition_duration_s,
                    "Profile_OnsetTransitionDuration_s": profile_result.onset_transition_duration_s,
                    "Profile_FullMeanHoE_cents": profile_result.full_mean_hoe_cents,
                    "Profile_SteadyMeanHoE_cents": profile_result.steady_mean_hoe_cents,
                    "Profile_FullMeanRHE_cents": profile_result.full_mean_rhe_cents,
                    "Profile_SteadyMeanRHE_cents": profile_result.steady_mean_rhe_cents,
                    "Profile_QCFlags": " | ".join(profile_result.qc_flags),
                }

                df_profile = pd.DataFrame([profile_summary])
                df_profile.to_csv(paths["profile_csv"], index=False)

                df_profile_series = profile_series_to_dataframe(profile_result)
                if not df_profile_series.empty:
                    df_profile_series.to_csv(paths["profile_series_csv"], index=False)

                df_profile_phases = profile_segment_summary_to_dataframe(profile_result)
                if not df_profile_phases.empty:
                    df_profile_phases.to_csv(paths["profile_phases_csv"], index=False)

                df_profile_models = profile_trend_descriptors_to_dataframe(profile_result)

                if df_profile_models is not None and not df_profile_models.empty:
                    df_profile_models.to_csv(
                        paths["profile_trend_descriptors_csv"],
                        index=False,
                    )

                if generate_figures:
                    generated_extra.append(
                        plot_research_profile_panel(
                            profile_result,
                            filename=file_path,
                            save_path=paths["profile_png"],
                            show_figure=False,
                        )
                    )

            except Exception as exc:
                print(f"[WARN] Research profile analysis failed: {exc}")
                traceback.print_exc()

                profile_summary["Research_ModeEnabled"] = True
                profile_summary["Research_ModeNote"] = (
                    "Research profile mode was enabled, but the module failed."
                )
                profile_summary["Profile_Label"] = "research_mode_failed"

                df_profile = pd.DataFrame([profile_summary])
                df_profile.to_csv(paths["profile_csv"], index=False)

        else:
            if not run_research_profile:
                profile_summary["Research_ModeEnabled"] = False
                profile_summary["Research_ModeNote"] = (
                    "Research profile mode was disabled. HoE/rHE research descriptors "
                    "were not computed."
                )
                profile_summary["Profile_Label"] = "not_run_research_mode_disabled"
            else:
                profile_summary["Research_ModeEnabled"] = False
                profile_summary["Research_ModeNote"] = (
                    "Research profile mode could not be run because the pitch track was not valid."
                )
                profile_summary["Profile_Label"] = "not_available"

            df_profile = pd.DataFrame([profile_summary])
            df_profile.to_csv(paths["profile_csv"], index=False)

        return (
            regularity_summary,
            dynamics_summary,
            integrated_summary,
            profile_summary,
            df_regularity,
            df_dynamics,
            df_dynamics_series,
            df_dynamics_phases,
            df_integrated,
            df_integrated_series,
            df_integrated_rolling,
            df_profile,
            df_profile_series,
            df_profile_phases,
            df_profile_models,
            df_modulation_shape,
            df_modulation_shape_spectrum,
            df_modulation_shape_rolling,
            df_modulation_shape_waveforms,
            df_source_filter_amfm,
            df_source_filter_amfm_series,
            df_source_filter_amfm_harmonics,
            generated_extra,
        )

    def _save_batch_regularity_pca_outputs(self, df_summary_all, save_dir, generate_plot=True, save_csv=True):
        """
        Save batch PCA outputs for Acosta/Daffern-like nonlinear regularity features.

        This function keeps regularity.py as the feature/PCA engine and improves
        only the GUI-side export and quality control.

        Important:
        - PCA is only meaningful in batch or multi-sample mode.
        - PC1 sign is mathematically arbitrary, so we create an oriented PC1 where
          higher values mean higher regularity according to:
              higher DET and L
              lower SampEn, jitter, shimmer
        - The 0-100 score is a batch-relative normalized score derived from oriented PC1.
        - Low-quality samples are excluded before PCA.
        """
        generated = []

        if df_summary_all is None or df_summary_all.empty:
            return pd.DataFrame(), generated

        try:
            # ------------------------------------------------------------
            # QC thresholds
            # ------------------------------------------------------------
            min_cycles_for_pca = 5
            min_samples_for_pca = 3
            recommended_samples_for_interpretation = 10

            # ------------------------------------------------------------
            # Feature set matching the Acosta/Daffern-like PCA layer
            # ------------------------------------------------------------
            feature_columns = [
                "Regularity_MeanRate_Hz",
                "Regularity_MeanHalfExtent_cents",
                "Regularity_Jitter_Local_%",
                "Regularity_Shimmer_Local_%",
                "Regularity_SampEn",
                "Regularity_DET",
                "Regularity_L",
            ]

            df_summary_all = df_summary_all.copy()

            # Backward compatibility:
            # Some older exports may still use Regularity_MeanExtent_cents.
            if (
                "Regularity_MeanHalfExtent_cents" not in df_summary_all.columns
                and "Regularity_MeanExtent_cents" in df_summary_all.columns
            ):
                df_summary_all["Regularity_MeanHalfExtent_cents"] = df_summary_all["Regularity_MeanExtent_cents"]

            available_features = [c for c in feature_columns if c in df_summary_all.columns]

            if len(available_features) < 2:
                raise ValueError("Not enough PCA feature columns are available.")

            # ------------------------------------------------------------
            # Helper functions for robust QC
            # ------------------------------------------------------------
            def _first_existing_column(candidates):
                for c in candidates:
                    if c in df_summary_all.columns:
                        return c
                return None

            def _norm_text(value):
                if value is None:
                    return ""
                if isinstance(value, float) and np.isnan(value):
                    return ""
                return str(value).strip().lower().replace(" ", "_").replace("-", "_")

            def _is_false_like(value):
                txt = _norm_text(value)
                return txt in {"false", "0", "no", "none", "nan", "not_available", "absent"}

            cycles_col = _first_existing_column([
                "NumCycles",
                "Regularity_NumCycles",
                "Regularity_Cycles",
                "Cycles",
                "Cycle_Count",
            ])

            reliability_col = _first_existing_column([
                "Regularity_Reliability",
                "Regularity_ReliabilityLabel",
                "Reliability",
            ])

            label_col = _first_existing_column([
                "Regularity_Label",
                "RegularityLabel",
                "Label",
            ])

            has_vibrato_col = _first_existing_column([
                "HasVibrato",
                "Has_Vibrato",
                "VibratoPresent",
            ])

            # ------------------------------------------------------------
            # Build QC report over all batch rows
            # ------------------------------------------------------------
            qc_rows = []

            for idx, row in df_summary_all.iterrows():
                reasons = []

                file_name = row.get("File_Name", row.get("Filename", f"row_{idx}"))

                # Feature validity
                valid_feature_count = 0
                for feat in available_features:
                    try:
                        value = float(row.get(feat, np.nan))
                        if np.isfinite(value):
                            valid_feature_count += 1
                        else:
                            reasons.append(f"invalid_feature:{feat}")
                    except Exception:
                        reasons.append(f"invalid_feature:{feat}")

                if valid_feature_count < len(available_features):
                    # Do not repeat too much in the reason string.
                    pass

                # Cycle count
                cycles_value = np.nan
                if cycles_col is not None:
                    try:
                        cycles_value = float(row.get(cycles_col, np.nan))
                        if not np.isfinite(cycles_value):
                            reasons.append("cycle_count_not_finite")
                        elif cycles_value < min_cycles_for_pca:
                            reasons.append(f"too_few_cycles:<{min_cycles_for_pca}")
                    except Exception:
                        reasons.append("cycle_count_invalid")
                else:
                    # Do not exclude just because the column is missing,
                    # but document it.
                    reasons.append("cycle_count_column_missing")

                # Reliability
                reliability_value = row.get(reliability_col, "") if reliability_col is not None else ""
                reliability_txt = _norm_text(reliability_value)

                low_reliability_values = {
                    "low",
                    "failed",
                    "failure",
                    "not_available",
                    "insufficient",
                    "insufficient_data",
                    "poor",
                }

                if reliability_txt in low_reliability_values:
                    reasons.append(f"low_regulariy_reliability:{reliability_txt}")

                # Regularity label
                label_value = row.get(label_col, "") if label_col is not None else ""
                label_txt = _norm_text(label_value)

                bad_label_values = {
                    "insufficient_data",
                    "failed",
                    "failure",
                    "not_available",
                    "no_vibrato",
                    "invalid",
                }

                if label_txt in bad_label_values:
                    reasons.append(f"excluded_regulariy_label:{label_txt}")

                # HasVibrato
                if has_vibrato_col is not None and _is_false_like(row.get(has_vibrato_col, "")):
                    reasons.append("has_vibrato_false")

                # Final finite feature check
                feature_values = []
                for feat in available_features:
                    try:
                        feature_values.append(float(row.get(feat, np.nan)))
                    except Exception:
                        feature_values.append(np.nan)

                all_features_finite = bool(np.all(np.isfinite(feature_values)))

                if not all_features_finite:
                    reasons.append("not_all_pca_features_finite")

                include = all_features_finite

                # Exclude only hard reasons.
                hard_exclusion_tokens = [
                    "too_few_cycles",
                    "cycle_count_not_finite",
                    "cycle_count_invalid",
                    "low_regulariy_reliability",
                    "excluded_regulariy_label",
                    "has_vibrato_false",
                    "not_all_pca_features_finite",
                ]

                for token in hard_exclusion_tokens:
                    if any(str(r).startswith(token) for r in reasons):
                        include = False
                        break

                # If the only issue is missing cycle-count column, allow inclusion.
                if reasons == ["cycle_count_column_missing"] and all_features_finite:
                    include = True

                qc_rows.append({
                    "RowIndex": idx,
                    "File_Name": file_name,
                    "PCA_QC_Include": bool(include),
                    "PCA_QC_Reason": "; ".join(reasons) if reasons else "included",
                    "PCA_QC_NumCyclesColumn": cycles_col if cycles_col is not None else "not_found",
                    "PCA_QC_NumCyclesValue": cycles_value,
                    "PCA_QC_MinCyclesRequired": min_cycles_for_pca,
                    "PCA_QC_ReliabilityColumn": reliability_col if reliability_col is not None else "not_found",
                    "PCA_QC_ReliabilityValue": reliability_value,
                    "PCA_QC_LabelColumn": label_col if label_col is not None else "not_found",
                    "PCA_QC_LabelValue": label_value,
                    "PCA_QC_HasVibratoColumn": has_vibrato_col if has_vibrato_col is not None else "not_found",
                    "PCA_QC_HasVibratoValue": row.get(has_vibrato_col, "") if has_vibrato_col is not None else "",
                    "PCA_QC_ValidFeatureCount": valid_feature_count,
                    "PCA_QC_TotalFeatureCount": len(available_features),
                })

            qc_df = pd.DataFrame(qc_rows)

            included_mask = qc_df["PCA_QC_Include"].to_numpy(dtype=bool)
            n_valid_for_pca = int(np.sum(included_mask))
            n_total = int(len(qc_df))

            qc_df["PCA_QC_TotalRowsInBatch"] = n_total
            qc_df["PCA_QC_ValidRowsForPCA"] = n_valid_for_pca
            qc_df["PCA_QC_MinSamplesForPCA"] = min_samples_for_pca
            qc_df["PCA_QC_RecommendedSamplesForInterpretation"] = recommended_samples_for_interpretation

            if n_valid_for_pca < min_samples_for_pca:
                interpretation_warning = (
                    f"PCA was not computed because only {n_valid_for_pca} valid samples "
                    f"remained after QC. At least {min_samples_for_pca} are required."
                )
            elif n_valid_for_pca < recommended_samples_for_interpretation:
                interpretation_warning = (
                    f"Exploratory PCA only: {n_valid_for_pca} valid samples remained after QC. "
                    f"At least {recommended_samples_for_interpretation} are recommended for interpretation."
                )
            else:
                interpretation_warning = "PCA sample size is acceptable for exploratory interpretation."

            qc_df["PCA_QC_InterpretationWarning"] = interpretation_warning

            qc_csv = os.path.join(save_dir, "batch_regularity_pca_qc_report.csv")

            if save_csv:
                qc_df.to_csv(qc_csv, index=False)
                generated.append(qc_csv)

            # ------------------------------------------------------------
            # Stop if not enough valid samples remain
            # ------------------------------------------------------------
            if n_valid_for_pca < min_samples_for_pca:
                warning_csv = os.path.join(save_dir, "batch_regularity_pca_not_computed.csv")
                warning_df = pd.DataFrame([{
                    "PCA_Computed": False,
                    "TotalRowsInBatch": n_total,
                    "ValidRowsAfterQC": n_valid_for_pca,
                    "MinimumSamplesRequired": min_samples_for_pca,
                    "RecommendedSamplesForInterpretation": recommended_samples_for_interpretation,
                    "Reason": interpretation_warning,
                }])

                if save_csv:
                    warning_df.to_csv(warning_csv, index=False)
                    generated.append(warning_csv)

                print(f"[WARN] {interpretation_warning}")
                return pd.DataFrame(), generated

            # ------------------------------------------------------------
            # Fit PCA only on included rows
            # ------------------------------------------------------------
            included_indices = qc_df.loc[included_mask, "RowIndex"].tolist()
            pca_input = df_summary_all.loc[included_indices].copy()

            pca_info = fit_batch_regularity_pca(
                pca_input,
                feature_columns=available_features,
            )

            scores_df = pca_info["scores_df"].copy()
            loadings = np.asarray(pca_info["loadings"], dtype=float)
            explained_variance = np.asarray(pca_info.get("explained_variance", []), dtype=float)
            evr = np.asarray(pca_info["explained_variance_ratio"], dtype=float)
            pca_mean = np.asarray(pca_info.get("mean_", []), dtype=float)
            pca_scale = np.asarray(pca_info.get("scale_", []), dtype=float)

            # Make sure useful metadata columns are present in the PCA export.
            for col in pca_input.columns:
                if col not in scores_df.columns:
                    try:
                        scores_df[col] = pca_input[col].values
                    except Exception:
                        pass

            # Add QC metadata to included scores.
            qc_included = qc_df.loc[included_mask].reset_index(drop=True)
            scores_df = scores_df.reset_index(drop=True)

            for col in qc_included.columns:
                if col not in scores_df.columns:
                    scores_df[col] = qc_included[col].values

            # ------------------------------------------------------------
            # Orient PC1 so that higher values mean higher regularity.
            # PCA sign is arbitrary, so this is necessary.
            # ------------------------------------------------------------
            orientation_score = 0.0

            def _pc1_loading(feature_name):
                if feature_name not in available_features:
                    return 0.0
                idx = available_features.index(feature_name)
                if loadings.ndim != 2 or loadings.shape[1] < 1:
                    return 0.0
                return float(loadings[idx, 0])

            # Higher DET and L should increase regularity.
            orientation_score += _pc1_loading("Regularity_DET")
            orientation_score += _pc1_loading("Regularity_L")

            # Higher SampEn, jitter and shimmer should reduce regularity.
            orientation_score -= _pc1_loading("Regularity_SampEn")
            orientation_score -= _pc1_loading("Regularity_Jitter_Local_%")
            orientation_score -= _pc1_loading("Regularity_Shimmer_Local_%")

            pc1_orientation = -1.0 if orientation_score < 0 else 1.0

            if "Regularity_PC1" in scores_df.columns:
                scores_df["Regularity_PC1_RegularityDirection"] = (
                    pc1_orientation * scores_df["Regularity_PC1"].astype(float)
                )

                pc1_dir = scores_df["Regularity_PC1_RegularityDirection"].to_numpy(dtype=float)
                valid_pc1 = np.isfinite(pc1_dir)

                scores_df["Regularity_PCA_PC1_Score_0_100"] = np.nan

                if np.sum(valid_pc1) >= 2:
                    pc1_min = float(np.nanmin(pc1_dir[valid_pc1]))
                    pc1_max = float(np.nanmax(pc1_dir[valid_pc1]))

                    if pc1_max > pc1_min:
                        scores_df.loc[valid_pc1, "Regularity_PCA_PC1_Score_0_100"] = (
                            100.0
                            * (pc1_dir[valid_pc1] - pc1_min)
                            / (pc1_max - pc1_min)
                        )
                    else:
                        # All valid samples have the same PC1 value.
                        scores_df.loc[valid_pc1, "Regularity_PCA_PC1_Score_0_100"] = 50.0

                def _pca_label(value):
                    try:
                        v = float(value)
                    except Exception:
                        return "not_available"

                    if not np.isfinite(v):
                        return "not_available"
                    if v < 20:
                        return "very_low_pca_regularity"
                    if v < 40:
                        return "low_pca_regularity"
                    if v < 60:
                        return "moderate_pca_regularity"
                    if v < 80:
                        return "high_pca_regularity"
                    return "very_high_pca_regularity"

                scores_df["Regularity_PCA_PC1_Label"] = [
                    _pca_label(v) for v in scores_df["Regularity_PCA_PC1_Score_0_100"].values
                ]

            else:
                scores_df["Regularity_PC1_RegularityDirection"] = np.nan
                scores_df["Regularity_PCA_PC1_Score_0_100"] = np.nan
                scores_df["Regularity_PCA_PC1_Label"] = "not_available"

            scores_df["Regularity_PCA_InterpretationWarning"] = interpretation_warning
            scores_df["Regularity_PCA_ValidRowsForPCA"] = n_valid_for_pca
            scores_df["Regularity_PCA_TotalRowsInBatch"] = n_total
            scores_df["Regularity_PCA_MinCyclesRequired"] = min_cycles_for_pca

            # ------------------------------------------------------------
            # Export PCA scores
            # ------------------------------------------------------------
            pc_cols = [c for c in scores_df.columns if c.startswith("Regularity_PC")]

            pca_score_cols = [
                "Regularity_PC1_RegularityDirection",
                "Regularity_PCA_PC1_Score_0_100",
                "Regularity_PCA_PC1_Label",
                "Regularity_PCA_InterpretationWarning",
                "Regularity_PCA_ValidRowsForPCA",
                "Regularity_PCA_TotalRowsInBatch",
                "Regularity_PCA_MinCyclesRequired",
            ]

            score_export_cols = ["File_Name"] if "File_Name" in scores_df.columns else []
            score_export_cols += available_features
            score_export_cols += [c for c in pc_cols if c not in score_export_cols]
            score_export_cols += [c for c in pca_score_cols if c in scores_df.columns and c not in score_export_cols]

            extra_label_cols = [
                "Regularity_Label",
                "Regularity_Reliability",
                "PitchMethod",
                "ExtentMode",
                "ExtentSource",
                "HasVibrato",
                "NumCycles",
                "Duration_s",
                "Integrated_CoreFMRegularityIndex",
                "Integrated_CoreFMLabel",
                "Integrated_ExtendedVibratoOrganizationIndex",
                "Integrated_ExtendedVibratoOrganizationLabel",
                "ModShape_ShapeLabel",
                "ModShape_ReliabilityLabel",
                "SFAMFM_InterpretationLabel",
                "SFAMFM_ReliabilityLabel",
                "PCA_QC_Reason",
                "PCA_QC_NumCyclesValue",
                "PCA_QC_ReliabilityValue",
                "PCA_QC_LabelValue",
                "PCA_QC_InterpretationWarning",
            ]

            for col in extra_label_cols:
                if col in scores_df.columns and col not in score_export_cols:
                    score_export_cols.append(col)

            scores_export = scores_df[score_export_cols].copy()

            # ------------------------------------------------------------
            # Export loadings, explained variance, scaler parameters,
            # and orientation notes
            # ------------------------------------------------------------
            pc_names = [f"PC{i + 1}" for i in range(loadings.shape[1])]

            loadings_df = pd.DataFrame(
                loadings,
                index=available_features,
                columns=pc_names,
            ).reset_index().rename(columns={"index": "Feature"})

            if "PC1" in loadings_df.columns:
                loadings_df["PC1_RegularityDirection"] = (
                    pc1_orientation * loadings_df["PC1"].astype(float)
                )

            if len(explained_variance) >= len(evr):
                explained_values = explained_variance[:len(evr)]
            else:
                explained_values = np.full(len(evr), np.nan)

            explained_df = pd.DataFrame({
                "PC": [f"PC{i + 1}" for i in range(len(evr))],
                "ExplainedVariance": explained_values,
                "ExplainedVarianceRatio": evr,
                "ExplainedVariance_%": evr * 100.0,
            })

            if len(pca_mean) >= len(available_features):
                mean_values = pca_mean[:len(available_features)]
            else:
                mean_values = np.full(len(available_features), np.nan)

            if len(pca_scale) >= len(available_features):
                scale_values = pca_scale[:len(available_features)]
            else:
                scale_values = np.full(len(available_features), np.nan)

            scaler_df = pd.DataFrame({
                "Feature": available_features,
                "Mean_used_for_zscore": mean_values,
                "SD_used_for_zscore": scale_values,
            })

            orientation_df = pd.DataFrame([{
                "PCA_Computed": True,
                "TotalRowsInBatch": n_total,
                "ValidRowsAfterQC": n_valid_for_pca,
                "MinimumSamplesRequired": min_samples_for_pca,
                "RecommendedSamplesForInterpretation": recommended_samples_for_interpretation,
                "MinimumCyclesRequired": min_cycles_for_pca,
                "PC1_OrientationMultiplier": pc1_orientation,
                "OrientationScore": orientation_score,
                "Interpretation": (
                    "Regularity_PC1_RegularityDirection = PC1 * PC1_OrientationMultiplier. "
                    "Higher values are interpreted as higher nonlinear regularity within this batch: "
                    "higher DET/L and lower SampEn/jitter/shimmer."
                ),
                "ImportantNote": (
                    "Regularity_PCA_PC1_Score_0_100 is normalized within the current batch. "
                    "It should not be compared across independent batches unless the same reference PCA model is used."
                ),
                "InterpretationWarning": interpretation_warning,
            }])

            scores_csv = os.path.join(save_dir, "batch_regularity_pca_scores.csv")
            loadings_csv = os.path.join(save_dir, "batch_regularity_pca_loadings.csv")
            explained_csv = os.path.join(save_dir, "batch_regularity_pca_explained_variance.csv")
            scaler_csv = os.path.join(save_dir, "batch_regularity_pca_zscore_parameters.csv")
            orientation_csv = os.path.join(save_dir, "batch_regularity_pca_orientation_note.csv")
            plot_png = os.path.join(save_dir, "batch_regularity_pca.png")

            if save_csv:
                scores_export.to_csv(scores_csv, index=False)
                loadings_df.to_csv(loadings_csv, index=False)
                explained_df.to_csv(explained_csv, index=False)
                scaler_df.to_csv(scaler_csv, index=False)
                orientation_df.to_csv(orientation_csv, index=False)

                generated.extend([
                    scores_csv,
                    loadings_csv,
                    explained_csv,
                    scaler_csv,
                    orientation_csv,
                ])

            # ------------------------------------------------------------
            # Plot PCA space
            # ------------------------------------------------------------
            if generate_plot:
                x_col = "Regularity_PC1_RegularityDirection"
                y_col = "Regularity_PC2"

                fig, ax = plt.subplots(figsize=(11, 8))

                if x_col in scores_df.columns and y_col in scores_df.columns:
                    valid = (
                        np.isfinite(scores_df[x_col].to_numpy(dtype=float))
                        & np.isfinite(scores_df[y_col].to_numpy(dtype=float))
                    )

                    plot_df = scores_df.loc[valid].copy()

                    if plot_df.empty:
                        raise ValueError("No valid PCA scores available for plotting.")

                    if "Regularity_PCA_PC1_Label" in plot_df.columns:
                        group_series = plot_df["Regularity_PCA_PC1_Label"].fillna("not_available").astype(str)
                    elif "Regularity_Label" in plot_df.columns:
                        group_series = plot_df["Regularity_Label"].fillna("Unknown").astype(str)
                    else:
                        group_series = pd.Series(["All files"] * len(plot_df), index=plot_df.index)

                    groups = list(pd.unique(group_series))
                    cmap = plt.get_cmap("tab20", max(len(groups), 1))
                    color_map = {grp: cmap(i) for i, grp in enumerate(groups)}

                    for grp in groups:
                        grp_mask = group_series == grp
                        sub = plot_df.loc[grp_mask]

                        ax.scatter(
                            sub[x_col],
                            sub[y_col],
                            s=80,
                            alpha=0.90,
                            color=color_map[grp],
                            edgecolors="black",
                            linewidths=0.5,
                            label=grp,
                            zorder=3,
                        )

                        if "File_Name" in sub.columns:
                            for _, row in sub.iterrows():
                                label = os.path.splitext(str(row.get("File_Name", "")))[0]
                                ax.annotate(
                                    label,
                                    (row[x_col], row[y_col]),
                                    xytext=(4, 4),
                                    textcoords="offset points",
                                    fontsize=8,
                                    alpha=0.95,
                                )

                    pc1_var = f"{evr[0] * 100:.1f}%" if len(evr) >= 1 and np.isfinite(evr[0]) else "N/A"
                    pc2_var = f"{evr[1] * 100:.1f}%" if len(evr) >= 2 and np.isfinite(evr[1]) else "N/A"

                    title_suffix = ""
                    if n_valid_for_pca < recommended_samples_for_interpretation:
                        title_suffix = " (exploratory: small valid N)"

                    ax.set_xlabel(f"PC1 regularity direction ({pc1_var} var.)")
                    ax.set_ylabel(f"PC2 ({pc2_var} var.)")
                    ax.set_title(f"Batch PCA Regularity Space{title_suffix}")
                    ax.axhline(0, color="0.75", linewidth=1.0, zorder=1)
                    ax.axvline(0, color="0.75", linewidth=1.0, zorder=1)
                    ax.grid(alpha=0.18)
                    ax.legend(fontsize=8, loc="best", frameon=True)

                    ax.text(
                        0.01,
                        0.01,
                        interpretation_warning,
                        transform=ax.transAxes,
                        fontsize=8,
                        va="bottom",
                        ha="left",
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.75, edgecolor="0.75"),
                    )

                else:
                    valid = np.isfinite(scores_df.get("Regularity_PCA_PC1_Score_0_100", np.nan))
                    plot_df = scores_df.loc[valid].copy()

                    if plot_df.empty:
                        raise ValueError("No valid PCA PC1 scores available for plotting.")

                    plot_df = plot_df.sort_values("Regularity_PCA_PC1_Score_0_100")
                    x = np.arange(len(plot_df))
                    y = plot_df["Regularity_PCA_PC1_Score_0_100"].to_numpy(dtype=float)

                    ax.plot(x, y, marker="o", linewidth=1.5)
                    ax.set_xlabel("Sorted sample")
                    ax.set_ylabel("PCA PC1 regularity score (0-100)")
                    ax.set_title("Batch PCA Regularity Score")

                    if "File_Name" in plot_df.columns:
                        for i, (_, row) in enumerate(plot_df.iterrows()):
                            label = os.path.splitext(str(row.get("File_Name", "")))[0]
                            ax.annotate(
                                label,
                                (x[i], y[i]),
                                xytext=(4, 4),
                                textcoords="offset points",
                                fontsize=8,
                                alpha=0.95,
                            )

                    ax.grid(alpha=0.18)

                    ax.text(
                        0.01,
                        0.01,
                        interpretation_warning,
                        transform=ax.transAxes,
                        fontsize=8,
                        va="bottom",
                        ha="left",
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.75, edgecolor="0.75"),
                    )

                fig.tight_layout()
                fig.savefig(plot_png, dpi=300, bbox_inches="tight")
                plt.close(fig)
                generated.append(plot_png)

            return scores_export, generated

        except Exception as exc:
            print(f"[WARN] Batch regularity PCA failed: {exc}")
            traceback.print_exc()
            return pd.DataFrame(), generated

    def _save_batch_regularity_pca_interpretation_report(
        self,
        df_batch_summary,
        save_dir,
        save_csv=True,
        save_txt=True,
        top_n=10,
    ):
        """
        Save a human-readable interpretation report for the batch PCA regularity output.

        This report does not change any analysis result.
        It explains the PCA outputs already generated by _save_batch_regularity_pca_outputs().

        Key point:
        Regularity_PCA_PC1_Score_0_100 is batch-relative.
        It should not be interpreted as an absolute universal vibrato regularity score.
        """
        generated = []

        if df_batch_summary is None or df_batch_summary.empty:
            return generated

        try:
            df = df_batch_summary.copy()

            summary_csv = os.path.join(save_dir, "batch_regularity_pca_summary.csv")
            report_txt = os.path.join(save_dir, "batch_regularity_pca_interpretation.txt")
            explained_csv = os.path.join(save_dir, "batch_regularity_pca_explained_variance.csv")

            total_rows = int(len(df))

            if "PCA_QC_Include" in df.columns:
                include_series = df["PCA_QC_Include"].astype(str).str.lower().isin(["true", "1", "yes"])
                valid_rows = int(include_series.sum())
                excluded_rows = int(total_rows - valid_rows)
            else:
                include_series = pd.Series([False] * len(df), index=df.index)
                valid_rows = 0
                excluded_rows = total_rows

            if "PCA_QC_InterpretationWarning" in df.columns:
                warnings = [
                    str(v)
                    for v in df["PCA_QC_InterpretationWarning"].dropna().unique().tolist()
                    if str(v).strip()
                ]
                interpretation_warning = warnings[0] if warnings else "No PCA interpretation warning found."
            elif "Regularity_PCA_InterpretationWarning" in df.columns:
                warnings = [
                    str(v)
                    for v in df["Regularity_PCA_InterpretationWarning"].dropna().unique().tolist()
                    if str(v).strip()
                ]
                interpretation_warning = warnings[0] if warnings else "No PCA interpretation warning found."
            else:
                interpretation_warning = "No PCA interpretation warning found."

            pc1_var = np.nan
            pc2_var = np.nan

            if os.path.exists(explained_csv):
                try:
                    df_explained = pd.read_csv(explained_csv)
                    if "PC" in df_explained.columns and "ExplainedVariance_%" in df_explained.columns:
                        pc1_row = df_explained.loc[df_explained["PC"].astype(str) == "PC1"]
                        pc2_row = df_explained.loc[df_explained["PC"].astype(str) == "PC2"]

                        if not pc1_row.empty:
                            pc1_var = float(pc1_row["ExplainedVariance_%"].iloc[0])
                        if not pc2_row.empty:
                            pc2_var = float(pc2_row["ExplainedVariance_%"].iloc[0])
                except Exception:
                    pass

            pca_computed = (
                "Regularity_PCA_PC1_Score_0_100" in df.columns
                and np.isfinite(pd.to_numeric(df["Regularity_PCA_PC1_Score_0_100"], errors="coerce")).any()
            )

            # ------------------------------------------------------------
            # Summary CSV
            # ------------------------------------------------------------
            summary_rows = [{
                "PCA_Computed": bool(pca_computed),
                "TotalFilesInBatch": total_rows,
                "FilesIncludedInPCA": valid_rows,
                "FilesExcludedFromPCA": excluded_rows,
                "PC1_ExplainedVariance_%": pc1_var,
                "PC2_ExplainedVariance_%": pc2_var,
                "InterpretationWarning": interpretation_warning,
                "MainInterpretationNote": (
                    "Regularity_PCA_PC1_Score_0_100 is normalized within the current batch. "
                    "It is not an absolute universal vibrato regularity score."
                ),
            }]

            df_summary = pd.DataFrame(summary_rows)

            if save_csv:
                df_summary.to_csv(summary_csv, index=False)
                generated.append(summary_csv)

            # ------------------------------------------------------------
            # Top and bottom PCA-ranked files
            # ------------------------------------------------------------
            top_table_text = "No PCA score table available."
            bottom_table_text = "No PCA score table available."

            if pca_computed:
                score_col = "Regularity_PCA_PC1_Score_0_100"
                df_ranked = df.copy()
                df_ranked[score_col] = pd.to_numeric(df_ranked[score_col], errors="coerce")
                df_ranked = df_ranked.loc[np.isfinite(df_ranked[score_col])].copy()

                if not df_ranked.empty:
                    display_cols = []

                    for col in [
                        "File_Name",
                        score_col,
                        "Regularity_PCA_PC1_Label",
                        "Regularity_PC1_RegularityDirection",
                        "Regularity_DET",
                        "Regularity_L",
                        "Regularity_SampEn",
                        "Regularity_Jitter_Local_%",
                        "Regularity_Shimmer_Local_%",
                        "Regularity_Reliability",
                        "Regularity_Label",
                    ]:
                        if col in df_ranked.columns:
                            display_cols.append(col)

                    top_df = df_ranked.sort_values(score_col, ascending=False).head(top_n)
                    bottom_df = df_ranked.sort_values(score_col, ascending=True).head(top_n)

                    top_table_text = top_df[display_cols].to_string(index=False)
                    bottom_table_text = bottom_df[display_cols].to_string(index=False)

                    if save_csv:
                        top_csv = os.path.join(save_dir, "batch_regularity_pca_top_scores.csv")
                        bottom_csv = os.path.join(save_dir, "batch_regularity_pca_lowest_scores.csv")

                        top_df[display_cols].to_csv(top_csv, index=False)
                        bottom_df[display_cols].to_csv(bottom_csv, index=False)

                        generated.extend([top_csv, bottom_csv])

            # ------------------------------------------------------------
            # Exclusion summary
            # ------------------------------------------------------------
            exclusion_text = "No PCA QC exclusion table available."

            if "PCA_QC_Include" in df.columns and "PCA_QC_Reason" in df.columns:
                excluded_df = df.loc[~include_series].copy()

                if excluded_df.empty:
                    exclusion_text = "No files were excluded by the PCA QC gate."
                else:
                    exclusion_cols = []
                    for col in [
                        "File_Name",
                        "PCA_QC_Reason",
                        "PCA_QC_NumCyclesValue",
                        "PCA_QC_ReliabilityValue",
                        "PCA_QC_LabelValue",
                        "PCA_QC_ValidFeatureCount",
                        "PCA_QC_TotalFeatureCount",
                    ]:
                        if col in excluded_df.columns:
                            exclusion_cols.append(col)

                    exclusion_text = excluded_df[exclusion_cols].to_string(index=False)

            # ------------------------------------------------------------
            # Human-readable TXT report
            # ------------------------------------------------------------
            if save_txt:
                lines = []
                lines.append("VibratoScope Batch PCA Regularity Interpretation Report")
                lines.append("=" * 72)
                lines.append("")
                lines.append("Purpose")
                lines.append("-" * 72)
                lines.append(
                    "This report summarizes the batch-level PCA regularity analysis "
                    "based on nonlinear vibrato features."
                )
                lines.append("")
                lines.append("The PCA feature set includes:")
                lines.append("  - mean vibrato rate")
                lines.append("  - mean half-extent")
                lines.append("  - local jitter")
                lines.append("  - local shimmer")
                lines.append("  - Sample Entropy")
                lines.append("  - recurrence determinism, DET")
                lines.append("  - mean diagonal line length, L")
                lines.append("")
                lines.append("Important interpretation")
                lines.append("-" * 72)
                lines.append(
                    "Regularity_PCA_PC1_Score_0_100 is a batch-relative score. "
                    "It ranks files within the current analyzed batch after QC."
                )
                lines.append("")
                lines.append(
                    "It should not be interpreted as an absolute universal score of vibrato regularity. "
                    "A score of 100 means highest within this batch, not perfect vibrato."
                )
                lines.append("")
                lines.append(
                    "PC1 sign is mathematically arbitrary in PCA. VibratoScope orients PC1 so that "
                    "higher values correspond to higher DET and L and lower SampEn, jitter, and shimmer."
                )
                lines.append("")
                lines.append("Batch PCA status")
                lines.append("-" * 72)
                lines.append(f"PCA computed: {pca_computed}")
                lines.append(f"Total files in batch: {total_rows}")
                lines.append(f"Files included in PCA after QC: {valid_rows}")
                lines.append(f"Files excluded from PCA: {excluded_rows}")
                lines.append(f"PC1 explained variance: {pc1_var:.2f} %" if np.isfinite(pc1_var) else "PC1 explained variance: N/A")
                lines.append(f"PC2 explained variance: {pc2_var:.2f} %" if np.isfinite(pc2_var) else "PC2 explained variance: N/A")
                lines.append(f"Interpretation warning: {interpretation_warning}")
                lines.append("")
                lines.append("Files excluded by PCA QC")
                lines.append("-" * 72)
                lines.append(exclusion_text)
                lines.append("")
                lines.append("Highest PCA regularity scores")
                lines.append("-" * 72)
                lines.append(top_table_text)
                lines.append("")
                lines.append("Lowest PCA regularity scores")
                lines.append("-" * 72)
                lines.append(bottom_table_text)
                lines.append("")
                lines.append("Recommended wording")
                lines.append("-" * 72)
                lines.append(
                    "For this batch, the PCA-derived regularity score should be described as "
                    "an exploratory, batch-relative PC1-derived index based on nonlinear vibrato "
                    "features including SampEn, DET, L, jitter, shimmer, rate, and extent."
                )
                lines.append("")
                lines.append(
                    "Avoid wording such as 'absolute vibrato regularity score' unless a stable "
                    "reference PCA model is created and validated across independent datasets."
                )
                lines.append("")

                with open(report_txt, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))

                generated.append(report_txt)

            return generated

        except Exception as exc:
            print(f"[WARN] Could not save PCA interpretation report: {exc}")
            traceback.print_exc()
            return generated

    def load_file(self):
        fp = filedialog.askopenfilename(filetypes=[("WAV Files", "*.wav")])
        if not fp:
            messagebox.showinfo("Warning", "No file selected.")
            return
        try:
            fmin, fmax = self._read_fmin_fmax()
            self.reset_analysis_state()
            self.file_path = fp
            self.root.title(f"Vibrato Scope - {os.path.basename(fp)}")
            self.audio_data, self.sr = load_audio(fp)
            self.times, pitch_raw = self._extract_pitch_for_current_method(
                self.audio_data,
                self.sr,
                fp,
                fmin,
                fmax,
            )

            self.pitch_hz_for_display = np.asarray(pitch_raw, dtype=float).copy()

            self.pitch_hz, self.cents_centered, self.t_uniform, self.cents_uniform = (
                self._prepare_centered_pitch_contour(self.times, pitch_raw)
            )
            self.update_spectrogram_plot()
            self.btn_play.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.NORMAL)
            self.btn_analyze.config(state=tk.NORMAL)
            self.btn_update_spec.config(state=tk.NORMAL)
            self.btn_save.config(state=tk.DISABLED)
            self._set_sampen_display_pending()
            self._update_loaded_footer()
        except Exception as exc:
            messagebox.showerror("Error Loading File", str(exc))
            self.reset_analysis_state()

    def open_audio_recorder(self):
        self.recorder_window = AudioRecorder(self, on_save=self.load_audio_after_recording)
        self.recorder_window.show()
        self.recorder_window.raise_()
        self.recorder_window.activateWindow()

    def load_audio_after_recording(self, filepath):
        try:
            if not filepath or not os.path.exists(filepath):
                messagebox.showerror("Error", "Invalid file path.")
                return
            self.reset_analysis_state()
            self.file_path = filepath
            self.root.title(f"Vibrato Scope - {os.path.basename(filepath)}")
            self.audio_data, self.sr = load_audio(filepath)
            fmin, fmax = self._read_fmin_fmax()
            self.times, pitch_raw = self._extract_pitch_for_current_method(
                self.audio_data,
                self.sr,
                filepath,
                fmin,
                fmax,
            )

            self.pitch_hz_for_display = np.asarray(pitch_raw, dtype=float).copy()

            self.pitch_hz, self.cents_centered, self.t_uniform, self.cents_uniform = (
                self._prepare_centered_pitch_contour(self.times, pitch_raw)
            )
            self.update_spectrogram_plot()
            self.btn_play.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.NORMAL)
            self.btn_analyze.config(state=tk.NORMAL)
            self.btn_update_spec.config(state=tk.NORMAL)
            self.btn_save.config(state=tk.DISABLED)
            if self.span:
                self.span.disconnect_events()
            self.span = SpanSelector(self.ax, self.on_select, 'horizontal', useblit=True, props=dict(alpha=0.3, facecolor='red'), interactive=True)
            self._set_sampen_display_pending()
            self._update_loaded_footer()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to load recorded audio: {exc}")

    def play_audio(self):
        if self.audio_data is None:
            return
        try:
            device_id = self._get_selected_output_device_id()
            if device_id is not None:
                sd.play(self.audio_data, self.sr, device=device_id)
            else:
                sd.play(self.audio_data, self.sr)
            self._start_monitor_levels()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to play audio:\n{exc}")

    def stop_audio(self):
        try:
            sd.stop()
            self._stop_monitor_levels()
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to stop audio:\n{exc}")

    def recompute_pitch(self):
        if self.audio_data is None:
            messagebox.showerror("Error", "No audio loaded.")
            return
        if not self.file_path or not os.path.isfile(self.file_path):
            messagebox.showerror("Error", "Invalid or missing file path. Please load a valid WAV file.")
            return
        try:
            fmin, fmax = self._read_fmin_fmax()
            self.times, pitch_raw = self._extract_pitch_for_current_method(
                self.audio_data,
                self.sr,
                self.file_path,
                fmin,
                fmax,
            )

            self.pitch_hz_for_display = np.asarray(pitch_raw, dtype=float).copy()

            self.pitch_hz, self.cents_centered, self.t_uniform, self.cents_uniform = (
                self._prepare_centered_pitch_contour(self.times, pitch_raw)
            )
            self.update_spectrogram_plot()
            messagebox.showinfo("Done", f"Pitch recomputed successfully using {self.actual_pitch_method.get().upper()}.")
        except Exception as exc:
            print(f"Recompute pitch error: {exc}")
            messagebox.showerror("Error", f"Failed to recompute pitch:\n{exc}")

    @staticmethod
    def compare_mean_f0_methods(audio_data, sr, file_path, fmin=50.0, fmax=1500.0):
        results = []
        for name, fn in [
            ("Praat", lambda: extract_pitch_with_praat(file_path, fmin=fmin, fmax=fmax)[1]),
            ("YIN", lambda: extract_pitch_with_yin(audio_data, sr, fmin=fmin, fmax=fmax)[1]),
            ("HPS", lambda: extract_pitch_with_hps(audio_data, sr, file_path, fmin=fmin, fmax=fmax)[1]),
            ("REAPER", lambda: extract_pitch_with_reaper(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path)[1]),
            ("SFEEDS", lambda: extract_pitch_with_sfeeds(audio_data, sr, fmin=fmin, fmax=fmax, file_path=file_path)[1]),
        ]:
            try:
                results.append((name, np.nanmean(fn())))
            except Exception:
                results.append((name, np.nan))
        return pd.DataFrame(results, columns=["Method", "Mean_F0_Hz"])

    def extract_pitch(self, fmin, fmax):
        self.times, pitch_raw = self._extract_pitch_for_current_method(
            self.audio_data,
            self.sr,
            self.file_path,
            fmin,
            fmax,
        )

        self.pitch_hz_for_display = np.asarray(pitch_raw, dtype=float).copy()
        self.pitch_hz = np.asarray(pitch_raw, dtype=float).copy()

        n = len(self.pitch_hz) if self.pitch_hz is not None else 0
        valid = int(np.sum(np.isfinite(self.pitch_hz) & (self.pitch_hz > 0))) if n else 0
        valid_pct = 100.0 * valid / max(n, 1)

        print(
            f"Pitch extracted using {self.actual_pitch_method.get().upper()} | "
            f"valid points: {valid}/{n} ({valid_pct:.1f}%)"
        )

    def on_pitch_method_change(self, *args):
        if self.audio_data is not None and self.file_path:
            self.update_spectrogram()

    def _get_display_pitch_track(self):
        """
        Return a safe pitch track for GUI plotting only.

        This does not change the analysis pitch contour. It only prevents the
        displayed F0 line from disappearing when the filtered analysis contour
        has too many NaNs or when a backend returns a problematic time vector.
        """
        if self.pitch_hz_for_display is not None:
            pitch_plot = np.asarray(self.pitch_hz_for_display, dtype=float).copy()
        else:
            pitch_plot = np.asarray(self.pitch_hz, dtype=float).copy()

        if self.times is not None:
            times_plot = np.asarray(self.times, dtype=float).copy()
        else:
            times_plot = np.array([], dtype=float)

        if pitch_plot.size == 0:
            return times_plot, pitch_plot

        duration = None
        try:
            if self.audio_data is not None and self.sr:
                duration = len(self.audio_data) / float(self.sr)
        except Exception:
            duration = None

        valid_time = (
            times_plot.size == pitch_plot.size
            and np.sum(np.isfinite(times_plot)) >= max(3, int(0.5 * pitch_plot.size))
            and np.nanmax(times_plot) > np.nanmin(times_plot)
        )

        if valid_time and duration is not None and np.isfinite(duration) and duration > 0:
            time_span = float(np.nanmax(times_plot) - np.nanmin(times_plot))

            # If the time vector is suspiciously compressed, expanded, or shifted,
            # rebuild a display-only time axis.
            if time_span < 0.50 * duration or time_span > 1.50 * duration:
                valid_time = False

        if not valid_time:
            if duration is None or not np.isfinite(duration) or duration <= 0:
                duration = float(pitch_plot.size - 1) / 100.0
            times_plot = np.linspace(0.0, float(duration), pitch_plot.size)

        return times_plot, pitch_plot

    def update_spectrogram_plot(self):
        if self.audio_data is None or self.pitch_hz is None:
            return

        self.ax.clear()

        while len(self.fig.axes) > 1:
            self.fig.delaxes(self.fig.axes[-1])

        self._apply_matplotlib_dark_theme()

        try:
            pitch_floor = float(self.fmin.get())
            pitch_ceiling = float(self.fmax.get())
            if not np.isfinite(pitch_floor) or not np.isfinite(pitch_ceiling) or pitch_ceiling <= pitch_floor:
                pitch_floor, pitch_ceiling = 50.0, 1500.0
        except Exception:
            pitch_floor, pitch_ceiling = 50.0, 1500.0

        plot_times, plot_pitch = self._get_display_pitch_track()

        plot_spectrogram(
            self.ax,
            self.audio_data,
            self.sr,
            plot_times,
            plot_pitch,
            self.spectrogram_type.get(),
            self.file_path,
            self.actual_pitch_method.get(),
            pitch_ylim=(pitch_floor, pitch_ceiling),
            # 2.2.1 (C27): F0 on the frequency axis of the spectrogram.
            # ``spectrogram_shared_f0_axis=False`` restores the separate axis.
            shared_f0_axis=bool(self.analysis_options.get("spectrogram_shared_f0_axis", True)),
        )

        self._style_spectrogram_after_plot()

        # Keep the original stable layout behavior.
        # Do not use tight_layout here because it can behave badly with twinx axes.
        try:
            self.fig.subplots_adjust(left=0.075, right=0.925, top=0.93, bottom=0.20)
        except Exception:
            pass

        # Rebuild ROI selector after the axes are redrawn.
        try:
            self._rebuild_span_selector()
        except Exception:
            pass

        self.canvas.draw_idle()
        self.toolbar.update()

    def update_spectrogram(self):
        if self.audio_data is None or self.sr is None or not self.file_path:
            messagebox.showwarning("Warning", "No audio data loaded. Please load a WAV file first.")
            return
        try:
            fmin, fmax = self._read_fmin_fmax()
            self.extract_pitch(fmin, fmax)
            self.pitch_hz, self.cents_centered, self.t_uniform, self.cents_uniform = self._prepare_centered_pitch_contour(self.times, self.pitch_hz)
            self.update_spectrogram_plot()
        except ValueError:
            messagebox.showerror("Error", "Invalid Fmin/Fmax. Please enter valid numeric bounds.")
        except Exception as exc:
            messagebox.showerror("Error", f"Failed to update spectrogram: {exc}")

    def _get_audio_duration_for_roi(self):
        """
        Return the real audio duration for ROI selection.

        This avoids using method-specific pitch time vectors for ROI boundaries.
        Some Praat/Python environments may return a time vector that plots badly
        or does not match the displayed spectrogram time axis.
        """
        try:
            if self.audio_data is not None and self.sr:
                duration = len(self.audio_data) / float(self.sr)
                if np.isfinite(duration) and duration > 0:
                    return float(duration)
        except Exception:
            pass

        try:
            if self.times is not None and len(self.times) > 1:
                t = np.asarray(self.times, dtype=float)
                t = t[np.isfinite(t)]
                if t.size > 1:
                    return float(np.nanmax(t) - np.nanmin(t))
        except Exception:
            pass

        return None

    def on_select(self, tmin, tmax):
        """
        Store ROI selection using the real audio time axis, not the pitch time vector.

        This is important for Praat on systems where the returned pitch time vector
        may not match the displayed spectrogram axis.
        """
        try:
            tmin = float(tmin)
            tmax = float(tmax)
        except Exception:
            return

        if not np.isfinite(tmin) or not np.isfinite(tmax):
            return

        if tmax < tmin:
            tmin, tmax = tmax, tmin

        duration = self._get_audio_duration_for_roi()
        if duration is not None:
            tmin = max(0.0, min(tmin, duration))
            tmax = max(0.0, min(tmax, duration))

        # Avoid accidental zero-width selections.
        if (tmax - tmin) < 0.02:
            return

        self.selected_regions.append((tmin, tmax))

        self.lb.insert(
            tk.END,
            f"Region {len(self.selected_regions)}: {tmin:.3f}-{tmax:.3f}s"
        )
        self.lb.see(tk.END)

        try:
            self.footer_status.setText(f"ROI selected: {tmin:.3f}-{tmax:.3f}s")
            self.status_footer.setText("ROI selected")
        except Exception:
            pass

    def _refresh_region_list_widget(self):
        """
        Rebuild the visible ROI list from self.selected_regions.

        This keeps the QListWidget synchronized after deleting one ROI.
        """
        try:
            self.lb_widget.clear()

            for idx, (tmin, tmax) in enumerate(self.selected_regions, start=1):
                self.lb_widget.addItem(f"Region {idx}: {tmin:.3f}-{tmax:.3f}s")

            if self.selected_regions:
                self.lb_widget.setCurrentRow(len(self.selected_regions) - 1)

        except Exception as exc:
            print(f"[WARN] Could not refresh ROI list: {exc}")

    def delete_selected_region(self):
        """
        Delete only the ROI selected in the Regions list.
        """
        if not self.selected_regions:
            messagebox.showwarning(
                "Delete ROI",
                "There are no ROIs to delete.",
                parent=self,
            )
            return

        row = self.lb_widget.currentRow()

        if row < 0 or row >= len(self.selected_regions):
            messagebox.showwarning(
                "Delete ROI",
                "Select one ROI in the Regions list before deleting.",
                parent=self,
            )
            return

        deleted = self.selected_regions.pop(row)
        self._refresh_region_list_widget()

        try:
            self.footer_status.setText(
                f"Deleted ROI {row + 1}: {deleted[0]:.3f}-{deleted[1]:.3f}s"
            )
            self.status_footer.setText("ROI deleted")
        except Exception:
            pass

    def clear_regions(self):
        self.selected_regions.clear()
        self.lb.delete(0, tk.END)

        try:
            self.footer_status.setText("All ROIs cleared")
            self.status_footer.setText("ROIs cleared")
        except Exception:
            pass

    def _cleanup_batch_graphics_resources(self, update_gui=False):
        try:
            plt.close("all")
        except Exception:
            pass
        try:
            from matplotlib._pylab_helpers import Gcf
            Gcf.destroy_all()
        except Exception:
            pass
        try:
            self.root.update_idletasks()
            if update_gui:
                self.root.update()
        except Exception:
            pass
        try:
            gc.collect()
        except Exception:
            pass

    def _add_roi_metadata_to_dataframe(self, df, roi_id, t_start, t_end):
        if df is None or df.empty:
            return pd.DataFrame()

        out = df.copy()

        if "ROI_ID" not in out.columns:
            out.insert(0, "ROI_ID", int(roi_id))

        if "ROI_Start" not in out.columns:
            out.insert(1, "ROI_Start", float(t_start))

        if "ROI_End" not in out.columns:
            out.insert(2, "ROI_End", float(t_end))

        return out

    def _summarize_roi_labels(self, series):
        values = []
        for value in series.dropna().astype(str).tolist():
            value = value.strip()
            if value and value.lower() not in {"nan", "none", "not_available"}:
                values.append(value)

        values = list(dict.fromkeys(values))

        if not values:
            return "not_available"

        if len(values) == 1:
            return values[0]

        return "mixed: " + " | ".join(values[:4])

    def _build_summary_from_roi_means(self, df_roi_avg, file_path):
        """
        Build the final ALL_ROI_MEAN summary.

        Important:
        This uses the mean of ROI-level summaries, not a pooled cycle sequence.
        This prevents long notes or ROIs with more cycles from dominating the final result.
        """
        summary = {
            "File_Name": os.path.basename(file_path),
            "Summary_Mode": "Mean of ROI-level summaries",
            "Num_ROIs": int(len(df_roi_avg)) if df_roi_avg is not None else 0,
        }

        if df_roi_avg is None or df_roi_avg.empty:
            return summary

        numeric_cols = df_roi_avg.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if col in {"ROI_ID", "ROI_Start", "ROI_End"}:
                continue

            values = df_roi_avg[col].to_numpy(dtype=float)
            if np.any(np.isfinite(values)):
                summary[col] = float(np.nanmean(values))
            else:
                summary[col] = np.nan

        label_cols = [
            "Regularity_Label",
            "Dynamics_Label",
            "Integrated_Label",
            "Integrated_CoreFMLabel",
            "Profile_Label",
            "ModShape_ShapeLabel",
            "SFAMFM_InterpretationLabel",
            "PitchMethod",
            "SampEn_Target",
            "SampEn_Distance",
            "ExtentMode",
            "ExtentSource",
            "ResampleMethod",
            "HarmonicUsed",
        ]

        for col in label_cols:
            if col in df_roi_avg.columns:
                summary[col] = self._summarize_roi_labels(df_roi_avg[col])

        if "Research_ModeEnabled" in df_roi_avg.columns:
            try:
                summary["Research_ModeEnabled"] = bool(df_roi_avg["Research_ModeEnabled"].astype(bool).any())
            except Exception:
                summary["Research_ModeEnabled"] = False

        if "AnalysisCredits" in df_roi_avg.columns:
            try:
                summary["AnalysisCredits"] = df_roi_avg["AnalysisCredits"].dropna().iloc[0]
            except Exception:
                summary["AnalysisCredits"] = ANALYSIS_CREDITS_TEXT

        roi_ranges = []
        if {"ROI_ID", "ROI_Start", "ROI_End"}.issubset(df_roi_avg.columns):
            for _, row in df_roi_avg.iterrows():
                roi_ranges.append(
                    f"ROI {int(row['ROI_ID']):02d}: {float(row['ROI_Start']):.3f}-{float(row['ROI_End']):.3f}s"
                )

        summary["ROI_Ranges"] = " | ".join(roi_ranges)

        # Keep compatibility with message boxes and User Mode preview.
        if "Selected_SampEn_Value" not in summary:
            target = str(summary.get("SampEn_Target", self.sampen_target.get())).lower()
            if target == "rate":
                summary["Selected_SampEn_Value"] = summary.get("SampEn_Rate_Filtered", np.nan)
            elif target == "extent":
                summary["Selected_SampEn_Value"] = summary.get("SampEn_Extent_Filtered", np.nan)
            elif target == "cycle_time":
                summary["Selected_SampEn_Value"] = summary.get("SampEn_CycleTime_Filtered", np.nan)
            else:
                summary["Selected_SampEn_Value"] = np.nan

        return summary

    def _generate_multi_roi_mean_summary_figure(self, df_roi_avg, summary_data, file_path, save_path):
        """
        Final figure for multiple ROIs.

        This is intentionally not the regular final_analysis plot, because that plot
        expects a continuous cycle sequence. Here the final result is a summary of
        ROI-level means.
        """
        fig = plt.figure(figsize=(14.8, 8.3), facecolor=_VS_DARK_BG)
        ax = fig.add_subplot(111)
        ax.set_facecolor(_VS_DARK_BG)
        ax.axis("off")

        base = os.path.basename(file_path)

        fig.text(
            0.5,
            0.955,
            "VibratoScope: Final Summary Across ROIs",
            ha="center",
            va="top",
            fontsize=21,
            fontweight="bold",
            color=_VS_DARK_TEXT,
        )

        fig.text(
            0.5,
            0.915,
            f"File: {base}",
            ha="center",
            va="top",
            fontsize=11,
            color=_VS_DARK_MUTED,
        )

        fig.text(
            0.5,
            0.885,
            "Final values are calculated as the mean of ROI-level summaries, not as one pooled continuous sequence.",
            ha="center",
            va="top",
            fontsize=10.5,
            color="#cbd5e1",
        )

        def fmt(value, digits=2):
            try:
                value = float(value)
                if np.isfinite(value):
                    return f"{value:.{digits}f}"
            except Exception:
                pass
            return "N/A"

        summary_rows = [
            ["Number of ROIs", str(summary_data.get("Num_ROIs", "N/A"))],
            ["Mean rate across ROIs (Hz)", fmt(summary_data.get("mean_rate_unsmoothed", np.nan), 2)],
            ["Mean half-extent across ROIs (cents)", fmt(summary_data.get("mean_extent_unsmoothed", np.nan), 2)],
            ["Mean RFC across ROIs (cents/s)", fmt(summary_data.get("mean_rfc_unsmoothed", np.nan), 2)],
            ["Mean CV rate across ROIs (%)", fmt(summary_data.get("Global_CV_Rate_%", np.nan), 2)],
            ["Mean CV extent across ROIs (%)", fmt(summary_data.get("Global_CV_Extent_%", np.nan), 2)],
            ["Mean SampEn rate across ROIs", fmt(summary_data.get("SampEn_Rate_Filtered", np.nan), 3)],
            ["Mean SampEn extent across ROIs", fmt(summary_data.get("SampEn_Extent_Filtered", np.nan), 3)],
            ["Mean Core FM across ROIs", fmt(summary_data.get("Integrated_CoreFMRegularityIndex", np.nan), 2)],
            ["Integrated label", str(summary_data.get("Integrated_Label", "not_available"))],
            ["Regularity label", str(summary_data.get("Regularity_Label", "not_available"))],
            ["Dynamics label", str(summary_data.get("Dynamics_Label", "not_available"))],
        ]

        table1 = ax.table(
            cellText=summary_rows,
            colLabels=["Metric", "Final ROI-mean value"],
            cellLoc="left",
            colLoc="left",
            bbox=[0.05, 0.48, 0.90, 0.34],
        )

        table1.auto_set_font_size(False)
        table1.set_fontsize(9.5)
        table1.scale(1.0, 1.35)

        for key, cell in table1.get_celld().items():
            cell.set_edgecolor("#334155")
            if key[0] == 0:
                cell.set_facecolor("#1e40af")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            else:
                cell.set_facecolor("#0d1b2f")
                cell.get_text().set_color("#e5eefc")

        roi_cols = [
            "ROI_ID",
            "ROI_Start",
            "ROI_End",
            "mean_rate_unsmoothed",
            "mean_extent_unsmoothed",
            "Integrated_CoreFMRegularityIndex",
            "Regularity_Label",
        ]

        available_cols = [c for c in roi_cols if c in df_roi_avg.columns]
        roi_rows = []

        if available_cols:
            for _, row in df_roi_avg.iterrows():
                one = []
                for col in available_cols:
                    value = row.get(col, "")
                    if col == "ROI_ID":
                        one.append(f"{int(value):02d}")
                    elif col in {"ROI_Start", "ROI_End"}:
                        one.append(fmt(value, 3))
                    elif col in {
                        "mean_rate_unsmoothed",
                        "mean_extent_unsmoothed",
                        "Integrated_CoreFMRegularityIndex",
                    }:
                        one.append(fmt(value, 2))
                    else:
                        one.append(str(value))
                roi_rows.append(one)

        col_labels = {
            "ROI_ID": "ROI",
            "ROI_Start": "Start",
            "ROI_End": "End",
            "mean_rate_unsmoothed": "Rate Hz",
            "mean_extent_unsmoothed": "Extent cents",
            "Integrated_CoreFMRegularityIndex": "Core FM",
            "Regularity_Label": "Regularity",
        }

        if roi_rows:
            table2 = ax.table(
                cellText=roi_rows,
                colLabels=[col_labels.get(c, c) for c in available_cols],
                cellLoc="left",
                colLoc="left",
                bbox=[0.05, 0.13, 0.90, 0.26],
            )

            table2.auto_set_font_size(False)
            table2.set_fontsize(8.5)
            table2.scale(1.0, 1.25)

            for key, cell in table2.get_celld().items():
                cell.set_edgecolor("#334155")
                if key[0] == 0:
                    cell.set_facecolor("#0f766e")
                    cell.get_text().set_color("white")
                    cell.get_text().set_fontweight("bold")
                else:
                    cell.set_facecolor("#0d1b2f")
                    cell.get_text().set_color("#e5eefc")

        fig.text(
            0.05,
            0.055,
            "Interpretation note: each ROI was analyzed independently. The final summary is the mean of ROI-level outputs.",
            ha="left",
            va="bottom",
            fontsize=9,
            color="#cbd5e1",
        )

        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        return save_path

    def _concat_roi_result_frames(self, roi_results, key):
        frames = []

        for result in roi_results:
            df = result.get(key)
            if df is not None and not df.empty:
                frames.append(df.copy())

        if not frames:
            return pd.DataFrame()

        return pd.concat(frames, ignore_index=True)

    def _analyze_multi_roi_file(
            self,
            file_path,
            selected_regions,
            save_dir,
            analysis_options,
            ask_for_harmonic_fallback=False,
            generate_figures=True,
            base_stem=None,
    ):
        """
        Analyze each ROI independently, then create a final ALL_ROI_MEAN summary.

        This prevents different musical notes/ROIs from being concatenated before
        regularity, dynamics, integrated regularity, profile, modulation shape,
        source-filter AM/FM, and final analysis.
        """
        base_stem = base_stem or self._sanitize_base_name(file_path)

        roi_results = []
        generated_files = []

        for roi_id, (t_start, t_end) in enumerate(selected_regions, start=1):
            roi_tag = f"ROI_{roi_id:02d}"

            result = self._analyze_file(
                file_path=file_path,
                selected_regions=[(t_start, t_end)],
                save_dir=save_dir,
                analysis_options=analysis_options,
                ask_for_harmonic_fallback=ask_for_harmonic_fallback,
                generate_figures=generate_figures,
                split_rois=False,
                base_name_suffix=roi_tag,
            )

            # Add ROI metadata to the most important returned tables.
            for key in [
                "df_detailed",
                "df_detailed_nofilter",
                "df_region",
                "df_avg",
                "df_regularity",
                "df_dynamics",
                "df_dynamics_series",
                "df_dynamics_phases",
                "df_integrated",
                "df_integrated_series",
                "df_integrated_rolling",
                "df_profile",
                "df_profile_series",
                "df_profile_phases",
                "df_profile_models",
                "df_modulation_shape",
                "df_modulation_shape_spectrum",
                "df_modulation_shape_rolling",
                "df_modulation_shape_waveforms",
                "df_source_filter_amfm",
                "df_source_filter_amfm_series",
                "df_source_filter_amfm_harmonics",
                "df_user_summary",
                "df_user_cycles",
            ]:
                if key in result:
                    result[key] = self._add_roi_metadata_to_dataframe(
                        result.get(key),
                        roi_id,
                        t_start,
                        t_end,
                    )

            if isinstance(result.get("summary_data"), dict):
                result["summary_data"]["ROI_ID"] = roi_id
                result["summary_data"]["ROI_Start"] = float(t_start)
                result["summary_data"]["ROI_End"] = float(t_end)

            roi_results.append(result)
            generated_files.extend(result.get("generated_files", []))

        if not roi_results:
            raise RuntimeError("No valid ROI analyses were generated.")

        # ------------------------------------------------------------
        # Combined tables for the current GUI state
        # ------------------------------------------------------------
        df_detailed = self._concat_roi_result_frames(roi_results, "df_detailed")
        df_detailed_nf = self._concat_roi_result_frames(roi_results, "df_detailed_nofilter")
        df_region = self._concat_roi_result_frames(roi_results, "df_region")
        df_roi_avg = self._concat_roi_result_frames(roi_results, "df_avg")

        df_regularity = self._concat_roi_result_frames(roi_results, "df_regularity")
        df_dynamics = self._concat_roi_result_frames(roi_results, "df_dynamics")
        df_dynamics_series = self._concat_roi_result_frames(roi_results, "df_dynamics_series")
        df_dynamics_phases = self._concat_roi_result_frames(roi_results, "df_dynamics_phases")

        df_integrated = self._concat_roi_result_frames(roi_results, "df_integrated")
        df_integrated_series = self._concat_roi_result_frames(roi_results, "df_integrated_series")
        df_integrated_rolling = self._concat_roi_result_frames(roi_results, "df_integrated_rolling")

        df_profile = self._concat_roi_result_frames(roi_results, "df_profile")
        df_profile_series = self._concat_roi_result_frames(roi_results, "df_profile_series")
        df_profile_phases = self._concat_roi_result_frames(roi_results, "df_profile_phases")
        df_profile_models = self._concat_roi_result_frames(roi_results, "df_profile_models")

        df_modulation_shape = self._concat_roi_result_frames(roi_results, "df_modulation_shape")
        df_modulation_shape_spectrum = self._concat_roi_result_frames(roi_results, "df_modulation_shape_spectrum")
        df_modulation_shape_rolling = self._concat_roi_result_frames(roi_results, "df_modulation_shape_rolling")
        df_modulation_shape_waveforms = self._concat_roi_result_frames(roi_results, "df_modulation_shape_waveforms")

        df_source_filter_amfm = self._concat_roi_result_frames(roi_results, "df_source_filter_amfm")
        df_source_filter_amfm_series = self._concat_roi_result_frames(roi_results, "df_source_filter_amfm_series")
        df_source_filter_amfm_harmonics = self._concat_roi_result_frames(roi_results, "df_source_filter_amfm_harmonics")

        df_user_summary = self._concat_roi_result_frames(roi_results, "df_user_summary")
        df_user_cycles = self._concat_roi_result_frames(roi_results, "df_user_cycles")

        first = roi_results[0]

        # Smoothed tables are not pooled into a continuous sequence here.
        # Keeping them empty avoids giving the false impression that the ROIs form
        # one continuous temporal contour.
        df_smoothed = pd.DataFrame()
        df_smoothed_nf = pd.DataFrame()

        # ------------------------------------------------------------
        # Final summary from ROI means
        # ------------------------------------------------------------
        summary_data = self._build_summary_from_roi_means(df_roi_avg, file_path)
        # Experimental periodicity: combine the ROIs by number of cycle pairs
        # (mean over all pairs), not by the unweighted mean of ROI values.
        try:
            summary_data.update(combine_periodicity_summaries([
                r.get("summary_data") for r in roi_results if isinstance(r.get("summary_data"), dict)
            ]))
        except Exception as exc:
            print(f"[WARN] Experimental periodicity ROI combination failed: {exc}")

        if df_detailed is not None and not df_detailed.empty:
            summary_data["Total_Cycles_All_ROIs"] = int(len(df_detailed))

        df_avg = pd.DataFrame([summary_data])

        final_base = f"{base_stem}_ALL_ROI_MEAN"
        paths = self._analysis_file_paths(save_dir, final_base)

        try:
            # Experimental periodicity, pair-weighted over the ROIs (Research Mode only).
            if not self.user_mode:
                pd.DataFrame([{"File_Name": os.path.basename(file_path), **{
                    k: v for k, v in summary_data.items() if str(k).startswith("Periodicity_")
                }}]).to_csv(paths["periodicity_csv"], index=False)
        except Exception as exc:
            print(f"[WARN] Could not save experimental periodicity CSV: {exc}")

        # Save final combined CSVs.
        if df_detailed is not None and not df_detailed.empty:
            df_detailed.to_csv(paths["detailed_csv"], index=False)

        if df_detailed_nf is not None and not df_detailed_nf.empty:
            df_detailed_nf.to_csv(paths["detailed_nofilter_csv"], index=False)

        if df_region is not None and not df_region.empty:
            df_region.to_csv(paths["region_csv"], index=False)

        if df_roi_avg is not None and not df_roi_avg.empty:
            df_roi_avg.to_csv(
                os.path.join(save_dir, f"{base_stem}_ROI_level_summaries.csv"),
                index=False,
            )

        df_avg.to_csv(paths["averaged_csv"], index=False)

        duration_s = 0.0
        for t_start, t_end in selected_regions:
            try:
                duration_s += max(0.0, float(t_end) - float(t_start))
            except Exception:
                pass

        quick_row = self._make_quick_summary_row(
            summary_data,
            df_detailed,
            file_path,
            duration_s,
        )

        pd.DataFrame([quick_row]).to_csv(paths["quick_csv"], index=False)

        # Final ALL_ROI_MEAN PNG.
        if generate_figures:
            final_png = self._generate_multi_roi_mean_summary_figure(
                df_roi_avg=df_roi_avg,
                summary_data=summary_data,
                file_path=file_path,
                save_path=paths["final_png"],
            )
            generated_files.append(final_png)

        return {
            "audio_data": first.get("audio_data"),
            "sr": first.get("sr"),
            "times": first.get("times"),
            "pitch_hz": first.get("pitch_hz"),
            "cents_centered": first.get("cents_centered"),
            "t_uniform": first.get("t_uniform"),
            "cents_uniform": first.get("cents_uniform"),

            "df_detailed": df_detailed,
            "df_detailed_nofilter": df_detailed_nf,
            "df_smoothed": df_smoothed,
            "df_smoothed_nofilter": df_smoothed_nf,
            "df_region": df_region,
            "df_avg": df_avg,

            "df_regularity": df_regularity,
            "df_dynamics": df_dynamics,
            "df_dynamics_series": df_dynamics_series,
            "df_dynamics_phases": df_dynamics_phases,

            "df_integrated": df_integrated,
            "df_integrated_series": df_integrated_series,
            "df_integrated_rolling": df_integrated_rolling,

            "df_profile": df_profile,
            "df_profile_series": df_profile_series,
            "df_profile_phases": df_profile_phases,
            "df_profile_models": df_profile_models,

            "df_modulation_shape": df_modulation_shape,
            "df_modulation_shape_spectrum": df_modulation_shape_spectrum,
            "df_modulation_shape_rolling": df_modulation_shape_rolling,
            "df_modulation_shape_waveforms": df_modulation_shape_waveforms,

            "df_source_filter_amfm": df_source_filter_amfm,
            "df_source_filter_amfm_series": df_source_filter_amfm_series,
            "df_source_filter_amfm_harmonics": df_source_filter_amfm_harmonics,

            "df_user_summary": df_user_summary,
            "df_user_cycles": df_user_cycles,

            "summary_data": summary_data,
            "generated_files": [p for p in generated_files if isinstance(p, str)],
            "quick_row": quick_row,
            "paths": paths,
            "roi_results": roi_results,
        }

    def _analyze_file(
            self,
            file_path,
            selected_regions,
            save_dir,
            analysis_options,
            ask_for_harmonic_fallback=False,
            generate_figures=True,
            split_rois=True,
            base_name_suffix="",
    ):
        base_stem = self._sanitize_base_name(file_path)
        selected_regions = list(selected_regions or [])

        # ------------------------------------------------------------
        # Multi-ROI mode
        # ------------------------------------------------------------
        # If the user selected more than one ROI, do NOT concatenate them
        # for the advanced modules. Run the complete analysis separately
        # for each ROI, then create a final summary based on ROI means.
        if split_rois and len(selected_regions) > 1:
            return self._analyze_multi_roi_file(
                file_path=file_path,
                selected_regions=selected_regions,
                save_dir=save_dir,
                analysis_options=analysis_options,
                ask_for_harmonic_fallback=ask_for_harmonic_fallback,
                generate_figures=generate_figures,
                base_stem=base_stem,
            )

        base_name = base_stem if not base_name_suffix else f"{base_stem}_{base_name_suffix}"
        paths = self._analysis_file_paths(save_dir, base_name)
        audio_data, sr = load_audio(file_path)
        fmin, fmax = self._read_fmin_fmax()
        times, pitch_hz = self._extract_pitch_for_current_method(audio_data, sr, file_path, fmin, fmax)

        duration_s = float(len(audio_data) / sr) if sr and len(audio_data) else None

        times = self._repair_pitch_time_axis(
            times,
            pitch_hz,
            duration_s=duration_s,
            force=False,
        )

        pitch_hz, cents_centered, t_uniform, cents_uniform = self._prepare_centered_pitch_contour(
            times,
            pitch_hz,
            duration_s=duration_s,
        )

        if t_uniform is None or cents_uniform is None or len(t_uniform) < 2:
            raise RuntimeError("Resampling to uniform time grid failed.")

        pitch_times_source = times.copy()
        pitch_values_source = pitch_hz.copy()
        filtered_global = preprocess_vibrato_contour(
            cents_uniform,
            fs=100,
            lowcut=analysis_options["bandpass_lowcut"],
            highcut=analysis_options["bandpass_highcut"],
            order=analysis_options["bandpass_order"],
            median_kernel_size=analysis_options["median_kernel_size"],
            preserve_nans=True,
        )
        pd.DataFrame({"time_s": t_uniform, "centered_cents": cents_uniform, "vibrato_component_cents": filtered_global}).to_csv(paths["vibrato_component_csv"], index=False)
        generated_files = []

        # In User Mode, do not save diagnostic/research figures.
        # The app still computes the internal layers needed for Core FM, but
        # only the simplified user report is exported.
        diagnostic_figures = bool(generate_figures and not self.user_mode)

        if diagnostic_figures:
            generated_files.append(
                plot_before_after_filter(
                    t_uniform,
                    cents_uniform,
                    filtered_global,
                    save_path=paths["before_after_png"],
                )
            )

        # ------------------------------------------------------------
        # Global cycle detection
        # ------------------------------------------------------------
        peaks_g, troughs_g, _, _, t_valid_g, _, _ = detect_vibrato_cycles(
            t_uniform,
            cents_uniform,
            filtered_global,
            prominence=analysis_options["peak_prominence"],
            distance=analysis_options["peak_distance"],
            smoothing_window=analysis_options["detection_smoothing_window"],
            extent_mode=analysis_options["extent_mode"],
            extent_source=analysis_options["extent_source"],
            rhe_window_size=analysis_options["rhe_window_size"],
        )

        # ------------------------------------------------------------
        # Avoid duplicated global/region peak-trough plots
        # ------------------------------------------------------------
        skip_global_peak_plot = self._single_region_matches_global(
            selected_regions,
            t_uniform,
            tolerance_s=0.025,
        )

        if diagnostic_figures and not skip_global_peak_plot and len(t_valid_g) > 0:
            generated_files.append(
                plot_peaks_troughs(
                    t_valid_g,
                    filtered_global[np.isfinite(filtered_global)],
                    peaks_g,
                    troughs_g,
                    save_path=paths["peaks_global_png"],
                    title="Peak and Trough Detection - Global",
                )
            )
        all_cycle_params = []
        all_cycle_params_nofilter = []
        region_list = []
        self.edge_guard_excluded_half_cycles = 0
        self.full_cycle_windows = []
        self.cycle_model_regions = []
        self._full_cycle_contour = None
        for reg_idx, (t_start, t_end) in enumerate(selected_regions):
            mask = (t_uniform >= t_start) & (t_uniform <= t_end)
            t_region = t_uniform[mask]
            cents_region = cents_uniform[mask]
            if len(t_region) < 2:
                continue
            region_pitch_mask = (times >= t_start) & (times <= t_end)
            region_pitch = pitch_hz[region_pitch_mask] if np.any(region_pitch_mask) else np.array([])
            cents_filtered_region, peaks, troughs, _, half_cycle_extents, t_valid, raw_valid, all_idx = self._run_cycle_detection(t_region, cents_region, analysis_options, no_filter=False, precomputed_filtered=filtered_global[mask])
            region_peak_path = os.path.join(save_dir, f"{base_name}_analysis_peaks_troughs_region_{reg_idx + 1}.png")
            if diagnostic_figures and len(t_valid) > 0:
                generated_files.append(
                    plot_peaks_troughs(
                        t_valid,
                        cents_filtered_region[np.isfinite(cents_filtered_region)],
                        peaks,
                        troughs,
                        save_path=region_peak_path,
                        title=f"Peak and Trough Detection - Region {reg_idx + 1}",
                    )
                )
            if len(all_idx) >= 2:
                cycle_params = compute_cycle_parameters(t_valid, raw_valid, half_cycle_extents, all_idx, extent_mode=analysis_options["extent_mode"], rhe_window_size=analysis_options["rhe_window_size"])
                filtered_params = filter_vibrato_cycles(cycle_params, min_half_extent=analysis_options["min_half_extent"], max_half_extent=analysis_options["max_half_extent"], min_rate_hz=analysis_options["min_rate_hz"], max_rate_hz=analysis_options["max_rate_hz"])
                filtered_params, n_edge = exclude_edge_half_cycles(filtered_params, t_uniform, cents_uniform, guard_periods=float(analysis_options.get("edge_guard_periods", 1.0)))
                self.edge_guard_excluded_half_cycles += int(n_edge)
            else:
                filtered_params = []
            if filtered_params:
                region_full_cycles = self._collect_full_cycles(filtered_params, t_uniform, cents_uniform, all_idx, t_start, t_end, os.path.basename(file_path))
                for cp in filtered_params:
                    cp["File_Name"] = os.path.basename(file_path)
                    cp["Region_Start"] = t_start
                    cp["Region_End"] = t_end
                df_region_cycles = create_vibrato_dataframe(filtered_params)
                region_stats = self._compute_region_stats(df_region_cycles, region_pitch, t_start, t_end, os.path.basename(file_path))
                if region_stats is not None:
                    region_stats.update(summarize_full_cycles(region_full_cycles))
                    if region_stats.get("FullCycle_Windows", 0) >= 2:
                        _r = np.array([c["rate_hz"] for c in region_full_cycles], dtype=float)
                        region_stats["HalfCycle_Avg_Rate_Hz"] = region_stats["Avg_Rate_Hz"]
                        region_stats["HalfCycle_CV_Rate_%"] = region_stats["CV_Rate_%"]
                        region_stats["Avg_Rate_Hz"] = (region_stats["FullCycle_Rate_FromMeanPeriod_Hz"] if str(analysis_options.get("primary_rate_definition", "mean_period")).strip().lower() == "mean_period" else region_stats["FullCycle_Rate_Hz"])
                        region_stats["StDev_Rate_Hz"] = region_stats["FullCycle_Rate_SD_Hz"]
                        region_stats["Median_Rate_Hz"] = float(np.nanmedian(_r))
                        region_stats["CV_Rate_%"] = region_stats["FullCycle_Rate_CV_percent"]
                    for cp in filtered_params:
                        cp.update({
                            "Region_Num_Cycles": region_stats["Num_Cycles"],
                            "Region_Avg_Rate_Hz": region_stats["Avg_Rate_Hz"],
                            "Region_StDev_Rate_Hz": region_stats["StDev_Rate_Hz"],
                            "Region_Median_Rate_Hz": region_stats["Median_Rate_Hz"],
                            "Region_Avg_Extent_cents": region_stats["Avg_Extent_cents"],
                            "Region_StDev_Extent_cents": region_stats["StDev_Extent_cents"],
                            "Region_Median_Extent_cents": region_stats["Median_Extent_cents"],
                            "Region_Avg_RFC_cents_per_s": region_stats["Avg_RFC_cents_per_s"],
                            "Region_StDev_RFC_cents_per_s": region_stats["StDev_RFC_cents_per_s"],
                            "Region_Median_RFC_cents_per_s": region_stats["Median_RFC_cents_per_s"],
                            "Region_Jitter": region_stats["Jitter"],
                            "Region_CV_Rate_%": region_stats["CV_Rate_%"],
                            "Region_CV_Extent_%": region_stats["CV_Extent_%"],
                            "Region_Avg_F0_Hz": region_stats["Avg_F0_Hz"],
                            "Region_Min_F0_Hz": region_stats["Min_F0_Hz"],
                            "Region_Max_F0_Hz": region_stats["Max_F0_Hz"],
                        })
                    region_list.append(region_stats)
                    all_cycle_params.extend(filtered_params)
            _, _, _, _, hce_nf, t_valid_nf, raw_valid_nf, all_idx_nf = self._run_cycle_detection(t_region, cents_region, analysis_options, no_filter=True)
            if len(all_idx_nf) >= 2:
                cycle_params_nf = compute_cycle_parameters(t_valid_nf, raw_valid_nf, hce_nf, all_idx_nf, extent_mode=analysis_options["extent_mode"], rhe_window_size=analysis_options["rhe_window_size"])
                filtered_params_nf = filter_vibrato_cycles(cycle_params_nf, min_half_extent=analysis_options["min_half_extent"], max_half_extent=analysis_options["max_half_extent"], min_rate_hz=analysis_options["min_rate_hz"], max_rate_hz=analysis_options["max_rate_hz"])
                if filtered_params_nf:
                    for cp in filtered_params_nf:
                        cp["File_Name"] = os.path.basename(file_path)
                        cp["Region_Start"] = t_start
                        cp["Region_End"] = t_end
                    all_cycle_params_nofilter.extend(filtered_params_nf)
        if not all_cycle_params:
            response = messagebox.askyesno("Alternative Analysis", "No valid vibrato cycles were found using the selected analysis settings.\nWould you like to try a harmonic-based fallback?") if ask_for_harmonic_fallback else True
            if response:
                t_h, harmonic_pitch, harmonic_num = self._extract_harmonic_contour(audio_data, sr, pitch_hz)
                if t_h is not None and harmonic_pitch is not None and np.any(np.isfinite(harmonic_pitch)):
                    self.alternative_used = True
                    self.harmonic_used = harmonic_num
                    self.harmonic_frequency = float(np.nanmedian(harmonic_pitch))
                    cents_h = convert_to_cents(harmonic_pitch)
                    cents_h_centered = remove_mean_or_median(cents_h, use_median=True)
                    # A harmonic contour has the same modulation depth in cents
                    # as its fundamental because the harmonic multiplier cancels
                    # inside the logarithmic frequency ratio.  Divide Hz by the
                    # harmonic number to recover F0, but never divide cents.
                    cents_adjusted = cents_h_centered
                    t_uniform_h, cents_uniform_h = resample_to_uniform_time(t_h, cents_adjusted, new_sr=100, method=analysis_options["resample_method"])
                    if t_uniform_h is not None and cents_uniform_h is not None:
                        filtered_global_h = preprocess_vibrato_contour(
                            cents_uniform_h,
                            fs=100,
                            lowcut=analysis_options["bandpass_lowcut"],
                            highcut=analysis_options["bandpass_highcut"],
                            order=analysis_options["bandpass_order"],
                            median_kernel_size=analysis_options["median_kernel_size"],
                            preserve_nans=True,
                        )
                        self.edge_guard_excluded_half_cycles = 0
                        self.full_cycle_windows = []
                        self.cycle_model_regions = []
                        pitch_times_source = t_h.copy()
                        pitch_values_source = harmonic_pitch / max(int(harmonic_num), 1)
                        all_cycle_params = []
                        all_cycle_params_nofilter = []
                        region_list = []
                        for reg_idx, (t_start, t_end) in enumerate(selected_regions):
                            mask = (t_uniform_h >= t_start) & (t_uniform_h <= t_end)
                            t_region = t_uniform_h[mask]
                            cents_region = cents_uniform_h[mask]
                            if len(t_region) < 2:
                                continue
                            region_pitch_mask = (t_h >= t_start) & (t_h <= t_end)
                            region_pitch = (harmonic_pitch[region_pitch_mask] / max(int(harmonic_num), 1)) if np.any(region_pitch_mask) else np.array([])
                            cents_filtered_region, peaks, troughs, _, half_cycle_extents, t_valid, raw_valid, all_idx = self._run_cycle_detection(t_region, cents_region, analysis_options, no_filter=False, precomputed_filtered=filtered_global_h[mask])
                            region_peak_path = os.path.join(save_dir, f"{base_name}_analysis_peaks_troughs_harmonic_region_{reg_idx + 1}.png")
                            if generate_figures and len(t_valid) > 0:
                                generated_files.append(plot_peaks_troughs(t_valid, cents_filtered_region[np.isfinite(cents_filtered_region)], peaks, troughs, save_path=region_peak_path))
                            if len(all_idx) >= 2:
                                cycle_params = compute_cycle_parameters(t_valid, raw_valid, half_cycle_extents, all_idx, extent_mode=analysis_options["extent_mode"], rhe_window_size=analysis_options["rhe_window_size"])
                                filtered_params = filter_vibrato_cycles(cycle_params, min_half_extent=analysis_options["min_half_extent"], max_half_extent=analysis_options["max_half_extent"], min_rate_hz=analysis_options["min_rate_hz"], max_rate_hz=analysis_options["max_rate_hz"])
                                filtered_params, n_edge = exclude_edge_half_cycles(filtered_params, t_uniform_h, cents_uniform_h, guard_periods=float(analysis_options.get("edge_guard_periods", 1.0)))
                                self.edge_guard_excluded_half_cycles += int(n_edge)
                            else:
                                filtered_params = []
                            if filtered_params:
                                region_full_cycles = self._collect_full_cycles(filtered_params, t_uniform_h, cents_uniform_h, all_idx, t_start, t_end, os.path.basename(file_path))
                                for cp in filtered_params:
                                    cp["File_Name"] = os.path.basename(file_path)
                                    cp["Region_Start"] = t_start
                                    cp["Region_End"] = t_end
                                    cp["Analysis"] = f"Harmonic {harmonic_num}"
                                df_region_cycles = create_vibrato_dataframe(filtered_params)
                                region_stats = self._compute_region_stats(df_region_cycles, region_pitch, t_start, t_end, os.path.basename(file_path))
                                if region_stats is not None:
                                    region_stats.update(summarize_full_cycles(region_full_cycles))
                                    if region_stats.get("FullCycle_Windows", 0) >= 2:
                                        _r = np.array([c["rate_hz"] for c in region_full_cycles], dtype=float)
                                        region_stats["HalfCycle_Avg_Rate_Hz"] = region_stats["Avg_Rate_Hz"]
                                        region_stats["HalfCycle_CV_Rate_%"] = region_stats["CV_Rate_%"]
                                        region_stats["Avg_Rate_Hz"] = (region_stats["FullCycle_Rate_FromMeanPeriod_Hz"] if str(analysis_options.get("primary_rate_definition", "mean_period")).strip().lower() == "mean_period" else region_stats["FullCycle_Rate_Hz"])
                                        region_stats["StDev_Rate_Hz"] = region_stats["FullCycle_Rate_SD_Hz"]
                                        region_stats["Median_Rate_Hz"] = float(np.nanmedian(_r))
                                        region_stats["CV_Rate_%"] = region_stats["FullCycle_Rate_CV_percent"]
                                    region_stats["Analysis"] = f"Harmonic {harmonic_num}"
                                    region_list.append(region_stats)
                                all_cycle_params.extend(filtered_params)
                            _, _, _, _, hce_nf, t_valid_nf, raw_valid_nf, all_idx_nf = self._run_cycle_detection(t_region, cents_region, analysis_options, no_filter=True)
                            if len(all_idx_nf) >= 2:
                                cycle_params_nf = compute_cycle_parameters(t_valid_nf, raw_valid_nf, hce_nf, all_idx_nf, extent_mode=analysis_options["extent_mode"], rhe_window_size=analysis_options["rhe_window_size"])
                                filtered_params_nf = filter_vibrato_cycles(cycle_params_nf, min_half_extent=analysis_options["min_half_extent"], max_half_extent=analysis_options["max_half_extent"], min_rate_hz=analysis_options["min_rate_hz"], max_rate_hz=analysis_options["max_rate_hz"])
                                if filtered_params_nf:
                                    for cp in filtered_params_nf:
                                        cp["File_Name"] = os.path.basename(file_path)
                                        cp["Region_Start"] = t_start
                                        cp["Region_End"] = t_end
                                        cp["Analysis"] = f"Harmonic {harmonic_num}"
                                    all_cycle_params_nofilter.extend(filtered_params_nf)
        if not all_cycle_params:
            raise RuntimeError("No valid vibrato cycles were found with the current settings.")
        df_detailed = create_vibrato_dataframe(all_cycle_params)
        df_detailed["File_Name"] = os.path.basename(file_path)
        if "VibratoRate" not in df_detailed.columns:
            df_detailed["VibratoRate"] = 1.0 / (2.0 * df_detailed["cycle_time"])
        if all_cycle_params_nofilter:
            df_detailed_nf = create_vibrato_dataframe(all_cycle_params_nofilter)
            df_detailed_nf["File_Name"] = os.path.basename(file_path)
            if "VibratoRate" not in df_detailed_nf.columns:
                df_detailed_nf["VibratoRate"] = 1.0 / (2.0 * df_detailed_nf["cycle_time"])
        else:
            df_detailed_nf = pd.DataFrame(columns=df_detailed.columns)
        df_smoothed = smooth_vibrato_parameters(df_detailed, window_size=analysis_options["smoothing_window"])
        df_smoothed_nf = smooth_vibrato_parameters(df_detailed_nf, window_size=analysis_options["smoothing_window"]) if not df_detailed_nf.empty else pd.DataFrame()
        df_detailed.to_csv(paths["detailed_csv"], index=False)
        df_smoothed.to_csv(paths["detailed_smoothed_csv"])
        if not df_detailed_nf.empty:
            df_detailed_nf.to_csv(paths["detailed_nofilter_csv"], index=False)
        if not df_smoothed_nf.empty:
            df_smoothed_nf.to_csv(paths["detailed_nofilter_smoothed_csv"])
        df_region = pd.DataFrame(region_list) if region_list else pd.DataFrame()
        if not df_region.empty:
            df_region.to_csv(paths["region_csv"], index=False)
        cycle_times_all = df_detailed["cycle_time"].dropna().values
        cycle_extents_all = df_detailed["half_extent_cents"].dropna().values
        global_stats = analyze_vibrato(
            df_detailed["cycle_time"].values, df_detailed["half_extent_cents"].values,
            start_times=df_detailed["extrema_time_1_s"].values if "extrema_time_1_s" in df_detailed else None)
        cv_rate, cv_extent = compute_cv(cycle_times_all, cycle_extents_all)
        if not df_smoothed.empty and ('cycle_time', 'mean') in df_smoothed.columns:
            smoothed_cycle_times = df_smoothed[('cycle_time', 'mean')].dropna().values
            smoothed_cycle_extents = df_smoothed[('half_extent_cents', 'mean')].dropna().values
            global_stats_smooth = analyze_vibrato(smoothed_cycle_times, smoothed_cycle_extents)
        else:
            global_stats_smooth = analyze_vibrato(np.array([]), np.array([]))
        rate_raw_f = df_detailed["VibratoRate"].dropna().values
        extent_raw_f = df_detailed["half_extent_cents"].dropna().values
        ctime_raw_f = df_detailed["cycle_time"].dropna().values
        sampen_rate_f = self._safe_sampen(rate_raw_f, "rate_filtered_raw")
        sampen_extent_f = self._safe_sampen(extent_raw_f, "extent_filtered_raw")
        sampen_ctime_f = self._safe_sampen(ctime_raw_f, "cycle_time_filtered_raw")
        cv_rate_raw_f = float((np.nanstd(rate_raw_f, ddof=1) / np.nanmean(rate_raw_f)) * 100.0) if len(rate_raw_f) > 1 and np.nanmean(rate_raw_f) != 0 else np.nan
        cv_extent_raw_f = float((np.nanstd(extent_raw_f, ddof=1) / np.nanmean(extent_raw_f)) * 100.0) if len(extent_raw_f) > 1 and np.nanmean(extent_raw_f) != 0 else np.nan
        if not df_smoothed.empty and ('cycle_time', 'mean') in df_smoothed.columns:
            rate_smooth_f = (1.0 / (2.0 * df_smoothed[('cycle_time', 'mean')])).dropna().values
            extent_smooth_f = df_smoothed[('half_extent_cents', 'mean')].dropna().values
            ctime_smooth_f = df_smoothed[('cycle_time', 'mean')].dropna().values
        else:
            rate_smooth_f = np.array([])
            extent_smooth_f = np.array([])
            ctime_smooth_f = np.array([])
        if not df_detailed_nf.empty:
            rate_raw_nf = df_detailed_nf["VibratoRate"].dropna().values
            extent_raw_nf = df_detailed_nf["half_extent_cents"].dropna().values
            ctime_raw_nf = df_detailed_nf["cycle_time"].dropna().values
        else:
            rate_raw_nf = np.array([])
            extent_raw_nf = np.array([])
            ctime_raw_nf = np.array([])
        cv_rate_raw_nf = float((np.nanstd(rate_raw_nf, ddof=1) / np.nanmean(rate_raw_nf)) * 100.0) if len(rate_raw_nf) > 1 and np.nanmean(rate_raw_nf) != 0 else np.nan
        cv_extent_raw_nf = float((np.nanstd(extent_raw_nf, ddof=1) / np.nanmean(extent_raw_nf)) * 100.0) if len(extent_raw_nf) > 1 and np.nanmean(extent_raw_nf) != 0 else np.nan
        target = self.sampen_target.get()
        selected_sampen = sampen_rate_f if target == "rate" else (sampen_extent_f if target == "extent" else sampen_ctime_f)
        if not df_region.empty:
            mean_pitch = float(np.nanmean(df_region["Avg_F0_Hz"])) if "Avg_F0_Hz" in df_region else np.nan
            min_pitch = float(np.nanmean(df_region["Min_F0_Hz"])) if "Min_F0_Hz" in df_region else np.nan
            max_pitch = float(np.nanmean(df_region["Max_F0_Hz"])) if "Max_F0_Hz" in df_region else np.nan
        else:
            mean_pitch = float(np.nanmean(pitch_hz)) if np.any(np.isfinite(pitch_hz)) else np.nan
            min_pitch = float(np.nanmin(pitch_hz)) if np.any(np.isfinite(pitch_hz)) else np.nan
            max_pitch = float(np.nanmax(pitch_hz)) if np.any(np.isfinite(pitch_hz)) else np.nan
        (
            regularity_summary,
            dynamics_summary,
            integrated_summary,
            profile_summary,
            df_regularity,
            df_dynamics,
            df_dynamics_series,
            df_dynamics_phases,
            df_integrated,
            df_integrated_series,
            df_integrated_rolling,
            df_profile,
            df_profile_series,
            df_profile_phases,
            df_profile_models,
            df_modulation_shape,
            df_modulation_shape_spectrum,
            df_modulation_shape_rolling,
            df_modulation_shape_waveforms,
            df_source_filter_amfm,
            df_source_filter_amfm_series,
            df_source_filter_amfm_harmonics,
            extra_files,
        ) = self._compute_regularity_and_dynamics(
            df_detailed=df_detailed,
            pitch_times_source=pitch_times_source,
            pitch_values_source=pitch_values_source,
            selected_regions=selected_regions,
            file_path=file_path,
            paths=paths,
            audio_data=audio_data,
            sr=sr,
            generate_figures=diagnostic_figures,
        )
        generated_files.extend(extra_files)
        summary_data = {
            "mean_rate_unsmoothed": global_stats.get("mean_rate", np.nan),
            "stdev_rate_unsmoothed": global_stats.get("stdev_rate", np.nan),
            "median_rate_unsmoothed": global_stats.get("median_rate", np.nan),
            "mean_extent_unsmoothed": global_stats.get("mean_extent", np.nan),
            "stdev_extent_unsmoothed": global_stats.get("stdev_extent", np.nan),
            "median_extent_unsmoothed": global_stats.get("median_extent", np.nan),
            "mean_rfc_unsmoothed": global_stats.get("mean_rfc", np.nan),
            "stdev_rfc_unsmoothed": global_stats.get("stdev_rfc", np.nan),
            "median_rfc_unsmoothed": global_stats.get("median_rfc", np.nan),
            "mean_rate_smooth": global_stats_smooth.get("mean_rate", np.nan),
            "stdev_rate_smooth": global_stats_smooth.get("stdev_rate", np.nan),
            "median_rate_smooth": global_stats_smooth.get("median_rate", np.nan),
            "mean_extent_smooth": global_stats_smooth.get("mean_extent", np.nan),
            "stdev_extent_smooth": global_stats_smooth.get("stdev_extent", np.nan),
            "median_extent_smooth": global_stats_smooth.get("median_extent", np.nan),
            "mean_rfc_smooth": global_stats_smooth.get("mean_rfc", np.nan),
            "stdev_rfc_smooth": global_stats_smooth.get("stdev_rfc", np.nan),
            "median_rfc_smooth": global_stats_smooth.get("median_rfc", np.nan),
            "Global_Jitter": global_stats.get("jitter", np.nan),
            "CV_HalfCycleDuration_%": global_stats.get("cv_cycle_time_percent", np.nan),
            "EdgeGuard_Excluded_HalfCycles": int(getattr(self, "edge_guard_excluded_half_cycles", 0)),
            "Global_CV_Rate_%": cv_rate,
            "Global_CV_Extent_%": cv_extent,
            "mean_pitch_hz": mean_pitch,
            "min_pitch_hz": min_pitch,
            "max_pitch_hz": max_pitch,
            "HarmonicUsed": "Fundamental" if not self.alternative_used else f"Harmonic {self.harmonic_used}",
            "HarmonicFrequency": self.harmonic_frequency if self.alternative_used else mean_pitch,
            "SampEn_Rate_Filtered": sampen_rate_f,
            "SampEn_Extent_Filtered": sampen_extent_f,
            "SampEn_CycleTime_Filtered": sampen_ctime_f,
            "CV_Rate_Filtered_%": cv_rate_raw_f,
            "CV_Extent_Filtered_%": cv_extent_raw_f,
            "SampEn_Rate_NoFilter": self._safe_sampen(rate_raw_nf, "rate_nofilter_raw"),
            "SampEn_Extent_NoFilter": self._safe_sampen(extent_raw_nf, "extent_nofilter_raw"),
            "SampEn_CycleTime_NoFilter": self._safe_sampen(ctime_raw_nf, "cycle_time_nofilter_raw"),
            "CV_Rate_NoFilter_%": cv_rate_raw_nf,
            "CV_Extent_NoFilter_%": cv_extent_raw_nf,
            "Selected_SampEn_Value": selected_sampen,
            "SampEn_Target": target,
            "SampEn_Distance": self.sampen_distance.get(),
            "PitchMethod": self.actual_pitch_method.get(),
            "PraatAdaptiveFloorUsed": (
                bool(self.last_praat_adaptive_used)
                if self.actual_pitch_method.get() == "praat"
                else False
            ),
            "PraatPitchFloor_Hz": (
                self.last_praat_pitch_floor_hz
                if self.actual_pitch_method.get() == "praat"
                else np.nan
            ),
            "PraatPreliminaryMedianF0_Hz": (
                self.last_praat_preliminary_median_f0_hz
                if self.actual_pitch_method.get() == "praat"
                else np.nan
            ),
            "PYIN_FrameLength_s": (
                float(__import__("pitch").LAST_PYIN_INFO.get("frame_length_s", np.nan))
                if self.actual_pitch_method.get() == "yin"
                else np.nan
            ),
            "PYIN_SearchFloor_Hz": (
                float(__import__("pitch").LAST_PYIN_INFO.get("fmin_used_hz", np.nan))
                if self.actual_pitch_method.get() == "yin"
                else np.nan
            ),
            "F0_OctaveGuard_Status": str(self._octave_guard_field("status", "not_applicable")),
            "F0_OctaveGuard_ReferenceMedianF0_Hz": float(self._octave_guard_field("anchor_median_f0_hz")),
            "F0_OctaveGuard_OffFraction_FirstPass": float(self._octave_guard_field("off_fraction_first_pass")),
            "F0_OctaveGuard_OffFraction_Final": float(self._octave_guard_field("off_fraction_final")),
            "F0_OctaveGuard_SearchFloor_Hz": float(self._octave_guard_field("search_floor_hz")),
            "F0_OctaveGuard_SearchCeiling_Hz": float(self._octave_guard_field("search_ceiling_hz")),
            # Harmonic on which SFEEDS was measured (1 = the fundamental)
            "F0_OctaveGuard_SFEEDS_Harmonic": float(self._octave_guard_field("harmonic")),
            "ExtentMode": analysis_options["extent_mode"].upper(),
            "ExtentSource": analysis_options["extent_source"],
            "ResampleMethod": analysis_options["resample_method"],
            "PeakProminence": analysis_options["peak_prominence"],
            "PeakDistance": analysis_options["peak_distance"],
            "DetectionSmoothingWindow": analysis_options["detection_smoothing_window"],
            "RHEWindowSize": analysis_options["rhe_window_size"],
            "BandpassLowHz": analysis_options["bandpass_lowcut"],
            "BandpassHighHz": analysis_options["bandpass_highcut"],
            "BandpassOrder": analysis_options["bandpass_order"],
            "MedianKernelSize": analysis_options["median_kernel_size"],
            "OutlierThresholdMAD": analysis_options["outlier_threshold"],
            "MinHalfExtent": analysis_options["min_half_extent"],
            "MaxHalfExtent": analysis_options["max_half_extent"],
            "MinRateHz": analysis_options["min_rate_hz"],
            "MaxRateHz": analysis_options["max_rate_hz"],
            "AnalysisCredits": ANALYSIS_CREDITS_TEXT,
        }
        summary_data.update(regularity_summary)
        summary_data.update(dynamics_summary)
        summary_data.update(integrated_summary)
        summary_data.update(profile_summary)
        # Experimental (2.2.0): cycle-to-cycle periodicity, NaN defaults when not computed.
        try:
            summary_data.update(periodicity_empty_dict())
            summary_data.update(getattr(self, "_periodicity_summary_last", None) or {})
        except Exception as exc:
            print(f"[WARN] Experimental periodicity summary failed: {exc}")

        # Optional Modulation Shape summary
        # The dictionary modulation_shape_summary exists only inside
        # _compute_regularity_and_dynamics(), so here we recover it from
        # df_modulation_shape.
        if df_modulation_shape is not None and not df_modulation_shape.empty:
            try:
                summary_data.update(df_modulation_shape.iloc[0].to_dict())
            except Exception:
                pass

        # Optional experimental Source-filter AM/FM summary
        # The dictionary source_filter_summary also exists only inside
        # _compute_regularity_and_dynamics(), so here we recover it from
        # df_source_filter_amfm.
        if df_source_filter_amfm is not None and not df_source_filter_amfm.empty:
            try:
                summary_data.update(df_source_filter_amfm.iloc[0].to_dict())
            except Exception:
                pass

        self._apply_full_cycle_summary(summary_data, analysis_options, paths)
        try:
            summary_data.update(noise_floor_for_regions(
                pitch_times_source, pitch_values_source, selected_regions,
                summary_data.get("mean_extent_unsmoothed", np.nan),
            ))
        except Exception as exc:
            print(f"[WARN] F0 noise-floor diagnostic failed: {exc}")
        # Web 0.9.9 Core FM, reported separately. The published 2.0.3 Core FM
        # (Integrated_* fields) is unchanged and remains the primary index.
        try:
            summary_data.update(compute_web_corefm(
                list(getattr(self, "full_cycle_windows", []) or []),
                pitch_times_source, pitch_values_source, selected_regions,
            ))
        except Exception as exc:
            print(f"[WARN] Web 0.9.9 Core FM failed: {exc}")
        summary_data["ROI_InterpretationNote"] = self._build_roi_interpretation_note(summary_data)

        df_avg = pd.DataFrame([{**summary_data, "File_Name": os.path.basename(file_path)}])
        df_avg.to_csv(paths["averaged_csv"], index=False)
        duration_s = float(t_uniform[-1] - t_uniform[0]) if len(t_uniform) > 1 else (float(len(audio_data) / sr) if sr else np.nan)
        quick_row = self._make_quick_summary_row(summary_data, df_detailed, file_path, duration_s)
        pd.DataFrame([quick_row]).to_csv(paths["quick_csv"], index=False)

        df_user_summary = pd.DataFrame()
        df_user_cycles = pd.DataFrame()

        if self.user_mode:
            user_row = self._make_user_summary_row(
                summary_data=summary_data,
                df_detailed=df_detailed,
                file_path=file_path,
                duration_s=duration_s,
            )
            df_user_summary = pd.DataFrame([user_row])
            df_user_summary.to_csv(paths["user_summary_csv"], index=False)

            df_user_cycles = self._make_user_cycle_table(df_detailed)
            if df_user_cycles is not None and not df_user_cycles.empty:
                df_user_cycles.to_csv(paths["user_cycles_csv"], index=False)

        final_png = None
        if generate_figures:
            if self.user_mode:
                final_png = self._generate_user_mode_report(
                    df_detailed=df_detailed,
                    summary_data=summary_data,
                    filename=file_path,
                    save_path=paths["user_report_png"],
                )
                generated_files.append(final_png)
            else:
                generated_files.append(
                    plot_vibrato_rate(
                        df_detailed,
                        df_smoothed,
                        save_path=paths["vibrato_rate_png"],
                    )
                )
                jitter_metrics = full_cycle_jitter_metrics(list(getattr(self, "full_cycle_windows", []) or []))
                final_png = self._generate_final_analysis_figure(
                    df_detailed,
                    df_smoothed,
                    summary_data,
                    jitter_metrics,
                    file_path,
                    paths["final_png"],
                )
                generated_files.append(final_png)

        if self.user_mode:
            self._remove_user_mode_research_outputs(paths)
            generated_files = [
                p for p in generated_files
                if isinstance(p, str) and os.path.exists(p)
            ]
        return {
            "audio_data": audio_data,
            "sr": sr,
            "times": times,
            "pitch_hz": pitch_hz,
            "cents_centered": cents_centered,
            "t_uniform": t_uniform,
            "cents_uniform": cents_uniform,
            "df_detailed": df_detailed,
            "df_detailed_nofilter": df_detailed_nf,
            "df_smoothed": df_smoothed,
            "df_smoothed_nofilter": df_smoothed_nf,
            "df_region": df_region,
            "df_avg": df_avg,
            "df_regularity": df_regularity,
            "df_dynamics": df_dynamics,
            "df_dynamics_series": df_dynamics_series,
            "df_dynamics_phases": df_dynamics_phases,
            "df_integrated": df_integrated,
            "df_integrated_series": df_integrated_series,
            "df_integrated_rolling": df_integrated_rolling,
            "summary_data": summary_data,
            "generated_files": [p for p in generated_files if isinstance(p, str)],
            "quick_row": quick_row,
            "paths": paths,
            "df_user_summary": df_user_summary,
            "df_user_cycles": df_user_cycles,
            "df_profile": df_profile,
            "df_profile_series": df_profile_series,
            "df_profile_phases": df_profile_phases,
            "df_profile_models": df_profile_models,
            "df_modulation_shape": df_modulation_shape,
            "df_modulation_shape_spectrum": df_modulation_shape_spectrum,
            "df_modulation_shape_rolling": df_modulation_shape_rolling,
            "df_modulation_shape_waveforms": df_modulation_shape_waveforms,
            "df_source_filter_amfm": df_source_filter_amfm,
            "df_source_filter_amfm_series": df_source_filter_amfm_series,
            "df_source_filter_amfm_harmonics": df_source_filter_amfm_harmonics,
        }

    def _remove_csv_outputs_from_result(self, result):
        """
        Remove CSV files generated internally when the user selected figures_only.

        This also removes CSV files from per-ROI child analyses.
        """
        try:
            paths = result.get("paths", {}) if isinstance(result, dict) else {}
        except Exception:
            paths = {}

        for path in paths.values():
            try:
                if isinstance(path, str) and path.lower().endswith(".csv") and os.path.isfile(path):
                    os.remove(path)
            except Exception as exc:
                print(f"[WARN] Could not remove CSV output {path}: {exc}")

        # Multi-ROI support: remove CSVs generated by ROI-specific child analyses.
        try:
            for child in result.get("roi_results", []):
                self._remove_csv_outputs_from_result(child)
        except Exception as exc:
            print(f"[WARN] Could not remove ROI child CSV outputs: {exc}")

    def run_analysis(self):
        if not self.selected_regions:
            messagebox.showerror("Error", "No regions selected!")
            return
        if self.audio_data is None or not self.file_path:
            messagebox.showerror("Error", "No audio data loaded!")
            return
        save_dir = filedialog.askdirectory(title="Select folder to save analysis results", initialdir=str(self._default_save_dir()))
        if not save_dir or not os.access(save_dir, os.W_OK):
            messagebox.showerror("Error", "Invalid or unwritable directory selected!")
            return
        if self.user_mode:
            # User Mode is locked and preconfigured.
            self._apply_app_mode_analysis_preset()
            single_output_mode = "csv_and_figures"
            single_generate_figures = True
            single_save_csv = True
        else:
            dialog = AnalysisOptionsDialog(self.root, self.analysis_options)
            self.root.wait_window(dialog)
            if dialog.result is None:
                return
            self.analysis_options.update(dialog.result)

            output_dialog = BatchOutputModeDialog(
                self.root,
                initial_mode="csv_and_figures",
                modes=["csv_and_figures", "figures_only"],
                window_title="Analysis Output Options",
                title_text="Choose what the current-file analysis should save:",
            )
            self.root.wait_window(output_dialog)
            if output_dialog.result is None:
                return

            single_output_mode = output_dialog.result
            single_generate_figures = True
            single_save_csv = single_output_mode == "csv_and_figures"

        try:
            self.alternative_used = False
            self.harmonic_used = None
            self.harmonic_frequency = None
            result = self._analyze_file(
                self.file_path,
                list(self.selected_regions),
                save_dir,
                self.analysis_options,
                ask_for_harmonic_fallback=True,
                generate_figures=single_generate_figures,
            )

            if not single_save_csv:
                self._remove_csv_outputs_from_result(result)
            self.audio_data = result["audio_data"]
            self.sr = result["sr"]
            self.times = result["times"]
            self.pitch_hz = result["pitch_hz"]
            self.cents_centered = result["cents_centered"]
            self.t_uniform = result["t_uniform"]
            self.cents_uniform = result["cents_uniform"]
            self.df_detailed = result["df_detailed"]
            self.df_detailed_nofilter = result["df_detailed_nofilter"]
            self.df_smoothed = result["df_smoothed"]
            self.df_smoothed_nofilter = result["df_smoothed_nofilter"]
            self.df_region = result["df_region"]
            self.df_avg = result["df_avg"]
            self.df_regularity = result["df_regularity"]
            self.df_dynamics = result["df_dynamics"]
            self.df_dynamics_series = result["df_dynamics_series"]
            self.df_dynamics_phases = result["df_dynamics_phases"]

            self.df_integrated = result["df_integrated"]
            self.df_integrated_series = result["df_integrated_series"]
            self.df_integrated_rolling = result["df_integrated_rolling"]

            self.df_profile = result["df_profile"]
            self.df_profile_series = result["df_profile_series"]
            self.df_profile_phases = result["df_profile_phases"]
            self.df_profile_models = result["df_profile_models"]
            self.df_modulation_shape = result.get("df_modulation_shape")
            self.df_modulation_shape_spectrum = result.get("df_modulation_shape_spectrum")
            self.df_modulation_shape_rolling = result.get("df_modulation_shape_rolling")
            self.df_modulation_shape_waveforms = result.get("df_modulation_shape_waveforms")

            self.df_source_filter_amfm = result.get("df_source_filter_amfm")
            self.df_source_filter_amfm_series = result.get("df_source_filter_amfm_series")
            self.df_source_filter_amfm_harmonics = result.get("df_source_filter_amfm_harmonics")
            self.df_user_summary = result.get("df_user_summary")
            self.df_user_cycles = result.get("df_user_cycles")
            if self.user_mode:
                self._refresh_user_mode_result_preview()
            self.summary_data = result["summary_data"]
            self.generated_figures = result["generated_files"]
            self.last_output_dir = save_dir
            self.last_fig = result["paths"]["final_png"]
            self.btn_save.config(state=tk.NORMAL)
            self._set_sampen_display_value(self.summary_data.get("Selected_SampEn_Value", np.nan), self.summary_data.get("SampEn_Target", self.sampen_target.get()))
            self._update_loaded_footer()
            if self.user_mode:
                self._refresh_user_mode_result_preview()

                core_fm = self.summary_data.get("Integrated_CoreFMRegularityIndex", np.nan)
                core_label = self._simple_core_fm_label(
                    core_fm,
                    self.summary_data.get("Integrated_CoreFMLabel", "not_available"),
                )

                messagebox.showinfo(
                    "Analysis Complete",
                    f"User Mode results saved in:\n{save_dir}\n\n"
                    f"Mean rate: {self._fmt_value(self.summary_data.get('mean_rate_unsmoothed', np.nan), '.2f', ' Hz')}\n"
                    f"Mean half-extent: {self._fmt_value(self.summary_data.get('mean_extent_unsmoothed', np.nan), '.2f', ' cents')}\n"
                    f"Core FM: {self._fmt_value(core_fm, '.1f', ' / 100')}\n"
                    f"Regularity: {core_label}"
                )

                report_path = None
                try:
                    paths = result.get("paths", {})
                    report_path = paths.get("user_report_png")
                except Exception:
                    report_path = None

                if report_path and os.path.exists(report_path):
                    self._show_user_report_preview_dialog(report_path)

            else:
                regularity_label = self.summary_data.get("Regularity_Label", "Not available")
                dynamics_label = self.summary_data.get("Dynamics_Label", "undetermined_dynamic_profile")
                integrated_label = self.summary_data.get("Integrated_Label", "not_available")
                if self.summary_data.get("Research_ModeEnabled", False):
                    profile_label = self.summary_data.get("Profile_Label", "not_available")
                else:
                    profile_label = "disabled"

                messagebox.showinfo(
                    "Analysis Complete",
                    f"Results saved in:\n{save_dir}\n\n"
                    f"Regularity: {regularity_label}\n"
                    f"Dynamics: {dynamics_label}\n"
                    f"Integrated: {integrated_label}\n"
                    f"Profile: {profile_label}"
                )
        except Exception as exc:
            messagebox.showerror("Analysis Error", str(exc))

    def batch_process(self):
        file_paths = filedialog.askopenfilenames(
            title="Select WAV Files for Batch Processing",
            filetypes=[("WAV Files", "*.wav")]
        )
        if not file_paths:
            messagebox.showinfo("Batch Processing", "No files selected.")
            return

        save_dir = filedialog.askdirectory(
            title="Select folder to save batch results",
            initialdir=str(self._default_save_dir())
        )
        if not save_dir or not os.access(save_dir, os.W_OK):
            messagebox.showerror("Batch Processing", "Invalid or unwritable directory selected!")
            return

        if self.user_mode:
            # User Mode is locked and preconfigured.
            # No parameter dialog and no export-mode dialog.
            self._apply_app_mode_analysis_preset()

            batch_output_mode = "csv_and_figures"
            batch_generate_figures = True
            batch_save_csv = True
        else:
            dialog = AnalysisOptionsDialog(self.root, self.analysis_options)
            self.root.wait_window(dialog)
            if dialog.result is None:
                return
            self.analysis_options.update(dialog.result)

            output_dialog = BatchOutputModeDialog(
                self.root,
                initial_mode="csv_and_figures",
                modes=["csv_only", "csv_and_figures", "figures_only"],
                window_title="Batch Output Options",
                title_text="Choose what the batch process should save:",
            )
            self.root.wait_window(output_dialog)
            if output_dialog.result is None:
                return

            batch_output_mode = output_dialog.result
            batch_generate_figures = batch_output_mode in ("csv_and_figures", "figures_only")
            batch_save_csv = batch_output_mode in ("csv_only", "csv_and_figures")

        batch_quick_list = []
        batch_notes_list = []
        batch_user_summary_list = []
        batch_user_cycles_list = []

        batch_detailed_list = []
        batch_region_list = []
        batch_detailed_nofilter_list = []
        batch_regularity_list = []
        batch_dynamics_list = []
        batch_dynamics_series_list = []
        batch_dynamics_phases_list = []

        batch_integrated_list = []
        batch_integrated_series_list = []
        batch_integrated_rolling_list = []

        batch_profile_list = []
        batch_profile_series_list = []
        batch_profile_phases_list = []
        batch_profile_models_list = []

        success_files = []
        failed_files = []
        all_generated_files = []

        previous_interactive = plt.isinteractive()
        plt.ioff()

        try:
            total_files = len(file_paths)

            for file_index, file_path in enumerate(file_paths, start=1):
                result = None
                audio_tmp = None
                sr_tmp = None
                times_tmp = None
                pitch_tmp = None
                t_uniform_tmp = None
                full_region = None
                quick_row = None

                try:
                    self.alternative_used = False
                    self.harmonic_used = None
                    self.harmonic_frequency = None

                    audio_tmp, sr_tmp = load_audio(file_path)
                    fmin, fmax = self._read_fmin_fmax()
                    times_tmp, pitch_tmp = self._extract_pitch_for_current_method(
                        audio_tmp, sr_tmp, file_path, fmin, fmax
                    )

                    duration_tmp = float(len(audio_tmp) / sr_tmp) if sr_tmp and len(audio_tmp) else None

                    times_tmp = self._repair_pitch_time_axis(
                        times_tmp,
                        pitch_tmp,
                        duration_s=duration_tmp,
                        force=False,
                    )

                    _, _, t_uniform_tmp, _ = self._prepare_centered_pitch_contour(
                        times_tmp,
                        pitch_tmp,
                        duration_s=duration_tmp,
                    )

                    if t_uniform_tmp is None or len(t_uniform_tmp) < 2:
                        raise RuntimeError("Resampling failed.")

                    full_region = [(float(t_uniform_tmp[0]), float(t_uniform_tmp[-1]))]

                    result = self._analyze_file(
                        file_path,
                        full_region,
                        save_dir,
                        self.analysis_options,
                        ask_for_harmonic_fallback=False,
                        generate_figures=batch_generate_figures,
                    )
                    if not batch_save_csv:
                        self._remove_csv_outputs_from_result(result)

                    quick_row = dict(result["quick_row"])
                    duration_s = quick_row.get("Duration_s", np.nan)

                    batch_quick_list.append(quick_row)
                    batch_notes_list.append(
                        self._make_batch_notes_row(
                            result["summary_data"],
                            file_path,
                            duration_s,
                        )
                    )

                    # ------------------------------------------------------------
                    # User Mode batch path
                    # ------------------------------------------------------------
                    # In User Mode, _analyze_file() already exports the simplified
                    # per-file outputs:
                    # - *_user_summary.csv
                    # - *_user_cycle_data.csv
                    # - *_user_vibrato_report.png
                    #
                    # Here we only collect the simplified consolidated batch tables
                    # and skip all research/PCA aggregation.
                    if self.user_mode:
                        user_summary_df = result.get("df_user_summary")
                        if user_summary_df is not None and not user_summary_df.empty:
                            us = user_summary_df.copy()
                        else:
                            us = pd.DataFrame([
                                self._make_user_summary_row(
                                    summary_data=result["summary_data"],
                                    df_detailed=result["df_detailed"],
                                    file_path=file_path,
                                    duration_s=duration_s,
                                )
                            ])

                        if "File_Name" not in us.columns:
                            us.insert(0, "File_Name", os.path.basename(file_path))

                        batch_user_summary_list.append(us)

                        user_cycles_df = result.get("df_user_cycles")
                        if user_cycles_df is not None and not user_cycles_df.empty:
                            uc = user_cycles_df.copy()
                            if "File_Name" not in uc.columns:
                                uc.insert(0, "File_Name", os.path.basename(file_path))
                            batch_user_cycles_list.append(uc)

                        all_generated_files.extend(result["generated_files"])

                        core_fm = us["CoreFMRegularityIndex_0_100"].iloc[0] if "CoreFMRegularityIndex_0_100" in us.columns else np.nan
                        core_label = us["CoreFMRegularityLabel"].iloc[0] if "CoreFMRegularityLabel" in us.columns else "N/A"
                        mean_rate = us["MeanRate_Hz"].iloc[0] if "MeanRate_Hz" in us.columns else np.nan
                        mean_extent = us["MeanHalfExtent_cents"].iloc[0] if "MeanHalfExtent_cents" in us.columns else np.nan
                        accepted_cycles = us["AcceptedCycles"].iloc[0] if "AcceptedCycles" in us.columns else 0

                        success_files.append(
                            f"{os.path.basename(file_path)} | "
                            f"Cycles={accepted_cycles} | "
                            f"Rate={mean_rate:.2f} Hz | "
                            f"HalfExtent={mean_extent:.2f} cents | "
                            f"CoreFM={core_fm:.1f} | "
                            f"Regularity={core_label}"
                        )

                        continue

                    if result["df_detailed"] is not None and not result["df_detailed"].empty:
                        batch_detailed_list.append(result["df_detailed"])

                    if result["df_detailed_nofilter"] is not None and not result["df_detailed_nofilter"].empty:
                        batch_detailed_nofilter_list.append(result["df_detailed_nofilter"])

                    if result["df_region"] is not None and not result["df_region"].empty:
                        batch_region_list.append(result["df_region"])

                    if result["df_regularity"] is not None and not result["df_regularity"].empty:
                        reg_df = result["df_regularity"].copy()
                        reg_df["File_Name"] = os.path.basename(file_path)
                        batch_regularity_list.append(reg_df)

                    if result["df_dynamics"] is not None and not result["df_dynamics"].empty:
                        dyn_df = result["df_dynamics"].copy()
                        dyn_df["File_Name"] = os.path.basename(file_path)
                        batch_dynamics_list.append(dyn_df)

                    if result["df_dynamics_series"] is not None and not result["df_dynamics_series"].empty:
                        dyn_series_df = result["df_dynamics_series"].copy()
                        dyn_series_df["File_Name"] = os.path.basename(file_path)
                        batch_dynamics_series_list.append(dyn_series_df)

                    if result["df_dynamics_phases"] is not None and not result["df_dynamics_phases"].empty:
                        phases_df = result["df_dynamics_phases"].copy()
                        phases_df["File_Name"] = os.path.basename(file_path)
                        batch_dynamics_phases_list.append(phases_df)

                    if result["df_integrated"] is not None and not result["df_integrated"].empty:
                        integrated_df = result["df_integrated"].copy()
                        integrated_df["File_Name"] = os.path.basename(file_path)
                        batch_integrated_list.append(integrated_df)

                    if result["df_integrated_series"] is not None and not result["df_integrated_series"].empty:
                        integrated_series_df = result["df_integrated_series"].copy()
                        integrated_series_df["File_Name"] = os.path.basename(file_path)
                        batch_integrated_series_list.append(integrated_series_df)

                    if result["df_integrated_rolling"] is not None and not result["df_integrated_rolling"].empty:
                        integrated_rolling_df = result["df_integrated_rolling"].copy()
                        integrated_rolling_df["File_Name"] = os.path.basename(file_path)
                        batch_integrated_rolling_list.append(integrated_rolling_df)

                    if result["df_profile"] is not None and not result["df_profile"].empty:
                        arch_df = result["df_profile"].copy()
                        arch_df["File_Name"] = os.path.basename(file_path)
                        batch_profile_list.append(arch_df)

                    if result["df_profile_series"] is not None and not result["df_profile_series"].empty:
                        arch_series_df = result["df_profile_series"].copy()
                        arch_series_df["File_Name"] = os.path.basename(file_path)
                        batch_profile_series_list.append(arch_series_df)

                    if result["df_profile_phases"] is not None and not result["df_profile_phases"].empty:
                        arch_phases_df = result["df_profile_phases"].copy()
                        arch_phases_df["File_Name"] = os.path.basename(file_path)
                        batch_profile_phases_list.append(arch_phases_df)

                    if result["df_profile_models"] is not None and not result["df_profile_models"].empty:
                        arch_models_df = result["df_profile_models"].copy()
                        arch_models_df["File_Name"] = os.path.basename(file_path)
                        batch_profile_models_list.append(arch_models_df)

                    all_generated_files.extend(result["generated_files"])

                    success_files.append(
                        f"{os.path.basename(file_path)} | "
                        f"HasVibrato={quick_row.get('HasVibrato', False)} | "
                        f"Rate={quick_row.get('VibratoRate_Hz', np.nan):.2f} Hz | "
                        f"HalfExtent={quick_row.get('VibratoHalfExtent_cents', np.nan):.2f} cents | "
                        f"Regularity={quick_row.get('Regularity_Label', 'N/A')} | "
                        f"Dynamics={quick_row.get('Dynamics_Label', 'N/A')} | "
                        f"Excerpt={quick_row.get('Dynamics_ExcerptKind', 'N/A')} | "
                        f"Integrated={quick_row.get('Integrated_Label', 'N/A')} | "
                        f"Profile={quick_row.get('Profile_Label', 'N/A')} | "
                        f"Pitch={quick_row.get('PitchMethod', 'N/A').upper()} | "
                        f"ExtentMode={quick_row.get('ExtentMode', 'HOE')}"
                    )

                except Exception as exc:
                    failed_files.append(f"{os.path.basename(file_path)} | reason: {exc}")
                    print(f"Batch processing failed for {os.path.basename(file_path)}: {exc}")
                    traceback.print_exc()

                finally:
                    result = None
                    audio_tmp = None
                    sr_tmp = None
                    times_tmp = None
                    pitch_tmp = None
                    t_uniform_tmp = None
                    full_region = None
                    quick_row = None
                    self._cleanup_batch_graphics_resources(update_gui=(file_index % 5 == 0 or file_index == total_files))

        finally:
            if previous_interactive:
                plt.ion()
            else:
                plt.ioff()
            self._cleanup_batch_graphics_resources(update_gui=True)

        # -----------------------------------------------------------------
        # User Mode consolidated batch outputs
        # -----------------------------------------------------------------
        if self.user_mode:
            df_user_summary_all = (
                pd.concat(batch_user_summary_list, ignore_index=True)
                if batch_user_summary_list
                else pd.DataFrame()
            )

            df_user_cycles_all = (
                pd.concat(batch_user_cycles_list, ignore_index=True)
                if batch_user_cycles_list
                else pd.DataFrame()
            )

            if not df_user_summary_all.empty:
                df_user_summary_all.to_csv(
                    os.path.join(save_dir, "batch_user_summary.csv"),
                    index=False,
                )

            if not df_user_cycles_all.empty:
                df_user_cycles_all.to_csv(
                    os.path.join(save_dir, "batch_user_cycle_data.csv"),
                    index=False,
                )

            log_path = os.path.join(save_dir, "batch_user_log.txt")

            try:
                lines = [
                    "VibratoScope User Mode Batch Log",
                    "=" * 80,
                    f"Mode: User",
                    f"Total files: {len(file_paths)}",
                    f"Success: {len(success_files)} | Failed: {len(failed_files)}",
                    "",
                    "[SUCCESS]",
                ]

                lines.extend(success_files if success_files else ["(none)"])
                lines.extend(["", "[FAILED]"])
                lines.extend(failed_files if failed_files else ["(none)"])

                with open(log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))

            except Exception as exc:
                print(f"[WARN] Could not write User Mode batch log: {exc}")
                log_path = None

            self.batch_quick_list = batch_quick_list
            self.batch_user_summary_df = df_user_summary_all
            self.batch_user_cycles_df = df_user_cycles_all
            self.batch_generated_files = all_generated_files
            self.last_output_dir = save_dir

            msg = (
                f"User Mode batch processing complete.\n"
                f"Results saved in:\n{save_dir}\n\n"
                f"Success: {len(success_files)}\n"
                f"Failed: {len(failed_files)}"
            )

            if log_path:
                msg += f"\n\nDetailed log:\n{log_path}"

            if not df_user_summary_all.empty:
                try:
                    last_row = df_user_summary_all.iloc[-1].to_dict()
                    self.summary_data = {
                        "mean_rate_unsmoothed": last_row.get("MeanRate_Hz", np.nan),
                        "mean_extent_unsmoothed": last_row.get("MeanHalfExtent_cents", np.nan),
                        "Integrated_CoreFMRegularityIndex": last_row.get("CoreFMRegularityIndex_0_100", np.nan),
                        "Integrated_CoreFMLabel": last_row.get("CoreFMResearchLabel", "not_available"),
                    }
                    self._refresh_user_mode_result_preview()
                except Exception:
                    pass

            messagebox.showinfo("Batch Processing", msg)
            return

        df_quick_all = pd.DataFrame(batch_quick_list)
        df_notes_all = pd.DataFrame(batch_notes_list)

        df_detailed_all = pd.concat(batch_detailed_list, ignore_index=True) if batch_detailed_list else pd.DataFrame()
        df_detailed_nf_all = pd.concat(batch_detailed_nofilter_list,
                                       ignore_index=True) if batch_detailed_nofilter_list else pd.DataFrame()
        df_region_all = pd.concat(batch_region_list, ignore_index=True) if batch_region_list else pd.DataFrame()
        df_regularity_all = pd.concat(batch_regularity_list,
                                      ignore_index=True) if batch_regularity_list else pd.DataFrame()
        df_dynamics_all = pd.concat(batch_dynamics_list, ignore_index=True) if batch_dynamics_list else pd.DataFrame()
        df_dynamics_series_all = pd.concat(
            batch_dynamics_series_list,
            ignore_index=True
        ) if batch_dynamics_series_list else pd.DataFrame()
        df_dynamics_phases_all = pd.concat(batch_dynamics_phases_list,
                                           ignore_index=True) if batch_dynamics_phases_list else pd.DataFrame()

        df_integrated_all = pd.concat(batch_integrated_list,
                                      ignore_index=True) if batch_integrated_list else pd.DataFrame()
        df_integrated_series_all = pd.concat(batch_integrated_series_list,
                                             ignore_index=True) if batch_integrated_series_list else pd.DataFrame()
        df_integrated_rolling_all = pd.concat(batch_integrated_rolling_list,
                                              ignore_index=True) if batch_integrated_rolling_list else pd.DataFrame()

        df_profile_all = pd.concat(batch_profile_list,
                                     ignore_index=True) if batch_profile_list else pd.DataFrame()
        df_profile_series_all = pd.concat(batch_profile_series_list,
                                            ignore_index=True) if batch_profile_series_list else pd.DataFrame()
        df_profile_phases_all = pd.concat(batch_profile_phases_list,
                                            ignore_index=True) if batch_profile_phases_list else pd.DataFrame()
        df_profile_models_all = pd.concat(batch_profile_models_list,
                                            ignore_index=True) if batch_profile_models_list else pd.DataFrame()

        # -----------------------------------------------------------------
        # Main batch summary table
        # Keep the same content under all three names for consistency.
        #
        # Important:
        # PCA outputs are computed first, then merged back into the main
        # batch summary so the user can see PCA/QC results in the same table.
        # -----------------------------------------------------------------
        if not df_quick_all.empty:
            df_quick_export = df_quick_all.copy()

            pca_scores_df, pca_generated = self._save_batch_regularity_pca_outputs(
                df_quick_all,
                save_dir,
                generate_plot=batch_generate_figures,
                save_csv=batch_save_csv,
            )
            all_generated_files.extend(pca_generated)

            # ------------------------------------------------------------
            # Merge PCA QC report back into the main batch summary.
            # This gives all files, including excluded files, a QC status.
            # ------------------------------------------------------------
            try:
                qc_csv = os.path.join(save_dir, "batch_regularity_pca_qc_report.csv")

                if os.path.exists(qc_csv):
                    df_pca_qc = pd.read_csv(qc_csv)

                    if "File_Name" in df_pca_qc.columns and "File_Name" in df_quick_export.columns:
                        qc_keep_cols = [
                            "File_Name",
                            "PCA_QC_Include",
                            "PCA_QC_Reason",
                            "PCA_QC_NumCyclesValue",
                            "PCA_QC_MinCyclesRequired",
                            "PCA_QC_ReliabilityValue",
                            "PCA_QC_LabelValue",
                            "PCA_QC_ValidFeatureCount",
                            "PCA_QC_TotalFeatureCount",
                            "PCA_QC_TotalRowsInBatch",
                            "PCA_QC_ValidRowsForPCA",
                            "PCA_QC_MinSamplesForPCA",
                            "PCA_QC_RecommendedSamplesForInterpretation",
                            "PCA_QC_InterpretationWarning",
                        ]

                        qc_keep_cols = [c for c in qc_keep_cols if c in df_pca_qc.columns]

                        df_quick_export = df_quick_export.merge(
                            df_pca_qc[qc_keep_cols],
                            on="File_Name",
                            how="left",
                        )

            except Exception as exc:
                print(f"[WARN] Could not merge PCA QC report into batch summary: {exc}")
                traceback.print_exc()

            # ------------------------------------------------------------
            # Merge PCA scores back into the main batch summary.
            # These columns exist only for files that passed PCA QC.
            # ------------------------------------------------------------
            try:
                if pca_scores_df is not None and not pca_scores_df.empty:
                    if "File_Name" in pca_scores_df.columns and "File_Name" in df_quick_export.columns:
                        pca_keep_cols = [
                            "File_Name",
                            "Regularity_PC1",
                            "Regularity_PC2",
                            "Regularity_PC1_RegularityDirection",
                            "Regularity_PCA_PC1_Score_0_100",
                            "Regularity_PCA_PC1_Label",
                            "Regularity_PCA_InterpretationWarning",
                            "Regularity_PCA_ValidRowsForPCA",
                            "Regularity_PCA_TotalRowsInBatch",
                            "Regularity_PCA_MinCyclesRequired",
                        ]

                        pca_keep_cols = [c for c in pca_keep_cols if c in pca_scores_df.columns]

                        # Avoid duplicated columns if this block is ever re-run
                        # inside the same session.
                        duplicate_cols = [
                            c for c in pca_keep_cols
                            if c != "File_Name" and c in df_quick_export.columns
                        ]
                        if duplicate_cols:
                            df_quick_export = df_quick_export.drop(columns=duplicate_cols)

                        df_quick_export = df_quick_export.merge(
                            pca_scores_df[pca_keep_cols],
                            on="File_Name",
                            how="left",
                        )

            except Exception as exc:
                print(f"[WARN] Could not merge PCA scores into batch summary: {exc}")
                traceback.print_exc()

            # ------------------------------------------------------------
            # Save the final enriched batch summaries.
            # ------------------------------------------------------------
            if batch_save_csv:
                df_quick_export.to_csv(
                    os.path.join(save_dir, "averaged_vibrato_data.csv"),
                    index=False,
                )
                df_quick_export.to_csv(
                    os.path.join(save_dir, "file_summary.csv"),
                    index=False,
                )
                df_quick_export.to_csv(
                    os.path.join(save_dir, "file_quick_summary.csv"),
                    index=False,
                )

            # ------------------------------------------------------------
            # Save human-readable PCA interpretation report.
            # This does not change the analysis. It explains the PCA output.
            # ------------------------------------------------------------
            pca_report_files = self._save_batch_regularity_pca_interpretation_report(
                df_batch_summary=df_quick_export,
                save_dir=save_dir,
                save_csv=batch_save_csv,
                save_txt=batch_save_csv,
                top_n=10,
            )
            all_generated_files.extend(pca_report_files)

        if batch_save_csv and not df_notes_all.empty:
            df_notes_all.to_csv(os.path.join(save_dir, "batch_notes.csv"), index=False)

        # -----------------------------------------------------------------
        # Detailed cycle-level tables
        # -----------------------------------------------------------------
        if batch_save_csv and not df_detailed_all.empty:
            df_detailed_all.to_csv(
                os.path.join(save_dir, "detailed_vibrato_data.csv"),
                index=False,
            )

        if batch_save_csv and not df_detailed_nf_all.empty:
            df_detailed_nf_all.to_csv(
                os.path.join(save_dir, "detailed_vibrato_data_nofilter.csv"),
                index=False,
            )

        if batch_save_csv and not df_region_all.empty:
            df_region_all.to_csv(
                os.path.join(save_dir, "region_vibrato_data.csv"),
                index=False,
            )

        # -----------------------------------------------------------------
        # Regularity
        # -----------------------------------------------------------------
        if batch_save_csv and not df_regularity_all.empty:
            reg_export = self._numeric_metric_frame(
                df_regularity_all,
                id_cols=["File_Name"],
                keep_short_text=["Regularity_Label", "Regularity_Reliability"],
            )
            reg_export.to_csv(
                os.path.join(save_dir, "regularity_metrics.csv"),
                index=False,
            )

        # -----------------------------------------------------------------
        # Dynamics
        # -----------------------------------------------------------------
        if batch_save_csv and not df_dynamics_all.empty:
            dyn_export = self._numeric_metric_frame(
                df_dynamics_all,
                id_cols=["File_Name"],
                keep_short_text=[
                    "Dynamics_ExcerptKind",
                    "Dynamics_Label",
                    "Dynamics_AmplitudeCouplingLabel",
                ],
            )
            dyn_export.to_csv(
                os.path.join(save_dir, "dynamics_metrics.csv"),
                index=False,
            )

            dyn_notes = self._text_metric_frame(
                df_dynamics_all,
                id_cols=["File_Name"],
                text_cols=[
                    "Dynamics_BoundaryCaution",
                    "Dynamics_Feedback",
                    "Dynamics_TechnicalNotes",
                ],
            )
            if not dyn_notes.empty:
                dyn_notes.to_csv(
                    os.path.join(save_dir, "dynamics_notes.csv"),
                    index=False,
                )

        if batch_save_csv and not df_dynamics_series_all.empty:
            df_dynamics_series_all.to_csv(
                os.path.join(save_dir, "dynamics_series.csv"),
                index=False,
            )

        if batch_save_csv and not df_dynamics_phases_all.empty:
            df_dynamics_phases_all.to_csv(
                os.path.join(save_dir, "dynamics_phases.csv"),
                index=False,
            )

        # -----------------------------------------------------------------
        # Integrated regularity
        # -----------------------------------------------------------------
        if batch_save_csv and not df_integrated_all.empty:
            integrated_export = self._numeric_metric_frame(
                df_integrated_all,
                id_cols=["File_Name"],
                keep_short_text=[
                    "Integrated_Label",
                    "Integrated_ReliabilityLabel",
                    "Integrated_ExcerptKind",
                    "Integrated_InitialPolarity",
                    "Integrated_ExcursionBalanceLabel",
                    "Integrated_AMFMPhaseStabilityLabel",
                    "Integrated_AmplitudeCouplingLabel",
                ],
            )
            integrated_export.to_csv(
                os.path.join(save_dir, "integrated_regularity_metrics.csv"),
                index=False,
            )

            integrated_notes = self._text_metric_frame(
                df_integrated_all,
                id_cols=["File_Name"],
                text_cols=[
                    "Integrated_Feedback",
                    "Integrated_Notes",
                ],
            )
            if not integrated_notes.empty:
                integrated_notes.to_csv(
                    os.path.join(save_dir, "integrated_regularity_notes.csv"),
                    index=False,
                )

        if batch_save_csv and not df_integrated_series_all.empty:
            df_integrated_series_all.to_csv(
                os.path.join(save_dir, "integrated_regularity_series.csv"),
                index=False,
            )

        if batch_save_csv and not df_integrated_rolling_all.empty:
            df_integrated_rolling_all.to_csv(
                os.path.join(save_dir, "integrated_regularity_rolling.csv"),
                index=False,
            )

        # -----------------------------------------------------------------
        # Profile
        # -----------------------------------------------------------------
        if batch_save_csv and not df_profile_all.empty:
            arch_export = self._numeric_metric_frame(
                df_profile_all,
                id_cols=["File_Name"],
                keep_short_text=[
                    # Research-module labels
                    "Research_ProfileLabel",

                    # Old-compatible trend labels, if still present
                    "Research_HoE_TrendLabel",
                    "Research_rHE_TrendLabel",
                    "Research_Rate_TrendLabel",

                    # New preferred trend descriptor labels
                    "Research_PrimaryTrendDescriptor",
                    "Research_PrimaryTrendSource",
                    "Research_TrendDescriptorBasis",
                    "Research_HoETrendLabel",
                    "Research_rHETrendLabel",
                    "Research_RateTrendLabel",

                    # GUI-facing profile labels
                    "Profile_Label",
                    "Profile_FullVsSteady_Label",
                    "Profile_PrimaryTrendDescriptor",
                    "Profile_PrimaryTrendSource",
                    "Profile_HoETrendLabel",
                    "Profile_rHETrendLabel",
                    "Profile_RateTrendLabel",
                    "Profile_DescriptorBasis",

                    # QC
                    "Profile_QCFlags",
                    "Research_QCFlags",
                ],
            )

            arch_export.to_csv(
                os.path.join(save_dir, "profile_metrics.csv"),
                index=False,
            )

            arch_notes = self._text_metric_frame(
                df_profile_all,
                id_cols=["File_Name"],
                text_cols=[
                    "Research_Reasoning",
                    "Research_Interpretation",
                ],
            )

            if not arch_notes.empty:
                arch_notes.to_csv(
                    os.path.join(save_dir, "profile_notes.csv"),
                    index=False,
                )

        if batch_save_csv and not df_profile_series_all.empty:
            df_profile_series_all.to_csv(
                os.path.join(save_dir, "profile_series.csv"),
                index=False,
            )

        if batch_save_csv and not df_profile_phases_all.empty:
            df_profile_phases_all.to_csv(
                os.path.join(save_dir, "profile_phases.csv"),
                index=False,
            )

        # Internal variable name can stay df_profile_models_all for compatibility,
        # but the exported file must use the new descriptive name.
        # This is not model comparison, not AIC/BIC, and not 4PL.
        if batch_save_csv and not df_profile_models_all.empty:
            df_profile_models_all.to_csv(
                os.path.join(save_dir, "research_profile_trend_descriptors.csv"),
                index=False,
            )

        # -----------------------------------------------------------------
        # Batch log
        # -----------------------------------------------------------------
        log_path = None

        if batch_save_csv:
            log_path = os.path.join(save_dir, "batch_vibrato_log.txt")

            try:
                lines = [
                    "Vibrato Batch Log",
                    "=" * 80,
                    f"Total files: {len(file_paths)}",
                    f"Success: {len(success_files)} | Failed: {len(failed_files)}",
                    "",
                    "[SUCCESS]",
                ]

                lines.extend(success_files if success_files else ["(none)"])
                lines.extend(["", "[FAILED]"])
                lines.extend(failed_files if failed_files else ["(none)"])

                with open(log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))

            except Exception as exc:
                print(f"[WARN] Could not write batch log: {exc}")
                log_path = None

        self.batch_quick_list = batch_quick_list
        self.batch_generated_files = all_generated_files
        self.last_output_dir = save_dir

        msg = (
            f"Batch processing complete.\nResults saved in:\n{save_dir}\n\n"
            f"Success: {len(success_files)}\nFailed: {len(failed_files)}"
        )

        if log_path:
            msg += f"\n\nDetailed log:\n{log_path}"

        messagebox.showinfo("Batch Processing", msg)

    def save_results(self):
        if self.df_detailed is None and not self.batch_quick_list:
            messagebox.showwarning("Save Results", "No analysis results to save. Please run analysis first.")
            return

        save_dir = filedialog.askdirectory(
            title="Select folder to save results",
            initialdir=str(self._default_save_dir()),
        )

        if not save_dir or not os.access(save_dir, os.W_OK):
            messagebox.showerror("Save Results", "Invalid or unwritable directory selected!")
            return

        # ------------------------------------------------------------
        # User Mode batch save
        # ------------------------------------------------------------
        if self.user_mode and self.batch_quick_list:
            if self.batch_user_summary_df is not None and not self.batch_user_summary_df.empty:
                self.batch_user_summary_df.to_csv(
                    os.path.join(save_dir, "batch_user_summary.csv"),
                    index=False,
                )
            else:
                pd.DataFrame(self.batch_quick_list).to_csv(
                    os.path.join(save_dir, "batch_user_summary.csv"),
                    index=False,
                )

            if self.batch_user_cycles_df is not None and not self.batch_user_cycles_df.empty:
                self.batch_user_cycles_df.to_csv(
                    os.path.join(save_dir, "batch_user_cycle_data.csv"),
                    index=False,
                )

            # Copy user-mode per-file outputs from the original batch folder.
            if self.last_output_dir and os.path.isdir(self.last_output_dir):
                for name in os.listdir(self.last_output_dir):
                    lower = name.lower()

                    should_copy = (
                        lower.endswith("_user_summary.csv")
                        or lower.endswith("_user_cycle_data.csv")
                        or lower.endswith("_user_vibrato_report.png")
                        or lower in {
                            "batch_user_summary.csv",
                            "batch_user_cycle_data.csv",
                            "batch_user_log.txt",
                        }
                    )

                    if not should_copy:
                        continue

                    src = os.path.join(self.last_output_dir, name)
                    dst = os.path.join(save_dir, name)

                    try:
                        if os.path.isfile(src) and os.path.abspath(src) != os.path.abspath(dst):
                            shutil.copy(src, dst)
                    except Exception as exc:
                        print(f"[WARN] Could not copy User Mode batch file {name}: {exc}")

            messagebox.showinfo(
                "Save Results",
                f"User Mode batch results saved in:\n{save_dir}",
            )
            return

        if self.batch_quick_list:
            pd.DataFrame(self.batch_quick_list).to_csv(os.path.join(save_dir, "file_quick_summary.csv"), index=False)
            if self.last_output_dir and os.path.isdir(self.last_output_dir):
                for name in [
                    "averaged_vibrato_data.csv",
                    "file_summary.csv",
                    "file_quick_summary.csv",
                    "batch_notes.csv",
                    "detailed_vibrato_data.csv",
                    "detailed_vibrato_data_nofilter.csv",
                    "region_vibrato_data.csv",
                    "regularity_metrics.csv",
                    "dynamics_metrics.csv",
                    "dynamics_notes.csv",
                    "dynamics_phases.csv",
                    "dynamics_series.csv",

                    "integrated_regularity_metrics.csv",
                    "integrated_regularity_notes.csv",
                    "integrated_regularity_series.csv",
                    "integrated_regularity_rolling.csv",

                    "profile_metrics.csv",
                    "profile_notes.csv",
                    "profile_series.csv",
                    "profile_phases.csv",
                    "research_profile_trend_descriptors.csv",
                    "source_filter_amfm.csv",
                    "source_filter_amfm_series.csv",
                    "source_filter_amfm_harmonics.csv",
                    "batch_vibrato_log.txt",
                    "batch_regularity_pca_scores.csv",
                    "batch_regularity_pca_loadings.csv",
                    "batch_regularity_pca.png",
                ]:
                    src_csv = os.path.join(self.last_output_dir, name)
                    if os.path.exists(src_csv):
                        dst_csv = os.path.join(save_dir, name)
                        if os.path.abspath(src_csv) != os.path.abspath(dst_csv):
                            try:
                                shutil.copy(src_csv, dst_csv)
                            except shutil.SameFileError:
                                pass
            for src in getattr(self, "batch_generated_files", []):
                if isinstance(src, str) and os.path.exists(src):
                    dst = os.path.join(save_dir, os.path.basename(src))
                    if os.path.abspath(src) != os.path.abspath(dst):
                        try:
                            shutil.copy(src, dst)
                        except shutil.SameFileError:
                            pass
            messagebox.showinfo("Save Results", f"Batch files copied to:\n{save_dir}")
            return
        base_name = self._sanitize_base_name(self.file_path) if self.file_path else "single_run"
        paths = self._analysis_file_paths(save_dir, base_name)
        if self.user_mode:
            if self.df_user_summary is not None and not self.df_user_summary.empty:
                self.df_user_summary.to_csv(paths["user_summary_csv"], index=False)
            else:
                try:
                    duration_s = (
                        float(self.t_uniform[-1] - self.t_uniform[0])
                        if self.t_uniform is not None and len(self.t_uniform) > 1
                        else (
                            float(len(self.audio_data) / self.sr)
                            if self.audio_data is not None and self.sr
                            else np.nan
                        )
                    )
                except Exception:
                    duration_s = np.nan

                user_row = self._make_user_summary_row(
                    self.summary_data,
                    self.df_detailed,
                    self.file_path,
                    duration_s,
                )
                pd.DataFrame([user_row]).to_csv(paths["user_summary_csv"], index=False)

            if self.df_user_cycles is not None and not self.df_user_cycles.empty:
                self.df_user_cycles.to_csv(paths["user_cycles_csv"], index=False)
            else:
                user_cycles = self._make_user_cycle_table(self.df_detailed)
                if user_cycles is not None and not user_cycles.empty:
                    user_cycles.to_csv(paths["user_cycles_csv"], index=False)

            copied_report = False
            for src in self.generated_figures:
                if isinstance(src, str) and os.path.exists(src) and src.lower().endswith("_user_vibrato_report.png"):
                    dst = paths["user_report_png"]
                    if os.path.abspath(src) != os.path.abspath(dst):
                        try:
                            shutil.copy(src, dst)
                        except shutil.SameFileError:
                            pass
                    copied_report = True
                    break

            if not copied_report and self.df_detailed is not None:
                self._generate_user_mode_report(
                    df_detailed=self.df_detailed,
                    summary_data=self.summary_data,
                    filename=self.file_path,
                    save_path=paths["user_report_png"],
                )

            messagebox.showinfo("Save Results", f"User Mode results saved in:\n{save_dir}")
            return
        if self.df_region is not None and not self.df_region.empty:
            self.df_region.to_csv(paths["region_csv"], index=False)
        if self.df_avg is not None and not self.df_avg.empty:
            self.df_avg.to_csv(paths["averaged_csv"], index=False)
        if self.df_detailed is not None and not self.df_detailed.empty:
            self.df_detailed.to_csv(paths["detailed_csv"], index=False)
        if self.df_detailed_nofilter is not None and not self.df_detailed_nofilter.empty:
            self.df_detailed_nofilter.to_csv(paths["detailed_nofilter_csv"], index=False)
        if self.df_smoothed is not None and not self.df_smoothed.empty:
            self.df_smoothed.to_csv(paths["detailed_smoothed_csv"])
        if self.df_smoothed_nofilter is not None and not self.df_smoothed_nofilter.empty:
            self.df_smoothed_nofilter.to_csv(paths["detailed_nofilter_smoothed_csv"])
        if self.df_regularity is not None and not self.df_regularity.empty:
            self.df_regularity.to_csv(paths["regularity_csv"], index=False)
        if self.df_dynamics is not None and not self.df_dynamics.empty:
            self.df_dynamics.to_csv(paths["dynamics_csv"], index=False)
        if self.df_dynamics_series is not None and not self.df_dynamics_series.empty:
            self.df_dynamics_series.to_csv(paths["dynamics_series_csv"], index=False)
        if self.df_dynamics_phases is not None and not self.df_dynamics_phases.empty:
            self.df_dynamics_phases.to_csv(paths["dynamics_phases_csv"], index=False)
        if self.df_integrated is not None and not self.df_integrated.empty:
            self.df_integrated.to_csv(paths["integrated_csv"], index=False)

        if self.df_integrated_series is not None and not self.df_integrated_series.empty:
            self.df_integrated_series.to_csv(paths["integrated_series_csv"], index=False)

        if self.df_integrated_rolling is not None and not self.df_integrated_rolling.empty:
            self.df_integrated_rolling.to_csv(paths["integrated_rolling_csv"], index=False)
        if self.df_profile is not None and not self.df_profile.empty:
            self.df_profile.to_csv(paths["profile_csv"], index=False)

        if self.df_profile_series is not None and not self.df_profile_series.empty:
            self.df_profile_series.to_csv(paths["profile_series_csv"], index=False)

        if self.df_profile_phases is not None and not self.df_profile_phases.empty:
            self.df_profile_phases.to_csv(paths["profile_phases_csv"], index=False)

        if self.df_profile_models is not None and not self.df_profile_models.empty:
            self.df_profile_models.to_csv(
                paths["profile_trend_descriptors_csv"],
                index=False,
            )

        if self.df_modulation_shape is not None and not self.df_modulation_shape.empty:
            self.df_modulation_shape.to_csv(paths["modulation_shape_csv"], index=False)

        if self.df_modulation_shape_spectrum is not None:
            self.df_modulation_shape_spectrum.to_csv(paths["modulation_shape_spectrum_csv"], index=False)

        if self.df_modulation_shape_rolling is not None:
            self.df_modulation_shape_rolling.to_csv(paths["modulation_shape_rolling_csv"], index=False)

        if self.df_modulation_shape_waveforms is not None:
            self.df_modulation_shape_waveforms.to_csv(paths["modulation_shape_waveforms_csv"], index=False)

        if self.df_source_filter_amfm is not None and not self.df_source_filter_amfm.empty:
            self.df_source_filter_amfm.to_csv(paths["source_filter_amfm_csv"], index=False)

        if self.df_source_filter_amfm_series is not None and not self.df_source_filter_amfm_series.empty:
            self.df_source_filter_amfm_series.to_csv(paths["source_filter_amfm_series_csv"], index=False)

        if self.df_source_filter_amfm_harmonics is not None and not self.df_source_filter_amfm_harmonics.empty:
            self.df_source_filter_amfm_harmonics.to_csv(paths["source_filter_amfm_harmonics_csv"], index=False)
        try:
            duration_s = float(self.t_uniform[-1] - self.t_uniform[0]) if self.t_uniform is not None and len(self.t_uniform) > 1 else (float(len(self.audio_data) / self.sr) if self.audio_data is not None and self.sr else np.nan)
        except Exception:
            duration_s = np.nan
        quick_row = self._make_quick_summary_row(self.summary_data, self.df_detailed, self.file_path, duration_s)
        pd.DataFrame([quick_row]).to_csv(paths["quick_csv"], index=False)
        try:
            # Experimental periodicity (Research Mode only).
            _per_row = {k: v for k, v in (self.summary_data or {}).items() if str(k).startswith("Periodicity_")}
            if _per_row and not self.user_mode:
                pd.DataFrame([{"File_Name": os.path.basename(self.file_path or ""), **_per_row}]).to_csv(
                    paths["periodicity_csv"], index=False)
        except Exception as exc:
            print(f"[WARN] Could not save experimental periodicity CSV: {exc}")
        for src in self.generated_figures:
            if isinstance(src, str) and os.path.exists(src):
                dst = os.path.join(save_dir, os.path.basename(src))
                if os.path.abspath(src) != os.path.abspath(dst):
                    try:
                        shutil.copy(src, dst)
                    except shutil.SameFileError:
                        pass
        messagebox.showinfo("Save Results", f"Results saved in:\n{save_dir}")


